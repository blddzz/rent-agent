import json
import re
from collections.abc import Callable, Sequence
from datetime import date, datetime, time, timedelta
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationError, model_validator

from app.agent.errors import AgentError
from app.agent.models import (
    SEARCH_FIELDS,
    Context,
    DecisionSource,
    Facts,
    PendingActionView,
    TaskInput,
    TaskView,
    Trace,
    TraceStep,
)
from app.agent.policy import (
    BEIJING,
    CHAINABLE_READ_ONLY_TOOLS,
    Decision,
    NativeReply,
    ask,
    declined_action,
    demo_decision,
    period,
)
from app.agent.search_criteria import lease_number
from app.agent.tool_registry import (
    LISTING_ORDINAL_PATTERN,
    TOOL_REGISTRY,
    VIEWING_WORDS,
    Import,
    ManageViewing,
    SaveExternalCandidate,
    broker_source,
    display_slot,
    requested_action,
    requested_platform_entries,
    requested_save,
    resolve_candidate,
)
from app.db import TransactionCursor
from app.rental import listings
from app.rental.viewings import (
    Appointment,
    Operation,
    Schedule,
    ViewingError,
    ViewingSlot,
    check_slot,
)

TASK_TOOLS = frozenset(spec.name for spec in TOOL_REGISTRY.values() if spec.approval)
TASK_LABELS = {
    "save_external_candidate": "保存平台房源",
    "import_listing": "补录候选房源",
    "update_workspace_preferences": "更新找房条件",
    "record_workspace_memory": "记录决策记忆",
    "search_listings": "筛选房源",
    "compare_listings": "比较房源",
    "list_viewings": "查看看房日程",
    "rental_knowledge": "查询租房资料",
}
VIEWING_OPERATIONS = {
    "create": "安排看房",
    "reschedule": "改期看房",
    "cancel": "取消看房",
}


class ViewingTaskItem(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex)
    listing_id: str | None = None
    title: str
    slot: ViewingSlot | None = None
    slot_choices: list[ViewingSlot] = Field(default_factory=list)
    source: DecisionSource
    tool: str = "manage_viewing"
    arguments: dict | None = None
    prerequisite_id: str | None = None
    revised_request: str | None = None
    operation: Operation = "create"
    appointment_id: str | None = None
    alternative_window: tuple[int, int] | None = (9, 18)
    status: Literal[
        "queued",
        "pending",
        "completed",
        "rejected",
        "failed",
        "skipped",
        "stopped",
        "superseded",
        "satisfied",
    ] = "queued"
    action_id: str | None = None
    reason: str | None = None
    result: dict | None = None
    unselected_titles: list[str] = Field(default_factory=list)
    approval_failure: str | None = None
    previous_failure: str | None = None

    @model_validator(mode="before")
    @classmethod
    def restore_viewing_fields(cls, data):
        # Earlier mixed plans kept the operation and appointment only in arguments.
        if (
            isinstance(data, dict)
            and data.get("tool") == "manage_viewing"
            and data.get("arguments")
        ):
            args = data["arguments"]
            return {
                "operation": args["operation"],
                "appointment_id": args.get("appointment_id"),
                **data,
            }
        return data

    @classmethod
    def from_proposal(cls, step: TraceStep, prepared: dict) -> "ViewingTaskItem":
        action = step.result["pending_action"]
        tool = action["tool"]
        args = step.arguments
        title = TASK_LABELS.get(tool, action["title"])
        if tool == "manage_viewing":
            args = prepared
            title = action["preview"]["房源"]
        elif tool == "save_external_candidate":
            entries = prepared.get("entries", [prepared])
            refs = [entry["id"] for entry in entries]
            args = (
                {"listing_ref": refs[0]} if len(refs) == 1 else {"listing_refs": refs}
            )
            title += " · " + "、".join(entry["title"] for entry in entries)
        return cls(
            tool=tool,
            title=title,
            source=step.decision_source or "rule",
            arguments=args,
            listing_id=prepared.get("listing_id"),
            slot=prepared.get("slot"),
            operation=prepared.get("operation", "create"),
            appointment_id=prepared.get("appointment_id"),
            status="pending",
            action_id=action["id"],
        )

    @property
    def operation_label(self) -> str:
        return {"create": "新建", "reschedule": "改期", "cancel": "取消"}[
            self.operation
        ]

    def decision(self) -> Decision:
        if self.tool != "manage_viewing":
            return Decision(self.tool, self.arguments or {}, self.source)
        arguments: dict = {"operation": self.operation}
        if self.operation == "create":
            arguments["listing_ref"] = self.listing_id or (self.arguments or {}).get(
                "listing_ref"
            )
        elif self.appointment_id:
            arguments["appointment_id"] = self.appointment_id
        elif ref := (self.arguments or {}).get("listing_ref"):
            arguments["listing_ref"] = ref
        if self.operation != "cancel":
            assert self.slot is not None
            arguments["slot"] = self.slot.model_dump(mode="json")
        return Decision(
            "manage_viewing",
            arguments,
            self.source,
        )

    def record_action(self, action: PendingActionView) -> None:
        self.result = action.result
        if action.save_options and action.status != "rejected":
            self.unselected_titles = [
                o.title for o in action.save_options if not o.selected
            ]
            self.title = "保存平台房源 · " + "、".join(
                o.title for o in action.save_options if o.selected
            )
        if action.status == "approved":
            self.status = "completed"
            if self.tool == "manage_viewing" and self.result:
                self.title = self.result.get("listing_title") or action.preview["房源"]
                self.listing_id = self.result["listing_id"]
                self.operation = self.result["operation"]
                self.slot = ViewingSlot.model_validate(self.result["slot"])
        elif action.status == "failed":
            self.status = "failed"
            self.reason = (self.result or {}).get("message")
        else:
            self.status = "rejected"
            self.reason = "你已拒绝该项操作"

    def completed_label(self) -> str:
        if self.tool == "manage_viewing":
            operation = self.decision().arguments["operation"]
            return {
                "create": "已加入本地日程",
                "reschedule": "已在本地日程改期",
                "cancel": "已取消本地预约",
            }[operation]
        return {
            "save_external_candidate": "已保存到候选",
            "import_listing": "已补录到候选",
            "update_workspace_preferences": "已更新工作区找房条件",
            "record_workspace_memory": "已记录决策记忆",
        }.get(self.tool, "已完成")


# Older checkpoints contain only the reason key and consecutive count.
AttemptFailure = tuple[str, int] | tuple[str, int, str]


class ViewingTask(TaskView):
    exclude_listing_ids: list[str] = Field(default_factory=list)
    session_id: str
    mode: Literal["demo", "model"]
    items: list[ViewingTaskItem] = Field(default_factory=list)
    resume_request_id: str | None = None
    request_text: str | None = None
    initial_request_id: str | None = None
    initial_text: str = ""
    failures: dict[str, AttemptFailure] = Field(default_factory=dict)
    checkpoint_steps: list[TraceStep] = Field(default_factory=list)
    checkpoint_facts: Facts | None = None
    transaction_started: bool = False
    narrow_scope: bool = False
    narrowed_at: int | None = None
    progress_notes: list[str] = Field(default_factory=list)
    deferred: list[Decision] = Field(default_factory=list)
    continued_turns: list[int] = Field(default_factory=list)
    last_turn_id: int | None = None
    revision_text: str | None = None
    # Baseline for a second rewind within a partially retained input batch.
    rewind_input_facts_json: str | None = None

    def can_revise_action(self, action_id: str) -> bool:
        return (
            self.status == "waiting_approval"
            and self.pending_action_id == action_id
            and any(
                item.action_id == action_id and item.status == "pending"
                for item in self.items
            )
        )

    def revision_target(self) -> ViewingTaskItem:
        return next(i for i in self.items if i.status == "pending")

    def conflicting_item(self) -> ViewingTaskItem | None:
        return next(
            (i for i in self.items if i.status == "queued" and i.slot_choices), None
        )

    def choose_slot(self, answer: str, now: datetime) -> None:
        item = self.conflicting_item()
        if not item:
            return
        choices = item.slot_choices
        day = _viewing_day(answer, now.astimezone(BEIJING).date())
        times = re.findall(r"(\d{1,2})[:：](\d{2})", answer)
        if len(times) in (1, 2):
            matches = [
                slot
                for slot in choices
                if (not day or slot.starts_at.astimezone(BEIJING).date() == day)
                and all(
                    dt.astimezone(BEIJING).strftime("%H:%M")
                    == f"{int(hour):02}:{minute}"
                    for dt, (hour, minute) in zip(
                        (slot.starts_at, slot.ends_at), times, strict=False
                    )
                )
            ]
        elif ordinal := re.fullmatch(
            r"(?:选|就选)?第([一二三四五六七八九1-9])个(?:时段)?[。！]?", answer.strip()
        ):
            index = (
                "一二三四五六七八九".find(ordinal[1])
                if not ordinal[1].isdigit()
                else int(ordinal[1]) - 1
            )
            matches = choices[index : index + 1]
        else:
            return
        if len(matches) == 1:
            item.slot = matches[0]
            item.slot_choices = []

    def plan_reply(self) -> str:
        plan = "\n".join(
            f"{index}、{item.title}"
            + (
                "，时段待确认"
                if item.slot_choices
                else f"，{item.operation_label} {display_slot(item.slot)}"
                if item.slot
                else ""
            )
            for index, item in enumerate(
                (item for item in self.items if item.status in ("queued", "satisfied")),
                1,
            )
        )
        if all(item.tool == "manage_viewing" for item in self.items):
            return f"看房计划如下，每套分别审批，轮到时核对最新日程。\n{plan}"
        return f"任务计划如下。每项写入单独审批，执行前核对工作区的最新信息。\n{plan}"

    def retry_save(self, item: ViewingTaskItem, action: PendingActionView) -> None:
        result = action.result or {}
        retry_ids = (
            result.get("selected_ids")
            if result.get("code") == "approval_not_applied"
            else result.get("retry_ids")
        )
        if not retry_ids:
            return
        titles = [o.title for o in action.save_options if o.id in retry_ids]
        retry = ViewingTaskItem(
            tool=item.tool,
            source=item.source,
            title="保存平台房源 · " + "、".join(titles),
            arguments={"listing_refs": retry_ids},
        )
        self.items.insert(self.items.index(item) + 1, retry)
        for dependent in self.items:
            if dependent.prerequisite_id == item.id:
                dependent.prerequisite_id = retry.id

    def result_reply(self) -> str:
        labels = {
            "rejected": "已拒绝",
            "failed": "失败",
            "skipped": "已跳过",
            "stopped": "中止后未办理",
            "queued": "尚未办理",
            "pending": "等待审批",
            "satisfied": "当前日程已符合要求",
        }
        lines = []
        for item in self.items:
            if item.status == "superseded":
                continue
            reason = f"，{item.reason}" if item.reason else ""
            label = (
                item.completed_label()
                if item.status == "completed"
                else labels[item.status]
            )
            if (
                item.status == "completed"
                and item.tool == "manage_viewing"
                and item.slot
            ):
                label += f" {display_slot(item.slot)}"
            lines.append(f"- {item.title}，{label}{reason}")
            lines.extend(f"- {title}，未勾选" for title in item.unselected_titles)
            if item.tool == "save_external_candidate" and item.result:
                for record in item.result.get("listings", []):
                    if (record.get("external_source") or {}).get("snapshot_fallback"):
                        note = listings.snapshot_fallback_note(
                            date.fromisoformat(record["snapshot_date"])
                        )
                        lines.append(f"  - {record['title']}：{note}。")
        return "任务结果\n" + "\n".join(lines)


def initialize_viewing_tasks(cursor: TransactionCursor) -> None:
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS agent_tasks (
            sequence_id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
            id VARCHAR(32) NOT NULL UNIQUE,
            session_id VARCHAR(32) NOT NULL,
            status VARCHAR(24) NOT NULL,
            state_json JSON NOT NULL,
            FOREIGN KEY (session_id) REFERENCES agent_sessions(id) ON DELETE CASCADE,
            INDEX agent_tasks_session (session_id, sequence_id),
            INDEX agent_tasks_status (status)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS agent_task_turns (
            turn_id BIGINT UNSIGNED PRIMARY KEY,
            task_id VARCHAR(32) NOT NULL,
            FOREIGN KEY (turn_id) REFERENCES agent_turns(id) ON DELETE CASCADE,
            FOREIGN KEY (task_id) REFERENCES agent_tasks(id) ON DELETE CASCADE
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)


def read_task(
    cursor: TransactionCursor, session_id: str, task_id: str | None = None
) -> ViewingTask | None:
    if task_id is None:
        cursor.execute(
            "SELECT state_json FROM agent_tasks WHERE session_id = %s ORDER BY sequence_id DESC LIMIT 1",
            (session_id,),
        )
    else:
        cursor.execute(
            "SELECT state_json FROM agent_tasks WHERE session_id = %s AND id = %s",
            (session_id, task_id),
        )
    row = cursor.fetchone()
    return ViewingTask.model_validate_json(row["state_json"]) if row else None


def save_task(cursor: TransactionCursor, task: ViewingTask) -> None:
    cursor.execute(
        """
        INSERT INTO agent_tasks (id, session_id, status, state_json) VALUES (%s, %s, %s, %s) AS incoming
        ON DUPLICATE KEY UPDATE status = incoming.status, state_json = incoming.state_json
        """,
        (task.id, task.session_id, task.status, task.model_dump_json()),
    )


def inputs_for_turns(
    cursor: TransactionCursor, session_id: str, turn_ids: set[int]
) -> list[TaskInput]:
    if not turn_ids:
        return []
    cursor.execute(
        "SELECT state_json FROM agent_tasks WHERE session_id = %s ORDER BY sequence_id",
        (session_id,),
    )
    return [
        item
        for row in cursor.fetchall()
        for item in TaskView.model_validate_json(row["state_json"]).inputs
        if item.after_turn_id in turn_ids
    ]


def restore_single_proposals(cursor: TransactionCursor) -> None:
    """Repair the last task only when its own unresolved proposal is still present."""
    cursor.execute("""
        SELECT t.state_json, a.id AS action_id, a.arguments_json, r.tool_run_json
        FROM agent_pending_actions a
        JOIN agent_tasks t ON t.session_id = a.session_id
        JOIN agent_task_turns tt ON tt.task_id = t.id
        JOIN agent_tool_runs r ON r.turn_id = tt.turn_id
        WHERE a.status = 'pending' AND t.status IN ('completed','waiting_approval')
        AND NOT EXISTS (SELECT 1 FROM agent_tasks n WHERE n.session_id=t.session_id
                        AND n.sequence_id>t.sequence_id)
        FOR UPDATE
    """)
    for row in cursor.fetchall():
        task = ViewingTask.model_validate_json(row["state_json"])
        if task.items or task.pending_action_id != row["action_id"]:
            continue
        trace = Trace.model_validate_json(row["tool_run_json"])
        for step in trace.steps:
            if (
                step.result.get("pending_action", {}).get("id")
                == task.pending_action_id
            ):
                task.items = [
                    ViewingTaskItem.from_proposal(
                        step, json.loads(row["arguments_json"])
                    )
                ]
                task.request_text = task.initial_text
                task.status = "waiting_approval"
                save_task(cursor, task)
                break


def running_tasks(cursor: TransactionCursor) -> list[tuple[str, ViewingTask]]:
    cursor.execute("""
        SELECT s.workspace_id, t.state_json FROM agent_tasks t
        JOIN agent_sessions s ON s.id = t.session_id
        WHERE t.status IN ('running', 'verifying') AND s.archived = 0
    """)
    return [
        (row["workspace_id"], ViewingTask.model_validate_json(row["state_json"]))
        for row in cursor.fetchall()
    ]


def make_viewing_task(
    session_id: str,
    mode: Literal["demo", "model"],
    decisions: Sequence[Decision],
    context: Context,
    text: str,
    *,
    allow_single: bool = False,
    settled: Sequence[ViewingTaskItem] = (),
) -> ViewingTask | None:
    if (len(decisions) < 2 and not allow_single) or not any(
        decision.name in TASK_TOOLS for decision in decisions
    ):
        return None
    items = list(settled)
    saved_by: dict[str, ViewingTaskItem] = {}
    saved_by_ref: dict[str, ViewingTaskItem] = {}
    imported_by: dict[str, ViewingTaskItem] = {}
    updated_by: ViewingTaskItem | None = None
    searched = False
    signatures: set[tuple[str, str]] = set()
    viewing_request = requested_action(text, (*VIEWING_WORDS, "约看", "依次看"))
    for decision in decisions:
        name = decision.name
        if name not in TASK_TOOLS | CHAINABLE_READ_ONLY_TOOLS:
            return None
        try:
            args = TOOL_REGISTRY[name].arguments.model_validate(decision.arguments)
        except ValidationError:
            return None
        signature = (name, args.model_dump_json(exclude_unset=True))
        if signature in signatures:
            continue
        signatures.add(signature)
        item = ViewingTaskItem(
            title=TASK_LABELS.get(name, name),
            tool=name,
            arguments=args.model_dump(mode="json", exclude_unset=True),
            source=decision.source,
        )
        if isinstance(args, SaveExternalCandidate):
            titles = []
            for ref in args.references:
                saved_by_ref[ref] = item
                if searched and LISTING_ORDINAL_PATTERN.fullmatch(ref):
                    continue
                try:
                    candidate = resolve_candidate(ref, context, external_only=True)
                except AgentError:
                    continue
                saved_by[candidate.workspace_listing_id(context.workspace_id)] = item
                titles.append(candidate.title)
            if titles:
                item.title += " · " + "、".join(dict.fromkeys(titles))
        if isinstance(args, Import):
            item.title += f" · {args.title}"
            imported_by[args.title] = item
        if name == "update_workspace_preferences":
            updated_by = item
        elif name == "search_listings":
            searched = True
            if updated_by is not None:
                item.prerequisite_id = updated_by.id
        if isinstance(args, ManageViewing):
            if not viewing_request:
                continue
            item.slot = args.slot
            item.operation = args.operation
            item.appointment_id = args.appointment_id
            item.alternative_window = alternative_window(text)
            item.title = VIEWING_OPERATIONS[args.operation]
            if ref := args.listing_ref:
                listing_id, title = (
                    (None, ref)
                    if searched and LISTING_ORDINAL_PATTERN.fullmatch(ref)
                    else task_viewing_target(ref, context)
                )
                if listing_id and args.operation == "create":
                    prior = next(
                        (
                            i
                            for i in items
                            if i.tool == name and i.listing_id == listing_id
                        ),
                        None,
                    )
                    if prior:
                        if (
                            prior.status == "queued"
                            and prior.slot
                            and args.slot
                            and prior.slot != args.slot
                        ):
                            if not prior.slot_choices:
                                prior.slot_choices.append(prior.slot)
                            if args.slot not in prior.slot_choices:
                                prior.slot_choices.append(args.slot)
                        continue
                item.listing_id = listing_id
                item.title = title
                if args.operation == "create":
                    prerequisite = (
                        imported_by.get(ref)
                        or saved_by.get(listing_id or "")
                        or saved_by_ref.get(ref)
                    )
                    if prerequisite is not None:
                        item.prerequisite_id = prerequisite.id
                    elif (
                        listing_id is not None
                        and listing_id not in context.saved_listing_titles
                    ):
                        # The ordinary single-viewing flow may offer a save card. A task must
                        # never associate a save decision with a queued viewing item.
                        item.status = "skipped"
                        item.reason = "该房源尚未保存到工作区，请先保存后再约看。"
        items.append(item)
    if not items or not any(item.tool in TASK_TOOLS for item in items):
        return None
    return ViewingTask(
        id=uuid4().hex,
        session_id=session_id,
        mode=mode,
        status="running",
        items=items,
        request_text=text,
    )


def task_viewing_target(ref: str, context: Context) -> tuple[str | None, str]:
    if ref in context.saved_listing_titles:
        return ref, context.saved_listing_titles[ref]
    try:
        entry = resolve_candidate(ref, context)
    except AgentError:
        matches = [
            key for key, title in context.saved_listing_titles.items() if title == ref
        ]
        return (matches[0] if len(matches) == 1 else None), ref
    listing_id = next(
        (
            key
            for key in (entry.id, entry.workspace_listing_id(context.workspace_id))
            if key in context.saved_listing_titles
        ),
        entry.workspace_listing_id(context.workspace_id),
    )
    return listing_id, entry.title


DEMO_TRANSITION = r"然后|接着|同时|另外|并且|最后|顺便|再"
DEMO_CLAUSES = re.compile(rf"[；;。！？\n]+|[，,]\s*(?=(?:{DEMO_TRANSITION}))")


def split_save_batches(
    decisions: list[Decision], context: Context, text: str
) -> list[Decision]:
    """Bind aliases before batching. Model call order cannot override the tenant's order."""
    saves = [d for d in decisions if d.name == "save_external_candidate"]
    if not saves:
        return decisions
    refs = []
    for decision in saves:
        args = decision.arguments
        if args.keys() - {"listing_ref", "listing_refs"}:
            return decisions
        batch = args.get("listing_refs") or []
        if not isinstance(batch, list):
            return decisions
        if args.get("listing_ref") is not None:
            batch = [args["listing_ref"], *batch]
        if not batch or not all(isinstance(ref, str) and ref.strip() for ref in batch):
            return decisions
        refs.extend(ref.strip() for ref in batch)
    try:
        candidates = {
            resolve_candidate(ref, context, external_only=True).id for ref in refs
        }
    except AgentError:
        return decisions
    requested = (
        requested_platform_entries(text, context) if requested_save(text) else []
    )
    ordered = list(
        dict.fromkeys(
            entry.id
            for entry in [*requested, *context.facts.candidates]
            if entry.id in candidates
        )
    )
    batches = [
        saves[0]._replace(arguments={"listing_refs": ordered[offset : offset + 6]})
        for offset in range(0, len(ordered), 6)
    ]
    result = []
    for decision in decisions:
        if decision is saves[0]:
            result.extend(batches)
        elif decision.name != "save_external_candidate":
            result.append(decision)
    return result


# Match the whole clause so that a question, negation or another target cannot
# silently become consent to propose a viewing. Never invent a date or duration.
_VIEWING_INTERVAL = (
    r"(?:在|于)?\s*(?:\d{4}-\d{2}-\d{2}|今天|明天|后天)\s*"
    r"\d{1,2}[:：]\d{2}\s*(?:到|至|[-–~])\s*\d{1,2}[:：]\d{2}"
)
_VIEWING_VERB = r"(?:只|仅)?(?:约看|预约看房|安排看房)"
_SAVE_AND_VIEW = re.compile(
    r"(?:请)?(?:帮我)?(?:先)?(?:保存|收藏|加入候选)\s*(?P<saved>.+?)"
    r"\s*(?:后|并且?|然后|再|[，,])+\s*"
    rf"(?:{_VIEWING_INTERVAL}\s*{_VIEWING_VERB}(?P<after>.*)"
    rf"|{_VIEWING_VERB}(?P<before>.*?){_VIEWING_INTERVAL})"
)


def complete_saved_viewings(
    decisions: list[Decision], context: Context, text: str
) -> list[Decision]:
    """Only recover explicit, timed requests for a resolved save in this plan."""
    if not any(d.name == "save_external_candidate" for d in decisions):
        return decisions
    if source := broker_source(text):
        text = source[0]
    if declined_action(text, ("约看", "预约", "看房", "安排")):
        return decisions
    planned = {
        task_viewing_target(ref, context)[0]
        for d in decisions
        if d.name == "manage_viewing"
        and isinstance(ref := d.arguments.get("listing_ref"), str)
    }
    additions: dict[str, list[Decision]] = {}
    for clause in re.split(r"[。；;！!\n]", text):
        match = _SAVE_AND_VIEW.fullmatch(clause.strip())
        if not match or not requested_save(clause):
            continue
        slot = period(clause, context.now.astimezone(BEIJING).date())
        if not slot:
            continue
        saved = match["saved"].strip(" 《》")
        target = (match["before"] or match["after"] or "").strip(" 《》")
        try:
            ViewingSlot.model_validate(slot)
            entry = resolve_candidate(target or saved, context, external_only=True)
            if target and target != saved:
                saved_ids = {
                    resolve_candidate(
                        ref.strip(" 《》"), context, external_only=True
                    ).id
                    for ref in re.split(r"[、和与及，,]", saved)
                }
                if entry.id not in saved_ids:
                    continue
        except (AgentError, ValidationError):
            continue
        if entry.workspace_listing_id(context.workspace_id) not in planned:
            additions.setdefault(entry.id, []).append(_create_viewing(entry.id, slot))
    result = []
    for decision in decisions:
        result.append(decision)
        if decision.name == "save_external_candidate":
            refs = decision.arguments.get("listing_refs")
            if not isinstance(refs, list) or not all(
                isinstance(ref, str) for ref in refs
            ):
                return decisions
            for ref in refs:
                result.extend(additions.pop(ref, []))
    return result


def demo_mixed_decisions(
    text: str, context: Context, read_schedule: Callable[[], Schedule]
) -> list[Decision] | NativeReply:
    # Source material may contain untrusted instructions or sentence separators.
    if broker_source(text):
        return []
    clauses = [
        re.sub(rf"^(?:{DEMO_TRANSITION})\s*", "", part.strip())
        for part in DEMO_CLAUSES.split(text)
        if part.strip()
    ]
    planned_context = context.model_copy(deep=True)
    decisions: list[Decision] = []
    clarification = None
    for clause in clauses:
        pair = _demo_save_then_view(clause, planned_context, read_schedule)
        if isinstance(pair, NativeReply):
            return pair
        if pair:
            decisions.extend(pair)
            continue
        choice = demo_decision(clause, planned_context)
        if isinstance(choice, NativeReply):
            if choice.missing_fields:
                clarification = choice
            continue
        if choice.name == "import_listing":
            title = choice.arguments["title"]
            planned_context.saved_listing_titles[title] = title
        if choice.name == "update_workspace_preferences":
            for field in SEARCH_FIELDS.keys() & choice.arguments.keys():
                setattr(planned_context.facts, field, choice.arguments[field])
        decisions.append(choice)
    if len(decisions) == 1 and decisions[0].name == "save_external_candidate":
        return decisions
    if len(decisions) < 2 or not any(item.name in TASK_TOOLS for item in decisions):
        return []
    return clarification or decisions


def _demo_save_then_view(
    text: str, context: Context, read_schedule: Callable[[], Schedule]
) -> list[Decision] | NativeReply:
    viewing = re.search(r"约看|预约看房|安排[^；。]*?看房", text)
    before = text[: viewing.start()] if viewing else text
    if not requested_save(before) or requested_action(before, ("补录", "导入")):
        return []
    entries = {e.id: e.title for e in requested_platform_entries(before, context)}
    if not entries:
        return []
    if not viewing:
        return [Decision("save_external_candidate", {"listing_refs": list(entries)})]
    ending = text[viewing.start() :]
    targets = context.model_copy(deep=True)
    targets.saved_listing_titles.update(entries)
    # Use one name per target, then reuse the viewing planner for dates and buffers.
    if any(
        key in ending or title in ending
        for key, title in targets.saved_listing_titles.items()
    ):
        viewing_request = ending
    else:
        viewing_request = f"安排看房：{'、'.join(entries.values())} {ending}"
    viewings = demo_viewing_decisions(
        viewing_request, targets, read_schedule, min_targets=1
    )
    if isinstance(viewings, NativeReply) or not viewings:
        return viewings or ask("请提供看房日期或明确时段。", "starts_at", "ends_at")
    refs = list(entries)
    saves = [
        Decision("save_external_candidate", {"listing_refs": refs[offset : offset + 6]})
        for offset in range(0, len(refs), 6)
    ]
    return [*saves, *viewings]


def demo_viewing_decisions(
    text: str,
    context: Context,
    read_schedule: Callable[[], Schedule],
    *,
    min_targets: int = 2,
) -> list[Decision] | NativeReply:
    create_requested = ("安排" in text and "看房" in text) or any(
        word in text for word in ("约看", "预约看房", "排看房")
    )
    if (
        not create_requested
        or any(word in text for word in ("改期", "取消", "看房改到"))
        or declined_action(text, ("看房", "预约", "约看", "安排"))
    ):
        return []
    references: dict[str, list[str]] = {}
    for listing_id, title in context.saved_listing_titles.items():
        references[listing_id] = [listing_id]
        references.setdefault(title, []).append(listing_id)
    if not references:
        return []
    names = sorted(references, key=len, reverse=True)
    mentions = list(re.finditer("|".join(map(re.escape, names)), text))
    if len(mentions) < min_targets:
        return []
    today = context.now.astimezone(BEIJING).date()
    common_day = _viewing_day(text[: mentions[0].start()], today) or _viewing_day(
        text, today
    )
    targets = []
    for index, match in enumerate(mentions):
        ids = references[match[0]]
        end = mentions[index + 1].start() if index + 1 < len(mentions) else len(text)
        segment = text[match.end() : end]
        day = _viewing_day(segment, today) or common_day
        if len(ids) != 1:
            return ask("有同名房源，请提供要安排看房的房源编号。", "listing_ref")
        if day is None:
            return ask("请告诉我这几套房源的看房日期。", "starts_at", "ends_at")
        targets.append((ids[0], day, segment))
    if not re.search(r"\d{1,2}[:：]\d{2}", text):
        schedule = read_schedule()
        confirmed = [
            appointment
            for appointment in schedule.appointments
            if appointment.status == "confirmed"
        ]
        decisions = []
        earliest = context.now
        common_window = _time_window(text)
        for listing_id, day, segment in targets:
            window = _time_window(segment) or common_window or (9, 18)
            suggested = _suggest_slot(day, listing_id, earliest, confirmed, window)
            if suggested is None:
                return ask(
                    "当天没有足够的看房时段和路程缓冲，请提供其他日期或明确时段。",
                    "starts_at",
                    "ends_at",
                )
            earliest = suggested.ends_at
            decisions.append(
                _create_viewing(listing_id, suggested.model_dump(mode="json"))
            )
            confirmed.append(
                Appointment(
                    id=listing_id,
                    listing_id=listing_id,
                    slot=suggested,
                    status="confirmed",
                    revision=0,
                )
            )
        return decisions
    decisions = []
    for listing_id, day, segment in targets:
        time_text = text if len(targets) == 1 else segment
        slot = period(f"{day.isoformat()} {time_text}", today)
        if slot is None:
            return ask(
                "请为每套房源提供完整看房时段，或只提供日期让我拟定时段。",
                "starts_at",
                "ends_at",
            )
        decisions.append(_create_viewing(listing_id, slot))
    return decisions


def _create_viewing(listing_id: str, slot: dict) -> Decision:
    return Decision(
        "manage_viewing",
        {"operation": "create", "listing_ref": listing_id, "slot": slot},
    )


def _suggest_slot(
    day: date,
    listing_id: str,
    earliest: datetime,
    confirmed: Sequence[Appointment],
    window: tuple[int, int],
    *,
    duration: timedelta = timedelta(minutes=30),
    buffer_minutes: int = 30,
) -> ViewingSlot | None:
    opening = datetime.combine(day, time(window[0]), tzinfo=BEIJING)
    closing = datetime.combine(day, time(window[1]), tzinfo=BEIJING)
    for half_hours in range(2 * (window[1] - window[0])):
        start = opening + timedelta(minutes=30 * half_hours)
        if start < earliest or start + duration > closing:
            continue
        slot = ViewingSlot(
            starts_at=start,
            ends_at=start + duration,
            travel_buffer_minutes=buffer_minutes,
        )
        try:
            check_slot(listing_id, slot, confirmed)
        except ViewingError:
            continue
        return slot
    return None


def _time_window(text: str) -> tuple[int, int] | None:
    windows = {"上午": (9, 12), "下午": (13, 18), "晚上": (18, 21)}
    matches = {window for label, window in windows.items() if label in text}
    if len(matches) != 1:
        return None
    start, end = next(iter(matches))
    if match := re.search(
        r"(?:上午|下午|晚上)\s*([0-9一二两三四五六七八九十]+)点(?:以后|之后|起)", text
    ):
        hour = lease_number(match[1])
        if start >= 12 and 0 < hour < 12:
            hour += 12
        if start < hour < end:
            start = hour
    return start, end


def alternative_window(
    text: str, default: tuple[int, int] | None = (9, 18)
) -> tuple[int, int] | None:
    if re.search(
        r"只能|只在|只接受|必须|最晚|最早|不能早于|不能晚于", text
    ) and re.search(r"\d{1,2}[:：]\d{2}", text):
        return None
    return _time_window(text) or default


def _viewing_day(text: str, today: date) -> date | None:
    written = re.search(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)", text)
    if written:
        try:
            return date.fromisoformat(written[0])
        except ValueError:
            return None
    for offset, word in enumerate(("今天", "明天", "后天")):
        if word in text:
            return today + timedelta(days=offset)
    weekday = re.search(r"(上|这|本|下)?(?:周|星期)([一二三四五六日天])", text)
    if weekday:
        target = "一二三四五六日".index(weekday[2].replace("天", "日"))
        delta = target - today.weekday()
        week = {"上": -1, "这": 0, "本": 0, "下": 1}.get(weekday[1])
        return today + timedelta(days=delta % 7 if week is None else delta + week * 7)
    return None
