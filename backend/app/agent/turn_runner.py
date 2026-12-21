"""Run a single session turn and coordinate its tools and transaction."""

import json
import logging
import re
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import date
from threading import Event
from time import perf_counter
from typing import TypedDict

from pydantic import ValidationError

from app.agent import approvals, store
from app.agent.context import (
    CONTINUE,
    DISTRICT_CONFIRMATION_GUIDANCE,
    SNAPSHOT_GUIDANCE,
    WAITING_INPUT_SUFFIX,
    append_step_messages,
    prompt_candidates,
)
from app.agent.errors import (
    AgentError,
    TurnCancellation,
    TurnCancelled,
    check_cancelled,
)
from app.agent.models import (
    SEARCH_FIELDS,
    SESSION_CANDIDATE_LIMIT,
    ApprovalTool,
    Candidate,
    Context,
    ContextMetrics,
    Trace,
    TraceStep,
    Turn,
    TurnAttachment,
    TurnRequest,
    display_turn_text,
    without_image_data,
)
from app.agent.policy import (
    CHAINABLE_READ_ONLY_TOOLS,
    Decision,
    NativeReply,
    Tool,
    allowed_tools,
    ask,
    compound_search,
    demo_decision,
    external_intent,
    workspace_first,
    workspace_only,
)
from app.agent.search_criteria import (
    BUDGET_MENTION,
    CONTINUE_SEARCH,
    INDEPENDENT_SEARCH,
    LEASE_MENTION,
    LONG_TERM_SEARCH,
    RESTORE_BUDGET,
    SEARCH_REQUEST,
    SearchScope,
    apply_search_turn,
    ask_about_dealbreakers,
    check_dealbreaker_request,
    clarify_search_continuation,
    explicit_long_term_budget,
    lease_number,
)
from app.agent.tool_registry import (
    CITIES,
    EMPTY_REASONS,
    MEMORY_WORDS,
    READ_ONLY_TOOLS,
    TOOL_REGISTRY,
    VIEWING_SAVE_GUIDANCE,
    ReadContext,
    ToolAccess,
    WriteContext,
    broker_source,
    candidate,
    destination_for_city,
    display_slot,
    district_confirmation_reply,
    pending_district_search,
    requested_save,
    workplace_for_turn,
)
from app.agent.viewing_conflicts import (
    SLOT_CONFLICTS,
    recover_viewing_conflict,
    replace_viewing_proposal,
)
from app.agent.viewing_revision import (
    CLARIFY_REVISION,
    apply_revision,
    model_revision,
    revise_write,
    revision_prompt,
    schedule_revision,
    whole_task_window,
)
from app.agent.viewing_tasks import (
    TASK_LABELS,
    TASK_TOOLS,
    AttemptFailure,
    ViewingTask,
    ViewingTaskItem,
    complete_saved_viewings,
    demo_mixed_decisions,
    demo_viewing_decisions,
    make_viewing_task,
    read_task,
    save_task,
    split_save_batches,
    task_viewing_target,
)
from app.db import TransactionCursor
from app.integrations.listing_source_errors import ListingSourceError
from app.integrations.model import (
    AgentSettings,
    InterruptedModelStream,
    Model,
    ModelError,
    ModelProtocolError,
    ToolOutputError,
)
from app.rental import listings, viewings, workspaces
from app.rental.commute import MapProvider
from app.rental.districts import extract_district_from_text, normalize_district

MAX_AGENT_STEPS = 12
logger = logging.getLogger(__name__)
SEARCH_TOOLS = {"search_listings"}
MERGED_LIST_FIELDS = (
    "external_matches",
    "source_statuses",
    "matches",
    "items",
    "citations",
    "risk_notes",
    "ids",
    "listing_ids",
    "listings",
    "snapshot_fallback_ids",
)
APPROVAL_COMMANDS = {
    "批准": True,
    "同意": True,
    "确认执行": True,
    "拒绝": False,
    "取消操作": False,
}
TEMPORARY_WORKPLACE = re.compile(
    r"(?:临时|暂时|本次|这次|本轮|本周|这周)[^，。！？；\n]{0,12}(?:在|去|办公|上班|工作|通勤)"
)


def _direct_conditions_text(text: str) -> str:
    # Scope comparisons and examples to the current search.
    return "。".join(
        sentence
        for sentence in re.split(r"[。！？!?；;\n]", text)
        if not re.search(r"如果|假如|假设|比如|例如", sentence)
    )


def apply_input_conditions(context: Context, update: str) -> str:
    conditions = _direct_conditions_text(update)
    city = next((name for name in CITIES if name in conditions), None)
    apply_search_turn(
        context,
        conditions,
        city=city,
        destination=workplace_for_turn(conditions, context),
    )
    return conditions


def _stated_search_fields(text: str, values: dict) -> dict:
    # Only conditions explicitly supplied in this turn may be shared between calls.
    stated = {}
    if (city := values.get("city")) and (
        city.removesuffix("市") or city
    ).casefold() in text.casefold():
        stated["city"] = city
    if budget := values.get("max_monthly_rent_cny"):
        joined = re.sub(r"(?<=\d)[,，](?=\d{3}(?!\d))", "", text)
        if any(
            (match[1] or match[2]).lstrip("0") == str(budget)
            for match in BUDGET_MENTION.finditer(joined)
        ):
            stated["max_monthly_rent_cny"] = budget
    if (months := values.get("lease_months")) and (
        any(lease_number(match[1]) == months for match in LEASE_MENTION.finditer(text))
        or (months == 6 and re.search(r"(?:租|租期|住)\s*半年", text))
    ):
        stated["lease_months"] = months
    return stated


def decide_turn(
    text: str,
    context: Context,
    messages: list[dict],
    tools: dict[str, Tool],
    model: Model | None,
    *,
    attachments: Sequence[TurnAttachment] = (),
) -> Decision | NativeReply:
    if model is None:
        if attachments:
            return ask(
                "演示模式无法识别图片，请粘贴房源原文或在模型模式下重试。"
                "可先核对最短租期、押金、管理费和退租扣款条件。"
            )
        return demo_decision(text, context)
    try:
        return model.choose(
            messages, tools, **({"attachments": attachments} if attachments else {})
        )
    except ToolOutputError:
        if fallback := _comparison_fallback(text, context):
            return fallback
        raise


def _comparison_fallback(text: str, context: Context) -> Decision | None:
    if len(context.facts.candidates) >= 2 and re.fullmatch(
        r"比较前两套(?:[，,]\s*通勤到\s*[\w\s·-]+)?[。！!]?", text.strip()
    ):
        decision = demo_decision(text, context)
        if isinstance(decision, Decision) and decision.name == "compare_listings":
            return decision._replace(source="read_only_fallback")
    return None


def _model_error(error: ModelError) -> Trace:
    code = "model_unavailable"
    if isinstance(error, ToolOutputError):
        code = "invalid_model_tool_call"
    elif isinstance(error, ModelProtocolError):
        code = "model_protocol_error"
    return Trace(
        tool="model",
        arguments={},
        status="error",
        result={"code": code},
    )


def _followup_reply(steps: list[TraceStep], text: str) -> str:
    matched_cities = {
        step.arguments.get("city") for step in steps if _search_has_matches(step)
    }
    summaries = []
    headers = set()
    listing_lines = set()
    for step in steps:
        summary = step.summary.strip()
        if step.tool in SEARCH_TOOLS and "\n" in summary:
            header, *lines = summary.splitlines()
            city = step.arguments.get("city")
            has_matches = (
                None in matched_cities
                or city in matched_cities
                or (city is None and matched_cities)
            )
            matches = step.result.get("external_matches") or step.result.get(
                "matches", []
            )
            kept = []
            for line in lines:
                if has_matches and line in (
                    *EMPTY_REASONS.values(),
                    "暂无符合条件的房源。",
                    "暂无符合条件的真实房源。",
                ):
                    continue
                if listing := re.match(r"([1-9][0-9]*)\.\s+(.*)", line):
                    index = int(listing[1]) - 1
                    identity = (
                        matches[index].get("id", listing[2])
                        if index < len(matches)
                        else listing[2]
                    )
                    if identity in listing_lines:
                        continue
                    listing_lines.add(identity)
                kept.append(line)
            if kept and header not in headers:
                kept.insert(0, header)
                headers.add(header)
            summary = "\n".join(kept)
        if summary and summary not in summaries:
            summaries.append(summary)
    if requested_save(text) and not any(
        step.tool in {"save_external_candidate", "import_listing"}
        and step.status == "ok"
        for step in steps
    ):
        summaries.append("本轮未完成保存。请重试，或在平台房源卡片上直接保存。")
    return "\n\n".join(summaries)


def _search_has_matches(step: TraceStep) -> bool:
    return step.tool in SEARCH_TOOLS and bool(
        step.result.get("matches") or step.result.get("external_matches")
    )


def _merge_trace(steps: list[TraceStep]) -> Trace:
    primary = steps[-1]
    district_request = next(
        (
            step
            for step in reversed(steps)
            if "destination_district" in step.result.get("missing", ())
        ),
        None,
    )
    result = primary.result.copy()
    if (
        primary.tool in SEARCH_TOOLS
        and result.get("code") in EMPTY_REASONS
        and (
            hit := next(
                (step for step in reversed(steps) if _search_has_matches(step)), None
            )
        )
    ):
        result["code"] = hit.result.get("code")
    for step in steps:
        for field in (
            "listing_id",
            "pending_action",
            "keyword",
            "keyword_fallback",
            "map_context",
        ):
            if field in step.result:
                result[field] = step.result[field]
    external_search = district_request or next(
        (step for step in reversed(steps) if "search_args" in step.result), None
    )
    if external_search is not None:
        for field in ("district_search", "search_args", "missing"):
            if field in external_search.result:
                result[field] = external_search.result[field]
    for field in MERGED_LIST_FIELDS:
        values = [step.result[field] for step in steps if field in step.result]
        if len(values) > 1:
            merged = {}
            for group in values:
                for item in group:
                    key = (
                        item.get("id")
                        if field in {"external_matches", "matches"}
                        else None
                    )
                    merged[key or store.encoded(item)] = item
            result[field] = list(merged.values())
        elif values:
            result[field] = values[0]
    return Trace(
        tool=primary.tool,
        arguments=primary.arguments,
        decision_source=primary.decision_source,
        status="needs_input" if district_request else primary.status,
        result=result,
        steps=steps,
    )


def _disclose_snapshot_fallbacks(reply: str, trace: Trace) -> str:
    fallback_ids = set(trace.result.get("snapshot_fallback_ids", []))
    disclosures = []
    for record in trace.result.get("listings", []):
        if record["id"] in fallback_ids:
            snapshot_date = date.fromisoformat(record["snapshot_date"])
            date_labels = (
                snapshot_date.isoformat(),
                f"{snapshot_date.year}年{snapshot_date.month}月{snapshot_date.day}日",
            )
            if not (
                any(label in reply for label in date_labels)
                and "实时核验未命中" in reply
                and "联系前请先核实在租状态" in reply
            ):
                note = listings.snapshot_fallback_note(snapshot_date)
                disclosures.append(f"{record['title']}（{note}）。")
    return "\n\n".join([reply, "\n".join(disclosures)]) if disclosures else reply


def _redact(value, attachments: Sequence[TurnAttachment]):
    if isinstance(value, str):
        return without_image_data(value, attachments)
    if isinstance(value, dict):
        return {
            without_image_data(key, attachments): _redact(item, attachments)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact(item, attachments) for item in value]
    return value


def _resolve_chat_action(
    access: WriteContext,
    session_id: str,
    context: Context,
    *,
    approve: bool,
    progress: Callable,
    cancel_event: Event | None,
) -> tuple[str, Trace]:
    pending = access.latest_pending(session_id)
    if pending is None:
        return "当前没有待审批的操作。", Trace(
            tool="direct_reply",
            arguments={},
            status="needs_input",
            result={"code": "no_pending_action"},
        )

    workspace = access.workspace(lock="update")
    facts = context.facts.model_copy(
        update={field: workspace[field] for field in SEARCH_FIELDS}, deep=True
    )

    def execute_write(tool: ApprovalTool, arguments: dict) -> dict:
        nonlocal reply
        reply, result = approvals.execute_approved(tool, arguments, facts, access)
        return result

    trace = Trace(
        tool=pending.tool, arguments={"action_id": pending.id}, decision_source="rule"
    )
    progress("tool_started", 1, tool=pending.tool)
    check_cancelled(cancel_event)
    started = perf_counter()
    reply = f"已拒绝这项操作：{pending.summary}。"
    try:
        action = access.resolve_chat_action(
            session_id,
            pending.id,
            approve=approve,
            execute=execute_write,
        )
    except TurnCancelled:
        raise
    except (
        AgentError,
        ListingSourceError,
        workspaces.WorkspaceError,
        viewings.ViewingError,
    ) as error:
        reply = str(error)
        trace.status = "blocked"
        trace.result = (
            error.detail
            if isinstance(error, viewings.ViewingError)
            else {"code": error.code}
        )
    else:
        context.facts = facts
        trace.result = (action.result or {}) | {
            "pending_action": action.model_dump(mode="json")
        }
    duration_ms = _duration_ms(started)
    trace.steps = [
        TraceStep(
            **trace.model_dump(exclude={"steps"}),
            summary=reply,
            duration_ms=duration_ms,
        )
    ]
    progress(
        "tool_finished",
        1,
        tool=trace.tool,
        status=trace.status,
        summary=reply,
        duration_ms=duration_ms,
    )
    return reply, trace


def _duration_ms(started: float) -> int:
    return max(1, round((perf_counter() - started) * 1000))


def _plain_continuation(text: str) -> bool:
    """Only a repeat search or a budget reset, with no other requested work."""
    if not (CONTINUE_SEARCH.search(text) or RESTORE_BUDGET.search(text)):
        return False
    remaining = RESTORE_BUDGET.sub("", CONTINUE_SEARCH.sub("", text))
    return not re.sub(
        r"[\s。，,！!]|帮我|请|搜索?|查|找|筛选", "", SEARCH_REQUEST.sub("", remaining)
    )


def _literal_memory(decisions: list[Decision], text: str) -> list[Decision]:
    commands = re.findall(
        rf"(?:^|[。，,])\s*(?:请)?(?:帮我)?(?:{'|'.join(MEMORY_WORDS)})\s*[:：]([^。]+)",
        text,
    )
    if len(commands) != 1:
        return decisions
    content = commands[0].strip().strip("「」“”")
    return [
        d._replace(arguments={**d.arguments, "content": content})
        if d.name == "record_workspace_memory"
        else d
        for d in decisions
    ]


def _budget_followup(
    decisions: list[Decision], text: str, context: Context
) -> list[Decision]:
    """Keep an explicit final workspace read behind its approval dependency."""
    tail = re.search(
        r"(?:^|[，,。；;])\s*(?:然后|之后|接着|再|最后)\s*(?P<negative>不要|不用|无需|先不)?"
        r"(?:只|仅)(?:在)?(?:查找?|搜索?|筛选|看|找)(?:一下)?(?:当前)?工作区(?:里|内)?(?:的)?(?:候选)?房源[。\s]*$",
        text,
    )
    first_write = next(
        (i for i, d in enumerate(decisions) if d.name in TASK_TOOLS), None
    )
    if first_write is None:
        return decisions
    prefix = text[: tail.start()] if tail else text
    updates = [
        i for i, d in enumerate(decisions) if d.name == "update_workspace_preferences"
    ]
    budget = explicit_long_term_budget(prefix)
    if not updates and budget is None:
        return decisions
    update = updates[-1] if updates else len(decisions)
    if budget is not None and budget != context.workspace_conditions.get(
        "max_monthly_rent_cny"
    ):
        field = "max_monthly_rent_cny"
        if not updates:
            decisions = [
                *decisions,
                Decision("update_workspace_preferences", {field: budget}),
            ]
        elif len(updates) == 1 and decisions[update].arguments.get(field) is None:
            proposal = decisions[update]
            decisions = decisions.copy()
            decisions[update] = proposal._replace(
                arguments={**proposal.arguments, field: budget}
            )
    if not tail:
        return decisions

    intent = LONG_TERM_SEARCH.search(prefix)
    # A read may precede the write in a parallel proposal. Keep separate
    # earlier searches only when the request actually asks for one.
    earlier = prefix[: intent.start()] if intent else prefix
    keep_prefix = not intent or SEARCH_REQUEST.search(earlier.replace("搜索", "搜"))
    plan = []
    followup = Decision("search_listings", {"scope": "workspace"})
    for i, decision in enumerate(decisions):
        if decision.name not in SEARCH_TOOLS or (keep_prefix and i < first_write):
            plan.append(decision)
        elif decision.arguments.get("scope") == "workspace":
            followup = decision
    if not tail["negative"]:
        # The approved workspace (or the unchanged current budget) owns the
        # amount, even if the planner copied a listing rent into the search.
        if budget is not None:
            args = followup.arguments.copy()
            args.pop("max_monthly_rent_cny", None)
            followup = followup._replace(arguments=args)
        plan.append(followup)
    return plan


def _step_decisions(
    decisions: list[Decision],
    tools: dict[str, Tool],
    attachments: Sequence[TurnAttachment],
) -> list[Decision]:
    if any(decision.name not in CHAINABLE_READ_ONLY_TOOLS for decision in decisions):
        decisions = decisions[:1]
    unique = {}
    for decision in decisions[:3]:
        if decision.name in tools:
            if attachments:
                decision = decision._replace(
                    arguments=_redact(decision.arguments, attachments)
                )
            unique.setdefault(_signature(decision), decision)
    return list(unique.values())


def _effective_signatures(
    batch: list[Decision], context: Context, text: str, *, district_pending: bool
) -> dict[tuple[str, str], Decision]:
    """Compare effective filters before checkpointing or starting parallel work."""
    searches = {}
    for index, decision in enumerate(batch):
        if decision.name not in SEARCH_TOOLS or (
            district_pending and _tool_scope(decision)[1] == "platform"
        ):
            continue
        try:
            values = (
                TOOL_REGISTRY[decision.name]
                .arguments.model_validate(decision.arguments)
                .model_dump()
            )
        except ValidationError:
            continue  # Preserve invalid calls for normal tool feedback.
        searches[index] = values
        if len(batch) == 1:
            continue
        # Share only conditions explicitly stated by the user in this turn.
        for field, value in _stated_search_fields(text, values).items():
            if field not in context.locked_search_fields:
                setattr(context.facts, field, value)

    unique = {}
    for index, decision in enumerate(batch):
        if values := searches.get(index):
            for field in SEARCH_FIELDS:
                if values[field] is None or field in context.locked_search_fields:
                    values[field] = getattr(context.facts, field)
            key = _signature(decision._replace(arguments=values))
        else:
            key = _signature(decision)
        unique.setdefault(key, decision)
    return unique


def _signature(decision: Decision) -> tuple[str, str]:
    return decision.name, json.dumps(decision.arguments, sort_keys=True)


def _tool_scope(decision: Decision) -> tuple[str, str | None]:
    scope = decision.arguments.get("scope") if decision.name in SEARCH_TOOLS else None
    return decision.name, scope if scope in ("workspace", "platform") else None


def _attempt_key(decision: Decision, context: Context, *, task: bool) -> str:
    name, scope = _tool_scope(decision)
    args = decision.arguments
    target: object = scope
    if task:
        if name == "manage_viewing":
            ref = args.get("listing_ref")
            listing = task_viewing_target(ref, context)[0] if ref else None
            target = [
                args.get("operation"),
                args.get("appointment_id") or listing or ref,
                listing in context.saved_listing_titles,
            ]
        elif name in SEARCH_TOOLS:
            target = [
                scope,
                args.get("providers"),
                args.get("target_district"),
                context.facts.city,
                context.facts.lease_months,
                context.facts.max_monthly_rent_cny,
            ]
        else:
            target = (
                args.get("listing_refs")
                or args.get("listing_ref")
                or args.get("title")
                or args
            )
    return json.dumps([name, target], sort_keys=True)


def _record_attempt(
    failures: dict[str, AttemptFailure], key: str, step: TraceStep
) -> None:
    if step.status == "ok" or step.result.get("pending_action"):
        failures.pop(key, None)
        return
    reason = str(step.result.get("code") or step.result.get("missing") or step.summary)
    previous, count = failures.get(key, ("", 0))[:2]
    message = step.summary
    if re.search(r"[a-z]+_[a-z]+|[a-f0-9]{32}", message):
        message = "请核对该事项的必要信息。"
    failures[key] = (reason, count + 1 if previous == reason else 1, message)
    if failures[key][1] >= 2:
        step.summary += " 同一事项连续两次因相同原因失败，已停止自动重试。"


def _search_state(context: Context, *, validate_destination: bool = False) -> dict:
    address = context.destination_address
    if validate_destination and context.facts.city:
        destination, _ = destination_for_city(context, context.facts.city)
        address = destination.address if destination else None
    return context.facts.model_dump(include=set(SEARCH_FIELDS)) | {
        "destination_address": address
    }


class _AttachmentArgs(TypedDict, total=False):
    attachments: Sequence[TurnAttachment]


@dataclass(frozen=True, slots=True)
class TurnRunner:
    settings: Callable[[], AgentSettings]
    load_for_turn: Callable[
        ..., AbstractContextManager[tuple[TransactionCursor, Context, float]]
    ]
    read_turn_request: Callable[[TransactionCursor, str, str], TurnRequest | None]
    save_turn: Callable[..., Turn]
    prepare_messages: Callable[..., tuple[list[dict], ContextMetrics]]
    decide_turn: Callable[..., Decision | NativeReply]
    get_map_provider: Callable[[], MapProvider]
    execute: Callable[..., tuple[str, Trace]]

    def run(
        self,
        session_id: str,
        token: str | None,
        text: str,
        *,
        request_id: str | None = None,
        workspace_id: str | None = None,
        exclude_listing_ids: Sequence[str] = (),
        attachments: Sequence[TurnAttachment] = (),
        on_progress: Callable[[dict], None] | None = None,
        on_delta: Callable[[str], None] | None = None,
        cancel_event: Event | None = None,
    ) -> Turn:
        started = perf_counter()
        check_cancelled(cancel_event)
        config = self.settings()
        display_text = display_turn_text(text, attachments)
        text = without_image_data(text, attachments)
        auth = {} if workspace_id is None else {"workspace_id": workspace_id}
        cancellation = (
            {"cancel_event": cancel_event} if cancel_event is not None else {}
        )

        def progress(stage: str, step: int, **fields) -> None:
            if on_progress is not None:
                on_progress({"stage": stage, "step": step, **fields})

        with self.load_for_turn(session_id, token, **auth, **cancellation) as (
            cursor,
            context,
            elapsed,
        ):
            if request_id:
                request = self.read_turn_request(cursor, session_id, request_id)
                if not request or request.text != display_text:
                    raise AgentError("turn_request_conflict", "找不到对应的请求。")
                if request.turn is not None:
                    return request.turn
                if request.status != "running":
                    raise AgentError("turn_request_closed", "这轮请求已经结束。")
            elif store.active_turn_request(cursor, session_id):
                raise store.TurnBusy()
            task = read_task(cursor, session_id)
            resuming = (
                task is not None
                and task.resume_request_id == request_id
                and request_id is not None
            )
            if not resuming:
                store.require_no_active_task(task)
                task = None
            elif task is not None:
                config = config.model_copy(update={"mode": task.mode})
            continuation = (
                [
                    item
                    for item in task.inputs
                    if item.status == "pending" and item.after_turn_id is not None
                ]
                if task is not None
                else []
            )
            updates = []
            answer = None
            if task is not None and (
                continuation or task.deferred or task.continued_turns and not task.items
            ):
                updates = [
                    item.text for item in task.inputs if item.status == "processed"
                ] + [item.text for item in continuation]
                text = "\n".join((task.initial_text, *updates))
                display_text = ""
                attachments = ()
                if continuation and continuation[-1].kind == "answer":
                    answer = continuation[-1].text
                    if task.narrow_scope:
                        task.narrowed_at = continuation[-1].sequence
                        task.narrow_scope = False
                        task.deferred.clear()
                if task.narrowed_at is not None:
                    updates = [
                        i.text
                        for i in task.inputs
                        if i.sequence >= task.narrowed_at and i.status != "unapplied"
                    ]
                    text = "\n".join(updates)

            write_access = None

            def checkpoint(
                steps: list[TraceStep],
                *,
                transaction: bool = False,
                pending: Sequence[Decision] = (),
            ) -> None:
                # Reserve calls before dispatch. Never commit an open business transaction.
                if task is None or write_access is not None:
                    return
                with store.connect() as db, db.cursor() as journal:
                    store.authorized_session(
                        journal, session_id, token, workspace_id=workspace_id, lock=True
                    )
                    saved = read_task(journal, session_id, task.id)
                    if (
                        saved is None
                        or saved.status != "running"
                        or saved.resume_request_id != request_id
                    ):
                        raise TurnCancelled()
                    saved.failures = task.failures
                    saved.checkpoint_steps = steps
                    saved.checkpoint_facts = context.facts
                    saved.transaction_started = transaction
                    saved.deferred = list(pending)
                    save_task(journal, saved)
                    db.commit()

            if task and task.checkpoint_facts is not None:
                # Restore query outputs without overriding newer workspace defaults.
                context.facts = task.checkpoint_facts.model_copy(
                    update={
                        field: getattr(context.facts, field) for field in SEARCH_FIELDS
                    }
                )

            excluded = task.exclude_listing_ids if task else exclude_listing_ids
            if excluded:
                context.excluded_candidates = [
                    candidate(row)
                    for row in listings.read_listings(
                        cursor, excluded, workspace_id=context.workspace_id
                    )
                ]
                context.facts.candidates = [
                    entry
                    for entry in context.facts.candidates
                    if not context.excluded(entry)
                ]

            if task and (task.last_turn_id or task.checkpoint_steps):
                context.resume_state = {
                    "处理结果": task.progress_notes
                    if task.narrowed_at is None
                    else [
                        note[:120] for note in task.progress_notes[-MAX_AGENT_STEPS:]
                    ],
                    "当前步骤": [s.summary for s in task.checkpoint_steps],
                    "审批和剩余事项": task.result_reply() if task.items else "",
                    "待执行": [
                        {"tool": d.name, "arguments": d.arguments}
                        for d in task.deferred
                    ],
                    "本次引导或补答": [i.text for i in continuation],
                }

            def lock_for_write() -> WriteContext:
                nonlocal write_access
                check_cancelled(cancel_event)
                if write_access is None:
                    store.lock_turn_state(
                        cursor, session_id, token, context, workspace_id=workspace_id
                    )
                    check_cancelled(cancel_event)
                    write_access = WriteContext(
                        cursor,
                        context.workspace_id,
                        map_provider_factory=self.get_map_provider,
                    )
                return write_access

            def should_replan(*, before_write: bool = False) -> bool:
                if task is None:
                    return False
                if before_write or write_access is not None:
                    lock_for_write()
                    current = read_task(cursor, session_id, task.id)
                else:
                    with (
                        store.connect() as connection,
                        connection.cursor() as read_cursor,
                    ):
                        current = read_task(read_cursor, session_id, task.id)
                if current is None or current.status != "running":
                    raise TurnCancelled()
                return any(
                    item.status == "pending" and item.after_turn_id is None
                    for item in current.inputs
                )

            check_cancelled(cancel_event)
            approval = APPROVAL_COMMANDS.get(text.strip(" \t\n。！？!?"))
            progress("planning", 1)
            check_cancelled(cancel_event)
            new_plan = None
            if task and task.transaction_started:
                # The transaction rolled back on disconnect. Its last dispatched call
                # is unknown, so require a fresh decision before doing any more work.
                metrics = ContextMetrics(
                    load_ms=elapsed,
                    sql_queries=context.load_sql_queries,
                    estimated_input_tokens=0,
                    output_reserved=0,
                )
                unfinished = [i.title for i in task.items if i.status == "queued"]
                unfinished.extend(
                    TASK_LABELS.get(d.name, d.name) for d in task.deferred
                )
                reply = f"上次执行中断，已保留可核实的进度。待处理：{'、'.join(unfinished) or '核对当前请求'}。请继续或中止本轮任务。"
                trace = (
                    _merge_trace(task.checkpoint_steps)
                    if task.checkpoint_steps
                    else NativeReply(reply, "rule").trace()
                )
                task.status = "waiting_continue"
                task.question = reply
            elif task is not None and (
                task.revision_text is not None
                or task.items
                and not continuation
                or answer
                and task.conflicting_item()
            ):
                plan = None
                revision = task.revision_text
                if revision is not None and continuation:
                    revision = "\n".join(
                        (revision, *(item.text for item in continuation))
                    )
                metrics = ContextMetrics(
                    load_ms=elapsed,
                    sql_queries=context.load_sql_queries,
                    estimated_input_tokens=0,
                    output_reserved=0,
                )
                if revision is not None and config.mode == "model":
                    plan, metrics = self._plan_viewing_revision(
                        task.model_copy(update={"revision_text": revision}),
                        context,
                        config,
                        metrics,
                        cancel_event,
                        progress,
                        on_delta,
                    )
                checkpoint([], transaction=True)
                lock_for_write()
                current = read_task(cursor, session_id, task.id)
                if current is None or current.resume_request_id != request_id:
                    raise AgentError("turn_request_closed", "这轮请求已经结束。")
                task = current
                task.revision_text = revision
                if answer and revision is None:
                    task.choose_slot(answer, context.now)
                if should_replan(before_write=True):
                    reply, trace = "", NativeReply("", "rule").trace()
                else:
                    clarification = ""
                    recovery_note = ""
                    if (
                        revision is not None
                        and task.revision_target().tool != "manage_viewing"
                    ):
                        clarification = revise_write(task, context, plan)
                    elif revision is not None:
                        schedule = lock_for_write().schedule()
                        if config.mode == "demo" or whole_task_window(revision):
                            items, clarification = schedule_revision(
                                task, schedule, context.now
                            )
                        elif isinstance(plan, list):
                            items, clarification = model_revision(
                                task, plan, schedule, context.now
                            )
                        else:
                            items, clarification = [], plan or CLARIFY_REVISION
                        if not clarification:
                            apply_revision(task, items)
                    elif any(item.approval_failure for item in task.items):
                        recovery_note = recover_viewing_conflict(
                            task, lock_for_write().schedule(), context.now
                        )
                    if clarification:
                        reply, trace = (
                            clarification,
                            ask(clarification, "viewing_revision").trace(),
                        )
                    else:
                        reply, trace = self._advance_viewing_task(
                            task,
                            context,
                            lock_for_write,
                            progress,
                            cancel_event,
                            text="重排看房预约" if revision is not None else "",
                        )
                        if recovery_note:
                            reply = f"{recovery_note}\n\n{reply}"
            elif approval is not None and not attachments:
                _, metrics = self.prepare_messages(
                    context,
                    text,
                    {},
                    config.context_tokens,
                    config.output_tokens,
                    elapsed,
                )
                if config.mode == "demo":
                    reply, trace = _resolve_chat_action(
                        lock_for_write(),
                        session_id,
                        context,
                        approve=approval,
                        progress=progress,
                        cancel_event=cancel_event,
                    )
                else:
                    reply = "请在对应的待审批操作卡片上选择批准或拒绝。"
                    trace = Trace(
                        tool="direct_reply",
                        arguments={},
                        decision_source="rule",
                        status="needs_input",
                        result={"code": "approval_card_required"},
                    )
            else:
                reply, trace, metrics, new_plan = self._run_planned_turn(
                    session_id,
                    request_id,
                    text,
                    display_text,
                    context,
                    config,
                    elapsed,
                    allow_viewing_task=workspace_id is not None,
                    attachments=attachments,
                    progress=progress,
                    on_delta=on_delta,
                    cancel_event=cancel_event,
                    lock_for_write=lock_for_write,
                    should_replan=should_replan,
                    updates=updates,
                    answer=answer,
                    active_task=task,
                    checkpoint=checkpoint,
                    settled_viewings=tuple(
                        item for item in task.items if item.status != "queued"
                    )
                    if task is not None
                    else (),
                )

            lock_for_write()
            check_cancelled(cancel_event)
            if task is not None:
                current = read_task(cursor, session_id, task.id)
                if current is None or current.status != "running":
                    raise TurnCancelled()
                if new_plan is not None:
                    task.request_text = new_plan.request_text
                    task.items = new_plan.items
                    task.status = new_plan.status
                    task.question = new_plan.question
                    task.failures = new_plan.failures
                    task.pending_action_id = new_plan.pending_action_id
                if not task.items and task.status == "running":
                    task.progress_notes.extend(
                        dict.fromkeys(s.summary for s in trace.steps)
                    )
                task.transaction_started = False
                task.checkpoint_steps = []
                task.checkpoint_facts = None
                task.inputs = current.inputs
                consumed = {item.id for item in continuation}
                for item in task.inputs:
                    if item.id in consumed:
                        item.status = "processed"
                remains = any(item.status == "pending" for item in task.inputs)
                if task.status == "running" and remains:
                    # The next inference must account for the whole steering batch.
                    task.deferred.clear()
                    if isinstance(cancel_event, TurnCancellation):
                        cancel_event.defer_completion()
                    return self.save_turn(
                        cursor,
                        session_id,
                        context,
                        display_text,
                        reply,
                        config.mode,
                        trace,
                        metrics,
                        started_at=started,
                        task=task,
                    )
                if task.status == "running":
                    action = trace.result.get("pending_action")
                    if action and action["status"] == "pending":
                        proposal = lock_for_write().proposal
                        assert proposal is not None
                        step = next(
                            s for s in trace.steps if s.result.get("pending_action")
                        )
                        task.items = [
                            *(i for i in task.items if i.status != "queued"),
                            ViewingTaskItem.from_proposal(step, proposal.arguments),
                        ]
                        task.request_text = text
                        task.status = "waiting_approval"
                        task.pending_action_id = action["id"]
                    elif (
                        trace.result.get("followup_error") == "context_budget_exceeded"
                    ):
                        task.status = "waiting_input"
                        task.narrow_scope = True
                        task.question = "当前任务超出上下文预算，已保留进度。请缩小范围，说明接下来要处理的事项和必要条件。"
                        reply = task.question
                    elif task.deferred:
                        remaining_titles = [
                            TASK_LABELS.get(d.name, d.name) for d in task.deferred
                        ]
                        reply = pause_task(task, trace.steps, remaining_titles)
                    elif trace.status == "needs_input" and (
                        trace.result.get("missing_fields")
                        or trace.result.get("missing")
                    ):
                        task.status = "waiting_input"
                        task.question = reply
                    else:
                        task.status = "completed"
                task.resume_request_id = None
            else:
                task = new_plan
            task_args = {"task": task} if task is not None else {}
            return self.save_turn(
                cursor,
                session_id,
                context,
                display_text,
                reply,
                config.mode,
                trace,
                metrics,
                request_id,
                started_at=started,
                **task_args,
            )

    def _plan_viewing_revision(
        self,
        task: ViewingTask,
        context: Context,
        config: AgentSettings,
        metrics: ContextMetrics,
        cancel_event: Event | None,
        progress: Callable[..., None],
        on_delta: Callable[[str], None] | None,
    ) -> tuple[list[Decision] | str, ContextMetrics]:
        model = Model(
            config, prompt_cache_scope=(context.workspace_id, task.session_id)
        )
        schedule = ReadContext(workspace_id=context.workspace_id).schedule()
        text = revision_prompt(task, schedule)
        tool = task.revision_target().tool
        tools = {tool: allowed_tools(text, mode="model")[tool]}
        try:
            messages, metrics = self.prepare_messages(
                context,
                text,
                tools,
                config.context_tokens,
                config.output_tokens,
                metrics.load_ms,
                model=model,
            )
            outcome = model.choose_many(
                messages,
                tools,
                cancel_event=cancel_event,
                on_delta=on_delta,
                on_reply_reset=lambda: progress("planning", 1, reset_reply=True),
            )
        except ModelError as error:
            return str(error), metrics
        except AgentError as error:
            if isinstance(error, TurnCancelled):
                raise
            return str(error), metrics
        _record_usage(metrics, model)
        if isinstance(outcome, NativeReply):
            if on_delta:
                progress("planning", 1, reset_reply=True)
            return (
                CLARIFY_REVISION if tool == "manage_viewing" else outcome.text
            ), metrics
        return outcome, metrics

    def _run_planned_turn(
        self,
        session_id: str,
        request_id: str | None,
        text: str,
        display_text: str,
        context: Context,
        config: AgentSettings,
        elapsed: float,
        *,
        allow_viewing_task: bool,
        attachments: Sequence[TurnAttachment],
        progress: Callable[..., None],
        on_delta: Callable[[str], None] | None,
        cancel_event: Event | None,
        lock_for_write: Callable[[], WriteContext],
        should_replan: Callable[..., bool],
        updates: Sequence[str],
        answer: str | None,
        active_task: ViewingTask | None,
        checkpoint: Callable[..., None],
        settled_viewings: Sequence[ViewingTaskItem],
    ) -> tuple[str, Trace, ContextMetrics, ViewingTask | None]:
        model = (
            Model(config, prompt_cache_scope=(context.workspace_id, session_id))
            if config.mode == "model"
            else None
        )
        image_args: _AttachmentArgs = (
            {"attachments": attachments} if attachments else {}
        )
        search_text = answer if answer and context.facts.search_clarification else text
        text, clarification = clarify_search_continuation(
            context, search_text, same_task=bool(updates)
        )
        missing_field = "search_continuation"
        if clarification is None:
            exception_text = (
                answer if answer and context.facts.dealbreaker_confirmation else text
            )
            text, clarification = check_dealbreaker_request(context, exception_text)
            missing_field = "dealbreaker_confirmation"
        tools = allowed_tools(text, mode=config.mode)
        stated_text = _direct_conditions_text(text)
        if source := broker_source(stated_text):
            stated_text = source[0]
        previous_search_state = _search_state(context)
        detected_dest = workplace_for_turn(stated_text, context)
        if clarification is None:
            city = next((name for name in CITIES if name in stated_text), None)
            apply_search_turn(
                context, stated_text, city=city, destination=detected_dest
            )
            for update in updates:
                conditions = apply_input_conditions(context, update)
                if re.search(r"不限(?:区域|区县|区)|全城找房", conditions):
                    context.task_district = None
                district_request_text = re.search(
                    r"(?:只|仅)(?:看|找|考虑)\s*([^，,。！？；、]+)", conditions
                )
                if (
                    context.facts.city
                    and district_request_text
                    and (
                        normalized := extract_district_from_text(
                            context.facts.city, district_request_text[1]
                        )
                    )
                ):
                    context.task_district = normalized
            if updates:
                effective = context.facts
                context.facts.candidates = [
                    entry
                    for entry in effective.candidates
                    if (effective.city is None or entry.city == effective.city)
                    and (
                        effective.max_monthly_rent_cny is None
                        or entry.monthly_rent_cny <= effective.max_monthly_rent_cny
                    )
                    and (
                        context.task_district is None
                        or normalize_district(entry.city, entry.district or "")
                        == context.task_district
                    )
                    and (
                        effective.lease_months is None
                        or (
                            entry.min_lease_months is not None
                            and entry.min_lease_months <= effective.lease_months
                        )
                    )
                ]
        original_destination = context.destination_address
        temporary_destination = bool(
            detected_dest and TEMPORARY_WORKPLACE.search(stated_text)
        )
        try:
            messages, metrics = self.prepare_messages(
                context,
                text,
                tools,
                config.context_tokens,
                config.output_tokens,
                elapsed,
                model=model,
                **({"task_inputs_enabled": True} if allow_viewing_task else {}),
                **image_args,
            )
        except AgentError as error:
            if active_task is None or error.code != "context_budget_exceeded":
                raise
            metrics = ContextMetrics(
                load_ms=elapsed,
                sql_queries=context.load_sql_queries,
                estimated_input_tokens=0,
                output_reserved=config.output_tokens,
                context_budget_tokens=config.context_tokens,
            )
            trace = (
                _merge_trace(active_task.checkpoint_steps)
                if active_task.checkpoint_steps
                else ask(str(error), "scope").trace()
            )
            trace.result["followup_error"] = error.code
            return str(error), trace, metrics, None
        if clarification:
            return (
                clarification,
                ask(clarification, missing_field).trace(),
                metrics,
                None,
            )
        district_request: TraceStep | None = None

        def run_step(
            decision: Decision,
            step_context: Context,
            index: int,
            *,
            parallel_group: int | None = None,
            access: ToolAccess | None = None,
        ) -> TraceStep:
            check_cancelled(cancel_event)
            started = perf_counter()
            if district_request is not None and _tool_scope(decision)[1] == "platform":
                return TraceStep(
                    tool=decision.name,
                    arguments=decision.arguments,
                    decision_source=decision.source,
                    status="blocked",
                    result={"code": "destination_district_required"},
                    summary=district_request.summary,
                    duration_ms=_duration_ms(started),
                    parallel_group=parallel_group,
                )
            if access is None:
                access = ReadContext(
                    workspace_id=step_context.workspace_id,
                    map_provider_factory=self.get_map_provider,
                )
            approval_args = (
                {"task_step": True}
                if allow_viewing_task and decision.name == "save_external_candidate"
                else {}
            )
            reply, trace = self.execute(
                decision,
                text,
                step_context,
                access,
                model,
                source_text=display_text,
                session_id=session_id,
                **approval_args,
            )
            check_cancelled(cancel_event)
            return TraceStep(
                **trace.model_dump(exclude={"steps"}),
                summary=without_image_data(reply, attachments),
                duration_ms=_duration_ms(started),
                parallel_group=parallel_group,
            )

        streamed_text = False

        def reset_reply(index: int) -> None:
            nonlocal streamed_text
            if streamed_text:
                progress("planning", index, reset_reply=True)
                streamed_text = False

        def plan_step(
            planner: Model, index: int, *, final_reply_only: bool = False
        ) -> list[Decision] | NativeReply:
            nonlocal streamed_text
            streamed_text = False
            buffered = ""
            question_marked = False

            def publish_delta(chunk: str) -> None:
                nonlocal streamed_text, buffered, question_marked
                check_cancelled(cancel_event)
                if allow_viewing_task:
                    if question_marked:
                        return
                    chunk = buffered + chunk
                    chunk, marker, _ = chunk.partition(WAITING_INPUT_SUFFIX)
                    question_marked = bool(marker)
                    buffered = ""
                    if not question_marked:
                        for size in range(len(WAITING_INPUT_SUFFIX) - 1, 0, -1):
                            if chunk.endswith(WAITING_INPUT_SUFFIX[:size]):
                                chunk, buffered = chunk[:-size], chunk[-size:]
                                break
                if on_delta is not None and chunk:
                    on_delta(chunk)
                    streamed_text = True

            def reset() -> None:
                nonlocal buffered, question_marked
                buffered = ""
                question_marked = False
                reset_reply(index)

            decision = planner.choose_many(
                messages,
                tools,
                **image_args,
                cancel_event=cancel_event,
                on_delta=publish_delta if on_delta is not None else None,
                on_reply_reset=reset,
                final_reply_only=final_reply_only,
            )
            if allow_viewing_task and isinstance(decision, NativeReply):
                reply, marker, _ = decision.text.partition(WAITING_INPUT_SUFFIX)
                if marker:
                    return decision._replace(
                        text=reply.rstrip(), missing_fields=("clarification",)
                    )
                if buffered and on_delta is not None:
                    on_delta(buffered)
            return decision

        try:
            check_cancelled(cancel_event)
            plan_viewings = allow_viewing_task and not attachments
            if active_task and active_task.deferred:
                outcome, active_task.deferred = active_task.deferred, []
            elif model is None:
                outcome = []
                if plan_viewings:
                    read_schedule = ReadContext(
                        workspace_id=context.workspace_id
                    ).schedule
                    outcome = demo_mixed_decisions(
                        text, context, read_schedule
                    ) or demo_viewing_decisions(text, context, read_schedule)
                if not outcome:
                    demo_text = text
                    if (
                        answer
                        and (pending := pending_district_search(context))
                        and district_confirmation_reply(answer, pending["city"])
                    ):
                        demo_text = answer
                    choice = self.decide_turn(
                        demo_text, context, messages, tools, model, **image_args
                    )
                    outcome = [choice] if isinstance(choice, Decision) else choice
                    if (
                        isinstance(choice, Decision)
                        and choice.name == "search_listings"
                        and choice.arguments.get("scope") == "platform"
                        and "工作区" in text
                        and external_intent(text)
                        and re.search(
                            r"两边|都(?:要|查|看|找)|也(?:查|看|找)|同时", text
                        )
                    ):
                        outcome = [
                            Decision("search_listings", {"scope": "workspace"}),
                            choice,
                        ]
            else:
                try:
                    outcome = plan_step(model, 1)
                except ToolOutputError:
                    if (fallback := _comparison_fallback(text, context)) is None:
                        raise
                    outcome = [fallback]
        except ModelError as error:
            reply, trace = (
                without_image_data(str(error), attachments),
                _model_error(error),
            )
        else:
            # Freeze the source before this turn's tools replace the candidate pool.
            fallback = workspace_first(text)
            workspace_search = (workspace_only(text) and not fallback) or (
                bool(CONTINUE_SEARCH.search(text) or RESTORE_BUDGET.search(text))
                and not INDEPENDENT_SEARCH.search(text)
                and not external_intent(text)
                and "平台" not in text
                and (
                    context.facts.search_scopes == ["workspace"] or "工作区房源" in text
                )
            )
            # Recover a skipped or misrouted simple continuation from live facts.
            # A genuine clarification or multi-intent plan still goes through the planner.
            recover_workspace = (
                workspace_search
                and "search_listings" in tools
                and _plain_continuation(text)
                and (
                    not outcome.missing_fields
                    if isinstance(outcome, NativeReply)
                    else all(d.name in SEARCH_TOOLS for d in outcome)
                    and any(d.arguments.get("scope") == "platform" for d in outcome)
                )
            )
            if recover_workspace:
                reset_reply(1)
                outcome = [Decision("search_listings", {"scope": "workspace"})]
            previous_candidates = context.facts.candidates.copy()
            temporary = context.facts.temporary_search
            if destination := detected_dest or (
                temporary.destination_address if temporary is not None else None
            ):
                context.destination_address = destination
            steps: list[TraceStep] = (
                list(active_task.checkpoint_steps) if active_task else []
            )
            seen: set[tuple[str, str]] = set()
            failures: dict[str, AttemptFailure] = (
                active_task.failures if active_task else {}
            )
            parallel_group = max((s.parallel_group or 0 for s in steps), default=0)
            transaction_access = None
            followup_error = None
            finish_hint = ""
            native_reply = None
            continuing_plan = False
            redirected: set[str] = set()
            # At most one extra planning pass per stopped item, without dispatch.
            for index in range(1, 2 * MAX_AGENT_STEPS + 2):
                check_cancelled(cancel_event)
                if isinstance(outcome, NativeReply):
                    native_reply = outcome
                    reply = without_image_data(outcome.text, attachments)
                    break
                if should_replan():
                    reset_reply(index)
                    native_reply = NativeReply("", "rule")
                    reply = ""
                    break
                if finish_hint or len(steps) >= MAX_AGENT_STEPS:
                    reset_reply(index)
                    if (
                        active_task
                        and plan_viewings
                        and len(steps) >= MAX_AGENT_STEPS
                        and not any(s.result.get("pending_action") for s in steps)
                    ):
                        active_task.deferred = outcome
                    else:
                        followup_error = "final_reply_required"
                    reply = _followup_reply(steps, text)
                    break
                outcome = _literal_memory(outcome, stated_text)
                if workspace_search or (
                    fallback
                    and not any(
                        step.tool in SEARCH_TOOLS
                        and step.arguments.get("scope") == "workspace"
                        and step.status == "ok"
                        for step in steps
                    )
                ):
                    outcome = [
                        decision._replace(arguments={"scope": "workspace"})
                        if decision.name in SEARCH_TOOLS
                        and decision.arguments.get("scope") == "platform"
                        else decision
                        for decision in outcome
                    ]
                if (
                    plan_viewings
                    and not continuing_plan
                    and not settled_viewings
                    and not broker_source(text)
                ):
                    outcome = _budget_followup(outcome, text, context)
                next_planned = []
                if plan_viewings and model is not None:
                    first_write = next(
                        (
                            position
                            for position, decision in enumerate(outcome)
                            if decision.name in TASK_TOOLS
                        ),
                        None,
                    )
                    if first_write:
                        prefix_length = min(first_write, 3)
                        next_planned = outcome[prefix_length:]
                        outcome = outcome[:prefix_length]
                if plan_viewings:
                    outcome = split_save_batches(outcome, context, text)
                    if model is not None:
                        outcome = complete_saved_viewings(outcome, context, text)
                    continuing_plan = continuing_plan or bool(
                        request_id
                        and len(outcome) == 1
                        and outcome[0].name == "save_external_candidate"
                        and len(outcome[0].arguments.get("listing_refs") or []) > 1
                    )
                if plan_viewings and (len(outcome) > 1 or continuing_plan):
                    task = make_viewing_task(
                        session_id,
                        config.mode,
                        outcome,
                        context,
                        text,
                        allow_single=continuing_plan,
                        settled=settled_viewings,
                    )
                    if task is not None:
                        task.failures = failures
                        checkpoint(steps, transaction=True, pending=outcome)
                        reset_reply(index)
                        if should_replan(before_write=True):
                            native_reply = NativeReply("", "rule")
                            reply = ""
                            break
                        if lock_for_write().latest_pending(session_id) is not None:
                            native = ask("请先处理会话里已有的待审批操作。")
                            return native.text, native.trace(), metrics, None
                        reply, trace = self._advance_viewing_task(
                            task,
                            context,
                            lock_for_write,
                            progress,
                            cancel_event,
                            text=text,
                            prior_steps=steps,
                        )
                        if model is not None:
                            _record_usage(metrics, model)
                        return reply, trace, metrics, task
                remaining = MAX_AGENT_STEPS - len(steps)
                if active_task and plan_viewings and len(outcome) > 3:
                    next_planned = outcome[3:] + next_planned
                    outcome = outcome[:3]
                batch = _step_decisions(outcome, tools, attachments)
                exceptions = {
                    item
                    for decision in batch
                    if decision.name in SEARCH_TOOLS
                    if isinstance(
                        ids := decision.arguments.get("dealbreaker_exceptions"), list
                    )
                    for item in ids
                    if isinstance(item, str)
                }
                if exceptions and (
                    question := ask_about_dealbreakers(context, stated_text, exceptions)
                ):
                    reset_reply(index)
                    clarification = ask(question, "dealbreaker_confirmation")
                    if not steps:
                        return clarification.text, clarification.trace(), metrics, None
                    native_reply = clarification
                    reply = clarification.text
                    break
                distinct = _effective_signatures(
                    batch,
                    context,
                    stated_text,
                    district_pending=district_request is not None,
                )
                signatures = []
                retries = set()
                stopped: set[str] = set()
                for signature, decision in distinct.items():
                    tool_scope = _attempt_key(
                        decision, context, task=active_task is not None
                    )
                    count = failures.get(tool_scope, ("", 0))[1]
                    if count >= 2:
                        stopped.add(tool_scope)
                        continue
                    if signature in seen or tool_scope in retries:
                        continue
                    signatures.append(signature)
                    if count:
                        retries.add(tool_scope)
                # Only calls that will actually run consume the remaining allowance.
                if active_task and plan_viewings and len(signatures) > remaining:
                    next_planned = [
                        distinct[key] for key in signatures[remaining:]
                    ] + next_planned
                signatures = signatures[:remaining]
                batch = [distinct[key] for key in signatures]
                seen.update(signatures)
                if not batch:
                    reset_reply(index)
                    reply = _followup_reply(steps, text)
                    if stopped and next_planned:
                        outcome = next_planned
                        continue
                    if active_task and model and stopped - redirected:
                        redirected.update(stopped)
                        hint = "该事项已连续两次同因失败，停止重试。请只处理其他独立事项，若没有则说明原因并结束。"
                        messages = [*messages, {"role": "user", "content": hint}]
                        try:
                            outcome = plan_step(model, index + 1)
                        except (TurnCancelled, InterruptedModelStream):
                            raise
                        except ModelError:
                            break
                        continue
                    break
                first = batch[0]
                if first.name in READ_ONLY_TOOLS:
                    checkpoint(
                        [
                            *steps,
                            *(
                                TraceStep(
                                    tool=d.name,
                                    arguments=d.arguments,
                                    decision_source=d.source,
                                    status="error",
                                    summary="查询中断，结果未知。",
                                    result={"code": "interrupted"},
                                )
                                for d in batch
                            ),
                        ],
                        pending=next_planned,
                    )
                else:
                    checkpoint(steps, transaction=True, pending=batch)
                if request_id and transaction_access is None:
                    store.record_request_tool(session_id, request_id, first.name)
                if len(batch) > 1:
                    if transaction_access is None:
                        parallel_group += 1
                    executed = _run_parallel(
                        batch,
                        context,
                        index,
                        parallel_group if transaction_access is None else None,
                        progress,
                        run_step,
                        access=transaction_access,
                        preserve_candidates=any(
                            _search_has_matches(step) for step in steps
                        ),
                    )
                    if transaction_access is None:
                        metrics.parallel_steps += len(executed)
                else:
                    progress("tool_started", index, tool=first.name)
                    if first.name not in READ_ONLY_TOOLS:
                        if should_replan(before_write=True):
                            reset_reply(index)
                            native_reply = NativeReply("", "rule")
                            reply = ""
                            break
                        transaction_access = lock_for_write()
                    pre_search_candidates = context.facts.candidates
                    executed = [
                        run_step(first, context, index, access=transaction_access)
                    ]
                    if first.name in SEARCH_TOOLS and any(
                        _search_has_matches(step) for step in steps
                    ):
                        _merge_search_candidates(
                            context, [*pre_search_candidates, *context.facts.candidates]
                        )
                check_cancelled(cancel_event)
                steps.extend(executed)
                scopes: list[SearchScope] = []
                for step in steps:
                    if step.tool in SEARCH_TOOLS and step.status in {
                        "ok",
                        "needs_input",
                    }:
                        scope = step.arguments.get("scope")
                        if scope in ("workspace", "platform") and scope not in scopes:
                            scopes.append(scope)
                if scopes:
                    context.facts.search_scopes = scopes
                for signature, decision, step in zip(
                    signatures, batch, executed, strict=True
                ):
                    if "destination_district" not in step.result.get("missing", ()):
                        key = _attempt_key(
                            decision, context, task=active_task is not None
                        )
                        _record_attempt(failures, key, step)
                        if (
                            active_task
                            and step.status != "ok"
                            and not step.result.get("pending_action")
                        ):
                            seen.discard(signature)
                checkpoint(steps, pending=next_planned)
                reply = "\n\n".join(step.summary for step in executed)
                for batch_index, step in enumerate(executed):
                    _publish_finished(progress, index, step, batch_index)
                if should_replan() or recover_workspace:
                    break
                if model is None:
                    if (
                        index != 1
                        or first.name not in SEARCH_TOOLS
                        or executed[0].status != "ok"
                        or not compound_search(text)
                        or not context.facts.candidates
                    ):
                        break
                    progress("planning", index + 1)
                    choice = demo_decision(text, context, after_search=True)
                    outcome = [choice] if isinstance(choice, Decision) else choice
                    continue
                created_card = any(
                    step.status == "needs_input" and step.result.get("pending_action")
                    for step in executed
                )
                for signature, step in zip(signatures, executed, strict=True):
                    if "destination_district" in step.result.get("missing", ()):
                        district_request = step
                        # Record the first refused retry, even if it repeats these arguments.
                        seen.discard(signature)
                progress("planning", index + 1)
                if (
                    next_planned
                    and district_request is None
                    and len(steps) < MAX_AGENT_STEPS
                ):
                    continuing_plan = True
                    outcome = next_planned
                    continue
                continuing_plan = False
                if (
                    next_planned
                    and active_task
                    and not created_card
                    and len(steps) >= MAX_AGENT_STEPS
                ):
                    active_task.deferred = next_planned
                    break
                if created_card:
                    finish_hint = (
                        "已生成待审批操作。请直接用中文自然语言回复用户，不要再调用任何工具。"
                        "说明卡片内容并请用户批准或拒绝。"
                    )
                elif len(steps) >= MAX_AGENT_STEPS:
                    finish_hint = (
                        "已到工具步数上限。若仍有未完成事项，返回下一批计划调用供用户确认继续，当前不会执行；若已完成，直接总结结果。"
                        if active_task
                        else "已到工具步数上限。请直接用中文自然语言回复用户，不要再调用任何工具。"
                        "总结本轮已获得的结果。"
                    )
                hint = CONTINUE
                if workspace_search and any(
                    step.tool in SEARCH_TOOLS for step in executed
                ):
                    hint += "本次仅查工作区，依据本轮筛选结果回答。"
                if any(step.result.get("snapshot_fallback_ids") for step in steps):
                    hint += SNAPSHOT_GUIDANCE
                if district_request is not None:
                    hint += DISTRICT_CONFIRMATION_GUIDANCE
                hint += finish_hint
                search_state = _search_state(context, validate_destination=True)
                state_changes = {
                    key: value
                    for key, value in search_state.items()
                    if value != previous_search_state[key]
                }
                previous_search_state = search_state
                if context.facts.candidates != previous_candidates:
                    previous_candidates = context.facts.candidates.copy()
                    state_changes["candidates"] = prompt_candidates(context)
                try:
                    for minimal in (False, True):
                        check_cancelled(cancel_event)
                        try:
                            if minimal:
                                messages, minimal_metrics = self.prepare_messages(
                                    context,
                                    text,
                                    tools,
                                    config.context_tokens,
                                    config.output_tokens,
                                    model=model,
                                    minimal=True,
                                    steps=steps,
                                    hint=hint,
                                    **(
                                        {"task_inputs_enabled": True}
                                        if allow_viewing_task
                                        else {}
                                    ),
                                    **image_args,
                                )
                                estimated = minimal_metrics.estimated_input_tokens
                            else:
                                messages, estimated = append_step_messages(
                                    messages,
                                    executed,
                                    hint,
                                    state_changes,
                                    model,
                                    tools,
                                    attachments,
                                )
                            metrics.estimated_input_tokens = max(
                                metrics.estimated_input_tokens, estimated
                            )
                            outcome = plan_step(
                                model,
                                index + 1,
                                final_reply_only=bool(finish_hint)
                                and (created_card or active_task is None),
                            )
                        except AgentError as error:
                            if minimal or error.code != "context_budget_exceeded":
                                raise
                        else:
                            break
                except (TurnCancelled, InterruptedModelStream):
                    raise
                except (ModelError, AgentError) as error:
                    followup_error = (
                        error.code
                        if isinstance(error, AgentError)
                        else _model_error(error).result["code"]
                    )
                    logger.warning(
                        "Follow-up planning failed (%s, %s)",
                        type(error).__name__,
                        followup_error,
                    )
                    reply = _followup_reply(steps, text)
                    break
            if steps:
                trace = _merge_trace(steps)
                if (
                    native_reply is not None
                    and native_reply.missing_fields
                    and not trace.result.get("pending_action")
                ):
                    trace.status = "needs_input"
                    trace.result["missing_fields"] = list(native_reply.missing_fields)
            elif native_reply is not None:
                trace = native_reply.trace()
            else:
                error = ToolOutputError()
                reply, trace = str(error), _model_error(error)
            if followup_error:
                trace.result["followup_error"] = followup_error
            if model is None and (len(steps) > 1 or steps and native_reply is not None):
                summaries = [step.summary for step in steps]
                if native_reply is not None:
                    summaries.append(reply)
                reply = "\n\n".join(summaries)
            if (
                temporary_destination
                and context.destination_address == detected_dest
                and not any(
                    step.tool == "update_workspace_preferences" and step.status == "ok"
                    for step in steps
                )
            ):
                context.destination_address = original_destination
        if model is not None:
            _record_usage(metrics, model)
        if (
            trace.tool == "manage_viewing"
            and trace.result.get("pending_action", {}).get("tool")
            == "save_external_candidate"
            and not re.search(
                r"(?:批准|审批).{0,20}(?:再|继续|下一轮).{0,20}(?:看房|约看|预约)",
                reply,
            )
        ):
            reply = f"{reply}\n\n{VIEWING_SAVE_GUIDANCE}"
        return _disclose_snapshot_fallbacks(reply, trace), trace, metrics, None

    def _advance_viewing_task(
        self,
        task: ViewingTask,
        context: Context,
        lock_for_write: Callable[[], WriteContext],
        progress: Callable[..., None],
        cancel_event: Event | None,
        *,
        text: str = "",
        prior_steps: Sequence[TraceStep] = (),
    ) -> tuple[str, Trace]:
        steps = list(prior_steps)
        reply = [task.plan_reply()] if text else []
        search_summaries: set[int] = set()
        request_text = task.request_text or text or "安排已保存房源的看房预约"
        tasks_by_id = {item.id: item for item in task.items}
        rejected = {
            _attempt_key(i.decision(), context, task=True)
            for i in task.items
            if i.status == "rejected"
        }
        for item_index, item in enumerate(task.items):
            if item.status != "queued":
                continue
            check_cancelled(cancel_event)
            decision = item.decision()
            if item.prerequisite_id is not None:
                prerequisite = tasks_by_id[item.prerequisite_id]
                result = prerequisite.result or {}
                if prerequisite.status != "completed":
                    item.status = "skipped"
                    item.reason = f"前提「{prerequisite.title}」未生效"
                    continue
                if prerequisite.tool == "import_listing":
                    item.listing_id = result.get("listing_id")
                elif (
                    prerequisite.tool == "save_external_candidate"
                    and item.listing_id is None
                ):
                    item.listing_id, title = task_viewing_target(
                        decision.arguments["listing_ref"], context
                    )
                    if item.listing_id is not None:
                        item.title = f"安排看房 · {title}"
                if item.tool == "manage_viewing" and (
                    item.listing_id is None
                    or item.listing_id
                    not in (result.get("listing_ids") or [result.get("listing_id")])
                ):
                    item.status = "skipped"
                    item.reason = f"前提「{prerequisite.title}」未为该房源生效"
                    continue
                if item.tool == "search_listings":
                    access = lock_for_write()
                    workspace = access.workspace()
                    updated = SEARCH_FIELDS.keys() & result.keys()
                    changes = (prerequisite.arguments or {}).keys()
                    reset = updated | (
                        changes & {"destination_address", "preferences_text"}
                    )
                    if "city" in updated:
                        reset.add("destination_address")
                    temporary = context.facts.temporary_search
                    if temporary is not None:
                        temporary = temporary.model_copy(update=dict.fromkeys(reset))
                        if not temporary.model_dump(exclude_none=True):
                            temporary = None
                        context.facts.temporary_search = temporary
                    for field in SEARCH_FIELDS:
                        value = getattr(temporary, field, None)
                        setattr(
                            context.facts,
                            field,
                            workspace[field] if value is None else value,
                        )
                    context.locked_search_fields.update(SEARCH_FIELDS)
                    if "destination_address" in reset:
                        context.destination_address = workspace["destination_address"]
                        decision = decision._replace(
                            arguments={
                                key: value
                                for key, value in decision.arguments.items()
                                if key != "destination_address"
                            }
                        )
            if item.slot_choices:
                continue
            if item.listing_id and decision.arguments.get("operation") == "create":
                decision = decision._replace(
                    arguments=decision.arguments | {"listing_ref": item.listing_id}
                )
            key = _attempt_key(decision, context, task=True)
            if key in rejected:
                item.status = "skipped"
                item.reason = "该事项已被拒绝，不再提请审批。"
                continue
            failure = task.failures.get(key)
            if failure and failure[1] >= 2:
                item.status = "skipped"
                message = failure[2] if len(failure) == 3 else ""
                item.reason = (
                    f"{message}同一事项连续两次因相同原因失败，已停止自动重试。"
                )
                continue
            if len(steps) >= MAX_AGENT_STEPS:
                reply.append(
                    pause_task(
                        task,
                        steps,
                        [i.title for i in task.items if i.status == "queued"],
                    )
                )
                break
            index = len(steps) + 1
            progress("tool_started", index, tool=decision.name)
            started = perf_counter()
            access = lock_for_write()
            if item.listing_id is None or access.get_listings([item.listing_id]):
                summary, trace = self.execute(
                    decision,
                    item.revised_request or request_text,
                    context,
                    access,
                    session_id=task.session_id,
                    task_step=True,
                )
            else:
                summary = f"《{item.title}》已经移出工作区。"
                trace = Trace(
                    tool=decision.name,
                    arguments=decision.arguments,
                    decision_source=decision.source,
                    status="blocked",
                    result={"code": "listing_not_found"},
                )
            step = TraceStep(
                **trace.model_dump(exclude={"steps"}),
                summary=summary,
                duration_ms=_duration_ms(started),
            )
            _record_attempt(task.failures, key, step)
            steps.append(step)
            if decision.name in SEARCH_TOOLS:
                search_summaries.add(len(reply))
            reply.append(step.summary)
            _publish_finished(progress, index, step, 0)
            if action := step.result.get("pending_action"):
                if item.tool == "manage_viewing" and access.proposal is not None:
                    change = access.proposal.arguments
                    item.title = action["preview"]["房源"]
                    item.listing_id = change["listing_id"]
                    item.appointment_id = change["appointment_id"]
                item.status = "pending"
                item.action_id = task.pending_action_id = action["id"]
                task.status = "waiting_approval"
                break
            item.result = trace.result
            if trace.status == "ok":
                item.status = "completed"
                if decision.name in SEARCH_TOOLS:
                    scope = step.arguments.get("scope")
                    if scope in ("workspace", "platform"):
                        context.facts.search_scopes = list(
                            dict.fromkeys(
                                s.arguments["scope"]
                                for s in steps
                                if s.tool in SEARCH_TOOLS and s.status == "ok"
                            )
                        )
            else:
                item.status = "skipped" if trace.status == "needs_input" else "failed"
            item.reason = step.summary
            if (code := trace.result.get("code")) in SLOT_CONFLICTS:
                reply.append(
                    replace_viewing_proposal(
                        task, item_index, code, access.schedule(), context.now
                    )
                )
        else:
            if conflict := task.conflicting_item():
                task.status = "waiting_input"
                choices = "、".join(display_slot(s) for s in conflict.slot_choices)
                task.question = (
                    f"《{conflict.title}》有多个拟约时段（{choices}），请选择其中一个。"
                )
                reply.append(task.question)
            else:
                task.status = "completed"
                # Completed tasks already include each search summary in its item reason.
                reply = [
                    line for i, line in enumerate(reply) if i not in search_summaries
                ]
                reply.append(task.result_reply())
        if not text and task.status == "waiting_approval":
            previous = next(
                (
                    item
                    for item in reversed(task.items)
                    if item.action_id and item.action_id != task.pending_action_id
                ),
                None,
            )
            if previous and previous.status == "failed" and previous.reason:
                if previous.tool == "save_external_candidate":
                    reply.insert(0, previous.reason)
                elif (previous.result or {}).get("code") == "listing_off_market":
                    reply.insert(
                        0, f"已跳过《{previous.title}》的看房安排。{previous.reason}"
                    )
        task.resume_request_id = None
        trace = _merge_trace(steps) if steps else NativeReply(reply[-1], "rule").trace()
        return _disclose_snapshot_fallbacks("\n\n".join(reply), trace), trace


def pause_task(
    task: ViewingTask, steps: Sequence[TraceStep], remaining: list[str]
) -> str:
    task.status = "waiting_continue"
    progress = "、".join(dict.fromkeys(TASK_LABELS.get(s.tool, s.tool) for s in steps))
    succeeded = sum(s.status == "ok" for s in steps)
    task.question = (
        f"本段已调用 {MAX_AGENT_STEPS} 次工具（{progress}），成功 {succeeded} 次，未完成 {len(steps) - succeeded} 次。"
        f"待处理：{'、'.join(remaining)}。请选择继续或中止本轮任务。继续不会批准任何操作。"
    )
    return task.question


def _record_usage(metrics: ContextMetrics, model: Model) -> None:
    if (usage := model.pop_usage()) is not None:
        metrics.actual_input_tokens = usage.input_tokens
        metrics.peak_input_tokens = usage.peak_input_tokens
        metrics.actual_output_tokens = usage.output_tokens
        metrics.actual_total_tokens = usage.total_tokens
        metrics.cache_read_tokens = usage.cache_read_tokens
        metrics.cache_write_tokens = usage.cache_write_tokens


def _run_parallel(
    batch: list[Decision],
    context: Context,
    index: int,
    group: int | None,
    progress: Callable[..., None],
    run_step: Callable[..., TraceStep],
    *,
    access: WriteContext | None,
    preserve_candidates: bool,
) -> list[TraceStep]:
    snapshots = [context.model_copy(deep=True) for _ in batch]
    if access is None:
        progress(
            "parallel_started",
            index,
            tools=[decision.name for decision in batch],
            parallel_group=group,
        )
        for batch_index, decision in enumerate(batch):
            progress(
                "tool_started",
                index,
                tool=decision.name,
                parallel_group=group,
                parallel_index=batch_index,
            )
        with ThreadPoolExecutor(max_workers=len(batch)) as workers:
            futures = [
                workers.submit(
                    run_step, decision, snapshot, index, parallel_group=group
                )
                for decision, snapshot in zip(batch, snapshots, strict=True)
            ]
            executed = [future.result() for future in futures]
    else:
        # Later reads must see this turn's uncommitted writes. Keep the cursor on its owner thread.
        executed = []
        for decision, snapshot in zip(batch, snapshots, strict=True):
            progress("tool_started", index, tool=decision.name)
            executed.append(run_step(decision, snapshot, index, access=access))
    searches = [
        (decision.arguments.get("scope"), snapshot, step.status)
        for decision, snapshot, step in zip(batch, snapshots, executed, strict=True)
        if decision.name in SEARCH_TOOLS
    ]
    filters = context.facts.model_dump(include=set(SEARCH_FIELDS))
    for _, snapshot, _ in searches:
        for key, original in filters.items():
            value = getattr(snapshot.facts, key)
            if value is not None and value != original:
                setattr(context.facts, key, value)
        if snapshot.destination_address:
            context.destination_address = snapshot.destination_address
    if searches:
        candidates = [
            entry
            for _, snapshot, status in sorted(
                searches, key=lambda search: search[0] != "platform"
            )
            if status == "ok"
            for entry in snapshot.facts.candidates
        ]
        if preserve_candidates or not candidates:
            candidates = [*context.facts.candidates, *candidates]
        _merge_search_candidates(context, candidates)
    return executed


def _merge_search_candidates(context: Context, candidates: Iterable[Candidate]) -> None:
    facts = context.facts
    unique = {}
    for entry in candidates:
        if (
            (facts.city is None or entry.city == facts.city)
            and (
                facts.max_monthly_rent_cny is None
                or entry.monthly_rent_cny <= facts.max_monthly_rent_cny
            )
            and (
                entry.min_lease_months is None
                or facts.lease_months is None
                or entry.min_lease_months <= facts.lease_months
            )
        ):
            unique.setdefault(entry.search_key, entry)
    facts.candidates = list(unique.values())[:SESSION_CANDIDATE_LIMIT]


def _publish_finished(
    progress: Callable[..., None], index: int, step: TraceStep, batch_index: int
) -> None:
    parallel_fields = (
        {"parallel_group": step.parallel_group, "parallel_index": batch_index}
        if step.parallel_group is not None
        else {}
    )
    progress(
        "tool_finished",
        index,
        tool=step.tool,
        status=step.status,
        summary=step.summary,
        duration_ms=step.duration_ms,
        **parallel_fields,
    )
