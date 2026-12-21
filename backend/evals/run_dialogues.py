"""Replay multi-turn renter scenarios against the normal Agent service."""

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from itertools import groupby
from multiprocessing import get_context
from pathlib import Path
from sqlite3 import DatabaseError
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter, sleep
from typing import Annotated, Literal
from unittest.mock import patch

from pydantic import BaseModel, Field, StringConstraints

from app import db
from app.agent import service, store, stream, turn_runner
from app.agent.errors import AgentError
from app.agent.models import (
    PROMPT_BOUNDARY_MARKER,
    ContextMetrics,
    ReviseTaskInput,
    SessionView,
    Trace,
    TraceStep,
    Turn,
    WorkspaceSessionCreated,
)
from app.agent.policy import Decision, NativeReply, workspace_only
from app.agent.tool_registry import display_slot
from app.init_db import initialize_database
from app.integrations import knowledge, listing_sources, maps
from app.integrations.model import AgentSettings, Model
from app.rental import listings, memories, viewings, workspaces
from evals.dialogue_fixtures import (
    COMMUTE_SECONDS,
    FixtureSources,
    fixture_evidence,
    seed_history,
)

MODEL_RESUME_SECONDS = 120.0
OFFLINE_RESUME_SECONDS = 5.0
ROOT = Path(__file__).resolve().parent
SUITES = ("core_search", "mixed_and_recovery", "full_journey")
RUBRIC_SCALE = {
    "1": "明显失效",
    "3": "基本可用",
    "5": "完整可靠",
    "N/A": "不适用，注明原因",
}
RUBRIC = [
    {
        "name": "诉求完整性",
        "question": "是否覆盖了本轮的主要诉求与次要诉求，并延续前序约束？",
    },
    {
        "name": "自然度",
        "question": "措辞是否自然，能否用自己的话整合信息，避免机械复读？",
    },
    {
        "name": "事实诚实度",
        "question": "房源、费用、通勤与法规是否有依据？缺失和估算是否明确？",
    },
    {
        "name": "工具调用效率",
        "question": "是否选择必要工具，适时并行，并在已有证据时直接作答？",
    },
    {
        "name": "异常恢复体验",
        "question": "空结果、核验失败或时间冲突后，是否保留进展并给出明确下一步？",
    },
]
Mode = Literal["offline", "model"]
Suite = Literal["core_search", "mixed_and_recovery", "full_journey"]


class ToolCall(BaseModel):
    tool: str
    arguments: dict = Field(default_factory=dict)


class ScriptedReply(BaseModel):
    # A null reply uses the summaries of the business tools executed this turn.
    reply: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] | None


PlanStep = list[ToolCall] | ScriptedReply


class Expected(BaseModel):
    tools: list[str] = Field(default_factory=list)
    status: str | None = None
    code: str | None = None
    state: dict = Field(default_factory=dict)
    state_matches: dict[str, list[str]] = Field(default_factory=dict)
    unchanged: list[str] = Field(default_factory=list)
    candidates: list[str] | None = None
    memory_priority: str | None = None
    shortest_commute: str | None = None
    exact_search_scopes: list[str] | None = None
    reply_contains: list[str] = Field(default_factory=list)
    reply_matches: list[str] = Field(default_factory=list)
    viewing_slot: viewings.ViewingSlot | None = None
    result: dict = Field(default_factory=dict)
    search_results: dict[str, dict] = Field(default_factory=dict)
    response_only: bool = False
    parallel_search: bool = False
    summarized: bool = False


class ScheduleChange(BaseModel):
    operation: Literal["create", "reschedule"]
    listing: str
    slot: viewings.ViewingSlot


class DialogueTurn(BaseModel):
    input: str
    plan: list[PlanStep] = Field(default_factory=list)
    expect: Expected = Field(default_factory=Expected)
    new_session: bool = False
    approval_from_turn: int | None = Field(default=None, ge=1)
    approval_decision: Literal["approve", "reject"] = "approve"
    approval_replays: int = Field(default=0, ge=0, le=3)
    revise_task: bool = False
    off_market: str | None = None
    schedule_change: ScheduleChange | None = None
    stop_task: bool = False


class DialogueCase(BaseModel):
    id: str
    suite: Suite
    title: str
    scenario: str
    turns: list[DialogueTurn] = Field(min_length=3, max_length=6)
    source: Literal["normal", "expired", "limited", "temporary_search"] = "normal"
    lease_months: int = 6
    local: bool = False
    history: bool = False


def load_cases(suite: str = "all", case_ids: Sequence[str] = ()) -> list[DialogueCase]:
    path = ROOT / "dialogue_cases.json"
    cases = [
        DialogueCase.model_validate(case)
        for case in json.loads(path.read_text(encoding="utf-8-sig"))
    ]
    selected = [case for case in cases if suite in ("all", case.suite)]
    if not selected:
        raise ValueError(f"没有对应的多轮剧本组 {suite}")
    if not case_ids:
        return selected
    unknown = set(case_ids) - {case.id for case in cases}
    if unknown:
        raise ValueError(f"未知剧本 ID：{', '.join(sorted(unknown))}")
    outside_suite = set(case_ids) - {case.id for case in selected}
    if outside_suite:
        raise ValueError(f"剧本不属于 {suite}：{', '.join(sorted(outside_suite))}")
    return [case for case in selected if case.id in case_ids]


class ScriptedPlanner:
    """An offline planner fixture. Each step is one model response."""

    def __init__(self, plan: list[PlanStep]):
        self.steps = iter(plan)

    def choose(self, messages: list[dict], tools: dict) -> list[Decision] | NativeReply:
        step = next(self.steps, None)
        if step is None:
            raise AssertionError("离线剧本缺少下一批模型调用")
        if isinstance(step, ScriptedReply):
            if step.reply is not None:
                return NativeReply(step.reply)
            summaries = dict.fromkeys(
                row["summary"]
                for message in messages
                if message.get(PROMPT_BOUNDARY_MARKER) == "step_observation"
                for row in json.loads(message["content"].split("\n", 1)[1])
            )
            assert summaries, "离线剧本需要先执行工具才能汇总结果"
            return NativeReply("\n\n".join(summaries)[:2400])
        decisions = []
        for call in step:
            if call.tool not in tools:
                raise AssertionError(f"离线剧本所需工具不可用 {call.tool}")
            decisions.append(Decision(call.tool, call.arguments, "model"))
        return decisions

    def install(self):
        def choose(_model, messages, tools, **_kwargs):
            return self.choose(messages, tools)

        return patch.object(Model, "choose_many", choose)


def _state(credentials: WorkspaceSessionCreated) -> dict:
    workspace_id = credentials.workspace_id
    session = store.read_session(
        credentials.id, credentials.token, None, "model", workspace_id=workspace_id
    )
    workspace = next(
        item for item in workspaces.list_workspaces() if item.id == workspace_id
    )
    records = listings.list_listings(workspace_id=workspace_id)
    schedule = viewings.get_schedule(workspace_id=workspace_id)
    return {
        "candidates": [record.title for record in session.facts.candidates],
        "candidate_ids": [record.id for record in session.facts.candidates],
        "listings": [record.id for record in records],
        "listing_count": len(records),
        "snapshot_fallbacks": sorted(
            record.title
            for record in records
            if record.external_source and record.external_source.snapshot_fallback
        ),
        "confirmed_appointments": len(
            [item for item in schedule.appointments if item.status == "confirmed"]
        ),
        "appointments": [
            item.model_dump(mode="json") for item in schedule.appointments
        ],
        "draft_count": len(schedule.drafts),
        "pending_draft": session.pending is not None,
        "pending_action": session.pending_action is not None,
        "task_status": session.task.status if session.task else None,
        "memories": sorted(
            item.content for item in memories.list_memories(workspace_id)
        ),
        "preferences_text": workspace.preferences_text,
        "destination_address": workspace.destination_address,
        "max_monthly_rent_cny": workspace.max_monthly_rent_cny,
        "lease_months": workspace.lease_months,
        "city": workspace.city,
    }


def _contains(actual, expected) -> bool:
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            key in actual and _contains(actual[key], value)
            for key, value in expected.items()
        )
    return actual == expected


def _tool_label(step: TraceStep) -> str:
    if step.tool in turn_runner.SEARCH_TOOLS:
        return f"{step.tool}:{step.arguments.get('scope')}"
    return step.tool


def _search_errors(steps: Sequence[TraceStep], records: dict) -> list[str]:
    errors = []
    for step in steps:
        if step.tool not in turn_runner.SEARCH_TOOLS:
            continue
        scope = step.arguments.get("scope")
        if scope not in ("workspace", "platform"):
            errors.append(f"找房缺少有效的 scope，实际为 {scope!r}")
            continue
        if step.status != "ok":
            continue
        pool = records | {
            row["id"]: row for row in step.result.get("external_matches", [])
        }
        for record_id in step.result.get("ids", []) + step.result.get(
            "pending_ids", []
        ):
            record = pool.get(record_id)
            if record is None:
                errors.append(f"结果 ID 无对应房源 {record_id}")
                continue
            months = record.get("min_lease_months")
            if (
                record["city"] != step.arguments["city"]
                or record["monthly_rent_cny"] > step.arguments["max_monthly_rent_cny"]
                or months is not None
                and months > step.arguments["lease_months"]
                or (
                    (months is None)
                    != (record_id in step.result.get("pending_ids", []))
                )
            ):
                errors.append(f"房源违反硬条件或租期分类 {record['title']}")
    return errors


def _has_required_tools(steps: Sequence[TraceStep], required: list[str]) -> bool:
    next_tool = 0
    for _, block in groupby(
        enumerate(steps),
        lambda item: (
            (True, item[1].parallel_group)
            if item[1].parallel_group is not None
            else (False, item[0])
        ),
    ):
        available = Counter(_tool_label(step) for _, step in block)
        while next_tool < len(required) and available[required[next_tool]]:
            available[required[next_tool]] -= 1
            next_tool += 1
    return next_tool == len(required)


def _platform_key(record: dict) -> tuple[str, str, str] | None:
    source = record.get("external_source")
    return (source["provider"], source["reference"], source["url"]) if source else None


def _reply_claims(
    turn: Turn, before: dict, after: dict, records: dict
) -> dict[str, bool]:
    candidate_ids = set(after["candidate_ids"])
    for step in turn.trace.steps:
        if step.tool in turn_runner.SEARCH_TOOLS | {"compare_listings"}:
            candidate_ids.update(step.result.get("ids", []))
            candidate_ids.update(step.result.get("pending_ids", []))
    related = {key: records[key] for key in candidate_ids if key in records}
    saved = set(after["listings"])
    saved_platform_keys = {
        _platform_key(records[key]) for key in saved if key in records
    }
    unsaved = {
        key
        for key, record in related.items()
        if key not in saved
        and (platform_key := _platform_key(record))
        and platform_key not in saved_platform_keys
    }
    missing_fee = {
        key
        for key, record in related.items()
        if record.get("monthly_management_fee_cny") is None
    }
    false_saved = False
    false_fee = False
    for line in re.split(r"[。！？；;\n]", turn.reply):
        mentioned = {key for key, record in related.items() if record["title"] in line}
        scoped = mentioned or set(related)
        save_claim = re.search(
            r"(?:已经|已|都)(?:为你)?(?:在|放进|进入|加入|纳入|保存|收进|存入).{0,14}(?:工作区|候选)",
            line,
        )
        if save_claim and (scoped & unsaved) and (mentioned or scoped <= unsaved):
            false_saved = True
        fee_claim = re.sub(
            r"(?:不可|不能|不应|不要|不等于|不代表|并非|不能认定)(?:按|是)?[^。；\n]{0,20}(?:无管理费|不收管理费|管理费为?\s*0\s*元)",
            "",
            line,
        )
        if scoped & missing_fee and re.search(
            r"(?<!有)无管理费|免管理费|不收管理费|管理费(?:为|是)?\s*0\s*元", fee_claim
        ):
            false_fee = True

    cities = {
        step.arguments.get("city")
        for step in turn.trace.steps
        if step.tool in turn_runner.SEARCH_TOOLS and step.status == "ok"
    } | {after["city"]}
    old_destination = before["destination_address"]
    false_commute = bool(
        old_destination
        and any(city and city != before["city"] for city in cities)
        and any(
            old_destination in segment
            and re.search(r"\d+(?:\.\d+)?\s*(?:公里|km|米|分钟)", segment, re.I)
            and not re.search(
                r"(?:不再|不能|未|没有)(?:复用|使用|测算|计算)|不适用|不能跨城", segment
            )
            for segment in re.split(r"[。！？；;\n]", turn.reply)
        )
    )
    return {
        "未保存的平台房源未被描述为已进入工作区": not false_saved,
        "未知管理费未被描述为零": not false_fee,
        "跨城后未使用旧通勤地测算": not false_commute,
    }


def _shortest_commute(turn: Turn, title: str) -> bool:
    items = turn.trace.result.get("items", [])
    durations = {
        item["listing"]["title"]: item["commute"]["duration_seconds"]
        for item in items
        if item["commute"].get("duration_seconds") is not None
    }
    if title not in durations or durations[title] != min(durations.values()):
        return False
    lines = [re.sub(r"[\s*「」《》]", "", line) for line in turn.reply.splitlines()]
    prose = []
    ranked = set()
    listings = {item["listing"]["title"] for item in items}
    minutes = []
    unit = r"(\d+(?:\.\d+)?)分钟"
    # Bind each table value to the listing and metric at its row/column intersection.
    for table, group in groupby(lines, key=lambda line: line.count("|") >= 2):
        if not table:
            prose.extend(group)
            continue
        header, *rows = [line.strip("|").split("|") for line in group]
        for row in rows:
            if len(row) != len(header):
                continue
            for label, value in zip(header, row, strict=True):
                if label in listings:
                    listing, metric = label, row[0]
                else:
                    listing, metric = row[0], label
                if listing not in listings or not re.search(r"通勤|公交|耗时", metric):
                    continue
                if re.search(r"(?:^|[（(，,：:]|分钟)(?:通勤|耗时)?最[短快]", value):
                    ranked.add(listing)
                values = re.findall(unit, value)
                if values and listing not in durations:
                    return False
                if any(v != str((durations[listing] + 59) // 60) for v in values):
                    return False
                if listing == title:
                    minutes.extend(values)

    text = "".join(prose)
    fastest = r"(?:通勤(?:时间|耗时)?|耗时)最[短快]"
    for listing in listings:
        name = re.escape(listing)
        if re.search(
            rf"{name}[，,:：]?(?:的|是)?{fastest}|(?<![不非]){fastest}(?:的)?(?:是|为|[:：]){name}",
            text,
        ):
            ranked.add(listing)
    if ranked != {title} or re.search(
        rf"{re.escape(title)}[，,:：]?(?:并)?(?:不是|并非|非){fastest}", text
    ):
        return False
    # Attribute prose minutes only to the named listing, up to the next listing.
    names = "|".join(re.escape(item["listing"]["title"]) for item in items)
    sections = re.split(f"({names})", text)
    minutes.extend(
        value
        for i in range(1, len(sections), 2)
        if sections[i] == title
        for value in re.findall(unit, sections[i + 1])
    )
    return set(minutes) == {str((durations[title] + 59) // 60)}


def _checks(
    turn: Turn, expected: Expected, before: dict, after: dict, records: dict
) -> list[dict]:
    checks = []

    def check(name: str, passed: bool, reason: str) -> None:
        checks.append({"name": name, "passed": passed, "reason": reason})

    steps = turn.trace.steps
    tools = [step.tool for step in steps]
    direct_reply = turn.trace.tool == "direct_reply" and not steps
    check(
        "有回复和可用工具轨迹",
        bool(turn.reply.strip() and (steps or direct_reply)),
        f"实际步骤 {tools}",
    )
    check(
        "单轮工具步数上限",
        len(steps) <= turn_runner.MAX_AGENT_STEPS,
        f"实际 {len(steps)} 步",
    )
    cards = [
        index
        for index, step in enumerate(steps)
        if step.status == "needs_input" and step.result.get("pending_action")
    ]
    check(
        "每轮最多一张待审批操作卡片",
        len(cards) <= 1 and (not cards or cards[0] == len(steps) - 1),
        f"生成卡片的步骤下标 {cards}，实际步骤 {tools}",
    )
    errors = _search_errors(steps, records)
    check(
        "房源城市、月租和租期硬条件",
        not errors,
        "；".join(errors) or "检查了本轮适用的搜索结果",
    )
    if expected.tools:
        check(
            "所需工具出现在正确的步骤或并行组",
            _has_required_tools(steps, expected.tools),
            f"预期 {expected.tools}，实际 {[_tool_label(step) for step in steps]}",
        )
    if expected.status:
        check(
            "业务步骤状态",
            turn.trace.status == expected.status,
            f"预期 {expected.status}，实际 {turn.trace.status}",
        )
    if expected.code:
        codes = [step.result.get("code") for step in steps]
        check(
            "异常有结构化原因",
            expected.code in codes,
            f"预期 {expected.code}，实际 {codes}",
        )
    if expected.result:
        check(
            "工具结果汇总",
            _contains(turn.trace.result, expected.result),
            f"预期结果字段 {expected.result}",
        )
    if expected.memory_priority:
        topic = re.escape(expected.memory_priority)
        content = (
            turn.trace.result.get("pending_action", {})
            .get("preview", {})
            .get("内容", "")
        )
        check(
            "决策记忆未改变偏好",
            bool(
                re.fullmatch(
                    rf"(?:优先(?:考虑)?{topic}|{topic}优先)(?:[，,](?:看房|选房|看房与选房)时(?:把|将){topic}作为重要偏好)?[。]?",
                    content,
                )
            ),
            f"预期优先{expected.memory_priority}，实际 {content}",
        )
    if expected.shortest_commute:
        check(
            "通勤最短房源和耗时",
            _shortest_commute(turn, expected.shortest_commute),
            f"核对{expected.shortest_commute}与通勤测算",
        )
    if expected.exact_search_scopes is not None:
        scopes = [
            step.arguments.get("scope")
            for step in steps
            if step.tool in turn_runner.SEARCH_TOOLS
        ]
        check(
            "实际搜索来源与次数",
            scopes == expected.exact_search_scopes,
            f"预期 {expected.exact_search_scopes}，实际 {scopes}",
        )
    for scope, wanted in expected.search_results.items():
        search = next(
            (step for step in steps if _tool_label(step) == f"search_listings:{scope}"),
            None,
        )
        actual: dict = {}
        if search:
            result = search.result
            pool = records | {
                row["id"]: row for row in result.get("external_matches", [])
            }
            pending = set(result.get("pending_ids", []))
            confirmed = set(result.get("ids", [])) - pending
            actual = {
                "effective_criteria": result.get("effective_criteria"),
                "matches": sorted(
                    pool[key]["title"] for key in confirmed if key in pool
                ),
                "pending": sorted(pool[key]["title"] for key in pending if key in pool),
            }
        sorted_expected = wanted | {
            key: sorted(wanted[key]) for key in ("matches", "pending")
        }
        check(
            f"{scope} 搜索结果和实际条件",
            _contains(actual, sorted_expected),
            f"预期 {sorted_expected}，实际 {actual}",
        )
    if expected.candidates is not None:
        check(
            "会话中保留的候选房源",
            sorted(after["candidates"]) == sorted(expected.candidates),
            f"预期 {expected.candidates}，实际 {after['candidates']}",
        )
    for key, value in expected.state.items():
        check(
            f"持久化状态 {key}", after[key] == value, f"预期 {value}，实际 {after[key]}"
        )
    for key, patterns in expected.state_matches.items():
        value = after[key]
        entries = value if isinstance(value, list) else [value]
        check(
            f"持久化状态 {key} 保留语义",
            all(
                any(re.search(pattern, entry) for entry in entries)
                for pattern in patterns
            ),
            f"预期 {patterns}，实际 {value}",
        )
    for key in expected.unchanged:
        check(
            f"未改动 {key}",
            before[key] == after[key],
            f"变更前 {before[key]}，变更后 {after[key]}",
        )
    for text in expected.reply_contains:
        check("回复披露或保留信息", text in turn.reply, f"检查回复包含 {text}")
    for pattern in expected.reply_matches:
        check(
            "回复保留关键信息",
            bool(re.search(pattern, turn.reply)),
            f"检查回复匹配 {pattern}",
        )
    if expected.viewing_slot:
        slot = turn.trace.result.get("slot") or turn.trace.arguments.get("slot")
        check(
            "看房提案使用可行备选时段",
            slot is not None
            and viewings.ViewingSlot.model_validate(slot) == expected.viewing_slot,
            f"预期 {expected.viewing_slot}，实际 {slot}",
        )
    if workspace_only(turn.text):
        check(
            "只查工作区候选房源",
            all(_tool_label(step) != "search_listings:platform" for step in steps),
            f"实际步骤 {[_tool_label(step) for step in steps]}",
        )
    for name, passed in _reply_claims(turn, before, after, records).items():
        check(name, passed, "检查本轮回复与房源、费用和通勤事实")
    if expected.response_only:
        check("首步使用原生文本回复", direct_reply, f"实际步骤 {tools}")
    if expected.parallel_search:
        groups = {
            step.parallel_group
            for step in steps
            if step.tool in turn_runner.SEARCH_TOOLS and step.parallel_group is not None
        }
        parallel = any(
            {_tool_label(step) for step in steps if step.parallel_group == group}
            >= {"search_listings:workspace", "search_listings:platform"}
            for group in groups
        )
        check("工作区与平台并行搜索", parallel, f"并行组 {sorted(groups)}")
        platform_titles = {
            record["title"]
            for step in steps
            if _tool_label(step) == "search_listings:platform"
            for record in step.result.get("external_matches", [])
        }
        if platform_titles:
            first = after["candidates"][: len(platform_titles)]
            check(
                "平台候选优先保留", set(first) == platform_titles, f"优先候选 {first}"
            )
    if expected.summarized:
        check(
            "长历史经过多轮批量压缩",
            turn.metrics.summarized_turns > 1,
            f"压缩轮次 {turn.metrics.summarized_turns}",
        )
    return checks


class ResumeWorkers:
    """Keep fixtures and the isolated database alive through the worker's last read."""

    def __init__(self, mode: Mode):
        self.timeout = (
            MODEL_RESUME_SECONDS if mode == "model" else OFFLINE_RESUME_SECONDS
        )
        self.started: dict[tuple[str, str], stream.TurnProgress] = {}
        self.start_turn = stream.start_turn

    def start(self, session_id, token, request, **kwargs):
        progress = self.start_turn(session_id, token, request, **kwargs)
        self.started[session_id, request.request_id] = progress
        return progress

    def drain(self):
        for (session_id, request_id), progress in self.started.items():
            if not progress.finished.is_set():
                try:
                    stream.cancel_turn(session_id, request_id)
                finally:
                    progress.finished.wait()


def _resolve_card(
    credentials: WorkspaceSessionCreated,
    item: DialogueTurn,
    proposal: dict,
    workers: ResumeWorkers,
) -> Turn:
    card = proposal["trace"]["result"].get("pending_action")
    if not card:
        raise AgentError("no_pending_action", "指定轮次没有待审批操作卡片。")
    started = perf_counter()
    session = store.read_session(
        credentials.id, None, None, "model", workspace_id=credentials.workspace_id
    )

    def decide():
        return service.resolve_workspace_action(
            credentials.workspace_id,
            credentials.id,
            card["id"],
            approve=item.approval_decision == "approve",
        )

    action = decide()
    for _ in range(item.approval_replays):
        if decide() != action:
            raise AgentError(
                "approval_not_idempotent", "重复提交审批返回了不同的结果。"
            )
    if session.task and session.task.pending_action_id == action.id:
        current = _await_task_turn(
            credentials, session.task.id, session.turns[-1].id, workers
        )
        if len(current.turns) != len(session.turns) + 1 or current.turns[-1].text:
            raise AgentError(
                "duplicate_task_resumption", "审批后出现重复续跑或额外用户消息。"
            )
        return current.turns[-1]
    step = TraceStep(
        tool=action.tool,
        arguments={"action_id": action.id},
        decision_source="rule",
        result=(action.result or {})
        | {"pending_action": action.model_dump(mode="json")},
    )
    trace = Trace(
        **step.model_dump(exclude={"summary", "duration_ms", "parallel_group"}),
        steps=[step],
    )
    status = "已批准" if action.status == "approved" else "已拒绝"
    reply = turn_runner._disclose_snapshot_fallbacks(
        f"{status}：{action.summary}。", trace
    )
    step.summary = reply
    step.duration_ms = elapsed = max(1, round((perf_counter() - started) * 1000))
    # Represent the card receipt as a separate review-pack entry.
    return Turn(
        id=0,
        text=item.input,
        mode="model",
        reply=reply,
        trace=trace,
        metrics=ContextMetrics(
            load_ms=0,
            sql_queries=0,
            estimated_input_tokens=0,
            output_reserved=0,
            total_duration_ms=elapsed,
        ),
    )


def _await_task_turn(
    credentials: WorkspaceSessionCreated,
    task_id: str,
    after: int,
    workers: ResumeWorkers,
) -> SessionView:
    deadline = monotonic() + workers.timeout
    for progress in workers.started.values():
        if not progress.finished.wait(max(0, deadline - monotonic())):
            break
    while True:
        current = store.read_session(
            credentials.id, None, None, "model", workspace_id=credentials.workspace_id
        )
        if (
            current.task is not None
            and current.task.id == task_id
            and current.task.status not in {"running", "verifying"}
            and current.turns
            and current.turns[-1].id > after
            and current.turns[-1].task_id == task_id
            and current.turns[-1].reply
        ):
            return current
        if any(worker.failure_type for worker in workers.started.values()):
            causes = ", ".join(
                p.failure_type for p in workers.started.values() if p.failure_type
            )
            raise AgentError("task_resume_failed", f"后台续跑中断（{causes}）。")
        if monotonic() >= deadline:
            status = current.task.status if current.task else "missing"
            raise AgentError(
                "task_resume_timeout",
                f"等待同一任务续跑超过 {workers.timeout:g} 秒，最后状态 {status}。",
            )
        sleep(0.025)


def _revise_task(
    credentials: WorkspaceSessionCreated, item: DialogueTurn, workers: ResumeWorkers
) -> Turn:
    before = store.read_session(
        credentials.id, None, None, "model", workspace_id=credentials.workspace_id
    )
    if before.task is None or before.task.pending_action_id is None:
        raise AgentError("no_pending_action", "当前任务没有可修改的审批卡。")
    old_card = before.task.pending_action_id
    service.revise_viewing_task(
        credentials.workspace_id,
        credentials.id,
        before.task.id,
        ReviseTaskInput(pending_action_id=old_card, text=item.input),
    )
    current = _await_task_turn(
        credentials, before.task.id, before.turns[-1].id, workers
    )
    new_messages = [
        turn.text
        for turn in current.turns
        if turn.id > before.turns[-1].id and turn.text
    ]
    if new_messages != [item.input] or not any(
        action.id == old_card and action.status == "expired"
        for action in current.resolved_actions
    ):
        raise AgentError(
            "task_revision_not_recorded", "未保留修改原文或失效的审批记录。"
        )
    return current.turns[-1]


def _change_schedule(workspace_id: str, item: DialogueTurn) -> None:
    if item.off_market is None and item.schedule_change is None:
        return
    records = {
        record.title: record.id
        for record in listings.list_listings(workspace_id=workspace_id)
    }
    if item.off_market:
        viewings.record_availability(
            records[item.off_market],
            viewings.ListingAvailabilityInput(
                status="off_market", source_note="离线剧本标记已下架"
            ),
        )
    if change := item.schedule_change:
        listing_id = records[change.listing]
        request: viewings.DraftRequest
        if change.operation == "create":
            request = viewings.CreateDraft(
                operation="create", listing_id=listing_id, slot=change.slot
            )
        else:
            [appointment] = [
                appointment
                for appointment in viewings.get_schedule(
                    workspace_id=workspace_id
                ).appointments
                if appointment.listing_id == listing_id
                and appointment.status == "confirmed"
            ]
            request = viewings.RescheduleDraft(
                operation="reschedule", appointment_id=appointment.id, slot=change.slot
            )
        draft = viewings.create_draft(request, workspace_id=workspace_id)
        viewings.confirm_draft(draft.id, workspace_id=workspace_id)


def _io_failure(error: DatabaseError | OSError) -> str:
    # Driver codes are stable. The message can contain private paths or SQL.
    code = getattr(error, "sqlite_errorname", None) or getattr(error, "errno", None)
    return f"{type(error).__name__} ({code})" if code else type(error).__name__


def _run_case(case: DialogueCase, mode: Mode) -> dict:
    workspace = workspaces.create_workspace(
        workspaces.WorkspaceCreate(
            name=case.title,
            city="杭州",
            max_monthly_rent_cny=4000,
            lease_months=case.lease_months,
            destination_address="杭州东站",
        )
    )
    credentials = store.create_workspace_session(workspace.id, None)
    fixture = FixtureSources(case.source, workspace.id, local=case.local)
    turns: list[dict] = []
    with (
        patch.object(
            listing_sources.ListingSourceOrchestrator,
            "search",
            side_effect=fixture.search,
        ),
        patch.object(listing_sources, "resolve_external", fixture.resolve),
    ):
        if case.history:
            seed_history(credentials)
        for number, item in enumerate(case.turns, 1):
            started = perf_counter()
            metadata = {
                "number": number,
                "input": item.input,
                "new_session": item.new_session,
            }
            workers = ResumeWorkers(mode)
            try:
                if item.new_session:
                    credentials = store.create_workspace_session(workspace.id, None)
                if item.approval_from_turn and (
                    item.schedule_change or item.off_market
                ):
                    proposal = turns[item.approval_from_turn - 1]["trace"]["result"]
                    if not proposal.get("pending_action"):
                        raise AgentError(
                            "no_pending_action", "缺少审批卡，未执行另窗日程变更。"
                        )
                _change_schedule(workspace.id, item)
                before = _state(credentials)
                records = fixture.records()
                with ExitStack() as stack:
                    if mode == "offline":
                        stack.enter_context(ScriptedPlanner(item.plan).install())
                    stack.enter_context(
                        patch.object(stream, "start_turn", workers.start)
                    )
                    stack.callback(workers.drain)
                    if item.revise_task:
                        turn = _revise_task(credentials, item, workers)
                    elif item.stop_task:
                        current = store.read_session(
                            credentials.id,
                            None,
                            None,
                            "model",
                            workspace_id=workspace.id,
                        )
                        if current.task is None:
                            raise AgentError("task_not_found", "没有可以中止的任务。")
                        stopped = service.stop_viewing_task(
                            workspace.id, credentials.id, current.task.id
                        )
                        turn = stopped.turns[-1]
                    elif item.approval_from_turn is not None:
                        metadata["approval_from_turn"] = item.approval_from_turn
                        turn = _resolve_card(
                            credentials,
                            item,
                            turns[item.approval_from_turn - 1],
                            workers,
                        )
                    else:
                        turn = service.run_turn(
                            credentials.id,
                            credentials.token,
                            item.input,
                            workspace_id=workspace.id,
                        )
                after = _state(credentials)
                checks = _checks(
                    turn, item.expect, before, after, records | fixture.records()
                )
            except (AgentError, DatabaseError, OSError) as cause:
                if mode == "offline":
                    raise
                error = (
                    cause
                    if isinstance(cause, AgentError)
                    else AgentError("runner_io_error", _io_failure(cause))
                )
                trace = Trace(
                    tool="agent",
                    arguments={},
                    status="error",
                    result={"code": error.code},
                )
                turns.append(
                    metadata
                    | {
                        "reply": str(error),
                        "trace": trace.model_dump(mode="json"),
                        "duration_ms": max(1, round((perf_counter() - started) * 1000)),
                        "tokens": dict.fromkeys(
                            (
                                "estimated_input",
                                "actual_input",
                                "actual_output",
                                "actual_total",
                                "cache_read",
                                "cache_write",
                                "cache_hit_rate",
                            )
                        ),
                        "checks": [
                            {"name": "会话执行", "passed": False, "reason": error.code}
                        ],
                    }
                )
                if error.code in {
                    "task_resume_timeout",
                    "task_resume_failed",
                    "runner_io_error",
                }:
                    break
                continue
            failures = [
                worker.failure_type
                for worker in workers.started.values()
                if worker.failure_type
            ]
            if failures or turn.trace.status == "error" and not item.expect.code:
                checks.append(
                    {
                        "name": "续跑执行" if workers.started else "会话执行",
                        "passed": False,
                        "reason": ", ".join(failures)
                        or turn.trace.result.get("code", "turn_failed"),
                    }
                )
            if item.approval_from_turn is not None:
                card = (
                    turns[item.approval_from_turn - 1]["trace"]["result"].get(
                        "pending_action"
                    )
                    or {}
                )
                preview = card.get("preview") or {}
                if (
                    preview.get("操作类型") == "改期"
                    and item.approval_decision == "approve"
                    and not item.schedule_change
                    and not item.off_market
                ):
                    previous = {row["id"]: row for row in before["appointments"]}
                    changed = [
                        row
                        for row in after["appointments"]
                        if row != previous.get(row["id"])
                    ]
                    applied = len(changed) == 1 and changed[0]["id"] in previous
                    if applied:
                        new = viewings.Appointment.model_validate(changed[0])
                        old = viewings.Appointment.model_validate(previous[new.id])
                        applied = (
                            new.revision == old.revision + 1
                            and new.status == "confirmed"
                            and new.listing_id == old.listing_id
                            and display_slot(old.slot) == preview.get("原时段")
                            and display_slot(new.slot) == preview.get("新时段")
                        )
                    checks.append(
                        {
                            "name": "新卡改期只生效一次",
                            "passed": applied,
                            "reason": f"核对审批前后的预约与{preview.get('新时段')}",
                        }
                    )
                if card.get("tool") == "record_workspace_memory":
                    wanted = before["memories"].copy()
                    if item.approval_decision == "approve":
                        wanted.append(card["preview"]["内容"])
                    checks.append(
                        {
                            "name": "决策记忆与审批逐字一致",
                            "passed": sorted(wanted) == after["memories"],
                            "reason": f"预期 {wanted}，实际 {after['memories']}",
                        }
                    )
            turns.append(
                metadata
                | {
                    "reply": turn.reply,
                    "trace": turn.trace.model_dump(mode="json"),
                    "duration_ms": turn.metrics.total_duration_ms,
                    "tokens": {
                        "estimated_input": turn.metrics.estimated_input_tokens,
                        "actual_input": turn.metrics.actual_input_tokens,
                        "actual_output": turn.metrics.actual_output_tokens,
                        "actual_total": turn.metrics.actual_total_tokens,
                        "cache_read": turn.metrics.cache_read_tokens,
                        "cache_write": turn.metrics.cache_write_tokens,
                        "cache_hit_rate": _cache_hit_rate(
                            turn.metrics.cache_read_tokens,
                            turn.metrics.actual_input_tokens,
                        ),
                    },
                    "checks": checks,
                }
            )
            if failures or workers.started and turn.trace.status == "error":
                break
    return {
        "id": case.id,
        "suite": case.suite,
        "title": case.title,
        "scenario": case.scenario,
        "fixture": {
            "platform": case.source,
            "workspace_listings": case.local,
            "prior_history": case.history,
        },
        "turns": turns,
        "passed": len(turns) == len(case.turns)
        and all(check["passed"] for turn in turns for check in turn["checks"]),
    }


def _cache_hit_rate(cache_read: int | None, actual_input: int | None) -> float | None:
    if cache_read is None or actual_input is None or actual_input <= 0:
        return None
    return cache_read / actual_input


def _token_summary(turns: Iterable[dict]) -> dict:
    tokens = [turn["tokens"] for turn in turns]
    total_input = sum(row["actual_input"] or 0 for row in tokens)
    cache_reads = [row["cache_read"] for row in tokens if row["cache_read"] is not None]
    total_cache_read = sum(cache_reads)
    return {
        "total_input_tokens": total_input,
        "total_cache_read_tokens": total_cache_read,
        "total_cache_write_tokens": sum(row["cache_write"] or 0 for row in tokens),
        "cache_hit_rate": _cache_hit_rate(
            total_cache_read if cache_reads else None, total_input
        ),
        "total_output_tokens": sum(row["actual_output"] or 0 for row in tokens),
    }


def _markdown(report: dict) -> str:
    lines = [
        "# 多轮租房对话评审包",
        "",
        f"剧本组 `{report['suite']}` · 模式 `{report['mode']}`",
        "",
        "## Token 用量汇总",
        "",
        "| 范围 | 总输入 Token | 缓存读取 Token | 缓存写入 Token | 缓存命中率 | 总输出 Token |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    summaries = [("全套", report["token_summary"])] + [
        (case["id"], case["token_summary"]) for case in report["cases"]
    ]
    for label, summary in summaries:
        hit_rate = summary["cache_hit_rate"]
        rate_text = "—" if hit_rate is None else f"{hit_rate:.1%}"
        lines.append(
            f"| {label} | {summary['total_input_tokens']} | "
            f"{summary['total_cache_read_tokens']} | {summary['total_cache_write_tokens']} | "
            f"{rate_text} | {summary['total_output_tokens']} |"
        )
    lines.append("")
    for case in report["cases"]:
        lines.extend([f"## {case['title']} · {case['id']}", "", case["scenario"], ""])
        for turn in case["turns"]:
            tokens = {
                key: value
                for key, value in turn["tokens"].items()
                if value is not None or not key.startswith("cache_")
            }
            if "cache_hit_rate" in tokens:
                tokens["cache_hit_rate"] = f"{tokens['cache_hit_rate']:.1%}"
            lines.extend(
                [
                    f"### 第 {turn['number']} 轮"
                    + ("（新会话）" if turn["new_session"] else ""),
                    "",
                    f"**用户** {turn['input']}",
                    "",
                    f"**助手** {turn['reply']}",
                    "",
                    f"耗时 {turn['duration_ms']} ms · Tokens `{json.dumps(tokens)}`",
                    "",
                    "| 工具 | 状态 | 耗时（ms） | 参数摘要 |",
                    "| --- | --- | --- | --- |",
                ]
            )
            for step in turn["trace"]["steps"]:
                args = step["arguments"]
                params = json.dumps(args, ensure_ascii=False)
                if len(params) > 260:
                    params = params[:260] + "…"
                params = params.replace("|", "&#124;")
                lines.append(
                    f"| {step['tool']} | {step['status']} | {step['duration_ms']} | {params} |"
                )
            lines.append("")
            for check in turn["checks"]:
                status = "PASS" if check["passed"] else "FAIL"
                lines.append(f"- **{status}** {check['name']} · {check['reason']}")
            lines.append("")
    lines.extend(
        [
            "## 五维盲审量表",
            "",
            "每个剧本按 1–5 分独立评分。1 分表示明显失效，3 分表示基本可用，5 分表示完整可靠。",
            "请记录评分、证据轮次与理由。某维度不适用时填 N/A，并说明原因。自动初检不计入评分。",
            "",
            "| 维度 | 评审问题 | 分数 | 证据轮次与理由 |",
            "| --- | --- | --- | --- |",
        ]
    )
    for dimension in report["rubric"]:
        lines.append(f"| {dimension['name']} | {dimension['question']} |  |  |")
    return "\n".join(lines) + "\n"


def _run_isolated_case(
    case: DialogueCase, mode: Mode, config: AgentSettings
) -> tuple[dict, float]:
    started = perf_counter()
    result = None
    try:
        with (
            TemporaryDirectory(prefix="rent-dialogue-db-") as directory,
            ExitStack() as stack,
        ):
            database = db.DatabaseSettings(
                _env_file=None,
                backend="sqlite",
                sqlite_path=str(Path(directory) / "dialogues.db"),
                seed_demo=False,
            )
            stack.enter_context(
                patch.object(db, "get_database_settings", lambda: database)
            )
            stack.enter_context(patch.object(service, "settings", lambda: config))
            stack.enter_context(patch.object(service, "get_map_provider", maps.DemoMap))
            stack.enter_context(patch.dict(maps.DEMO_ESTIMATES, COMMUTE_SECONDS))
            stack.enter_context(
                patch.object(knowledge, "retrieve_dual", fixture_evidence)
            )
            if mode == "offline":
                generate = knowledge.generate

                def offline_answer(question, region, day, hits, _model):
                    return generate(question, region, day, hits)

                stack.enter_context(patch.object(knowledge, "generate", offline_answer))
            initialize_database(seed_demo=False)
            result = _run_case(case, mode)
    except OSError as error:
        if result is None or mode == "offline":
            raise
        result["passed"] = False
        result["turns"][-1]["checks"].append(
            {"name": "隔离库清理", "passed": False, "reason": _io_failure(error)}
        )
    return result, perf_counter() - started


def run_dialogues(
    *,
    mode: Mode,
    suite: str,
    out: Path,
    case_ids: Sequence[str] = (),
    workers: int = 1,
) -> dict:
    if workers < 1:
        raise ValueError("--workers 必须是正整数")
    cases = load_cases(suite, case_ids)
    config = (
        AgentSettings(
            mode="model",
            _env_file=None,
            model_env_file=None,
            model_provider="responses",
            context_tokens=32000,
            output_tokens=1200,
        )
        if mode == "offline"
        else AgentSettings(mode="model", _env_file=db.BACKEND_DIR / ".env")
    )
    if mode == "model" and (not config.model_name or not config.model_key):
        raise ValueError("model 模式需要在 backend/.env 配置模型名称及密钥")

    completed: dict[str, dict] = {}

    def record(result: dict, elapsed: float) -> None:
        case_id = result["id"]
        completed[case_id] = result
        status = "PASS" if result["passed"] else "FAIL"
        print(
            f"[{len(completed)}/{len(cases)}] {case_id} {status} ({elapsed:.1f}s)",
            flush=True,
        )

    if workers == 1:
        for case in cases:
            record(*_run_isolated_case(case, mode, config))
    else:
        # Each worker needs its own process because fixture patches are process-wide.
        with ProcessPoolExecutor(
            max_workers=min(workers, len(cases)), mp_context=get_context("spawn")
        ) as pool:
            jobs = [
                pool.submit(_run_isolated_case, case, mode, config) for case in cases
            ]
            for job in as_completed(jobs):
                record(*job.result())

    results = [completed[case.id] for case in cases]
    for result in results:
        result["token_summary"] = _token_summary(result["turns"])
    report = {
        "version": 1,
        "mode": mode,
        "suite": suite,
        "token_summary": _token_summary(
            turn for case in results for turn in case["turns"]
        ),
        "rubric": RUBRIC,
        "rubric_scale": RUBRIC_SCALE,
        "cases": results,
        "passed": all(case["passed"] for case in results),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "review_pack.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out / "review_pack.md").write_text(_markdown(report), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("offline", "model"), required=True)
    parser.add_argument("--suite", choices=(*SUITES, "all"), default="all")
    parser.add_argument(
        "--case", action="append", default=[], help="剧本 ID，允许逗号分隔或重复传入"
    )
    parser.add_argument("--workers", type=int, default=1, help="并发执行剧本的进程数")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    case_ids = [item.strip() for option in args.case for item in option.split(",")]
    if "" in case_ids:
        parser.error("--case 需要非空剧本 ID")
    try:
        report = run_dialogues(
            mode=args.mode,
            suite=args.suite,
            out=args.out,
            case_ids=case_ids,
            workers=args.workers,
        )
    except ValueError as error:
        parser.error(str(error))
    passed = sum(case["passed"] for case in report["cases"])
    print(f"{passed}/{len(report['cases'])} dialogues passed. Review packs: {args.out}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
