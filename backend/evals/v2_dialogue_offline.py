"""Isolated V2 HTTP dialogue evaluation. No online provider or V1 runner."""

import argparse
import copy
import hashlib
import hmac
import json
import secrets
import socket
import sqlite3
import sys
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient
from pydantic import HttpUrl
from pydantic_settings import DotEnvSettingsSource

from app.agent_core import ModelBudgetConfig
from app.integrations.embeddings import EmbeddingClient, RagEmbeddingSettings
from app.integrations.listing_sources import (
    ExternalSearchQuery,
    ExternalSearchResult,
    ExternalSearchStarted,
    ExternalSourceResult,
    SourceStatus,
)
from app.integrations.maps import DemoMap
from app.llm import (
    ModelProvider,
    ModelRequest,
    ModelResponse,
    ResponseCompletedEvent,
    TextBlock,
    TextDeltaEvent,
    TokenUsage,
    ToolCallBlock,
    ToolCallEvent,
    ToolResultBlock,
)
from app.rental import listings
from app.rental.candidate_facts import CandidateFactsService, VerificationFact
from app.rental.commute import Commute, Place
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.model_config import V2ModelSettings
from app.rental_agent.vectors import V2VectorSettings
from app.v2_main import create_v2_app
from evals.v2_dialogue_intents import (
    ExtraRejectRule,
    IntentMatchError,
    IntentMatchSession,
    validate_approval_receipt,
)
from evals.v2_dialogue_judge import assert_case
from evals.v2_dialogue_judge import require as _require
from evals.v2_dialogue_simulator import Core05UserSimulator, SimulatorError

CASES = ("core-05", "mixed-08")
WS = "/api/workspaces/default"


@lru_cache(maxsize=1)
def source_cases() -> dict[str, dict]:
    path = Path(__file__).with_name("dialogue_cases.json")
    cases = json.loads(path.read_text(encoding="utf-8"))
    return {case["id"]: case for case in cases if case["id"] in CASES}


class _BlockV1:
    def find_spec(self, fullname, path=None, target=None):
        if (
            fullname == "app.agent"
            or fullname.startswith("app.agent.")
            or fullname == "evals.run_dialogues"
        ):
            raise RuntimeError(f"V1 execution path disabled: {fullname}")
        return None


INPUTS = {
    key: tuple(turn["input"] for turn in case["turns"])
    for key, case in source_cases().items()
}


@contextmanager
def block_v1_imports() -> Generator[None, None, None]:
    """Prevent importing V1 execution paths into V2 evaluations."""
    blocker = _BlockV1()
    sys.meta_path.insert(0, blocker)
    try:
        yield
    finally:
        sys.meta_path.remove(blocker)


@contextmanager
def offline_only() -> Generator[None, None, None]:
    """Prevent dotenv reads and network connections even outside pytest."""
    connect = socket.socket.connect
    connect_ex = socket.socket.connect_ex
    resolve = socket.getaddrinfo

    def check_address(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6) and address[0] not in (
            "127.0.0.1",
            "::1",
        ):
            raise RuntimeError("Network disabled in offline evaluation")

    def local_connect(sock, address):
        check_address(sock, address)
        return connect(sock, address)

    def local_connect_ex(sock, address):
        check_address(sock, address)
        return connect_ex(sock, address)

    def local_resolve(host, *args, **kwargs):
        if host not in ("127.0.0.1", "::1", "localhost", None):
            raise RuntimeError("Network disabled in offline evaluation")
        return resolve(host, *args, **kwargs)

    with (
        block_v1_imports(),
        patch.object(DotEnvSettingsSource, "_read_env_file", return_value={}),
        patch.object(socket.socket, "connect", local_connect),
        patch.object(socket.socket, "connect_ex", local_connect_ex),
        patch.object(socket, "getaddrinfo", local_resolve),
    ):
        yield


def offer() -> listings.Listing:
    now = datetime(2026, 12, 16, 4, tzinfo=UTC)
    return listings.Listing(
        id="offline_xixing",
        title="西兴里开间",
        city="杭州",
        district="滨江区",
        monthly_rent_cny=3950,
        min_lease_months=6,
        address="滨江区示例路",
        source_kind="external",
        source_name="安居客",
        snapshot_date=date(2026, 12, 16),
        external_source=listings.ExternalSource(
            provider="anjuke",
            reference="offline_xixing",
            url=HttpUrl("https://example.invalid/xixing"),
            queried_at=now,
            rent_from_cny=3950,
            rent_to_cny=3950,
        ),
    )


class OfflinePlatform:
    def __init__(self, case: str) -> None:
        self.queries: list[ExternalSearchQuery] = []
        self.case = case

    def iter_search(
        self, query: ExternalSearchQuery
    ) -> Iterator[ExternalSearchStarted | ExternalSourceResult | ExternalSearchResult]:
        self.queries.append(query)
        offers = [offer()]
        if self.case == "core-05":
            base = offer()
            if base.external_source is None:
                raise ValueError("offline offer lacks source")
            offers = []
            for i, (title, rent, lease) in enumerate(
                (
                    ("江南长租公寓", 4100, 6),
                    ("西兴里开间", 3950, 6),
                    ("滨江春晓一居", 4200, 6),
                    ("安静平台一居", 4400, 6),
                    ("钱江苑一居", 3900, None),
                )
            ):
                source = base.external_source.model_copy(
                    update={
                        "reference": f"offline_{i}",
                        "rent_from_cny": rent,
                        "rent_to_cny": rent,
                    }
                )
                offers.append(
                    base.model_copy(
                        update={
                            "id": f"offline_{i}",
                            "title": title,
                            "monthly_rent_cny": rent,
                            "min_lease_months": lease,
                            "external_source": source,
                        }
                    )
                )
        records = [
            record
            for record in offers
            if record.city == query.city
            and record.monthly_rent_cny <= query.max_monthly_rent_cny
            and (record.min_lease_months or 0) <= query.lease_months
        ]
        status = SourceStatus(
            provider="anjuke",
            label="安居客",
            status="ok",
            count=len(records),
            cache_status="live",
        )
        yield ExternalSearchStarted(
            city=query.city, providers=["anjuke"], keyword=query.keyword
        )
        yield ExternalSourceResult(
            provider="anjuke",
            status=status,
            matches=records,
            pending_confirmation=[],
            partial=False,
        )
        yield ExternalSearchResult(
            matches=records,
            pending_confirmation=[],
            partial=False,
            cache_status="live",
            source_statuses=[status],
            empty_reason=None if records else "over_budget",
        )


class OfflineMap(DemoMap):
    async def transit(
        self, origins: set[Place], destination: Place
    ) -> dict[Place, Commute]:
        seconds = {"武林路": 1200, "黄龙路": 2100, "西湖区示例路": 2700}
        return {
            origin: Commute(
                status="estimated",
                source="demo",
                duration_seconds=seconds.get(origin.address, 3600),
            )
            for origin in origins
        }


def _user(request: ModelRequest) -> str:
    for message in reversed(request.messages):
        if message.role == "user":
            value = "".join(b.text for b in message.content if isinstance(b, TextBlock))
            if not value.startswith("【最新动态工作区】"):
                return value
    return ""


def _results(request: ModelRequest) -> list[ToolResultBlock]:
    result: list[ToolResultBlock] = []
    for message in reversed(request.messages):
        if message.role == "user":
            value = "".join(b.text for b in message.content if isinstance(b, TextBlock))
            if not value.startswith("【最新动态工作区】"):
                break
        if message.role == "tool":
            result.extend(b for b in message.content if isinstance(b, ToolResultBlock))
    return list(reversed(result))


def _tool_payloads(request: ModelRequest, tool_name: str) -> list[dict]:
    return [
        json.loads(b.content)
        for message in request.messages
        if message.role == "tool"
        for b in message.content
        if isinstance(b, ToolResultBlock) and b.name == tool_name
    ]


def _search_reply(payload: dict, *, quiet: bool = False) -> str:
    matches = "、".join(item["title"] for item in payload["matches"]) or "无"
    pending = (
        "、".join(item["title"] for item in payload["pending_confirmation"]) or "无"
    )
    prefix = "安静优先为软偏好，噪声仍需核实。" if quiet else ""
    return f"{prefix}合格：{matches}；待补全：{pending}。"


def _write_result(block: ToolResultBlock) -> dict:
    if block.name == "save_external_candidate":
        _require("用户已拒绝" in block.content, "expected rejected platform save")
        return {"status": "rejected"}
    if block.name == "import_listing":
        result = json.loads(block.content)
        _require(result.get("status") == "completed", result)
        return result
    if block.name in ("record_workspace_memory", "update_workspace_preferences"):
        start = block.content.find("{")
        _require(block.content.startswith("已") and start >= 0, block.content)
        return json.loads(block.content[start:])
    raise ValueError(block.name)


class OfflineModel:
    """A deterministic planner; tool outputs and approval decisions drive each next step."""

    def __init__(self, case: str) -> None:
        self.case = case
        self.calls: list[dict[str, object]] = []

    def generate(self, request: ModelRequest) -> ModelResponse:
        response = None
        for event in self.stream(request):
            if isinstance(event, ResponseCompletedEvent):
                response = event.response
        if response is None:
            raise RuntimeError("model did not complete")
        return response

    def _plan_core_05(
        self, request: ModelRequest, user: str, results: list[ToolResultBlock]
    ) -> tuple[list[tuple[str, dict[str, object]]], str]:
        prior = _tool_payloads(request, "search_listings")
        budget = (
            prior[-1]["applied_criteria"]["effective"]["max_monthly_rent_cny"]
            if prior
            else 4500
        )
        quiet = any(
            "优先安静" in b.text
            for m in request.messages
            if m.role == "user"
            for b in m.content
            if isinstance(b, TextBlock)
        )
        calls: list[tuple[str, dict[str, object]]] = []
        reply = "请说明沿用刚才条件还是按原预算找房？"
        if not results and user == INPUTS[self.case][0]:
            calls = [
                ("search_listings", {"scope": scope, "max_monthly_rent_cny": 4500})
                for scope in ("workspace", "platform")
            ]
        elif not results and user in (INPUTS[self.case][1], INPUTS[self.case][4]):
            calls = [
                (
                    "search_listings",
                    {"scope": "workspace", "max_monthly_rent_cny": budget},
                )
            ]
        elif not results and user == INPUTS[self.case][5]:
            calls = [("search_listings", {"scope": "workspace"})]
        elif not results and user == INPUTS[self.case][2]:
            workspace = next(
                p for p in reversed(prior) if p.get("scope") == "workspace"
            )
            calls = [
                (
                    "compare_listings",
                    {
                        "scope": "workspace",
                        "listing_ids": [x["id"] for x in workspace["matches"]],
                        "overrides": {"max_monthly_rent_cny": budget},
                    },
                )
            ]
        if results and results[-1].name == "compare_listings":
            comparison = json.loads(results[-1].content)
            ranked = [
                x
                for x in comparison.get("items", [])
                if x.get("commute", {}).get("duration_seconds") is not None
            ]
            if ranked:
                best = min(ranked, key=lambda x: x["commute"]["duration_seconds"])
                reply = f"按通勤估算，{best['title']} 最短。"
        elif results:
            searches = [
                json.loads(b.content) for b in results if b.name == "search_listings"
            ]
            if searches:
                reply = " ".join(_search_reply(p, quiet=quiet) for p in searches)
        return calls, reply

    def _plan_mixed_08(
        self, request: ModelRequest, user: str, results: list[ToolResultBlock]
    ) -> tuple[list[tuple[str, dict[str, object]]], str]:
        calls: list[tuple[str, dict[str, object]]] = []
        reply = "请通过审批卡处理当前操作。"
        if user == INPUTS[self.case][0] and not results:
            calls = [
                (
                    "search_listings",
                    {
                        "scope": "platform",
                        "providers": ["anjuke"],
                        "skip_district_priority": True,
                    },
                )
            ]
        elif user == INPUTS[self.case][1]:
            names = [b.name for b in results]
            if not names:
                previous = _tool_payloads(request, "search_listings")
                match = next(
                    x for x in previous[-1]["matches"] if x["title"] == "西兴里开间"
                )
                calls = [
                    (
                        "save_external_candidate",
                        {"snapshot_ids": [match["snapshot_id"]]},
                    )
                ]
            elif names[-1] == "save_external_candidate":
                _write_result(results[-1])
                calls = [
                    (
                        "import_listing",
                        {
                            "source_text": "手录房源：手录庭院，杭州，月租3500，租期6个月",
                            "extracted": {
                                "title": "手录庭院",
                                "city": "杭州",
                                "monthly_rent_cny": 3500,
                                "min_lease_months": 6,
                            },
                        },
                    )
                ]
            elif names[-1] == "import_listing":
                _write_result(results[-1])
                calls = [
                    (
                        "record_workspace_memory",
                        {"category": "preference", "content": "优先采光"},
                    )
                ]
            elif names[-1] == "record_workspace_memory":
                _write_result(results[-1])
                calls = [
                    ("update_workspace_preferences", {"max_monthly_rent_cny": 4500})
                ]
            elif names[-1] == "update_workspace_preferences":
                _write_result(results[-1])
                calls = [("search_listings", {"scope": "workspace"})]
            else:
                by_name = {b.name: b for b in results}
                rejected = _write_result(by_name["save_external_candidate"])
                imported = _write_result(by_name["import_listing"])
                memory = _write_result(by_name["record_workspace_memory"])
                updated = _write_result(by_name["update_workspace_preferences"])
                _require(
                    rejected["status"] == "rejected"
                    and bool(memory.get("content"))
                    and bool(updated.get("max_monthly_rent_cny")),
                    results,
                )
                search = json.loads(by_name["search_listings"].content)
                saved_title = next(
                    (
                        x["title"]
                        for x in search["matches"]
                        if x["title"] == imported["title"]
                    ),
                    None,
                )
                _require(saved_title is not None, imported)
                external = next(
                    payload
                    for payload in _tool_payloads(request, "search_listings")
                    if payload.get("scope") == "platform"
                )
                title = next(
                    x["title"]
                    for x in external["matches"]
                    if x["title"] == "西兴里开间"
                )
                reply = (
                    f"已跳过{title}的约看，已补录到候选，已记录决策记忆，"
                    f"已更新工作区找房条件。{_search_reply(search)}"
                )
                return calls, reply
        if results and results[-1].name == "search_listings":
            reply = _search_reply(json.loads(results[-1].content))
        return calls, reply

    def stream(
        self, request: ModelRequest, *, cancel_event: Event | None = None
    ) -> Iterator[TextDeltaEvent | ToolCallEvent | ResponseCompletedEvent]:
        user = _user(request)
        results = _results(request)
        if self.case == "core-05":
            calls, reply = self._plan_core_05(request, user, results)
        else:
            calls, reply = self._plan_mixed_08(request, user, results)
        self.calls.append(
            {
                "user": user,
                "after": [b.name for b in results],
                "calls": [name for name, _ in calls],
                "arguments": [{"tool": name, "args": args} for name, args in calls],
            }
        )
        usage = TokenUsage(input_tokens=32, output_tokens=16, total_tokens=48)
        if calls:
            blocks = tuple(
                ToolCallBlock(
                    id=f"offline_{len(self.calls)}_{i}", name=name, arguments=args
                )
                for i, (name, args) in enumerate(calls)
            )
            for block in blocks:
                yield ToolCallEvent(call=block)
            yield ResponseCompletedEvent(
                response=ModelResponse(
                    content=blocks,
                    stop_reason="tool_use",
                    usage=usage,
                    provider_model="offline",
                )
            )
        else:
            yield TextDeltaEvent(text=reply)
            yield ResponseCompletedEvent(
                response=ModelResponse(
                    content=(TextBlock(text=reply),),
                    stop_reason="stop",
                    usage=usage,
                    provider_model="offline",
                )
            )


def _checked(response):
    _require(response.is_success, f"HTTP {response.status_code}: {response.text[:500]}")
    return response.json()


def _wait(
    client: TestClient,
    path: str,
    previous: str | None = None,
    *,
    timeout_seconds: float = 15.0,
) -> dict:
    deadline = monotonic() + timeout_seconds
    while monotonic() < deadline:
        view = _checked(client.get(path, params={"limit": 200}))
        card = view["pending_approval"]
        if (card and card["id"] != previous) or not view["active_task"]:
            return view
        sleep(0.01)
    raise TimeoutError("V2 session did not settle")


def _state(db: Path) -> dict:
    with closing(sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        return {
            "budget": conn.execute(
                "SELECT max_monthly_rent_cny FROM workspaces WHERE id='default'"
            ).fetchone()[0],
            "workspace": dict(
                conn.execute(
                    "SELECT city, max_monthly_rent_cny, lease_months, destination_address, preferences_text FROM workspaces WHERE id='default'"
                ).fetchone()
            ),
            "listing_facts": [
                dict(row)
                for row in conn.execute(
                    "SELECT id, title, city, monthly_rent_cny, min_lease_months, source_kind FROM listings WHERE workspace_id='default' ORDER BY title"
                )
            ],
            "listings": [
                r[0]
                for r in conn.execute(
                    "SELECT title FROM listings WHERE workspace_id='default' ORDER BY title"
                )
            ],
            "memories": [
                r[0]
                for r in conn.execute(
                    "SELECT content FROM workspace_memories WHERE workspace_id='default' ORDER BY content"
                )
            ],
            "appointments": conn.execute(
                "SELECT count(*) FROM viewing_appointments a JOIN listings l ON l.id=a.listing_id WHERE l.workspace_id='default'"
            ).fetchone()[0],
        }


def _task_outcome(db: Path, task_id: str) -> tuple[str, str | None]:
    with closing(sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)) as conn:
        row = conn.execute(
            "SELECT status, error_code FROM tasks WHERE id=?", (task_id,)
        ).fetchone()
        _require(row is not None, "task not persisted")
        return row[0], row[1]


def _task_status(db: Path, task_id: str) -> str:
    return _task_outcome(db, task_id)[0]


def _seed_workspace(client: TestClient, case: str) -> None:
    _checked(
        client.patch(
            WS,
            json={
                "city": "杭州",
                "max_monthly_rent_cny": 4000,
                "lease_months": 12,
                "destination_address": "杭州东站",
            },
        )
    )
    seeds = [
        ("安静庭院", 4300, 6, "西湖区示例路"),
        ("武林路开间", 3800, 6, "武林路"),
        ("黄龙阁一居", 3950, 6, "黄龙路"),
        ("城北公寓", 3900, None, "城北路"),
    ]
    if case == "mixed-08":
        seeds = seeds[1:] + [
            ("超预算候选", 5000, 6, "示例路"),
            ("长租期候选", 3900, 24, "示例路"),
            ("异城候选", 3900, 6, "示例路"),
        ]
    for title, rent, lease, address in seeds:
        _checked(
            client.post(
                "/api/listings",
                json={
                    "title": title,
                    "city": "上海" if title == "异城候选" else "杭州",
                    "monthly_rent_cny": rent,
                    "min_lease_months": lease,
                    "address": address,
                },
            )
        )


def _reduce_trace(
    tool_name: str | None,
    details: dict,
    *,
    include_status: bool = False,
) -> dict:
    # Store only selected facts from the HTTP response, never raw URLs or model context.
    trace = {
        "tool": tool_name,
        "scope": details.get("scope"),
        "criteria": details.get("applied_criteria", {}).get("effective"),
        "long_term": details.get("applied_criteria", {}).get("long_term"),
        "source_label": details.get("source_label"),
        "source_statuses": details.get("source_statuses", []),
        "match_facts": details.get("matches", []),
        "pending_facts": details.get("pending_confirmation", []),
        "items": details.get("items", []),
        "matches": [x.get("title") for x in details.get("matches", [])],
        "pending": [x.get("title") for x in details.get("pending_confirmation", [])],
        "commutes": [
            {
                "title": x["title"],
                "seconds": x.get("commute", {}).get("duration_seconds"),
                "status": x.get("commute", {}).get("status"),
            }
            for x in details.get("items", [])
        ],
    }
    if include_status:
        trace["status"] = details.get("status")
    return trace


def _parse_json_column(raw: object) -> Any:
    if raw is None:
        return None
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8")
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None
    return raw


def _persisted_tool_result_status(
    block: Mapping[str, Any], details: Mapping[str, Any]
) -> str | None:
    """Infer terminal status only from a self-consistent persisted tool receipt."""
    call_id = block.get("tool_call_id")
    tool_name = block.get("name")
    is_error = details.get("is_error")
    if (
        block.get("type") != "tool_result"
        or not isinstance(call_id, str)
        or not call_id
        or details.get("tool_call_id") != call_id
        or not isinstance(tool_name, str)
        or not tool_name
        or details.get("tool_name") != tool_name
        or not isinstance(is_error, bool)
        or block.get("is_error") is not is_error
    ):
        return None
    return "failed" if is_error else "completed"


def _read_tool_events(
    db: Path, session_id: str, *, after_message_id: int
) -> tuple[list[dict[str, Any]], int]:
    """Read raw in-memory tool_result events directly from isolated SQLite messages."""
    events: list[dict[str, Any]] = []
    max_id = after_message_id
    with closing(sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, content_json, meta_json, details_json, structured_json
            FROM messages
            WHERE session_id = ? AND role = 'tool_result' AND id > ?
            ORDER BY id ASC
            """,
            (session_id, after_message_id),
        ).fetchall()
    for row in rows:
        row_id = int(row["id"])
        if row_id > max_id:
            max_id = row_id
        raw_content = _parse_json_column(row["content_json"])
        block: Mapping[str, Any] = (
            next((item for item in raw_content if isinstance(item, Mapping)), {})
            if isinstance(raw_content, list)
            else {}
        )
        raw_meta = _parse_json_column(row["meta_json"])
        meta: Mapping[str, Any] = raw_meta if isinstance(raw_meta, Mapping) else {}
        raw_details = _parse_json_column(row["details_json"])
        details: Any = (
            dict(raw_details) if isinstance(raw_details, Mapping) else raw_details
        )
        raw_structured = _parse_json_column(row["structured_json"])
        structured: Any = (
            dict(raw_structured)
            if isinstance(raw_structured, Mapping)
            else raw_structured
        )
        details_map: Mapping[str, Any] = details if isinstance(details, Mapping) else {}
        structured_map: Mapping[str, Any] = (
            structured if isinstance(structured, Mapping) else {}
        )
        tool_call_id = block.get("tool_call_id")
        if tool_call_id is None:
            tool_call_id = details_map.get("tool_call_id")
        tool_name = block.get("name")
        if tool_name is None:
            tool_name = details_map.get("tool_name")
        call_index = meta.get("call_index")
        if call_index is None:
            call_index = details_map.get("call_index")
        completion_order = meta.get("completion_order")
        if completion_order is None:
            completion_order = details_map.get("completion_order")
        duration_ms = meta.get("duration_ms")
        if duration_ms is None:
            duration_ms = details_map.get("duration_ms")
        status = details_map.get("status")
        if status is None:
            status = structured_map.get("status")
        if status is None:
            status = _persisted_tool_result_status(block, details_map)
        events.append(
            {
                "tool_call_id": tool_call_id,
                "tool_name": tool_name,
                "batch_message_id": meta.get("batch_message_id"),
                "call_index": call_index,
                "completion_order": completion_order,
                "duration_ms": duration_ms,
                "status": status,
                "details": details,
                "structured": structured,
            }
        )
    return events, max_id


class DialogueTurnFailure(RuntimeError):
    """Structured, secret-free failure emitted by shared V2 dialogue execution."""

    def __init__(
        self,
        *,
        case: str,
        stage: str,
        failed_turn: int,
        error_code: str,
        task_status: str | None = None,
        http_status: int | None = None,
        turns: list[dict[str, Any]] | None = None,
        model_calls: int = 0,
        platform_queries: int = 0,
        context_metrics: dict[str, Any] | None = None,
        assistant_messages: list[dict[str, Any]] | None = None,
        turn_assistant_messages: list[list[dict[str, Any]]] | None = None,
        judge_error: BaseException | None = None,
        partial_turn: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(f"{case} turn {failed_turn} failed ({error_code})")
        self.case = case
        self.stage = stage
        self.failed_turn = failed_turn
        self.error_code = error_code
        self.task_status = task_status
        self.http_status = http_status
        self.turns = turns or []
        self.model_calls = model_calls
        self.platform_queries = platform_queries
        self.context_metrics = context_metrics or {}
        self.assistant_messages = assistant_messages or []
        self.turn_assistant_messages = turn_assistant_messages or []
        self.judge_error = judge_error
        self.partial_turn = partial_turn


def extract_assistant_tool_reasoning(
    new_messages: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Extract only tool call names and arguments from assistant messages (no thinking)."""
    entries: list[dict[str, Any]] = []
    for message in new_messages:
        if message.get("role") != "assistant":
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        tool_calls = [
            block
            for block in content
            if isinstance(block, dict) and block.get("type") == "tool_call"
        ]
        entries.append(
            {
                "calls": [str(block.get("name", "")) for block in tool_calls],
                "arguments": [
                    {
                        "tool": str(block.get("name", "")),
                        "args": dict(block["arguments"])
                        if isinstance(block.get("arguments"), dict)
                        else {},
                    }
                    for block in tool_calls
                ],
            }
        )
    return entries


def _assert_case(case: str, turns: list[dict]) -> None:
    assert_case(case, turns, source_cases()[case]["turns"])


_CANONICAL_OFFLINE_PLATFORM = OfflinePlatform
_CANONICAL_PLATFORM_ITER_SEARCH = OfflinePlatform.iter_search
_CANONICAL_OFFLINE_MAP = OfflineMap
_CANONICAL_MAP_TRANSIT = OfflineMap.transit
_CANONICAL_EMBEDDING_CLIENT = EmbeddingClient
_CANONICAL_EMBED_METHOD = EmbeddingClient.embed_texts
_CANONICAL_RAG_EMBEDDING_SETTINGS = RagEmbeddingSettings
_CANONICAL_V2_DB_SETTINGS = V2DatabaseSettings
_CANONICAL_V2_VECTOR_SETTINGS = V2VectorSettings
_CANONICAL_CANDIDATE_SERVICE = CandidateFactsService
_CANONICAL_CREATE_V2_APP = create_v2_app
_PROVENANCE_HMAC_KEY = secrets.token_bytes(32)
_REPO_ROOT = Path(__file__).resolve().parents[2]
_AUDITED_CASE_TURNS_SHA256: dict[str, str] = {
    "core-05": "dcb2f45b28939b05aafa103b2971073277bdd4abb34aefe99cce0538097556e5",
    "mixed-08": "174e4489ca8589f3a60278631ade8e3c8d494711da450742f74cba6f9bea19d9",
}
_AUDITED_CASE_FULL_SHA256: dict[str, str] = {
    "core-05": "212df2999a46f498009260a9539abae7a4f72d6f04b2ab22d063c8a5d3e4a6ca",
    "mixed-08": "ff368802b35be269e93df6f98d04425a106ca5d8ce7f9a5f1d2e26398731e46e",
}


def _canonical_json_sha256(value: object) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def has_symlink_or_junction(path: Path) -> bool:
    """Return True if path or any existing ancestor is a symlink or Windows junction."""
    for candidate in (path, *path.parents):
        try:
            if candidate.is_symlink() or candidate.is_junction():
                return True
        except OSError:
            return True
    return False


def paths_overlap(first: Path, second: Path) -> bool:
    """Return True if two filesystem paths are identical or nested."""
    a = first.resolve()
    b = second.resolve()
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


_paths_overlap = paths_overlap

SAFE_PROVENANCE_REASONS = frozenset(
    {
        "unsupported_case",
        "symlink_or_junction_blocked",
        "untrusted_temp_storage",
        "shared_directory_overlap",
        "non_fresh_temp_storage",
        "untrusted_db_settings",
        "untrusted_vector_settings",
        "untrusted_platform_source",
        "untrusted_map_provider",
        "untrusted_embedding_provider",
        "source_turns_tampered",
        "source_cases_unreadable",
        "source_cases_tampered",
        "unverified_execution_source",
    }
)


@dataclass(frozen=True)
class ExecutionProvenance:
    """HMAC-signed execution provenance emitted only by real execute_v2_case."""

    case: str
    run_nonce: str
    turns_sha256: str
    full_case_sha256: str
    trusted_inputs: tuple[str, ...]
    verified_root: Path
    verified_temp_dir: Path
    verified_sqlite: Path
    verified_chroma: Path
    signature: str


def _provenance_signature(
    *,
    case: str,
    run_nonce: str,
    turns_sha256: str,
    full_case_sha256: str,
    trusted_inputs: tuple[str, ...],
    verified_root: Path,
    verified_temp_dir: Path,
    verified_sqlite: Path,
    verified_chroma: Path,
) -> str:
    payload = _canonical_json_sha256(
        {
            "case": case,
            "run_nonce": run_nonce,
            "turns_sha256": turns_sha256,
            "full_case_sha256": full_case_sha256,
            "trusted_inputs": list(trusted_inputs),
            "verified_root": str(verified_root),
            "verified_temp_dir": str(verified_temp_dir),
            "verified_sqlite": str(verified_sqlite),
            "verified_chroma": str(verified_chroma),
        }
    )
    return hmac.new(
        _PROVENANCE_HMAC_KEY, payload.encode("utf-8"), hashlib.sha256
    ).hexdigest()


def _sign_execution_provenance(
    *,
    case: str,
    run_nonce: str,
    turns_sha256: str,
    full_case_sha256: str,
    trusted_inputs: tuple[str, ...],
    verified_root: Path,
    verified_temp_dir: Path,
    verified_sqlite: Path,
    verified_chroma: Path,
) -> ExecutionProvenance:
    signature = _provenance_signature(
        case=case,
        run_nonce=run_nonce,
        turns_sha256=turns_sha256,
        full_case_sha256=full_case_sha256,
        trusted_inputs=trusted_inputs,
        verified_root=verified_root,
        verified_temp_dir=verified_temp_dir,
        verified_sqlite=verified_sqlite,
        verified_chroma=verified_chroma,
    )
    return ExecutionProvenance(
        case=case,
        run_nonce=run_nonce,
        turns_sha256=turns_sha256,
        full_case_sha256=full_case_sha256,
        trusted_inputs=trusted_inputs,
        verified_root=verified_root,
        verified_temp_dir=verified_temp_dir,
        verified_sqlite=verified_sqlite,
        verified_chroma=verified_chroma,
        signature=signature,
    )


def verify_execution_provenance(
    provenance: object, *, expected_case: str | None = None
) -> bool:
    """Verify an ExecutionProvenance was legitimately signed in this process."""
    if type(provenance) is not ExecutionProvenance:
        return False
    if provenance.case not in _AUDITED_CASE_TURNS_SHA256:
        return False
    if expected_case is not None and provenance.case != expected_case:
        return False
    if provenance.turns_sha256 != _AUDITED_CASE_TURNS_SHA256[provenance.case]:
        return False
    if provenance.full_case_sha256 != _AUDITED_CASE_FULL_SHA256[provenance.case]:
        return False
    expected_sig = _provenance_signature(
        case=provenance.case,
        run_nonce=provenance.run_nonce,
        turns_sha256=provenance.turns_sha256,
        full_case_sha256=provenance.full_case_sha256,
        trusted_inputs=provenance.trusted_inputs,
        verified_root=provenance.verified_root,
        verified_temp_dir=provenance.verified_temp_dir,
        verified_sqlite=provenance.verified_sqlite,
        verified_chroma=provenance.verified_chroma,
    )
    return hmac.compare_digest(provenance.signature, expected_sig)


def _extract_turn_final_reply_info(
    new_messages: Sequence[Mapping[str, Any]], *, task_status: str
) -> dict[str, Any]:
    """Extract only the current turn's final assistant TextBlock content (no thinking)."""
    if not new_messages:
        return {"text": None, "presence": "no_turn_messages"}
    last_msg = new_messages[-1]
    if last_msg.get("role") != "assistant":
        return {"text": None, "presence": "incomplete_no_final_assistant_message"}
    content = last_msg.get("content")
    text = (
        "".join(
            str(b.get("text", ""))
            for b in content
            if isinstance(b, Mapping) and b.get("type") == "text"
        )
        if isinstance(content, Sequence) and not isinstance(content, (str, bytes))
        else ""
    )
    if text:
        return {"text": text, "presence": "present"}
    if task_status == "waiting_approval":
        return {"text": "", "presence": "waiting_approval_no_text"}
    if task_status in ("timeout", "failed", "stopped", "interrupted", "unknown"):
        return {"text": None, "presence": "no_final_assistant_text"}
    return {"text": "", "presence": "empty_reply"}


def _verify_provenance_storage(
    *,
    root: Path,
    folder: Path,
    db: Path,
    chroma_dir: Path,
    settings: V2DatabaseSettings,
    vector_settings: V2VectorSettings,
    preexisting_db: bool,
    preexisting_chroma: bool,
) -> tuple[tuple[Path, Path, Path, Path] | None, str | None]:
    """Validate temp storage isolation, non-symlink boundaries, and DB/vector settings."""
    if any(has_symlink_or_junction(p) for p in (root, folder, db, chroma_dir)):
        return None, "symlink_or_junction_blocked"
    try:
        resolved_root = root.resolve(strict=True)
        resolved_folder = folder.resolve(strict=True)
        resolved_db = db.resolve()
        resolved_chroma = chroma_dir.resolve()
    except OSError:
        return None, "untrusted_temp_storage"
    if (
        not resolved_folder.is_relative_to(resolved_root)
        or resolved_folder == resolved_root
    ):
        return None, "untrusted_temp_storage"
    if (
        not resolved_db.is_relative_to(resolved_folder)
        or not resolved_chroma.is_relative_to(resolved_folder)
        or paths_overlap(resolved_db, resolved_chroma)
    ):
        return None, "untrusted_temp_storage"
    if paths_overlap(resolved_folder, _REPO_ROOT / ".local"):
        return None, "shared_directory_overlap"
    if preexisting_db or preexisting_chroma:
        return None, "non_fresh_temp_storage"
    if (
        type(settings) is not _CANONICAL_V2_DB_SETTINGS
        or settings.backend != "sqlite"
        or settings.seed_demo is not False
        or Path(settings.sqlite_path).resolve() != resolved_db
    ):
        return None, "untrusted_db_settings"
    if (
        type(vector_settings) is not _CANONICAL_V2_VECTOR_SETTINGS
        or Path(vector_settings.chroma_path).resolve() != resolved_chroma
    ):
        return None, "untrusted_vector_settings"
    return (resolved_root, resolved_folder, resolved_db, resolved_chroma), None


def _verify_provenance_providers(
    *,
    platform: Any,
    candidates: Any,
    embeddings: Any,
    allow_online_embeddings: bool,
) -> str | None:
    """Validate that offline platform, map, and local embedding bindings are untampered."""
    if (
        create_v2_app is not _CANONICAL_CREATE_V2_APP
        or OfflinePlatform is not _CANONICAL_OFFLINE_PLATFORM
        or type(platform) is not _CANONICAL_OFFLINE_PLATFORM
        or type(platform).iter_search is not _CANONICAL_PLATFORM_ITER_SEARCH
    ):
        return "untrusted_platform_source"
    if (
        OfflineMap is not _CANONICAL_OFFLINE_MAP
        or type(candidates) is not _CANONICAL_CANDIDATE_SERVICE
        or type(candidates.map_provider) is not _CANONICAL_OFFLINE_MAP
        or type(candidates.map_provider).transit is not _CANONICAL_MAP_TRANSIT
    ):
        return "untrusted_map_provider"
    if (
        EmbeddingClient is not _CANONICAL_EMBEDDING_CLIENT
        or type(embeddings) is not _CANONICAL_EMBEDDING_CLIENT
        or type(embeddings).embed_texts is not _CANONICAL_EMBED_METHOD
        or type(embeddings.settings) is not _CANONICAL_RAG_EMBEDDING_SETTINGS
        or embeddings.settings.embedding_provider != "local"
        or embeddings.settings.embedding_api_key is not None
        or embeddings.settings.rerank_enabled is not False
        or allow_online_embeddings is not False
    ):
        return "untrusted_embedding_provider"
    return None


def _verify_provenance_case_fingerprints(
    *,
    case: str,
    source_turns: Sequence[Mapping[str, Any]],
    match_intents: bool,
) -> tuple[tuple[str, str] | None, str | None]:
    """Validate in-memory turns and on-disk dialogue_cases.json SHA256 fingerprints."""
    turns_sha = _canonical_json_sha256(list(source_turns))
    if turns_sha != _AUDITED_CASE_TURNS_SHA256[case]:
        return None, "source_turns_tampered"
    if not match_intents:
        current_inputs = tuple(INPUTS.get(case, ()))
        expected_inputs = tuple(str(t.get("input", "")) for t in source_turns)
        if current_inputs != expected_inputs:
            return None, "source_turns_tampered"

    cases_file = Path(__file__).with_name("dialogue_cases.json")
    if has_symlink_or_junction(cases_file):
        return None, "symlink_or_junction_blocked"
    try:
        disk_cases = json.loads(cases_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, "source_cases_unreadable"
    disk_entry = next(
        (
            item
            for item in disk_cases
            if isinstance(item, Mapping) and item.get("id") == case
        ),
        None,
    )
    if disk_entry is None:
        return None, "source_cases_tampered"
    full_sha = _canonical_json_sha256(disk_entry)
    disk_turns_sha = _canonical_json_sha256(disk_entry.get("turns"))
    if (
        full_sha != _AUDITED_CASE_FULL_SHA256[case]
        or disk_turns_sha != _AUDITED_CASE_TURNS_SHA256[case]
    ):
        return None, "source_cases_tampered"
    return (turns_sha, full_sha), None


def _verify_local_execution_provenance(
    *,
    case: str,
    root: Path,
    folder: Path,
    db: Path,
    chroma_dir: Path,
    settings: V2DatabaseSettings,
    vector_settings: V2VectorSettings,
    platform: Any,
    candidates: Any,
    embeddings: Any,
    allow_online_embeddings: bool,
    source_turns: Sequence[Mapping[str, Any]],
    match_intents: bool,
    preexisting_db: bool,
    preexisting_chroma: bool,
) -> tuple[ExecutionProvenance | None, str | None]:
    if case not in _AUDITED_CASE_TURNS_SHA256:
        return None, "unsupported_case"
    storage_paths, storage_err = _verify_provenance_storage(
        root=root,
        folder=folder,
        db=db,
        chroma_dir=chroma_dir,
        settings=settings,
        vector_settings=vector_settings,
        preexisting_db=preexisting_db,
        preexisting_chroma=preexisting_chroma,
    )
    if storage_err is not None or storage_paths is None:
        return None, storage_err or "untrusted_temp_storage"
    provider_err = _verify_provenance_providers(
        platform=platform,
        candidates=candidates,
        embeddings=embeddings,
        allow_online_embeddings=allow_online_embeddings,
    )
    if provider_err is not None:
        return None, provider_err
    fingerprints, fp_err = _verify_provenance_case_fingerprints(
        case=case,
        source_turns=source_turns,
        match_intents=match_intents,
    )
    if fp_err is not None or fingerprints is None:
        return None, fp_err or "source_cases_tampered"

    resolved_root, resolved_folder, resolved_db, resolved_chroma = storage_paths
    turns_sha, full_sha = fingerprints
    trusted_inputs = tuple(str(t["input"]) for t in source_turns)
    proof = _sign_execution_provenance(
        case=case,
        run_nonce=secrets.token_hex(16),
        turns_sha256=turns_sha,
        full_case_sha256=full_sha,
        trusted_inputs=trusted_inputs,
        verified_root=resolved_root,
        verified_temp_dir=resolved_folder,
        verified_sqlite=resolved_db,
        verified_chroma=resolved_chroma,
    )
    return proof, None


def _next_intent_user_turn(
    *,
    user_simulator: Core05UserSimulator | None,
    intent_session: IntentMatchSession,
    source_turns: Sequence[Mapping[str, Any]],
    turns: Sequence[dict[str, Any]],
    user_cursor: int,
) -> str | None:
    """Resolve the next ordinary user message for intent or simulated execution."""
    if user_simulator is not None:
        next_step = user_simulator.next_turn(turns)
        if next_step is None:
            return None
        if next_step.is_new_goal:
            intent_session.authorize_user_turn(next_step.goal)
        return next_step.text
    if user_cursor < len(intent_session.plan.user_turn_indices):
        src_idx = intent_session.plan.user_turn_indices[user_cursor]
        intent_session.authorize_user_turn(src_idx)
        return str(source_turns[src_idx]["input"])
    return None


@dataclass(frozen=True, slots=True)
class _TurnProjection:
    """Pure projected turn record, reply metadata, and candidate next cursors."""

    turn_record: dict[str, Any]
    assistant_messages: list[dict[str, Any]]
    reply_info: dict[str, Any]
    next_msg_count: int
    next_trace_count: int
    next_query_count: int


@dataclass(frozen=True, slots=True)
class _RecordedTurn:
    """Finalized turn projection paired with the next tool_result message cursor."""

    projection: _TurnProjection
    next_tool_msg_id: int


def _view_messages(current_view: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw_msgs = current_view.get("messages")
    if not isinstance(raw_msgs, Sequence) or isinstance(raw_msgs, (str, bytes)):
        return []
    return [m for m in raw_msgs if isinstance(m, dict)]


def _project_turn_record(
    *,
    step_index: int,
    text: str,
    card: Mapping[str, Any] | None,
    decision: str | None,
    model_calls: int,
    messages: Sequence[dict[str, Any]],
    pending_approval: Mapping[str, Any] | None,
    approval_history: Sequence[Mapping[str, Any]],
    platform_queries: Sequence[ExternalSearchQuery],
    task_status: str,
    db_state: dict[str, Any],
    reasoning: list[dict[str, Any]],
    msg_count: int,
    trace_count: int,
    query_count: int,
    include_trace_status: bool = False,
) -> _TurnProjection:
    """Project one turn's evidence record and next cursors without side effects."""
    reduced: list[dict[str, Any]] = [
        _reduce_trace(
            (m.get("details") or {}).get("tool_name"),
            m.get("details") or {},
            include_status=include_trace_status,
        )
        for m in messages
        if m.get("role") == "tool_result"
    ]
    new_messages = messages[msg_count:]
    turn_asst_msgs = [m for m in new_messages if m.get("role") == "assistant"]
    queries = [
        q.model_dump(
            mode="json",
            include={
                "city",
                "max_monthly_rent_cny",
                "lease_months",
                "providers",
                "keyword",
                "destination_address",
                "target_district",
                "skip_district_priority",
            },
        )
        for q in platform_queries[query_count:]
    ]
    reply_info = _extract_turn_final_reply_info(new_messages, task_status=task_status)
    reply = reply_info["text"] if isinstance(reply_info["text"], str) else ""
    turn_record: dict[str, Any] = {
        "turn": step_index + 1,
        "input": text,
        "decision": decision,
        "decision_card_id": card["id"] if card else None,
        "task_status": task_status,
        "pending": pending_approval["tool_name"] if pending_approval else None,
        "pending_card": pending_approval,
        "approvals": [
            {
                "tool": a["tool_name"],
                "status": a["status"],
                "id": a["id"],
                "arguments": a["arguments"],
                "result": a["result"],
                "tool_call_id": a.get("tool_call_id"),
                "trigger_message_id": a.get("trigger_message_id"),
            }
            for a in approval_history
        ],
        "traces": reduced,
        "new_traces": reduced[trace_count:],
        "platform_requests": queries,
        "db": db_state,
        "model_calls": model_calls,
        "reasoning": reasoning,
        "reply": reply,
    }
    return _TurnProjection(
        turn_record=turn_record,
        assistant_messages=turn_asst_msgs,
        reply_info=reply_info,
        next_msg_count=len(messages),
        next_trace_count=len(reduced),
        next_query_count=len(platform_queries),
    )


def execute_v2_case(
    case: str,
    root: Path,
    *,
    model_provider: ModelProvider,
    model_settings: V2ModelSettings | None = None,
    budget: ModelBudgetConfig | None = None,
    turn_timeout_seconds: float = 15.0,
    call_counter: Callable[[], int] | None = None,
    request_counter: Callable[[], int] | None = None,
    reasoning_extractor: Callable[[int, list[dict[str, Any]]], list[dict[str, Any]]]
    | None = None,
    decision_validator: Callable[[str, list[dict[str, Any]], dict[str, Any], str], None]
    | None = None,
    include_trace_status: bool = False,
    fail_on_terminal_error: bool = False,
    match_intents: bool = False,
    extra_reject_rules: Sequence[ExtraRejectRule] = (),
    user_simulator: Core05UserSimulator | None = None,
    capture_trace: bool = False,
    trace_snapshot: dict[str, Any] | None = None,
    capture_local_debug: bool = False,
    local_trace_hook: Any = None,
) -> dict[str, Any]:
    """Run one dialogue case through create_v2_app's real HTTP session boundary."""
    if case not in CASES:
        raise ValueError(f"unsupported case: {case}")
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f"{case}-", dir=root) as tmp:
        folder = Path(tmp)
        db = folder / "case.sqlite"
        chroma_dir = folder / "chroma"
        preexisting_db = db.exists()
        preexisting_chroma = chroma_dir.exists()
        settings = V2DatabaseSettings(
            _env_file=None,
            backend="sqlite",
            sqlite_path=str(db),
            auto_init=True,
            seed_demo=False,
        )
        vector_settings = V2VectorSettings(_env_file=None, chroma_path=str(chroma_dir))
        platform = OfflinePlatform(case)
        embeddings = EmbeddingClient(
            RagEmbeddingSettings(
                _env_file=None,
                embedding_provider="local",
                embedding_api_key=None,
                rerank_enabled=False,
            )
        )
        candidates = CandidateFactsService(
            settings.to_database_settings(),
            lambda record: (
                VerificationFact(status="verified", listing=offer())
                if record.external_source
                and record.external_source.reference == "offline_xixing"
                else VerificationFact(status="not_found")
            ),
            map_provider=OfflineMap(),
        )
        allow_online_embeddings = False
        raw_source_turns = source_cases()[case]["turns"]
        verified_source_turns = copy.deepcopy(raw_source_turns)
        local_provenance: ExecutionProvenance | None = None
        local_provenance_error: str | None = None
        if capture_local_debug:
            try:
                raw_proof, raw_err = _verify_local_execution_provenance(
                    case=case,
                    root=root,
                    folder=folder,
                    db=db,
                    chroma_dir=chroma_dir,
                    settings=settings,
                    vector_settings=vector_settings,
                    platform=platform,
                    candidates=candidates,
                    embeddings=embeddings,
                    allow_online_embeddings=allow_online_embeddings,
                    source_turns=verified_source_turns,
                    match_intents=match_intents,
                    preexisting_db=preexisting_db,
                    preexisting_chroma=preexisting_chroma,
                )
                if raw_proof is not None and verify_execution_provenance(
                    raw_proof, expected_case=case
                ):
                    local_provenance = raw_proof
                    local_provenance_error = None
                else:
                    local_provenance = None
                    local_provenance_error = (
                        raw_err
                        if raw_err in SAFE_PROVENANCE_REASONS
                        else "unverified_execution_source"
                    )
            except Exception:
                local_provenance = None
                local_provenance_error = "unverified_execution_source"
        app = create_v2_app(
            db_settings=settings,
            vector_settings=vector_settings,
            model_provider=model_provider,
            model_settings=model_settings,
            budget=budget,
            platform_search=platform,
            candidate_service=candidates,
            embedding_client=embeddings,
            allow_online_embeddings=allow_online_embeddings,
        )
        turns: list[dict[str, Any]] = []
        turn_assistant_messages: list[list[dict[str, Any]]] = []
        local_debug_turn_replies: dict[int, dict[str, Any]] = {}
        local_debug_session_ids: list[str] = []
        trace_turn_sink: Callable[[Mapping[str, Any]], None] | None = None
        trace_count = 0
        query_count = 0
        last_tool_msg_id = 0
        source_turns = verified_source_turns
        with TestClient(app) as client:
            if capture_local_debug and local_provenance is not None:
                try:
                    if (
                        not db.is_file()
                        or has_symlink_or_junction(db)
                        or (
                            chroma_dir.exists()
                            and (
                                not chroma_dir.is_dir()
                                or has_symlink_or_junction(chroma_dir)
                            )
                        )
                    ):
                        local_provenance = None
                        local_provenance_error = "untrusted_temp_storage"
                except Exception:
                    local_provenance = None
                    local_provenance_error = "untrusted_temp_storage"
            if capture_local_debug and local_provenance and local_trace_hook:
                trace_turn_sink = local_trace_hook(local_provenance, folder)
            _seed_workspace(client, case)
            session_id = str(_checked(client.post(WS + "/sessions"))["id"])
            if capture_local_debug and local_provenance is not None:
                local_debug_session_ids.append(session_id)
            path = WS + "/sessions/" + session_id
            view = _checked(client.get(path, params={"limit": 200}))
            msg_count = len(view["messages"])

            def _record_count() -> int:
                counter = (
                    request_counter if request_counter is not None else call_counter
                )
                return counter() if counter is not None else 0

            def _sync_trace_snapshot(
                partial_turn: dict[str, Any] | None = None,
                *,
                snapshot_view: Mapping[str, Any] | None = None,
                partial_assistant_messages: Sequence[dict[str, Any]] = (),
            ) -> None:
                if trace_snapshot is None:
                    return
                active_view = snapshot_view if snapshot_view is not None else view
                all_msgs = active_view.get("messages") or ()
                snapshot_payload: dict[str, Any] = {
                    "case": case,
                    "settled_turns": list(turns),
                    "turns": (
                        [*turns, partial_turn]
                        if partial_turn is not None
                        else list(turns)
                    ),
                    "partial_turn": partial_turn,
                    "platform_queries": len(platform.queries),
                    "context_metrics": active_view.get("context_metrics", {}),
                    "assistant_messages": [
                        m for m in all_msgs if m.get("role") == "assistant"
                    ],
                    "turn_assistant_messages": (
                        [*turn_assistant_messages, list(partial_assistant_messages)]
                        if partial_turn is not None
                        else list(turn_assistant_messages)
                    ),
                }
                if capture_local_debug:
                    verified = local_provenance is not None
                    snapshot_payload.update(
                        {
                            "local_debug_provenance": local_provenance,
                            "local_debug_provenance_error": local_provenance_error,
                            "local_debug_turn_replies": (
                                dict(local_debug_turn_replies) if verified else {}
                            ),
                            "local_debug_session_ids": (
                                list(local_debug_session_ids) if verified else []
                            ),
                        }
                    )
                trace_snapshot.update(snapshot_payload)

            _sync_trace_snapshot()

            def _build_failure(
                *,
                stage: str,
                failed_turn: int,
                error_code: str,
                task_status: str | None = None,
                http_status: int | None = None,
                judge_error: BaseException | None = None,
                partial_turn: dict[str, Any] | None = None,
            ) -> DialogueTurnFailure:
                return DialogueTurnFailure(
                    case=case,
                    stage=stage,
                    failed_turn=failed_turn,
                    error_code=error_code,
                    task_status=task_status,
                    http_status=http_status,
                    turns=turns,
                    model_calls=call_counter() if call_counter is not None else 0,
                    platform_queries=len(platform.queries),
                    context_metrics=view.get("context_metrics", {}),
                    assistant_messages=[
                        m for m in view["messages"] if m.get("role") == "assistant"
                    ],
                    turn_assistant_messages=turn_assistant_messages,
                    judge_error=judge_error,
                    partial_turn=partial_turn,
                )

            def _submit_and_record_turn(
                *,
                step_index: int,
                text: str,
                card: dict[str, Any] | None,
                decision: str | None,
                start: int,
            ) -> dict[str, Any]:
                nonlocal view, msg_count, trace_count, query_count, last_tool_msg_id
                nonlocal local_provenance, local_provenance_error
                req_start = _record_count()

                def _record_turn(
                    *,
                    current_view: Mapping[str, Any],
                    task_status: str,
                    db_state: dict[str, Any],
                ) -> _RecordedTurn:
                    nonlocal local_provenance, local_provenance_error
                    msgs = _view_messages(current_view)
                    new_messages = msgs[msg_count:]
                    reasoning = (
                        reasoning_extractor(start, new_messages)
                        if reasoning_extractor is not None
                        else extract_assistant_tool_reasoning(new_messages)
                    )
                    end_calls = (
                        call_counter() if call_counter is not None else len(reasoning)
                    )
                    projection = _project_turn_record(
                        step_index=step_index,
                        text=text,
                        card=card,
                        decision=decision,
                        model_calls=end_calls - start,
                        messages=msgs,
                        pending_approval=current_view.get("pending_approval"),
                        approval_history=current_view.get("approval_history") or (),
                        platform_queries=platform.queries,
                        task_status=task_status,
                        db_state=db_state,
                        reasoning=reasoning,
                        msg_count=msg_count,
                        trace_count=trace_count,
                        query_count=query_count,
                        include_trace_status=include_trace_status,
                    )
                    if capture_local_debug and local_provenance is not None:
                        try:
                            local_debug_turn_replies[step_index + 1] = {
                                "turn": step_index + 1,
                                "input": text,
                                "text": projection.reply_info["text"],
                                "presence": projection.reply_info["presence"],
                            }
                        except Exception:
                            local_provenance = None
                            local_provenance_error = "unverified_execution_source"
                            local_debug_turn_replies.clear()
                            local_debug_session_ids.clear()
                    # Approval and partial steps belong to the last ordinary message.
                    if user_simulator is not None:
                        projection.turn_record["simulation_goal"] = (
                            user_simulator.current_goal
                        )
                    next_tool_msg_id = last_tool_msg_id
                    if capture_trace:
                        tool_events, next_tool_msg_id = _read_tool_events(
                            db, session_id, after_message_id=last_tool_msg_id
                        )
                        projection.turn_record["request_start"] = req_start
                        projection.turn_record["request_end"] = _record_count()
                        projection.turn_record["tool_events"] = tool_events
                    return _RecordedTurn(
                        projection=projection,
                        next_tool_msg_id=next_tool_msg_id,
                    )

                def _capture_partial_step(
                    task_id: str | None,
                ) -> dict[str, Any] | None:
                    try:
                        latest_resp = client.get(path, params={"limit": 200})
                        partial_view: Mapping[str, Any] = (
                            latest_resp.json() if latest_resp.is_success else view
                        )
                    except Exception:
                        partial_view = view
                    partial_status = "timeout"
                    if task_id is not None:
                        try:
                            partial_status, _ = _task_outcome(db, task_id)
                        except Exception:
                            partial_status = "unknown"
                    try:
                        partial_db = _state(db)
                    except Exception:
                        partial_db = {}
                    try:
                        recorded = _record_turn(
                            current_view=partial_view,
                            task_status=partial_status,
                            db_state=partial_db,
                        )
                    except Exception:
                        return None
                    partial_proj = recorded.projection
                    _sync_trace_snapshot(
                        partial_proj.turn_record,
                        snapshot_view=partial_view,
                        partial_assistant_messages=partial_proj.assistant_messages,
                    )
                    if trace_turn_sink is not None:
                        trace_turn_sink(partial_proj.turn_record)
                    return partial_proj.turn_record

                if card is not None:
                    assert decision is not None
                    if decision_validator is not None:
                        try:
                            decision_validator(case, turns, card, decision)
                        except Exception as error:
                            if fail_on_terminal_error:
                                raise _build_failure(
                                    stage="judge",
                                    failed_turn=step_index + 1,
                                    error_code=(
                                        "judge_failed"
                                        if isinstance(error, AssertionError)
                                        else "judge_error"
                                    ),
                                    judge_error=error,
                                ) from None
                            raise
                    response = client.post(
                        path + "/approvals/" + card["id"] + "/decision",
                        json={
                            "task_id": card["task_id"],
                            "batch_message_id": card["trigger_message_id"],
                            "history_generation": view["history_generation"],
                            "client_request_id": f"decision-{step_index}",
                            "decision": decision,
                        },
                    )
                else:
                    response = client.post(
                        path + "/messages",
                        json={
                            "text": text,
                            "history_generation": view["history_generation"],
                            "client_request_id": f"turn-{step_index}",
                        },
                    )
                if fail_on_terminal_error and not response.is_success:
                    raise _build_failure(
                        stage="http",
                        failed_turn=step_index + 1,
                        error_code=f"http_{response.status_code}",
                        http_status=response.status_code,
                    )
                receipt = _checked(response)
                task_id = card["task_id"] if card else receipt["task"]["id"]
                step_committed = False
                try:
                    try:
                        view = _wait(
                            client,
                            path,
                            card["id"] if card else None,
                            timeout_seconds=turn_timeout_seconds,
                        )
                    except TimeoutError:
                        partial = _capture_partial_step(task_id)
                        if fail_on_terminal_error:
                            raise _build_failure(
                                stage="timeout",
                                failed_turn=step_index + 1,
                                error_code="turn_timeout",
                                partial_turn=partial,
                            ) from None
                        raise
                    task_status, task_error_code = _task_outcome(db, task_id)
                    recorded = _record_turn(
                        current_view=view,
                        task_status=task_status,
                        db_state=_state(db),
                    )
                    proj = recorded.projection
                    msg_count = proj.next_msg_count
                    query_count = proj.next_query_count
                    last_tool_msg_id = recorded.next_tool_msg_id
                    turn_assistant_messages.append(proj.assistant_messages)
                    turns.append(proj.turn_record)
                    if trace_turn_sink is not None:
                        trace_turn_sink(proj.turn_record)
                    step_committed = True
                    trace_count = proj.next_trace_count
                    _sync_trace_snapshot()
                    if fail_on_terminal_error and task_status in (
                        "failed",
                        "stopped",
                        "interrupted",
                    ):
                        raise _build_failure(
                            stage="task",
                            failed_turn=step_index + 1,
                            task_status=task_status,
                            error_code=task_error_code or f"task_{task_status}",
                        )
                    return proj.turn_record
                except DialogueTurnFailure:
                    raise
                except Exception:
                    if not step_committed:
                        _capture_partial_step(task_id)
                    raise

            if not match_intents:
                for index, text in enumerate(INPUTS[case]):
                    start = call_counter() if call_counter is not None else 0
                    card = view["pending_approval"]
                    source_turn = source_turns[index]
                    if "approval_from_turn" in source_turn:
                        if card is None:
                            if fail_on_terminal_error:
                                raise _build_failure(
                                    stage="approval",
                                    failed_turn=index + 1,
                                    error_code="missing_approval_card",
                                )
                            raise AssertionError("missing approval card")
                        decision = source_turn.get("approval_decision", "approve")
                        _submit_and_record_turn(
                            step_index=index,
                            text=text,
                            card=card,
                            decision=decision,
                            start=start,
                        )
                    else:
                        if card is not None:
                            if fail_on_terminal_error:
                                raise _build_failure(
                                    stage="approval",
                                    failed_turn=index + 1,
                                    error_code="unexpected_approval_card",
                                )
                            raise AssertionError("unexpected approval card")
                        _submit_and_record_turn(
                            step_index=index,
                            text=text,
                            card=None,
                            decision=None,
                            start=start,
                        )
            else:
                intent_session = IntentMatchSession.from_specs(
                    source_turns, extra_reject_rules=extra_reject_rules
                )
                user_cursor = 0
                user_budget = (
                    user_simulator.max_user_messages
                    if user_simulator is not None
                    else len(intent_session.plan.user_turn_indices)
                )
                max_steps = (
                    user_budget
                    + len(intent_session.plan.intents)
                    + sum(r.max_uses for r in intent_session.plan.extra_reject_rules)
                    + 4
                )
                settled_loop = False
                for _ in range(max_steps):
                    start = call_counter() if call_counter is not None else 0
                    card = view["pending_approval"]
                    step_index = len(turns)
                    if card is not None:
                        try:
                            matched = intent_session.decide_pending_card(
                                card, turns=turns
                            )
                        except IntentMatchError as err:
                            raise _build_failure(
                                stage="approval",
                                failed_turn=step_index + 1,
                                error_code=err.error_code,
                                judge_error=err,
                            ) from None
                        turn_record = _submit_and_record_turn(
                            step_index=step_index,
                            text=matched.intent.input_text,
                            card=card,
                            decision=matched.decision,
                            start=start,
                        )
                        approval_entry, receipt_error = validate_approval_receipt(
                            turn_record["approvals"],
                            card_id=card["id"],
                            tool_name=card["tool_name"],
                            decision=matched.decision,
                        )
                        if approval_entry is None or receipt_error is not None:
                            raise _build_failure(
                                stage="approval",
                                failed_turn=step_index + 1,
                                error_code="invalid_evidence_response",
                            )
                        approval_status = str(approval_entry["status"])
                        intent_session.record_resolution(
                            matched.intent,
                            card_id=card["id"],
                            approval_status=approval_status,
                            is_extra_reject=matched.is_extra_reject,
                        )
                    else:
                        try:
                            next_user = _next_intent_user_turn(
                                user_simulator=user_simulator,
                                intent_session=intent_session,
                                source_turns=source_turns,
                                turns=turns,
                                user_cursor=user_cursor,
                            )
                        except SimulatorError as err:
                            raise _build_failure(
                                stage="execution",
                                failed_turn=step_index + 1,
                                error_code=err.error_code,
                            ) from None
                        if next_user is None:
                            settled_loop = True
                            break
                        user_cursor += 1
                        _submit_and_record_turn(
                            step_index=step_index,
                            text=next_user,
                            card=None,
                            decision=None,
                            start=start,
                        )
                if not settled_loop:
                    raise _build_failure(
                        stage="execution",
                        failed_turn=max(1, len(turns)),
                        error_code="model_error",
                    )
        return {
            "case": case,
            "turns": turns,
            "model_calls": call_counter() if call_counter is not None else 0,
            "platform_queries": len(platform.queries),
            "context_metrics": view.get("context_metrics", {}),
            "turn_assistant_messages": turn_assistant_messages,
            "assistant_messages": [
                m for m in view["messages"] if m.get("role") == "assistant"
            ],
        }


def run_case(case: str, root: Path) -> dict:
    if case not in CASES:
        raise ValueError(f"unsupported offline case: {case}")
    with offline_only():
        model = OfflineModel(case)
        result = execute_v2_case(
            case,
            root,
            model_provider=model,
            call_counter=lambda: len(model.calls),
            reasoning_extractor=lambda start, _msgs: model.calls[start:],
        )
        turns = result["turns"]
        _assert_case(case, turns)
        return {
            "case": case,
            "passed": True,
            "turns": turns,
            "model_calls": len(model.calls),
            "simulated_tokens": len(model.calls) * 48,
            "platform_queries": result["platform_queries"],
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["offline"], default="offline")
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    reports = [run_case(case, args.out) for case in (args.case or CASES)]
    (args.out / "evidence.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for report in reports:
        print(
            f"{report['case']}: PASS, model calls={report['model_calls']}, "
            f"simulated tokens={report['simulated_tokens']}"
        )


if __name__ == "__main__":
    main()
