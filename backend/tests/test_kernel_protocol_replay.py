"""AgentKernel replay tests over real HTTP/SSE adapters with MockTransport."""

import asyncio
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from threading import Event
from time import monotonic, sleep

import httpx
import pytest

from app import db
from app.agent_core import (
    AgentKernel,
    ContextRecoveryOutcome,
    SessionEventBus,
    ToolExecutionResult,
    ToolRegistry,
    ToolSpec,
)
from app.agent_core.storage import initialize_kernel_database
from app.llm import (
    ModelRequest,
    ModelResponse,
    ModelStreamEvent,
    ProviderName,
    ResponseCompletedEvent,
    TextBlock,
    TokenUsage,
    ToolCallBlock,
)
from tests.support.llm_replay import (
    _make_provider,
    _sse_json,
    _sse_response,
    build_truncation_replay_provider,
)

PROVIDERS: tuple[ProviderName, ...] = ("openai", "responses", "anthropic")
_FORBIDDEN_REQUEST_MARKERS = (
    "tool_calls_truncated",
    "structured_json",
    "details_json",
    "meta_json",
    "boot_id",
    "request_hash",
    "history_generation",
    "HOST_ONLY_SECRET",
    "UI_ONLY_BADGE",
    "META_LEAK_",
    "call_cut_",
    "call_r_cut",
    "toolu_cut_",
    '{"city":"杭',
    '["h1"',
)
_FORBIDDEN_DB_MARKERS = (
    "call_cut_",
    "call_r_cut",
    "toolu_cut_",
    "call_replay_broken",
    "call_r_replay_broken",
    "toolu_replay_broken",
    "h1",
    '{"city":"杭',
)


def _sqlite_settings(path) -> db.DatabaseSettings:
    return db.DatabaseSettings(
        _env_file=None,
        backend="sqlite",
        sqlite_path=str(path),
        auto_init=True,
    )


def _wait_until(predicate, timeout: float = 3.0) -> None:
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        if predicate():
            return
        sleep(0.01)
    raise AssertionError("Timed out waiting for condition")


def _read_events(bus: SessionEventBus, session_id: str):
    async def _collect():
        replay, sub = bus.subscribe(
            session_id, buffer_instance_id=bus.buffer_instance_id, after_seq=0
        )
        bus.unsubscribe(session_id, sub)
        return replay

    return asyncio.run(_collect())


@dataclass(frozen=True)
class _DbSnapshot:
    tasks: list[dict[str, object]]
    messages: list[dict[str, object]]
    approvals_count: int


def _query_db(settings: db.DatabaseSettings, session_id: str) -> _DbSnapshot:
    with (
        db.use_database_settings(settings, reject_v1=True),
        db.connect() as conn,
        conn.cursor() as cursor,
    ):
        cursor.execute(
            "SELECT id, status, step_count, error_code, error_message "
            "FROM tasks WHERE session_id = %s ORDER BY created_at",
            (session_id,),
        )
        tasks = cursor.fetchall()
        cursor.execute(
            "SELECT id, task_id, role, kind, content_json, details_json, "
            "structured_json, meta_json FROM messages "
            "WHERE session_id = %s ORDER BY id",
            (session_id,),
        )
        messages = cursor.fetchall()
        cursor.execute(
            "SELECT COUNT(*) AS cnt FROM approvals WHERE session_id = %s",
            (session_id,),
        )
        approvals_row = cursor.fetchone()
        approvals_count = int(approvals_row["cnt"]) if approvals_row else -1
    return _DbSnapshot(
        tasks=tasks,
        messages=messages,
        approvals_count=approvals_count,
    )


def _make_registry(executed: list[tuple[str, dict[str, object]]]) -> ToolRegistry:
    registry = ToolRegistry()

    def _search(args: dict[str, object]) -> ToolExecutionResult:
        executed.append(("search_listings", dict(args)))
        return ToolExecutionResult(
            model_content="model_listings_ok",
            details={"badge": "UI_ONLY_BADGE"},
            structured={"secret": "HOST_ONLY_SECRET"},
        )

    def _compare(args: dict[str, object]) -> ToolExecutionResult:
        executed.append(("compare_listings", dict(args)))
        return ToolExecutionResult(model_content="compare_should_not_run")

    registry.register(
        ToolSpec(
            name="search_listings",
            description="查询房源",
            input_schema={
                "type": "object",
                "properties": {
                    "scope": {"type": "string"},
                    "city": {"type": "string"},
                },
                "required": ["city"],
            },
            read_only=True,
            handler=_search,
        )
    )
    registry.register(
        ToolSpec(
            name="compare_listings",
            description="对比房源",
            input_schema={
                "type": "object",
                "properties": {
                    "listing_ids": {"type": "array", "items": {"type": "string"}}
                },
                "required": ["listing_ids"],
            },
            read_only=False,
            handler=_compare,
        )
    )
    return registry


class _RecordingApprovalPolicy:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, object]]] = []

    def requires_approval(
        self, tool: ToolSpec, arguments: Mapping[str, object]
    ) -> bool:
        self.calls.append((tool.name, dict(arguments)))
        return not tool.read_only


class _RecordingRecoveryPolicy:
    def __init__(self, *, recovered: bool = False, message: str = "无法继续压缩"):
        self._recovered = recovered
        self._message = message
        self.calls: list[tuple[str, int, TokenUsage | None]] = []

    def recover_context_overflow(
        self,
        *,
        scope_id: str,
        session_id: str,
        task_id: str,
        history_generation: int,
        budget,
        reason: str,
        usage: TokenUsage | None,
        attempt: int,
    ) -> ContextRecoveryOutcome:
        self.calls.append((reason, attempt, usage))
        return ContextRecoveryOutcome(recovered=self._recovered, message=self._message)


def _assert_requests_clean(requests: list[dict[str, object]]) -> None:
    for idx, body in enumerate(requests):
        dumped = json.dumps(body, ensure_ascii=False)
        for marker in _FORBIDDEN_REQUEST_MARKERS:
            assert marker not in dumped, (
                f"Request #{idx + 1} leaked forbidden marker {marker!r}"
            )


def _assert_db_no_partial_args(messages: list[dict[str, object]]) -> None:
    serialized = json.dumps(messages, ensure_ascii=False)
    for marker in _FORBIDDEN_DB_MARKERS:
        assert marker not in serialized, f"DB leaked partial marker {marker!r}"
    assert "杭" not in serialized.replace("杭州", "")


def _assert_discarded_once_per_delta_temp(events) -> None:
    delta_temps = {
        str(ev.payload["temp_message_id"])
        for ev in events
        if ev.type == "message.delta"
    }
    discarded = [ev.payload for ev in events if ev.type == "message.discarded"]
    discarded_temps = [str(p["temp_message_id"]) for p in discarded]
    assert len(discarded_temps) == len(set(discarded_temps)), (
        f"Duplicate message.discarded events: {discarded}"
    )
    for temp_id in delta_temps:
        matching = [p for p in discarded if str(p["temp_message_id"]) == temp_id]
        assert len(matching) == 1, f"Expected one discard for {temp_id}, got {matching}"
        assert matching[0]["reason"] == "output_truncated"


@pytest.mark.parametrize("provider_name", PROVIDERS)
def test_kernel_replay_truncate_once_then_tool_and_text(tmp_path, provider_name):
    settings = _sqlite_settings(tmp_path / f"trunc-once-{provider_name}.db")
    initialize_kernel_database(settings)
    executed: list[tuple[str, dict[str, object]]] = []
    approval_policy = _RecordingApprovalPolicy()
    recovery_policy = _RecordingRecoveryPolicy(recovered=False)
    harness = build_truncation_replay_provider(
        "truncate_once_then_tool_and_text",
        provider=provider_name,
        tool_call_id="call_replay_ok_1",
        tool_name="search_listings",
        tool_arguments={"scope": "workspace", "city": "杭州"},
        final_text="已完成检索并汇总结果。",
    )
    bus = SessionEventBus(max_buffer_size=128)
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=harness.provider,
        event_bus=bus,
        boot_id=f"boot_trunc_once_{provider_name}",
        tool_registry=_make_registry(executed),
        approval_policy=approval_policy,
        context_recovery_policy=recovery_policy,
    )
    try:
        sess = kernel.create_session("scope_replay", title=f"截断重试-{provider_name}")
        kernel.submit_message(
            "scope_replay",
            sess.id,
            client_request_id=f"req_trunc_once_{provider_name}",
            history_generation=0,
            text="帮我找房并对比",
        )
        _wait_until(
            lambda: kernel.get_session_view("scope_replay", sess.id).active_task is None
        )

        assert harness.call_count == 3
        retry_body = json.dumps(harness.requests[1], ensure_ascii=False)
        assert "缩小" in retry_body
        _assert_requests_clean(harness.requests)
        followup_body = json.dumps(harness.requests[2], ensure_ascii=False)
        assert "model_listings_ok" in followup_body

        assert executed == [("search_listings", {"scope": "workspace", "city": "杭州"})]
        # Truncated batch must never reach approval_policy; only the valid retry call does.
        assert approval_policy.calls == [
            ("search_listings", {"scope": "workspace", "city": "杭州"})
        ]
        assert recovery_policy.calls == []
        assert "缩小" not in followup_body

        snapshot = _query_db(settings, sess.id)
        assert snapshot.approvals_count == 0
        assert len(snapshot.tasks) == 1
        assert snapshot.tasks[0]["status"] == "completed"
        assert snapshot.tasks[0]["step_count"] == 1
        assert snapshot.tasks[0]["error_code"] is None

        messages = snapshot.messages
        assert [(m["role"], m["kind"]) for m in messages] == [
            ("user", "prompt"),
            ("assistant", "assistant"),
            ("tool_result", "tool_result"),
            ("assistant", "assistant"),
        ]
        assert json.loads(str(messages[-1]["content_json"])) == [
            {"type": "text", "text": "已完成检索并汇总结果。"}
        ]
        _assert_db_no_partial_args(messages)

        events = _read_events(bus, sess.id)
        assert not any(ev.type == "approval.updated" for ev in events)
        task_updates = [
            ev.payload["task"] for ev in events if ev.type == "task.updated"
        ]
        assert task_updates[-1]["status"] == "completed"
        assert task_updates[-1]["step_count"] == 1
        committed = [
            ev.payload["message"] for ev in events if ev.type == "message.committed"
        ]
        assert len(committed) == 4
        _assert_discarded_once_per_delta_temp(
            [
                ev
                for ev in events
                if ev.type != "message.delta"
                or str(ev.payload["temp_message_id"]).endswith("_0")
            ]
        )
    finally:
        kernel.shutdown()


@pytest.mark.parametrize("provider_name", PROVIDERS)
def test_kernel_replay_truncate_twice(tmp_path, provider_name):
    settings = _sqlite_settings(tmp_path / f"trunc-twice-{provider_name}.db")
    initialize_kernel_database(settings)
    executed: list[tuple[str, dict[str, object]]] = []
    approval_policy = _RecordingApprovalPolicy()
    recovery_policy = _RecordingRecoveryPolicy(recovered=False)
    harness = build_truncation_replay_provider("truncate_twice", provider=provider_name)
    bus = SessionEventBus(max_buffer_size=128)
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=harness.provider,
        event_bus=bus,
        boot_id=f"boot_trunc_twice_{provider_name}",
        tool_registry=_make_registry(executed),
        approval_policy=approval_policy,
        context_recovery_policy=recovery_policy,
    )
    try:
        sess = kernel.create_session("scope_replay", title=f"二次截断-{provider_name}")
        kernel.submit_message(
            "scope_replay",
            sess.id,
            client_request_id=f"req_trunc_twice_{provider_name}",
            history_generation=0,
            text="帮我找房并对比",
        )
        _wait_until(
            lambda: kernel.get_session_view("scope_replay", sess.id).active_task is None
        )

        assert harness.call_count == 2
        assert "缩小" in json.dumps(harness.requests[1], ensure_ascii=False)
        _assert_requests_clean(harness.requests)
        assert executed == []
        assert approval_policy.calls == []
        assert recovery_policy.calls == []

        snapshot = _query_db(settings, sess.id)
        assert snapshot.approvals_count == 0
        assert len(snapshot.tasks) == 1
        assert snapshot.tasks[0]["status"] == "failed"
        assert snapshot.tasks[0]["step_count"] == 0
        assert snapshot.tasks[0]["error_code"] == "output_truncated"

        messages = snapshot.messages
        assert [(m["role"], m["kind"]) for m in messages] == [("user", "prompt")]
        _assert_db_no_partial_args(messages)

        events = _read_events(bus, sess.id)
        assert not any(ev.type == "approval.updated" for ev in events)
        task_updates = [
            ev.payload["task"] for ev in events if ev.type == "task.updated"
        ]
        assert task_updates[-1]["status"] == "failed"
        assert task_updates[-1]["step_count"] == 0
        assert task_updates[-1]["error_code"] == "output_truncated"
        committed = [
            ev.payload["message"] for ev in events if ev.type == "message.committed"
        ]
        assert len(committed) == 1
        _assert_discarded_once_per_delta_temp(events)
    finally:
        kernel.shutdown()


@pytest.mark.parametrize("provider_name", PROVIDERS)
def test_kernel_replay_context_window_exceeded(tmp_path, provider_name):
    settings = _sqlite_settings(tmp_path / f"ctx-ovf-{provider_name}.db")
    initialize_kernel_database(settings)
    executed: list[tuple[str, dict[str, object]]] = []
    approval_policy = _RecordingApprovalPolicy()
    recovery_policy = _RecordingRecoveryPolicy(recovered=False, message="无法继续压缩")
    harness = build_truncation_replay_provider(
        "context_window_exceeded", provider=provider_name
    )
    bus = SessionEventBus(max_buffer_size=128)
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=harness.provider,
        event_bus=bus,
        boot_id=f"boot_ctx_ovf_{provider_name}",
        tool_registry=_make_registry(executed),
        approval_policy=approval_policy,
        context_recovery_policy=recovery_policy,
    )
    try:
        sess = kernel.create_session("scope_replay", title=f"明确超窗-{provider_name}")
        kernel.submit_message(
            "scope_replay",
            sess.id,
            client_request_id=f"req_ctx_ovf_{provider_name}",
            history_generation=0,
            text="帮我找房并对比",
        )
        _wait_until(
            lambda: kernel.get_session_view("scope_replay", sess.id).active_task is None
        )

        assert harness.call_count == 1
        _assert_requests_clean(harness.requests)
        assert executed == []
        assert approval_policy.calls == []
        assert recovery_policy.calls == [("context_window_exceeded", 1, None)]

        snapshot = _query_db(settings, sess.id)
        assert snapshot.approvals_count == 0
        assert len(snapshot.tasks) == 1
        assert snapshot.tasks[0]["status"] == "failed"
        assert snapshot.tasks[0]["step_count"] == 0
        assert snapshot.tasks[0]["error_code"] == "context_budget_exceeded"

        messages = snapshot.messages
        assert [(m["role"], m["kind"]) for m in messages] == [("user", "prompt")]

        events = _read_events(bus, sess.id)
        assert not any(ev.type == "approval.updated" for ev in events)
        task_updates = [
            ev.payload["task"] for ev in events if ev.type == "task.updated"
        ]
        assert task_updates[-1]["status"] == "failed"
        assert task_updates[-1]["step_count"] == 0
        assert task_updates[-1]["error_code"] == "context_budget_exceeded"
        assert len([ev for ev in events if ev.type == "message.committed"]) == 1
    finally:
        kernel.shutdown()


@pytest.mark.parametrize("provider_name", PROVIDERS)
def test_kernel_replay_context_window_exceeded_without_policy(tmp_path, provider_name):
    settings = _sqlite_settings(tmp_path / f"ctx-nopol-{provider_name}.db")
    initialize_kernel_database(settings)
    executed: list[tuple[str, dict[str, object]]] = []
    harness = build_truncation_replay_provider(
        "context_window_exceeded", provider=provider_name
    )
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=harness.provider,
        event_bus=SessionEventBus(max_buffer_size=64),
        boot_id=f"boot_ctx_nopol_{provider_name}",
        tool_registry=_make_registry(executed),
    )
    try:
        sess = kernel.create_session(
            "scope_replay", title=f"无策略超窗-{provider_name}"
        )
        kernel.submit_message(
            "scope_replay",
            sess.id,
            client_request_id=f"req_ctx_nopol_{provider_name}",
            history_generation=0,
            text="帮我找房并对比",
        )
        _wait_until(
            lambda: kernel.get_session_view("scope_replay", sess.id).active_task is None
        )
        assert harness.call_count == 1
        assert executed == []
        snapshot = _query_db(settings, sess.id)
        assert snapshot.approvals_count == 0
        assert len(snapshot.tasks) == 1
        assert snapshot.tasks[0]["status"] == "failed"
        assert snapshot.tasks[0]["step_count"] == 0
        assert snapshot.tasks[0]["error_code"] == "context_window_exceeded"
    finally:
        kernel.shutdown()


@pytest.mark.parametrize("provider_name", PROVIDERS)
def test_kernel_replay_stream_interrupted(tmp_path, provider_name):
    settings = _sqlite_settings(tmp_path / f"stream-brk-{provider_name}.db")
    initialize_kernel_database(settings)
    executed: list[tuple[str, dict[str, object]]] = []
    approval_policy = _RecordingApprovalPolicy()
    recovery_policy = _RecordingRecoveryPolicy(recovered=False)
    harness = build_truncation_replay_provider(
        "stream_interrupted", provider=provider_name, max_retries=1
    )
    bus = SessionEventBus(max_buffer_size=128)
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=harness.provider,
        event_bus=bus,
        boot_id=f"boot_brk_{provider_name}",
        tool_registry=_make_registry(executed),
        approval_policy=approval_policy,
        context_recovery_policy=recovery_policy,
    )
    try:
        sess = kernel.create_session("scope_replay", title=f"断流-{provider_name}")
        kernel.submit_message(
            "scope_replay",
            sess.id,
            client_request_id=f"req_brk_{provider_name}",
            history_generation=0,
            text="帮我找房并对比",
        )
        _wait_until(
            lambda: kernel.get_session_view("scope_replay", sess.id).active_task is None
        )

        assert harness.call_count == 1
        _assert_requests_clean(harness.requests)
        assert executed == []
        assert approval_policy.calls == []
        assert recovery_policy.calls == []

        snapshot = _query_db(settings, sess.id)
        assert snapshot.approvals_count == 0
        assert len(snapshot.tasks) == 1
        assert snapshot.tasks[0]["status"] == "failed"
        assert snapshot.tasks[0]["step_count"] == 0
        assert snapshot.tasks[0]["error_code"] == "stream_interrupted"

        messages = snapshot.messages
        assert [(m["role"], m["kind"]) for m in messages] == [("user", "prompt")]
        _assert_db_no_partial_args(messages)

        events = _read_events(bus, sess.id)
        assert not any(ev.type == "approval.updated" for ev in events)
        task_updates = [
            ev.payload["task"] for ev in events if ev.type == "task.updated"
        ]
        assert task_updates[-1]["status"] == "failed"
        assert task_updates[-1]["step_count"] == 0
        assert task_updates[-1]["error_code"] == "stream_interrupted"
        assert len([ev for ev in events if ev.type == "message.committed"]) == 1
    finally:
        kernel.shutdown()


def test_kernel_replay_truncated_tool_flag_overrides_near_window_zero_output(tmp_path):
    """When tool_calls_truncated is True with 0 output tokens near window, retry instead of overflow."""
    settings = _sqlite_settings(tmp_path / "trunc-near-window.db")
    initialize_kernel_database(settings)
    executed: list[tuple[str, dict[str, object]]] = []
    recovery_policy = _RecordingRecoveryPolicy(recovered=False)
    requests: list[dict[str, object]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        idx = len(requests)
        requests.append(json.loads(req.content))
        if idx == 0:
            return _sse_response(
                [
                    *_sse_json(
                        {
                            "id": "chatcmpl_nw_cut",
                            "model": "openai-replay-model",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_cut_nw",
                                                "type": "function",
                                                "function": {
                                                    "name": "search_listings",
                                                    "arguments": '{"city":"杭',
                                                },
                                            }
                                        ]
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        }
                    ),
                    *_sse_json(
                        {
                            "id": "chatcmpl_nw_cut",
                            "model": "openai-replay-model",
                            "choices": [
                                {"index": 0, "delta": {}, "finish_reason": "length"}
                            ],
                            "usage": {
                                "prompt_tokens": 120_000,
                                "completion_tokens": 0,
                                "total_tokens": 120_000,
                            },
                        }
                    ),
                    "data: [DONE]",
                    "",
                ]
            )
        return _sse_response(
            [
                *_sse_json(
                    {
                        "id": "chatcmpl_nw_ok",
                        "model": "openai-replay-model",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": "缩小后直接完成。"},
                                "finish_reason": None,
                            }
                        ],
                    }
                ),
                *_sse_json(
                    {
                        "id": "chatcmpl_nw_ok",
                        "model": "openai-replay-model",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                ),
                "data: [DONE]",
                "",
            ]
        )

    kernel = AgentKernel(
        db_settings=settings,
        model_provider=_make_provider("openai", handler),
        event_bus=SessionEventBus(max_buffer_size=64),
        boot_id="boot_trunc_nw",
        tool_registry=_make_registry(executed),
        context_recovery_policy=recovery_policy,
    )
    try:
        sess = kernel.create_session("scope_replay", title="近窗截断工具")
        kernel.submit_message(
            "scope_replay",
            sess.id,
            client_request_id="req_trunc_nw",
            history_generation=0,
            text="查杭州",
        )
        _wait_until(
            lambda: kernel.get_session_view("scope_replay", sess.id).active_task is None
        )
        assert len(requests) == 2
        assert "缩小" in json.dumps(requests[1], ensure_ascii=False)
        assert recovery_policy.calls == []
        assert executed == []
        snapshot = _query_db(settings, sess.id)
        assert snapshot.approvals_count == 0
        assert len(snapshot.tasks) == 1
        assert snapshot.tasks[0]["status"] == "completed"
        assert snapshot.tasks[0]["step_count"] == 0
    finally:
        kernel.shutdown()


def test_kernel_replay_text_only_length_and_step_12_guard(tmp_path):
    """Text-only length keeps original contract; batch 12 disables truncation retry."""
    settings = _sqlite_settings(tmp_path / "trunc-contracts.db")
    initialize_kernel_database(settings)
    executed: list[tuple[str, dict[str, object]]] = []
    text_requests: list[dict[str, object]] = []

    def text_length_handler(req: httpx.Request) -> httpx.Response:
        text_requests.append(json.loads(req.content))
        return _sse_response(
            [
                *_sse_json(
                    {
                        "id": "chatcmpl_text_cut",
                        "model": "openai-replay-model",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": "输出一半的纯文本"},
                                "finish_reason": None,
                            }
                        ],
                    }
                ),
                *_sse_json(
                    {
                        "id": "chatcmpl_text_cut",
                        "model": "openai-replay-model",
                        "choices": [
                            {"index": 0, "delta": {}, "finish_reason": "length"}
                        ],
                        "usage": {
                            "prompt_tokens": 80,
                            "completion_tokens": 120,
                            "total_tokens": 200,
                        },
                    }
                ),
                "data: [DONE]",
                "",
            ]
        )

    k_text = AgentKernel(
        db_settings=settings,
        model_provider=_make_provider("openai", text_length_handler),
        event_bus=SessionEventBus(max_buffer_size=64),
        boot_id="boot_text_len",
        tool_registry=_make_registry(executed),
    )
    try:
        s_text = k_text.create_session("scope_c", title="纯文本截断")
        k_text.submit_message(
            "scope_c",
            s_text.id,
            client_request_id="req_text_len",
            history_generation=0,
            text="写长说明",
        )
        _wait_until(
            lambda: k_text.get_session_view("scope_c", s_text.id).active_task is None
        )
        assert len(text_requests) == 1
        assert executed == []
        snap_text = _query_db(settings, s_text.id)
        assert snap_text.approvals_count == 0
        assert snap_text.tasks[0]["status"] == "failed"
        assert snap_text.tasks[0]["error_code"] == "output_truncated"
        assert [(m["role"], m["kind"]) for m in snap_text.messages] == [
            ("user", "prompt"),
            ("assistant", "assistant"),
        ]
        assert json.loads(str(snap_text.messages[1]["content_json"])) == [
            {"type": "text", "text": "输出一半的纯文本"}
        ]
        assert json.loads(str(snap_text.messages[1]["meta_json"]))["truncated"] is True
    finally:
        k_text.shutdown()

    # Step 12 completed: tools are disabled; a truncated tool call must NOT trigger batch-13 retry.
    b12_requests: list[ModelRequest] = []

    class _Step12TruncatedToolProvider:
        def generate(self, request: ModelRequest) -> ModelResponse:
            raise NotImplementedError

        def stream(
            self, request: ModelRequest, *, cancel_event: Event | None = None
        ) -> Iterator[ModelStreamEvent]:
            b12_requests.append(request)
            idx = len(b12_requests)
            if idx <= 12:
                yield ResponseCompletedEvent(
                    response=ModelResponse(
                        content=(
                            ToolCallBlock(
                                id=f"b_{idx}",
                                name="search_listings",
                                arguments={"city": "杭州"},
                            ),
                        ),
                        stop_reason="tool_use",
                    )
                )
                return
            yield ResponseCompletedEvent(
                response=ModelResponse(
                    content=(TextBlock(text="准备继续查"),),
                    stop_reason="length",
                    tool_calls_truncated=True,
                    usage=TokenUsage(
                        input_tokens=200, output_tokens=120, total_tokens=320
                    ),
                )
            )

    b12_executed: list[tuple[str, dict[str, object]]] = []
    k_b12 = AgentKernel(
        db_settings=settings,
        model_provider=_Step12TruncatedToolProvider(),
        event_bus=SessionEventBus(max_buffer_size=128),
        boot_id="boot_b12_trunc",
        tool_registry=_make_registry(b12_executed),
    )
    try:
        s_b12 = k_b12.create_session("scope_c", title="第12批截断保护")
        k_b12.submit_message(
            "scope_c",
            s_b12.id,
            client_request_id="req_b12_trunc",
            history_generation=0,
            text="连续查询",
        )
        _wait_until(
            lambda: k_b12.get_session_view("scope_c", s_b12.id).active_task is None
        )
        assert len(b12_requests) == 13
        assert b12_requests[12].tools == ()
        assert len(b12_executed) == 12
        snap_b12 = _query_db(settings, s_b12.id)
        assert snap_b12.approvals_count == 0
        assert snap_b12.tasks[0]["status"] == "failed"
        assert snap_b12.tasks[0]["step_count"] == 12
        assert snap_b12.tasks[0]["error_code"] == "output_truncated"
        assert not any(
            "准备继续查" in str(m["content_json"] or "") for m in snap_b12.messages
        )
    finally:
        k_b12.shutdown()
