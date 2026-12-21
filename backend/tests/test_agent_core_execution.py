"""Behavior lock tests for #60 main loop ordering, tool batches, and adapter wording."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from threading import Barrier, Event, Lock
from time import monotonic, sleep

from fastapi.testclient import TestClient

from app import db
from app.agent_core import (
    DEFAULT_MODEL_CONFIG_HINT,
    AgentKernel,
    ApprovalView,
    ContextRecoveryOutcome,
    KernelCommandError,
    SessionEventBus,
    ToolExecutionResult,
    ToolRegistry,
    ToolSpec,
    storage,
)
from app.agent_core.storage import initialize_kernel_database
from app.llm import (
    ModelProtocolError,
    ModelRequest,
    ModelResponse,
    ResponseCompletedEvent,
    TextBlock,
    TextDeltaEvent,
    ToolCallBlock,
    ToolResultBlock,
)
from app.rental_agent.approval_setup import _describe_rewind_effects
from tests.support.scripted_model import ScriptedModelProvider, ScriptedStep
from tests.support.v2_test_app import create_offline_test_app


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


def _drain_events(bus: SessionEventBus, session_id: str):
    async def _read():
        replay, sub = bus.subscribe(
            session_id, buffer_instance_id=bus.buffer_instance_id, after_seq=0
        )
        bus.unsubscribe(session_id, sub)
        return replay

    return asyncio.run(_read())


def test_main_loop_commit_precedes_publish_and_preserves_event_order(
    tmp_path, monkeypatch
):
    settings = _sqlite_settings(tmp_path / "loop_order.db")
    initialize_kernel_database(settings)

    commit_events: list[str] = []
    real_commit_batch = storage.commit_assistant_tool_calls
    real_commit_tool = storage.commit_tool_result_message
    real_commit_final = storage.commit_final_reply_and_check_inbox

    def track_batch(*args, **kwargs):
        result = real_commit_batch(*args, **kwargs)
        commit_events.append("db:tool_batch")
        return result

    def track_tool(*args, **kwargs):
        result = real_commit_tool(*args, **kwargs)
        commit_events.append(f"db:tool_result:{kwargs['tool_call_id']}")
        return result

    def track_final(*args, **kwargs):
        result = real_commit_final(*args, **kwargs)
        commit_events.append("db:final_reply")
        return result

    monkeypatch.setattr(storage, "commit_assistant_tool_calls", track_batch)
    monkeypatch.setattr(storage, "commit_tool_result_message", track_tool)
    monkeypatch.setattr(storage, "commit_final_reply_and_check_inbox", track_final)

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="echo",
            description="回显",
            input_schema={"type": "object"},
            read_only=True,
            handler=lambda args: ToolExecutionResult(
                model_content=f"ok:{args.get('v')}"
            ),
        )
    )

    observed_sequence: list[str] = []

    class RecordingBus(SessionEventBus):
        def publish(self, session_id, history_generation, event_type, payload):
            if event_type == "message.committed":
                msg = payload["message"]
                observed_sequence.append(f"ev:committed:{msg['role']}:{msg['kind']}")
                if msg["role"] == "assistant" and any(
                    b["type"] == "tool_call" for b in msg["content"]
                ):
                    assert "db:tool_batch" in commit_events
                elif msg["role"] == "tool_result":
                    call_id = msg["content"][0]["tool_call_id"]
                    assert f"db:tool_result:{call_id}" in commit_events
                elif msg["role"] == "assistant":
                    assert "db:final_reply" in commit_events
            elif event_type == "tool.progress":
                observed_sequence.append(
                    f"ev:tool:{payload['status']}:{payload['tool_call_id']}"
                )
                if payload["status"] == "completed":
                    assert f"db:tool_result:{payload['tool_call_id']}" in commit_events
            elif event_type == "task.updated":
                observed_sequence.append(f"ev:task:{payload['task']['status']}")
            elif event_type == "message.discarded":
                observed_sequence.append(f"ev:discarded:{payload['reason']}")
            return super().publish(session_id, history_generation, event_type, payload)

    bus = RecordingBus(max_buffer_size=128)
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                chunks=("先查一下",),
                tool_calls=(ToolCallBlock(id="c_1", name="echo", arguments={"v": 1}),),
                stop_reason="tool_use",
            ),
            ScriptedStep(chunks=("查好了。",), stop_reason="stop"),
        ]
    )
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=model,
        event_bus=bus,
        boot_id="boot_order",
        tool_registry=registry,
    )
    try:
        sess = kernel.create_session("scope_order", title="顺序校验")
        kernel.submit_message(
            "scope_order",
            sess.id,
            client_request_id="req_order",
            history_generation=0,
            text="查一下",
        )
        _wait_until(
            lambda: kernel.get_session_view("scope_order", sess.id).active_task is None
        )
        assert observed_sequence == [
            "ev:task:running",
            "ev:committed:user:prompt",
            "ev:committed:assistant:assistant",
            "ev:task:running",
            "ev:tool:started:c_1",
            "ev:tool:completed:c_1",
            "ev:committed:tool_result:tool_result",
            "ev:committed:assistant:assistant",
            "ev:task:completed",
        ]
        # Leading text before tool calls replaced the streamed temp message id.
        committed = [
            ev.payload
            for ev in _drain_events(bus, sess.id)
            if ev.type == "message.committed"
            and ev.payload["message"]["role"] == "assistant"
        ]
        assert committed[0]["replaces_temp_message_id"] is not None
        assert committed[1]["replaces_temp_message_id"] is not None
    finally:
        kernel.shutdown()


def test_empty_leading_delta_discarded_before_tool_batch_and_steering_continues(
    tmp_path,
):
    settings = _sqlite_settings(tmp_path / "steer_continue.db")
    initialize_kernel_database(settings)

    first_started = Event()
    release_first = Event()
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="ping",
            description="ping",
            input_schema={"type": "object"},
            read_only=True,
            handler=lambda _args: ToolExecutionResult(model_content="pong"),
        )
    )
    bus = SessionEventBus(max_buffer_size=128)
    raw_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                chunks=("前导流文本",),
                tool_calls=(),
                stop_reason="stop",
                started_event=first_started,
                wait_event=release_first,
            ),
            ScriptedStep(
                chunks=("收到引导，重新处理。",),
                stop_reason="stop",
            ),
        ]
    )
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=model,
        event_bus=bus,
        boot_id="boot_steer",
        tool_registry=registry,
    )
    try:
        sess = kernel.create_session("scope_steer", title="引导续跑")
        sent = kernel.submit_message(
            "scope_steer",
            sess.id,
            client_request_id="req_s0",
            history_generation=0,
            text="看图",
            attachments=[
                {
                    "filename": "a.png",
                    "mime_type": "image/png",
                    "data_base64": raw_b64,
                }
            ],
        )
        assert first_started.wait(timeout=2.0)
        kernel.steer_task(
            "scope_steer",
            sess.id,
            task_id=sent.task.id,
            history_generation=0,
            client_request_id="steer_1",
            text="补充要求：只看重点",
        )
        release_first.set()
        _wait_until(
            lambda: kernel.get_session_view("scope_steer", sess.id).active_task is None
        )
        assert model.call_count == 2
        assert raw_b64 in model.requests[0].model_dump_json()
        assert raw_b64 not in model.requests[1].model_dump_json()
        assert "补充要求：只看重点" in model.requests[1].model_dump_json()
        view = kernel.get_session_view("scope_steer", sess.id)
        assert [m.kind for m in view.messages] == [
            "prompt",
            "assistant",
            "steer",
            "assistant",
        ]
    finally:
        release_first.set()
        kernel.shutdown()


def test_tool_use_with_leading_delta_and_no_final_text_discards_temp_stream(tmp_path):
    settings = _sqlite_settings(tmp_path / "discard_temp.db")
    initialize_kernel_database(settings)

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="ping",
            description="ping",
            input_schema={"type": "object"},
            read_only=True,
            handler=lambda _args: ToolExecutionResult(model_content="pong"),
        )
    )
    bus = SessionEventBus(max_buffer_size=128)

    class _LeadingDeltaToolProvider:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, request: ModelRequest) -> ModelResponse:
            raise NotImplementedError

        def stream(self, request, *, cancel_event=None):
            del request, cancel_event
            self.calls += 1
            if self.calls == 1:
                yield TextDeltaEvent(text="前导片段")
                yield ResponseCompletedEvent(
                    response=ModelResponse(
                        content=(ToolCallBlock(id="d_1", name="ping", arguments={}),),
                        stop_reason="tool_use",
                    )
                )
                return
            yield TextDeltaEvent(text="完毕")
            yield ResponseCompletedEvent(
                response=ModelResponse(
                    content=(TextBlock(text="完毕"),),
                    stop_reason="stop",
                )
            )

    kernel = AgentKernel(
        db_settings=settings,
        model_provider=_LeadingDeltaToolProvider(),
        event_bus=bus,
        boot_id="boot_disc",
        tool_registry=registry,
    )
    try:
        sess = kernel.create_session("scope_disc", title="丢弃临时流")
        kernel.submit_message(
            "scope_disc",
            sess.id,
            client_request_id="req_disc",
            history_generation=0,
            text="ping",
        )
        _wait_until(
            lambda: kernel.get_session_view("scope_disc", sess.id).active_task is None
        )
        events = _drain_events(bus, sess.id)
        discarded = [ev for ev in events if ev.type == "message.discarded"]
        assert len(discarded) == 1
        assert discarded[0].payload["reason"] == "replaced_by_tool_calls"
        assistant_committed = [
            ev
            for ev in events
            if ev.type == "message.committed"
            and ev.payload["message"]["role"] == "assistant"
        ]
        assert assistant_committed[0].payload["replaces_temp_message_id"] is None
    finally:
        kernel.shutdown()


def test_sequential_suspend_write_branches_and_stop_priority(tmp_path):
    settings = _sqlite_settings(tmp_path / "seq_batch.db")
    initialize_kernel_database(settings)

    executed: list[str] = []
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="read_step",
            description="read",
            input_schema={"type": "object"},
            read_only=True,
            handler=lambda args: (
                executed.append(f"read:{args.get('i')}")
                or ToolExecutionResult(model_content=f"r{args.get('i')}")
            ),
        )
    )
    registry.register(
        ToolSpec(
            name="write_step",
            description="write",
            input_schema={"type": "object"},
            read_only=False,
            handler=lambda args: (
                executed.append(f"write:{args.get('i')}")
                or ToolExecutionResult(model_content=f"w{args.get('i')}")
            ),
        )
    )

    def failing_prepare(_cursor, _scope, _tool, _args):
        raise ValueError("bad write payload")

    def noop_apply(_cursor, _scope, _tool, _args, _pre):
        return ToolExecutionResult(model_content="done")

    fail_policy = storage.WritePolicy(
        prepare_write=failing_prepare,
        apply_approved_write=noop_apply,
    )
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(id="s_0", name="read_step", arguments={"i": 0}),
                    ToolCallBlock(id="s_1", name="write_step", arguments={"i": 1}),
                    ToolCallBlock(id="s_2", name="read_step", arguments={"i": 2}),
                ),
                stop_reason="tool_use",
            ),
            ScriptedStep(chunks=("已跳过后续调用。",), stop_reason="stop"),
        ]
    )
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=model,
        event_bus=SessionEventBus(),
        boot_id="boot_seq_fail",
        tool_registry=registry,
        write_policy=fail_policy,
    )
    try:
        sess = kernel.create_session("scope_seq", title="提案失败跳过")
        kernel.submit_message(
            "scope_seq",
            sess.id,
            client_request_id="req_seq_fail",
            history_generation=0,
            text="执行混合批次",
        )
        _wait_until(
            lambda: kernel.get_session_view("scope_seq", sess.id).active_task is None
        )
        assert executed == ["read:0"]
        results = [
            b
            for m in model.requests[1].messages
            if m.role == "tool"
            for b in m.content
            if isinstance(b, ToolResultBlock)
        ]
        assert [b.tool_call_id for b in results] == ["s_0", "s_1", "s_2"]
        assert results[0].is_error is False
        assert results[1].is_error is True
        assert "写入提案校验失败" in results[1].content
        assert results[2].is_error is True
        assert "原计划已跳过" in results[2].content
    finally:
        kernel.shutdown()


def test_stop_requested_before_step_and_mid_parallel_batch_skips_remaining(tmp_path):
    settings = _sqlite_settings(tmp_path / "stop_mid.db")
    initialize_kernel_database(settings)

    started = Event()
    release = Event()
    ran: list[int] = []
    ran_lock = Lock()

    def make_reader(idx: int):
        def handler(_args: dict[str, object]) -> ToolExecutionResult:
            with ran_lock:
                ran.append(idx)
            if idx == 0:
                started.set()
                assert release.wait(timeout=3.0)
            return ToolExecutionResult(model_content=f"ok:{idx}")

        return handler

    registry = ToolRegistry()
    for idx in range(3):
        registry.register(
            ToolSpec(
                name=f"r_{idx}",
                description="reader",
                input_schema={"type": "object"},
                read_only=True,
                handler=make_reader(idx),
            )
        )
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=tuple(
                    ToolCallBlock(id=f"p_{idx}", name=f"r_{idx}", arguments={})
                    for idx in range(3)
                ),
                stop_reason="tool_use",
            ),
            ScriptedStep(chunks=("不应继续推理",), stop_reason="stop"),
        ]
    )
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=model,
        event_bus=SessionEventBus(),
        boot_id="boot_stop_mid",
        tool_registry=registry,
        max_read_only_concurrency=1,
    )
    try:
        sess = kernel.create_session("scope_stop", title="批次中止")
        sent = kernel.submit_message(
            "scope_stop",
            sess.id,
            client_request_id="req_stop_mid",
            history_generation=0,
            text="跑三个",
        )
        assert started.wait(timeout=2.0)
        kernel.stop_task(
            "scope_stop",
            sess.id,
            task_id=sent.task.id,
            history_generation=0,
            client_request_id="stop_1",
        )
        release.set()
        _wait_until(
            lambda: kernel.get_session_view("scope_stop", sess.id).active_task is None
        )
        assert ran == [0]
        assert model.call_count == 1
        with (
            db.use_database_settings(settings, reject_v1=True),
            db.connect() as conn,
            conn.cursor() as cursor,
        ):
            cursor.execute("SELECT status FROM tasks WHERE id = %s", (sent.task.id,))
            assert cursor.fetchone() == {"status": "stopped"}
            cursor.execute(
                "SELECT details_json FROM messages WHERE session_id = %s AND role = 'tool_result' ORDER BY id ASC",
                (sess.id,),
            )
            details = [json.loads(row["details_json"]) for row in cursor.fetchall()]
        assert [d.get("status") for d in details] == [None, "skipped", "skipped"]
        assert [d.get("is_error") for d in details] == [False, True, True]
    finally:
        release.set()
        kernel.shutdown()


def test_parallel_batch_dynamic_refill_cap_4_and_truncation_retry_once(tmp_path):
    settings = _sqlite_settings(tmp_path / "refill_trunc.db")
    initialize_kernel_database(settings)

    wave = Barrier(4)
    lock = Lock()
    active = 0
    peak = 0
    entered_4_while_0_blocked = Event()
    call_0_done = Event()
    release_0 = Event()

    def make_reader(idx: int):
        def handler(_args: dict[str, object]) -> ToolExecutionResult:
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                if idx < 4:
                    wave.wait(timeout=5.0)
                if idx == 0:
                    assert release_0.wait(timeout=5.0)
                elif idx == 4 and not call_0_done.is_set():
                    entered_4_while_0_blocked.set()
                return ToolExecutionResult(model_content=f"v{idx}")
            finally:
                if idx == 0:
                    call_0_done.set()
                with lock:
                    active -= 1

        return handler

    registry = ToolRegistry()
    for idx in range(5):
        registry.register(
            ToolSpec(
                name=f"t_{idx}",
                description="reader",
                input_schema={"type": "object"},
                read_only=True,
                handler=make_reader(idx),
            )
        )

    class _TruncatingProvider:
        def __init__(self) -> None:
            self.requests = []

        def generate(self, request: ModelRequest) -> ModelResponse:
            raise NotImplementedError

        def stream(self, request, *, cancel_event=None):
            del cancel_event
            call_idx = len(self.requests)
            self.requests.append(request)
            if call_idx == 0:
                yield TextDeltaEvent(text="截断草稿")
                yield ResponseCompletedEvent(
                    response=ModelResponse(
                        content=(),
                        stop_reason="length",
                        tool_calls_truncated=True,
                    )
                )
                return
            if call_idx == 1:
                yield ResponseCompletedEvent(
                    response=ModelResponse(
                        content=tuple(
                            ToolCallBlock(id=f"c_{i}", name=f"t_{i}", arguments={})
                            for i in range(5)
                        ),
                        stop_reason="tool_use",
                    )
                )
                return
            yield TextDeltaEvent(text="全部完成")
            yield ResponseCompletedEvent(
                response=ModelResponse(
                    content=(TextBlock(text="全部完成"),),
                    stop_reason="stop",
                )
            )

    model = _TruncatingProvider()
    bus = SessionEventBus(max_buffer_size=128)
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=model,
        event_bus=bus,
        boot_id="boot_rt",
        tool_registry=registry,
        max_read_only_concurrency=4,
    )
    try:
        sess = kernel.create_session("scope_rt", title="截断与补位")
        kernel.submit_message(
            "scope_rt",
            sess.id,
            client_request_id="req_rt",
            history_generation=0,
            text="执行",
        )
        assert entered_4_while_0_blocked.wait(timeout=5.0)
        release_0.set()
        _wait_until(
            lambda: kernel.get_session_view("scope_rt", sess.id).active_task is None
        )
        assert peak == 4
        # Retry instruction appears on request 2, cleared after batch commits on request 3.
        assert "输出长度上限被截断" in model.requests[1].model_dump_json()
        assert "输出长度上限被截断" not in model.requests[2].model_dump_json()
        discarded = [
            ev.payload["reason"]
            for ev in _drain_events(bus, sess.id)
            if ev.type == "message.discarded"
        ]
        assert discarded == ["output_truncated"]
        # Model receives tool results in original call order.
        tool_ids = [
            b.tool_call_id
            for m in model.requests[2].messages
            if m.role == "tool"
            for b in m.content
            if isinstance(b, ToolResultBlock)
        ]
        assert tool_ids == [f"c_{i}" for i in range(5)]
    finally:
        release_0.set()
        wave.abort()
        kernel.shutdown()

    # Second consecutive truncated tool call fails without a second retry.
    class _AlwaysTruncatedProvider:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, request: ModelRequest) -> ModelResponse:
            raise NotImplementedError

        def stream(self, request, *, cancel_event=None):
            del request, cancel_event
            self.calls += 1
            yield TextDeltaEvent(text="半截")
            yield ResponseCompletedEvent(
                response=ModelResponse(
                    content=(),
                    stop_reason="length",
                    tool_calls_truncated=True,
                )
            )

    always_trunc = _AlwaysTruncatedProvider()
    bus2 = SessionEventBus(max_buffer_size=64)
    k2 = AgentKernel(
        db_settings=settings,
        model_provider=always_trunc,
        event_bus=bus2,
        boot_id="boot_rt_fail",
        tool_registry=registry,
    )
    try:
        sess2 = k2.create_session("scope_rt2", title="连续截断")
        sent2 = k2.submit_message(
            "scope_rt2",
            sess2.id,
            client_request_id="req_rt2",
            history_generation=0,
            text="执行",
        )
        _wait_until(
            lambda: k2.get_session_view("scope_rt2", sess2.id).active_task is None
        )
        assert always_trunc.calls == 2
        with (
            db.use_database_settings(settings, reject_v1=True),
            db.connect() as conn,
            conn.cursor() as cursor,
        ):
            cursor.execute(
                "SELECT status, error_code FROM tasks WHERE id = %s",
                (sent2.task.id,),
            )
            assert cursor.fetchone() == {
                "status": "failed",
                "error_code": "output_truncated",
            }
        # Exactly one message.discarded event per attempt (never duplicated on terminal fail).
        assert [
            ev.payload["reason"]
            for ev in _drain_events(bus2, sess2.id)
            if ev.type == "message.discarded"
        ] == ["output_truncated", "output_truncated"]
    finally:
        k2.shutdown()


def test_generic_kernel_defaults_and_v2_adapter_preserve_exact_wording(
    tmp_path, monkeypatch
):
    from app.rental_agent.approval_setup import RENTAL_APPROVAL_REQUIRED_MESSAGE
    from app.rental_agent.model_config import RENTAL_MODEL_CONFIG_HINT

    # Generic kernel defaults contain no rental-specific wording.
    assert "房源" not in DEFAULT_MODEL_CONFIG_HINT
    assert "租客" not in DEFAULT_MODEL_CONFIG_HINT

    settings = _sqlite_settings(tmp_path / "generic_msg.db")
    initialize_kernel_database(settings)
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="write_doc",
            description="写入",
            input_schema={"type": "object"},
            read_only=False,
            handler=lambda _args: ToolExecutionResult(model_content="never"),
        )
    )
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=(ToolCallBlock(id="w1", name="write_doc", arguments={}),),
                stop_reason="tool_use",
            ),
            ScriptedStep(chunks=("未写入",), stop_reason="stop"),
        ]
    )
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=model,
        event_bus=SessionEventBus(),
        boot_id="boot_generic",
        tool_registry=registry,
    )
    try:
        sess = kernel.create_session("scope_g", title="通用文案")
        kernel.submit_message(
            "scope_g",
            sess.id,
            client_request_id="req_g",
            history_generation=0,
            text="写",
        )
        _wait_until(
            lambda: kernel.get_session_view("scope_g", sess.id).active_task is None
        )
        result_msg = next(
            b
            for m in model.requests[1].messages
            if m.role == "tool"
            for b in m.content
            if isinstance(b, ToolResultBlock)
        )
        assert "租客" not in result_msg.content
        assert "approval_required" in result_msg.content
    finally:
        kernel.shutdown()

    # Adapter message injected into kernel emits exact rental wording.
    model_rental = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=(ToolCallBlock(id="w2", name="write_doc", arguments={}),),
                stop_reason="tool_use",
            ),
            ScriptedStep(chunks=("未写入",), stop_reason="stop"),
        ]
    )
    rental_kernel = AgentKernel(
        db_settings=settings,
        model_provider=model_rental,
        event_bus=SessionEventBus(),
        boot_id="boot_rental_msg",
        tool_registry=registry,
        approval_required_message=RENTAL_APPROVAL_REQUIRED_MESSAGE,
    )
    try:
        sess_r = rental_kernel.create_session("scope_r", title="租房文案")
        rental_kernel.submit_message(
            "scope_r",
            sess_r.id,
            client_request_id="req_r",
            history_generation=0,
            text="写",
        )
        _wait_until(
            lambda: (
                rental_kernel.get_session_view("scope_r", sess_r.id).active_task is None
            )
        )
        result_r = next(
            b
            for m in model_rental.requests[1].messages
            if m.role == "tool"
            for b in m.content
            if isinstance(b, ToolResultBlock)
        )
        assert (
            "该写入操作需要租客批准后才能执行，当前阶段未授予写入权限。"
            in result_r.content
        )
    finally:
        rental_kernel.shutdown()

    # V2 app passes exact rental model_config_hint and approval_required_message.
    from app import v2_main
    from app.rental_agent.config import V2DatabaseSettings

    app, _ = create_offline_test_app(
        scenario="slow-stream",
        delay_ms=0,
        db_path=tmp_path / "v2_wording.db",
        chroma_path=tmp_path / "vectors",
    )
    with TestClient(app) as client:
        status = client.get("/api/v2/status").json()
        assert status["model_config_hint"] is None

    captured_kwargs: dict[str, object] = {}
    real_kernel_cls = v2_main.AgentKernel

    def _capture_kernel(*args, **kwargs):
        captured_kwargs.update(kwargs)
        return real_kernel_cls(*args, **kwargs)

    monkeypatch.setattr(v2_main, "AgentKernel", _capture_kernel)
    v2_no_model = v2_main.create_v2_app(
        db_settings=V2DatabaseSettings(
            _env_file=None,
            backend="sqlite",
            sqlite_path=str(tmp_path / "v2_hint.db"),
            auto_init=True,
        ),
        model_provider=None,
    )
    with TestClient(v2_no_model) as client:
        status = client.get("/api/v2/status").json()
        assert status["model_config_hint"] == RENTAL_MODEL_CONFIG_HINT
    assert (
        captured_kwargs.get("approval_required_message")
        == RENTAL_APPROVAL_REQUIRED_MESSAGE
    )
    assert captured_kwargs.get("model_config_hint") == RENTAL_MODEL_CONFIG_HINT

    # Adapter rewind effect descriptor returns validated RentalRewindEffect targets.
    now = datetime.now(UTC)
    card = ApprovalView(
        id="ap_v",
        workspace_id="default",
        session_id="s1",
        task_id="t1",
        trigger_message_id=1,
        tool_call_id="c1",
        tool_name="manage_viewing",
        status="completed",
        title="预约看房",
        summary="",
        arguments={},
        preview={},
        result={"status": "completed", "appointment_id": "apt_1"},
        created_at=now,
    )
    effects = _describe_rewind_effects(card)
    assert len(effects) == 1
    assert effects[0].target == "viewings"


def test_suspend_write_propagates_kernel_command_error_and_stops_batch(
    tmp_path, monkeypatch
):
    settings = _sqlite_settings(tmp_path / "suspend_err.db")
    initialize_kernel_database(settings)
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="write_op",
            description="write",
            input_schema={"type": "object"},
            read_only=False,
            handler=lambda _args: ToolExecutionResult(model_content="never"),
        )
    )
    policy = storage.WritePolicy(
        prepare_write=lambda *_args: {},
        apply_approved_write=lambda *_args: ToolExecutionResult(model_content="ok"),
    )

    def _boom_suspend(*_args, **_kwargs):
        raise KernelCommandError(409, "stale_history_generation", "历史已变化")

    monkeypatch.setattr(storage, "suspend_write", _boom_suspend)
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=(ToolCallBlock(id="sw_1", name="write_op", arguments={}),),
                stop_reason="tool_use",
            ),
        ]
    )
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=model,
        event_bus=SessionEventBus(),
        boot_id="boot_sw_err",
        tool_registry=registry,
        write_policy=policy,
    )
    try:
        sess = kernel.create_session("scope_sw", title="挂起命令异常")
        sent = kernel.submit_message(
            "scope_sw",
            sess.id,
            client_request_id="req_sw",
            history_generation=0,
            text="写",
        )
        _wait_until(
            lambda: kernel.get_session_view("scope_sw", sess.id).active_task is None
        )
        with (
            db.use_database_settings(settings, reject_v1=True),
            db.connect() as conn,
            conn.cursor() as cursor,
        ):
            cursor.execute(
                "SELECT status, error_code FROM tasks WHERE id = %s",
                (sent.task.id,),
            )
            assert cursor.fetchone() == {
                "status": "failed",
                "error_code": "model_error",
            }
            cursor.execute(
                "SELECT COUNT(*) AS n FROM messages WHERE session_id = %s AND role = 'tool_result'",
                (sess.id,),
            )
            assert cursor.fetchone()["n"] == 0
    finally:
        kernel.shutdown()


def test_step_12_limit_uses_fallback_text_and_allows_steering_followup(tmp_path):
    settings = _sqlite_settings(tmp_path / "step12_steer.db")
    initialize_kernel_database(settings)
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="r",
            description="r",
            input_schema={"type": "object"},
            read_only=True,
            handler=lambda _args: ToolExecutionResult(model_content="ok"),
        )
    )
    step13_started = Event()
    release_step13 = Event()
    steps = [
        ScriptedStep(
            tool_calls=(ToolCallBlock(id=f"c_{i}", name="r", arguments={}),),
            stop_reason="tool_use",
        )
        for i in range(12)
    ]
    steps.append(
        ScriptedStep(
            chunks=(),
            tool_calls=(ToolCallBlock(id="rogue", name="r", arguments={}),),
            stop_reason="tool_use",
            started_event=step13_started,
            wait_event=release_step13,
        )
    )
    steps.append(ScriptedStep(chunks=("按新引导继续。",), stop_reason="stop"))

    model = ScriptedModelProvider(steps=steps)
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=model,
        event_bus=SessionEventBus(),
        boot_id="boot_s12",
        tool_registry=registry,
    )
    try:
        sess = kernel.create_session("scope_s12", title="12批引导")
        sent = kernel.submit_message(
            "scope_s12",
            sess.id,
            client_request_id="req_s12",
            history_generation=0,
            text="跑满",
        )
        assert step13_started.wait(timeout=5.0)
        assert model.requests[12].tools == ()
        kernel.steer_task(
            "scope_s12",
            sess.id,
            task_id=sent.task.id,
            history_generation=0,
            client_request_id="steer_after_12",
            text="再查一次",
        )
        release_step13.set()
        _wait_until(
            lambda: kernel.get_session_view("scope_s12", sess.id).active_task is None,
            timeout=5.0,
        )
        assert model.call_count == 14
        # After steering reset, tools are enabled again on call 14.
        assert len(model.requests[13].tools) == 1
        view = kernel.get_session_view("scope_s12", sess.id)
        assistant_texts = [
            m.content[0].text
            for m in view.messages
            if m.role == "assistant" and m.content and m.content[0].type == "text"
        ]
        assert any("12 批" in t for t in assistant_texts)
        assert assistant_texts[-1] == "按新引导继续。"
    finally:
        release_step13.set()
        kernel.shutdown()


def test_context_overflow_recovery_retries_before_final_model_call(tmp_path):
    settings = _sqlite_settings(tmp_path / "overflow_order.db")
    initialize_kernel_database(settings)
    attempts: list[tuple[str, int]] = []

    class _RecoverOnce:
        def recover_context_overflow(self, **kwargs) -> ContextRecoveryOutcome:
            attempts.append((str(kwargs["reason"]), int(kwargs["attempt"])))
            return ContextRecoveryOutcome(recovered=len(attempts) == 1)

    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                error=ModelProtocolError("context_window_exceeded", "超窗"),
            ),
            ScriptedStep(chunks=("恢复后成功",), stop_reason="stop"),
        ]
    )
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=model,
        event_bus=SessionEventBus(),
        boot_id="boot_ovf",
        context_recovery_policy=_RecoverOnce(),
    )
    try:
        sess = kernel.create_session("scope_ovf", title="超窗恢复")
        kernel.submit_message(
            "scope_ovf",
            sess.id,
            client_request_id="req_ovf",
            history_generation=0,
            text="你好",
        )
        _wait_until(
            lambda: kernel.get_session_view("scope_ovf", sess.id).active_task is None
        )
        assert attempts == [("context_window_exceeded", 1)]
        assert model.call_count == 2
        view = kernel.get_session_view("scope_ovf", sess.id)
        last_block = view.messages[-1].content[0]
        assert isinstance(last_block, TextBlock)
        assert last_block.text == "恢复后成功"
    finally:
        kernel.shutdown()


def test_steering_after_truncation_retry_clears_shrink_instruction_and_restores_budget(
    tmp_path,
):
    settings = _sqlite_settings(tmp_path / "steer_trunc_reset.db")
    initialize_kernel_database(settings)
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="r",
            description="r",
            input_schema={"type": "object"},
            read_only=True,
            handler=lambda _args: ToolExecutionResult(model_content="ok"),
        )
    )

    first_trunc_started = Event()
    release_first_trunc = Event()
    steered_trunc_started = Event()
    release_steered_trunc = Event()

    model = ScriptedModelProvider(
        steps=[
            # Call 0 (Turn 1): truncated tool call -> schedules truncation retry,
            # but user steers before retry runs.
            ScriptedStep(
                chunks=("截断草稿",),
                tool_calls=(ToolCallBlock(id="t_1", name="r", arguments={}),),
                stop_reason="length",
                started_event=first_trunc_started,
                wait_event=release_first_trunc,
            ),
            # Call 1 (Steered Turn 2, attempt 0): must NOT carry Turn 1 shrink instruction,
            # and must have its own truncation retry budget (so this 1st truncation retries).
            ScriptedStep(
                chunks=("新轮首次截断",),
                tool_calls=(ToolCallBlock(id="t_2", name="r", arguments={}),),
                stop_reason="length",
                started_event=steered_trunc_started,
                wait_event=release_steered_trunc,
            ),
            # Call 2 (Steered Turn 2, retry attempt 1): sees retry instruction and succeeds.
            ScriptedStep(
                chunks=("新轮重试成功。",),
                stop_reason="stop",
            ),
        ]
    )
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=model,
        event_bus=SessionEventBus(max_buffer_size=128),
        boot_id="boot_steer_trunc",
        tool_registry=registry,
    )
    try:
        sess = kernel.create_session("scope_st", title="截断后引导清理")
        sent = kernel.submit_message(
            "scope_st",
            sess.id,
            client_request_id="req_st_1",
            history_generation=0,
            text="查一下",
        )
        assert first_trunc_started.wait(timeout=3.0)
        kernel.steer_task(
            "scope_st",
            sess.id,
            task_id=sent.task.id,
            history_generation=0,
            client_request_id="steer_st_1",
            text="换个条件只查重点",
        )
        release_first_trunc.set()
        assert steered_trunc_started.wait(timeout=3.0)
        release_steered_trunc.set()
        _wait_until(
            lambda: kernel.get_session_view("scope_st", sess.id).active_task is None,
            timeout=5.0,
        )

        assert model.call_count == 3
        # Steered turn attempt 0 must not carry Turn 1's truncation shrink instruction.
        assert "输出长度上限被截断" not in model.requests[1].model_dump_json()
        assert "换个条件只查重点" in model.requests[1].model_dump_json()
        # Steered turn's own truncation retry attempt 1 receives the shrink instruction.
        assert "输出长度上限被截断" in model.requests[2].model_dump_json()

        view = kernel.get_session_view("scope_st", sess.id)
        assert view.messages[-1].content == [TextBlock(text="新轮重试成功。")]
    finally:
        release_first_trunc.set()
        release_steered_trunc.set()
        kernel.shutdown()


def test_steering_after_truncation_retry_final_reply_clears_state_and_keeps_per_turn_cap(
    tmp_path,
):
    settings = _sqlite_settings(tmp_path / "steer_trunc_final.db")
    initialize_kernel_database(settings)
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="r",
            description="r",
            input_schema={"type": "object"},
            read_only=True,
            handler=lambda _args: ToolExecutionResult(model_content="ok"),
        )
    )

    retry_reply_started = Event()
    release_retry_reply = Event()

    model = ScriptedModelProvider(
        steps=[
            # Call 0 (Turn 1): truncated tool call -> schedules truncation retry.
            ScriptedStep(
                chunks=("截断草稿",),
                tool_calls=(ToolCallBlock(id="tf_1", name="r", arguments={}),),
                stop_reason="length",
            ),
            # Call 1 (Turn 1 retry): returns plain text without tool batch (so record_tool_batch_committed not called);
            # user steers during this call so _commit_final_assistant_reply drains steering.
            ScriptedStep(
                chunks=("先答到这里。",),
                stop_reason="stop",
                started_event=retry_reply_started,
                wait_event=release_retry_reply,
            ),
            # Call 2 (Steered Turn 2, attempt 0): truncates -> allowed 1 retry.
            ScriptedStep(
                chunks=("新轮截断1",),
                tool_calls=(ToolCallBlock(id="tf_2", name="r", arguments={}),),
                stop_reason="length",
            ),
            # Call 3 (Steered Turn 2, retry attempt 1): truncates again -> must fail (cap=1 preserved).
            ScriptedStep(
                chunks=("新轮截断2",),
                tool_calls=(ToolCallBlock(id="tf_3", name="r", arguments={}),),
                stop_reason="length",
            ),
        ]
    )
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=model,
        event_bus=SessionEventBus(max_buffer_size=128),
        boot_id="boot_steer_trunc_cap",
        tool_registry=registry,
    )
    try:
        sess = kernel.create_session("scope_st_cap", title="终态引导与单轮上限")
        sent = kernel.submit_message(
            "scope_st_cap",
            sess.id,
            client_request_id="req_stc_1",
            history_generation=0,
            text="查一下",
        )
        assert retry_reply_started.wait(timeout=3.0)
        kernel.steer_task(
            "scope_st_cap",
            sess.id,
            task_id=sent.task.id,
            history_generation=0,
            client_request_id="steer_stc_1",
            text="继续追问",
        )
        release_retry_reply.set()
        _wait_until(
            lambda: (
                kernel.get_session_view("scope_st_cap", sess.id).active_task is None
            ),
            timeout=5.0,
        )

        assert model.call_count == 4
        # Call 2 (first attempt of steered turn) must not carry Turn 1's shrink instruction.
        assert "输出长度上限被截断" not in model.requests[2].model_dump_json()
        # Call 3 (retry attempt of steered turn) carries the shrink instruction once, then fails on 2nd truncation.
        assert "输出长度上限被截断" in model.requests[3].model_dump_json()
        with (
            db.use_database_settings(settings, reject_v1=True),
            db.connect() as conn,
            conn.cursor() as cursor,
        ):
            cursor.execute(
                "SELECT status, error_code FROM tasks WHERE id = %s",
                (sent.task.id,),
            )
            assert cursor.fetchone() == {
                "status": "failed",
                "error_code": "output_truncated",
            }
    finally:
        release_retry_reply.set()
        kernel.shutdown()
