"""Focused tests for agent_core tool execution context, ordering, and error handling."""

import asyncio
import json
from datetime import UTC, datetime
from threading import Event
from time import monotonic, sleep

import pytest

from app import db
from app.agent_core import (
    AgentKernel,
    SessionEventBus,
    StoredMessageRecord,
    ToolExecutionResult,
    ToolRegistry,
    ToolSpec,
    build_model_messages,
    storage,
)
from app.agent_core.storage import initialize_kernel_database
from app.llm import ToolCallBlock, ToolResultBlock
from tests.support.scripted_model import ScriptedModelProvider, ScriptedStep


def _wait_until(predicate, timeout: float = 3.0) -> None:
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        if predicate():
            return
        sleep(0.01)
    raise AssertionError("Timed out waiting for condition")


def test_build_model_messages_reorders_out_of_order_tool_results_by_call_order():
    now = datetime.now(UTC)
    history = [
        StoredMessageRecord(
            id=1,
            session_id="s1",
            task_id="t1",
            role="user",
            kind="prompt",
            content=[{"type": "text", "text": "查三项"}],
            details=None,
            structured=None,
            usage=None,
            meta=None,
            created_at=now,
        ),
        StoredMessageRecord(
            id=2,
            session_id="s1",
            task_id="t1",
            role="assistant",
            kind="assistant",
            content=[
                {"type": "tool_call", "id": "c0", "name": "t", "arguments": {"i": 0}},
                {"type": "tool_call", "id": "c1", "name": "t", "arguments": {"i": 1}},
                {"type": "tool_call", "id": "c2", "name": "t", "arguments": {"i": 2}},
            ],
            details=None,
            structured=None,
            usage=None,
            meta=None,
            created_at=now,
        ),
        # Stored in completion order: c2 -> c0 -> c1
        StoredMessageRecord(
            id=3,
            session_id="s1",
            task_id="t1",
            role="tool_result",
            kind="tool_result",
            content=[
                {
                    "type": "tool_result",
                    "tool_call_id": "c2",
                    "name": "t",
                    "content": "r2",
                    "is_error": False,
                }
            ],
            details={"call_index": 2, "completion_order": 1},
            structured=None,
            usage=None,
            meta=None,
            created_at=now,
        ),
        StoredMessageRecord(
            id=4,
            session_id="s1",
            task_id="t1",
            role="tool_result",
            kind="tool_result",
            content=[
                {
                    "type": "tool_result",
                    "tool_call_id": "c0",
                    "name": "t",
                    "content": "r0",
                    "is_error": False,
                }
            ],
            details={"call_index": 0, "completion_order": 2},
            structured=None,
            usage=None,
            meta=None,
            created_at=now,
        ),
        StoredMessageRecord(
            id=5,
            session_id="s1",
            task_id="t1",
            role="tool_result",
            kind="tool_result",
            content=[
                {
                    "type": "tool_result",
                    "tool_call_id": "c1",
                    "name": "t",
                    "content": "r1",
                    "is_error": False,
                }
            ],
            details={"call_index": 1, "completion_order": 3},
            structured=None,
            usage=None,
            meta=None,
            created_at=now,
        ),
    ]

    model_msgs = build_model_messages(history)
    tool_ids = [
        b.tool_call_id
        for m in model_msgs
        if m.role == "tool"
        for b in m.content
        if isinstance(b, ToolResultBlock)
    ]
    assert tool_ids == ["c0", "c1", "c2"]


def test_contextual_tool_emits_progress_and_unknown_or_crashing_tools_stay_paired(
    tmp_path,
):
    from app.agent_core.models import ToolExecutionContext

    settings = db.DatabaseSettings(
        _env_file=None,
        backend="sqlite",
        sqlite_path=str(tmp_path / "tools.db"),
        auto_init=True,
    )
    initialize_kernel_database(settings)

    seen_contexts: list[ToolExecutionContext] = []

    def ctx_handler(
        args: dict[str, object], ctx: ToolExecutionContext
    ) -> ToolExecutionResult:
        seen_contexts.append(ctx)
        ctx.report_progress(
            "source_started",
            {"summary": "开始扫描来源", "provider": "demo_a"},
        )
        ctx.report_progress(
            "source_completed",
            {"summary": "来源返回 2 套", "provider": "demo_a", "count": 2},
        )
        return ToolExecutionResult(
            model_content=f"ok:{args.get('q')}",
            details={"ui": "ok"},
            structured={"host": "secret"},
        )

    def boom_handler(_args: dict[str, object]) -> ToolExecutionResult:
        raise RuntimeError("boom internal secret")

    registry = ToolRegistry()
    registry.register(
        ToolSpec.with_context(
            name="ctx_reader",
            description="带上下文读取",
            input_schema={"type": "object"},
            read_only=True,
            contextual_handler=ctx_handler,
        )
    )
    registry.register(
        ToolSpec(
            name="boom_reader",
            description="异常读取",
            input_schema={"type": "object"},
            read_only=True,
            handler=boom_handler,
        )
    )

    bus = SessionEventBus(max_buffer_size=128)
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(id="u_1", name="ctx_reader", arguments={"q": "hz"}),
                    ToolCallBlock(id="u_2", name="missing_tool", arguments={}),
                    ToolCallBlock(id="u_3", name="boom_reader", arguments={}),
                ),
                stop_reason="tool_use",
            ),
            ScriptedStep(chunks=("全部已配对",), stop_reason="stop"),
        ]
    )
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=model,
        event_bus=bus,
        boot_id="boot_ctx",
        tool_registry=registry,
    )
    try:
        sess = kernel.create_session("scope_ctx", title="上下文与异常")
        kernel.submit_message(
            "scope_ctx",
            sess.id,
            client_request_id="req_ctx",
            history_generation=0,
            text="测试",
        )
        _wait_until(
            lambda: kernel.get_session_view("scope_ctx", sess.id).active_task is None
        )
        assert len(seen_contexts) == 1
        assert seen_contexts[0].scope_id == "scope_ctx"
        assert seen_contexts[0].session_id == sess.id
        assert seen_contexts[0].tool_call_id == "u_1"
        assert seen_contexts[0].call_index == 0
        assert seen_contexts[0].step_number == 1

        results = [
            b
            for m in model.requests[1].messages
            if m.role == "tool"
            for b in m.content
            if isinstance(b, ToolResultBlock)
        ]
        assert [r.tool_call_id for r in results] == ["u_1", "u_2", "u_3"]
        assert results[0].is_error is False
        assert results[1].is_error is True
        assert results[2].is_error is True
        assert "boom internal secret" not in results[2].content

        import asyncio

        async def grab():
            replay, sub = bus.subscribe(
                sess.id, buffer_instance_id=bus.buffer_instance_id, after_seq=0
            )
            bus.unsubscribe(sess.id, sub)
            return replay

        stages = [
            ev.payload.get("stage")
            for ev in asyncio.run(grab())
            if ev.type == "tool.progress" and ev.payload.get("tool_call_id") == "u_1"
        ]
        assert "source_started" in stages
        assert "source_completed" in stages
    finally:
        kernel.shutdown()


def test_cancel_event_stops_dispatch_of_queued_read_only_tools(tmp_path):
    settings = db.DatabaseSettings(
        _env_file=None,
        backend="sqlite",
        sqlite_path=str(tmp_path / "cancel.db"),
        auto_init=True,
    )
    initialize_kernel_database(settings)

    started = Event()
    release = Event()
    called: list[int] = []

    def make_tool(idx: int):
        def handler(_args: dict[str, object]) -> ToolExecutionResult:
            called.append(idx)
            if idx == 0:
                started.set()
                release.wait(timeout=2.0)
            return ToolExecutionResult(model_content=f"ok:{idx}")

        return handler

    registry = ToolRegistry()
    for idx in range(5):
        registry.register(
            ToolSpec(
                name=f"slow_{idx}",
                description="slow",
                input_schema={"type": "object"},
                read_only=True,
                handler=make_tool(idx),
            )
        )

    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=tuple(
                    ToolCallBlock(id=f"c_{i}", name=f"slow_{i}", arguments={})
                    for i in range(5)
                ),
                stop_reason="tool_use",
            ),
            ScriptedStep(chunks=("不应到达",), stop_reason="stop"),
        ]
    )
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=model,
        event_bus=SessionEventBus(),
        boot_id="boot_cancel",
        tool_registry=registry,
        max_read_only_concurrency=1,
    )
    try:
        sess = kernel.create_session("scope_cancel", title="取消")
        receipt = kernel.submit_message(
            "scope_cancel",
            sess.id,
            client_request_id="req_cancel",
            history_generation=0,
            text="跑5个",
        )
        assert started.wait(timeout=2.0)
        kernel._shutdown_event.set()
        release.set()
        _wait_until(
            lambda: kernel.get_session_view("scope_cancel", sess.id).active_task is None
        )
        # Only tool 0 ran; queued tools 1..4 were NOT dispatched.
        assert called == [0]
        assert model.call_count == 1
        with (
            db.use_database_settings(settings, reject_v1=True),
            db.connect() as conn,
            conn.cursor() as cursor,
        ):
            cursor.execute("SELECT status FROM tasks WHERE id = %s", (receipt.task.id,))
            assert cursor.fetchone() == {"status": "stopped"}
    finally:
        release.set()
        kernel.shutdown()


@pytest.mark.parametrize(
    ("round_idx", "tail_order"),
    [(0, (3, 2, 1)), (1, (1, 3, 2))],
)
def test_parallel_readonly_tools_preserve_fifo_completion_order_while_persist_blocked(
    tmp_path, monkeypatch, round_idx: int, tail_order: tuple[int, int, int]
):
    settings = db.DatabaseSettings(
        _env_file=None,
        backend="sqlite",
        sqlite_path=str(tmp_path / f"fifo_order_{round_idx}.db"),
        auto_init=True,
    )
    initialize_kernel_database(settings)

    real_commit = storage.commit_tool_result_message
    persist_started = Event()
    release_persist = Event()
    worker_release = {idx: Event() for idx in range(4)}
    worker_done = {idx: Event() for idx in range(4)}
    worker_entered = {idx: Event() for idx in range(4)}
    blocked_once = False

    def hooked_commit(*args, **kwargs):
        nonlocal blocked_once
        if not blocked_once and kwargs.get("tool_call_id") == f"r{round_idx}_c0":
            blocked_once = True
            persist_started.set()
            assert release_persist.wait(timeout=3.0)
        return real_commit(*args, **kwargs)

    def make_handler(idx: int):
        def handler(_args: dict[str, object]) -> ToolExecutionResult:
            worker_entered[idx].set()
            if idx != 0:
                assert worker_release[idx].wait(timeout=3.0)
            worker_done[idx].set()
            return ToolExecutionResult(
                model_content=f"res_{round_idx}_{idx}",
                details={"slot": idx},
                structured={"host_only": f"secret_{round_idx}_{idx}"},
            )

        return handler

    registry = ToolRegistry()
    for idx in range(4):
        registry.register(
            ToolSpec(
                name=f"fifo_tool_{idx}",
                description=f"fifo {idx}",
                input_schema={"type": "object"},
                read_only=True,
                handler=make_handler(idx),
            )
        )

    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=tuple(
                    ToolCallBlock(
                        id=f"r{round_idx}_c{idx}",
                        name=f"fifo_tool_{idx}",
                        arguments={"idx": idx},
                    )
                    for idx in range(4)
                ),
                stop_reason="tool_use",
            ),
            ScriptedStep(chunks=(f"done_{round_idx}",), stop_reason="stop"),
        ]
    )
    bus = SessionEventBus(max_buffer_size=128)
    monkeypatch.setattr(storage, "commit_tool_result_message", hooked_commit)
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=model,
        event_bus=bus,
        boot_id=f"boot_fifo_{round_idx}",
        tool_registry=registry,
        max_read_only_concurrency=4,
    )
    try:
        sess = kernel.create_session("scope_fifo", title=f"FIFO-{round_idx}")
        kernel.submit_message(
            "scope_fifo",
            sess.id,
            client_request_id=f"req_fifo_{round_idx}",
            history_generation=0,
            text="并发逆序完成",
        )
        assert persist_started.wait(timeout=3.0)
        for idx in (1, 2, 3):
            assert worker_entered[idx].wait(timeout=3.0)

        for idx in tail_order:
            worker_release[idx].set()
            assert worker_done[idx].wait(timeout=3.0)
            sleep(0.05)

        release_persist.set()
        _wait_until(
            lambda: kernel.get_session_view("scope_fifo", sess.id).active_task is None,
            timeout=3.0,
        )

        expected_ids = [
            f"r{round_idx}_c0",
            *(f"r{round_idx}_c{i}" for i in tail_order),
        ]
        expected_orders = [1, 2, 3, 4]

        # 1. Database rows ordered by id ASC follow exact completion order.
        with (
            db.use_database_settings(settings, reject_v1=True),
            db.connect() as conn,
            conn.cursor() as cursor,
        ):
            cursor.execute(
                """
                SELECT content_json, meta_json FROM messages
                WHERE session_id = %s AND role = 'tool_result'
                ORDER BY id ASC
                """,
                (sess.id,),
            )
            db_rows = cursor.fetchall()
        assert [
            json.loads(row["content_json"])[0]["tool_call_id"] for row in db_rows
        ] == expected_ids
        assert [
            json.loads(row["meta_json"])["completion_order"] for row in db_rows
        ] == expected_orders

        # 2. tool.progress completed events follow exact completion order.
        async def grab():
            replay, sub = bus.subscribe(
                sess.id, buffer_instance_id=bus.buffer_instance_id, after_seq=0
            )
            bus.unsubscribe(sess.id, sub)
            return replay

        progress_done = [
            ev.payload
            for ev in asyncio.run(grab())
            if ev.type == "tool.progress" and ev.payload.get("status") == "completed"
        ]
        assert [p["tool_call_id"] for p in progress_done] == expected_ids
        assert [p["completion_order"] for p in progress_done] == expected_orders

        # 3. SessionView messages follow exact completion order.
        view = kernel.get_session_view("scope_fifo", sess.id, limit=50)
        view_tools = [m for m in view.messages if m.role == "tool_result"]
        assert [
            m.content[0].tool_call_id
            for m in view_tools
            if isinstance(m.content[0], ToolResultBlock)
        ] == expected_ids
        assert [
            m.details["completion_order"] for m in view_tools if m.details is not None
        ] == expected_orders

        # 4. Model request preserves original call order.
        model_ids = [
            b.tool_call_id
            for m in model.requests[1].messages
            if m.role == "tool"
            for b in m.content
            if isinstance(b, ToolResultBlock)
        ]
        assert model_ids == [f"r{round_idx}_c{idx}" for idx in range(4)]
    finally:
        release_persist.set()
        for ev in worker_release.values():
            ev.set()
        monkeypatch.setattr(storage, "commit_tool_result_message", real_commit)
        kernel.shutdown()


def test_tool_progress_and_details_do_not_leak_host_fields(tmp_path):
    from app.agent_core.models import ToolExecutionContext

    settings = db.DatabaseSettings(
        _env_file=None,
        backend="sqlite",
        sqlite_path=str(tmp_path / "no_host_leak.db"),
        auto_init=True,
    )
    initialize_kernel_database(settings)

    def leaky_tool(
        _args: dict[str, object], ctx: ToolExecutionContext
    ) -> ToolExecutionResult:
        ctx.report_progress(
            "scan",
            {
                "summary": "正在扫描",
                "provider": "demo_a",
                "structured": {"host": "SECRET_PROG_STRUCT"},
                "structured_json": "SECRET_PROG_SJ",
                "meta": {"m": "SECRET_PROG_META"},
                "meta_json": "SECRET_PROG_MJ",
                "details_json": "SECRET_PROG_DJ",
                "boot_id": "SECRET_PROG_BOOT",
                "scope_id": "SECRET_PROG_SCOPE",
                "session_id": "SECRET_PROG_SESS",
                "history_generation": 999,
                "client_request_id": "SECRET_PROG_REQ",
                "request_hash": "SECRET_PROG_HASH",
                "active_task_slot": 1,
                "active_batch_message_id": 77,
                "next_tool_index": 3,
                "workspace_state_hash": "SECRET_PROG_WSH",
                "task_id": "SPOOF_TASK",
                "tool_call_id": "SPOOF_CALL",
                "status": "completed",
                "stage": "completed",
            },
        )
        return ToolExecutionResult(
            model_content="ok",
            details={
                "summary": "完成",
                "ui_label": "正常字段",
                "structured": {"host": "SECRET_DET_STRUCT"},
                "structured_json": "SECRET_DET_SJ",
                "meta": {"m": "SECRET_DET_META"},
                "meta_json": "SECRET_DET_MJ",
                "details_json": "SECRET_DET_DJ",
                "boot_id": "SECRET_DET_BOOT",
                "scope_id": "SECRET_DET_SCOPE",
                "session_id": "SECRET_DET_SESS",
                "history_generation": 888,
                "client_request_id": "SECRET_DET_REQ",
                "request_hash": "SECRET_DET_HASH",
                "active_task_slot": 1,
                "active_batch_message_id": 66,
                "next_tool_index": 2,
                "workspace_state_hash": "SECRET_DET_WSH",
                "task_id": "SPOOF_DET_TASK",
                "batch_message_id": 555,
                "step_number": 444,
                "stage": "spoof_stage",
            },
            structured={"host": "SECRET_HOST_STRUCT"},
        )

    registry = ToolRegistry()
    registry.register(
        ToolSpec.with_context(
            name="leaky_reader",
            description="测试脱敏",
            input_schema={"type": "object"},
            read_only=True,
            contextual_handler=leaky_tool,
        )
    )
    bus = SessionEventBus(max_buffer_size=128)
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(id="real_c1", name="leaky_reader", arguments={}),
                ),
                stop_reason="tool_use",
            ),
            ScriptedStep(chunks=("完毕",), stop_reason="stop"),
        ]
    )
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=model,
        event_bus=bus,
        boot_id="boot_real",
        tool_registry=registry,
    )
    try:
        sess = kernel.create_session("scope_leak", title="防泄漏")
        receipt = kernel.submit_message(
            "scope_leak",
            sess.id,
            client_request_id="req_leak",
            history_generation=0,
            text="查",
        )
        _wait_until(
            lambda: kernel.get_session_view("scope_leak", sess.id).active_task is None
        )

        async def grab():
            replay, sub = bus.subscribe(
                sess.id, buffer_instance_id=bus.buffer_instance_id, after_seq=0
            )
            bus.unsubscribe(sess.id, sub)
            return replay

        events = asyncio.run(grab())
        progress_events = [ev for ev in events if ev.type == "tool.progress"]
        progress_json = json.dumps(
            [ev.model_dump(mode="json") for ev in progress_events],
            ensure_ascii=False,
        )
        view = kernel.get_session_view("scope_leak", sess.id)
        tool_msgs = [m for m in view.messages if m.role == "tool_result"]
        assert len(tool_msgs) == 1
        assert tool_msgs[0].details is not None
        details_json = json.dumps(tool_msgs[0].details, ensure_ascii=False)
        model_json = model.requests[1].model_dump_json()

        for forbidden in (
            "SECRET_PROG_",
            "SECRET_DET_",
            "SECRET_HOST_STRUCT",
            "SPOOF_TASK",
            "SPOOF_CALL",
            "SPOOF_DET_TASK",
            "spoof_stage",
        ):
            assert forbidden not in progress_json
            assert forbidden not in details_json
            assert forbidden not in model_json
        assert "ui_label" not in model_json

        scan_event = next(
            ev for ev in progress_events if ev.payload.get("stage") == "scan"
        )
        assert scan_event.payload["status"] == "progress"
        assert scan_event.payload["tool_call_id"] == "real_c1"
        assert scan_event.payload["details"] == {"provider": "demo_a"}
        assert tool_msgs[0].details["ui_label"] == "正常字段"

        host_records = storage.read_task_tool_records(
            settings, "scope_leak", sess.id, receipt.task.id
        )
        assert len(host_records) == 1
        assert host_records[0].structured == {"host": "SECRET_HOST_STRUCT"}
    finally:
        kernel.shutdown()
