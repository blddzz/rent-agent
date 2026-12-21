"""Kernel-only tests using only the 6 kernel tables (no rental tables)."""

import asyncio
import json
import sqlite3
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier, Event, Thread
from time import monotonic, sleep

import pytest
from pydantic import ValidationError

from app import db
from app.agent_core import (
    KERNEL_SESSION_SCHEMA_MIGRATION,
    KERNEL_TABLES,
    AgentKernel,
    KernelCommandError,
    SessionEventBus,
    ToolExecutionResult,
    ToolRegistry,
    ToolSpec,
    storage,
)
from app.agent_core.storage import (
    delete_scope_records,
    initialize_kernel_database,
    load_scope_session_stats,
)
from app.llm import (
    ImageBlock,
    ModelMessage,
    ModelProtocolError,
    ModelRequest,
    ModelResponse,
    ModelStreamEvent,
    ResponseCompletedEvent,
    TextBlock,
    TokenUsage,
    ToolCallBlock,
    ToolResultBlock,
)
from tests.support.scripted_model import ScriptedModelProvider, ScriptedStep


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


def test_kernel_initializes_without_rental_tables_and_runs_isolated_flow(tmp_path):
    settings = _sqlite_settings(tmp_path / "kernel-only.db")
    initialize_kernel_database(settings)

    with closing(sqlite3.connect(tmp_path / "kernel-only.db")) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_schema WHERE type = 'table'"
            ).fetchall()
        }
    assert set(KERNEL_TABLES) <= tables
    assert "schema_migrations" in tables
    assert "workspaces" not in tables
    assert "listings" not in tables
    assert tables.isdisjoint(db.V1_MARKER_TABLES)

    # Both kernel migrations are recorded and idempotent on restart.
    initialize_kernel_database(settings)
    with closing(sqlite3.connect(tmp_path / "kernel-only.db")) as conn:
        rows = conn.execute(
            "SELECT version, name FROM schema_migrations ORDER BY version"
        ).fetchall()
    assert rows == [
        (
            KERNEL_SESSION_SCHEMA_MIGRATION.version,
            KERNEL_SESSION_SCHEMA_MIGRATION.name,
        ),
        (
            storage.KERNEL_REWIND_RECEIPT_MIGRATION.version,
            storage.KERNEL_REWIND_RECEIPT_MIGRATION.name,
        ),
        (
            storage.KERNEL_COMPACTION_USAGE_MIGRATION.version,
            storage.KERNEL_COMPACTION_USAGE_MIGRATION.name,
        ),
    ]

    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                chunks=("请问", "你的月租预算", "是多少？"),
                thinking_chunks=("先追问预算",),
                thinking_signature="sig_private_123",
                stop_reason="stop",
                usage=TokenUsage(input_tokens=42, output_tokens=12, total_tokens=54),
            )
        ]
    )
    bus = SessionEventBus(max_buffer_size=32)
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=model,
        event_bus=bus,
        boot_id="boot_test_1",
    )
    try:
        sess = kernel.create_session("scope_alpha", title="内核测试")
        assert sess.history_generation == 0

        receipt = kernel.submit_message(
            "scope_alpha",
            sess.id,
            client_request_id="req_1",
            history_generation=0,
            text="帮我找房子",
        )
        assert not receipt.deduplicated
        assert receipt.task.status == "running"

        # Same generation, same client_request_id, same content -> deduplicated.
        dup = kernel.submit_message(
            "scope_alpha",
            sess.id,
            client_request_id="req_1",
            history_generation=0,
            text="帮我找房子",
        )
        assert dup.deduplicated
        assert dup.task.id == receipt.task.id

        # Same generation, same client_request_id, different content -> 409 conflict.
        with pytest.raises(KernelCommandError) as conflict:
            kernel.submit_message(
                "scope_alpha",
                sess.id,
                client_request_id="req_1",
                history_generation=0,
                text="改了内容",
            )
        assert (conflict.value.status, conflict.value.code) == (
            409,
            "request_id_conflict",
        )

        # Wait for native follow-up reply to finish the task cleanly.
        _wait_until(
            lambda: kernel.get_session_view("scope_alpha", sess.id).active_task is None
        )
        view = kernel.get_session_view("scope_alpha", sess.id)
        assert len(view.messages) == 2
        assert view.messages[1].role == "assistant"
        assert view.messages[1].content[-1] == TextBlock(
            text="请问你的月租预算是多少？"
        )
        # Thinking signature must NOT leak into public view.
        assert "sig_private_123" not in view.model_dump_json()
        assert view.context_metrics.latest_input_tokens == 42
        assert view.context_metrics.latest_output_tokens == 12
        assert view.context_metrics.latest_total_tokens == 54
        assert model.call_count == 1
    finally:
        kernel.shutdown()


def test_llm_whitelist_rejects_extra_fields():
    with pytest.raises(ValidationError):
        ModelMessage.model_validate(
            {
                "role": "user",
                "content": (TextBlock(text="hi"),),
                "internal_meta": "must-fail",
            }
        )
    with pytest.raises(ValidationError):
        ModelRequest.model_validate({"messages": (), "secret": "must-fail"})


def test_kernel_tool_registry_interface_decoupled_from_rental():
    registry = ToolRegistry()

    def echo_handler(args: dict[str, object]) -> ToolExecutionResult:
        return ToolExecutionResult(
            model_content=f"echo:{args.get('value', '')}",
            details={"ui_only": "badge"},
            structured={"ok": True},
        )

    registry.register(
        ToolSpec(
            name="echo_note",
            description="回显笔记",
            input_schema={
                "type": "object",
                "properties": {"value": {"type": "string"}},
            },
            read_only=True,
            handler=echo_handler,
        )
    )
    tool = registry.get("echo_note")
    assert tool is not None
    assert len(registry.definitions()) == 1
    result = tool.handler({"value": "ok"})
    assert result.model_content == "echo:ok"
    assert result.details == {"ui_only": "badge"}


def test_kernel_pagination_never_splits_tool_pairs_and_model_uses_whitelist(tmp_path):
    settings = _sqlite_settings(tmp_path / "kernel-page.db")
    initialize_kernel_database(settings)

    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                chunks=("收到",),
                stop_reason="stop",
                usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
            )
        ]
    )
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=model,
        event_bus=SessionEventBus(),
        boot_id="boot_page",
    )
    try:
        sess = kernel.create_session("scope_page", title="分页测试")
        with (
            db.use_database_settings(settings, reject_v1=True),
            db.connect() as conn,
            conn.cursor() as cursor,
        ):
            # Prompt 1: user prompt + assistant tool_call + tool_result + final assistant.
            p1_rows = [
                (
                    sess.id,
                    "t1",
                    "user",
                    "prompt",
                    json.dumps(
                        [{"type": "text", "text": "第一轮找房"}], ensure_ascii=False
                    ),
                    None,
                    None,
                    None,
                    json.dumps({"internal_secret": "META_LEAK_GUARD"}),
                ),
                (
                    sess.id,
                    "t1",
                    "assistant",
                    "assistant",
                    json.dumps(
                        [
                            {
                                "type": "tool_call",
                                "id": "call_1",
                                "name": "echo_note",
                                "arguments": {"value": "first"},
                            }
                        ],
                        ensure_ascii=False,
                    ),
                    json.dumps({"detail_secret": "DETAIL_LEAK_GUARD"}),
                    json.dumps({"struct_secret": "STRUCT_LEAK_GUARD"}),
                    None,
                    json.dumps({"internal_secret": "META_LEAK_GUARD_2"}),
                ),
                (
                    sess.id,
                    "t1",
                    "tool_result",
                    "tool_result",
                    json.dumps(
                        [
                            {
                                "type": "tool_result",
                                "tool_call_id": "call_1",
                                "name": "echo_note",
                                "content": "echo:first",
                                "is_error": False,
                            }
                        ],
                        ensure_ascii=False,
                    ),
                    json.dumps({"label": "回显结果"}),
                    json.dumps({"struct_secret": "STRUCT_TOOL_SECRET"}),
                    None,
                    None,
                ),
                (
                    sess.id,
                    "t1",
                    "assistant",
                    "assistant",
                    json.dumps(
                        [{"type": "text", "text": "第一轮完成"}], ensure_ascii=False
                    ),
                    None,
                    None,
                    json.dumps(
                        {
                            "input_tokens": 20,
                            "output_tokens": 6,
                            "total_tokens": 26,
                        }
                    ),
                    None,
                ),
                # Prompt 2: user prompt + assistant tool_call + tool_result + final assistant.
                (
                    sess.id,
                    "t2",
                    "user",
                    "prompt",
                    json.dumps(
                        [{"type": "text", "text": "第二轮找房"}], ensure_ascii=False
                    ),
                    None,
                    None,
                    None,
                    None,
                ),
                (
                    sess.id,
                    "t2",
                    "assistant",
                    "assistant",
                    json.dumps(
                        [
                            {
                                "type": "tool_call",
                                "id": "call_2",
                                "name": "echo_note",
                                "arguments": {"value": "second"},
                            }
                        ],
                        ensure_ascii=False,
                    ),
                    None,
                    None,
                    None,
                    None,
                ),
                (
                    sess.id,
                    "t2",
                    "tool_result",
                    "tool_result",
                    json.dumps(
                        [
                            {
                                "type": "tool_result",
                                "tool_call_id": "call_2",
                                "name": "echo_note",
                                "content": "echo:second",
                                "is_error": False,
                            }
                        ],
                        ensure_ascii=False,
                    ),
                    None,
                    None,
                    None,
                    None,
                ),
                (
                    sess.id,
                    "t2",
                    "assistant",
                    "assistant",
                    json.dumps(
                        [{"type": "text", "text": "第二轮完成"}], ensure_ascii=False
                    ),
                    None,
                    None,
                    None,
                    None,
                ),
            ]
            ids: list[int] = []
            for row in p1_rows:
                cursor.execute(
                    """
                    INSERT INTO messages (
                        session_id, task_id, role, kind, content_json,
                        details_json, structured_json, usage_json, meta_json, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, UTC_TIMESTAMP(6))
                    """,
                    row,
                )
                assert cursor.lastrowid is not None
                ids.append(int(cursor.lastrowid))
            conn.commit()

        # Limit=2 must expand downward to prompt 2's start so tool_call & tool_result stay together.
        page_latest = kernel.get_session_view("scope_page", sess.id, limit=2)
        assert [m.id for m in page_latest.messages] == ids[4:]
        assert page_latest.has_more is True
        assert page_latest.next_before_message_id == ids[4]

        # Passing a before_message_id in the MIDDLE of prompt 2 (tool_result id=ids[6])
        # must align down to prompt 2's start (ids[4]), returning complete prompt 1!
        page_prev = kernel.get_session_view(
            "scope_page", sess.id, before_message_id=ids[6], limit=2
        )
        assert [m.id for m in page_prev.messages] == ids[:4]
        assert page_prev.has_more is False
        assert page_prev.next_before_message_id is None

        # Verify ToolCall and ToolResult stay paired in the same page.
        assert isinstance(page_prev.messages[1].content[0], ToolCallBlock)
        assert isinstance(page_prev.messages[2].content[0], ToolResultBlock)

        # Verify internal meta_json and structured_json never appear in SessionView.
        dumped_view = page_prev.model_dump_json()
        assert "META_LEAK_GUARD" not in dumped_view
        assert "STRUCT_LEAK_GUARD" not in dumped_view
        assert "STRUCT_TOOL_SECRET" not in dumped_view

        # Send a new message and verify ModelRequest only receives whitelisted fields.
        kernel.submit_message(
            "scope_page",
            sess.id,
            client_request_id="req_after_page",
            history_generation=0,
            text="第三轮",
        )
        _wait_until(
            lambda: kernel.get_session_view("scope_page", sess.id).active_task is None
        )
        captured_json = model.requests[0].model_dump_json()
        for forbidden in (
            "META_LEAK_GUARD",
            "DETAIL_LEAK_GUARD",
            "STRUCT_LEAK_GUARD",
            "STRUCT_TOOL_SECRET",
            "req_after_page",
            "boot_page",
            sess.id,
        ):
            assert forbidden not in captured_json
    finally:
        kernel.shutdown()


def test_kernel_dispatch_and_model_failure_unlock_session_and_scope_lifecycle(tmp_path):
    settings = _sqlite_settings(tmp_path / "kernel-err.db")
    initialize_kernel_database(settings)

    def broken_dispatch(_fn):
        raise RuntimeError("pool exhausted")

    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                chunks=("半截",),
                error=ModelProtocolError("upstream_reset", "模型连接中断"),
                error_after_chunks=1,
            ),
            ScriptedStep(chunks=("恢复成功",), stop_reason="stop"),
        ]
    )
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=model,
        event_bus=SessionEventBus(),
        boot_id="boot_err",
        dispatcher=broken_dispatch,
    )
    try:
        sess = kernel.create_session("scope_err", title="异常收尾")
        with pytest.raises(KernelCommandError) as err:
            kernel.submit_message(
                "scope_err",
                sess.id,
                client_request_id="req_dispatch_fail",
                history_generation=0,
                text="派发失败",
            )
        assert (err.value.status, err.value.code) == (503, "dispatch_failed")
        view = kernel.get_session_view("scope_err", sess.id)
        assert view.active_task is None

        # Switching to normal dispatch allows new message and handles model error cleanly.
        kernel._dispatcher = None
        receipt2 = kernel.submit_message(
            "scope_err",
            sess.id,
            client_request_id="req_model_fail",
            history_generation=0,
            text="触发模型异常",
        )
        _wait_until(
            lambda: kernel.get_session_view("scope_err", sess.id).active_task is None
        )
        # Verify failed task is recorded cleanly and no half-streamed assistant message saved.
        with (
            db.use_database_settings(settings, reject_v1=True),
            db.connect() as conn,
            conn.cursor() as cursor,
        ):
            cursor.execute(
                "SELECT status, error_code FROM tasks WHERE id = %s",
                (receipt2.task.id,),
            )
            row = cursor.fetchone()
            assert row == {"status": "failed", "error_code": "upstream_reset"}
            cursor.execute(
                "SELECT COUNT(*) AS n FROM messages WHERE task_id = %s AND role = 'assistant'",
                (receipt2.task.id,),
            )
            assert cursor.fetchone()["n"] == 0

        # Subsequent request succeeds.
        kernel.submit_message(
            "scope_err",
            sess.id,
            client_request_id="req_recover",
            history_generation=0,
            text="再次发送",
        )
        _wait_until(
            lambda: kernel.get_session_view("scope_err", sess.id).active_task is None
        )
        final_view = kernel.get_session_view("scope_err", sess.id)
        assert final_view.messages[-1].content == [TextBlock(text="恢复成功")]

        # Scope stats & delete_scope_records work cleanly without rental tables.
        with (
            db.use_database_settings(settings, reject_v1=True),
            db.connect() as conn,
            conn.cursor() as cursor,
        ):
            stats = load_scope_session_stats(cursor, ["scope_err"])
            assert stats["scope_err"] == (1, 0)
            delete_scope_records(cursor, "scope_err")
            conn.commit()
            assert load_scope_session_stats(cursor, ["scope_err"])["scope_err"] == (
                0,
                0,
            )
    finally:
        kernel.shutdown()


def test_event_bus_cursor_mismatch_and_image_model_input_only_current_call(tmp_path):
    settings = _sqlite_settings(tmp_path / "kernel-img.db")
    initialize_kernel_database(settings)
    bus = SessionEventBus(max_buffer_size=2)
    cursor_before = bus.current_cursor("s1")
    assert cursor_before.seq == 0

    # Overflow ring buffer and verify cursor expiration signals sync_required.
    for i in range(4):
        bus.publish("s1", 0, "message.delta", {"task_id": "t1", "delta": str(i)})

    async def check_subscriptions() -> None:
        replay_bad_buf, sub_bad_buf = bus.subscribe(
            "s1", buffer_instance_id="buf_other", after_seq=0
        )
        assert len(replay_bad_buf) == 1 and replay_bad_buf[0].type == "sync_required"
        assert replay_bad_buf[0].payload["reason"] == "buffer_instance_mismatch"
        bus.unsubscribe("s1", sub_bad_buf)

        replay_expired, sub_expired = bus.subscribe(
            "s1", buffer_instance_id=bus.buffer_instance_id, after_seq=0
        )
        assert len(replay_expired) == 1 and replay_expired[0].type == "sync_required"
        assert replay_expired[0].payload["reason"] == "cursor_expired"
        bus.unsubscribe("s1", sub_expired)

    asyncio.run(check_subscriptions())

    # Image binary only passed for current call, never persisted or re-sent next turn.
    raw_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(chunks=("看见图片了",), stop_reason="stop"),
            ScriptedStep(chunks=("第二轮回复",), stop_reason="stop"),
        ]
    )
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=model,
        event_bus=bus,
        boot_id="boot_img",
    )
    try:
        sess = kernel.create_session("scope_img", title="图片测试")
        kernel.submit_message(
            "scope_img",
            sess.id,
            client_request_id="req_img_1",
            history_generation=0,
            text="看图",
            attachments=[
                {
                    "filename": "room.png",
                    "mime_type": "image/png",
                    "data_base64": raw_b64,
                }
            ],
        )
        _wait_until(
            lambda: kernel.get_session_view("scope_img", sess.id).active_task is None
        )
        first_req_blocks = model.requests[0].messages[-1].content
        assert any(
            isinstance(b, ImageBlock) and b.data_base64 == raw_b64
            for b in first_req_blocks
        )

        # Verify raw DB file bytes never contain the base64 payload.
        assert raw_b64.encode() not in (tmp_path / "kernel-img.db").read_bytes()

        # Second turn must NOT send data_base64 again, only placeholder text.
        kernel.submit_message(
            "scope_img",
            sess.id,
            client_request_id="req_img_2",
            history_generation=0,
            text="继续",
        )
        _wait_until(
            lambda: kernel.get_session_view("scope_img", sess.id).active_task is None
        )
        second_req_json = model.requests[1].model_dump_json()
        assert raw_b64 not in second_req_json
        assert "[附带 1 张图片：room.png]" in second_req_json
    finally:
        kernel.shutdown()


def test_stale_generation_and_concurrent_active_task_rejected(tmp_path):
    settings = _sqlite_settings(tmp_path / "kernel-gen.db")
    initialize_kernel_database(settings)
    started = Event()
    release = Event()
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                chunks=("慢回复",),
                started_event=started,
                wait_event=release,
            )
        ]
    )
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=model,
        event_bus=SessionEventBus(),
        boot_id="boot_gen",
    )
    try:
        sess = kernel.create_session("scope_gen", title="并发代次")
        r1 = kernel.submit_message(
            "scope_gen",
            sess.id,
            client_request_id="req_slow",
            history_generation=0,
            text="慢任务",
        )
        assert started.wait(timeout=2)

        with pytest.raises(KernelCommandError) as active_err:
            kernel.submit_message(
                "scope_gen",
                sess.id,
                client_request_id="req_second",
                history_generation=0,
                text="第二个任务",
            )
        assert (active_err.value.status, active_err.value.code) == (
            409,
            "active_task_exists",
        )
        assert active_err.value.extra["active_task_id"] == r1.task.id

        release.set()
        _wait_until(
            lambda: kernel.get_session_view("scope_gen", sess.id).active_task is None
        )

        # Bump generation in DB to simulate rewind; stale generation command must be rejected.
        with (
            db.use_database_settings(settings, reject_v1=True),
            db.connect() as conn,
            conn.cursor() as cursor,
        ):
            cursor.execute(
                "UPDATE sessions SET history_generation = 1 WHERE id = %s", (sess.id,)
            )
            conn.commit()
        with pytest.raises(KernelCommandError) as stale_err:
            kernel.submit_message(
                "scope_gen",
                sess.id,
                client_request_id="req_slow",
                history_generation=0,
                text="慢任务",
            )
        assert (stale_err.value.status, stale_err.value.code) == (
            409,
            "stale_history_generation",
        )
        assert stale_err.value.extra["current_history_generation"] == 1
    finally:
        release.set()
        kernel.shutdown()


def test_read_session_snapshot_data_consistent_under_concurrent_commit(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "kernel-snapshot.db"
    settings = _sqlite_settings(db_path)
    initialize_kernel_database(settings)

    started = Event()
    release = Event()
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                chunks=("第一轮回复",),
                usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
            ),
            ScriptedStep(
                chunks=("第二轮完成",),
                started_event=started,
                wait_event=release,
                usage=TokenUsage(input_tokens=25, output_tokens=8, total_tokens=33),
            ),
        ]
    )
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=model,
        event_bus=SessionEventBus(),
        boot_id="boot_snap",
    )
    try:
        sess = kernel.create_session("scope_snap", title="快照一致性")
        kernel.submit_message(
            "scope_snap",
            sess.id,
            client_request_id="req_snap_1",
            history_generation=0,
            text="第一句",
        )
        _wait_until(
            lambda: kernel.get_session_view("scope_snap", sess.id).active_task is None
        )

        # Start task 2 and keep it running while snapshot begins.
        r2 = kernel.submit_message(
            "scope_snap",
            sess.id,
            client_request_id="req_snap_2",
            history_generation=0,
            text="第二句",
        )
        assert started.wait(timeout=2)

        real_execute = db.SqliteCursor.execute
        real_connect = db.connect
        triggered = False
        commit_done = Event()
        rollback_called = False
        in_tx_at_close: list[bool] = []
        real_rollback = db.SqliteConnection.rollback
        real_close = db.SqliteConnection.close

        def hooked_rollback(self):
            nonlocal rollback_called
            rollback_called = True
            return real_rollback(self)

        def hooked_close(self):
            in_tx_at_close.append(bool(self.in_transaction))
            return real_close(self)

        def hooked_execute(self, sql, params=None):
            nonlocal triggered
            result = real_execute(self, sql, params)
            if not triggered and "SELECT id, role, kind FROM messages" in sql:
                triggered = True
                # Commit task 2's assistant message and clear active_task_slot
                # right in the middle of read_session_snapshot_data().
                release.set()
                deadline = monotonic() + 3.0
                while monotonic() < deadline:
                    with (
                        db.use_database_settings(settings, reject_v1=True),
                        real_connect() as check_conn,
                        check_conn.cursor() as check_cur,
                    ):
                        check_cur.execute(
                            "SELECT status FROM tasks WHERE id = %s",
                            (r2.task.id,),
                        )
                        row = check_cur.fetchone()
                        if row and row["status"] == "completed":
                            commit_done.set()
                            break
                    sleep(0.01)
                assert commit_done.is_set(), "Background task did not finish"
            return result

        monkeypatch.setattr(db.SqliteConnection, "rollback", hooked_rollback)
        monkeypatch.setattr(db.SqliteConnection, "close", hooked_close)
        monkeypatch.setattr(db.SqliteCursor, "execute", hooked_execute)
        snap = storage.read_session_snapshot_data(settings, "scope_snap", sess.id)
        assert triggered and commit_done.is_set()

        # All SELECTs inside the snapshot must see the consistent pre-commit state:
        # 3 messages (prompt1, assistant1, prompt2), active_task=r2, and 1 usage.
        assert len(snap.messages) == 3
        assert snap.active_task is not None
        assert snap.active_task.id == r2.task.id
        assert len(snap.assistant_usages) == 1
        assert rollback_called
        assert in_tx_at_close and all(not active for active in in_tx_at_close)

        # Subsequent fresh snapshot observes the committed post-commit state.
        monkeypatch.setattr(db.SqliteConnection, "rollback", real_rollback)
        monkeypatch.setattr(db.SqliteConnection, "close", real_close)
        monkeypatch.setattr(db.SqliteCursor, "execute", real_execute)
        fresh = storage.read_session_snapshot_data(settings, "scope_snap", sess.id)
        assert len(fresh.messages) == 4
        assert fresh.active_task is None
        assert len(fresh.assistant_usages) == 2
    finally:
        release.set()
        kernel.shutdown()


def test_concurrent_submit_message_same_and_different_ids_execute_once(tmp_path):
    settings = _sqlite_settings(tmp_path / "kernel-conc.db")
    initialize_kernel_database(settings)

    started1 = Event()
    release1 = Event()
    started2 = Event()
    release2 = Event()
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                chunks=("第一次",),
                started_event=started1,
                wait_event=release1,
            ),
            ScriptedStep(
                chunks=("第二次",),
                started_event=started2,
                wait_event=release2,
            ),
        ]
    )
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=model,
        event_bus=SessionEventBus(),
        boot_id="boot_conc",
    )
    try:
        sess = kernel.create_session("scope_conc", title="真并发提交")

        # 1. Five concurrent threads submit identical client_request_id & payload.
        barrier1 = Barrier(5)

        def send_same(_idx: int):
            barrier1.wait(timeout=3)
            return kernel.submit_message(
                "scope_conc",
                sess.id,
                client_request_id="req_same_id",
                history_generation=0,
                text="并发同ID",
            )

        with ThreadPoolExecutor(max_workers=5) as pool:
            results = list(pool.map(send_same, range(5)))

        assert started1.wait(timeout=2)
        assert sum(not r.deduplicated for r in results) == 1
        assert sum(r.deduplicated for r in results) == 4
        assert len({r.task.id for r in results}) == 1
        assert model.call_count == 1
        release1.set()
        _wait_until(
            lambda: kernel.get_session_view("scope_conc", sess.id).active_task is None
        )

        # 2. Five concurrent threads submit distinct client_request_id values.
        barrier2 = Barrier(5)

        def send_diff(idx: int):
            barrier2.wait(timeout=3)
            try:
                return (
                    "ok",
                    kernel.submit_message(
                        "scope_conc",
                        sess.id,
                        client_request_id=f"req_diff_{idx}",
                        history_generation=0,
                        text=f"并发不同ID-{idx}",
                    ),
                )
            except KernelCommandError as error:
                return ("err", (error.status, error.code))

        with ThreadPoolExecutor(max_workers=5) as pool:
            outcomes = list(pool.map(send_diff, range(5)))

        assert started2.wait(timeout=2)
        winners = [payload for kind, payload in outcomes if kind == "ok"]
        losers = [payload for kind, payload in outcomes if kind == "err"]
        assert len(winners) == 1
        assert losers == [(409, "active_task_exists")] * 4
        assert model.call_count == 2
        release2.set()
        _wait_until(
            lambda: kernel.get_session_view("scope_conc", sess.id).active_task is None
        )
    finally:
        release1.set()
        release2.set()
        kernel.shutdown()


def test_assistant_image_block_persists_only_placeholder_and_metadata(tmp_path):
    db_path = tmp_path / "kernel-assistant-img.db"
    settings = _sqlite_settings(db_path)
    initialize_kernel_database(settings)

    secret_b64 = "c2VjcmV0X2Fzc2lzdGFudF9pbWFnZV8xMjM0NTY="
    secret_b64_no_placeholder = "c2VjcmV0X2Fzc2lzdGFudF9pbWFnZV9ub3BsYWNl"

    class _ImageReplyProvider:
        def __init__(self) -> None:
            self.requests: list[ModelRequest] = []

        def generate(self, request: ModelRequest) -> ModelResponse:
            raise NotImplementedError

        def stream(
            self, request: ModelRequest, *, cancel_event: Event | None = None
        ) -> Iterator[ModelStreamEvent]:
            self.requests.append(request)
            if len(self.requests) == 1:
                yield ResponseCompletedEvent(
                    response=ModelResponse(
                        content=(
                            TextBlock(text="已生成示意图"),
                            ImageBlock(
                                mime_type="image/png",
                                data_base64=secret_b64,
                                placeholder="[户型示意图]",
                            ),
                            ImageBlock(
                                mime_type="image/jpeg",
                                data_base64=secret_b64_no_placeholder,
                                placeholder=None,
                            ),
                        ),
                        stop_reason="stop",
                        usage=TokenUsage(
                            input_tokens=15, output_tokens=10, total_tokens=25
                        ),
                    )
                )
            else:
                yield ResponseCompletedEvent(
                    response=ModelResponse(
                        content=(TextBlock(text="第二轮完成"),),
                        stop_reason="stop",
                        usage=TokenUsage(
                            input_tokens=20, output_tokens=5, total_tokens=25
                        ),
                    )
                )

    bus = SessionEventBus(max_buffer_size=32)
    provider = _ImageReplyProvider()
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=provider,
        event_bus=bus,
        boot_id="boot_assistant_img",
    )
    try:
        sess = kernel.create_session("scope_aimg", title="助手图片脱敏")
        kernel.submit_message(
            "scope_aimg",
            sess.id,
            client_request_id="req_aimg_1",
            history_generation=0,
            text="给我看示意图",
        )
        _wait_until(
            lambda: kernel.get_session_view("scope_aimg", sess.id).active_task is None
        )

        # 1. Persistence layer: raw DB bytes and content_json must contain zero base64.
        raw_bytes = db_path.read_bytes()
        assert secret_b64.encode() not in raw_bytes
        assert secret_b64_no_placeholder.encode() not in raw_bytes
        assert b"data_base64" not in raw_bytes

        with closing(sqlite3.connect(db_path)) as conn:
            row = conn.execute(
                "SELECT content_json FROM messages WHERE session_id = ? AND role = 'assistant'",
                (sess.id,),
            ).fetchone()
        assert row is not None
        persisted = json.loads(row[0])
        assert persisted == [
            {"type": "text", "text": "已生成示意图"},
            {
                "type": "image",
                "mime_type": "image/png",
                "placeholder": "[户型示意图]",
            },
            {
                "type": "image",
                "mime_type": "image/jpeg",
                "placeholder": "[附带图片]",
            },
        ]

        # 2. Event bus / SSE replay must contain zero base64.
        async def read_replay():
            replay, sub = bus.subscribe(
                sess.id, buffer_instance_id=bus.buffer_instance_id, after_seq=0
            )
            bus.unsubscribe(sess.id, sub)
            return replay

        replay_json = json.dumps(
            [ev.model_dump(mode="json") for ev in asyncio.run(read_replay())],
            ensure_ascii=False,
        )
        assert secret_b64 not in replay_json
        assert secret_b64_no_placeholder not in replay_json
        assert "data_base64" not in replay_json

        # 3. Public SessionView must only expose placeholder + mime_type.
        view_json = kernel.get_session_view("scope_aimg", sess.id).model_dump_json()
        assert secret_b64 not in view_json
        assert secret_b64_no_placeholder not in view_json
        assert "data_base64" not in view_json
        assert "[户型示意图]" in view_json
        assert "[附带图片]" in view_json

        # 4. Subsequent request must NOT carry base64 and must degrade images to placeholder text.
        kernel.submit_message(
            "scope_aimg",
            sess.id,
            client_request_id="req_aimg_2",
            history_generation=0,
            text="继续说明",
        )
        _wait_until(
            lambda: kernel.get_session_view("scope_aimg", sess.id).active_task is None
        )
        second_req_json = provider.requests[1].model_dump_json()
        assert secret_b64 not in second_req_json
        assert secret_b64_no_placeholder not in second_req_json
        assert "data_base64" not in second_req_json
        assert "[户型示意图]" in second_req_json
        assert "[附带图片]" in second_req_json
    finally:
        kernel.shutdown()


def test_event_bus_concurrent_publish_preserves_seq_order():
    async def scenario() -> None:
        bus = SessionEventBus(max_buffer_size=512, max_subscriber_queue_size=512)
        _, sub = bus.subscribe("s_order")
        loop = asyncio.get_running_loop()
        real_call_soon = loop.call_soon_threadsafe
        t1_in_schedule = Event()
        t2_scheduled = Event()

        def proxied_call_soon(callback, *args, **kwargs):
            event = args[1] if len(args) >= 2 else None
            seq = getattr(event, "seq", None)
            if seq == 1:
                t1_in_schedule.set()
                t2_scheduled.wait(timeout=0.3)
            elif seq == 2:
                t2_scheduled.set()
            return real_call_soon(callback, *args, **kwargs)

        loop.call_soon_threadsafe = proxied_call_soon  # type: ignore[method-assign]
        try:
            t1 = Thread(
                target=bus.publish,
                args=("s_order", 0, "message.delta", {"n": 1}),
            )
            t2 = Thread(
                target=bus.publish,
                args=("s_order", 0, "message.delta", {"n": 2}),
            )
            t1.start()
            assert t1_in_schedule.wait(timeout=1.0)
            t2.start()
            t1.join(timeout=2.0)
            t2.join(timeout=2.0)
            await asyncio.sleep(0)
            delivered = [sub.queue.get_nowait().seq for _ in range(2)]
            assert delivered == [1, 2]
        finally:
            loop.call_soon_threadsafe = real_call_soon  # type: ignore[method-assign]
            bus.unsubscribe("s_order", sub)

        # Stress test: 8 concurrent publishers x 25 events = 200 strictly ordered deliveries.
        _, stress_sub = bus.subscribe("s_stress")
        try:

            def publish_batch(worker: int) -> None:
                for idx in range(25):
                    bus.publish(
                        "s_stress",
                        0,
                        "message.delta",
                        {"worker": worker, "idx": idx},
                    )

            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(publish_batch, range(8)))
            await asyncio.sleep(0)
            seqs = [stress_sub.queue.get_nowait().seq for _ in range(200)]
            assert seqs == list(range(1, 201))
        finally:
            bus.unsubscribe("s_stress", stress_sub)

    asyncio.run(scenario())


def test_case_sensitive_request_and_session_ids(tmp_path):
    settings = _sqlite_settings(tmp_path / "kernel-case.db")
    initialize_kernel_database(settings)

    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(chunks=("第一次回复",)),
            ScriptedStep(chunks=("第二次回复",)),
            ScriptedStep(chunks=("第三次回复",)),
        ]
    )
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=model,
        event_bus=SessionEventBus(),
        boot_id="boot_case",
    )
    scope_id = "scope_case"
    try:
        sess = kernel.create_session(scope_id, title="大小写敏感性测试")
        wrong_case_sid = sess.id.upper()
        assert wrong_case_sid != sess.id

        r1 = kernel.submit_message(
            scope_id,
            sess.id,
            client_request_id="Req_Case_Alpha",
            history_generation=0,
            text="同一内容",
        )
        _wait_until(
            lambda: kernel.get_session_view(scope_id, sess.id).active_task is None
        )

        r2 = kernel.submit_message(
            scope_id,
            sess.id,
            client_request_id="req_case_alpha",
            history_generation=0,
            text="同一内容",
        )
        _wait_until(
            lambda: kernel.get_session_view(scope_id, sess.id).active_task is None
        )
        assert not r2.deduplicated
        assert r2.task.id != r1.task.id
        assert r2.task.client_request_id == "req_case_alpha"

        r3 = kernel.submit_message(
            scope_id,
            sess.id,
            client_request_id="REQ_CASE_ALPHA",
            history_generation=0,
            text="不同内容",
        )
        _wait_until(
            lambda: kernel.get_session_view(scope_id, sess.id).active_task is None
        )
        assert not r3.deduplicated
        assert r3.task.id not in {r1.task.id, r2.task.id}
        assert model.call_count == 3
        assert len(kernel.get_session_view(scope_id, sess.id).messages) == 6

        for op in (
            lambda: kernel.get_session_view(scope_id, wrong_case_sid),
            lambda: storage.ensure_session_writable(settings, scope_id, wrong_case_sid),
            lambda: kernel.submit_message(
                scope_id,
                wrong_case_sid,
                client_request_id="req_wrong_sess",
                history_generation=0,
                text="不应写入",
            ),
            lambda: kernel.rename_session(scope_id, wrong_case_sid, "不应改名"),
            lambda: kernel.archive_session(scope_id, wrong_case_sid),
        ):
            with pytest.raises(KernelCommandError) as err:
                op()
            assert (err.value.status, err.value.code) == (404, "session_not_found")
    finally:
        kernel.shutdown()


def test_kernel_batch_12_parallel_refill_ordering_and_no_batch_13(tmp_path):
    settings = _sqlite_settings(tmp_path / "kernel-batch12.db")
    initialize_kernel_database(settings)

    call_0_started = Event()
    release_call_0 = Event()
    call_4_started_while_0_blocked = Event()
    first_wave = Barrier(4)
    completed_calls = {f"b12_c{idx}": Event() for idx in range(1, 8)}

    class ProgressBus(SessionEventBus):
        def publish(self, session_id, history_generation, event_type, payload):
            event = super().publish(session_id, history_generation, event_type, payload)
            if (
                event_type == "tool.progress"
                and payload.get("status") == "completed"
                and (signal := completed_calls.get(str(payload.get("tool_call_id"))))
            ):
                signal.set()
            return event

    from threading import Lock

    concurrency_lock = Lock()
    active_count = 0
    peak_concurrency = 0
    executed_indices: list[int] = []
    executed_arguments: list[object] = []
    call_0_done = Event()

    def make_reader(idx: int):
        def handler(args: dict[str, object]) -> ToolExecutionResult:
            nonlocal active_count, peak_concurrency
            with concurrency_lock:
                active_count += 1
                peak_concurrency = max(peak_concurrency, active_count)
                executed_indices.append(idx)
                executed_arguments.append(args.get("n"))
            try:
                if args.get("n") in (100, 101, 102, 103):
                    first_wave.wait(timeout=10.0)
                if idx == 0:
                    call_0_started.set()
                    assert release_call_0.wait(timeout=20.0), (
                        "call_0 was never released"
                    )
                elif idx == 4 and not call_0_done.is_set():
                    call_4_started_while_0_blocked.set()
                return ToolExecutionResult(
                    model_content=f"model_res_{idx}",
                    details={"ui_badge": f"badge_{idx}", "slot": idx},
                    structured={"host_secret": f"HOST_ONLY_{idx}"},
                )
            finally:
                if idx == 0:
                    call_0_done.set()
                with concurrency_lock:
                    active_count -= 1

        return handler

    registry = ToolRegistry()
    for idx in range(8):
        registry.register(
            ToolSpec(
                name=f"read_item_{idx}",
                description=f"只读工具 {idx}",
                input_schema={
                    "type": "object",
                    "properties": {"n": {"type": "integer"}},
                },
                read_only=True,
                handler=make_reader(idx),
            )
        )

    steps: list[ScriptedStep] = []
    for step_idx in range(1, 12):
        steps.append(
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(
                        id=f"step_{step_idx}_c0",
                        name="read_item_1",
                        arguments={"n": step_idx},
                    ),
                ),
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
            )
        )
    batch_12_calls = tuple(
        ToolCallBlock(
            id=f"b12_c{idx}", name=f"read_item_{idx}", arguments={"n": 100 + idx}
        )
        for idx in range(8)
    )
    steps.append(
        ScriptedStep(
            tool_calls=batch_12_calls,
            stop_reason="tool_use",
            usage=TokenUsage(input_tokens=20, output_tokens=10, total_tokens=30),
        )
    )
    # Step 13 attempt: tools MUST be disabled, and rogue tool_call MUST NOT execute!
    steps.append(
        ScriptedStep(
            chunks=("已完成前12批查询并汇总。",),
            tool_calls=(
                ToolCallBlock(
                    id="rogue_b13_c0", name="read_item_1", arguments={"n": 999}
                ),
            ),
            stop_reason="tool_use",
            usage=TokenUsage(input_tokens=30, output_tokens=12, total_tokens=42),
        )
    )

    bus = ProgressBus(max_buffer_size=512, max_subscriber_queue_size=512)
    model = ScriptedModelProvider(steps=steps)
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=model,
        event_bus=bus,
        boot_id="boot_b12",
        tool_registry=registry,
        max_read_only_concurrency=4,
    )
    try:
        sess = kernel.create_session("scope_b12", title="第12批并发")
        kernel.submit_message(
            "scope_b12",
            sess.id,
            client_request_id="req_b12",
            history_generation=0,
            text="执行12批查询",
        )
        assert call_0_started.wait(timeout=10.0)
        assert call_4_started_while_0_blocked.wait(timeout=10.0)
        # Release call 0 only after the other results have actually been published.
        for call_id, signal in completed_calls.items():
            assert signal.wait(timeout=10.0), f"{call_id} did not complete"
        release_call_0.set()

        _wait_until(
            lambda: kernel.get_session_view("scope_b12", sess.id).active_task is None,
            timeout=5.0,
        )

        assert 2 <= peak_concurrency <= 4
        assert peak_concurrency == 4
        assert len(executed_indices) == 19
        assert executed_indices.count(0) == 1
        assert 999 not in executed_arguments
        assert sorted(executed_indices) == sorted([1] * 11 + list(range(8)))

        assert len(model.requests) == 13
        summary_req = model.requests[12]
        assert summary_req.tools == ()

        b12_result_ids = [
            block.tool_call_id
            for msg in summary_req.messages
            if msg.role == "tool"
            for block in msg.content
            if isinstance(block, ToolResultBlock)
            and block.tool_call_id.startswith("b12_")
        ]
        assert b12_result_ids == [f"b12_c{idx}" for idx in range(8)]

        summary_json = summary_req.model_dump_json()
        assert "ui_badge" not in summary_json
        assert "HOST_ONLY_" not in summary_json
        assert "model_res_0" in summary_json

        async def read_events():
            replay, sub = bus.subscribe(
                sess.id, buffer_instance_id=bus.buffer_instance_id, after_seq=0
            )
            bus.unsubscribe(sess.id, sub)
            return replay

        events = asyncio.run(read_events())
        b12_progress_done = [
            ev.payload
            for ev in events
            if ev.type == "tool.progress"
            and str(ev.payload.get("tool_call_id", "")).startswith("b12_")
            and ev.payload.get("status") == "completed"
        ]
        assert len(b12_progress_done) == 8
        assert {p["tool_call_id"] for p in b12_progress_done} == {
            f"b12_c{idx}" for idx in range(8)
        }
        assert b12_progress_done[-1]["tool_call_id"] == "b12_c0"
        assert [p["completion_order"] for p in b12_progress_done] == list(range(1, 9))
        assert b12_progress_done[-1]["call_index"] == 0

        view = kernel.get_session_view("scope_b12", sess.id, limit=200)
        view_json = view.model_dump_json()
        assert "HOST_ONLY_" not in view_json
        assert "ui_badge" in view_json
        b12_view_msgs = [
            msg
            for msg in view.messages
            if msg.role == "tool_result"
            and isinstance(msg.content[0], ToolResultBlock)
            and msg.content[0].tool_call_id.startswith("b12_")
        ]
        assert len(b12_view_msgs) == 8
        assert isinstance(b12_view_msgs[-1].content[0], ToolResultBlock)
        assert b12_view_msgs[-1].content[0].tool_call_id == "b12_c0"
        assert b12_view_msgs[-1].details is not None
        assert b12_view_msgs[-1].details["call_index"] == 0
        assert b12_view_msgs[-1].details["completion_order"] == 8

        with (
            db.use_database_settings(settings, reject_v1=True),
            db.connect() as conn,
            conn.cursor() as cursor,
        ):
            cursor.execute(
                "SELECT status, step_count FROM tasks WHERE session_id = %s", (sess.id,)
            )
            assert cursor.fetchone() == {"status": "completed", "step_count": 12}
            cursor.execute(
                "SELECT structured_json FROM messages WHERE session_id = %s AND role = 'tool_result'",
                (sess.id,),
            )
            assert any(
                row["structured_json"] and "HOST_ONLY_0" in row["structured_json"]
                for row in cursor.fetchall()
            )
    finally:
        release_call_0.set()
        first_wave.abort()
        kernel.shutdown()


def test_kernel_stream_abort_truncation_retry_and_context_overflow(tmp_path):
    settings = _sqlite_settings(tmp_path / "kernel-trunc.db")
    initialize_kernel_database(settings)

    executed: list[str] = []
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="ping",
            description="ping",
            input_schema={"type": "object"},
            read_only=True,
            handler=lambda args: (
                executed.append(str(args.get("id")))
                or ToolExecutionResult(model_content=f"pong:{args.get('id')}")
            ),
        )
    )

    from app.agent_core.models import ContextRecoveryOutcome

    recovery_calls: list[tuple[str, int]] = []

    class _RecoveryPolicy:
        def __init__(self, recovered: bool) -> None:
            self._recovered = recovered

        def recover_context_overflow(
            self,
            *,
            scope_id: str,
            session_id: str,
            task_id: str,
            history_generation: int,
            budget,
            reason: str,
            usage,
            attempt: int,
        ) -> ContextRecoveryOutcome:
            recovery_calls.append((reason, attempt))
            return ContextRecoveryOutcome(recovered=self._recovered)

    class _AbortAfterToolCallProvider:
        def generate(self, request: ModelRequest) -> ModelResponse:
            raise NotImplementedError

        def stream(
            self, request: ModelRequest, *, cancel_event: Event | None = None
        ) -> Iterator[ModelStreamEvent]:
            from app.llm import ToolCallEvent

            yield ToolCallEvent(
                call=ToolCallBlock(id="abort_c1", name="ping", arguments={"id": "a1"})
            )
            raise ModelProtocolError("stream_reset", "网络断流")

    kernel_abort = AgentKernel(
        db_settings=settings,
        model_provider=_AbortAfterToolCallProvider(),
        event_bus=SessionEventBus(),
        boot_id="boot_abort",
        tool_registry=registry,
    )
    try:
        s1 = kernel_abort.create_session("scope_t", title="断流")
        r1 = kernel_abort.submit_message(
            "scope_t",
            s1.id,
            client_request_id="r_abort",
            history_generation=0,
            text="测断流",
        )
        _wait_until(
            lambda: kernel_abort.get_session_view("scope_t", s1.id).active_task is None
        )
        assert executed == []
        with (
            db.use_database_settings(settings, reject_v1=True),
            db.connect() as conn,
            conn.cursor() as cursor,
        ):
            cursor.execute(
                "SELECT status, error_code FROM tasks WHERE id = %s", (r1.task.id,)
            )
            assert cursor.fetchone() == {
                "status": "failed",
                "error_code": "stream_reset",
            }
    finally:
        kernel_abort.shutdown()

    trunc_model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(id="tr_1", name="ping", arguments={"id": "1"}),
                    ToolCallBlock(id="tr_2", name="ping", arguments={"id": "2"}),
                ),
                stop_reason="length",
            ),
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(id="tr_3", name="ping", arguments={"id": "3"}),
                ),
                stop_reason="length",
            ),
        ]
    )
    kernel_trunc = AgentKernel(
        db_settings=settings,
        model_provider=trunc_model,
        event_bus=SessionEventBus(),
        boot_id="boot_trunc",
        tool_registry=registry,
    )
    try:
        s2 = kernel_trunc.create_session("scope_t", title="普通截断")
        r2 = kernel_trunc.submit_message(
            "scope_t",
            s2.id,
            client_request_id="r_trunc",
            history_generation=0,
            text="测截断",
        )
        _wait_until(
            lambda: kernel_trunc.get_session_view("scope_t", s2.id).active_task is None
        )
        assert executed == []
        assert trunc_model.call_count == 2
        assert "缩小" in trunc_model.requests[1].model_dump_json()
        with (
            db.use_database_settings(settings, reject_v1=True),
            db.connect() as conn,
            conn.cursor() as cursor,
        ):
            cursor.execute(
                "SELECT status, error_code FROM tasks WHERE id = %s", (r2.task.id,)
            )
            assert cursor.fetchone() == {
                "status": "failed",
                "error_code": "output_truncated",
            }
    finally:
        kernel_trunc.shutdown()

    trunc_ok_model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(id="tok_1", name="ping", arguments={"id": "bad"}),
                ),
                stop_reason="length",
            ),
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(id="tok_2", name="ping", arguments={"id": "good"}),
                ),
                stop_reason="tool_use",
            ),
            ScriptedStep(chunks=("缩小重试成功",), stop_reason="stop"),
        ]
    )
    kernel_trunc_ok = AgentKernel(
        db_settings=settings,
        model_provider=trunc_ok_model,
        event_bus=SessionEventBus(),
        boot_id="boot_trunc_ok",
        tool_registry=registry,
    )
    try:
        s3 = kernel_trunc_ok.create_session("scope_t", title="截断恢复")
        kernel_trunc_ok.submit_message(
            "scope_t",
            s3.id,
            client_request_id="r_trunc_ok",
            history_generation=0,
            text="测截断恢复",
        )
        _wait_until(
            lambda: (
                kernel_trunc_ok.get_session_view("scope_t", s3.id).active_task is None
            )
        )
        assert executed == ["good"]
        assert kernel_trunc_ok.get_session_view("scope_t", s3.id).messages[
            -1
        ].content == [TextBlock(text="缩小重试成功")]
    finally:
        kernel_trunc_ok.shutdown()

    overflow_model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                error=ModelProtocolError(
                    "context_window_exceeded", "上下文超过窗口上限"
                )
            ),
            ScriptedStep(chunks=("压缩后恢复",), stop_reason="stop"),
        ]
    )
    kernel_overflow = AgentKernel(
        db_settings=settings,
        model_provider=overflow_model,
        event_bus=SessionEventBus(),
        boot_id="boot_overflow",
        tool_registry=registry,
        context_recovery_policy=_RecoveryPolicy(recovered=True),
    )
    try:
        s4 = kernel_overflow.create_session("scope_t", title="超窗恢复")
        kernel_overflow.submit_message(
            "scope_t",
            s4.id,
            client_request_id="r_ovf",
            history_generation=0,
            text="测超窗",
        )
        _wait_until(
            lambda: (
                kernel_overflow.get_session_view("scope_t", s4.id).active_task is None
            )
        )
        assert recovery_calls == [("context_window_exceeded", 1)]
        assert overflow_model.call_count == 2
        assert kernel_overflow.get_session_view("scope_t", s4.id).messages[
            -1
        ].content == [TextBlock(text="压缩后恢复")]
    finally:
        kernel_overflow.shutdown()

    overflow_twice = ScriptedModelProvider(
        steps=[
            ScriptedStep(error=ModelProtocolError("context_window_exceeded", "超窗1")),
            ScriptedStep(error=ModelProtocolError("context_window_exceeded", "超窗2")),
        ]
    )
    recovery_calls.clear()
    kernel_ovf2 = AgentKernel(
        db_settings=settings,
        model_provider=overflow_twice,
        event_bus=SessionEventBus(),
        boot_id="boot_overflow2",
        tool_registry=registry,
        context_recovery_policy=_RecoveryPolicy(recovered=True),
    )
    try:
        s4b = kernel_ovf2.create_session("scope_t", title="二次超窗")
        r4b = kernel_ovf2.submit_message(
            "scope_t",
            s4b.id,
            client_request_id="r_ovf2",
            history_generation=0,
            text="测二次超窗",
        )
        _wait_until(
            lambda: kernel_ovf2.get_session_view("scope_t", s4b.id).active_task is None
        )
        assert recovery_calls == [("context_window_exceeded", 1)]
        assert overflow_twice.call_count == 2
        with (
            db.use_database_settings(settings, reject_v1=True),
            db.connect() as conn,
            conn.cursor() as cursor,
        ):
            cursor.execute(
                "SELECT status, error_code FROM tasks WHERE id = %s", (r4b.task.id,)
            )
            assert cursor.fetchone() == {
                "status": "failed",
                "error_code": "context_budget_exceeded",
            }
    finally:
        kernel_ovf2.shutdown()

    overflow_no_policy = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                error=ModelProtocolError("context_window_exceeded", "明确超窗")
            )
        ]
    )
    kernel_no_rec = AgentKernel(
        db_settings=settings,
        model_provider=overflow_no_policy,
        event_bus=SessionEventBus(),
        boot_id="boot_no_rec",
        tool_registry=registry,
    )
    try:
        s5 = kernel_no_rec.create_session("scope_t", title="无恢复超窗")
        r5 = kernel_no_rec.submit_message(
            "scope_t",
            s5.id,
            client_request_id="r_no_rec",
            history_generation=0,
            text="无恢复",
        )
        _wait_until(
            lambda: kernel_no_rec.get_session_view("scope_t", s5.id).active_task is None
        )
        assert overflow_no_policy.call_count == 1
        with (
            db.use_database_settings(settings, reject_v1=True),
            db.connect() as conn,
            conn.cursor() as cursor,
        ):
            cursor.execute(
                "SELECT status, error_code FROM tasks WHERE id = %s", (r5.task.id,)
            )
            assert cursor.fetchone() == {
                "status": "failed",
                "error_code": "context_window_exceeded",
            }
    finally:
        kernel_no_rec.shutdown()


def test_kernel_zero_output_length_and_write_tool_boundary(tmp_path):
    settings = _sqlite_settings(tmp_path / "kernel-boundary.db")
    initialize_kernel_database(settings)

    from app.agent_core.models import ContextRecoveryOutcome

    recovery_reasons: list[str] = []

    class _SuspectedPolicy:
        def recover_context_overflow(self, **kwargs) -> ContextRecoveryOutcome:
            recovery_reasons.append(str(kwargs["reason"]))
            return ContextRecoveryOutcome(recovered=False, message="无法继续压缩")

    near_window_model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                chunks=(),
                stop_reason="length",
                usage=TokenUsage(
                    input_tokens=120_000, output_tokens=0, total_tokens=120_000
                ),
            )
        ]
    )
    k1 = AgentKernel(
        db_settings=settings,
        model_provider=near_window_model,
        event_bus=SessionEventBus(),
        boot_id="boot_zero_near",
        context_recovery_policy=_SuspectedPolicy(),
    )
    try:
        s1 = k1.create_session("scope_b", title="零输出疑似超窗")
        r1 = k1.submit_message(
            "scope_b", s1.id, client_request_id="r_zn", history_generation=0, text="hi"
        )
        _wait_until(lambda: k1.get_session_view("scope_b", s1.id).active_task is None)
        assert recovery_reasons == ["suspected_context_overflow"]
        with (
            db.use_database_settings(settings, reject_v1=True),
            db.connect() as conn,
            conn.cursor() as cursor,
        ):
            cursor.execute(
                "SELECT status, error_code FROM tasks WHERE id = %s", (r1.task.id,)
            )
            assert cursor.fetchone() == {
                "status": "failed",
                "error_code": "context_budget_exceeded",
            }
    finally:
        k1.shutdown()

    no_usage_model = ScriptedModelProvider(
        steps=[ScriptedStep(chunks=(), stop_reason="length", usage=None)]
    )
    k2 = AgentKernel(
        db_settings=settings,
        model_provider=no_usage_model,
        event_bus=SessionEventBus(),
        boot_id="boot_zero_none",
        context_recovery_policy=_SuspectedPolicy(),
    )
    try:
        s2 = k2.create_session("scope_b", title="缺用量")
        r2 = k2.submit_message(
            "scope_b",
            s2.id,
            client_request_id="r_znone",
            history_generation=0,
            text="hi",
        )
        _wait_until(lambda: k2.get_session_view("scope_b", s2.id).active_task is None)
        assert recovery_reasons == ["suspected_context_overflow"]
        with (
            db.use_database_settings(settings, reject_v1=True),
            db.connect() as conn,
            conn.cursor() as cursor,
        ):
            cursor.execute(
                "SELECT status, error_code FROM tasks WHERE id = %s", (r2.task.id,)
            )
            assert cursor.fetchone() == {
                "status": "failed",
                "error_code": "output_truncated",
            }
    finally:
        k2.shutdown()

    write_called = Event()
    read_calls: list[str] = []
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="safe_read",
            description="读",
            input_schema={"type": "object"},
            read_only=True,
            handler=lambda args: (
                read_calls.append(str(args.get("k")))
                or ToolExecutionResult(model_content=f"read:{args.get('k')}")
            ),
        )
    )
    registry.register(
        ToolSpec(
            name="write_note",
            description="写笔记",
            input_schema={"type": "object"},
            read_only=False,
            handler=lambda _args: (
                write_called.set() or ToolExecutionResult(model_content="written")
            ),
        )
    )
    write_model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(id="m_1", name="safe_read", arguments={"k": "a"}),
                    ToolCallBlock(id="m_2", name="write_note", arguments={"text": "x"}),
                    ToolCallBlock(id="m_3", name="safe_read", arguments={"k": "b"}),
                ),
                stop_reason="tool_use",
            ),
            ScriptedStep(chunks=("写入需审批，未执行",), stop_reason="stop"),
        ]
    )
    k3 = AgentKernel(
        db_settings=settings,
        model_provider=write_model,
        event_bus=SessionEventBus(),
        boot_id="boot_write_guard",
        tool_registry=registry,
    )
    try:
        s3 = k3.create_session("scope_b", title="写工具拦截")
        k3.submit_message(
            "scope_b",
            s3.id,
            client_request_id="r_write",
            history_generation=0,
            text="记下来",
        )
        _wait_until(lambda: k3.get_session_view("scope_b", s3.id).active_task is None)
        assert not write_called.is_set()
        assert read_calls == ["a", "b"]
        tool_results = [
            b
            for m in write_model.requests[1].messages
            if m.role == "tool"
            for b in m.content
            if isinstance(b, ToolResultBlock)
        ]
        assert [b.tool_call_id for b in tool_results] == ["m_1", "m_2", "m_3"]
        assert tool_results[1].is_error is True
        assert "approval_required" in tool_results[1].content
    finally:
        k3.shutdown()


def test_kernel_rejects_invalid_and_inconsistent_tool_calls_without_execution(tmp_path):
    from app.llm import TextDeltaEvent, ToolCallEvent

    settings = _sqlite_settings(tmp_path / "kernel-invalid-calls.db")
    initialize_kernel_database(settings)

    executed: list[str] = []
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="ping",
            description="ping",
            input_schema={"type": "object"},
            read_only=True,
            handler=lambda args: (
                executed.append(str(args.get("id")))
                or ToolExecutionResult(model_content=f"pong:{args.get('id')}")
            ),
        )
    )

    c1 = ToolCallBlock(id="c1", name="ping", arguments={"id": "1"})
    c2 = ToolCallBlock(id="c2", name="ping", arguments={"id": "2"})
    c1_dup = ToolCallBlock(id="c1", name="ping", arguments={"id": "dup"})
    c1_alt = ToolCallBlock(id="c1", name="ping", arguments={"id": "changed"})
    c_empty_id = ToolCallBlock(id="", name="ping", arguments={"id": "empty"})
    c_space_id = ToolCallBlock(id="   ", name="ping", arguments={"id": "space"})
    c_pad_id = ToolCallBlock(id=" c1 ", name="ping", arguments={"id": "pad"})
    c_empty_name = ToolCallBlock(id="c_noname", name="", arguments={"id": "noname"})

    class _RawStreamProvider:
        def __init__(self, events: list[ModelStreamEvent]) -> None:
            self._events = events

        def generate(self, request: ModelRequest) -> ModelResponse:
            raise NotImplementedError

        def stream(
            self, request: ModelRequest, *, cancel_event: Event | None = None
        ) -> Iterator[ModelStreamEvent]:
            yield from self._events

    cases: list[tuple[str, list[ModelStreamEvent], str, str]] = [
        (
            "duplicate_id",
            [
                ToolCallEvent(call=c1),
                ToolCallEvent(call=c1_dup),
                ResponseCompletedEvent(
                    response=ModelResponse(content=(c1, c1_dup), stop_reason="tool_use")
                ),
            ],
            "failed",
            "duplicate_tool_call_id",
        ),
        (
            "empty_id_half_batch",
            [
                ToolCallEvent(call=c1),
                ToolCallEvent(call=c_empty_id),
                ResponseCompletedEvent(
                    response=ModelResponse(
                        content=(c1, c_empty_id), stop_reason="tool_use"
                    )
                ),
            ],
            "failed",
            "empty_tool_call_id",
        ),
        (
            "whitespace_id",
            [
                ResponseCompletedEvent(
                    response=ModelResponse(
                        content=(c_space_id,), stop_reason="tool_use"
                    )
                ),
            ],
            "failed",
            "empty_tool_call_id",
        ),
        (
            "padded_id",
            [
                ResponseCompletedEvent(
                    response=ModelResponse(content=(c_pad_id,), stop_reason="tool_use")
                ),
            ],
            "failed",
            "invalid_tool_call_id",
        ),
        (
            "empty_name_half_batch",
            [
                ResponseCompletedEvent(
                    response=ModelResponse(
                        content=(c1, c_empty_name), stop_reason="tool_use"
                    )
                ),
            ],
            "failed",
            "invalid_tool_call",
        ),
        (
            "stream_tool_event_on_stop",
            [
                TextDeltaEvent(text="准备回复"),
                ToolCallEvent(call=c1),
                ResponseCompletedEvent(
                    response=ModelResponse(
                        content=(TextBlock(text="准备回复"),), stop_reason="stop"
                    )
                ),
            ],
            "failed",
            "stream_tool_call_mismatch",
        ),
        (
            "final_tool_block_on_stop",
            [
                ToolCallEvent(call=c1),
                ResponseCompletedEvent(
                    response=ModelResponse(content=(c1,), stop_reason="stop")
                ),
            ],
            "failed",
            "invalid_tool_stop_reason",
        ),
        (
            "stream_tool_event_on_error",
            [
                ToolCallEvent(call=c1),
                ResponseCompletedEvent(
                    response=ModelResponse(content=(c1,), stop_reason="error")
                ),
            ],
            "failed",
            "model_error",
        ),
        (
            "stream_tool_event_on_cancelled",
            [
                ToolCallEvent(call=c1),
                ResponseCompletedEvent(
                    response=ModelResponse(content=(c1,), stop_reason="cancelled")
                ),
            ],
            "stopped",
            "cancelled",
        ),
        (
            "stream_tool_event_missing_terminal",
            [
                TextDeltaEvent(text="半截"),
                ToolCallEvent(call=c1),
            ],
            "failed",
            "stream_incomplete",
        ),
        (
            "stream_tool_event_on_length_without_final_call",
            [
                ToolCallEvent(call=c1),
                ResponseCompletedEvent(
                    response=ModelResponse(content=(), stop_reason="length")
                ),
            ],
            "failed",
            "output_truncated",
        ),
        (
            "stream_missing_call_vs_final",
            [
                ToolCallEvent(call=c1),
                ResponseCompletedEvent(
                    response=ModelResponse(content=(c1, c2), stop_reason="tool_use")
                ),
            ],
            "failed",
            "stream_tool_call_mismatch",
        ),
        (
            "stream_duplicate_call_vs_final",
            [
                ToolCallEvent(call=c1),
                ToolCallEvent(call=c1),
                ResponseCompletedEvent(
                    response=ModelResponse(content=(c1,), stop_reason="tool_use")
                ),
            ],
            "failed",
            "stream_tool_call_mismatch",
        ),
        (
            "stream_args_mismatch_vs_final",
            [
                ToolCallEvent(call=c1),
                ResponseCompletedEvent(
                    response=ModelResponse(content=(c1_alt,), stop_reason="tool_use")
                ),
            ],
            "failed",
            "stream_tool_call_mismatch",
        ),
        (
            "duplicate_terminal_event",
            [
                ResponseCompletedEvent(
                    response=ModelResponse(content=(c1,), stop_reason="tool_use")
                ),
                ResponseCompletedEvent(
                    response=ModelResponse(content=(c1,), stop_reason="tool_use")
                ),
            ],
            "failed",
            "stream_incomplete",
        ),
        (
            "trailing_tool_event_after_terminal",
            [
                ResponseCompletedEvent(
                    response=ModelResponse(content=(c1,), stop_reason="tool_use")
                ),
                ToolCallEvent(call=c2),
            ],
            "failed",
            "stream_incomplete",
        ),
    ]

    for name, events, expected_status, expected_code in cases:
        kernel = AgentKernel(
            db_settings=settings,
            model_provider=_RawStreamProvider(events),
            event_bus=SessionEventBus(),
            boot_id=f"boot_{name}",
            tool_registry=registry,
        )
        try:
            sess = kernel.create_session("scope_inv", title=name)
            receipt = kernel.submit_message(
                "scope_inv",
                sess.id,
                client_request_id=f"req_{name}",
                history_generation=0,
                text=name,
            )
            _wait_until(
                lambda s=sess.id, k=kernel: (
                    k.get_session_view("scope_inv", s).active_task is None
                )
            )
            assert executed == [], (
                f"Case {name} unexpectedly executed tools: {executed}"
            )
            with (
                db.use_database_settings(settings, reject_v1=True),
                db.connect() as conn,
                conn.cursor() as cursor,
            ):
                cursor.execute(
                    "SELECT status, error_code FROM tasks WHERE id = %s",
                    (receipt.task.id,),
                )
                assert cursor.fetchone() == {
                    "status": expected_status,
                    "error_code": expected_code,
                }, f"Case {name} mismatch"
                cursor.execute(
                    "SELECT COUNT(*) AS n FROM messages WHERE session_id = %s AND role != 'user'",
                    (sess.id,),
                )
                assert cursor.fetchone()["n"] == 0, f"Case {name} persisted messages"
        finally:
            kernel.shutdown()

    # Valid complete tool_use in final response without ToolCallEvent deltas still executes once.
    class _CompleteOnlyToolProvider:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, request: ModelRequest) -> ModelResponse:
            raise NotImplementedError

        def stream(
            self, request: ModelRequest, *, cancel_event: Event | None = None
        ) -> Iterator[ModelStreamEvent]:
            self.calls += 1
            if self.calls == 1:
                yield ResponseCompletedEvent(
                    response=ModelResponse(content=(c1,), stop_reason="tool_use")
                )
            else:
                yield ResponseCompletedEvent(
                    response=ModelResponse(
                        content=(TextBlock(text="完成"),), stop_reason="stop"
                    )
                )

    kernel_ok = AgentKernel(
        db_settings=settings,
        model_provider=_CompleteOnlyToolProvider(),
        event_bus=SessionEventBus(),
        boot_id="boot_complete_only",
        tool_registry=registry,
    )
    try:
        sess_ok = kernel_ok.create_session("scope_inv", title="complete_only")
        kernel_ok.submit_message(
            "scope_inv",
            sess_ok.id,
            client_request_id="req_complete_only",
            history_generation=0,
            text="跑一次",
        )
        _wait_until(
            lambda: (
                kernel_ok.get_session_view("scope_inv", sess_ok.id).active_task is None
            )
        )
        assert executed == ["1"]
    finally:
        kernel_ok.shutdown()


def test_same_turn_image_and_tool_call_keeps_request_image_without_history_leak(
    tmp_path,
):
    db_path = tmp_path / "kernel-img-tool.db"
    settings = _sqlite_settings(db_path)
    initialize_kernel_database(settings)

    user_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    assistant_b64 = "c2VjcmV0X2Fzc2lzdGFudF9pbWFnZV93aXRoX3Rvb2xfNzg5"

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="echo_tool",
            description="echo",
            input_schema={"type": "object"},
            read_only=True,
            handler=lambda args: ToolExecutionResult(
                model_content=f"echo:{args.get('q')}"
            ),
        )
    )

    class _ImageAndToolProvider:
        def __init__(self) -> None:
            self.requests: list[ModelRequest] = []

        def generate(self, request: ModelRequest) -> ModelResponse:
            raise NotImplementedError

        def stream(
            self, request: ModelRequest, *, cancel_event: Event | None = None
        ) -> Iterator[ModelStreamEvent]:
            self.requests.append(request)
            if len(self.requests) == 1:
                yield ResponseCompletedEvent(
                    response=ModelResponse(
                        content=(
                            TextBlock(text="先查看工具"),
                            ImageBlock(
                                mime_type="image/png",
                                data_base64=assistant_b64,
                                placeholder="[助手示意图]",
                            ),
                            ToolCallBlock(
                                id="img_tc_1",
                                name="echo_tool",
                                arguments={"q": "x"},
                            ),
                        ),
                        stop_reason="tool_use",
                    )
                )
            elif len(self.requests) == 2:
                yield ResponseCompletedEvent(
                    response=ModelResponse(
                        content=(TextBlock(text="已结合原图和工具完成"),),
                        stop_reason="stop",
                    )
                )
            else:
                yield ResponseCompletedEvent(
                    response=ModelResponse(
                        content=(TextBlock(text="第二轮完成"),),
                        stop_reason="stop",
                    )
                )

    bus = SessionEventBus(max_buffer_size=64)
    provider = _ImageAndToolProvider()
    kernel = AgentKernel(
        db_settings=settings,
        model_provider=provider,
        event_bus=bus,
        boot_id="boot_img_tool",
        tool_registry=registry,
    )
    try:
        sess = kernel.create_session("scope_img_tool", title="同轮图片加工具")
        kernel.submit_message(
            "scope_img_tool",
            sess.id,
            client_request_id="req_img_tool_1",
            history_generation=0,
            text="结合图查一下",
            attachments=[
                {
                    "filename": "room.png",
                    "mime_type": "image/png",
                    "data_base64": user_b64,
                }
            ],
        )
        _wait_until(
            lambda: (
                kernel.get_session_view("scope_img_tool", sess.id).active_task is None
            )
        )
        assert len(provider.requests) == 2
        # Step 1 sees current request image.
        assert any(
            isinstance(b, ImageBlock) and b.data_base64 == user_b64
            for b in provider.requests[0].messages[0].content
        )
        # Step 2 (same request after tool call) MUST STILL see current request image,
        # while assistant image from step 1 degrades to placeholder without base64.
        step2_req = provider.requests[1]
        assert any(
            isinstance(b, ImageBlock) and b.data_base64 == user_b64
            for b in step2_req.messages[0].content
        )
        step2_json = step2_req.model_dump_json()
        assert assistant_b64 not in step2_json
        assert "[助手示意图]" in step2_json
        assert any(
            isinstance(b, ToolCallBlock) and b.id == "img_tc_1"
            for b in step2_req.messages[1].content
        )
        assert not any(isinstance(b, ImageBlock) for b in step2_req.messages[1].content)

        # Next user turn must NOT carry either user_b64 or assistant_b64.
        kernel.submit_message(
            "scope_img_tool",
            sess.id,
            client_request_id="req_img_tool_2",
            history_generation=0,
            text="下一轮继续",
        )
        _wait_until(
            lambda: (
                kernel.get_session_view("scope_img_tool", sess.id).active_task is None
            )
        )
        turn2_json = provider.requests[2].model_dump_json()
        assert user_b64 not in turn2_json
        assert assistant_b64 not in turn2_json
        assert "[附带 1 张图片：room.png]" in turn2_json
        assert "[助手示意图]" in turn2_json

        # DB, SSE replay, and SessionView must never contain base64 payloads.
        raw_bytes = db_path.read_bytes()
        assert user_b64.encode() not in raw_bytes
        assert assistant_b64.encode() not in raw_bytes
        assert b"data_base64" not in raw_bytes

        async def read_replay():
            replay, sub = bus.subscribe(
                sess.id, buffer_instance_id=bus.buffer_instance_id, after_seq=0
            )
            bus.unsubscribe(sess.id, sub)
            return replay

        replay_json = json.dumps(
            [ev.model_dump(mode="json") for ev in asyncio.run(read_replay())],
            ensure_ascii=False,
        )
        assert user_b64 not in replay_json
        assert assistant_b64 not in replay_json
        assert "data_base64" not in replay_json

        view_json = kernel.get_session_view("scope_img_tool", sess.id).model_dump_json()
        assert user_b64 not in view_json
        assert assistant_b64 not in view_json
        assert "data_base64" not in view_json
    finally:
        kernel.shutdown()
