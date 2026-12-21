"""Tests for V2 process crash recovery, single-instance ownership, and approval reconciliation (#70)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep

import anyio
import httpx
import pymysql
import pytest
from fastapi.testclient import TestClient

from app import db
from app.agent_core import (
    AgentKernel,
    SessionEventBus,
    ToolExecutionResult,
    ToolRegistry,
    ToolSpec,
    WritePolicy,
    storage,
)
from app.agent_core.recovery import RecoveryReport, reconcile_interrupted_state
from app.llm import (
    ModelResponse,
    ResponseCompletedEvent,
    TextBlock,
    TextDeltaEvent,
    ToolCallBlock,
)
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.db_init import initialize_v2_database
from app.rental_agent.instance_recovery import (
    InstanceLease,
    InstanceLockError,
    acquire_instance_lease,
    reconcile_v2_recovery,
    sqlite_instance_lock_path,
)
from app.rental_agent.vectors import V2VectorSettings
from app.v2_main import create_v2_app
from tests.support.scripted_model import ScriptedModelProvider, ScriptedStep
from tests.test_v2_sessions import _run_loopback_server

BACKEND_DIR = Path(__file__).resolve().parents[1]


def _make_settings(
    tmp_path: Path, name: str = "recovery.db"
) -> tuple[V2DatabaseSettings, V2VectorSettings]:
    return (
        V2DatabaseSettings(_env_file=None, sqlite_path=str(tmp_path / name)),
        V2VectorSettings(_env_file=None, chroma_path=str(tmp_path / f"chroma_{name}")),
    )


def _init_note_db(db_path: Path) -> db.DatabaseSettings:
    settings = db.DatabaseSettings(
        _env_file=None, backend="sqlite", sqlite_path=str(db_path)
    )
    storage.initialize_kernel_database(settings)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            "CREATE TABLE notes (id INTEGER PRIMARY KEY AUTOINCREMENT, body TEXT NOT NULL)"
        )
        conn.commit()
    return settings


def _make_note_kernel(
    db_settings: db.DatabaseSettings,
    *,
    model: ScriptedModelProvider,
    boot_id: str,
    dispatcher=lambda fn: fn(),
    writer=None,
    read_fn=None,
) -> AgentKernel:
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="read_note",
            description="read",
            input_schema={"type": "object"},
            read_only=True,
            handler=read_fn
            or (
                lambda args: ToolExecutionResult(
                    f"read:{args.get('key', '')}", details={"status": "completed"}
                )
            ),
        )
    )
    registry.register(
        ToolSpec(
            name="write_note",
            description="write",
            input_schema={"type": "object"},
            read_only=False,
            handler=lambda _args: (_ for _ in ()).throw(
                AssertionError("must not invoke write handler directly")
            ),
        )
    )

    def prepare(_cursor, _scope, _name, args):
        return {
            "title": f"写入笔记 {args['text']}",
            "summary": f"保存 {args['text']}",
            "arguments": args,
            "preview": {"before": None, "after": {"content": args["text"]}},
            "preconditions": {"expected": True},
        }

    def default_apply(cursor, _scope, _name, args, _facts):
        cursor.execute("INSERT INTO notes (body) VALUES (%s)", (args["text"],))
        return ToolExecutionResult(
            f"saved:{args['text']}",
            details={"saved": args["text"], "status": "completed"},
            structured={"saved": args["text"]},
        )

    return AgentKernel(
        db_settings=db_settings,
        model_provider=model,
        event_bus=SessionEventBus(),
        boot_id=boot_id,
        tool_registry=registry,
        write_policy=WritePolicy(prepare, writer or default_apply),
        dispatcher=dispatcher,
    )


def _submit(kernel: AgentKernel, sid: str, req_id: str, text: str) -> str:
    resp = kernel.submit_message(
        "scope",
        sid,
        client_request_id=req_id,
        history_generation=0,
        text=text,
    )
    return resp.task.id


def _decide(kernel: AgentKernel, card, req_id: str, decision: str = "approve"):
    return kernel.decide_approval(
        "scope",
        card.session_id,
        task_id=card.task_id,
        batch_message_id=card.trigger_message_id,
        history_generation=0,
        approval_id=card.id,
        client_request_id=req_id,
        decision=decision,
    )


def _reconcile_raw(db_settings: db.DatabaseSettings, boot_id: str) -> RecoveryReport:
    with (
        db.use_database_settings(db_settings, reject_v1=True),
        db.connect() as conn,
        conn.cursor() as cursor,
    ):
        return reconcile_interrupted_state(conn, cursor, current_boot_id=boot_id)


def _wait_until(predicate, timeout: float = 5.0) -> None:
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        if predicate():
            return
        sleep(0.01)
    raise AssertionError("Timed out waiting for condition")


def test_sqlite_instance_lease_blocks_second_instance_and_releases_on_process_death(
    tmp_path,
):
    v2_db, _ = _make_settings(tmp_path, "single.db")
    lease1 = acquire_instance_lease(v2_db)
    try:
        assert sqlite_instance_lock_path(v2_db.to_database_settings()).is_file()
        with pytest.raises(InstanceLockError) as err:
            acquire_instance_lease(v2_db)
        assert err.value.code == "database_instance_busy"
        assert "single.db" in str(err.value)
    finally:
        lease1.release()
    # Idempotent release
    lease1.release()

    # After release, re-acquisition succeeds.
    lease2 = acquire_instance_lease(v2_db)
    lease2.release()

    # Abrupt child process exit (os._exit) must automatically release OS file lock.
    ready_file = tmp_path / "child_ready.txt"
    child_code = f"""
import sys, time
from pathlib import Path
sys.path.insert(0, {str(BACKEND_DIR)!r})
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.instance_recovery import acquire_instance_lease
settings = V2DatabaseSettings(_env_file=None, sqlite_path={str(tmp_path / "single.db")!r})
lease = acquire_instance_lease(settings)
Path({str(ready_file)!r}).write_text('locked', encoding='utf-8')
time.sleep(30)
"""
    proc = subprocess.Popen([sys.executable, "-c", child_code], cwd=str(BACKEND_DIR))
    try:
        _wait_until(lambda: ready_file.is_file(), timeout=5.0)
        with pytest.raises(InstanceLockError):
            acquire_instance_lease(v2_db)
        proc.kill()
        proc.wait(timeout=5.0)
        # Wait briefly if OS finalizes handle teardown asynchronously.
        deadline = monotonic() + 3.0
        while True:
            try:
                reacquired = acquire_instance_lease(v2_db)
                reacquired.release()
                break
            except InstanceLockError:
                assert monotonic() < deadline
                sleep(0.02)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)


def test_sqlite_v1_rejection_creates_no_lock_file_or_wal(tmp_path):
    v1_path = tmp_path / "legacy.db"
    with closing(sqlite3.connect(v1_path)) as conn:
        conn.execute("CREATE TABLE agent_sessions (id TEXT PRIMARY KEY)")
        conn.commit()
    before = v1_path.read_bytes()
    v2_db = V2DatabaseSettings(_env_file=None, sqlite_path=str(v1_path), auto_init=True)
    vec = V2VectorSettings(_env_file=None, chroma_path=str(tmp_path / "chroma_v2"))

    with pytest.raises(db.LegacyDatabaseError, match="agent_sessions"):
        acquire_instance_lease(v2_db)
    with (
        pytest.raises(db.LegacyDatabaseError, match="agent_sessions"),
        TestClient(create_v2_app(db_settings=v2_db, vector_settings=vec)),
    ):
        pass

    assert v1_path.read_bytes() == before
    assert not Path(f"{v1_path}-wal").exists()
    assert not sqlite_instance_lock_path(v2_db.to_database_settings()).exists()


def test_second_app_instance_cannot_interrupt_active_task(tmp_path):
    v2_db, vec = _make_settings(tmp_path, "active_guard.db")
    started = Event()
    release = Event()
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                chunks=("仍在执行",), started_event=started, wait_event=release
            )
        ]
    )
    app1 = create_v2_app(
        db_settings=v2_db,
        vector_settings=vec,
        model_provider=model,
        boot_id="boot_live_1",
    )
    app2 = create_v2_app(
        db_settings=v2_db,
        vector_settings=vec,
        model_provider=ScriptedModelProvider(),
        boot_id="boot_intruder_2",
    )

    with TestClient(app1) as client1:
        sid = client1.post(
            "/api/workspaces/default/sessions", json={"title": "活跃"}
        ).json()["id"]
        sent = client1.post(
            f"/api/workspaces/default/sessions/{sid}/messages",
            json={
                "client_request_id": "req_live",
                "history_generation": 0,
                "text": "长任务",
            },
        )
        assert sent.status_code == 202
        assert started.wait(timeout=3.0)

        # Second instance fails before reconciliation and does not touch active task.
        with pytest.raises(InstanceLockError), TestClient(app2):
            pass

        view_during = client1.get(f"/api/workspaces/default/sessions/{sid}").json()
        assert view_during["active_task"] is not None
        assert view_during["active_task"]["status"] == "running"

        release.set()
        _wait_until(
            lambda: (
                client1.get(f"/api/workspaces/default/sessions/{sid}").json()[
                    "active_task"
                ]
                is None
            )
        )
        done = client1.get(f"/api/workspaces/default/sessions/{sid}").json()
        assert done["messages"][-1]["content"] == [{"type": "text", "text": "仍在执行"}]

    # After clean shutdown of app1, app2 can start normally.
    with TestClient(app2) as client2:
        assert client2.get("/api/v2/status").status_code == 200


def test_app_lifespan_entry_concurrency_and_exit_order(tmp_path):
    v2_db, vec = _make_settings(tmp_path, "exit_order.db")
    started = Event()
    release = Event()
    events: list[str] = []

    class _NonCancellingProvider:
        def generate(self, request):
            raise NotImplementedError

        def stream(self, request, *, cancel_event=None):
            from app.llm import (
                ModelResponse,
                ResponseCompletedEvent,
                TextBlock,
                TextDeltaEvent,
            )

            started.set()
            # Simulate an active worker that has not yet unwound when shutdown begins.
            assert release.wait(timeout=3.0)
            yield TextDeltaEvent(text="完成")
            yield ResponseCompletedEvent(
                response=ModelResponse(
                    content=(TextBlock(text="完成"),), stop_reason="stop"
                )
            )

    model = _NonCancellingProvider()
    app = create_v2_app(
        db_settings=v2_db,
        vector_settings=vec,
        model_provider=model,
        boot_id="boot_order_1",
    )

    with (
        _run_loopback_server(app) as url,
        httpx.Client(base_url=url, trust_env=False) as client,
    ):
        # Duplicate concurrent lifespan entry on the same app is rejected without releasing ownership.
        async def _reenter():
            async with app.router.lifespan_context(app):
                raise AssertionError("must not enter lifespan twice")

        import asyncio

        with pytest.raises(InstanceLockError):
            asyncio.run(_reenter())

        sid = client.post(
            "/api/workspaces/default/sessions", json={"title": "退出顺序"}
        ).json()["id"]
        assert (
            client.post(
                f"/api/workspaces/default/sessions/{sid}/messages",
                json={
                    "client_request_id": "req_exit",
                    "history_generation": 0,
                    "text": "执行中",
                },
            ).status_code
            == 202
        )
        assert started.wait(timeout=3.0)

        # Verify lease stays held while kernel.shutdown() is still waiting for the active worker.
        def _release_soon():
            sleep(0.15)
            # While worker is still running during shutdown, a second instance MUST remain blocked.
            with pytest.raises(InstanceLockError):
                acquire_instance_lease(v2_db)
            events.append("still_locked_during_worker")
            release.set()

        from threading import Thread

        releaser = Thread(target=_release_soon, daemon=True)
        releaser.start()

    releaser.join(timeout=3.0)
    assert events == ["still_locked_during_worker"]
    # Once server shutdown returns, lock must be released and task must be completed (not interrupted).
    lease = acquire_instance_lease(v2_db)
    lease.release()
    with TestClient(
        create_v2_app(db_settings=v2_db, vector_settings=vec, boot_id="boot_order_2")
    ) as c2:
        view = c2.get(f"/api/workspaces/default/sessions/{sid}").json()
        assert view["active_task"] is None
        assert view["messages"][-1]["content"] == [{"type": "text", "text": "完成"}]
        assert c2.app.state.recovery_report.interrupted_task_ids == ()


def test_crash_before_approve_preserves_pending_card_and_cursor_then_continues(
    tmp_path,
):
    db_path = tmp_path / "before_approve.db"
    settings = _init_note_db(db_path)
    model1 = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(id="w1", name="write_note", arguments={"text": "A"}),
                    ToolCallBlock(id="w2", name="write_note", arguments={"text": "B"}),
                ),
                stop_reason="tool_use",
            ),
        ]
    )
    k1 = _make_note_kernel(settings, model=model1, boot_id="boot_1")
    sid = k1.create_session("scope").id
    task_id = _submit(k1, sid, "r1", "写两条笔记")
    before = k1.get_session_view("scope", sid)
    assert (
        before.active_task is not None
        and before.active_task.status == "waiting_approval"
    )
    assert (
        before.pending_approval is not None
        and before.pending_approval.status == "pending"
    )
    card1 = before.pending_approval
    k1.shutdown()

    # Restart with a model that asserts zero calls during reconciliation.
    model2 = ScriptedModelProvider(
        steps=[ScriptedStep(chunks=("全部写好了",), stop_reason="stop")]
    )
    report = _reconcile_raw(settings, boot_id="boot_2")
    assert report.interrupted_task_ids == ()
    assert report.interrupted_approval_ids == ()
    assert report.preserved_waiting_task_ids == (task_id,)
    assert report.preserved_approval_ids == (card1.id,)
    assert report.backfilled_tool_results == 0
    assert model2.call_count == 0

    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute(
            "SELECT status, boot_id, active_batch_message_id, next_tool_index FROM tasks WHERE id=?",
            (task_id,),
        ).fetchone() == ("waiting_approval", "boot_1", card1.trigger_message_id, 0)
        assert conn.execute(
            "SELECT COUNT(*) FROM messages WHERE task_id=? AND role='tool_result'",
            (task_id,),
        ).fetchone() == (0,)
        assert conn.execute("SELECT COUNT(*) FROM notes").fetchone() == (0,)

    # Continue handling the preserved card, then the second card, without replaying or double writing.
    k2 = _make_note_kernel(settings, model=model2, boot_id="boot_2")
    _decide(k2, card1, "approve_1")
    mid = k2.get_session_view("scope", sid)
    assert mid.active_task is not None and mid.active_task.status == "waiting_approval"
    assert (
        mid.pending_approval is not None and mid.pending_approval.tool_call_id == "w2"
    )
    _decide(k2, mid.pending_approval, "approve_2")
    done = k2.get_session_view("scope", sid)
    assert done.active_task is None
    assert [c.status for c in done.approval_history] == ["completed", "completed"]
    assert done.messages[-1].content[0].text == "全部写好了"
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("SELECT body FROM notes ORDER BY id").fetchall() == [
            ("A",),
            ("B",),
        ]


def test_crash_after_claim_before_write_interrupts_task_and_approval_and_allows_new_chat(
    tmp_path,
):
    db_path = tmp_path / "after_claim.db"
    settings = _init_note_db(db_path)
    model1 = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(id="w1", name="write_note", arguments={"text": "A"}),
                    ToolCallBlock(id="w2", name="write_note", arguments={"text": "B"}),
                ),
                stop_reason="tool_use",
            ),
        ]
    )
    queued_jobs: list = []
    k1 = _make_note_kernel(
        settings, model=model1, boot_id="boot_1", dispatcher=queued_jobs.append
    )
    sid = k1.create_session("scope").id
    _submit(k1, sid, "r1", "写两条")
    # Run initial dispatch synchronously to suspend card1.
    queued_jobs.pop(0)()
    card1 = k1.get_session_view("scope", sid).pending_approval
    assert card1 is not None

    # Claim card1 (pending->executing, waiting_approval->running), then "crash" BEFORE running write!
    claimed = _decide(k1, card1, "claim_1")
    assert claimed.status == "executing"
    queued_jobs.clear()
    k1.shutdown()

    # Pre-seed a stale queued steering item on the old task.
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            """INSERT INTO inbox (session_id, task_id, client_request_id, text, status, created_at)
               VALUES (?, ?, 'steer_old', '先别保存B，改看滨江', 'queued', datetime('now'))""",
            (sid, card1.task_id),
        )
        conn.commit()

    report = _reconcile_raw(settings, boot_id="boot_2")
    assert report.interrupted_task_ids == (card1.task_id,)
    assert report.interrupted_approval_ids == (card1.id,)
    assert report.backfilled_tool_results == 2
    assert report.cancelled_inbox_ids != ()

    # Re-running reconciliation must be completely idempotent (no duplicate tool_result).
    second_report = _reconcile_raw(settings, boot_id="boot_2")
    assert second_report.interrupted_task_ids == ()
    assert second_report.backfilled_tool_results == 0

    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute(
            "SELECT status, active_task_slot, active_batch_message_id, next_tool_index, error_code FROM tasks WHERE id=?",
            (card1.task_id,),
        ).fetchone() == ("interrupted", None, None, 0, "process_interrupted")
        appr_status, appr_res = conn.execute(
            "SELECT status, result_json FROM approvals WHERE id=?", (card1.id,)
        ).fetchone()
        assert appr_status == "interrupted"
        parsed_res = json.loads(appr_res)
        assert parsed_res["needs_workspace_check"] is True
        assert "核对工作区" in parsed_res["message"]
        # Old queued steering cancelled with original text preserved verbatim.
        assert conn.execute(
            "SELECT status, text FROM inbox WHERE task_id=?", (card1.task_id,)
        ).fetchone() == ("cancelled", "先别保存B，改看滨江")
        # Nothing was written and no write was replayed.
        assert conn.execute("SELECT COUNT(*) FROM notes").fetchone() == (0,)
        tool_rows = conn.execute(
            "SELECT content_json, details_json FROM messages WHERE task_id=? AND role='tool_result' ORDER BY id",
            (card1.task_id,),
        ).fetchall()
        assert len(tool_rows) == 2
        assert [json.loads(r[0])[0]["tool_call_id"] for r in tool_rows] == ["w1", "w2"]
        assert all(json.loads(r[1])["status"] == "interrupted" for r in tool_rows)
        assert all(json.loads(r[1])["needs_workspace_check"] is True for r in tool_rows)
        assert "boot_id" not in tool_rows[0][1]

    # New chat works in the same session and receives paired interrupted tool results.
    model2 = ScriptedModelProvider(
        steps=[ScriptedStep(chunks=("已收到新消息",), stop_reason="stop")]
    )
    k2 = _make_note_kernel(settings, model=model2, boot_id="boot_2")
    _submit(k2, sid, "r2", "继续新聊")
    view2 = k2.get_session_view("scope", sid)
    assert view2.active_task is None
    assert view2.messages[-1].content[0].text == "已收到新消息"
    assert model2.call_count == 1
    assert "w1" in str(model2.requests[0].messages)
    assert "w2" in str(model2.requests[0].messages)


def test_crash_after_write_commit_before_broadcast_preserves_unique_success_without_replay(
    tmp_path,
):
    db_path = tmp_path / "after_write.db"
    settings = _init_note_db(db_path)
    write_count = 0

    def counting_apply(cursor, _scope, _name, args, _facts):
        nonlocal write_count
        write_count += 1
        cursor.execute("INSERT INTO notes (body) VALUES (%s)", (args["text"],))
        return ToolExecutionResult(
            f"saved:{args['text']}",
            details={"saved": args["text"], "status": "completed"},
            structured={"saved": args["text"]},
        )

    model1 = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(
                        id="w1", name="write_note", arguments={"text": "ONLY_ONCE"}
                    ),
                    ToolCallBlock(
                        id="w2", name="write_note", arguments={"text": "SECOND"}
                    ),
                ),
                stop_reason="tool_use",
            ),
        ]
    )
    k1 = _make_note_kernel(
        settings, model=model1, boot_id="boot_1", writer=counting_apply
    )
    publish_orig = k1.event_bus.publish

    class _CrashBeforeBroadcast(BaseException):
        pass

    def crash_on_completed(session_id, generation, kind, payload):
        if kind == "approval.updated" and payload["approval"]["status"] == "completed":
            raise _CrashBeforeBroadcast(
                "simulated crash right after commit before broadcast"
            )
        return publish_orig(session_id, generation, kind, payload)

    k1.event_bus.publish = crash_on_completed  # type: ignore[method-assign]
    sid = k1.create_session("scope").id
    _submit(k1, sid, "r1", "保存")
    card1 = k1.get_session_view("scope", sid).pending_approval
    assert card1 is not None
    # Approve executes write_note w1 in worker; publishing completion raises BaseException (simulating crash before broadcast & before suspending w2).
    with pytest.raises(_CrashBeforeBroadcast):
        _decide(k1, card1, "approve_w1")
    k1.shutdown()
    assert write_count == 1

    # Reconcile under boot_2: w1 must stay completed & untouched, only missing w2 gets interrupted result.
    model2 = ScriptedModelProvider()
    report = _reconcile_raw(settings, boot_id="boot_2")
    assert report.interrupted_task_ids == (card1.task_id,)
    assert report.interrupted_approval_ids == ()
    assert report.backfilled_tool_results == 1
    assert model2.call_count == 0
    assert write_count == 1

    # Restarting a third time (boot_3) must remain strictly idempotent.
    report3 = _reconcile_raw(settings, boot_id="boot_3")
    assert not report3.changed
    assert write_count == 1

    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("SELECT body FROM notes").fetchall() == [("ONLY_ONCE",)]
        assert conn.execute(
            "SELECT status FROM approvals WHERE id=?", (card1.id,)
        ).fetchone() == ("completed",)
        rows = conn.execute(
            "SELECT content_json, details_json FROM messages WHERE task_id=? AND role='tool_result' ORDER BY id",
            (card1.task_id,),
        ).fetchall()
        assert len(rows) == 2
        assert json.loads(rows[0][0])[0]["tool_call_id"] == "w1"
        assert json.loads(rows[0][1])["status"] == "completed"
        assert json.loads(rows[1][0])[0]["tool_call_id"] == "w2"
        assert json.loads(rows[1][1])["status"] == "interrupted"


def test_real_sqlite_trigger_fault_rolls_back_recovery_atomically(tmp_path):
    db_path = tmp_path / "rollback.db"
    settings = _init_note_db(db_path)
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(id="w1", name="write_note", arguments={"text": "X"}),
                ),
                stop_reason="tool_use",
            )
        ]
    )
    queued: list = []
    k1 = _make_note_kernel(
        settings, model=model, boot_id="boot_1", dispatcher=queued.append
    )
    sid = k1.create_session("scope").id
    _submit(k1, sid, "r1", "写")
    queued.pop(0)()
    card = k1.get_session_view("scope", sid).pending_approval
    assert card is not None
    _decide(k1, card, "c1")
    queued.clear()
    k1.shutdown()

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            """INSERT INTO inbox (session_id, task_id, client_request_id, text, status, created_at)
               VALUES (?, ?, 's1', '引导原文', 'queued', datetime('now'))""",
            (sid, card.task_id),
        )
        conn.execute(
            """CREATE TRIGGER fail_recovery_msg BEFORE INSERT ON messages
               WHEN NEW.kind = 'tool_result'
               BEGIN SELECT RAISE(ABORT, 'injected recovery failure'); END"""
        )
        conn.commit()

    with pytest.raises(sqlite3.IntegrityError, match="injected recovery failure"):
        _reconcile_raw(settings, boot_id="boot_2")

    # Everything must be rolled back together: task still running, approval still executing, inbox still queued, 0 tool_results.
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute(
            "SELECT status FROM tasks WHERE id=?", (card.task_id,)
        ).fetchone() == ("running",)
        assert conn.execute(
            "SELECT status FROM approvals WHERE id=?", (card.id,)
        ).fetchone() == ("executing",)
        assert conn.execute(
            "SELECT status FROM inbox WHERE task_id=?", (card.task_id,)
        ).fetchone() == ("queued",)
        assert conn.execute(
            "SELECT COUNT(*) FROM messages WHERE kind='tool_result'"
        ).fetchone() == (0,)
        conn.execute("DROP TRIGGER fail_recovery_msg")
        conn.commit()

    # Retrying recovery succeeds completely.
    report = _reconcile_raw(settings, boot_id="boot_2")
    assert report.interrupted_task_ids == (card.task_id,)
    assert report.interrupted_approval_ids == (card.id,)
    assert report.backfilled_tool_results == 1


def test_real_subprocess_crash_recovery_via_v2_app_without_model_call(tmp_path):
    v2_db, vec = _make_settings(tmp_path, "subproc_crash.db")
    initialize_v2_database(v2_db)
    db_path = tmp_path / "subproc_crash.db"

    # Spawn a real child process running create_v2_app that crashes via os._exit(42)
    # right after committing a running task and a stale queued steering item.
    child_code = f"""
import os, sys, sqlite3
from contextlib import closing
sys.path.insert(0, {str(BACKEND_DIR)!r})
from fastapi.testclient import TestClient
from app.agent_core import storage
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.vectors import V2VectorSettings
from app.v2_main import create_v2_app

v2_db = V2DatabaseSettings(_env_file=None, sqlite_path={str(db_path)!r})
vec = V2VectorSettings(_env_file=None, chroma_path={str(tmp_path / "chroma_sub")!r})
app = create_v2_app(db_settings=v2_db, vector_settings=vec, boot_id='boot_crashed_child')
with TestClient(app) as client:
    sid = client.post('/api/workspaces/default/sessions', json={{'title': '崩溃现场'}}).json()['id']
    res = storage.submit_user_message(
        v2_db.to_database_settings(),
        scope_id='default',
        session_id=sid,
        client_request_id='req_crash',
        history_generation=0,
        text='改预算到4000',
        attachments=(),
        request_hash='hash1',
        boot_id='boot_crashed_child',
    )
    with closing(sqlite3.connect({str(db_path)!r})) as conn:
        conn.execute(
            "INSERT INTO inbox (session_id, task_id, client_request_id, text, status, created_at) VALUES (?, ?, 'st_1', '只看滨江', 'queued', datetime('now'))",
            (sid, res.task.id),
        )
        conn.commit()
    os._exit(42)
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code], cwd=str(BACKEND_DIR), check=False
    )
    assert proc.returncode == 42

    # Fresh app restarts on same DB: auto-acquires lock (auto-released after os._exit), recovers cleanly, zero model calls.
    model = ScriptedModelProvider(
        steps=[ScriptedStep(chunks=("重启后可继续对话",), stop_reason="stop")]
    )
    with TestClient(
        create_v2_app(
            db_settings=v2_db,
            vector_settings=vec,
            model_provider=model,
            boot_id="boot_recovered",
        )
    ) as client:
        assert model.call_count == 0
        sessions = client.get("/api/workspaces/default/sessions").json()
        assert len(sessions) == 1
        sid = sessions[0]["id"]
        view = client.get(f"/api/workspaces/default/sessions/{sid}").json()
        assert view["active_task"] is None
        assert len(client.app.state.recovery_report.interrupted_task_ids) == 1
        assert len(client.app.state.recovery_report.cancelled_inbox_ids) == 1
        with closing(sqlite3.connect(db_path)) as conn:
            assert conn.execute(
                "SELECT status, text FROM inbox WHERE session_id=?", (sid,)
            ).fetchone() == ("cancelled", "只看滨江")
        # User can immediately continue chatting.
        sent = client.post(
            f"/api/workspaces/default/sessions/{sid}/messages",
            json={
                "client_request_id": "req_after",
                "history_generation": 0,
                "text": "继续",
            },
        )
        assert sent.status_code == 202
        _wait_until(
            lambda: (
                client.get(f"/api/workspaces/default/sessions/{sid}").json()[
                    "active_task"
                ]
                is None
            )
        )
        assert model.call_count == 1


def test_corrupt_waiting_approval_and_same_process_dispatch_failure(tmp_path):
    v2_db, vec = _make_settings(tmp_path, "corrupt_and_dispatch.db")
    initialize_v2_database(v2_db)
    db_path = tmp_path / "corrupt_and_dispatch.db"
    db_settings = v2_db.to_database_settings()

    # 1. Corrupt waiting_approval (missing pending card) must be interrupted so session does not stay stuck.
    with (
        db.use_database_settings(db_settings, reject_v1=True),
        db.connect() as conn,
        conn.cursor() as cur,
    ):
        s = storage.create_session_in_transaction(cur, "default", "损坏等待")
        cur.execute(
            """INSERT INTO tasks (id, session_id, history_generation, client_request_id, request_hash,
               status, active_task_slot, boot_id, active_batch_message_id, next_tool_index, step_count,
               stop_requested, created_at, updated_at)
               VALUES ('t_corrupt', %s, 0, 'rc', 'hc', 'waiting_approval', 1, 'boot_dead', 999999, 0, 1, 0, UTC_TIMESTAMP(6), UTC_TIMESTAMP(6))""",
            (s.id,),
        )
        cur.execute(
            """INSERT INTO approvals (id, session_id, scope_id, task_id, tool_call_id, tool_name, title, summary,
               arguments_json, status, boot_id, trigger_message_id, created_at)
               VALUES ('a_orphan_exec', %s, 'default', 't_corrupt', 'c1', 'write_note', '遗留执行中', 's', '{}', 'executing', 'boot_dead', 999999, UTC_TIMESTAMP(6))""",
            (s.id,),
        )
        conn.commit()

    report = reconcile_v2_recovery(v2_db, boot_id="boot_fix")
    assert report.interrupted_task_ids == ("t_corrupt",)
    assert report.interrupted_approval_ids == ("a_orphan_exec",)
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute(
            "SELECT status, active_task_slot FROM tasks WHERE id='t_corrupt'"
        ).fetchone() == ("interrupted", None)
        assert conn.execute(
            "SELECT status FROM approvals WHERE id='a_orphan_exec'"
        ).fetchone() == ("interrupted",)

    # 2. Same-process dispatch failure closes task cleanly without leaving stuck running state.
    def broken_dispatch(_fn):
        raise RuntimeError("executor full")

    with TestClient(
        create_v2_app(
            db_settings=v2_db,
            vector_settings=vec,
            model_provider=ScriptedModelProvider(),
            dispatcher=broken_dispatch,
            boot_id="boot_dispatch_fail",
        )
    ) as client:
        sid = client.post(
            "/api/workspaces/default/sessions", json={"title": "派发失败"}
        ).json()["id"]
        resp = client.post(
            f"/api/workspaces/default/sessions/{sid}/messages",
            json={
                "client_request_id": "req_df",
                "history_generation": 0,
                "text": "触发派发失败",
            },
        )
        assert resp.status_code == 503
        assert resp.json()["detail"]["code"] == "dispatch_failed"
        view = client.get(f"/api/workspaces/default/sessions/{sid}").json()
        assert view["active_task"] is None
        with closing(sqlite3.connect(db_path)) as conn:
            assert conn.execute(
                "SELECT status, active_task_slot, error_code FROM tasks WHERE session_id=?",
                (sid,),
            ).fetchone() == ("failed", None, "dispatch_failed")


async def _raw_asgi_call(
    app,
    *,
    method: str,
    path: str,
) -> tuple[int, list[bytes]]:
    status_code = 0
    chunks: list[bytes] = []
    sent_request = False

    async def receive():
        nonlocal sent_request
        if not sent_request:
            sent_request = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await asyncio.Event().wait()
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
        elif message["type"] == "http.response.body":
            body = message.get("body", b"")
            if body:
                chunks.append(body)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [],
        "server": ("127.0.0.1", 80),
        "client": ("127.0.0.1", 12345),
    }
    await app(scope, receive, send)
    return status_code, chunks


def test_shutdown_waits_past_5s_for_slow_http_request_and_blocks_second_instance(
    tmp_path,
):
    v2_db, vec = _make_settings(tmp_path, "slow_drain.db")
    initialize_v2_database(v2_db)
    started = Event()
    release = Event()
    app = create_v2_app(
        db_settings=v2_db, vector_settings=vec, boot_id="boot_slow_drain"
    )

    @app.post("/api/test/slow-write")
    def slow_write():
        started.set()
        assert release.wait(timeout=10.0)
        with db.connect() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO workspaces (id, name, preferences_text) VALUES ('ws_slow', '慢写入', '')"
            )
            conn.commit()
        return {"ok": True}

    async def _run():
        cm = app.router.lifespan_context(app)
        await cm.__aenter__()
        req_task = asyncio.create_task(
            _raw_asgi_call(app, method="POST", path="/api/test/slow-write")
        )
        try:
            await asyncio.to_thread(started.wait, 3.0)
            assert started.is_set()

            exit_task = asyncio.create_task(cm.__aexit__(None, None, None))
            await asyncio.sleep(0.05)

            # New requests must be rejected immediately with 503 during drain.
            status_new, body_parts = await _raw_asgi_call(
                app, method="GET", path="/api/v2/status"
            )
            assert status_new == 503
            assert (
                json.loads(b"".join(body_parts))["detail"]["code"]
                == "instance_shutting_down"
            )

            # Wait past the old 5s timeout while the slow HTTP request is still in flight.
            await asyncio.sleep(5.2)
            assert not exit_task.done(), (
                "shutdown exited before slow request finished (premature lock release)"
            )
            with pytest.raises(InstanceLockError):
                acquire_instance_lease(v2_db)

            release.set()
            req_status, _ = await asyncio.wait_for(req_task, timeout=3.0)
            assert req_status == 200
            await asyncio.wait_for(exit_task, timeout=3.0)
        finally:
            release.set()
            if not req_task.done():
                await asyncio.gather(req_task, return_exceptions=True)

    asyncio.run(_run())

    # After slow request finished and shutdown returned, write persisted and lease is free.
    lease = acquire_instance_lease(v2_db)
    lease.release()
    with closing(sqlite3.connect(tmp_path / "slow_drain.db")) as conn:
        assert conn.execute(
            "SELECT name FROM workspaces WHERE id = 'ws_slow'"
        ).fetchone() == ("慢写入",)


def test_lifespan_cancel_and_request_cancel_keep_lease_until_worker_exits(tmp_path):
    v2_db, vec = _make_settings(tmp_path, "cancel_drain.db")
    initialize_v2_database(v2_db)
    started = Event()
    release = Event()
    finished = Event()
    app = create_v2_app(
        db_settings=v2_db, vector_settings=vec, boot_id="boot_cancel_drain"
    )

    @app.post("/api/test/slow-cancel")
    def slow_cancel():
        started.set()
        try:
            assert release.wait(timeout=5.0)
            with db.connect() as conn, conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO workspaces (id, name, preferences_text) VALUES ('ws_cancel', '取消收尾', '')"
                )
                conn.commit()
            return {"ok": True}
        finally:
            finished.set()

    async def _run():
        cm = app.router.lifespan_context(app)
        await cm.__aenter__()
        req_task = asyncio.create_task(
            _raw_asgi_call(app, method="POST", path="/api/test/slow-cancel")
        )
        try:
            await asyncio.to_thread(started.wait, 3.0)
            assert started.is_set()

            # Cancel the HTTP request while sync handler thread is still blocked.
            req_task.cancel()
            await asyncio.sleep(0.05)

            exit_task = asyncio.create_task(cm.__aexit__(None, None, None))
            await asyncio.sleep(0.05)
            # Cancel lifespan shutdown itself while the worker thread is still running.
            exit_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await exit_task

            # Lease MUST remain strictly held while worker thread has not yet finished.
            with pytest.raises(InstanceLockError):
                acquire_instance_lease(v2_db)
            assert not finished.is_set()

            release.set()
            await asyncio.to_thread(finished.wait, 3.0)
            assert finished.is_set()
            await asyncio.gather(req_task, return_exceptions=True)

            # Once worker exits, background shutdown thread finishes and releases lease.
            deadline = monotonic() + 3.0
            while True:
                try:
                    lease = acquire_instance_lease(v2_db)
                    lease.release()
                    break
                except InstanceLockError:
                    assert monotonic() < deadline
                    await asyncio.sleep(0.02)
        finally:
            release.set()

    asyncio.run(_run())
    with closing(sqlite3.connect(tmp_path / "cancel_drain.db")) as conn:
        assert conn.execute(
            "SELECT name FROM workspaces WHERE id = 'ws_cancel'"
        ).fetchone() == ("取消收尾",)


def test_shutdown_not_starved_when_default_threadpool_is_full(tmp_path):
    v2_db, vec = _make_settings(tmp_path, "pool_full.db")
    initialize_v2_database(v2_db)
    entered = 0
    all_entered = Event()
    release = Event()
    from threading import Lock as ThreadLock

    count_lock = ThreadLock()
    app = create_v2_app(db_settings=v2_db, vector_settings=vec, boot_id="boot_pool")

    @app.get("/api/test/hold")
    def hold_worker():
        nonlocal entered
        with count_lock:
            entered += 1
            if entered == 4:
                all_entered.set()
        assert release.wait(timeout=5.0)
        return {"ok": True}

    async def _run():
        limiter = anyio.to_thread.current_default_thread_limiter()
        old_tokens = limiter.total_tokens
        limiter.total_tokens = 4
        cm = app.router.lifespan_context(app)
        req_tasks: list[asyncio.Task] = []
        try:
            await cm.__aenter__()
            req_tasks = [
                asyncio.create_task(
                    _raw_asgi_call(app, method="GET", path="/api/test/hold")
                )
                for _ in range(4)
            ]
            # Wait without consuming a threadpool slot.
            deadline = monotonic() + 3.0
            while not all_entered.is_set():
                assert monotonic() < deadline
                await asyncio.sleep(0.01)

            exit_task = asyncio.create_task(cm.__aexit__(None, None, None))
            await asyncio.sleep(0.05)

            # Even with every threadpool worker occupied, new requests immediately get 503.
            status_new, body_parts = await asyncio.wait_for(
                _raw_asgi_call(app, method="POST", path="/api/workspaces"),
                timeout=1.0,
            )
            assert status_new == 503
            assert (
                json.loads(b"".join(body_parts))["detail"]["code"]
                == "instance_shutting_down"
            )
            with pytest.raises(InstanceLockError):
                acquire_instance_lease(v2_db)

            release.set()
            results = await asyncio.wait_for(asyncio.gather(*req_tasks), timeout=3.0)
            assert [status for status, _ in results] == [200, 200, 200, 200]
            await asyncio.wait_for(exit_task, timeout=3.0)
        finally:
            release.set()
            if req_tasks:
                await asyncio.gather(*req_tasks, return_exceptions=True)
            limiter.total_tokens = old_tokens

    asyncio.run(_run())
    lease = acquire_instance_lease(v2_db)
    lease.release()


def test_sse_events_startup_tracked_and_open_stream_does_not_block_shutdown(tmp_path):
    v2_db, vec = _make_settings(tmp_path, "sse_drain.db")
    app = create_v2_app(
        db_settings=v2_db,
        vector_settings=vec,
        boot_id="boot_sse_drain",
        keepalive_seconds=5.0,
    )

    with (
        _run_loopback_server(app) as base_url,
        httpx.Client(base_url=base_url, trust_env=False, timeout=5.0) as client,
    ):
        sid = client.post(
            "/api/workspaces/default/sessions", json={"title": "SSE"}
        ).json()["id"]
        stop_stream = Event()
        stream_ready = Event()

        def _hold_sse():
            try:
                with (
                    httpx.Client(
                        base_url=base_url,
                        trust_env=False,
                        timeout=httpx.Timeout(5.0, read=10.0),
                    ) as sse_client,
                    sse_client.stream(
                        "GET", f"/api/workspaces/default/sessions/{sid}/events"
                    ) as resp,
                ):
                    assert resp.status_code == 200
                    stream_ready.set()
                    for _ in resp.iter_lines():
                        if stop_stream.is_set():
                            break
            except (httpx.RemoteProtocolError, httpx.ReadError):
                pass

        t = Thread(target=_hold_sse, daemon=True)
        t.start()
        assert stream_ready.wait(timeout=3.0)
        stop_stream.set()
        # Server exit must complete promptly while EventSource is open (Wait: stop_stream waits for next chunk,
        # so do NOT join before exiting server context!).
    t.join(timeout=3.0)
    lease = acquire_instance_lease(v2_db)
    lease.release()


def test_sse_events_unsubscribe_when_app_lifespan_shuts_down(tmp_path):
    class _TrackingEventBus(SessionEventBus):
        subscribed = Event()
        unsubscribed = Event()

        def subscribe(self, session_id, **kwargs):
            result = super().subscribe(session_id, **kwargs)
            self.subscribed.set()
            return result

        def unsubscribe(self, session_id, subscription):
            super().unsubscribe(session_id, subscription)
            self.unsubscribed.set()

    v2_db, vec = _make_settings(tmp_path, "sse_lifespan.db")
    event_bus = _TrackingEventBus()
    app = create_v2_app(db_settings=v2_db, vector_settings=vec, event_bus=event_bus)
    with TestClient(app) as client:
        session_id = client.post(
            "/api/workspaces/default/sessions", json={"title": "SSE shutdown"}
        ).json()["id"]

    async def _run():
        lifespan = app.router.lifespan_context(app)
        await lifespan.__aenter__()
        stream_task = asyncio.create_task(
            _raw_asgi_call(
                app,
                method="GET",
                path=f"/api/workspaces/default/sessions/{session_id}/events",
            )
        )
        try:
            assert await asyncio.to_thread(event_bus.subscribed.wait, 2.0)
            exit_task = asyncio.create_task(lifespan.__aexit__(None, None, None))
            status_code, _chunks = await asyncio.wait_for(stream_task, timeout=2.0)
            assert status_code == 200
            assert await asyncio.to_thread(event_bus.unsubscribed.wait, 1.0)
            await asyncio.wait_for(exit_task, timeout=2.0)
        finally:
            if not stream_task.done():
                stream_task.cancel()
                await asyncio.gather(stream_task, return_exceptions=True)

    asyncio.run(_run())


def test_mysql_lease_keepalive_loss_fails_closed_without_reconnect_or_release_lock(
    tmp_path, monkeypatch
):
    from app.rental_agent import instance_recovery

    v2_db = V2DatabaseSettings(
        _env_file=None,
        backend="mysql",
        host="127.0.0.1",
        port=3307,
        name="fake_v2_db",
        user="rent_agent",
        password="fake-password",
    )
    vec = V2VectorSettings(_env_file=None, chroma_path=str(tmp_path / "chroma_fake"))
    queries: list[str] = []
    closed = 0
    release_lock_calls = 0
    get_lock_calls = 0
    probe_count = 0
    drop_mode = {"value": "error"}
    lost_event = Event()
    lost_callbacks: list[InstanceLease] = []

    class _FakeCursor:
        def __init__(self, conn):
            self._conn = conn
            self._last: dict | None = None

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def execute(self, sql, params=None):
            nonlocal probe_count, release_lock_calls, get_lock_calls
            queries.append(sql)
            if "GET_LOCK(" in sql:
                get_lock_calls += 1
                self._last = {"acquired": 1}
            elif "RELEASE_LOCK(" in sql:
                release_lock_calls += 1
                self._last = {"released": 1}
            elif "IS_USED_LOCK(" in sql:
                probe_count += 1
                if probe_count >= 2:
                    if drop_mode["value"] == "error":
                        raise pymysql.err.OperationalError(
                            2013, "Lost connection to MySQL server during query"
                        )
                    self._last = {"owner_id": 9999, "conn_id": 42}
                else:
                    self._last = {"owner_id": 42, "conn_id": 42}
            elif "CONCAT(" in sql:
                self._last = {
                    "lock_name": "rent_agent_v2.instance.fake",
                    "conn_id": 42,
                }
            else:
                self._last = {"ok": 1}

        def fetchone(self):
            return self._last

    class _FakeMysqlConn:
        def autocommit(self, _flag):
            return None

        def cursor(self):
            return _FakeCursor(self)

        def close(self):
            nonlocal closed
            closed += 1

    # Make isinstance(connection, Connection) pass by subclassing Connection? No, patch helper cleanly.
    fake_conn = _FakeMysqlConn()
    monkeypatch.setattr(
        instance_recovery,
        "acquire_instance_lease",
        lambda settings, **kwargs: InstanceLease(
            backend="mysql",
            target=settings.name,
            lock_key="rent_agent_v2.instance.fake",
            mysql_connection=fake_conn,  # type: ignore[arg-type]
            mysql_connection_id=42,
            keepalive_seconds=kwargs.get("keepalive_seconds", 0.05),
            on_lost=kwargs.get("on_lost"),
        ),
    )

    lease = instance_recovery.acquire_instance_lease(
        v2_db,
        keepalive_seconds=0.04,
        on_lost=lambda l_obj: (lost_callbacks.append(l_obj), lost_event.set()),
    )
    assert lost_event.wait(timeout=3.0)
    assert lease.lost is True
    assert len(lost_callbacks) == 1
    assert lease.verify_ownership() is False
    # Calling release() after loss must be idempotent and MUST NOT send RELEASE_LOCK or reconnect.
    lease.release()
    lease.release()
    assert closed == 1
    assert release_lock_calls == 0
    assert get_lock_calls == 0

    # Also test owner mismatch (stolen lock) triggers fail-closed once.
    probe_count = 0
    closed = 0
    release_lock_calls = 0
    drop_mode["value"] = "mismatch"
    lost_event.clear()
    lost_callbacks.clear()
    lease2 = instance_recovery.acquire_instance_lease(
        v2_db,
        keepalive_seconds=0.04,
        on_lost=lambda l_obj: (lost_callbacks.append(l_obj), lost_event.set()),
    )
    assert lost_event.wait(timeout=3.0)
    assert lease2.lost is True
    assert len(lost_callbacks) == 1
    lease2.release()
    assert closed == 1
    assert release_lock_calls == 0

    # Wire into create_v2_app: verify lost lease rejects GET, POST, SSE with 503 instance_lease_lost
    # and cancels active cooperating kernel execution.
    import app.v2_main as v2_main_mod

    started = Event()
    cancelled = Event()
    probe_count = 0
    drop_mode["value"] = "error"
    hold_loss = Event()

    class _ControlledCursor(_FakeCursor):
        def execute(self, sql, params=None):
            if "IS_USED_LOCK(" in sql and not hold_loss.is_set():
                self._last = {"owner_id": 42, "conn_id": 42}
                return
            return super().execute(sql, params)

    class _ControlledConn(_FakeMysqlConn):
        def cursor(self):
            return _ControlledCursor(self)

    app_conn = _ControlledConn()
    monkeypatch.setattr(
        v2_main_mod,
        "acquire_instance_lease",
        lambda settings, **kwargs: InstanceLease(
            backend="mysql",
            target=settings.name,
            lock_key="rent_agent_v2.instance.fake",
            mysql_connection=app_conn,  # type: ignore[arg-type]
            mysql_connection_id=42,
            keepalive_seconds=kwargs.get("keepalive_seconds", 0.05),
            on_lost=kwargs.get("on_lost"),
        ),
    )
    monkeypatch.setattr(v2_main_mod, "reconcile_v2_startup", lambda _settings: [])
    monkeypatch.setattr(
        v2_main_mod,
        "reconcile_v2_recovery",
        lambda _settings, *, boot_id: RecoveryReport(boot_id=boot_id),
    )
    sqlite_backed_v2 = V2DatabaseSettings(
        _env_file=None, sqlite_path=str(tmp_path / "app_lease_loss.db")
    )
    initialize_v2_database(sqlite_backed_v2)

    class _CancelAwareProvider:
        def generate(self, request):
            raise NotImplementedError

        def stream(self, request, *, cancel_event=None):
            started.set()
            assert cancel_event is not None
            assert cancel_event.wait(timeout=3.0)
            cancelled.set()
            yield TextDeltaEvent(text="stopped")
            yield ResponseCompletedEvent(
                response=ModelResponse(
                    content=(TextBlock(text="stopped"),), stop_reason="cancelled"
                )
            )

    class _TrackingEventBus(SessionEventBus):
        subscribed = Event()
        unsubscribed = Event()

        def subscribe(self, session_id, **kwargs):
            result = super().subscribe(session_id, **kwargs)
            self.subscribed.set()
            return result

        def unsubscribe(self, session_id, subscription):
            super().unsubscribe(session_id, subscription)
            self.unsubscribed.set()

    event_bus = _TrackingEventBus()
    app = create_v2_app(
        db_settings=sqlite_backed_v2,
        vector_settings=vec,
        model_provider=_CancelAwareProvider(),
        event_bus=event_bus,
        boot_id="boot_mysql_loss_unit",
        lease_keepalive_seconds=0.04,
    )
    stream_open = Event()
    stream_done = Event()
    stream_status: list[int] = []

    def _hold_events():
        try:
            with (
                httpx.Client(
                    base_url=server_url,
                    trust_env=False,
                    timeout=httpx.Timeout(3.0, read=3.0),
                ) as sse_client,
                sse_client.stream(
                    "GET", f"/api/workspaces/default/sessions/{sid}/events"
                ) as response,
            ):
                stream_status.append(response.status_code)
                stream_open.set()
                for _ in response.iter_lines():
                    pass
        except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ReadTimeout):
            pass
        finally:
            stream_done.set()

    with (
        _run_loopback_server(app) as server_url,
        httpx.Client(base_url=server_url, trust_env=False, timeout=5.0) as client,
    ):
        sid = client.post(
            "/api/workspaces/default/sessions", json={"title": "失锁停止"}
        ).json()["id"]
        assert (
            client.post(
                f"/api/workspaces/default/sessions/{sid}/messages",
                json={
                    "client_request_id": "req_stop",
                    "history_generation": 0,
                    "text": "开始",
                },
            ).status_code
            == 202
        )
        assert started.wait(timeout=3.0)
        stream_thread = Thread(target=_hold_events, daemon=True)
        stream_thread.start()
        assert stream_open.wait(timeout=3.0)
        assert stream_status == [200]
        assert event_bus.subscribed.wait(timeout=3.0)
        # Now simulate MySQL connection drop.
        probe_count = 5
        hold_loss.set()
        assert cancelled.wait(timeout=3.0)
        assert stream_done.wait(timeout=1.0), (
            "lease loss must close existing SSE promptly"
        )
        assert event_bus.unsubscribed.wait(timeout=1.0), "closed SSE must unsubscribe"
        stream_thread.join(timeout=1.0)

        for method, path in (
            ("GET", "/api/v2/status"),
            ("GET", f"/api/workspaces/default/sessions/{sid}/events"),
            ("POST", f"/api/workspaces/default/sessions/{sid}/messages"),
        ):
            r = client.request(
                method,
                path,
                json=(
                    {
                        "client_request_id": "req_after_loss",
                        "history_generation": 0,
                        "text": "应被拒绝",
                    }
                    if method == "POST"
                    else None
                ),
            )
            assert r.status_code == 503, (method, path, r.status_code, r.text)
            assert r.json()["detail"]["code"] == "instance_lease_lost"


def test_corrupt_dual_card_waiting_and_executing_is_not_preserved(tmp_path):
    db_path = tmp_path / "dual_card.db"
    settings = _init_note_db(db_path)
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(id="w1", name="write_note", arguments={"text": "A"}),
                    ToolCallBlock(id="w2", name="write_note", arguments={"text": "B"}),
                ),
                stop_reason="tool_use",
            )
        ]
    )
    k1 = _make_note_kernel(settings, model=model, boot_id="boot_dual_1")
    sid = k1.create_session("scope").id
    task_id = _submit(k1, sid, "r_dual", "写两条")
    card = k1.get_session_view("scope", sid).pending_approval
    assert card is not None
    k1.shutdown()

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            """INSERT INTO approvals (id, session_id, scope_id, task_id, tool_call_id, tool_name, title, summary,
               arguments_json, status, boot_id, trigger_message_id, created_at)
               VALUES ('a_dup_exec', ?, 'scope', ?, 'w2', 'write_note', '脏执行中', 's', '{}', 'executing', 'boot_dual_1', ?, datetime('now'))""",
            (sid, task_id, card.trigger_message_id),
        )
        conn.commit()

    report = _reconcile_raw(settings, boot_id="boot_dual_2")
    assert report.preserved_waiting_task_ids == ()
    assert report.interrupted_task_ids == (task_id,)
    assert report.interrupted_approval_ids == ("a_dup_exec",)
    assert report.cancelled_approval_ids == (card.id,)


def test_snapshot_exposes_safe_latest_interrupted_task_without_tools_or_approvals(
    tmp_path,
):
    v2_db, vec = _make_settings(tmp_path, "snapshot_interrupted.db")
    initialize_v2_database(v2_db)
    db_settings = v2_db.to_database_settings()
    db_path = tmp_path / "snapshot_interrupted.db"

    with (
        db.use_database_settings(db_settings, reject_v1=True),
        db.connect() as conn,
        conn.cursor() as cur,
    ):
        session = storage.create_session_in_transaction(cur, "default", "无工具中断")
        conn.commit()
    sid = session.id

    submitted = storage.submit_user_message(
        db_settings,
        scope_id="default",
        session_id=sid,
        client_request_id="req_secret_client_id",
        history_generation=0,
        text="你好，帮我查一下租房法规",
        attachments=(),
        request_hash="req_hash_secret_123",
        boot_id="boot_old_secret",
    )
    interrupted_task_id = submitted.task.id

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            """INSERT INTO inbox (session_id, task_id, client_request_id, text, status, created_at)
               VALUES (?, ?, 'st_old', '顺便看下西湖区', 'queued', datetime('now'))""",
            (sid, interrupted_task_id),
        )
        conn.commit()

    report = reconcile_v2_recovery(v2_db, boot_id="boot_new_secret")
    assert report.interrupted_task_ids == (interrupted_task_id,)
    assert len(report.cancelled_inbox_ids) == 1

    # Direct snapshot read uses a single DB connection/transaction.
    connect_calls = 0
    real_connect = storage.connect

    def counting_connect(*args, **kwargs):
        nonlocal connect_calls
        connect_calls += 1
        return real_connect(*args, **kwargs)

    storage.connect = counting_connect  # type: ignore[assignment]
    try:
        snap = storage.read_session_snapshot_data(db_settings, "default", sid)
    finally:
        storage.connect = real_connect  # type: ignore[assignment]
    assert connect_calls == 1
    assert snap.active_task is None
    assert snap.last_interrupted_task is not None
    assert snap.last_interrupted_task.id == interrupted_task_id
    assert snap.last_interrupted_task.status == "interrupted"
    assert snap.last_interrupted_task.error_code == "process_interrupted"
    assert snap.last_interrupted_task.error_message

    with TestClient(
        create_v2_app(db_settings=v2_db, vector_settings=vec, boot_id="boot_new_secret")
    ) as client:
        view = client.get(f"/api/workspaces/default/sessions/{sid}").json()
        assert view["active_task"] is None
        info = view["last_interrupted_task"]
        assert info is not None
        assert set(info.keys()) == {
            "id",
            "status",
            "error_code",
            "error_message",
            "updated_at",
        }
        assert info["id"] == interrupted_task_id
        assert info["status"] == "interrupted"
        assert info["error_code"] == "process_interrupted"
        assert "核对工作区" in info["error_message"]
        serialized = json.dumps(view, ensure_ascii=False)
        for secret in (
            "boot_old_secret",
            "boot_new_secret",
            "req_hash_secret_123",
            "req_secret_client_id",
            "active_task_slot",
            "active_batch_message_id",
            "next_tool_index",
            "workspace_state_hash",
        ):
            assert secret not in serialized
        assert len(view["inbox_items"]) == 1
        assert view["inbox_items"][0]["status"] == "cancelled"
        assert view["inbox_items"][0]["text"] == "顺便看下西湖区"
        assert view["inbox_items"][0]["consumed_at"] is None


def test_snapshot_does_not_let_earlier_interruption_override_newer_task_or_generation(
    tmp_path,
):
    v2_db, vec = _make_settings(tmp_path, "snapshot_ordering.db")
    initialize_v2_database(v2_db)
    db_settings = v2_db.to_database_settings()
    db_path = tmp_path / "snapshot_ordering.db"

    with (
        db.use_database_settings(db_settings, reject_v1=True),
        db.connect() as conn,
        conn.cursor() as cur,
    ):
        session = storage.create_session_in_transaction(cur, "default", "顺序校验")
        conn.commit()
    sid = session.id

    # Case 1: earlier interrupted task (even with newer updated_at and identical created_at)
    # must NOT override a newer completed task.
    with (
        db.use_database_settings(db_settings, reject_v1=True),
        db.connect() as conn,
        conn.cursor() as cur,
    ):
        same_ts = "2026-12-16 04:00:00.000000"
        cur.execute(
            """INSERT INTO tasks (
                id, session_id, history_generation, client_request_id, request_hash,
                status, active_task_slot, boot_id, next_tool_index, step_count,
                stop_requested, error_code, error_message, created_at, updated_at
            ) VALUES (
                'task_zzz_old_int', %s, 0, 'r_old', 'h_old',
                'interrupted', NULL, 'boot_dead', 0, 0,
                0, 'process_interrupted', '旧任务中断', %s, '2026-12-16 05:00:00.000000'
            )""",
            (sid, same_ts),
        )
        cur.execute(
            """INSERT INTO messages (session_id, task_id, role, kind, content_json, created_at)
               VALUES (%s, 'task_zzz_old_int', 'user', 'prompt', '[{"type":"text","text":"old"}]', %s)""",
            (sid, same_ts),
        )
        cur.execute(
            """INSERT INTO tasks (
                id, session_id, history_generation, client_request_id, request_hash,
                status, active_task_slot, boot_id, next_tool_index, step_count,
                stop_requested, error_code, error_message, created_at, updated_at
            ) VALUES (
                'task_aaa_new_ok', %s, 0, 'r_new', 'h_new',
                'completed', NULL, 'boot_ok', 0, 0,
                0, NULL, NULL, %s, '2026-12-16 04:00:01.000000'
            )""",
            (sid, same_ts),
        )
        cur.execute(
            """INSERT INTO messages (session_id, task_id, role, kind, content_json, created_at)
               VALUES (%s, 'task_aaa_new_ok', 'user', 'prompt', '[{"type":"text","text":"new"}]', %s)""",
            (sid, same_ts),
        )
        conn.commit()

    snap = storage.read_session_snapshot_data(db_settings, "default", sid)
    assert snap.last_interrupted_task is None

    # Case 2: explicitly stopped task with cancelled inbox item must NOT surface as interrupted.
    stopped_sub = storage.submit_user_message(
        db_settings,
        scope_id="default",
        session_id=sid,
        client_request_id="r_stop",
        history_generation=0,
        text="开始后马上停止",
        attachments=(),
        request_hash="h_stop",
        boot_id="boot_ok",
    )
    storage.submit_steering(
        db_settings,
        scope_id="default",
        session_id=sid,
        task_id=stopped_sub.task.id,
        history_generation=0,
        client_request_id="st_stop",
        text="显式停止的引导",
    )
    storage.request_task_stop(
        db_settings,
        scope_id="default",
        session_id=sid,
        task_id=stopped_sub.task.id,
        history_generation=0,
    )
    stopped_task = storage.finish_task_terminal(
        db_settings,
        scope_id="default",
        session_id=sid,
        task_id=stopped_sub.task.id,
        status="stopped",
        error_code="cancelled",
        error_message="任务已停止。",
    )
    assert stopped_task is not None
    snap_stopped = storage.read_session_snapshot_data(db_settings, "default", sid)
    assert snap_stopped.last_interrupted_task is None
    assert len(snap_stopped.inbox_items) == 1
    assert snap_stopped.inbox_items[0].status == "cancelled"
    assert snap_stopped.inbox_items[0].consumed_at is not None

    # Case 3: bumping history_generation hides older generation's interrupted task.
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            "UPDATE tasks SET status = 'interrupted', error_code = 'process_interrupted' WHERE id = ?",
            (stopped_sub.task.id,),
        )
        conn.execute("UPDATE sessions SET history_generation = 1 WHERE id = ?", (sid,))
        conn.commit()
    with TestClient(
        create_v2_app(db_settings=v2_db, vector_settings=vec, boot_id="boot_gen1")
    ) as client:
        view = client.get(f"/api/workspaces/default/sessions/{sid}").json()
        assert view["last_interrupted_task"] is None

    # Case 4: newer active running task prevents older interrupted task from showing.
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("UPDATE sessions SET history_generation = 0 WHERE id = ?", (sid,))
        conn.commit()
    assert (
        storage.read_session_snapshot_data(
            db_settings, "default", sid
        ).last_interrupted_task
        is not None
    )
    storage.submit_user_message(
        db_settings,
        scope_id="default",
        session_id=sid,
        client_request_id="r_active_after",
        history_generation=0,
        text="继续新任务",
        attachments=(),
        request_hash="h_active_after",
        boot_id="boot_live",
    )
    snap_active = storage.read_session_snapshot_data(db_settings, "default", sid)
    assert snap_active.active_task is not None
    assert snap_active.last_interrupted_task is None


def test_stale_generation_waiting_approval_is_interrupted_without_backfilling(
    tmp_path,
):
    db_path = tmp_path / "stale_gen_wait.db"
    settings = _init_note_db(db_path)
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(id="g1", name="write_note", arguments={"text": "A"}),
                    ToolCallBlock(id="g2", name="write_note", arguments={"text": "B"}),
                ),
                stop_reason="tool_use",
            )
        ]
    )
    k1 = _make_note_kernel(settings, model=model, boot_id="boot_gen_1")
    sid_wait = k1.create_session("scope").id
    task_wait = _submit(k1, sid_wait, "req_gw", "等待")
    card_wait = k1.get_session_view("scope", sid_wait).pending_approval
    assert card_wait is not None and card_wait.trigger_message_id is not None
    k1.shutdown()

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            "UPDATE sessions SET history_generation = 1 WHERE id = ?", (sid_wait,)
        )
        conn.commit()

    # Prove claim_write rejects the stale-generation pending card at both generations.
    k_check = _make_note_kernel(
        settings, model=ScriptedModelProvider(), boot_id="boot_gen_check"
    )
    try:
        from app.agent_core.models import KernelCommandError

        for gen in (0, 1):
            with pytest.raises(KernelCommandError) as err:
                k_check.decide_approval(
                    "scope",
                    sid_wait,
                    task_id=task_wait,
                    batch_message_id=card_wait.trigger_message_id,
                    history_generation=gen,
                    approval_id=card_wait.id,
                    client_request_id=f"approve_stale_{gen}",
                    decision="approve",
                )
            assert err.value.code == "approval_conflict"
    finally:
        k_check.shutdown()

    report = _reconcile_raw(settings, boot_id="boot_gen_2")
    assert report.preserved_waiting_task_ids == ()
    assert report.preserved_approval_ids == ()
    assert report.interrupted_task_ids == (task_wait,)
    assert report.cancelled_approval_ids == (card_wait.id,)
    assert report.backfilled_tool_results == 0

    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute(
            "SELECT status, active_task_slot, active_batch_message_id, next_tool_index FROM tasks WHERE id=?",
            (task_wait,),
        ).fetchone() == ("interrupted", None, None, 0)
        assert conn.execute(
            "SELECT status FROM approvals WHERE id=?", (card_wait.id,)
        ).fetchone() == ("cancelled",)
        assert conn.execute(
            "SELECT COUNT(*) FROM messages WHERE role='tool_result'"
        ).fetchone() == (0,)
        assert conn.execute("SELECT COUNT(*) FROM notes").fetchone() == (0,)

    assert not _reconcile_raw(settings, boot_id="boot_gen_2").changed


def test_stale_generation_running_and_executing_are_interrupted_without_backfilling(
    tmp_path,
):
    db_path = tmp_path / "stale_gen_exec.db"
    settings = _init_note_db(db_path)
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(id="r1", name="write_note", arguments={"text": "C"}),
                ),
                stop_reason="tool_use",
            )
        ]
    )
    queued_jobs: list = []
    k1 = _make_note_kernel(
        settings, model=model, boot_id="boot_gen_1", dispatcher=queued_jobs.append
    )
    sid_exec = k1.create_session("scope").id
    task_exec = _submit(k1, sid_exec, "req_ge", "执行")
    queued_jobs.pop(0)()
    card_exec = k1.get_session_view("scope", sid_exec).pending_approval
    assert card_exec is not None
    claimed = _decide(k1, card_exec, "claim_ge")
    assert claimed.status == "executing"
    queued_jobs.clear()
    k1.shutdown()

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            "UPDATE sessions SET history_generation = 1 WHERE id = ?", (sid_exec,)
        )
        # Also seed an orphan executing card on a terminal stale-generation task.
        conn.execute(
            """INSERT INTO tasks (
                id, session_id, history_generation, client_request_id, request_hash,
                status, active_task_slot, boot_id, active_batch_message_id, next_tool_index,
                step_count, stop_requested, created_at, updated_at
            ) VALUES (
                't_gen_done', ?, 0, 'req_gd', 'h_gd',
                'completed', NULL, 'boot_gen_1', NULL, 0,
                1, 0, datetime('now'), datetime('now')
            )""",
            (sid_exec,),
        )
        conn.execute(
            """INSERT INTO messages (session_id, task_id, role, kind, content_json, created_at)
               VALUES (?, 't_gen_done', 'assistant', 'assistant', ?, datetime('now'))""",
            (
                sid_exec,
                json.dumps(
                    [
                        {
                            "type": "tool_call",
                            "id": "orphan_g",
                            "name": "write_note",
                            "arguments": {"text": "Z"},
                        }
                    ]
                ),
            ),
        )
        orphan_batch_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.execute(
            """INSERT INTO approvals (
                id, session_id, scope_id, task_id, tool_call_id, tool_name, title, summary,
                arguments_json, status, boot_id, trigger_message_id, created_at
            ) VALUES (
                'a_gen_orphan_exec', ?, 'scope', 't_gen_done', 'orphan_g', 'write_note',
                '旧代次孤儿执行', 's', '{}', 'executing', 'boot_gen_1', ?, datetime('now')
            )""",
            (sid_exec, orphan_batch_id),
        )
        conn.commit()

    report = _reconcile_raw(settings, boot_id="boot_gen_2")
    assert report.interrupted_task_ids == (task_exec,)
    assert set(report.interrupted_approval_ids) == {card_exec.id, "a_gen_orphan_exec"}
    assert report.backfilled_tool_results == 0

    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute(
            "SELECT status, active_task_slot FROM tasks WHERE id=?", (task_exec,)
        ).fetchone() == ("interrupted", None)
        assert conn.execute(
            "SELECT status FROM approvals WHERE id=?", (card_exec.id,)
        ).fetchone() == ("interrupted",)
        assert conn.execute(
            "SELECT status FROM approvals WHERE id='a_gen_orphan_exec'"
        ).fetchone() == ("interrupted",)
        assert conn.execute(
            "SELECT COUNT(*) FROM messages WHERE role='tool_result'"
        ).fetchone() == (0,)
        assert conn.execute("SELECT COUNT(*) FROM notes").fetchone() == (0,)

    assert not _reconcile_raw(settings, boot_id="boot_gen_2").changed


def test_archived_session_waiting_approval_is_interrupted_instead_of_preserved(
    tmp_path,
):
    db_path = tmp_path / "archived_wait.db"
    settings = _init_note_db(db_path)
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(
                        id="arc1", name="write_note", arguments={"text": "A"}
                    ),
                ),
                stop_reason="tool_use",
            )
        ]
    )
    k1 = _make_note_kernel(settings, model=model, boot_id="boot_arc_1")
    sid = k1.create_session("scope").id
    task_id = _submit(k1, sid, "req_arc", "归档等待")
    card = k1.get_session_view("scope", sid).pending_approval
    assert card is not None
    k1.shutdown()

    # Simulate dirty/corrupt DB state where session is archived while task is still waiting_approval.
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("UPDATE sessions SET archived = 1 WHERE id = ?", (sid,))
        conn.commit()

    k_check = _make_note_kernel(
        settings, model=ScriptedModelProvider(), boot_id="boot_arc_check"
    )
    try:
        from app.agent_core.models import KernelCommandError

        with pytest.raises(KernelCommandError) as err:
            _decide(k_check, card, "approve_archived")
        assert err.value.code == "approval_conflict"
    finally:
        k_check.shutdown()

    report = _reconcile_raw(settings, boot_id="boot_arc_2")
    assert report.preserved_waiting_task_ids == ()
    assert report.preserved_approval_ids == ()
    assert report.interrupted_task_ids == (task_id,)
    assert report.cancelled_approval_ids == (card.id,)
    assert report.backfilled_tool_results == 1

    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute(
            "SELECT status, active_task_slot, active_batch_message_id, next_tool_index FROM tasks WHERE id=?",
            (task_id,),
        ).fetchone() == ("interrupted", None, None, 0)
        assert conn.execute(
            "SELECT status FROM approvals WHERE id=?", (card.id,)
        ).fetchone() == ("cancelled",)
        assert conn.execute(
            "SELECT COUNT(*) FROM messages WHERE task_id=? AND role='tool_result'",
            (task_id,),
        ).fetchone() == (1,)
        assert conn.execute("SELECT COUNT(*) FROM notes").fetchone() == (0,)

    assert not _reconcile_raw(settings, boot_id="boot_arc_2").changed


def test_same_scope_cross_session_misattached_pending_card_is_not_preserved_and_cancelled(
    tmp_path,
):
    db_path = tmp_path / "cross_session_card.db"
    settings = _init_note_db(db_path)
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(id="xs1", name="write_note", arguments={"text": "A"}),
                ),
                stop_reason="tool_use",
            )
        ]
    )
    k1 = _make_note_kernel(settings, model=model, boot_id="boot_xs_1")
    sid_a = k1.create_session("scope", "会话A").id
    sid_b = k1.create_session("scope", "会话B").id
    sid_c = k1.create_session("scope", "会话C").id
    task_a = _submit(k1, sid_a, "req_xs", "跨会话")
    card_a = k1.get_session_view("scope", sid_a).pending_approval
    assert card_a is not None and card_a.trigger_message_id is not None
    k1.shutdown()

    # Misattach card_a to sid_b in the SAME scope while keeping task_id/boot_id/batch/call/args identical.
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            "UPDATE approvals SET session_id = ? WHERE id = ?", (sid_b, card_a.id)
        )
        # Also insert a live current-boot task in sid_c with a misattached pending card on sid_b.
        conn.execute(
            """INSERT INTO tasks (
                id, session_id, history_generation, client_request_id, request_hash,
                status, active_task_slot, boot_id, active_batch_message_id, next_tool_index,
                step_count, stop_requested, created_at, updated_at
            ) VALUES (
                't_live_xs', ?, 0, 'req_live_xs', 'h_live_xs',
                'waiting_approval', 1, 'boot_xs_2', NULL, 0,
                0, 0, datetime('now'), datetime('now')
            )""",
            (sid_c,),
        )
        conn.execute(
            """INSERT INTO approvals (
                id, session_id, scope_id, task_id, tool_call_id, tool_name, title, summary,
                arguments_json, status, boot_id, trigger_message_id, created_at
            ) VALUES (
                'a_live_cross_sess', ?, 'scope', 't_live_xs', 'c_live', 'write_note',
                '错挂卡', 's', '{}', 'pending', 'boot_xs_1', NULL, datetime('now')
            )""",
            (sid_b,),
        )
        conn.commit()

    k_check = _make_note_kernel(
        settings, model=ScriptedModelProvider(), boot_id="boot_xs_check"
    )
    try:
        from app.agent_core.models import KernelCommandError

        for sess in (sid_a, sid_b):
            with pytest.raises(KernelCommandError) as err:
                k_check.decide_approval(
                    "scope",
                    sess,
                    task_id=task_a,
                    batch_message_id=card_a.trigger_message_id,
                    history_generation=0,
                    approval_id=card_a.id,
                    client_request_id=f"approve_xs_{sess}",
                    decision="approve",
                )
            assert err.value.code == "approval_conflict"
    finally:
        k_check.shutdown()

    report = _reconcile_raw(settings, boot_id="boot_xs_2")
    assert report.preserved_waiting_task_ids == ()
    assert report.preserved_approval_ids == ()
    assert report.interrupted_task_ids == (task_a,)
    assert set(report.cancelled_approval_ids) == {card_a.id, "a_live_cross_sess"}
    assert report.backfilled_tool_results == 1

    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute(
            "SELECT status FROM tasks WHERE id=?", (task_a,)
        ).fetchone() == ("interrupted",)
        assert conn.execute(
            "SELECT status FROM tasks WHERE id='t_live_xs'"
        ).fetchone() == ("waiting_approval",)
        assert conn.execute(
            "SELECT status FROM approvals WHERE id=?", (card_a.id,)
        ).fetchone() == ("cancelled",)
        assert conn.execute(
            "SELECT status FROM approvals WHERE id='a_live_cross_sess'"
        ).fetchone() == ("cancelled",)
        assert conn.execute("SELECT COUNT(*) FROM notes").fetchone() == (0,)

    assert not _reconcile_raw(settings, boot_id="boot_xs_2").changed


def test_sequential_batch_waiting_card_requires_prior_tool_results(tmp_path):
    # Positive case: index=1 with prior tool result present IS preserved and resumes cleanly.
    pos_db = tmp_path / "seq_prior_ok.db"
    pos_settings = _init_note_db(pos_db)
    pos_model1 = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(
                        id="s1", name="write_note", arguments={"text": "FIRST"}
                    ),
                    ToolCallBlock(
                        id="s2", name="write_note", arguments={"text": "SECOND"}
                    ),
                ),
                stop_reason="tool_use",
            )
        ]
    )
    k_pos1 = _make_note_kernel(pos_settings, model=pos_model1, boot_id="boot_sp_1")
    sid_pos = k_pos1.create_session("scope").id
    task_pos = _submit(k_pos1, sid_pos, "req_sp", "顺序两条")
    card_pos1 = k_pos1.get_session_view("scope", sid_pos).pending_approval
    assert card_pos1 is not None
    _decide(k_pos1, card_pos1, "approve_sp1")
    card_pos2 = k_pos1.get_session_view("scope", sid_pos).pending_approval
    assert card_pos2 is not None and card_pos2.tool_call_id == "s2"
    k_pos1.shutdown()

    pos_report = _reconcile_raw(pos_settings, boot_id="boot_sp_2")
    assert pos_report.preserved_waiting_task_ids == (task_pos,)
    assert pos_report.preserved_approval_ids == (card_pos2.id,)
    assert pos_report.backfilled_tool_results == 0

    k_pos2 = _make_note_kernel(
        pos_settings,
        model=ScriptedModelProvider(
            steps=[ScriptedStep(chunks=("顺序续跑完成",), stop_reason="stop")]
        ),
        boot_id="boot_sp_2",
    )
    _decide(k_pos2, card_pos2, "approve_sp2")
    assert k_pos2.get_session_view("scope", sid_pos).active_task is None
    with closing(sqlite3.connect(pos_db)) as conn:
        assert conn.execute("SELECT body FROM notes ORDER BY id").fetchall() == [
            ("FIRST",),
            ("SECOND",),
        ]
    k_pos2.shutdown()

    # Negative case: index=1 with prior tool result (s1) missing MUST NOT be preserved.
    neg_db = tmp_path / "seq_prior_missing.db"
    neg_settings = _init_note_db(neg_db)
    neg_model1 = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(
                        id="m1", name="write_note", arguments={"text": "FIRST"}
                    ),
                    ToolCallBlock(
                        id="m2", name="write_note", arguments={"text": "SECOND"}
                    ),
                ),
                stop_reason="tool_use",
            )
        ]
    )
    k_neg1 = _make_note_kernel(neg_settings, model=neg_model1, boot_id="boot_sm_1")
    sid_neg = k_neg1.create_session("scope").id
    task_neg = _submit(k_neg1, sid_neg, "req_sm", "缺前序回执")
    card_neg1 = k_neg1.get_session_view("scope", sid_neg).pending_approval
    assert card_neg1 is not None
    _decide(k_neg1, card_neg1, "approve_sm1")
    card_neg2 = k_neg1.get_session_view("scope", sid_neg).pending_approval
    assert card_neg2 is not None and card_neg2.tool_call_id == "m2"
    k_neg1.shutdown()

    with closing(sqlite3.connect(neg_db)) as conn:
        conn.execute(
            "DELETE FROM messages WHERE task_id = ? AND role = 'tool_result'",
            (task_neg,),
        )
        conn.commit()

    neg_report = _reconcile_raw(neg_settings, boot_id="boot_sm_2")
    assert neg_report.preserved_waiting_task_ids == ()
    assert neg_report.preserved_approval_ids == ()
    assert neg_report.interrupted_task_ids == (task_neg,)
    assert neg_report.cancelled_approval_ids == (card_neg2.id,)
    assert neg_report.backfilled_tool_results == 2

    with closing(sqlite3.connect(neg_db)) as conn:
        assert conn.execute(
            "SELECT status, active_task_slot, active_batch_message_id, next_tool_index FROM tasks WHERE id=?",
            (task_neg,),
        ).fetchone() == ("interrupted", None, None, 0)
        assert conn.execute(
            "SELECT status FROM approvals WHERE id=?", (card_neg2.id,)
        ).fetchone() == ("cancelled",)
        tool_rows = conn.execute(
            "SELECT content_json, details_json FROM messages WHERE task_id=? AND role='tool_result' ORDER BY id",
            (task_neg,),
        ).fetchall()
        assert [json.loads(r[0])[0]["tool_call_id"] for r in tool_rows] == ["m1", "m2"]
        assert all(json.loads(r[1])["status"] == "interrupted" for r in tool_rows)
        assert conn.execute("SELECT body FROM notes").fetchall() == [("FIRST",)]

    assert not _reconcile_raw(neg_settings, boot_id="boot_sm_2").changed


def test_reconcile_preserves_lock_order_and_single_commit_or_rollback(tmp_path):
    db_path = tmp_path / "lock_order.db"
    settings = _init_note_db(db_path)
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(id="l1", name="write_note", arguments={"text": "L"}),
                ),
                stop_reason="tool_use",
            )
        ]
    )
    queued: list = []
    k1 = _make_note_kernel(
        settings, model=model, boot_id="boot_lo_1", dispatcher=queued.append
    )
    sid = k1.create_session("scope").id
    task_id = _submit(k1, sid, "req_lo", "锁序")
    queued.pop(0)()
    card = k1.get_session_view("scope", sid).pending_approval
    assert card is not None
    _decide(k1, card, "claim_lo")
    queued.clear()
    k1.shutdown()

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            """INSERT INTO inbox (session_id, task_id, client_request_id, text, status, created_at)
               VALUES (?, ?, 'lo_steer', '保留原文', 'queued', datetime('now'))""",
            (sid, task_id),
        )
        conn.commit()

    locked_tables: list[str] = []
    write_seen = False
    events: list[str] = []

    class _RecordingConn:
        def __init__(self, inner):
            self._inner = inner

        def commit(self):
            events.append("commit")
            self._inner.commit()

        def rollback(self):
            events.append("rollback")
            self._inner.rollback()

    class _RecordingCursor:
        def __init__(self, inner):
            self._inner = inner

        @property
        def rowcount(self):
            return self._inner.rowcount

        def execute(self, sql, params=None):
            nonlocal write_seen
            upper = " ".join(sql.upper().split())
            if upper.startswith(("UPDATE ", "INSERT ", "DELETE ")):
                write_seen = True
            if "FOR UPDATE" in upper:
                assert not write_seen, f"Lock acquired after write: {upper}"
                for table in ("SESSIONS", "TASKS", "APPROVALS", "INBOX"):
                    if f"FROM {table}" in upper:
                        locked_tables.append(table.lower())
                        break
            return self._inner.execute(sql, params)

        def fetchone(self):
            return self._inner.fetchone()

        def fetchall(self):
            return self._inner.fetchall()

    with (
        db.use_database_settings(settings, reject_v1=True),
        db.connect() as conn,
        conn.cursor() as cursor,
    ):
        report = reconcile_interrupted_state(
            _RecordingConn(conn),
            _RecordingCursor(cursor),
            current_boot_id="boot_lo_2",
        )

    assert report.interrupted_task_ids == (task_id,)
    assert locked_tables == ["sessions", "tasks", "approvals", "approvals", "inbox"]
    assert events == ["commit"]

    # Verify rollback path calls rollback() once and never commit().
    fail_events: list[str] = []

    class _FailingCursor(_RecordingCursor):
        def execute(self, sql, params=None):
            if "FROM INBOX" in sql.upper():
                raise RuntimeError("injected lock failure")
            return super().execute(sql, params)

    class _RollbackRecordingConn:
        def __init__(self, inner):
            self._inner = inner

        def commit(self):
            fail_events.append("commit")
            self._inner.commit()

        def rollback(self):
            fail_events.append("rollback")
            self._inner.rollback()

    with (
        db.use_database_settings(settings, reject_v1=True),
        db.connect() as conn,
        conn.cursor() as cursor,
        pytest.raises(RuntimeError, match="injected lock failure"),
    ):
        reconcile_interrupted_state(
            _RollbackRecordingConn(conn),
            _FailingCursor(cursor),
            current_boot_id="boot_lo_3",
        )
    assert fail_events == ["rollback"]
