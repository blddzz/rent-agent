"""Opt-in MySQL integration tests for single-instance session lock and crash recovery (#70).

Run against an isolated temporary MySQL 8 instance via env vars:
V2_TEST_MYSQL_HOST, V2_TEST_MYSQL_PORT, V2_TEST_MYSQL_USER,
V2_TEST_MYSQL_PASSWORD, V2_TEST_MYSQL_V2_DB.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from threading import Event
from time import monotonic, sleep
from uuid import uuid4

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
    InstanceLockError,
    acquire_instance_lease,
    reconcile_v2_recovery,
)
from app.rental_agent.vectors import V2VectorSettings
from app.v2_main import create_v2_app
from tests.support.scripted_model import ScriptedModelProvider, ScriptedStep

BACKEND_DIR = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    not (os.getenv("V2_TEST_MYSQL_PORT") and os.getenv("V2_TEST_MYSQL_PASSWORD")),
    reason="Requires isolated temporary MySQL env vars.",
)


def _mysql_settings(name: str | None = None) -> V2DatabaseSettings:
    return V2DatabaseSettings(
        _env_file=None,
        backend="mysql",
        host=os.getenv("V2_TEST_MYSQL_HOST", "127.0.0.1"),
        port=int(os.environ["V2_TEST_MYSQL_PORT"]),
        name=name or os.getenv("V2_TEST_MYSQL_V2_DB", "rent_agent_v2_test"),
        user=os.getenv("V2_TEST_MYSQL_USER", "rent_agent"),
        password=os.environ["V2_TEST_MYSQL_PASSWORD"],
        auto_init=True,
    )


def _wait_until(predicate, timeout: float = 5.0) -> None:
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        if predicate():
            return
        sleep(0.02)
    raise AssertionError("Timed out waiting for condition")


def _create_isolated_workspace_and_session(
    client: TestClient, *, workspace_prefix: str, session_title: str
) -> tuple[str, str]:
    workspace_name = f"{workspace_prefix}-{uuid4().hex[:8]}"
    ws_resp = client.post("/api/workspaces", json={"name": workspace_name})
    assert ws_resp.status_code == 201, ws_resp.text
    ws_data = ws_resp.json()
    ws_id = ws_data.get("id")
    assert isinstance(ws_id, str) and ws_id, ws_data
    assert ws_data.get("name") == workspace_name

    sess_resp = client.post(
        f"/api/workspaces/{ws_id}/sessions",
        json={"title": session_title},
    )
    assert sess_resp.status_code == 201, sess_resp.text
    sess_data = sess_resp.json()
    sid = sess_data.get("id")
    assert isinstance(sid, str) and sid, sess_data
    assert sess_data.get("workspace_id") == ws_id
    assert sess_data.get("title") == session_title
    return ws_id, sid


def _get_session_view(client: TestClient, ws_id: str, sid: str) -> dict:
    resp = client.get(f"/api/workspaces/{ws_id}/sessions/{sid}")
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_mysql_session_lock_blocks_second_instance_and_releases_on_process_death(
    tmp_path,
):
    settings = _mysql_settings()
    initialize_v2_database(settings)

    lease1 = acquire_instance_lease(settings)
    try:
        assert lease1.backend == "mysql"
        with pytest.raises(InstanceLockError) as err:
            acquire_instance_lease(settings)
        assert err.value.code == "database_instance_busy"
    finally:
        lease1.release()
    lease1.release()  # idempotent

    # Subprocess holds dedicated MySQL session lock and dies abruptly; MySQL must release GET_LOCK.
    ready_file = tmp_path / "mysql_lock_ready.txt"
    child_code = f"""
import os, sys, time
from pathlib import Path
sys.path.insert(0, {str(BACKEND_DIR)!r})
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.instance_recovery import acquire_instance_lease
settings = V2DatabaseSettings(
    _env_file=None,
    backend='mysql',
    host={os.getenv("V2_TEST_MYSQL_HOST", "127.0.0.1")!r},
    port={int(os.environ["V2_TEST_MYSQL_PORT"])!r},
    name={os.getenv("V2_TEST_MYSQL_V2_DB", "rent_agent_v2_test")!r},
    user={os.getenv("V2_TEST_MYSQL_USER", "rent_agent")!r},
    password=os.environ['V2_TEST_MYSQL_PASSWORD'],
)
lease = acquire_instance_lease(settings)
Path({str(ready_file)!r}).write_text('locked', encoding='utf-8')
time.sleep(30)
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", child_code],
        cwd=str(BACKEND_DIR),
        env=os.environ.copy(),
    )
    try:
        _wait_until(lambda: ready_file.is_file(), timeout=5.0)
        with pytest.raises(InstanceLockError):
            acquire_instance_lease(settings)
        proc.kill()
        proc.wait(timeout=5.0)
        deadline = monotonic() + 5.0
        while True:
            try:
                reacquired = acquire_instance_lease(settings)
                reacquired.release()
                break
            except InstanceLockError:
                assert monotonic() < deadline
                sleep(0.05)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)


def test_mysql_second_app_cannot_interrupt_active_task(tmp_path):
    v2_db = _mysql_settings()
    initialize_v2_database(v2_db)
    vec = V2VectorSettings(_env_file=None, chroma_path=str(tmp_path / "chroma_mysql"))
    started = Event()
    release = Event()
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                chunks=("MySQL活跃完成",), started_event=started, wait_event=release
            )
        ]
    )
    app1 = create_v2_app(
        db_settings=v2_db,
        vector_settings=vec,
        model_provider=model,
        boot_id="boot_mysql_live_1",
    )
    app2 = create_v2_app(
        db_settings=v2_db,
        vector_settings=vec,
        model_provider=ScriptedModelProvider(),
        boot_id="boot_mysql_intruder_2",
    )
    with TestClient(app1) as c1:
        ws_id, sid = _create_isolated_workspace_and_session(
            c1,
            workspace_prefix="MySQL活跃工作区",
            session_title="MySQL活跃",
        )
        send_resp = c1.post(
            f"/api/workspaces/{ws_id}/sessions/{sid}/messages",
            json={
                "client_request_id": "req_m_live",
                "history_generation": 0,
                "text": "长任务",
            },
        )
        assert send_resp.status_code == 202, send_resp.text
        assert started.wait(timeout=3.0)
        with pytest.raises(InstanceLockError), TestClient(app2):
            pass
        assert _get_session_view(c1, ws_id, sid)["active_task"]["status"] == "running"
        release.set()
        _wait_until(lambda: _get_session_view(c1, ws_id, sid)["active_task"] is None)
        assert _get_session_view(c1, ws_id, sid)["messages"][-1]["content"] == [
            {"type": "text", "text": "MySQL活跃完成"}
        ]


def test_mysql_recovery_crash_points_atomic_rollback_and_idempotency():
    v2_db = _mysql_settings()
    initialize_v2_database(v2_db)
    db_settings = v2_db.to_database_settings()
    scope_id = "scope_mysql_recovery"

    with (
        db.use_database_settings(db_settings, reject_v1=True),
        db.connect() as conn,
        conn.cursor() as cur,
    ):
        cur.execute(
            "CREATE TABLE IF NOT EXISTS recovery_notes (id INT AUTO_INCREMENT PRIMARY KEY, body VARCHAR(120) NOT NULL)"
        )
        cur.execute("DELETE FROM recovery_notes")
        storage.delete_scope_records(cur, scope_id)
        conn.commit()

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="write_note",
            description="write",
            input_schema={"type": "object"},
            read_only=False,
            handler=lambda _args: (_ for _ in ()).throw(
                AssertionError("direct write forbidden")
            ),
        )
    )

    def prepare(_cur, _scope, _name, args):
        return {
            "title": f"写 {args['text']}",
            "summary": args["text"],
            "arguments": args,
            "preview": {"before": None, "after": {"content": args["text"]}},
            "preconditions": {"ok": True},
        }

    def apply(cur, _scope, _name, args, _facts):
        cur.execute("INSERT INTO recovery_notes (body) VALUES (%s)", (args["text"],))
        return ToolExecutionResult(
            f"saved:{args['text']}", details={"status": "completed"}
        )

    try:
        # 1. Valid waiting_approval survives restart untouched.
        k_wait = AgentKernel(
            db_settings=db_settings,
            model_provider=ScriptedModelProvider(
                steps=[
                    ScriptedStep(
                        tool_calls=(
                            ToolCallBlock(
                                id="mw1",
                                name="write_note",
                                arguments={"text": "KEEP_WAIT"},
                            ),
                        ),
                        stop_reason="tool_use",
                    )
                ]
            ),
            event_bus=SessionEventBus(),
            boot_id="boot_m_wait",
            tool_registry=registry,
            write_policy=WritePolicy(prepare, apply),
            dispatcher=lambda fn: fn(),
        )
        sid_wait = k_wait.create_session(scope_id, "等待卡").id
        k_wait.submit_message(
            scope_id,
            sid_wait,
            client_request_id="rw1",
            history_generation=0,
            text="保存",
        )
        card_wait = k_wait.get_session_view(scope_id, sid_wait).pending_approval
        assert card_wait is not None and card_wait.trigger_message_id is not None
        k_wait.shutdown()

        # 2. Claim committed before write + stale queued inbox item.
        queued_jobs: list = []
        k_claim = AgentKernel(
            db_settings=db_settings,
            model_provider=ScriptedModelProvider(
                steps=[
                    ScriptedStep(
                        tool_calls=(
                            ToolCallBlock(
                                id="mc1",
                                name="write_note",
                                arguments={"text": "CLAIM_CRASH"},
                            ),
                            ToolCallBlock(
                                id="mc2",
                                name="write_note",
                                arguments={"text": "NEXT_CALL"},
                            ),
                        ),
                        stop_reason="tool_use",
                    )
                ]
            ),
            event_bus=SessionEventBus(),
            boot_id="boot_m_claim",
            tool_registry=registry,
            write_policy=WritePolicy(prepare, apply),
            dispatcher=queued_jobs.append,
        )
        sid_claim = k_claim.create_session(scope_id, "抢占中断").id
        k_claim.submit_message(
            scope_id,
            sid_claim,
            client_request_id="rc1",
            history_generation=0,
            text="保存两条",
        )
        queued_jobs.pop(0)()
        card_claim = k_claim.get_session_view(scope_id, sid_claim).pending_approval
        assert card_claim is not None and card_claim.trigger_message_id is not None
        k_claim.decide_approval(
            scope_id,
            sid_claim,
            task_id=card_claim.task_id,
            batch_message_id=card_claim.trigger_message_id,
            history_generation=0,
            approval_id=card_claim.id,
            client_request_id="dc1",
            decision="approve",
        )
        queued_jobs.clear()
        k_claim.shutdown()

        with (
            db.use_database_settings(db_settings, reject_v1=True),
            db.connect() as conn,
            conn.cursor() as cur,
        ):
            cur.execute(
                """INSERT INTO inbox (session_id, task_id, client_request_id, text, status, created_at)
                   VALUES (%s, %s, 'm_steer_1', '只看滨江MySQL', 'queued', UTC_TIMESTAMP(6))""",
                (sid_claim, card_claim.task_id),
            )
            cur.execute("DROP TRIGGER IF EXISTS fail_mysql_recovery")
            cur.execute(
                """
                CREATE TRIGGER fail_mysql_recovery
                BEFORE INSERT ON messages
                FOR EACH ROW
                BEGIN
                    IF NEW.kind = 'tool_result' THEN
                        SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'injected mysql recovery failure';
                    END IF;
                END
                """
            )
            conn.commit()

        # Real MySQL trigger fault rolls back task, approval, inbox, and message atomically.
        try:
            with pytest.raises(Exception, match="injected mysql recovery failure"):
                reconcile_v2_recovery(v2_db, boot_id="boot_m_recover")
            with (
                db.use_database_settings(db_settings, reject_v1=True),
                db.connect() as conn,
                conn.cursor() as cur,
            ):
                cur.execute(
                    "SELECT status FROM tasks WHERE id = %s", (card_claim.task_id,)
                )
                assert cur.fetchone()["status"] == "running"
                cur.execute(
                    "SELECT status FROM approvals WHERE id = %s", (card_claim.id,)
                )
                assert cur.fetchone()["status"] == "executing"
                cur.execute(
                    "SELECT status FROM inbox WHERE task_id = %s", (card_claim.task_id,)
                )
                assert cur.fetchone()["status"] == "queued"
        finally:
            with (
                db.use_database_settings(db_settings, reject_v1=True),
                db.connect() as conn,
                conn.cursor() as cur,
            ):
                cur.execute("DROP TRIGGER IF EXISTS fail_mysql_recovery")
                conn.commit()

        report = reconcile_v2_recovery(v2_db, boot_id="boot_m_recover")
        assert report.preserved_waiting_task_ids == (card_wait.task_id,)
        assert report.preserved_approval_ids == (card_wait.id,)
        assert report.interrupted_task_ids == (card_claim.task_id,)
        assert report.interrupted_approval_ids == (card_claim.id,)
        assert report.backfilled_tool_results == 2
        assert len(report.cancelled_inbox_ids) == 1

        # Second run is idempotent.
        again = reconcile_v2_recovery(v2_db, boot_id="boot_m_recover")
        assert not again.changed

        with (
            db.use_database_settings(db_settings, reject_v1=True),
            db.connect() as conn,
            conn.cursor() as cur,
        ):
            cur.execute(
                "SELECT status, text FROM inbox WHERE task_id = %s",
                (card_claim.task_id,),
            )
            assert cur.fetchone() == {"status": "cancelled", "text": "只看滨江MySQL"}
            cur.execute(
                "SELECT result_json FROM approvals WHERE id = %s", (card_claim.id,)
            )
            raw_res = cur.fetchone()["result_json"]
            parsed = json.loads(raw_res) if isinstance(raw_res, str) else raw_res
            assert parsed["needs_workspace_check"] is True

        # Continue preserved card_wait cleanly on boot_m_recover without replaying anything.
        model_after = ScriptedModelProvider(
            steps=[ScriptedStep(chunks=("MySQL续跑完成",), stop_reason="stop")]
        )
        k_after = AgentKernel(
            db_settings=db_settings,
            model_provider=model_after,
            event_bus=SessionEventBus(),
            boot_id="boot_m_recover",
            tool_registry=registry,
            write_policy=WritePolicy(prepare, apply),
            dispatcher=lambda fn: fn(),
        )
        try:
            k_after.decide_approval(
                scope_id,
                sid_wait,
                task_id=card_wait.task_id,
                batch_message_id=card_wait.trigger_message_id,
                history_generation=0,
                approval_id=card_wait.id,
                client_request_id="d_wait_ok",
                decision="approve",
            )
            assert k_after.get_session_view(scope_id, sid_wait).active_task is None
            with (
                db.use_database_settings(db_settings, reject_v1=True),
                db.connect() as conn,
                conn.cursor() as cur,
            ):
                cur.execute("SELECT body FROM recovery_notes ORDER BY id")
                assert cur.fetchall() == [{"body": "KEEP_WAIT"}]
        finally:
            k_after.shutdown()
    finally:
        with (
            db.use_database_settings(db_settings, reject_v1=True),
            db.connect() as conn,
            conn.cursor() as cur,
        ):
            cur.execute("DROP TRIGGER IF EXISTS fail_mysql_recovery")
            cur.execute("DROP TABLE IF EXISTS recovery_notes")
            storage.delete_scope_records(cur, scope_id)
            conn.commit()


def _find_lease_connection_id(db_settings: db.DatabaseSettings) -> int:
    with (
        db.use_database_settings(db_settings, reject_v1=True),
        db.connect() as conn,
        conn.cursor() as cur,
    ):
        cur.execute(
            "SELECT IS_USED_LOCK(CONCAT('rent_agent_v2.instance.', SHA1(DATABASE()))) AS owner_id"
        )
        row = cur.fetchone()
        assert row is not None and row["owner_id"] is not None
        return int(row["owner_id"])


def _kill_mysql_session(db_settings: db.DatabaseSettings, conn_id: int) -> None:
    with (
        db.use_database_settings(db_settings, reject_v1=True),
        db.connect() as conn,
        conn.cursor() as cur,
    ):
        cur.execute(f"KILL CONNECTION {int(conn_id)}")


def test_mysql_lease_keepalive_survives_idle_and_kill_fails_closed_without_stealing_new_instance(
    tmp_path,
):
    v2_db = _mysql_settings()
    initialize_v2_database(v2_db)
    db_settings = v2_db.to_database_settings()
    vec1 = V2VectorSettings(_env_file=None, chroma_path=str(tmp_path / "chroma_kill_1"))
    vec2 = V2VectorSettings(_env_file=None, chroma_path=str(tmp_path / "chroma_kill_2"))

    started = Event()
    cancelled = Event()

    class _CancelAwareProvider:
        def generate(self, request):
            raise NotImplementedError

        def stream(self, request, *, cancel_event=None):
            started.set()
            assert cancel_event is not None
            assert cancel_event.wait(timeout=5.0)
            cancelled.set()
            yield TextDeltaEvent(text="stopped_by_lease_loss")
            yield ResponseCompletedEvent(
                response=ModelResponse(
                    content=(TextBlock(text="stopped_by_lease_loss"),),
                    stop_reason="cancelled",
                )
            )

    app1 = create_v2_app(
        db_settings=v2_db,
        vector_settings=vec1,
        model_provider=_CancelAwareProvider(),
        boot_id="boot_mysql_kill_old",
        lease_keepalive_seconds=0.1,
    )
    app2 = create_v2_app(
        db_settings=v2_db,
        vector_settings=vec2,
        model_provider=ScriptedModelProvider(
            steps=[ScriptedStep(chunks=("新实例接管完成",), stop_reason="stop")]
        ),
        boot_id="boot_mysql_kill_new",
        lease_keepalive_seconds=0.1,
    )
    app3 = create_v2_app(
        db_settings=v2_db,
        vector_settings=vec2,
        model_provider=ScriptedModelProvider(),
        boot_id="boot_mysql_intruder_3",
        lease_keepalive_seconds=0.1,
    )

    c1 = TestClient(app1)
    c1.__enter__()
    c1_open = True
    try:
        # Stay idle across multiple keepalive cycles: lease must remain alive and block app2.
        sleep(0.4)
        with pytest.raises(InstanceLockError), TestClient(app2):
            pass
        assert c1.get("/api/v2/status").status_code == 200

        ws_id, sid = _create_isolated_workspace_and_session(
            c1,
            workspace_prefix="MySQL断链工作区",
            session_title="MySQL断链",
        )
        send_resp = c1.post(
            f"/api/workspaces/{ws_id}/sessions/{sid}/messages",
            json={
                "client_request_id": "req_kill_run",
                "history_generation": 0,
                "text": "长运行任务",
            },
        )
        assert send_resp.status_code == 202, send_resp.text
        assert started.wait(timeout=3.0)

        owner_conn_id = _find_lease_connection_id(db_settings)
        _kill_mysql_session(db_settings, owner_conn_id)

        # Keepalive detects loss promptly, cancels active execution, and fails closed.
        assert cancelled.wait(timeout=3.0)
        _wait_until(
            lambda: c1.get("/api/v2/status").status_code == 503,
            timeout=3.0,
        )
        for method, path in (
            ("GET", "/api/v2/status"),
            ("GET", f"/api/workspaces/{ws_id}/sessions/{sid}/events"),
            ("POST", f"/api/workspaces/{ws_id}/sessions/{sid}/messages"),
        ):
            resp = c1.request(
                method,
                path,
                json=(
                    {
                        "client_request_id": "req_after_kill",
                        "history_generation": 0,
                        "text": "旧实例不应再接单",
                    }
                    if method == "POST"
                    else None
                ),
            )
            assert resp.status_code == 503, (method, path, resp.status_code, resp.text)
            assert resp.json()["detail"]["code"] == "instance_lease_lost"

        # New instance acquires lock, reconciles cleanly, and serves new chat.
        with TestClient(app2) as c2:
            view = _get_session_view(c2, ws_id, sid)
            assert view["active_task"] is None
            sent_new = c2.post(
                f"/api/workspaces/{ws_id}/sessions/{sid}/messages",
                json={
                    "client_request_id": "req_new_owner",
                    "history_generation": 0,
                    "text": "新实例续聊",
                },
            )
            assert sent_new.status_code == 202, sent_new.text
            _wait_until(
                lambda: _get_session_view(c2, ws_id, sid)["active_task"] is None,
                timeout=3.0,
            )
            # Old instance must stay fail-closed and never re-acquire over app2.
            still_blocked = c1.post(
                f"/api/workspaces/{ws_id}/sessions/{sid}/messages",
                json={
                    "client_request_id": "req_old_retry",
                    "history_generation": 0,
                    "text": "不得覆盖",
                },
            )
            assert still_blocked.status_code == 503
            assert still_blocked.json()["detail"]["code"] == "instance_lease_lost"

            # Close app1 while app2 is active: app1 shutdown must NOT release app2's lock.
            c1.__exit__(None, None, None)
            c1_open = False

            assert c2.get("/api/v2/status").status_code == 200
            with pytest.raises(InstanceLockError), TestClient(app3):
                pass
    finally:
        if c1_open:
            c1.__exit__(None, None, None)


def test_mysql_immediate_mutating_request_fails_closed_after_kill_before_keepalive_tick(
    tmp_path,
):
    v2_db = _mysql_settings()
    initialize_v2_database(v2_db)
    db_settings = v2_db.to_database_settings()
    vec = V2VectorSettings(_env_file=None, chroma_path=str(tmp_path / "chroma_imm"))
    app1 = create_v2_app(
        db_settings=v2_db,
        vector_settings=vec,
        model_provider=ScriptedModelProvider(),
        boot_id="boot_mysql_imm_old",
        lease_keepalive_seconds=60.0,
    )
    app2 = create_v2_app(
        db_settings=v2_db,
        vector_settings=vec,
        model_provider=ScriptedModelProvider(),
        boot_id="boot_mysql_imm_new",
        lease_keepalive_seconds=60.0,
    )
    with TestClient(app1) as c1:
        ws_id, sid = _create_isolated_workspace_and_session(
            c1,
            workspace_prefix="MySQL立即拦截工作区",
            session_title="立即拦截",
        )
        owner_conn_id = _find_lease_connection_id(db_settings)
        _kill_mysql_session(db_settings, owner_conn_id)

        # Immediately send POST before the 60s keepalive tick fires.
        resp = c1.post(
            f"/api/workspaces/{ws_id}/sessions/{sid}/messages",
            json={
                "client_request_id": "req_imm_reject",
                "history_generation": 0,
                "text": "不应写入",
            },
        )
        assert resp.status_code == 503
        assert resp.json()["detail"]["code"] == "instance_lease_lost"
        # Subsequent GET also stays fail-closed.
        get_resp = c1.get(f"/api/workspaces/{ws_id}/sessions/{sid}")
        assert get_resp.status_code == 503
        assert get_resp.json()["detail"]["code"] == "instance_lease_lost"

    with TestClient(app2) as c2:
        view = _get_session_view(c2, ws_id, sid)
        assert view["messages"] == []


def test_mysql_recovery_rejects_unapprovable_waiting_and_skips_stale_generation_backfill():
    v2_db = _mysql_settings()
    initialize_v2_database(v2_db)
    db_settings = v2_db.to_database_settings()
    scope_id = "scope_mysql_recovery_anomalies"

    with (
        db.use_database_settings(db_settings, reject_v1=True),
        db.connect() as conn,
        conn.cursor() as cur,
    ):
        storage.delete_scope_records(cur, scope_id)
        conn.commit()

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="write_note",
            description="write",
            input_schema={"type": "object"},
            read_only=False,
            handler=lambda _args: (_ for _ in ()).throw(
                AssertionError("direct write forbidden")
            ),
        )
    )

    def prepare(_cur, _scope, _name, args):
        return {
            "title": f"写 {args['text']}",
            "summary": args["text"],
            "arguments": args,
            "preview": {"before": None, "after": {"content": args["text"]}},
            "preconditions": {"ok": True},
        }

    def apply(_cur, _scope, _name, args, _facts):
        return ToolExecutionResult(
            f"saved:{args['text']}", details={"status": "completed"}
        )

    def make_kernel(boot_id: str, calls: tuple[ToolCallBlock, ...]) -> AgentKernel:
        return AgentKernel(
            db_settings=db_settings,
            model_provider=ScriptedModelProvider(
                steps=[ScriptedStep(tool_calls=calls, stop_reason="tool_use")]
            ),
            event_bus=SessionEventBus(),
            boot_id=boot_id,
            tool_registry=registry,
            write_policy=WritePolicy(prepare, apply),
            dispatcher=lambda fn: fn(),
        )

    try:
        # 1. Stale generation waiting_approval + pending card.
        k1 = make_kernel(
            "boot_ma_1",
            (ToolCallBlock(id="mg1", name="write_note", arguments={"text": "G"}),),
        )
        sid_gen = k1.create_session(scope_id, "旧代次").id
        k1.submit_message(
            scope_id,
            sid_gen,
            client_request_id="rmg1",
            history_generation=0,
            text="旧代次",
        )
        card_gen = k1.get_session_view(scope_id, sid_gen).pending_approval
        assert card_gen is not None
        k1.shutdown()

        # 2. Archived session waiting_approval + pending card.
        k2 = make_kernel(
            "boot_ma_1",
            (ToolCallBlock(id="ma1", name="write_note", arguments={"text": "A"}),),
        )
        sid_arc = k2.create_session(scope_id, "已归档").id
        k2.submit_message(
            scope_id,
            sid_arc,
            client_request_id="rma1",
            history_generation=0,
            text="已归档",
        )
        card_arc = k2.get_session_view(scope_id, sid_arc).pending_approval
        assert card_arc is not None
        k2.shutdown()

        # 3. Same-scope cross-session misattached pending card.
        k3 = make_kernel(
            "boot_ma_1",
            (ToolCallBlock(id="mx1", name="write_note", arguments={"text": "X"}),),
        )
        sid_xa = k3.create_session(scope_id, "跨会话A").id
        sid_xb = k3.create_session(scope_id, "跨会话B").id
        k3.submit_message(
            scope_id,
            sid_xa,
            client_request_id="rmx1",
            history_generation=0,
            text="跨会话",
        )
        card_xa = k3.get_session_view(scope_id, sid_xa).pending_approval
        assert card_xa is not None
        k3.shutdown()

        # 4. Sequential batch at index=1 missing prior tool result.
        k4 = make_kernel(
            "boot_ma_1",
            (
                ToolCallBlock(id="ms1", name="write_note", arguments={"text": "S1"}),
                ToolCallBlock(id="ms2", name="write_note", arguments={"text": "S2"}),
            ),
        )
        sid_seq = k4.create_session(scope_id, "缺前序").id
        k4.submit_message(
            scope_id,
            sid_seq,
            client_request_id="rms1",
            history_generation=0,
            text="顺序",
        )
        card_seq1 = k4.get_session_view(scope_id, sid_seq).pending_approval
        assert card_seq1 is not None and card_seq1.trigger_message_id is not None
        k4.decide_approval(
            scope_id,
            sid_seq,
            task_id=card_seq1.task_id,
            batch_message_id=card_seq1.trigger_message_id,
            history_generation=0,
            approval_id=card_seq1.id,
            client_request_id="dms1",
            decision="approve",
        )
        card_seq2 = k4.get_session_view(scope_id, sid_seq).pending_approval
        assert card_seq2 is not None and card_seq2.tool_call_id == "ms2"
        k4.shutdown()

        with (
            db.use_database_settings(db_settings, reject_v1=True),
            db.connect() as conn,
            conn.cursor() as cur,
        ):
            cur.execute(
                "UPDATE sessions SET history_generation = 1 WHERE id = %s",
                (sid_gen,),
            )
            cur.execute(
                """INSERT INTO tasks (
                    id, session_id, history_generation, client_request_id, request_hash,
                    status, active_task_slot, boot_id, active_batch_message_id, next_tool_index,
                    step_count, stop_requested, created_at, updated_at
                ) VALUES (
                    't_mysql_gen_done', %s, 0, 'rmgd', 'hmgd',
                    'completed', NULL, 'boot_ma_1', NULL, 0,
                    1, 0, UTC_TIMESTAMP(6), UTC_TIMESTAMP(6)
                )""",
                (sid_gen,),
            )
            cur.execute(
                """INSERT INTO messages (session_id, task_id, role, kind, content_json, created_at)
                   VALUES (%s, 't_mysql_gen_done', 'assistant', 'assistant', %s, UTC_TIMESTAMP(6))""",
                (
                    sid_gen,
                    json.dumps(
                        [
                            {
                                "type": "tool_call",
                                "id": "mg_orphan",
                                "name": "write_note",
                                "arguments": {"text": "Z"},
                            }
                        ]
                    ),
                ),
            )
            orphan_batch_id = int(str(cur.lastrowid))
            cur.execute(
                """INSERT INTO approvals (
                    id, session_id, scope_id, task_id, tool_call_id, tool_name, title, summary,
                    arguments_json, status, boot_id, trigger_message_id, created_at
                ) VALUES (
                    'a_mysql_gen_orphan', %s, %s, 't_mysql_gen_done', 'mg_orphan', 'write_note',
                    '旧代次孤儿执行', 's', '{}', 'executing', 'boot_ma_1', %s, UTC_TIMESTAMP(6)
                )""",
                (sid_gen, scope_id, orphan_batch_id),
            )
            cur.execute("UPDATE sessions SET archived = 1 WHERE id = %s", (sid_arc,))
            cur.execute(
                "UPDATE approvals SET session_id = %s WHERE id = %s",
                (sid_xb, card_xa.id),
            )
            cur.execute(
                "DELETE FROM messages WHERE task_id = %s AND role = 'tool_result'",
                (card_seq2.task_id,),
            )
            conn.commit()

        report = reconcile_v2_recovery(v2_db, boot_id="boot_ma_2")
        assert report.preserved_waiting_task_ids == ()
        assert report.preserved_approval_ids == ()
        assert set(report.interrupted_task_ids) == {
            card_gen.task_id,
            card_arc.task_id,
            card_xa.task_id,
            card_seq2.task_id,
        }
        assert report.interrupted_approval_ids == ("a_mysql_gen_orphan",)
        assert set(report.cancelled_approval_ids) == {
            card_gen.id,
            card_arc.id,
            card_xa.id,
            card_seq2.id,
        }
        # 0 for stale gen + 1 for archived + 1 for cross-session + 2 for missing prior batch = 4.
        assert report.backfilled_tool_results == 4

        with (
            db.use_database_settings(db_settings, reject_v1=True),
            db.connect() as conn,
            conn.cursor() as cur,
        ):
            cur.execute(
                "SELECT COUNT(*) AS n FROM messages WHERE session_id = %s AND role = 'tool_result'",
                (sid_gen,),
            )
            assert int(str(cur.fetchone()["n"])) == 0
            cur.execute(
                "SELECT COUNT(*) AS n FROM messages WHERE task_id = %s AND role = 'tool_result'",
                (card_seq2.task_id,),
            )
            assert int(str(cur.fetchone()["n"])) == 2
            cur.execute(
                "SELECT status FROM approvals WHERE id = %s",
                ("a_mysql_gen_orphan",),
            )
            assert cur.fetchone()["status"] == "interrupted"

        again = reconcile_v2_recovery(v2_db, boot_id="boot_ma_2")
        assert not again.changed
    finally:
        with (
            db.use_database_settings(db_settings, reject_v1=True),
            db.connect() as conn,
            conn.cursor() as cur,
        ):
            storage.delete_scope_records(cur, scope_id)
            conn.commit()
