"""Opt-in integration verification against an isolated temporary MySQL 8 instance.

Run via: pwsh -File scripts/verify_v2_mysql.ps1
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Barrier, Event, Thread
from time import monotonic, sleep
from uuid import uuid4

import pymysql.cursors
import pytest
from fastapi.testclient import TestClient

from app import db
from app.agent_core import (
    KERNEL_SESSION_SCHEMA_MIGRATION,
    KERNEL_TABLES,
    AgentKernel,
    KernelCommandError,
    SessionEventBus,
    ToolRegistry,
    ToolSpec,
    WritePolicy,
    storage,
)
from app.init_db import initialize_database
from app.integrations import vector_store
from app.llm import TextBlock, TokenUsage, ToolCallBlock
from app.main import app as v1_app
from app.rental import documents, listings, memories, skills, viewings, workspaces
from app.rental.candidate_facts import CandidateFactsService, VerificationFact
from app.rental_agent import context, preference_writes
from app.rental_agent import workspaces as v2_workspaces
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.db_init import (
    V2_RENTAL_SCHEMA_MIGRATION,
    initialize_v2_database,
    reconcile_v2_startup,
)
from app.rental_agent.vectors import V2VectorSettings
from app.v2_main import create_v2_app
from tests.support.offline_v2 import make_local_embedding_client
from tests.support.scripted_model import ScriptedModelProvider, ScriptedStep
from tests.test_v2_candidate_facts import offer
from tests.test_v2_rental_context import check_candidate_order

pytestmark = pytest.mark.skipif(
    not (os.getenv("V2_TEST_MYSQL_PORT") and os.getenv("V2_TEST_MYSQL_PASSWORD")),
    reason="Requires isolated temporary MySQL env vars (use scripts/verify_v2_mysql.ps1).",
)


def _mysql_settings(name: str, *, auto_init: bool = True) -> V2DatabaseSettings:
    return V2DatabaseSettings(
        _env_file=None,
        backend="mysql",
        host=os.getenv("V2_TEST_MYSQL_HOST", "127.0.0.1"),
        port=int(os.environ["V2_TEST_MYSQL_PORT"]),
        name=name,
        user=os.getenv("V2_TEST_MYSQL_USER", "rent_agent"),
        password=os.environ["V2_TEST_MYSQL_PASSWORD"],
        auto_init=auto_init,
    )


def _seed_v1_mysql(v1_name: str, monkeypatch) -> tuple[str, str]:
    monkeypatch.setenv("RENT_DB_BACKEND", "mysql")
    monkeypatch.setenv("RENT_DB_HOST", os.getenv("V2_TEST_MYSQL_HOST", "127.0.0.1"))
    monkeypatch.setenv("RENT_DB_PORT", os.environ["V2_TEST_MYSQL_PORT"])
    monkeypatch.setenv("RENT_DB_NAME", v1_name)
    monkeypatch.setenv("RENT_DB_USER", os.getenv("V2_TEST_MYSQL_USER", "rent_agent"))
    monkeypatch.setenv("RENT_DB_PASSWORD", os.environ["V2_TEST_MYSQL_PASSWORD"])
    monkeypatch.setenv("RENT_DB_AUTO_INIT", "false")
    db.get_database_settings.cache_clear()
    initialize_database()
    with TestClient(v1_app) as client:
        ws = client.post("/api/workspaces", json={"name": "V1保留工作区"}).json()
        session = client.post(
            f"/api/workspaces/{ws['id']}/sessions", json={"title": "V1保留会话"}
        ).json()
        return ws["id"], session["id"]


def _check_read_snapshot(settings: db.DatabaseSettings, monkeypatch):
    def read_committed():
        connection = db.connect()
        with connection.cursor() as cursor:
            cursor.execute("SET SESSION TRANSACTION ISOLATION LEVEL READ COMMITTED")
        return connection

    original_index = context._candidate_index

    def insert_after_count(cursor, scope_id):
        with db.connect() as writer, writer.cursor() as cur:
            cur.execute("""INSERT INTO listings
                (id,title,city,monthly_rent_cny,source_kind,source_name,snapshot_date)
                VALUES ('late','并发写入','杭州',3000,'demo','样例','2026-01-01')""")
            writer.commit()
        return original_index(cursor, scope_id)

    with monkeypatch.context() as patch:
        patch.setattr(context, "connect", read_committed)
        patch.setattr(context, "_candidate_index", insert_after_count)
        messages = context.RentalContextPolicy(db_settings=settings).assemble_messages(
            "default", []
        )
        block = messages[1].content[0]
        assert isinstance(block, context.TextBlock)
        facts = json.loads(block.text.split("\n", 1)[1])
        assert facts["候选总数"] == 0 and facts["候选索引"] == []
    with db.connect() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM listings WHERE id='late'")
        conn.commit()


def test_mysql_v2_fresh_misconnect_restart_and_switch_back_to_v1(tmp_path, monkeypatch):
    v1_name = os.getenv("V2_TEST_MYSQL_V1_DB", "rent_agent_v1_test")
    v2_name = os.getenv("V2_TEST_MYSQL_V2_DB", "rent_agent_v2_test")
    v1_chroma = tmp_path / "chroma_v1"
    v2_chroma = tmp_path / "chroma_v2"
    monkeypatch.setenv("RENT_AGENT_CHROMA_PATH", str(v1_chroma))
    vec_settings = V2VectorSettings(_env_file=None, chroma_path=str(v2_chroma))

    # 1. Seed real V1 MySQL database.
    v1_ws_id, v1_session_id = _seed_v1_mysql(v1_name, monkeypatch)
    with db.connect() as conn, conn.cursor() as cursor:
        cursor.execute(
            "SELECT TABLE_NAME AS table_name FROM information_schema.TABLES "
            "WHERE TABLE_SCHEMA = DATABASE()"
        )
        v1_tables_before = {row["table_name"].lower() for row in cursor.fetchall()}

    # 2. Misconnecting V2 to V1 MySQL DB must fail read-only before any DDL/DML.
    misconnect = _mysql_settings(v1_name)
    for action in (
        lambda: initialize_v2_database(misconnect),
        lambda: reconcile_v2_startup(misconnect),
    ):
        with pytest.raises(db.LegacyDatabaseError) as err:
            action()
        assert err.value.code == "legacy_v1_database_detected"
        assert err.value.backend == "mysql"
        assert "agent_sessions" in err.value.markers
        assert v1_name in str(err.value)
        assert "RENT_V2_DB_NAME" in str(err.value)

    with (
        pytest.raises(db.LegacyDatabaseError, match="agent_sessions"),
        TestClient(create_v2_app(db_settings=misconnect, vector_settings=vec_settings)),
    ):
        pass

    with db.connect() as conn, conn.cursor() as cursor:
        cursor.execute(
            "SELECT TABLE_NAME AS table_name FROM information_schema.TABLES "
            "WHERE TABLE_SCHEMA = DATABASE()"
        )
        v1_tables_after = {row["table_name"].lower() for row in cursor.fetchall()}
        assert v1_tables_after == v1_tables_before
        assert "v2_schema_migrations" not in v1_tables_after

    # 3. Fresh V2 MySQL DB initialization without any old Agent tables.
    v2_settings = _mysql_settings(v2_name)
    initialize_v2_database(v2_settings)
    check_candidate_order(v2_settings.to_database_settings())
    with db.use_database_settings(v2_settings.to_database_settings(), reject_v1=True):
        with db.connect() as conn, conn.cursor() as cursor:
            cursor.execute(
                "SELECT TABLE_NAME AS table_name FROM information_schema.TABLES "
                "WHERE TABLE_SCHEMA = DATABASE()"
            )
            v2_tables = {row["table_name"].lower() for row in cursor.fetchall()}
            assert "schema_migrations" in v2_tables
            assert "v2_schema_migrations" not in v2_tables
            assert set(KERNEL_TABLES) <= v2_tables
            assert v2_tables.isdisjoint(db.V1_MARKER_TABLES)

        _check_read_snapshot(v2_settings.to_database_settings(), monkeypatch)
        # Verify transactional cascade delete rollback (both hook & MySQL trigger) and last-workspace protection.
        temp_ws = workspaces.create_workspace(
            workspaces.WorkspaceCreate(name="回滚测试区", city="杭州")
        )
        listing = listings.import_listing(
            listings.ListingInput(
                title="滨江一居", city="杭州", monthly_rent_cny=3200, min_lease_months=6
            ),
            workspace_id=temp_ws.id,
        )
        documents.save_document(
            temp_ws.id,
            "合同",
            "contract.txt",
            "contract",
            "text/plain",
            6,
            [("正文", "押一付三。")],
        )
        memories.create_memory(
            temp_ws.id,
            memories.WorkspaceMemoryCreate(category="dealbreaker", content="不要顶楼"),
        )
        skills.create_skill(
            temp_ws.id,
            skills.WorkspaceSkillCreate(
                name="核验", summary="说明", instructions="步骤"
            ),
        )
        draft = viewings.create_draft(
            viewings.CreateDraft(
                operation="create",
                listing_id=listing.id,
                slot=viewings.ViewingSlot(
                    starts_at="2030-06-05T09:00:00+08:00",
                    ends_at="2030-06-05T09:30:00+08:00",
                ),
            )
        )
        viewings.confirm_draft(draft.id)

        def fail_hook(_cursor, _workspace_id):
            raise RuntimeError("injected mysql hook failure")

        with pytest.raises(RuntimeError, match="injected mysql hook failure"):
            workspaces.delete_workspace(temp_ws.id, before_workspace_delete=fail_hook)

        with db.connect() as conn, conn.cursor() as cursor:
            cursor.execute("DROP TRIGGER IF EXISTS fail_ws_delete")
            cursor.execute(
                """
                CREATE TRIGGER fail_ws_delete
                BEFORE DELETE ON workspaces
                FOR EACH ROW
                SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'injected mysql trigger failure'
                """
            )
            conn.commit()
        try:
            with pytest.raises(Exception, match="injected mysql trigger failure"):
                workspaces.delete_workspace(temp_ws.id)
            with db.connect() as conn, conn.cursor() as cursor:
                cursor.execute(
                    "SELECT COUNT(*) AS n FROM listings WHERE workspace_id = %s",
                    (temp_ws.id,),
                )
                assert cursor.fetchone()["n"] == 1
                cursor.execute(
                    "SELECT COUNT(*) AS n FROM workspaces WHERE id = %s",
                    (temp_ws.id,),
                )
                assert cursor.fetchone()["n"] == 1
                cursor.execute(
                    "SELECT COUNT(*) AS n FROM viewing_appointments WHERE listing_id = %s",
                    (listing.id,),
                )
                assert cursor.fetchone()["n"] == 1
        finally:
            with db.connect() as conn, conn.cursor() as cursor:
                cursor.execute("DROP TRIGGER IF EXISTS fail_ws_delete")
                conn.commit()

        workspaces.delete_workspace(temp_ws.id)
        with pytest.raises(workspaces.WorkspaceError) as last_err:
            workspaces.delete_workspace("default")
        assert (last_err.value.code, last_err.value.status) == (
            "last_workspace_protected",
            409,
        )

    # 4. V2 FastAPI app lifecycle, session flow, vector isolation, and restart idempotency on MySQL.
    model = ScriptedModelProvider(steps=[ScriptedStep(chunks=("MySQL", "回复完成"))])
    with TestClient(
        create_v2_app(
            db_settings=v2_settings,
            vector_settings=vec_settings,
            model_provider=model,
        )
    ) as v2_client:
        ws = v2_client.post(
            "/api/workspaces", json={"name": "V2持久工作区", "city": "上海"}
        )
        assert ws.status_code == 201
        v2_ws_id = ws.json()["id"]
        assert (
            v2_client.post(
                f"/api/workspaces/{v2_ws_id}/documents/text",
                json={
                    "title": "押金条款",
                    "doc_type": "note",
                    "content": "押一付三写入合同。",
                },
            ).status_code
            == 201
        )
        sess = v2_client.post(
            f"/api/workspaces/{v2_ws_id}/sessions", json={"title": "MySQL会话"}
        )
        assert sess.status_code == 201
        v2_sid = sess.json()["id"]
        sent = v2_client.post(
            f"/api/workspaces/{v2_ws_id}/sessions/{v2_sid}/messages",
            json={
                "client_request_id": "req_mysql_1",
                "history_generation": 0,
                "text": "你好MySQL",
            },
        )
        assert sent.status_code == 202
        dup = v2_client.post(
            f"/api/workspaces/{v2_ws_id}/sessions/{v2_sid}/messages",
            json={
                "client_request_id": "req_mysql_1",
                "history_generation": 0,
                "text": "你好MySQL",
            },
        )
        assert dup.status_code == 200 and dup.json()["deduplicated"] is True
        conflict = v2_client.post(
            f"/api/workspaces/{v2_ws_id}/sessions/{v2_sid}/messages",
            json={
                "client_request_id": "req_mysql_1",
                "history_generation": 0,
                "text": "异内容冲突",
            },
        )
        assert conflict.status_code == 409
        deadline = monotonic() + 5.0
        while monotonic() < deadline:
            if (
                v2_client.get(f"/api/workspaces/{v2_ws_id}/sessions/{v2_sid}").json()[
                    "active_task"
                ]
                is None
            ):
                break
            sleep(0.02)
        ws_by_id = {w["id"]: w for w in v2_client.get("/api/workspaces").json()}
        assert ws_by_id[v2_ws_id]["session_count"] == 1
        # Remove default so restart proves deleted default is not resurrected.
        assert v2_client.delete("/api/workspaces/default").status_code == 200

    initialize_v2_database(v2_settings)
    migrations = reconcile_v2_startup(v2_settings)
    assert [(m["version"], m["name"]) for m in migrations] == [
        (V2_RENTAL_SCHEMA_MIGRATION.version, V2_RENTAL_SCHEMA_MIGRATION.name),
        (
            KERNEL_SESSION_SCHEMA_MIGRATION.version,
            KERNEL_SESSION_SCHEMA_MIGRATION.name,
        ),
        (3, "candidate_write_order"),
        (4, "candidate_source_verification"),
        (5, "session_rewind_receipt"),
        (6, "compaction_usage_ledger"),
    ]

    with TestClient(
        create_v2_app(db_settings=v2_settings, vector_settings=vec_settings)
    ) as v2_client:
        status = v2_client.get("/api/v2/status").json()
        assert status["db_backend"] == "mysql"
        assert status["db_target"] == v2_name
        listed = v2_client.get("/api/workspaces").json()
        assert [row["id"] for row in listed] == [v2_ws_id]
        reloaded = v2_client.get(f"/api/workspaces/{v2_ws_id}/sessions/{v2_sid}").json()
        assert len(reloaded["messages"]) == 2
        assert reloaded["messages"][1]["content"] == [
            {"type": "text", "text": "MySQL回复完成"}
        ]
        assert len(v2_client.get(f"/api/workspaces/{v2_ws_id}/documents").json()) == 1
        with vector_store.index_client(str(v2_chroma)) as client:
            names = [c.name for c in client.list_collections()]
            assert any(v2_ws_id in name for name in names)
        assert v2_client.delete(f"/api/workspaces/{v2_ws_id}").status_code == 409

    # 4b. Verify workspace delete cascades all 7 kernel tables atomically on MySQL.
    with TestClient(
        create_v2_app(db_settings=v2_settings, vector_settings=vec_settings)
    ) as v2_client:
        ephemeral = v2_client.post(
            "/api/workspaces", json={"name": "临时级联区", "city": "杭州"}
        ).json()
        e_sid = v2_client.post(
            f"/api/workspaces/{ephemeral['id']}/sessions", json={"title": "级联"}
        ).json()["id"]
        with db.use_database_settings(
            v2_settings.to_database_settings(), reject_v1=True
        ):
            with db.connect() as conn, conn.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO approvals (
                        id, session_id, scope_id, task_id, tool_call_id, tool_name,
                        title, summary, arguments_json, status, boot_id, created_at
                    ) VALUES ('mysql_appr_1', %s, %s, 't_1', 'c_1', 'save', '保存', '说明', '{}', 'pending', 'b1', UTC_TIMESTAMP(6))
                    """,
                    (e_sid, ephemeral["id"]),
                )
                conn.commit()
            assert (
                storage.record_compaction_usage_event(
                    v2_settings.to_database_settings(),
                    call_id=f"mysql_cascade_usage_{uuid4().hex[:8]}",
                    scope_id=ephemeral["id"],
                    session_id=e_sid,
                    task_id="t_1",
                    history_generation=0,
                    reason="preventive",
                    outcome="failed",
                    detail_reason="cascade_probe",
                    usage=TokenUsage(input_tokens=12, output_tokens=4, total_tokens=16),
                )
                is True
            )
            ws_rows = {w["id"]: w for w in v2_client.get("/api/workspaces").json()}
            assert ws_rows[ephemeral["id"]]["session_count"] == 1
            assert ws_rows[ephemeral["id"]]["pending_count"] == 1
            with db.connect() as conn, conn.cursor() as cursor:
                cursor.execute("DROP TRIGGER IF EXISTS fail_ws_kernel_delete")
                cursor.execute(
                    """
                    CREATE TRIGGER fail_ws_kernel_delete
                    BEFORE DELETE ON workspaces
                    FOR EACH ROW
                    SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'injected kernel rollback'
                    """
                )
                conn.commit()
            try:
                failed_del = v2_client.delete(f"/api/workspaces/{ephemeral['id']}")
                assert failed_del.status_code == 503
                assert failed_del.json()["detail"]["code"] == "database_unavailable"
                with db.connect() as conn, conn.cursor() as cursor:
                    cursor.execute(
                        "SELECT COUNT(*) AS n FROM sessions WHERE scope_id = %s",
                        (ephemeral["id"],),
                    )
                    assert cursor.fetchone()["n"] == 1
                    cursor.execute(
                        "SELECT COUNT(*) AS n FROM approvals WHERE scope_id = %s",
                        (ephemeral["id"],),
                    )
                    assert cursor.fetchone()["n"] == 1
                    cursor.execute(
                        "SELECT COUNT(*) AS n FROM compaction_usage_events WHERE session_id = %s",
                        (e_sid,),
                    )
                    assert cursor.fetchone()["n"] == 1
            finally:
                with db.connect() as conn, conn.cursor() as cursor:
                    cursor.execute("DROP TRIGGER IF EXISTS fail_ws_kernel_delete")
                    conn.commit()
            assert (
                v2_client.delete(f"/api/workspaces/{ephemeral['id']}").status_code
                == 200
            )
            with db.connect() as conn, conn.cursor() as cursor:
                cursor.execute(
                    "SELECT COUNT(*) AS n FROM sessions WHERE scope_id = %s",
                    (ephemeral["id"],),
                )
                assert cursor.fetchone()["n"] == 0
                cursor.execute(
                    "SELECT COUNT(*) AS n FROM approvals WHERE scope_id = %s",
                    (ephemeral["id"],),
                )
                assert cursor.fetchone()["n"] == 0
                for table in (
                    "tasks",
                    "messages",
                    "inbox",
                    "compactions",
                    "compaction_usage_events",
                ):
                    cursor.execute(
                        f"SELECT COUNT(*) AS n FROM {table} WHERE session_id = %s",
                        (e_sid,),
                    )
                    assert cursor.fetchone()["n"] == 0

    # 5. Switch back to V1 formal entrypoint on untouched V1 MySQL DB.
    with TestClient(v1_app) as v1_client:
        listed = {row["id"]: row for row in v1_client.get("/api/workspaces").json()}
        assert v1_ws_id in listed and listed[v1_ws_id]["session_count"] == 1
        sessions = v1_client.get(f"/api/workspaces/{v1_ws_id}/sessions").json()
        assert [s["id"] for s in sessions] == [v1_session_id]


def test_mysql_v1_guard_detects_agent_runtime_settings_only_and_clears_snapshot(
    monkeypatch,
):
    v2_name = os.getenv("V2_TEST_MYSQL_V2_DB", "rent_agent_v2_test")
    v2_settings = _mysql_settings(v2_name)
    initialize_v2_database(v2_settings)

    # 1. Detection read in connect(reject_v1=True) must not leave a stale InnoDB snapshot.
    with (
        db.use_database_settings(v2_settings.to_database_settings(), reject_v1=True),
        db.connect() as reader_conn,
    ):
        with db.connect() as writer_conn, writer_conn.cursor() as writer_cur:
            writer_cur.execute(
                "INSERT INTO workspaces (id, name, preferences_text) "
                "VALUES ('snap_probe', '快照新工作区', '')"
            )
            writer_conn.commit()
        try:
            with reader_conn.cursor() as reader_cur:
                reader_cur.execute(
                    "SELECT name FROM workspaces WHERE id = 'snap_probe'"
                )
                assert reader_cur.fetchone() == {"name": "快照新工作区"}
        finally:
            with db.connect() as cleanup_conn, cleanup_conn.cursor() as cur:
                cur.execute("DELETE FROM workspaces WHERE id = 'snap_probe'")
                cleanup_conn.commit()

    # 2. A DB containing ONLY agent_runtime_settings must be rejected read-only with db name.
    with (
        db.use_database_settings(v2_settings.to_database_settings(), reject_v1=False),
        db.connect() as conn,
        conn.cursor() as cursor,
    ):
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS agent_runtime_settings (
                id VARCHAR(32) PRIMARY KEY,
                context_tokens INT UNSIGNED NULL
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        )
        conn.commit()
    try:
        with pytest.raises(db.LegacyDatabaseError) as err:
            reconcile_v2_startup(v2_settings)
        assert "agent_runtime_settings" in err.value.markers
        assert v2_name in str(err.value)
        assert "RENT_V2_DB_NAME" in str(err.value)
    finally:
        with (
            db.use_database_settings(
                v2_settings.to_database_settings(), reject_v1=False
            ),
            db.connect() as conn,
            conn.cursor() as cursor,
        ):
            cursor.execute("DROP TABLE IF EXISTS agent_runtime_settings")
            conn.commit()


def test_mysql_session_delete_race_snapshot_and_concurrent_submit(
    tmp_path, monkeypatch
):
    v2_name = os.getenv("V2_TEST_MYSQL_V2_DB", "rent_agent_v2_test")
    v2_settings = _mysql_settings(v2_name)
    vec_settings = V2VectorSettings(
        _env_file=None, chroma_path=str(tmp_path / "chroma")
    )
    initialize_v2_database(v2_settings)
    db_settings = v2_settings.to_database_settings()

    # 1. create_session vs delete_workspace interleaving leaves zero orphan sessions on MySQL.
    with TestClient(
        create_v2_app(db_settings=v2_settings, vector_settings=vec_settings)
    ) as client:
        ws_id = client.post("/api/workspaces", json={"name": "MySQL竞态区"}).json()[
            "id"
        ]
        real_require = workspaces.require_workspace
        delete_started = Event()
        delete_done = Event()
        delete_errors: list[Exception] = []
        hook_active = True

        def hooked_require(cursor, workspace_id, *, lock=None):
            nonlocal hook_active
            row = real_require(cursor, workspace_id, lock=lock)
            if hook_active and workspace_id == ws_id:
                hook_active = False

                def run_delete():
                    delete_started.set()
                    try:
                        with db.use_database_settings(db_settings, reject_v1=True):
                            v2_workspaces.delete_workspace(
                                ws_id, chroma_path=tmp_path / "chroma"
                            )
                    except Exception as exc:
                        delete_errors.append(exc)
                    finally:
                        delete_done.set()

                Thread(target=run_delete, daemon=True).start()
                assert delete_started.wait(timeout=2)
                delete_done.wait(timeout=0.15)
            return row

        monkeypatch.setattr(workspaces, "require_workspace", hooked_require)
        created = client.post(
            f"/api/workspaces/{ws_id}/sessions", json={"title": "MySQL不留孤儿"}
        )
        assert delete_done.wait(timeout=5)
        assert not delete_errors
        assert created.status_code == 201
        monkeypatch.setattr(workspaces, "require_workspace", real_require)

        with (
            db.use_database_settings(db_settings, reject_v1=True),
            db.connect() as conn,
            conn.cursor() as cursor,
        ):
            cursor.execute(
                "SELECT COUNT(*) AS n FROM workspaces WHERE id = %s", (ws_id,)
            )
            assert cursor.fetchone()["n"] == 0
            cursor.execute(
                "SELECT COUNT(*) AS n FROM sessions WHERE scope_id = %s", (ws_id,)
            )
            assert cursor.fetchone()["n"] == 0

    # 2. Real concurrent same-ID and different-ID submit_message execute once on MySQL,
    #    and read_session_snapshot_data sees a consistent InnoDB snapshot.
    started1 = Event()
    release1 = Event()
    started2 = Event()
    release2 = Event()
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                chunks=("MySQL第一轮",),
                started_event=started1,
                wait_event=release1,
            ),
            ScriptedStep(
                chunks=("MySQL第二轮",),
                started_event=started2,
                wait_event=release2,
            ),
        ]
    )
    kernel = AgentKernel(
        db_settings=db_settings,
        model_provider=model,
        event_bus=SessionEventBus(),
        boot_id="boot_mysql_conc",
    )
    try:
        sess = kernel.create_session("scope_mysql_conc", title="MySQL并发测试")
        barrier1 = Barrier(5)

        def send_same(_idx: int):
            barrier1.wait(timeout=3)
            return kernel.submit_message(
                "scope_mysql_conc",
                sess.id,
                client_request_id="mysql_same_id",
                history_generation=0,
                text="并发同ID",
            )

        with ThreadPoolExecutor(max_workers=5) as pool:
            same_results = list(pool.map(send_same, range(5)))

        assert started1.wait(timeout=2)
        assert sum(not r.deduplicated for r in same_results) == 1
        assert sum(r.deduplicated for r in same_results) == 4
        assert len({r.task.id for r in same_results}) == 1
        assert model.call_count == 1
        task1_id = same_results[0].task.id

        # Mid-snapshot commit must stay invisible to the active consistent read view,
        # even when the reader connection's SESSION isolation is READ COMMITTED.
        real_connect = storage.connect
        real_execute = pymysql.cursors.DictCursor.execute
        real_close = pymysql.connections.Connection.close
        triggered = False
        commit_done = Event()
        reader_conn_id: int | None = None
        iso_before_snapshot: str | None = None
        iso_after_snapshot: str | None = None
        global_iso_before: str | None = None
        global_iso_after: str | None = None
        post_snapshot_status: str | None = None

        def rc_connect():
            nonlocal reader_conn_id, iso_before_snapshot, global_iso_before
            conn = real_connect()
            if reader_conn_id is None:
                reader_conn_id = id(conn)
                assert not isinstance(conn, db.SqliteConnection)
                with conn.cursor() as iso_cur:
                    real_execute(
                        iso_cur, "SELECT @@global.transaction_isolation AS iso"
                    )
                    global_iso_before = str(iso_cur.fetchone()["iso"])
                    real_execute(
                        iso_cur,
                        "SET SESSION TRANSACTION ISOLATION LEVEL READ COMMITTED",
                    )
                    real_execute(
                        iso_cur, "SELECT @@session.transaction_isolation AS iso"
                    )
                    iso_before_snapshot = str(iso_cur.fetchone()["iso"])
                conn.rollback()
            return conn

        def hooked_close(self):
            nonlocal iso_after_snapshot, global_iso_after, post_snapshot_status
            if id(self) == reader_conn_id:
                with self.cursor() as iso_cur:
                    real_execute(
                        iso_cur, "SELECT @@session.transaction_isolation AS iso"
                    )
                    iso_after_snapshot = str(iso_cur.fetchone()["iso"])
                    real_execute(
                        iso_cur, "SELECT @@global.transaction_isolation AS iso"
                    )
                    global_iso_after = str(iso_cur.fetchone()["iso"])
                    real_execute(
                        iso_cur,
                        "SELECT status FROM tasks WHERE id = %s",
                        (task1_id,),
                    )
                    row = iso_cur.fetchone()
                    post_snapshot_status = str(row["status"]) if row else None
                self.rollback()
            return real_close(self)

        def hooked_execute(self, query, args=None):
            nonlocal triggered
            result = real_execute(self, query, args)
            if (
                not triggered
                and isinstance(query, str)
                and "SELECT id, role, kind FROM messages" in query
            ):
                triggered = True
                release1.set()
                deadline = monotonic() + 5.0
                while monotonic() < deadline:
                    with (
                        db.use_database_settings(db_settings, reject_v1=True),
                        real_connect() as check_conn,
                        check_conn.cursor() as check_cur,
                    ):
                        check_cur.execute(
                            "SELECT status FROM tasks WHERE id = %s",
                            (task1_id,),
                        )
                        row = check_cur.fetchone()
                        if row and row["status"] == "completed":
                            commit_done.set()
                            break
                    sleep(0.01)
                assert commit_done.is_set()
            return result

        monkeypatch.setattr(storage, "connect", rc_connect)
        monkeypatch.setattr(pymysql.cursors.DictCursor, "execute", hooked_execute)
        monkeypatch.setattr(pymysql.connections.Connection, "close", hooked_close)
        try:
            snap = storage.read_session_snapshot_data(
                db_settings, "scope_mysql_conc", sess.id
            )
        finally:
            monkeypatch.setattr(storage, "connect", real_connect)
            monkeypatch.setattr(pymysql.cursors.DictCursor, "execute", real_execute)
            monkeypatch.setattr(pymysql.connections.Connection, "close", real_close)
        assert triggered and commit_done.is_set()
        assert iso_before_snapshot == "READ-COMMITTED"
        assert iso_after_snapshot == "READ-COMMITTED"
        assert global_iso_after == global_iso_before
        assert post_snapshot_status == "completed"
        assert len(snap.messages) == 1
        assert snap.active_task is not None and snap.active_task.id == task1_id

        barrier2 = Barrier(5)

        def send_diff(idx: int):
            barrier2.wait(timeout=3)
            try:
                return (
                    "ok",
                    kernel.submit_message(
                        "scope_mysql_conc",
                        sess.id,
                        client_request_id=f"mysql_diff_{idx}",
                        history_generation=0,
                        text=f"并发不同ID-{idx}",
                    ),
                )
            except KernelCommandError as err:
                return ("err", (err.status, err.code))

        with ThreadPoolExecutor(max_workers=5) as pool:
            outcomes = list(pool.map(send_diff, range(5)))

        assert started2.wait(timeout=2)
        assert sum(kind == "ok" for kind, _ in outcomes) == 1
        assert [p for kind, p in outcomes if kind == "err"] == [
            (409, "active_task_exists")
        ] * 4
        assert model.call_count == 2
        release2.set()
        deadline = monotonic() + 5.0
        while monotonic() < deadline:
            if kernel.get_session_view("scope_mysql_conc", sess.id).active_task is None:
                break
            sleep(0.01)
        assert kernel.get_session_view("scope_mysql_conc", sess.id).active_task is None
    finally:
        release1.set()
        release2.set()
        kernel.shutdown()
        with (
            db.use_database_settings(db_settings, reject_v1=True),
            db.connect() as cleanup_conn,
            cleanup_conn.cursor() as cleanup_cur,
        ):
            storage.delete_scope_records(cleanup_cur, "scope_mysql_conc")
            cleanup_conn.commit()


def test_mysql_case_sensitive_request_and_session_ids():
    v2_name = os.getenv("V2_TEST_MYSQL_V2_DB", "rent_agent_v2_test")
    v2_settings = _mysql_settings(v2_name)
    initialize_v2_database(v2_settings)
    db_settings = v2_settings.to_database_settings()

    with (
        db.use_database_settings(db_settings, reject_v1=True),
        db.connect() as conn,
        conn.cursor() as cursor,
    ):
        placeholders = ", ".join(["%s"] * len(KERNEL_TABLES))
        cursor.execute(
            f"""
            SELECT TABLE_NAME AS table_name, TABLE_COLLATION AS table_collation
            FROM information_schema.TABLES
            WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME IN ({placeholders})
            """,
            KERNEL_TABLES,
        )
        collations = {
            str(row["table_name"]).lower(): str(row["table_collation"])
            for row in cursor.fetchall()
        }
        assert collations == {table: "utf8mb4_bin" for table in KERNEL_TABLES}

    def wait_idle(kernel: AgentKernel, scope_id: str, session_id: str) -> None:
        deadline = monotonic() + 5.0
        while monotonic() < deadline:
            if kernel.get_session_view(scope_id, session_id).active_task is None:
                return
            sleep(0.01)
        raise AssertionError("Timed out waiting for task completion")

    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(chunks=("第一次回复",)),
            ScriptedStep(chunks=("第二次回复",)),
            ScriptedStep(chunks=("第三次回复",)),
        ]
    )
    kernel = AgentKernel(
        db_settings=db_settings,
        model_provider=model,
        event_bus=SessionEventBus(),
        boot_id="boot_mysql_case",
    )
    scope_id = "scope_mysql_case"
    try:
        sess = kernel.create_session(scope_id, title="大小写敏感性测试")
        wrong_case_sid = sess.id.upper()
        assert wrong_case_sid != sess.id

        # Different-case session_id must not read or mutate the original session.
        for op in (
            lambda: kernel.get_session_view(scope_id, wrong_case_sid),
            lambda: storage.ensure_session_writable(
                db_settings, scope_id, wrong_case_sid
            ),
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

        r1 = kernel.submit_message(
            scope_id,
            sess.id,
            client_request_id="Req_Case_Alpha",
            history_generation=0,
            text="同一内容",
        )
        wait_idle(kernel, scope_id, sess.id)

        # Case-only change in client_request_id with identical content must start a new task.
        r2 = kernel.submit_message(
            scope_id,
            sess.id,
            client_request_id="req_case_alpha",
            history_generation=0,
            text="同一内容",
        )
        wait_idle(kernel, scope_id, sess.id)
        assert not r2.deduplicated
        assert r2.task.id != r1.task.id
        assert r2.task.client_request_id == "req_case_alpha"

        # Case-only change with different content must not collide as request_id_conflict.
        r3 = kernel.submit_message(
            scope_id,
            sess.id,
            client_request_id="REQ_CASE_ALPHA",
            history_generation=0,
            text="不同内容",
        )
        wait_idle(kernel, scope_id, sess.id)
        assert not r3.deduplicated
        assert r3.task.id not in {r1.task.id, r2.task.id}
        assert model.call_count == 3
        assert len(kernel.get_session_view(scope_id, sess.id).messages) == 6
    finally:
        kernel.shutdown()
        with (
            db.use_database_settings(db_settings, reject_v1=True),
            db.connect() as cleanup_conn,
            cleanup_conn.cursor() as cleanup_cur,
        ):
            storage.delete_scope_records(cleanup_cur, scope_id)
            cleanup_conn.commit()


@pytest.mark.parametrize(
    ("case", "expected_budget", "status"),
    [
        ("concurrent_memory", 4500, "completed"),
        ("budget", 4000, "completed"),
        ("manual_edit", 4200, "failed"),
        ("receipt_failure", 4500, "failed"),
    ],
)
def test_mysql_approval_resume(case, expected_budget, status):
    config = _mysql_settings(os.getenv("V2_TEST_MYSQL_V2_DB", "rent_agent_v2_test"))
    initialize_v2_database(config)
    settings = config.to_database_settings()
    with db.use_database_settings(settings, reject_v1=True):
        workspace = workspaces.create_workspace(
            workspaces.WorkspaceCreate(
                name="审批事务", city="杭州", max_monthly_rent_cny=4500
            )
        )
        _check_approval_resume(settings, workspace.id, case, expected_budget, status)


def _check_approval_resume(settings, scope, case, expected_budget, status):
    memory = case == "concurrent_memory"
    name = preference_writes.RECORD if memory else preference_writes.UPDATE
    args = (
        {"content": "不住一楼", "category": "dealbreaker"}
        if memory
        else {"max_monthly_rent_cny": 4000}
    )
    call = ToolCallBlock(id="mysql_write", name=name, arguments=args)
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name,
            "审批写入",
            preference_writes.WRITE_SCHEMAS[name],
            False,
            lambda _: pytest.fail("unapproved write"),
        )
    )
    applied = []

    def write(cursor, workspace_id, tool, arguments, preconditions):
        result = preference_writes.apply_approved_write(
            cursor, workspace_id, tool, arguments, preconditions
        )
        # Observe the transaction before the receipt insert can roll it back.
        applied.append(
            workspaces.require_workspace(cursor, workspace_id)["max_monthly_rent_cny"]
        )
        return result

    def build(model):
        return AgentKernel(
            db_settings=settings,
            model_provider=model,
            context_policy=context.RentalContextPolicy(db_settings=settings),
            tool_registry=registry,
            write_policy=WritePolicy(
                preference_writes.prepare_write,
                write,
                lock_scope=lambda cur, ws: workspaces.require_workspace(
                    cur, ws, lock="update"
                ),
            ),
            dispatcher=lambda run: run(),
        )

    first = build(
        ScriptedModelProvider(
            steps=[ScriptedStep(tool_calls=(call,), stop_reason="tool_use")]
        )
    )
    try:
        sid = first.create_session(scope).id
        first.submit_message(
            scope,
            sid,
            client_request_id="prompt",
            history_generation=0,
            text="记住不住一楼" if memory else "月租上限改为4000",
        )
        pending = first.get_session_view(scope, sid).pending_approval
        assert pending is not None and not applied
    finally:
        first.shutdown()

    model = ScriptedModelProvider(steps=[ScriptedStep(chunks=("已核对",))])
    kernel = build(model)
    try:
        card = kernel.get_session_view(scope, sid).pending_approval
        assert card is not None and card.id == pending.id
        batch_id = card.trigger_message_id
        assert batch_id is not None

        def approve(request_id):
            return kernel.decide_approval(
                scope,
                sid,
                task_id=card.task_id,
                batch_message_id=batch_id,
                history_generation=0,
                approval_id=card.id,
                client_request_id=request_id,
                decision="approve",
            ).status

        if memory:
            gate = Barrier(2)

            def compete(request_id):
                gate.wait(timeout=5)
                try:
                    return approve(request_id)
                except KernelCommandError as exc:
                    assert exc.status == 409
                    return exc.code

            with ThreadPoolExecutor(2) as pool:
                assert sorted(pool.map(compete, ["a", "b"])) == [
                    "approval_conflict",
                    "executing",
                ]
            assert [m.content for m in memories.list_memories(scope)] == ["不住一楼"]
        elif case == "receipt_failure":
            with db.connect() as conn, conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TRIGGER reject_success BEFORE INSERT ON messages FOR EACH ROW
                    BEGIN
                        IF NEW.session_id = %s AND NEW.kind = 'tool_result'
                           AND JSON_UNQUOTE(JSON_EXTRACT(NEW.details_json, '$.status')) = 'completed'
                        THEN SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'reject success receipt';
                        END IF;
                    END
                """,
                    (sid,),
                )
            try:
                assert approve("click") == "executing"
            finally:
                with db.connect() as conn, conn.cursor() as cur:
                    cur.execute("DROP TRIGGER reject_success")
        else:
            if case == "manual_edit":
                workspaces.update_workspace(
                    scope, workspaces.WorkspaceUpdate(max_monthly_rent_cny=4200)
                )
            assert approve("click") == "executing"

        assert applied == ([] if case == "manual_edit" else [4500 if memory else 4000])
        with db.connect() as conn, conn.cursor() as cur:
            assert (
                workspaces.require_workspace(cur, scope)["max_monthly_rent_cny"]
                == expected_budget
            )
        view = kernel.get_session_view(scope, sid)
        assert view.active_task is view.pending_approval is None
        assert [(c.id, c.status) for c in view.approval_history] == [(card.id, status)]
        (receipt,) = [msg for msg in view.messages if msg.kind == "tool_result"]
        assert receipt.task_id == card.task_id and receipt.details is not None
        assert receipt.details["tool_call_id"] == call.id
        assert receipt.details["status"] == status
        assert receipt.details["is_error"] is (status == "failed")
        assert (
            view.messages[-1].task_id == card.task_id
            and view.messages[-1].role == "assistant"
        )
        (request,) = model.requests
        (facts,) = [
            json.loads(block.text.split("\n", 1)[1])
            for msg in request.messages
            for block in msg.content
            if isinstance(block, TextBlock)
            and block.text.startswith("【最新动态工作区】\n")
        ]
        assert facts["长期条件"]["max_monthly_rent_cny"] == expected_budget
        if memory:
            assert facts["硬性雷区"] == ["不住一楼"]
    finally:
        kernel.shutdown()


def test_mysql_batch_save_savepoints_rollback_and_import_layers(tmp_path):
    from datetime import UTC, date, datetime

    from pydantic import HttpUrl

    from app.rental_agent import approval_setup, listing_writes

    v2_name = os.getenv("V2_TEST_MYSQL_V2_DB", "rent_agent_v2_test")
    v2_settings = _mysql_settings(v2_name)
    initialize_v2_database(v2_settings)
    db_settings = v2_settings.to_database_settings()

    with db.use_database_settings(db_settings, reject_v1=True):
        ws = workspaces.create_workspace(
            workspaces.WorkspaceCreate(
                name="MySQL批量保存测试区",
                city="杭州",
                max_monthly_rent_cny=4500,
                lease_months=6,
            )
        )
        scope = ws.id
        now = datetime(2026, 12, 16, 4, 0, tzinfo=UTC)
        snap_date = date(2026, 12, 16)
        offers = [
            listings.Listing(
                id=f"m_{ch}",
                title=f"MySQL房源{ch}",
                city="杭州",
                district="滨江区",
                monthly_rent_cny=3600 + idx * 100,
                min_lease_months=6,
                address=f"滨江区路{idx}号",
                source_kind="external",
                source_name="示例公寓",
                snapshot_date=snap_date,
                external_source=listings.ExternalSource(
                    provider="guanyu",
                    reference=f"mysql_ref_{ch}",
                    url=HttpUrl(f"https://example.invalid/mysql/{ch}"),
                    queried_at=now,
                    rent_from_cny=3600 + idx * 100,
                    rent_to_cny=3600 + idx * 100,
                    matched_keyword="地铁",
                ),
            )
            for idx, ch in enumerate(("A", "B", "C"))
        ]
        by_id: dict[str, dict[str, object]] = {}
        for rec in offers:
            dump = rec.model_dump(mode="json")
            by_id[listings.compute_snapshot_id(scope, dump)] = dump
        sids = list(by_id)

        def seed_and_call(
            case_name: str, *, fail_refs: set[str], trigger_sql: str | None = None
        ):
            sid = storage.create_session(db_settings, scope, f"mysql-{case_name}").id
            with db.connect() as conn, conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO messages (
                        session_id, task_id, role, kind, content_json, structured_json, created_at
                    ) VALUES (%s, %s, 'tool_result', 'tool_result', '[]', %s, UTC_TIMESTAMP(6))
                    """,
                    (
                        sid,
                        f"t_{case_name}",
                        json.dumps(
                            {
                                "scope": "platform",
                                "workspace_id": scope,
                                "platform_snapshots_by_id": by_id,
                            },
                            ensure_ascii=False,
                        ),
                    ),
                )
                conn.commit()

            def saver(listing, *, workspace_id, transaction=None):
                saved = listings.save_external_listing(
                    listing, workspace_id=workspace_id, transaction=transaction
                )
                if (
                    listing.external_source is not None
                    and listing.external_source.reference in fail_refs
                ):
                    raise listings.RecoverableListingSaveError(
                        "mysql_biz_fail", f"{listing.title} 业务校验失败"
                    )
                return saved

            ctx = storage.WriteContext(
                session_id=sid,
                task_id=f"t_{case_name}",
                batch_message_id=1,
                decision="approve",
                decision_options={"selected_snapshot_ids": sids},
            )
            with db.connect() as conn, conn.cursor() as cur:
                card = listing_writes.prepare_listing_write(
                    cur,
                    scope,
                    listing_writes.SAVE_EXTERNAL,
                    {"snapshot_ids": sids},
                    ctx,
                )
                if trigger_sql:
                    cur.execute(trigger_sql)
                conn.commit()
            try:
                with db.connect() as conn, conn.cursor() as cur:
                    res = listing_writes.apply_listing_write(
                        cur,
                        scope,
                        listing_writes.SAVE_EXTERNAL,
                        card["arguments"],
                        card["preconditions"],
                        ctx,
                        save_listing=saver,
                    )
                    conn.commit()
                    return res
            finally:
                if trigger_sql:
                    with db.connect() as conn, conn.cursor() as cur:
                        cur.execute("DROP TRIGGER IF EXISTS fail_mysql_listing_db")
                        conn.commit()

        # 1. Partial success: A and C committed, B rolled back by MySQL InnoDB savepoint.
        partial = seed_and_call("partial", fail_refs={"mysql_ref_B"})
        assert partial.is_error is False
        assert partial.continue_batch is False
        assert partial.details is not None
        assert partial.details["outcome"] == "partial_success"
        assert [i["status"] for i in partial.details["items"]] == [
            "saved",
            "failed",
            "saved",
        ]
        assert {r.title for r in listings.list_listings(workspace_id=scope)} == {
            "MySQL房源A",
            "MySQL房源C",
        }
        with db.connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) AS n FROM candidate_recency WHERE listing_id IN (SELECT id FROM listings WHERE workspace_id=%s)",
                (scope,),
            )
            assert cur.fetchone()["n"] == 2

        # 2. DB trigger failure rolls back the entire outer transaction (zero extra listings saved).
        ws_rb = workspaces.create_workspace(
            workspaces.WorkspaceCreate(name="MySQL全回滚测试区", city="杭州")
        ).id
        by_id_rb: dict[str, dict[str, object]] = {}
        for rec in offers:
            dump = rec.model_dump(mode="json")
            by_id_rb[listings.compute_snapshot_id(ws_rb, dump)] = dump
        sids_rb = list(by_id_rb)
        sid_rb = storage.create_session(db_settings, ws_rb, "mysql-rb").id
        with db.connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO messages (
                    session_id, task_id, role, kind, content_json, structured_json, created_at
                ) VALUES (%s, 't_rb', 'tool_result', 'tool_result', '[]', %s, UTC_TIMESTAMP(6))
                """,
                (
                    sid_rb,
                    json.dumps(
                        {
                            "scope": "platform",
                            "workspace_id": ws_rb,
                            "platform_snapshots_by_id": by_id_rb,
                        },
                        ensure_ascii=False,
                    ),
                ),
            )
            cur.execute("DROP TRIGGER IF EXISTS fail_mysql_listing_db")
            cur.execute(
                """
                CREATE TRIGGER fail_mysql_listing_db
                BEFORE INSERT ON listings FOR EACH ROW
                BEGIN
                    IF NEW.workspace_id = %s AND NEW.title = 'MySQL房源B'
                    THEN SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'mysql db failure';
                    END IF;
                END
                """,
                (ws_rb,),
            )
            conn.commit()
        try:
            ctx_rb = storage.WriteContext(
                session_id=sid_rb,
                task_id="t_rb",
                batch_message_id=1,
                decision="approve",
                decision_options={"selected_snapshot_ids": sids_rb},
            )
            with db.connect() as conn, conn.cursor() as cur:
                card_rb = listing_writes.prepare_listing_write(
                    cur,
                    ws_rb,
                    listing_writes.SAVE_EXTERNAL,
                    {"snapshot_ids": sids_rb},
                    ctx_rb,
                )
            with (
                pytest.raises(Exception, match="mysql db failure"),
                db.connect() as conn,
                conn.cursor() as cur,
            ):
                listing_writes.apply_listing_write(
                    cur,
                    ws_rb,
                    listing_writes.SAVE_EXTERNAL,
                    card_rb["arguments"],
                    card_rb["preconditions"],
                    ctx_rb,
                )
                conn.commit()
            assert listings.list_listings(workspace_id=ws_rb) == []
        finally:
            with db.connect() as conn, conn.cursor() as cur:
                cur.execute("DROP TRIGGER IF EXISTS fail_mysql_listing_db")
                conn.commit()

        # 3. Manual import preserves source_text, extracted, and confirmed_fields layers on MySQL.
        sid_imp = storage.create_session(db_settings, ws_rb, "mysql-imp").id
        imp_ctx = storage.WriteContext(
            session_id=sid_imp,
            task_id="t_imp",
            batch_message_id=1,
            decision="approve",
            decision_options={
                "confirmed_fields": {"monthly_rent_cny": 3500, "min_lease_months": 12}
            },
        )
        policy = approval_setup.build_write_policy()
        assert policy.prepare_write_with_context is not None
        assert policy.apply_approved_write_with_context is not None
        with db.connect() as conn, conn.cursor() as cur:
            imp_card = policy.prepare_write_with_context(
                cur,
                ws_rb,
                listing_writes.IMPORT_LISTING,
                {
                    "source_text": "MySQL 原文：滨江精装 3900/月",
                    "extracted": {
                        "title": "MySQL手动导入房源",
                        "city": "杭州",
                        "monthly_rent_cny": 3900,
                        "min_lease_months": None,
                    },
                },
                imp_ctx,
            )
            imp_res = policy.apply_approved_write_with_context(
                cur,
                ws_rb,
                listing_writes.IMPORT_LISTING,
                imp_card["arguments"],
                imp_card["preconditions"],
                imp_ctx,
            )
            conn.commit()
        assert imp_res.is_error is False
        assert imp_res.details is not None
        (imported,) = listings.list_listings(workspace_id=ws_rb)
        assert imported.source_note == "MySQL 原文：滨江精装 3900/月"
        assert imported.monthly_rent_cny == 3500
        assert imported.min_lease_months == 12
        assert imported.confirmed_fields["monthly_rent_cny"].source_value == 3900
        assert imported.confirmed_fields["monthly_rent_cny"].value == 3500
        assert imported.confirmed_fields["min_lease_months"].source_value is None
        assert imported.confirmed_fields["min_lease_months"].value == 12

        # Cleanup test workspaces
        workspaces.delete_workspace(scope)
        workspaces.delete_workspace(ws_rb)


def test_mysql_candidate_verification_preserves_confirmations_and_deleted_rows():
    config = _mysql_settings(os.getenv("V2_TEST_MYSQL_V2_DB", "rent_agent_v2_test"))
    initialize_v2_database(config)
    settings = config.to_database_settings()
    started, release = Event(), Event()

    def fetch(record):
        started.set()
        assert release.wait(10)
        fresh = record.model_copy(deep=True)
        fresh.external_source.queried_at += timedelta(days=1)
        fresh.external_source.rent_from_cny = 3800
        fresh.external_source.rent_to_cny = 3800
        fresh.external_source.snapshot_fallback = False
        fresh.monthly_rent_cny = 3800
        return VerificationFact(status="verified", listing=fresh)

    with db.use_database_settings(settings, reject_v1=True):
        ws = workspaces.create_workspace(
            workspaces.WorkspaceCreate(
                name="核验隔离测试" + uuid4().hex[:8],
                city="杭州",
                max_monthly_rent_cny=3600,
                lease_months=6,
            )
        )
        saved = listings.save_external_listing(offer(981), workspace_id=ws.id)
        service = CandidateFactsService(settings, fetch)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(service.refresh, ws.id, [saved.id], force=True)
            assert started.wait(10)
            listings.confirm_listing_fields(
                saved.id,
                listings.ListingCorrection(monthly_rent_cny=3500),
                workspace_id=ws.id,
            )
            release.set()
            item = pending.result(10).items[0]
        assert item.listing.monthly_rent_cny == 3500
        assert item.verification.quote_conflict and item.classification == "excluded"

        off_market_service = CandidateFactsService(
            settings, lambda _: VerificationFact(status="off_market")
        )
        off_market_service.refresh(ws.id, [saved.id], force=True)
        newer = offer(981, rent=4100)
        assert newer.external_source is not None
        newer.external_source.queried_at += timedelta(days=2)
        newer.external_source.snapshot_fallback = False
        listings.save_external_listing(
            newer, workspace_id=ws.id, reset_verification=True
        )
        reimported = service.local(ws.id).items[0]
        assert reimported.verification.status == "snapshot"
        assert reimported.verification.checked_at is None
        assert reimported.listing.monthly_rent_cny == 3500
        assert (
            reimported.listing.confirmed_fields["monthly_rent_cny"].source_value == 4100
        )
        assert reimported.classification == "excluded"

        started.clear()
        release.clear()
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(service.refresh, ws.id, [saved.id], force=True)
            assert started.wait(10)
            listings.delete_listing(saved.id, workspace_id=ws.id)
            replacement = listings.save_external_listing(offer(981), workspace_id=ws.id)
            release.set()
            pending.result(10)
        assert (
            listings.list_listings([replacement.id], workspace_id=ws.id)[
                0
            ].monthly_rent_cny
            == 3500
        )
        workspaces.delete_workspace(ws.id)


def test_mysql_viewing_manual_and_approval_concurrency_is_serialized(tmp_path):
    """Real InnoDB page and Agent writes may claim a slot only once."""
    v2_settings = _mysql_settings(
        os.getenv("V2_TEST_MYSQL_V2_DB", "rent_agent_v2_test")
    )
    initialize_v2_database(v2_settings)
    with db.use_database_settings(v2_settings.to_database_settings(), reject_v1=True):
        workspace = workspaces.create_workspace(
            workspaces.WorkspaceCreate(
                name=f"MySQL并发看房-{uuid4().hex[:8]}",
                city="杭州",
                max_monthly_rent_cny=4500,
                lease_months=6,
            )
        )
    workspace_id = workspace.id
    listing_ids: list[str] = []
    slot = {
        "starts_at": "2098-06-03T09:00:00+08:00",
        "ends_at": "2098-06-03T09:30:00+08:00",
        "travel_buffer_minutes": 30,
    }

    def handler(request, _index):
        if any(message.role == "tool" for message in request.messages):
            return ScriptedStep(chunks=("已检查当前日程。",))
        return ScriptedStep(
            tool_calls=(
                ToolCallBlock(
                    id="mysql_viewing_claim",
                    name="manage_viewing",
                    arguments={
                        "operation": "create",
                        "listing_ref": listing_ids[0],
                        "slot": slot,
                    },
                ),
            ),
            stop_reason="tool_use",
        )

    model = ScriptedModelProvider(handler=handler)
    vec_settings = V2VectorSettings(
        _env_file=None, chroma_path=str(tmp_path / "chroma-mysql-viewings")
    )
    app = create_v2_app(
        db_settings=v2_settings,
        vector_settings=vec_settings,
        model_provider=model,
        embedding_client=make_local_embedding_client(),
        allow_online_embeddings=False,
    )
    with TestClient(app) as client:
        workspace_path = f"/api/workspaces/{workspace_id}"
        candidate = client.post(
            workspace_path + "/candidates",
            json={
                "title": f"MySQL并发看房-{uuid4().hex[:8]}",
                "city": "杭州",
                "monthly_rent_cny": 3800,
                "min_lease_months": 6,
            },
        )
        assert candidate.status_code == 201, candidate.text
        listing_id = candidate.json()["id"]
        listing_ids.append(listing_id)
        session_id = client.post(workspace_path + "/sessions").json()["id"]
        path = workspace_path + f"/sessions/{session_id}"
        initial = client.get(path).json()
        submitted = client.post(
            path + "/messages",
            json={
                "text": "安排一次看房",
                "history_generation": initial["history_generation"],
                "client_request_id": f"mysql-viewing-{uuid4().hex[:8]}",
            },
        )
        assert submitted.status_code == 202, submitted.text
        deadline = monotonic() + 10
        while True:
            proposed = client.get(path).json()
            if proposed["pending_approval"] is not None:
                break
            assert monotonic() < deadline, proposed
            sleep(0.02)
        card = proposed["pending_approval"]
        manual_draft = client.post(
            f"/api/viewings/drafts?workspace_id={workspace_id}",
            json={"operation": "create", "listing_id": listing_id, "slot": slot},
        )
        assert manual_draft.status_code == 201, manual_draft.text
        payload = {
            "task_id": card["task_id"],
            "batch_message_id": card["trigger_message_id"],
            "history_generation": proposed["history_generation"],
            "client_request_id": "mysql-viewing-approve",
            "decision": "approve",
        }
        gate = Barrier(2)

        def approve_agent():
            gate.wait(timeout=5)
            return client.post(path + f"/approvals/{card['id']}/decision", json=payload)

        def confirm_page():
            gate.wait(timeout=5)
            return client.post(
                f"/api/viewings/drafts/{manual_draft.json()['id']}/confirm?workspace_id={workspace_id}"
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            agent_future = pool.submit(approve_agent)
            page_future = pool.submit(confirm_page)
            agent_response = agent_future.result(timeout=15)
            page_response = page_future.result(timeout=15)
        assert agent_response.status_code in (202, 409)
        assert page_response.status_code in (200, 409)
        deadline = monotonic() + 10
        while True:
            done = client.get(path).json()
            if not done["active_task"]:
                break
            assert monotonic() < deadline, done
            sleep(0.02)
        schedule = client.get(
            "/api/viewings", params={"workspace_id": workspace_id}
        ).json()
        claimed = [
            item
            for item in schedule["appointments"]
            if item["listing_id"] == listing_id and item["status"] == "confirmed"
        ]
        assert len(claimed) == 1
        assert claimed[0]["slot"]["starts_at"].startswith("2098-06-03T01:00:00")
        with db.use_database_settings(
            v2_settings.to_database_settings(), reject_v1=True
        ):
            listings.delete_listing(listing_id, workspace_id=workspace_id)
