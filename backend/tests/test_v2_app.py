import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import db, v2_init
from app.agent_core import KERNEL_SESSION_SCHEMA_MIGRATION
from app.init_db import initialize_database
from app.integrations import vector_store
from app.main import app as v1_app
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.db_init import V2_RENTAL_SCHEMA_MIGRATION
from app.rental_agent.vectors import V2VectorSettings, VectorIsolationError
from app.v2_main import create_v2_app


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_v2_app_fresh_lifecycle_restart_and_vector_isolation(tmp_path, monkeypatch):
    v1_chroma = tmp_path / "chroma_v1"
    v2_chroma = tmp_path / "chroma_v2"
    v1_chroma.mkdir()
    v1_marker = v1_chroma / "keep.txt"
    v1_marker.write_text("v1-index", encoding="utf-8")
    monkeypatch.setenv("RENT_AGENT_CHROMA_PATH", str(v1_chroma))

    v2_db = tmp_path / "v2.db"
    db_settings = V2DatabaseSettings(_env_file=None, sqlite_path=str(v2_db))
    vec_settings = V2VectorSettings(_env_file=None, chroma_path=str(v2_chroma))

    with TestClient(
        create_v2_app(db_settings=db_settings, vector_settings=vec_settings)
    ) as client:
        status = client.get("/api/v2/status")
        assert status.status_code == 200
        assert status.headers["Cache-Control"] == "no-store"
        body = status.json()
        assert body["engine"] == "v2"
        assert body["db_backend"] == "sqlite"
        assert [m["version"] for m in body["migrations"]] == [
            V2_RENTAL_SCHEMA_MIGRATION.version,
            KERNEL_SESSION_SCHEMA_MIGRATION.version,
            3,
            4,
            5,
            6,
        ]
        assert body["migrations"][0]["name"] == V2_RENTAL_SCHEMA_MIGRATION.name
        assert body["migrations"][1]["name"] == KERNEL_SESSION_SCHEMA_MIGRATION.name
        assert body["model_configured"] is False

        # No V1 agent routes mounted on V2 test app; V2 session routes are mounted.
        assert client.get("/api/agent/sessions/abc").status_code == 404
        sessions_resp = client.get("/api/workspaces/default/sessions")
        assert sessions_resp.status_code == 200
        assert sessions_resp.json() == []

        [default_ws] = client.get("/api/workspaces").json()
        assert default_ws["id"] == "default"
        assert (default_ws["session_count"], default_ws["pending_count"]) == (0, 0)

        created = client.post(
            "/api/workspaces",
            json={"name": "V2测试区", "city": "杭州", "lease_months": 6},
        )
        assert created.status_code == 201
        ws_id = created.json()["id"]

        listing = client.post(
            "/api/listings",
            params={"workspace_id": ws_id},
            json={
                "title": "西兴一居",
                "city": "杭州",
                "monthly_rent_cny": 3200,
                "min_lease_months": 3,
            },
        )
        assert listing.status_code == 201
        listing_id = listing.json()["id"]

        draft_payload = {
            "operation": "create",
            "listing_id": listing_id,
            "slot": {
                "starts_at": "2030-06-05T09:00:00+08:00",
                "ends_at": "2030-06-05T09:30:00+08:00",
            },
        }
        assert (
            client.post("/api/viewings/drafts", json=draft_payload).status_code == 404
        )
        draft = client.post(
            "/api/viewings/drafts",
            params={"workspace_id": ws_id},
            json=draft_payload,
        )
        assert draft.status_code == 201
        draft_id = draft.json()["id"]
        assert (
            client.post(
                f"/api/viewings/drafts/{draft_id}/confirm",
                params={"workspace_id": "default"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                f"/api/viewings/drafts/{draft_id}/confirm",
                params={"workspace_id": ws_id},
            ).status_code
            == 200
        )

        doc = client.post(
            f"/api/workspaces/{ws_id}/documents/text",
            json={
                "title": "押金笔记",
                "doc_type": "note",
                "content": "押一付三须写入合同。",
            },
        )
        assert doc.status_code == 201
        assert v2_chroma.is_dir()
        with vector_store.index_client(str(v2_chroma)) as chroma_client:
            assert any(ws_id in c.name for c in chroma_client.list_collections())
        assert v1_marker.read_text(encoding="utf-8") == "v1-index"

        mem = client.post(
            f"/api/workspaces/{ws_id}/memories",
            json={"category": "dealbreaker", "content": "不接受隔断房"},
        )
        assert mem.status_code == 201

        skill = client.post(
            f"/api/workspaces/{ws_id}/skills",
            json={
                "name": "核验清单",
                "summary": "检查押金",
                "instructions": "确认退还条件",
            },
        )
        assert skill.status_code == 201

    # Restart V2 app against the same DB and verify all data & migration version persist.
    with TestClient(
        create_v2_app(db_settings=db_settings, vector_settings=vec_settings)
    ) as client:
        listed = {w["id"]: w for w in client.get("/api/workspaces").json()}
        assert ws_id in listed and listed[ws_id]["listing_count"] == 1
        assert len(client.get(f"/api/workspaces/{ws_id}/documents").json()) == 1
        assert len(client.get(f"/api/workspaces/{ws_id}/memories").json()) == 1
        assert any(
            s["name"] == "核验清单"
            for s in client.get(f"/api/workspaces/{ws_id}/skills").json()
        )
        assert (
            len(
                client.get("/api/viewings", params={"workspace_id": ws_id}).json()[
                    "appointments"
                ]
            )
            == 1
        )
        assert client.delete(f"/api/workspaces/{ws_id}").status_code == 200
        with vector_store.index_client(str(v2_chroma)) as chroma_client:
            assert not any(ws_id in c.name for c in chroma_client.list_collections())
        assert client.delete("/api/workspaces/default").status_code == 409
        assert v1_marker.read_text(encoding="utf-8") == "v1-index"


@pytest.mark.parametrize("auto_init", [True, False])
def test_v2_app_rejects_v1_sqlite_and_keeps_v1_working(
    tmp_path, monkeypatch, auto_init
):
    v1_db = tmp_path / "v1.db"
    # Create a plain rollback-journal V1 DB so any WAL write would be immediately visible.
    with closing(sqlite3.connect(v1_db)) as conn:
        conn.execute(
            "CREATE TABLE agent_sessions (id TEXT PRIMARY KEY, summary TEXT NOT NULL)"
        )
        conn.execute("INSERT INTO agent_sessions VALUES ('s1', 'original')")
        conn.commit()
    before_hash = _sha256(v1_db)

    db_settings = V2DatabaseSettings(
        _env_file=None, sqlite_path=str(v1_db), auto_init=auto_init
    )
    vec_settings = V2VectorSettings(
        _env_file=None, chroma_path=str(tmp_path / "chroma_v2")
    )
    with (
        pytest.raises(db.LegacyDatabaseError, match="agent_sessions"),
        TestClient(
            create_v2_app(db_settings=db_settings, vector_settings=vec_settings)
        ),
    ):
        pass

    assert not Path(f"{v1_db}-wal").exists()
    assert not Path(f"{v1_db}-shm").exists()
    assert _sha256(v1_db) == before_hash

    # Switching back to V1 formal entrypoint on a real V1 DB works seamlessly.
    real_v1 = tmp_path / "v1-full.db"
    monkeypatch.setenv("RENT_DB_BACKEND", "sqlite")
    monkeypatch.setenv("RENT_DB_SQLITE_PATH", str(real_v1))
    monkeypatch.setenv("RENT_DB_AUTO_INIT", "false")
    db.get_database_settings.cache_clear()
    initialize_database()
    with TestClient(v1_app) as v1_client:
        ws = v1_client.post("/api/workspaces", json={"name": "V1工作区"}).json()
        session = v1_client.post(f"/api/workspaces/{ws['id']}/sessions").json()
        assert session["workspace_id"] == ws["id"]
        listed = {w["id"]: w for w in v1_client.get("/api/workspaces").json()}
        assert listed[ws["id"]]["session_count"] == 1
        assert v1_client.delete(f"/api/workspaces/{ws['id']}").status_code == 200

    # V2 misconnected to the full V1 DB is also blocked; V1 remains usable afterwards.
    full_v1_hash = _sha256(real_v1)
    with (
        pytest.raises(db.LegacyDatabaseError, match="agent_sessions"),
        TestClient(
            create_v2_app(
                db_settings=V2DatabaseSettings(
                    _env_file=None, sqlite_path=str(real_v1), auto_init=True
                ),
                vector_settings=vec_settings,
            )
        ),
    ):
        pass
    assert _sha256(real_v1) == full_v1_hash
    with TestClient(v1_app) as v1_client:
        assert [w["id"] for w in v1_client.get("/api/workspaces").json()] == ["default"]


def test_v2_app_rejects_colliding_vector_directory(tmp_path, monkeypatch):
    shared = tmp_path / "shared-chroma"
    monkeypatch.setenv("RENT_AGENT_CHROMA_PATH", str(shared))
    with (
        pytest.raises(VectorIsolationError, match="RENT_V2_CHROMA_PATH"),
        TestClient(
            create_v2_app(
                db_settings=V2DatabaseSettings(
                    _env_file=None, sqlite_path=str(tmp_path / "v2.db")
                ),
                vector_settings=V2VectorSettings(
                    _env_file=None, chroma_path=str(shared)
                ),
            )
        ),
    ):
        pass


def test_v1_and_v2_apps_stay_isolated_in_same_process(tmp_path, monkeypatch):
    v1_db = tmp_path / "v1.db"
    v2_db = tmp_path / "v2.db"
    monkeypatch.setenv("RENT_DB_BACKEND", "sqlite")
    monkeypatch.setenv("RENT_DB_SQLITE_PATH", str(v1_db))
    monkeypatch.setenv("RENT_DB_AUTO_INIT", "true")
    db.get_database_settings.cache_clear()

    with (
        TestClient(v1_app) as v1_client,
        TestClient(
            create_v2_app(
                db_settings=V2DatabaseSettings(_env_file=None, sqlite_path=str(v2_db)),
                vector_settings=V2VectorSettings(
                    _env_file=None, chroma_path=str(tmp_path / "chroma_v2")
                ),
            )
        ) as v2_client,
    ):
        assert (
            v1_client.post("/api/workspaces", json={"name": "ONLY_V1"}).status_code
            == 201
        )
        assert (
            v2_client.post("/api/workspaces", json={"name": "ONLY_V2"}).status_code
            == 201
        )

        assert {w["name"] for w in v1_client.get("/api/workspaces").json()} == {
            "默认找房工作区",
            "ONLY_V1",
        }
        assert {w["name"] for w in v2_client.get("/api/workspaces").json()} == {
            "默认找房工作区",
            "ONLY_V2",
        }


def test_v2_init_cli_creates_isolated_database_without_printing_secrets(
    tmp_path, monkeypatch, capsys
):
    v2_db = tmp_path / "cli-v2.db"
    v2_chroma = tmp_path / "cli-chroma-v2"
    monkeypatch.setenv("RENT_V2_DB_BACKEND", "sqlite")
    monkeypatch.setenv("RENT_V2_DB_SQLITE_PATH", str(v2_db))
    monkeypatch.setenv("RENT_V2_CHROMA_PATH", str(v2_chroma))
    v2_init.main()
    output = capsys.readouterr().out
    assert v2_db.is_file()
    assert "v1:v2_rental_base_schema" in output
    assert "cli-chroma-v2" in output
