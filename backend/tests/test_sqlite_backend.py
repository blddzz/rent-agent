import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, date, datetime
from threading import Barrier

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app import db
from app.init_db import DEMO_LISTINGS, initialize_database
from app.integrations import listing_sources, model
from app.main import app
from app.rental.listings import ExternalSource, Listing

DRAFTS = "/api/viewings/drafts"
SLOT = {
    "starts_at": "2030-06-05T09:00:00+08:00",
    "ends_at": "2030-06-05T09:30:00+08:00",
}
MANUAL = {
    "title": "滨江开间 95%",
    "city": "杭州",
    "monthly_rent_cny": 3200,
    "min_lease_months": 3,
}


@pytest.fixture
def database_file(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    monkeypatch.setenv("RENT_DB_BACKEND", "sqlite")
    monkeypatch.setenv("RENT_DB_SQLITE_PATH", str(path))
    return path


@pytest.fixture
def sqlite_client(database_file, monkeypatch):
    monkeypatch.setenv("RENT_DB_AUTO_INIT", "true")
    monkeypatch.setenv("RENT_AGENT_MODE", "demo")
    model.settings.cache_clear()
    with TestClient(app) as client:
        yield client
    model.settings.cache_clear()


@pytest.mark.parametrize("password", [None, ""])
def test_storage_password_only_required_for_mysql(password):
    assert (
        db.DatabaseSettings(_env_file=None, backend="sqlite", password=password).backend
        == "sqlite"
    )
    with pytest.raises(ValidationError, match="RENT_DB_PASSWORD"):
        db.DatabaseSettings(_env_file=None, backend="mysql", password=password)


def test_legacy_mysql_configuration_and_explicit_backend_override(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    for variable in ("RENT_DB_BACKEND", "RENT_DB_SQLITE_PATH"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("RENT_DB_PASSWORD", "legacy-config-password")
    assert db.get_database_settings().backend == "mysql"
    monkeypatch.setenv("RENT_DB_BACKEND", "sqlite")
    db.get_database_settings.cache_clear()
    assert db.get_database_settings().backend == "sqlite"


def test_initialize_is_idempotent(database_file):
    initialize_database()
    with db.connect() as connection, connection.cursor() as cursor:
        cursor.execute(
            "SELECT id, name, city, max_monthly_rent_cny, lease_months FROM workspaces"
        )
        [default_workspace] = cursor.fetchall()
        assert default_workspace == {
            "id": "default",
            "name": "默认找房工作区",
            "city": None,
            "max_monthly_rent_cny": None,
            "lease_months": None,
        }
        cursor.execute("SELECT COUNT(*) AS count FROM listings")
        assert cursor.fetchone()["count"] == 0
        cursor.execute(
            "UPDATE workspaces SET name = %s WHERE id = 'default'", ("已修改",)
        )
        connection.commit()
    initialize_database(seed_demo=True)
    initialize_database(seed_demo=True)

    with db.connect() as connection, connection.cursor() as cursor:
        cursor.execute("SELECT id, name, created_at FROM workspaces")
        [workspace] = cursor.fetchall()
        assert (workspace["id"], workspace["name"]) == ("default", "已修改")
        assert isinstance(workspace["created_at"], datetime)
        cursor.execute("SELECT id, snapshot_date FROM listings")
        assert {item["id"] for item in cursor.fetchall()} == {
            row[0] for row in DEMO_LISTINGS
        }
        cursor.execute("SELECT snapshot_date FROM listings WHERE id = 'demo-005'")
        assert cursor.fetchone()["snapshot_date"] == date(2026, 12, 1)
        cursor.execute(
            "SELECT name FROM schema_migrations WHERE name = %s",
            ("task_approval_outcomes",),
        )
        assert cursor.fetchone() == {"name": "task_approval_outcomes"}
        cursor.execute("SELECT name FROM sqlite_schema WHERE type = 'index'")
        assert {row["name"] for row in cursor.fetchall()} >= {
            "listings_workspace",
            "agent_workspace_sessions",
            "agent_history",
            "agent_active_requests",
            "confirmed_time",
            "pending_drafts",
        }
        assert connection.execute("PRAGMA journal_mode").fetchone() == {
            "journal_mode": "wal"
        }
        assert connection.execute("PRAGMA busy_timeout").fetchone() == {"timeout": 5000}
        assert connection.execute("PRAGMA foreign_keys").fetchone() == {
            "foreign_keys": 1
        }
        assert connection.execute("PRAGMA synchronous").fetchone() == {"synchronous": 1}
    assert database_file.is_file()


def test_relative_database_path_is_anchored_to_backend(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(db, "BACKEND_DIR", tmp_path / "backend")
    monkeypatch.setenv("RENT_DB_BACKEND", "sqlite")
    monkeypatch.setenv("RENT_DB_SQLITE_PATH", "../.local/rent_agent.db")

    initialize_database()

    assert (tmp_path / ".local" / "rent_agent.db").is_file()


def test_concurrent_initialization_of_fresh_databases(tmp_path, monkeypatch):
    monkeypatch.setenv("RENT_DB_BACKEND", "sqlite")
    monkeypatch.setenv("RENT_DB_SEED_DEMO", "true")

    def initialize(start):
        start.wait(timeout=5)
        initialize_database()

    with ThreadPoolExecutor(max_workers=2) as workers:
        for attempt in range(6):
            path = tmp_path / f"attempt-{attempt}.db"
            monkeypatch.setenv("RENT_DB_SQLITE_PATH", str(path))
            db.get_database_settings.cache_clear()
            start = Barrier(2)
            first = workers.submit(initialize, start)
            second = workers.submit(initialize, start)
            first.result(timeout=10)
            second.result(timeout=10)
            with db.connect() as connection, connection.cursor() as cursor:
                cursor.execute("SELECT COUNT(*) AS count FROM listings")
                assert cursor.fetchone()["count"] == len(DEMO_LISTINGS)


def test_migrate_partial_schema_and_preserve_referenced_rows(database_file):
    with closing(sqlite3.connect(database_file)) as connection:
        connection.executescript("""
            CREATE TABLE listings (
                id TEXT PRIMARY KEY, title TEXT NOT NULL, city TEXT NOT NULL,
                district TEXT NOT NULL, layout TEXT NOT NULL, area_sqm INTEGER NOT NULL,
                monthly_rent_cny INTEGER NOT NULL, source_kind TEXT NOT NULL,
                source_name TEXT NOT NULL, snapshot_date DATE NOT NULL
            );
            CREATE INDEX legacy_city ON listings (city);
            INSERT INTO listings VALUES ('legacy', '旧房源', '杭州', '滨江区', '开间', 20,
                2200, 'external', '离线测试', '2026-12-01');
            CREATE TABLE listing_external_sources (
                listing_id TEXT PRIMARY KEY REFERENCES listings(id) ON DELETE CASCADE,
                metadata_json TEXT NOT NULL
            );
            INSERT INTO listing_external_sources VALUES ('legacy', '{}');
            CREATE TABLE agent_sessions (
                id TEXT PRIMARY KEY, token_hash TEXT NOT NULL, facts_json TEXT NOT NULL,
                pending_json TEXT, summary TEXT NOT NULL, summarized_through INTEGER DEFAULT 0
            );
            INSERT INTO agent_sessions (id, token_hash, facts_json, summary)
            VALUES ('legacy-session', 'legacy-token-hash', '{}', '');
        """)

    initialize_database()
    initialize_database()
    with db.connect() as connection, connection.cursor() as cursor:
        cursor.execute(
            "SELECT workspace_id, address, min_lease_months FROM listings WHERE id = 'legacy'"
        )
        assert cursor.fetchone() == {
            "workspace_id": "default",
            "address": None,
            "min_lease_months": None,
        }
        cursor.execute(
            "SELECT * FROM listing_external_sources WHERE listing_id = 'legacy'"
        )
        assert cursor.fetchone()["metadata_json"] == "{}"
        cursor.execute(
            "SELECT workspace_id, updated_at, archived FROM agent_sessions WHERE id = 'legacy-session'"
        )
        session = cursor.fetchone()
        assert (session["workspace_id"], session["archived"]) == ("default", 0)
        assert isinstance(session["updated_at"], datetime)
        cursor.execute("SHOW INDEX FROM listings")
        assert {row["Key_name"] for row in cursor.fetchall()} >= {
            "legacy_city",
            "listings_workspace",
        }
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
    with TestClient(app) as client:
        response = client.post("/api/listings", json=MANUAL)
    assert response.status_code == 201, response.text


def test_startup_initializes_sqlite(sqlite_client, database_file):
    assert database_file.is_file()
    [workspace] = sqlite_client.get("/api/workspaces").json()
    assert workspace["id"] == "default" and workspace["listing_count"] == 0
    assert workspace["city"] is None
    assert workspace["max_monthly_rent_cny"] is None
    assert workspace["lease_months"] is None
    assert sqlite_client.get("/api/listings").json() == []

    seeded = sqlite_client.post("/api/listings/demo/seed")
    assert seeded.status_code == 200
    assert seeded.headers["Cache-Control"] == "no-store"
    listings = seeded.json()
    assert len(listings) == 6 and {item["source_kind"] for item in listings} == {"demo"}
    # Repeated opt-in seeding is idempotent.
    assert len(sqlite_client.post("/api/listings/demo/seed").json()) == 6
    [updated_ws] = sqlite_client.get("/api/workspaces").json()
    assert updated_ws["listing_count"] == 6


def test_delete_listing_and_opt_in_demo_seed_workspace_isolation(sqlite_client):
    assert sqlite_client.post("/api/listings/demo/seed").status_code == 200
    created_ws = sqlite_client.post(
        "/api/workspaces", json={"name": "独立工作区", "city": "上海"}
    ).json()
    ws_id = created_ws["id"]
    ws_seeded = sqlite_client.post(
        "/api/listings/demo/seed", params={"workspace_id": ws_id}
    )
    assert ws_seeded.status_code == 200 and len(ws_seeded.json()) == 6
    assert {item["id"] for item in ws_seeded.json()}.isdisjoint(
        {row[0] for row in DEMO_LISTINGS}
    )

    # Create dependent records (confirmation, availability, viewing appointment + draft) on demo-005.
    assert (
        sqlite_client.patch(
            "/api/listings/demo-005", json={"deposit_cny": 3300}
        ).status_code
        == 200
    )
    assert (
        sqlite_client.put(
            "/api/viewings/listings/demo-005/availability",
            json={"status": "available", "source_note": "已确认在租"},
        ).status_code
        == 200
    )
    draft = sqlite_client.post(
        DRAFTS,
        json={"operation": "create", "listing_id": "demo-005", "slot": SLOT},
    )
    assert draft.status_code == 201
    draft_id = draft.json()["id"]
    assert sqlite_client.post(f"{DRAFTS}/{draft_id}/confirm").status_code == 200

    # Cross-workspace deletion is rejected with 404.
    wrong_ws = sqlite_client.delete(
        "/api/listings/demo-005", params={"workspace_id": ws_id}
    )
    assert wrong_ws.status_code == 404
    assert wrong_ws.json()["detail"]["code"] == "listing_not_found"

    # Deleting from owning workspace cascades dependent records cleanly.
    deleted = sqlite_client.delete(
        "/api/listings/demo-005", params={"workspace_id": "default"}
    )
    assert deleted.status_code == 200
    assert deleted.headers["Cache-Control"] == "no-store"
    assert deleted.json() == {"deleted": True, "id": "demo-005"}
    remaining_ids = [item["id"] for item in sqlite_client.get("/api/listings").json()]
    assert "demo-005" not in remaining_ids and len(remaining_ids) == 5
    viewings_state = sqlite_client.get("/api/viewings").json()
    assert viewings_state["appointments"] == [] and viewings_state["drafts"] == []

    # Deleting again returns 404.
    missing = sqlite_client.delete("/api/listings/demo-005")
    assert missing.status_code == 404

    # Non-existent workspace seed returns 404.
    missing_ws_seed = sqlite_client.post(
        "/api/listings/demo/seed", params={"workspace_id": "no-such-ws"}
    )
    assert missing_ws_seed.status_code == 404


def test_auto_init_can_be_disabled(database_file):
    with TestClient(app):
        assert not database_file.exists()


def test_reports_sqlite_database_error(database_file):
    with TestClient(app) as client:
        response = client.get("/api/workspaces")
    assert database_file.is_file()
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "database_unavailable"


def test_sqlite_preserves_literals_and_releases_advisory_locks(database_file):
    with db.connect() as first, first.cursor() as cursor:
        cursor.execute(
            "SELECT '100% %s %%(n)s FOR UPDATE' AS literal, %(n)s AS value", {"n": 42}
        )
        assert cursor.fetchone() == {
            "literal": "100% %s %%(n)s FOR UPDATE",
            "value": 42,
        }
        cursor.execute(
            "SELECT GET_LOCK(CONCAT(%s, %s, %s), 0) AS acquired", ("turn", ".", "1")
        )
        assert cursor.fetchone()["acquired"] == 1
        with db.connect() as second, second.cursor() as other:
            other.execute("SELECT GET_LOCK('turn.1', 0) AS acquired")
            assert other.fetchone()["acquired"] == 0
    with db.connect() as connection, connection.cursor() as cursor:
        cursor.execute("SELECT GET_LOCK('turn.1', 0) AS acquired")
        assert cursor.fetchone()["acquired"] == 1
        cursor.execute("SELECT RELEASE_LOCK('turn.1') AS released")
        assert cursor.fetchone()["released"] == 1


def create_workspace(client, name, **profile):
    response = client.post(
        "/api/workspaces", json={"name": name, "city": "杭州", **profile}
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


def test_workspace_patch_and_last_workspace_protection(sqlite_client):
    workspace = create_workspace(sqlite_client, "滨江找房")
    path = f"/api/workspaces/{workspace}"
    response = sqlite_client.patch(
        path, json={"name": "新工作区", "max_monthly_rent_cny": 3500}
    )
    assert response.status_code == 200
    assert response.json()["name"] == "新工作区"
    assert response.json()["max_monthly_rent_cny"] == 3500
    assert sqlite_client.delete("/api/workspaces/default").status_code == 200

    response = sqlite_client.delete(path)
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "last_workspace_protected"
    assert [row["id"] for row in sqlite_client.get("/api/workspaces").json()] == [
        workspace
    ]


def test_listing_import_confirm_and_same_store_external_save(
    sqlite_client, monkeypatch
):
    first = create_workspace(sqlite_client, "滨江")
    second = create_workspace(sqlite_client, "西湖")
    response = sqlite_client.post(
        "/api/listings", params={"workspace_id": first}, json=MANUAL
    )
    assert response.status_code == 201, response.text
    manual = response.json()
    assert manual["title"] == MANUAL["title"]

    def resolve_room(data):
        rent = {"336.1": 939, "336.2": 1070}[data.reference]
        now = datetime.now(UTC)
        return Listing(
            id=f"guanyu-{data.reference}",
            title=f"冠寓 {data.reference}",
            city="杭州",
            monthly_rent_cny=rent,
            snapshot_date=now.date(),
            source_kind="external",
            source_name="龙湖冠寓",
            external_source=ExternalSource(
                provider="guanyu",
                reference=data.reference,
                url="https://www.iguanyu.com/hz/guanyudetail/87/336",
                queried_at=now,
                rent_from_cny=rent,
                rent_to_cny=rent,
            ),
        )

    monkeypatch.setattr(listing_sources, "resolve_external", resolve_room)

    def save(reference, workspace_id):
        response = sqlite_client.post(
            "/api/listings/external/save",
            json={
                "reference": reference,
                "provider": "guanyu",
                "city": "杭州",
                "max_monthly_rent_cny": 3500,
                "lease_months": 6,
                "workspace_id": workspace_id,
            },
        )
        assert response.status_code == 201, response.text
        return response.json()

    room_a, room_b = save("336.1", first), save("336.2", first)
    other = save("336.1", second)
    assert len({room_a["id"], room_b["id"], other["id"]}) == 3
    assert room_a["external_source"]["url"] == room_b["external_source"]["url"]

    for rent in (850, 900):
        response = sqlite_client.patch(
            f"/api/listings/{room_a['id']}", json={"monthly_rent_cny": rent}
        )
        assert response.status_code == 200, response.text
        confirmation = response.json()["confirmed_fields"]["monthly_rent_cny"]
        assert (confirmation["source_value"], confirmation["value"]) == (939, rent)
    assert save("336.1", first)["monthly_rent_cny"] == 900
    for workspace_id, expected in (
        (first, {room_a["id"]: 900, room_b["id"]: 1070, manual["id"]: 3200}),
        (second, {other["id"]: 939}),
    ):
        rows = sqlite_client.get(
            "/api/listings", params={"workspace_id": workspace_id}
        ).json()
        assert {item["id"]: item["monthly_rent_cny"] for item in rows} == expected


def test_viewings_and_sse_history_cascade(sqlite_client):
    workspace = create_workspace(
        sqlite_client, "预约", max_monthly_rent_cny=3500, lease_months=6
    )
    params = {"workspace_id": workspace}
    listing = sqlite_client.post("/api/listings", params=params, json=MANUAL).json()
    listing_id = listing["id"]
    assert (
        sqlite_client.patch(
            f"/api/listings/{listing_id}", json={"monthly_rent_cny": 3100}
        ).status_code
        == 200
    )
    body = {"operation": "create", "listing_id": listing_id, "slot": SLOT}
    response = sqlite_client.post(DRAFTS, params=params, json=body)
    assert response.status_code == 201, response.text
    confirm_url = f"{DRAFTS}/{response.json()['id']}/confirm"
    applied = sqlite_client.post(confirm_url, params=params).json()
    assert applied["status"] == "applied"
    assert sqlite_client.post(confirm_url, params=params).json() == applied

    conflict = sqlite_client.post(DRAFTS, params=params, json=body)
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["code"] == "viewing_overlap"

    later = {key: value.replace("09:", "11:") for key, value in SLOT.items()}
    response = sqlite_client.post(
        DRAFTS,
        params=params,
        json={
            "operation": "reschedule",
            "appointment_id": applied["result_appointment_id"],
            "slot": later,
        },
    )
    assert response.status_code == 201, response.text
    reschedule = response.json()
    [before] = sqlite_client.get("/api/viewings", params=params).json()["appointments"]
    assert before["slot"]["starts_at"] == "2030-06-05T01:00:00Z"
    assert (
        sqlite_client.post(
            f"{DRAFTS}/{reschedule['id']}/confirm", params=params
        ).json()["status"]
        == "applied"
    )
    [after] = sqlite_client.get("/api/viewings", params=params).json()["appointments"]
    assert (after["id"], after["revision"], after["slot"]["starts_at"]) == (
        before["id"],
        2,
        "2030-06-05T03:00:00Z",
    )

    for note in ("已确认在租", "更新可看时间"):
        response = sqlite_client.put(
            f"/api/viewings/listings/{listing_id}/availability",
            params=params,
            json={
                "status": "available",
                "source_note": note,
            },
        )
        assert response.status_code == 200 and response.json()["source_note"] == note

    workspace_url = f"/api/workspaces/{workspace}"
    session = sqlite_client.post(f"{workspace_url}/sessions").json()
    session_url = f"{workspace_url}/sessions/{session['id']}"
    request = {"text": "帮我找房", "request_id": "1".zfill(32)}
    response = sqlite_client.post(f"{session_url}/turns/stream", json=request)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text.index("tool_started") < response.text.index("event: completed")
    completed = response.text.split("event: completed\ndata: ", 1)[1]
    turn = json.loads(completed)
    assert turn["trace"]["result"]["ids"] == [listing_id]
    replay = sqlite_client.post(f"{session_url}/turns/stream", json=request)
    assert json.loads(replay.text.split("event: completed\ndata: ", 1)[1]) == turn
    assert sqlite_client.get(session_url).json()["turns"] == [turn]
    [summary] = sqlite_client.get(f"{workspace_url}/sessions").json()
    assert summary["turn_count"] == 1 and summary["last_message_preview"]

    assert sqlite_client.delete(workspace_url).status_code == 200
    assert sqlite_client.get(session_url).status_code == 404
    assert sqlite_client.get("/api/listings", params=params).json() == []
    with db.connect() as connection, connection.cursor() as cursor:
        for table in (
            "agent_turn_requests",
            "agent_tool_runs",
            "agent_turns",
            "agent_sessions",
            "viewing_drafts",
            "viewing_appointments",
            "viewing_listing_availability",
            "listing_field_confirmations",
        ):
            cursor.execute(f"SELECT COUNT(*) AS count FROM {table}")
            assert cursor.fetchone()["count"] == 0
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []


def test_concurrent_viewing_writes_return_a_conflict(sqlite_client):
    start = Barrier(2)

    def draft(listing_id):
        start.wait(timeout=5)
        return sqlite_client.post(
            DRAFTS,
            json={
                "operation": "create",
                "listing_id": listing_id,
                "slot": SLOT,
            },
        )

    assert sqlite_client.post("/api/listings/demo/seed").status_code == 200
    with ThreadPoolExecutor(max_workers=2) as workers:
        responses = list(workers.map(draft, ("demo-005", "demo-006")))
    assert sorted(response.status_code for response in responses) == [201, 409]
    saved = next(
        response.json() for response in responses if response.status_code == 201
    )
    conflict = next(
        response.json()["detail"]
        for response in responses
        if response.status_code == 409
    )
    assert (
        conflict["code"] == "viewing_overlap"
        and conflict["conflicting_draft_id"] == saved["id"]
    )
    assert sqlite_client.get("/api/viewings").json()["drafts"] == [saved]
    assert sqlite_client.delete(f"{DRAFTS}/{saved['id']}").status_code == 200
    assert (
        sqlite_client.post(
            DRAFTS, json={"operation": "create", "listing_id": "demo-005", "slot": SLOT}
        ).status_code
        == 201
    )
