import json
import re
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, date, datetime
from unittest.mock import Mock
from uuid import NAMESPACE_URL, uuid5

import pytest
from fastapi.testclient import TestClient

from app.agent import service, store
from app.agent.approvals import initialize_approvals
from app.agent.context import prepare_messages
from app.agent.models import Context, Facts
from app.agent.policy import allowed_tools
from app.api import workspaces as workspace_api
from app.integrations import listing_sources
from app.integrations.model import AgentSettings
from app.main import app
from app.rental import listings, memories, viewings, workspaces
from app.rental.documents import initialize_documents
from app.rental.skills import initialize_skills
from app.rental.viewing_schema import initialize_schedule_guard, initialize_viewings


class OfflineCursor:
    """Run application queries against SQLite, translating MySQL-specific syntax."""

    def __init__(self, connection):
        self.connection = connection
        self.cursor = sqlite3.Connection.cursor(connection)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.cursor.close()

    def __getattr__(self, name):
        return getattr(self.cursor, name)

    @staticmethod
    def translate(sql):
        sql = re.sub(r"%\((\w+)\)s", r":\1", sql).replace("%s", "?")
        sql = re.sub(r" FOR (UPDATE|SHARE)\b", "", sql)
        sql = sql.replace("AS BINARY", "AS TEXT")
        sql = sql.replace(
            "LEFT(latest.assistant_text, 120)", "SUBSTR(latest.assistant_text, 1, 120)"
        )
        if sql.lstrip().startswith("CREATE TABLE"):
            sql = sql.split("ENGINE=InnoDB", maxsplit=1)[0]
            sql = re.sub(r",\s*INDEX \w+ \([^)]*\)", "", sql)
            sql = re.sub(r"ENUM\([^)]+\)|\bJSON\b", "TEXT", sql)
            sql = re.sub(r"\b(?:DATETIME|TIMESTAMP)\(6\)", "DATETIME", sql)
            sql = sql.replace("CURRENT_TIMESTAMP(6)", "CURRENT_TIMESTAMP")
            sql = sql.replace("BIGINT UNSIGNED AUTO_INCREMENT", "INTEGER AUTOINCREMENT")
            sql = sql.replace("AUTOINCREMENT PRIMARY KEY", "PRIMARY KEY AUTOINCREMENT")
        if sql.lstrip().startswith("DELETE") and "JOIN" in sql:
            match = re.match(r"\s*DELETE (\w+) FROM (\w+) (.*)", sql, flags=re.S)
            alias, table, rest = match.groups()
            sql = f"DELETE FROM {table} WHERE rowid IN (SELECT {alias}.rowid FROM {table} {rest})"
        if "ON DUPLICATE KEY UPDATE id = " in sql:
            sql = (
                sql.split("ON DUPLICATE KEY", maxsplit=1)[0] + "ON CONFLICT DO NOTHING"
            )
        elif "ON DUPLICATE KEY" in sql:
            sql = re.sub(r"\) AS incoming\b", ")", sql)
            sql = sql.replace("ON DUPLICATE KEY UPDATE", "ON CONFLICT DO UPDATE SET")
            sql = sql.replace("incoming.", "excluded.")
        return sql

    def execute(self, sql, params=()):
        return self.cursor.execute(self.translate(sql), self.adapt_dates(params))

    def executemany(self, sql, params):
        return self.cursor.executemany(
            self.translate(sql), map(self.adapt_dates, params)
        )

    @staticmethod
    def adapt_dates(params):
        def adapt(value):
            return value.isoformat() if isinstance(value, date) else value

        if isinstance(params, dict):
            return {name: adapt(value) for name, value in params.items()}
        return tuple(map(adapt, params))


class OfflineConnection(sqlite3.Connection):
    def cursor(self):
        return OfflineCursor(self)


def as_dict(cursor, values):
    timestamps = {
        "created_at",
        "updated_at",
        "starts_at",
        "ends_at",
        "confirmed_at",
        "reported_at",
        "resolved_at",
    }
    return {
        column[0]: datetime.fromisoformat(value)
        if column[0] in timestamps and value
        else value
        for column, value in zip(cursor.description, values, strict=True)
    }


@pytest.fixture
def offline_db(tmp_path, monkeypatch):
    @contextmanager
    def connect():
        with closing(
            sqlite3.connect(tmp_path / "workspaces.sqlite", factory=OfflineConnection)
        ) as connection:
            connection.row_factory = as_dict
            connection.execute("PRAGMA foreign_keys = ON")
            connection.create_function(
                "UTC_TIMESTAMP",
                1,
                lambda _: datetime.now(UTC).replace(tzinfo=None).isoformat(),
            )
            connection.create_function("CONCAT", 2, lambda prefix, key: prefix + key)
            connection.create_function("GET_LOCK", 2, lambda *_: 1)
            with connection:
                yield connection

    with connect() as connection, connection.cursor() as cursor:
        connection.executescript("""
            CREATE TABLE listings (
                id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL DEFAULT 'default',
                title TEXT NOT NULL, city TEXT NOT NULL, district TEXT, layout TEXT, area_sqm INTEGER,
                monthly_rent_cny INTEGER NOT NULL, min_lease_months INTEGER, address TEXT,
                monthly_management_fee_cny INTEGER, agency_fee_cny INTEGER, deposit_cny INTEGER,
                source_kind TEXT NOT NULL, source_name TEXT NOT NULL, source_note TEXT, snapshot_date DATE NOT NULL
            );
            CREATE TABLE listing_external_sources (
                listing_id TEXT PRIMARY KEY REFERENCES listings(id) ON DELETE CASCADE, metadata_json TEXT NOT NULL
            );
            CREATE TABLE listing_field_confirmations (
                listing_id TEXT REFERENCES listings(id) ON DELETE CASCADE, field_name TEXT,
                value_json TEXT NOT NULL, confirmed_at DATETIME NOT NULL, PRIMARY KEY (listing_id, field_name)
            );
        """)
        workspaces.initialize_workspaces(cursor)
        initialize_documents(cursor)
        initialize_skills(cursor)
        workspaces.seed_default_workspace(cursor)
        store.initialize_agent(cursor)
        initialize_approvals(cursor)
        memories.initialize_memories(cursor)
        initialize_viewings(cursor)
        initialize_schedule_guard(cursor)
        cursor.execute("""
            INSERT INTO listings (id, title, city, monthly_rent_cny, min_lease_months, source_kind, source_name, snapshot_date)
            VALUES ('demo-005', '西兴一居', '杭州', 3300, 3, 'demo', '合成样本', '2026-12-01')
        """)
    for module in (store, workspaces, listings, memories, viewings):
        monkeypatch.setattr(module, "connect", connect)
    for module in (workspace_api, service):
        monkeypatch.setattr(module, "settings", lambda: AgentSettings(mode="demo"))
    return connect


@pytest.fixture
def client(offline_db):
    with TestClient(app) as test_client:
        yield test_client


def create_workspace(client, name="测试工作区", **profile):
    response = client.post("/api/workspaces", json={"name": name, **profile})
    assert response.status_code == 201, response.text
    assert response.headers["Cache-Control"] == "no-store"
    return response.json()


def create_session(client, workspace_id, **body):
    response = client.post(
        f"/api/workspaces/{workspace_id}/sessions", json=body or None
    )
    assert response.status_code == 201, response.text
    return response.json()


def legacy_proposal(path, text):
    """Seed a pre-task card via the synchronous service for compatibility tests."""
    from uuid import uuid4

    from app.agent import service, store

    _, _, _, workspace, _, session = path.split("/")
    request = store.register_turn(
        session, None, uuid4().hex, text, workspace_id=workspace
    )
    turn = service.run_turn(
        session, None, text, request_id=request.request_id, workspace_id=workspace
    )
    assert turn.task_id is None
    return turn.model_dump(mode="json")


def stream(client, path, text, number=1):
    response = client.post(
        f"{path}/turns/stream", json={"request_id": f"{number:032x}", "text": text}
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    return [
        (kind.removeprefix("event: "), json.loads(payload.removeprefix("data: ")))
        for kind, payload in (
            frame.splitlines() for frame in response.text.strip().split("\n\n")
        )
    ]


def test_workspace_crud_validation_and_last_workspace_protection(client):
    initial = client.get("/api/workspaces")
    assert initial.headers["Cache-Control"] == "no-store"
    [default] = initial.json()
    assert (default["id"], default["name"], default["listing_count"]) == (
        "default",
        "默认找房工作区",
        1,
    )
    added = create_workspace(client, "  杭州找房  ", city="杭州", lease_months=6)
    assert added["name"] == "杭州找房"
    assert (added["session_count"], added["listing_count"], added["pending_count"]) == (
        0,
        0,
        0,
    )
    path = f"/api/workspaces/{added['id']}"
    for body in (
        {},
        {"name": "  "},
        {"name": None},
        {"preferences_text": None},
        {"id": "fake"},
    ):
        response = client.patch(path, json=body)
        assert response.status_code == 422
        assert response.headers["Cache-Control"] == "no-store"
    updated = client.patch(
        path, json={"name": "换城市", "city": None, "max_monthly_rent_cny": 3500}
    )
    assert updated.status_code == 200
    row = updated.json()
    assert (
        row["name"],
        row["city"],
        row["lease_months"],
        row["max_monthly_rent_cny"],
    ) == ("换城市", None, 6, 3500)
    assert [item["id"] for item in client.get("/api/workspaces").json()] == [
        added["id"],
        "default",
    ]

    # The default can be deleted if another workspace remains.
    assert client.delete("/api/workspaces/default").json() == {
        "deleted": True,
        "id": "default",
    }
    protected = client.delete(path)
    assert protected.status_code == 409
    assert protected.headers["Cache-Control"] == "no-store"
    assert protected.json()["detail"] == {
        "code": "last_workspace_protected",
        "message": "至少保留一个工作区。",
    }
    for response in (
        client.delete("/api/workspaces/missing"),
        client.patch("/api/workspaces/missing", json={"name": "无"}),
        client.post("/api/workspaces/missing/sessions"),
        client.get("/api/workspaces/missing/sessions"),
    ):
        assert response.status_code == 404
        assert response.headers["Cache-Control"] == "no-store"
        assert response.json()["detail"]["code"] == "workspace_not_found"


def test_workspace_session_history_inherits_facts_and_checks_ownership(client):
    workspace = create_workspace(
        client, city="杭州", max_monthly_rent_cny=3200, lease_months=9
    )
    workspace_id = workspace["id"]
    collection = f"/api/workspaces/{workspace_id}/sessions"
    first = create_session(client, workspace_id)
    second = create_session(client, workspace_id, title="  周末看房  ")
    assert first["title"] == "新对话" and first["token"]
    assert second["title"] == "周末看房" and second["workspace_id"] == workspace_id
    path = f"{collection}/{first['id']}"
    legacy = f"/api/agent/sessions/{first['id']}"
    response = client.get(path)
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    assert response.json()["facts"] == {
        "city": "杭州",
        "max_monthly_rent_cny": 3200,
        "lease_months": 9,
        "candidates": [],
        "appointment_id": None,
        "last_confirmed_draft_id": None,
        "temporary_search": None,
        "search_clarification": None,
        "search_scopes": [],
        "dealbreaker_confirmation": None,
        "relaxed_dealbreakers": {},
    }
    assert client.get(path, params={"before": 0}).status_code == 422
    assert client.get(legacy).status_code == 401
    assert (
        client.get(
            legacy, headers={"Authorization": f"Bearer {first['token']}"}
        ).status_code
        == 200
    )

    listing = client.get(collection).json()
    assert [row["id"] for row in listing] == [second["id"], first["id"]]
    assert listing[0] == {
        "id": second["id"],
        "workspace_id": workspace_id,
        "title": "周末看房",
        "mode": "demo",
        "turn_count": 0,
        "has_pending": False,
        "last_message_preview": None,
        "updated_at": listing[0]["updated_at"],
    }
    wrong = f"/api/workspaces/default/sessions/{first['id']}"
    for response in (
        client.get(wrong),
        client.patch(wrong, json={"title": "跨工作区"}),
        client.delete(wrong),
        client.post(
            f"{wrong}/turns/stream", json={"request_id": "1" * 32, "text": "帮我找房"}
        ),
    ):
        assert response.status_code == 404
        assert response.json()["detail"]["code"] == "session_not_found"
    assert client.patch(path, json={"title": "  "}).status_code == 422
    assert (
        client.patch(path, json={"title": "  改了标题  "}).json()["title"] == "改了标题"
    )
    assert client.get(collection).json()[0]["id"] == first["id"]
    assert client.delete(path).json() == {"deleted": True, "id": first["id"]}
    assert client.get(path).json()["detail"]["code"] == "session_not_found"
    assert [row["id"] for row in client.get(collection).json()] == [second["id"]]
    assert client.get("/api/workspaces").json()[0]["session_count"] == 1


def test_workspace_stream_sets_title_injects_profile_and_replays_durable_turn(
    client, monkeypatch
):
    workspace_id = create_workspace(
        client, city="杭州", max_monthly_rent_cny=3500, lease_months=6
    )["id"]
    ws_path = f"/api/workspaces/{workspace_id}"
    session = create_session(client, workspace_id)
    path = f"{ws_path}/sessions/{session['id']}"
    before = client.get(path).json()["updated_at"]
    workspace_before = client.patch(
        ws_path,
        json={"destination_address": "杭州东站", "preferences_text": "希望靠近地铁"},
    ).json()["updated_at"]
    prompts = []

    def capture(*args, **kwargs):
        messages, metrics = prepare_messages(*args, **kwargs)
        state = messages[-2]["content"].removeprefix("结构化事实：")
        prompts.append(json.loads(state))
        return messages, metrics

    monkeypatch.setattr(service, "prepare_messages", capture)
    text = "  帮我找房\n   " + "甲" * 45 + "  "
    events = stream(client, path, text)
    assert [kind for kind, _ in events] == [
        "progress",
        "progress",
        "progress",
        "progress",
        "completed",
    ]
    turn = events[-1][1]
    assert events[0] == (
        "progress",
        {"stage": "task_started", "task_id": turn["task_id"]},
    )
    assert turn["trace"]["result"]["ids"] == []
    assert prompts[0]["workspace"] == {
        "id": workspace_id,
        "destination_address": "杭州东站",
        "preferences_text": "希望靠近地铁",
        "saved_listing_count": 0,
        "saved_listing_titles": [],
    }
    title = "帮我找房 " + "甲" * 22 + "…"
    view = client.get(path).json()
    assert view["title"] == title and len(title) == 28
    assert view["updated_at"] > before
    assert client.get("/api/workspaces").json()[0]["updated_at"] > workspace_before
    [summary] = client.get(f"{ws_path}/sessions").json()
    assert summary["last_message_preview"] == turn["reply"][:120]
    assert summary["turn_count"] == 1
    assert stream(client, path, text)[-1] == ("completed", turn)
    assert len(prompts) == 1 and len(client.get(path).json()["turns"]) == 1
    assert client.get(path, params={"before": turn["id"]}).json()["turns"] == []
    assert stream(client, path, "再帮我找房", number=2)[-1][0] == "completed"
    assert client.get(path).json()["title"] == title


def test_empty_workspace_context_reports_no_saved_listings_and_demo_uses_profile_destination():
    context = Context(
        facts=Facts(
            city="杭州",
            candidates=[
                {"id": "id", "title": "一居", "city": "杭州", "monthly_rent_cny": 3200}
            ],
        ),
        pending=None,
        summary="",
        summarized_through=0,
        history=[],
        now=datetime.now(UTC),
    )
    text = "比较第一套的通勤"
    messages, _ = prepare_messages(context, text, allowed_tools(text), 11500, 650)
    state = json.loads(messages[-2]["content"].removeprefix("结构化事实："))
    assert state["workspace"]["saved_listing_count"] == 0
    assert state["workspace"]["saved_listing_titles"] == []
    assert state["facts"]["candidates"][0]["saved_in_workspace"] is False
    context.destination_address = "杭州东站"
    decision = service.demo_decision(text, context)
    assert decision.arguments["destination"] == {"city": "杭州", "address": "杭州东站"}


def test_workspace_listings_and_external_ids_are_isolated(
    client, monkeypatch, offline_db
):
    first = create_workspace(client)["id"]
    second = create_workspace(client)["id"]
    assert client.get("/api/listings", params={"workspace_id": first}).json() == []
    manual = {
        "title": "手动录入",
        "city": "杭州",
        "monthly_rent_cny": 3000,
        "min_lease_months": 3,
    }
    added = client.post("/api/listings", params={"workspace_id": first}, json=manual)
    assert added.status_code == 201
    listing_id = added.json()["id"]
    assert (
        client.post(
            "/api/listings", params={"workspace_id": "missing"}, json=manual
        ).status_code
        == 404
    )
    assert listings.list_listings([listing_id])[0].id == listing_id
    assert listings.list_listings([listing_id], workspace_id="default") == []
    assert listings.list_listings([listing_id], workspace_id=first)[0].id == listing_id
    filters = {"city": "杭州", "max_monthly_rent_cny": 3500, "lease_months": 6}
    result = client.get(
        "/api/listings/search", params=filters | {"workspace_id": first}
    ).json()
    assert [item["id"] for item in result["matches"]] == [listing_id]
    result = client.get(
        "/api/listings/search", params=filters | {"workspace_id": second}
    ).json()
    assert result["matches"] == [] and result["empty_reason"] == "no_city_matches"

    now = datetime.now(UTC)
    source = listings.ExternalSource(
        provider="beike",
        reference="hz01",
        url="https://hz.ke.com/zufang/hz01.html",
        queried_at=now,
        rent_from_cny=3000,
        rent_to_cny=3400,
    )
    published = listings.Listing(
        id="external-1",
        title="外部房源",
        city="杭州",
        monthly_rent_cny=3400,
        source_kind="external",
        source_name="贝壳",
        snapshot_date=now.date(),
        external_source=source,
    )
    monkeypatch.setattr(listing_sources, "resolve_external", lambda _: published)
    selection = filters | {"reference": "hz01", "provider": "beike"}
    save = "/api/listings/external/save"
    default_row = client.post(save, json=selection)
    assert default_row.status_code == 201 and default_row.json()["id"] == published.id
    first_row = client.post(save, json=selection | {"workspace_id": first})
    second_row = client.post(save, json=selection, params={"workspace_id": second})
    for workspace_id, response in ((first, first_row), (second, second_row)):
        assert response.status_code == 201, response.text
        assert (
            response.json()["id"]
            == uuid5(
                NAMESPACE_URL,
                f"{workspace_id}:{source.provider}:{source.reference}:{source.url}",
            ).hex
        )
    # Different room types at the same store URL must stay distinct in non-default workspaces.
    shared_url = "https://www.iguanyu.com/hz/guanyudetail/87/336"
    room_a = listings.Listing(
        id="guanyu-room-a",
        title="冠寓单间A",
        city="杭州",
        monthly_rent_cny=939,
        source_kind="external",
        source_name="龙湖冠寓",
        snapshot_date=now.date(),
        external_source=listings.ExternalSource(
            provider="guanyu",
            reference="87:336:room-a",
            url=shared_url,
            queried_at=now,
            rent_from_cny=690,
            rent_to_cny=939,
        ),
    )
    room_b = room_a.model_copy(
        update={
            "id": "guanyu-room-b",
            "title": "冠寓单间B",
            "monthly_rent_cny": 1070,
            "external_source": room_a.external_source.model_copy(
                update={
                    "reference": "87:336:room-b",
                    "rent_from_cny": 823,
                    "rent_to_cny": 1070,
                }
            ),
        }
    )
    saved_a = listings.save_external_listing(room_a, workspace_id=first)
    saved_b = listings.save_external_listing(room_b, workspace_id=first)
    assert saved_a.id != saved_b.id
    saved_by_id = {item.id: item for item in listings.list_listings(workspace_id=first)}
    assert saved_by_id[saved_a.id].monthly_rent_cny == 939
    assert saved_by_id[saved_b.id].monthly_rent_cny == 1070
    first_id = first_row.json()["id"]
    second_id = second_row.json()["id"]
    assert len({first_id, second_id, published.id}) == 3
    assert (
        client.patch(
            f"/api/listings/{first_id}", json={"monthly_rent_cny": 3199}
        ).status_code
        == 200
    )
    resaved = client.post(save, json=selection | {"workspace_id": first}).json()
    assert resaved["id"] == first_id and resaved["monthly_rent_cny"] == 3199
    [second_record] = client.get(
        "/api/listings", params={"workspace_id": second}
    ).json()
    assert (
        second_record["id"] == second_id and second_record["monthly_rent_cny"] == 3400
    )
    assert (
        client.get(
            "/api/listings", params={"workspace_id": "invalid workspace"}
        ).status_code
        == 422
    )
    assert client.delete(f"/api/workspaces/{first}").status_code == 200
    with offline_db() as connection:
        metadata = connection.execute(
            "SELECT listing_id FROM listing_external_sources"
        ).fetchall()
        confirmations = connection.execute(
            "SELECT listing_id FROM listing_field_confirmations"
        ).fetchall()
    assert {row["listing_id"] for row in metadata} == {second_id, published.id}
    assert confirmations == []


def test_workspace_viewings_conflicts_and_deletion_cleanup(client, offline_db):
    workspace_id = create_workspace(
        client, city="杭州", max_monthly_rent_cny=3500, lease_months=6
    )["id"]
    ws_path = f"/api/workspaces/{workspace_id}"
    added = client.post(
        "/api/listings",
        params={"workspace_id": workspace_id},
        json={
            "title": "测试房源",
            "city": "杭州",
            "monthly_rent_cny": 3200,
            "min_lease_months": 3,
        },
    ).json()
    slot = {
        "starts_at": "2030-06-05T09:00:00+08:00",
        "ends_at": "2030-06-05T09:30:00+08:00",
    }
    view_path = "/api/viewings"
    payload = {"operation": "create", "slot": slot}
    default_draft = client.post(
        f"{view_path}/drafts", json=payload | {"listing_id": "demo-005"}
    ).json()
    default_appointment = client.post(
        f"{view_path}/drafts/{default_draft['id']}/confirm"
    ).json()
    assert default_appointment["status"] == "applied"
    other_draft = client.post(
        f"{view_path}/drafts",
        params={"workspace_id": workspace_id},
        json=payload | {"listing_id": added["id"]},
    )
    assert other_draft.status_code == 201
    assert (
        client.post(
            f"{view_path}/drafts/{other_draft.json()['id']}/confirm",
            params={"workspace_id": workspace_id},
        ).status_code
        == 200
    )
    overlap = client.post(
        f"{view_path}/drafts",
        params={"workspace_id": workspace_id},
        json=payload | {"listing_id": added["id"]},
    )
    assert (
        overlap.status_code == 409
        and overlap.json()["detail"]["code"] == "viewing_overlap"
    )
    availability = client.put(
        f"{view_path}/listings/{added['id']}/availability",
        params={"workspace_id": workspace_id},
        json={"status": "available", "source_note": "已确认在租"},
    )
    assert availability.status_code == 200
    session = create_session(client, workspace_id, title="保留手动标题")
    path = f"{ws_path}/sessions/{session['id']}"
    assert stream(client, path, "帮我找房")[-1][1]["trace"]["result"]["ids"] == [
        added["id"]
    ]
    turn = stream(client, path, "安排第一套看房，2030-06-05 10:00 到 10:30", number=2)[
        -1
    ][1]
    assert (
        turn["trace"]["tool"] == "manage_viewing"
        and turn["trace"]["status"] == "needs_input"
    )
    [summary] = client.get(f"{ws_path}/sessions").json()
    assert summary["has_pending"] and summary["title"] == "保留手动标题"
    current = client.get("/api/workspaces").json()[0]
    assert (
        current["session_count"],
        current["pending_count"],
        current["listing_count"],
    ) == (1, 1, 1)
    default = client.get(view_path).json()
    custom = client.get(view_path, params={"workspace_id": workspace_id}).json()
    assert [row["id"] for row in default["candidates"]] == ["demo-005"]
    assert [row["listing_id"] for row in default["appointments"]] == ["demo-005"]
    assert default["drafts"] == []
    assert custom["candidates"][0]["availability"]["status"] == "available"
    assert [row["listing_id"] for row in custom["appointments"]] == [added["id"]]
    assert custom["drafts"] == []
    with (
        offline_db() as connection,
        connection.cursor() as cursor,
        pytest.raises(viewings.ViewingError, match="找不到该看房草稿"),
    ):
        viewings.confirm_draft(default_draft["id"], cursor, workspace_id=workspace_id)
    action_id = turn["trace"]["result"]["pending_action"]["id"]
    confirmed = client.post(f"{path}/approvals/{action_id}/approve").json()
    assert confirmed["status"] == "approved"
    assert client.get(path).json()["pending"] is None
    assert client.get("/api/workspaces").json()[0]["pending_count"] == 0
    appointment_id = confirmed["result"]["appointment_id"]
    repeated = client.post(f"{path}/approvals/{action_id}/approve")
    assert repeated.status_code == 200
    assert repeated.json()["result"]["appointment_id"] == appointment_id
    assert (
        len(
            client.get(view_path, params={"workspace_id": workspace_id}).json()[
                "appointments"
            ]
        )
        == 2
    )
    assert client.delete(ws_path).json() == {"deleted": True, "id": workspace_id}
    assert client.get(view_path).json() == default
    with offline_db() as connection:
        for table in (
            "agent_turn_requests",
            "agent_tool_runs",
            "agent_turns",
            "agent_sessions",
            "viewing_listing_availability",
        ):
            assert (
                connection.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()["n"]
                == 0
            )


def test_agent_import_and_comparison_use_the_workspace_candidate_pool(client):
    workspace_id = create_workspace(client, city="杭州")["id"]
    session = create_session(client, workspace_id)
    path = f"/api/workspaces/{workspace_id}/sessions/{session['id']}"
    imported = stream(client, path, "补录房源：滨江开间，杭州 3000 元，3 个月")[-1][1]
    action = imported["trace"]["result"]["pending_action"]
    assert (
        client.get("/api/listings", params={"workspace_id": workspace_id}).json() == []
    )
    approved = client.post(f"{path}/approvals/{action['id']}/approve")
    assert approved.status_code == 200, approved.text
    listing_id = approved.json()["result"]["listing_id"]
    assert [
        record["id"]
        for record in client.get(
            "/api/listings", params={"workspace_id": workspace_id}
        ).json()
    ] == [listing_id]
    assert [record["id"] for record in client.get("/api/listings").json()] == [
        "demo-005"
    ]
    comparison = stream(client, path, "比较第一套", number=2)[-1][1]["trace"]
    assert comparison["status"] == "ok"
    assert comparison["result"]["ids"] == [listing_id]


def test_workspace_migration_handles_partial_schema_and_existing_indexes():
    from app.agent.workspace_compat import upgrade_v1_workspace_schema

    cursor = Mock()
    cursor.fetchall.side_effect = [
        [{"Field": "workspace_id"}],
        [],
        [{"Field": "title"}, {"Field": "workspace_id"}],
        [{"Key_name": "agent_workspace_sessions"}],
    ]
    upgrade_v1_workspace_schema(cursor)
    alters = [
        call.args[0]
        for call in cursor.execute.call_args_list
        if call.args[0].startswith("ALTER")
    ]
    assert alters == [
        "ALTER TABLE listings ADD INDEX listings_workspace (workspace_id, source_kind, snapshot_date, id)",
        "ALTER TABLE agent_sessions ADD COLUMN updated_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6), "
        "ADD COLUMN archived TINYINT(1) NOT NULL DEFAULT 0",
    ]
