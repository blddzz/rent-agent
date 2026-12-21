import json
import sqlite3
from contextlib import closing

import pytest
from fastapi.testclient import TestClient
from test_sqlite_backend import database_file as database_file
from test_workspaces import create_session, create_workspace, legacy_proposal, stream

from app.agent import service
from app.agent.policy import Decision, NativeReply
from app.init_db import initialize_database
from app.integrations.model import AgentSettings, Model
from app.main import app

DRAFTS = "/api/viewings/drafts"
RESPOND = NativeReply("请查看处理结果。")


@pytest.fixture
def client(database_file, monkeypatch):
    initialize_database()
    monkeypatch.setattr(
        service, "settings", lambda: AgentSettings(_env_file=None, mode="model")
    )
    return TestClient(app)


def slot(start, end):
    return {
        "starts_at": f"2035-06-05T{start}:00+08:00",
        "ends_at": f"2035-06-05T{end}:00+08:00",
    }


def listing(client, workspace_id, title):
    response = client.post(
        "/api/listings",
        params={"workspace_id": workspace_id},
        json={"title": title, "city": "杭州", "monthly_rent_cny": 3000},
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


def draft(client, *, workspace_id="default", **data):
    response = client.post(DRAFTS, params={"workspace_id": workspace_id}, json=data)
    assert response.status_code == 201, response.text
    return response.json()


def confirm(client, draft_id, *, workspace_id="default"):
    response = client.post(
        f"{DRAFTS}/{draft_id}/confirm", params={"workspace_id": workspace_id}
    )
    assert response.status_code == 200, response.text
    return response.json()["result_appointment_id"]


def add_appointment(client, listing_id, start, end, *, workspace_id="default"):
    return confirm(
        client,
        draft(
            client,
            workspace_id=workspace_id,
            operation="create",
            listing_id=listing_id,
            slot=slot(start, end),
        )["id"],
        workspace_id=workspace_id,
    )


def set_availability(
    client, listing_id, status, source_note, *, workspace_id="default"
):
    response = client.put(
        f"/api/viewings/listings/{listing_id}/availability",
        params={"workspace_id": workspace_id},
        json={"status": status, "source_note": source_note},
    )
    assert response.status_code == 200, response.text
    return response.json()


def schedule(client, workspace_id):
    response = client.get("/api/viewings", params={"workspace_id": workspace_id})
    assert response.status_code == 200, response.text
    return response.json()


def session_path(client, workspace_id):
    session = create_session(client, workspace_id)
    return f"/api/workspaces/{workspace_id}/sessions/{session['id']}"


def request_viewing(client, monkeypatch, path, *, number=1, legacy=False, **arguments):
    def choose(_model, messages, tools, **_kwargs):
        for message in messages:
            if message["content"].startswith("本轮工具调用及结果：\n"):
                [observation] = json.loads(message["content"].split("\n", 1)[1])
                if observation["status"] == "needs_input":
                    assert "manage_viewing" in tools
                    assert "不要再调用任何工具" in messages[-1]["content"]
                return RESPOND
        return [Decision("manage_viewing", arguments, "model")]

    monkeypatch.setattr(Model, "choose_many", choose)
    if legacy:
        return legacy_proposal(path, "帮我处理看房预约。")["trace"]["steps"][0]
    events = stream(client, path, "帮我处理看房预约。", number=number)
    event, turn = events[-1]
    assert event == "completed", turn
    assert turn["trace"]["steps"][0]["tool"] == "manage_viewing", turn["trace"]
    return turn["trace"]["steps"][0]


def request_reschedule(client, monkeypatch, path, proposed_slot, **target):
    return request_viewing(
        client, monkeypatch, path, operation="reschedule", slot=proposed_slot, **target
    )


def approve(client, path, step, operation="approve"):
    action_id = step["result"]["pending_action"]["id"]
    return client.post(f"{path}/approvals/{action_id}/{operation}")


def use_demo_mode(monkeypatch):
    monkeypatch.setattr(
        service, "settings", lambda: AgentSettings(_env_file=None, mode="demo")
    )


def test_demo_explicit_appointment_id_overrides_listing_and_latest(client, monkeypatch):
    use_demo_mode(monkeypatch)
    workspace = create_workspace(client, max_monthly_rent_cny=4000)["id"]
    first = listing(client, workspace, "西湖一居")
    second = listing(client, workspace, "滨江开间")
    chosen = add_appointment(client, first, "00:15", "00:45", workspace_id=workspace)
    latest = add_appointment(client, second, "11:00", "11:30", workspace_id=workspace)
    path = session_path(client, workspace)
    before = schedule(client, workspace)["appointments"]

    proposed = legacy_proposal(path, f"取消滨江开间的看房预约 {chosen}。")
    assert proposed["trace"]["arguments"]["appointment_id"] == chosen
    assert (
        proposed["trace"]["result"]["pending_action"]["preview"]["房源"] == "西湖一居"
    )
    assert schedule(client, workspace)["appointments"] == before
    _, confirmed = stream(client, path, "批准", number=2)[-1]
    assert confirmed["trace"]["result"]["appointment_id"] == chosen
    assert "西湖一居" in confirmed["reply"]
    assert "2035-06-05（周二）00:15–00:45" in confirmed["reply"]
    assert {
        item["id"]: item["status"]
        for item in schedule(client, workspace)["appointments"]
    } == {chosen: "cancelled", latest: "confirmed"}


@pytest.mark.parametrize("when", ["before_proposal", "after_proposal"])
def test_demo_cancellation_checks_current_budget(client, monkeypatch, when):
    use_demo_mode(monkeypatch)
    workspace = create_workspace(client, max_monthly_rent_cny=4000)["id"]
    listing_id = listing(client, workspace, "西湖一居")
    appointment = add_appointment(
        client, listing_id, "09:00", "09:30", workspace_id=workspace
    )
    path = session_path(client, workspace)
    if when == "after_proposal":
        proposed = legacy_proposal(path, f"取消看房预约 {appointment}。")
        assert proposed["trace"]["status"] == "needs_input"
    result = client.patch(
        f"/api/workspaces/{workspace}", json={"max_monthly_rent_cny": 2900}
    )
    assert result.status_code == 200

    text = "批准" if when == "after_proposal" else f"取消看房预约 {appointment}。"
    _, blocked = stream(client, path, text, number=2)[-1]
    assert blocked["trace"]["result"]["code"] == "pending_exceeds_budget"
    assert schedule(client, workspace)["appointments"][0]["status"] == "confirmed"
    action = client.get(path).json()["pending_action"]
    assert (action is not None) == (when == "after_proposal")


@pytest.mark.parametrize("when", ["before_proposal", "after_proposal"])
def test_cancelling_an_off_market_listing_only_updates_local_schedule(
    client, monkeypatch, when
):
    use_demo_mode(monkeypatch)
    workspace = create_workspace(client, max_monthly_rent_cny=4000)["id"]
    listing_id = listing(client, workspace, "西湖一居")
    appointment = add_appointment(
        client, listing_id, "09:00", "09:30", workspace_id=workspace
    )
    path = session_path(client, workspace)

    def mark_off_market():
        set_availability(
            client,
            listing_id,
            "off_market",
            "离线夹具标记已租出",
            workspace_id=workspace,
        )

    if when == "before_proposal":
        mark_off_market()
    _, proposal = stream(client, path, f"取消看房预约 {appointment}。")[-1]
    action = proposal["trace"]["result"]["pending_action"]
    assert "取消原时段" in action["preview"]["时间影响"]
    assert "不会联系房东或中介" in action["preview"]["时间影响"]
    if when == "after_proposal":
        mark_off_market()
    response = client.post(f"{path}/approvals/{action['id']}/approve")
    assert response.status_code == 200, response.text
    assert schedule(client, workspace)["appointments"][0]["status"] == "cancelled"


def audit(database_file, listing_id):
    with closing(sqlite3.connect(database_file)) as connection:
        return connection.execute(
            "SELECT operation, status, result_appointment_id, applied_at FROM viewing_drafts "
            "WHERE listing_id = ? ORDER BY applied_at",
            (listing_id,),
        ).fetchall()


def test_viewing_approval_audits_create_reschedule_and_cancel_in_confirmation_order(
    client, monkeypatch, database_file
):
    workspace_id = create_workspace(client)["id"]
    first = listing(client, workspace_id, "西湖一居")
    second = listing(client, workspace_id, "滨江开间")
    path = session_path(client, workspace_id)

    step = request_viewing(
        client,
        monkeypatch,
        path,
        operation="create",
        listing_ref=first,
        slot=slot("09:00", "09:30"),
    )
    assert schedule(client, workspace_id)["appointments"] == []
    assert schedule(client, workspace_id)["drafts"] == []
    assert audit(database_file, first) == []
    created = approve(client, path, step)
    assert created.status_code == 200, created.text
    appointment_id = created.json()["result"]["appointment_id"]
    assert approve(client, path, step).json() == created.json()
    other_id = add_appointment(
        client, second, "11:00", "11:30", workspace_id=workspace_id
    )

    step = request_reschedule(
        client,
        monkeypatch,
        path,
        slot("13:00", "13:30"),
        number=2,
        appointment_id=appointment_id,
    )
    assert approve(client, path, step).status_code == 200
    reply = client.get(path).json()["turns"][-1]["reply"]
    assert "西湖一居" in reply and "2035-06-05（周二）13:00–13:30" in reply
    assert "已在本地日程改期" in reply and appointment_id not in reply

    step = request_viewing(client, monkeypatch, path, number=3, operation="cancel")
    preview = step["result"]["pending_action"]["preview"]
    assert preview["操作类型"] == "取消" and "13:00–13:30" in preview["原时段"]
    cancelled = approve(client, path, step)
    assert cancelled.status_code == 200, cancelled.text
    assert cancelled.json()["result"]["appointment_id"] == appointment_id
    assert approve(client, path, step).json() == cancelled.json()
    reply = client.get(path).json()["turns"][-1]["reply"]
    assert "西湖一居" in reply and "2035-06-05（周二）13:00–13:30" in reply
    assert "已取消本地预约" in reply and appointment_id not in reply
    assert client.get(path).json()["facts"]["appointment_id"] == appointment_id

    before = schedule(client, workspace_id)
    step = request_viewing(client, monkeypatch, path, number=4, operation="cancel")
    assert step["result"]["pending_action"]["preview"]["房源"] == "滨江开间"
    rejected = approve(client, path, step, "reject")
    assert rejected.status_code == 200, rejected.text
    assert approve(client, path, step, "reject").json() == rejected.json()
    assert approve(client, path, step).status_code == 409
    assert schedule(client, workspace_id) == before
    other, cancelled_appointment = before["appointments"]
    assert other["id"] == other_id and other["status"] == "confirmed"
    assert (
        cancelled_appointment["status"] == "cancelled"
        and cancelled_appointment["revision"] == 3
    )
    assert before["drafts"] == []
    rows = audit(database_file, first)
    assert [row[:3] for row in rows] == [
        (operation, "applied", appointment_id)
        for operation in ("create", "reschedule", "cancel")
    ]
    assert all(row[3] for row in rows)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("off_market", "listing_off_market"),
        ("overlap", "viewing_overlap"),
        ("buffer", "insufficient_travel_buffer"),
        ("revision", "stale_viewing_draft"),
        ("cancelled", "appointment_not_confirmed"),
        ("budget", "pending_exceeds_budget"),
    ],
)
@pytest.mark.parametrize("legacy", [True, False])
def test_approval_rechecks_changes_before_applying(
    client, monkeypatch, database_file, change, error, legacy
):
    workspace_id = create_workspace(client, max_monthly_rent_cny=4000)["id"]
    first = listing(client, workspace_id, "西湖一居")
    second = listing(client, workspace_id, "滨江开间")
    appointment_id = add_appointment(
        client, first, "09:00", "09:30", workspace_id=workspace_id
    )
    path = session_path(client, workspace_id)
    step = request_reschedule(
        client,
        monkeypatch,
        path,
        slot("13:00", "13:30"),
        appointment_id=appointment_id,
        legacy=legacy,
    )
    if change == "off_market":
        set_availability(
            client,
            first,
            "off_market",
            "房东确认已租出",
            workspace_id=workspace_id,
        )
    elif change in {"overlap", "buffer"}:
        start, end = ("13:15", "13:45") if change == "overlap" else ("13:45", "14:15")
        add_appointment(client, second, start, end, workspace_id=workspace_id)
    elif change == "revision":
        confirm(
            client,
            draft(
                client,
                workspace_id=workspace_id,
                operation="reschedule",
                appointment_id=appointment_id,
                slot=slot("10:00", "10:30"),
            )["id"],
            workspace_id=workspace_id,
        )
    elif change == "cancelled":
        confirm(
            client,
            draft(
                client,
                workspace_id=workspace_id,
                operation="cancel",
                appointment_id=appointment_id,
            )["id"],
            workspace_id=workspace_id,
        )
    else:
        response = client.patch(
            f"/api/workspaces/{workspace_id}", json={"max_monthly_rent_cny": 2900}
        )
        assert response.status_code == 200, response.text

    before = schedule(client, workspace_id)
    before_audit = audit(database_file, first)
    response = approve(client, path, step)
    if legacy:
        assert response.status_code == 409, response.text
        assert response.json()["detail"]["code"] == error
        session = client.get(path).json()
        assert session["pending_action"]["status"] == "pending"
    else:
        from test_agent_viewing_tasks import task_view

        assert response.status_code == 200
        receipt = response.json()
        assert receipt["status"] == "failed" and receipt["result"]["code"] == error
        assert approve(client, path, step).json() == receipt
        if change in ("overlap", "buffer", "revision"):
            session = task_view(
                client, path, "waiting_approval", after_action=receipt["id"]
            )
            assert session["pending_action"]["id"] != receipt["id"]
        else:
            session = task_view(client, path, "completed")
            assert session["pending_action"] is None
    assert schedule(client, workspace_id) == before
    assert audit(database_file, first) == before_audit
    assert session["facts"]["appointment_id"] is None


@pytest.mark.parametrize(
    "target_field", ["appointment_id", "listing_id", "listing_title"]
)
def test_reschedule_targets_one_appointment_then_waits_for_confirmation(
    client, monkeypatch, target_field
):
    workspace_id = create_workspace(client)["id"]
    title = "西湖一居"
    first = listing(client, workspace_id, title)
    second = listing(client, workspace_id, "滨江开间")
    chosen_id = confirm(
        client,
        draft(
            client,
            workspace_id=workspace_id,
            operation="create",
            listing_id=first,
            slot=slot("09:00", "09:30"),
        )["id"],
        workspace_id=workspace_id,
    )
    other_id = confirm(
        client,
        draft(
            client,
            workspace_id=workspace_id,
            operation="create",
            listing_id=second,
            slot=slot("11:00", "11:30"),
        )["id"],
        workspace_id=workspace_id,
    )
    original, other = schedule(client, workspace_id)["appointments"]
    path = session_path(client, workspace_id)
    target = {
        "appointment_id": {"appointment_id": chosen_id, "listing_ref": second},
        "listing_id": {"listing_ref": first},
        "listing_title": {"listing_ref": title},
    }[target_field]
    step = request_reschedule(
        client, monkeypatch, path, slot("13:00", "13:30"), **target
    )
    assert step["status"] == "needs_input"
    action = step["result"]["pending_action"]
    assert action["tool"] == "manage_viewing"
    assert action["preview"]["操作类型"] == "改期"
    before = schedule(client, workspace_id)
    assert before["appointments"] == [original, other]
    assert before["drafts"] == []
    url = f"{path}/approvals/{action['id']}/approve"
    approved = client.post(url)
    assert approved.status_code == 200, approved.text
    assert approved.json()["result"]["appointment_id"] == chosen_id
    assert client.post(url).json() == approved.json()
    after = schedule(client, workspace_id)
    appointments = {item["id"]: item for item in after["appointments"]}
    assert appointments[other_id] == other
    assert appointments[chosen_id]["slot"]["starts_at"] == "2035-06-05T05:00:00Z"
    assert appointments[chosen_id]["revision"] == original["revision"] + 1
    assert after["drafts"] == []
    assert client.get(path).json()["facts"]["appointment_id"] == chosen_id


def test_reschedule_without_target_uses_most_recent_confirmation_in_workspace(
    client, monkeypatch
):
    workspace_id = create_workspace(client)["id"]
    first = listing(client, workspace_id, "西湖一居")
    second = listing(client, workspace_id, "滨江开间")
    first_draft = draft(
        client,
        workspace_id=workspace_id,
        operation="create",
        listing_id=first,
        slot=slot("09:00", "09:30"),
    )
    second_draft = draft(
        client,
        workspace_id=workspace_id,
        operation="create",
        listing_id=second,
        slot=slot("11:00", "11:30"),
    )
    confirm(client, second_draft["id"], workspace_id=workspace_id)
    latest = confirm(client, first_draft["id"], workspace_id=workspace_id)
    confirm(client, second_draft["id"], workspace_id=workspace_id)
    path = session_path(client, workspace_id)

    step = request_reschedule(client, monkeypatch, path, slot("13:00", "13:30"))

    assert step["status"] == "needs_input"
    response = approve(client, path, step)
    assert response.status_code == 200, response.text
    assert response.json()["result"]["appointment_id"] == latest


@pytest.mark.parametrize("multiple_appointments", [False, True])
def test_reschedule_without_target_handles_legacy_confirmation_times(
    client, monkeypatch, database_file, multiple_appointments
):
    workspace_id = create_workspace(client)["id"]
    first = listing(client, workspace_id, "西湖一居")
    first_draft = draft(
        client,
        workspace_id=workspace_id,
        operation="create",
        listing_id=first,
        slot=slot("11:00", "11:30"),
    )
    if multiple_appointments:
        second = listing(client, workspace_id, "滨江开间")
        second_draft = draft(
            client,
            workspace_id=workspace_id,
            operation="create",
            listing_id=second,
            slot=slot("09:00", "09:30"),
        )
        confirm(client, second_draft["id"], workspace_id=workspace_id)
    latest = confirm(client, first_draft["id"], workspace_id=workspace_id)
    with closing(sqlite3.connect(database_file)) as old_database:
        old_database.execute("ALTER TABLE viewing_drafts DROP COLUMN applied_at")
        old_database.commit()
    initialize_database()

    before = schedule(client, workspace_id)
    path = session_path(client, workspace_id)
    step = request_reschedule(client, monkeypatch, path, slot("13:00", "13:30"))

    if multiple_appointments:
        assert step["status"] == "blocked"
        assert step["result"]["code"] == "appointment_confirmation_order_unknown"
        assert "请指定" in step["summary"]
        assert schedule(client, workspace_id) == before
        step = request_reschedule(
            client,
            monkeypatch,
            path,
            slot("13:00", "13:30"),
            number=2,
            appointment_id=latest,
        )
    assert step["status"] == "needs_input"
    response = approve(client, path, step)
    assert response.status_code == 200, response.text
    assert response.json()["result"]["appointment_id"] == latest


@pytest.mark.parametrize(
    ("target", "error", "summary"),
    [
        ("foreign_appointment", "appointment_not_found", "找不到该看房预约"),
        ("cancelled_appointment", "appointment_not_confirmed", "该预约已取消"),
        ("foreign_listing", "listing_reference_unresolved", "找不到对应的候选房源"),
        ("unbooked_listing", "appointment_not_found", "没有已确认的看房预约"),
        ("ambiguous_listing", "appointment_ambiguous", "请指定要改期的场次"),
    ],
)
def test_explicit_target_errors_leave_schedule_untouched(
    client, monkeypatch, target, error, summary
):
    workspace_id = create_workspace(client)["id"]
    first = listing(client, workspace_id, "西湖一居")
    second = listing(client, workspace_id, "滨江开间")
    unbooked = listing(client, workspace_id, "未约的开间")
    other_workspace_id = create_workspace(client, name="另一个工作区")["id"]
    foreign = listing(client, other_workspace_id, "另一个工作区的房源")
    foreign_appointment = add_appointment(
        client, foreign, "09:00", "09:30", workspace_id=other_workspace_id
    )
    add_appointment(client, first, "09:00", "09:30", workspace_id=workspace_id)
    add_appointment(client, first, "10:00", "10:30", workspace_id=workspace_id)
    cancelled = add_appointment(
        client, second, "11:00", "11:30", workspace_id=workspace_id
    )
    confirm(
        client,
        draft(
            client,
            workspace_id=workspace_id,
            operation="cancel",
            appointment_id=cancelled,
        )["id"],
        workspace_id=workspace_id,
    )
    targets = {
        "foreign_appointment": {
            "appointment_id": foreign_appointment,
            "listing_ref": first,
        },
        "cancelled_appointment": {"appointment_id": cancelled},
        "foreign_listing": {"listing_ref": foreign},
        "unbooked_listing": {"listing_ref": unbooked},
        "ambiguous_listing": {"listing_ref": first},
    }
    before = schedule(client, workspace_id)
    foreign_before = schedule(client, other_workspace_id)

    step = request_reschedule(
        client,
        monkeypatch,
        session_path(client, workspace_id),
        slot("13:00", "13:30"),
        **targets[target],
    )

    assert step["status"] == "blocked"
    assert step["result"]["code"] == error
    assert summary in step["summary"]
    if target == "ambiguous_listing":
        assert "09:00–09:30" in step["summary"]
        assert "10:00–10:30" in step["summary"]
    assert schedule(client, workspace_id) == before
    assert schedule(client, other_workspace_id) == foreign_before


@pytest.mark.parametrize(
    ("start", "end", "off_market", "error"),
    [
        ("10:45", "11:15", False, "viewing_overlap"),
        ("11:45", "12:15", False, "insufficient_travel_buffer"),
        ("13:00", "13:30", True, "listing_off_market"),
    ],
)
def test_reschedule_checks_calendar_and_availability_before_proposing(
    client, monkeypatch, start, end, off_market, error
):
    workspace_id = create_workspace(client)["id"]
    first = listing(client, workspace_id, "西湖一居")
    second = listing(client, workspace_id, "滨江开间")
    chosen = add_appointment(client, first, "09:00", "09:30", workspace_id=workspace_id)
    other = add_appointment(client, second, "11:00", "11:30", workspace_id=workspace_id)
    if off_market:
        set_availability(
            client,
            first,
            "off_market",
            "房东已经租出",
            workspace_id=workspace_id,
        )
    before = schedule(client, workspace_id)

    step = request_reschedule(
        client,
        monkeypatch,
        session_path(client, workspace_id),
        slot(start, end),
        appointment_id=chosen,
    )

    assert step["status"] == "blocked"
    assert step["result"]["code"] == error
    if not off_market:
        assert step["result"]["conflicting_appointment_id"] == other
    assert schedule(client, workspace_id) == before


def test_list_viewings_reads_workspace_schedule_in_a_parallel_batch(
    client, monkeypatch
):
    workspace_id = create_workspace(client, city="杭州")["id"]
    other_workspace = create_workspace(client, name="另一个工作区")["id"]
    first = listing(client, workspace_id, "西湖一居")
    second = listing(client, workspace_id, "滨江开间")
    third = listing(client, workspace_id, "城西小屋")
    elsewhere = listing(client, other_workspace, "其他工作区房源")
    confirmed = add_appointment(
        client, first, "09:00", "09:30", workspace_id=workspace_id
    )
    cancelled = add_appointment(
        client, first, "10:00", "10:30", workspace_id=workspace_id
    )
    confirm(
        client,
        draft(
            client,
            workspace_id=workspace_id,
            operation="cancel",
            appointment_id=cancelled,
        )["id"],
        workspace_id=workspace_id,
    )
    other_confirmed = add_appointment(
        client, third, "13:00", "13:30", workspace_id=workspace_id
    )
    add_appointment(client, elsewhere, "09:00", "09:30", workspace_id=other_workspace)
    pending = draft(
        client,
        workspace_id=workspace_id,
        operation="create",
        listing_id=second,
        slot=slot("11:00", "11:30"),
    )
    draft(
        client,
        workspace_id=other_workspace,
        operation="create",
        listing_id=elsewhere,
        slot=slot("11:00", "11:30"),
    )
    for listing_id, status in [(first, "available"), (second, "off_market")]:
        set_availability(
            client,
            listing_id,
            status,
            "房东核对记录",
            workspace_id=workspace_id,
        )

    observed = []

    def choose(_model, messages, tools, **_kwargs):
        assert "list_viewings" in tools
        for message in messages:
            if message["content"].startswith("本轮工具调用及结果：\n"):
                observed.extend(json.loads(message["content"].split("\n", 1)[1]))
                return RESPOND
        return [
            Decision("list_viewings", {}, "model"),
            Decision(
                "search_listings",
                {"scope": "workspace", "max_monthly_rent_cny": 4000},
                "model",
            ),
        ]

    monkeypatch.setattr(Model, "choose_many", choose)
    path = session_path(client, workspace_id)
    events = stream(client, path, "查看工作区看房安排和候选房源。")
    [turn] = client.get(path).json()["turns"]
    step, search = turn["trace"]["steps"]
    assert step["tool"] == "list_viewings" and step["status"] == "ok"
    assert step["parallel_group"] == search["parallel_group"] == 1
    assert (
        step["summary"] == "已确认看房预约 2 场，待确认看房草稿 1 份，候选房源 3 套。"
    )
    [finished] = [
        payload
        for kind, payload in events
        if kind == "progress"
        and payload.get("stage") == "tool_finished"
        and payload.get("tool") == "list_viewings"
    ]
    assert finished["summary"] == step["summary"]
    result = step["result"]
    current = schedule(client, workspace_id)
    assert result["appointments"] == [
        a for a in current["appointments"] if a["id"] in {confirmed, other_confirmed}
    ]
    assert result["drafts"] == [pending]
    assert {item["id"] for item in result["candidates"]} == {first, second, third}
    assert result["candidates"] == current["candidates"]
    [observation] = [item for item in observed if item["tool"] == "list_viewings"]
    assert observation["result"] == result
