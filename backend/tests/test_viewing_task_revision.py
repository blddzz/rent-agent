import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

from fastapi.testclient import TestClient
from test_agent_viewing_tasks import TASK_TEXT, task_fixture, task_view
from test_agent_viewings import (
    add_appointment,
    confirm,
    draft,
    listing,
    schedule,
    slot,
    use_demo_mode,
)
from test_agent_viewings import client as client
from test_sqlite_backend import database_file as database_file
from test_streaming_parallel_cancel import live_reply, model_gateway
from test_workspaces import stream

from app import db
from app.main import app


def revise_url(path, view):
    return f"{path}/tasks/{view['task']['id']}/revise"


def approve(client, path, action):
    response = client.post(f"{path}/approvals/{action['id']}/approve")
    assert response.status_code == 200, response.text
    return response.json()


def test_revision_is_recorded_and_only_supersedes_the_card_on_success(
    client, monkeypatch
):
    use_demo_mode(monkeypatch)
    workspace, path, _, _ = task_fixture(client)
    stream(client, path, TASK_TEXT)
    first = task_view(client, path, "waiting_approval")
    action = first["pending_action"]
    assert first["task"]["can_revise"] is True
    endpoint = revise_url(path, first)
    invalid = client.post(
        endpoint, json={"pending_action_id": action["id"], "text": " "}
    )
    assert invalid.status_code == 422
    assert client.get(path).json()["pending_action"] == action

    text = "全部改到 2035-06-10 下午。"
    data = {"pending_action_id": action["id"], "text": text}
    accepted = client.post(endpoint, json=data)
    assert accepted.status_code == 200, accepted.text
    assert [turn["text"] for turn in accepted.json()["turns"] if turn["text"]] == [
        TASK_TEXT,
        text,
    ]
    assert accepted.json()["resolved_actions"][0]["status"] == "expired"
    stale = client.post(endpoint, json=data)
    assert stale.status_code == 409, stale.text
    assert stale.json()["detail"]["code"] == "task_revision_conflict"
    old_approval = client.post(f"{path}/approvals/{action['id']}/approve")
    assert old_approval.status_code == 409
    assert old_approval.json()["detail"]["code"] == "action_expired"
    assert schedule(client, workspace)["appointments"] == []
    task_view(client, path, "waiting_approval", after_action=action["id"])


def test_revision_replans_completed_and_remaining_viewings_in_one_task(
    client, monkeypatch
):
    use_demo_mode(monkeypatch)
    workspace, path, titles, ids = task_fixture(client)
    stream(client, path, TASK_TEXT)
    first = task_view(client, path, "waiting_approval")
    original = approve(client, path, first["pending_action"])
    second = task_view(
        client, path, "waiting_approval", after_action=first["pending_action"]["id"]
    )
    data = {
        "pending_action_id": second["pending_action"]["id"],
        "text": "全部改到 2035-06-10 下午。",
    }
    assert client.post(revise_url(path, second), json=data).status_code == 200
    action_id = data["pending_action_id"]
    for index, title in enumerate(titles):
        revised = task_view(client, path, "waiting_approval", after_action=action_id)
        assert revised["task"]["id"] == first["task"]["id"]
        action = revised["pending_action"]
        assert action["preview"]["房源"] == title
        assert "2035-06-10" in action["preview"]["新时段"]
        assert action["preview"]["操作类型"] == ("改期" if index == 0 else "新建")
        if index == 0:
            [current] = schedule(client, workspace)["appointments"]
            assert current["slot"] == original["result"]["slot"]
            assert "2035-06-05" in action["preview"]["原时段"]
        approve(client, path, action)
        action_id = action["id"]
    task_view(client, path, "completed")
    appointments = schedule(client, workspace)["appointments"]
    assert [item["listing_id"] for item in appointments] == ids
    assert appointments[0]["id"] == original["result"]["appointment_id"]
    assert all(
        item["slot"]["starts_at"].startswith("2035-06-10") for item in appointments
    )


def test_revision_clarification_resumes_same_task_without_authorizing_a_write(
    client, monkeypatch
):
    use_demo_mode(monkeypatch)
    workspace, path, titles, _ = task_fixture(client)
    stream(client, path, TASK_TEXT)
    first = task_view(client, path, "waiting_approval")
    original = approve(client, path, first["pending_action"])
    second = task_view(
        client, path, "waiting_approval", after_action=first["pending_action"]["id"]
    )
    old_card = second["pending_action"]["id"]
    task_id = first["task"]["id"]
    revision = "  全部改期。 "
    response = client.post(
        revise_url(path, second), json={"pending_action_id": old_card, "text": revision}
    )
    assert response.status_code == 200, response.text
    waiting = task_view(client, path, "waiting_input")
    assert waiting["task"]["id"] == task_id
    assert waiting["pending_action"] is None
    assert "日期" in waiting["task"]["question"]
    assert [turn["text"] for turn in waiting["turns"] if turn["text"]] == [
        TASK_TEXT,
        revision,
    ]
    assert (
        next(card for card in waiting["resolved_actions"] if card["id"] == old_card)[
            "status"
        ]
        == "expired"
    )

    data = {"request_id": "ab" * 16, "text": "  2035-06-10 下午。 "}
    answer_url = f"{path}/tasks/{task_id}/answer"
    receipt = client.post(answer_url, json=data)
    assert receipt.status_code == 200, receipt.text
    revised = task_view(client, path, "waiting_approval")
    assert revised["task"]["id"] == task_id
    [answer] = revised["task"]["inputs"]
    assert answer["text"] == data["text"]
    assert answer["status"] == "processed"
    assert answer["after_turn_id"] == waiting["turns"][-1]["id"]
    action = revised["pending_action"]
    assert action["id"] != old_card
    assert action["preview"]["房源"] == titles[0]
    assert action["preview"]["操作类型"] == "改期"
    assert "2035-06-10" in action["preview"]["新时段"]
    assert client.post(answer_url, json=data).json()["input"] == answer
    assert client.get(path).json()["pending_action"]["id"] == action["id"]
    [appointment] = schedule(client, workspace)["appointments"]
    assert appointment["slot"] == original["result"]["slot"]


def test_two_windows_cannot_both_approve_and_revise_the_same_card(client, monkeypatch):
    use_demo_mode(monkeypatch)
    workspace, path, _, _ = task_fixture(client)
    stream(client, path, TASK_TEXT)
    view = task_view(client, path, "waiting_approval")
    action = view["pending_action"]["id"]
    text = "全部改到 2035-06-10。"
    barrier = Barrier(2)

    def submit(revising):
        barrier.wait(timeout=5)
        if revising:
            return client.post(
                revise_url(path, view), json={"pending_action_id": action, "text": text}
            )
        return client.post(f"{path}/approvals/{action}/approve")

    with ThreadPoolExecutor(max_workers=2) as pool:
        approval, revision = pool.map(submit, (False, True))
    assert sorted([approval.status_code, revision.status_code]) == [200, 409]
    following = task_view(client, path, "waiting_approval", after_action=action)
    was_approved = approval.status_code == 200
    assert following["resolved_actions"][0]["status"] == (
        "approved" if was_approved else "expired"
    )
    assert len(schedule(client, workspace)["appointments"]) == int(was_approved)
    assert sum(turn["text"] == text for turn in following["turns"]) == int(
        not was_approved
    )
    if not was_approved:
        assert (
            "2035-06-10（周日）09:00–09:30"
            in following["pending_action"]["preview"]["新时段"]
        )


def test_revision_can_cancel_identified_off_market_appointment_and_continue(
    client, monkeypatch
):
    use_demo_mode(monkeypatch)
    workspace, path, titles, ids = task_fixture(client)
    stream(client, path, TASK_TEXT)
    first = task_view(client, path, "waiting_approval")["pending_action"]
    original = approve(client, path, first)
    second = task_view(client, path, "waiting_approval", after_action=first["id"])
    unavailable = client.put(
        f"/api/viewings/listings/{ids[0]}/availability",
        params={"workspace_id": workspace},
        json={"status": "off_market", "source_note": "离线夹具标记已租出"},
    )
    assert unavailable.status_code == 200
    pending = second["pending_action"]["id"]
    revised = client.post(
        revise_url(path, second),
        json={"pending_action_id": pending, "text": f"取消{titles[0]}的看房预约。"},
    )
    assert revised.status_code == 200, revised.text
    cancellation = task_view(client, path, "waiting_approval", after_action=pending)[
        "pending_action"
    ]
    assert cancellation["preview"]["操作类型"] == "取消"
    assert cancellation["preview"]["房源"] == titles[0]
    assert schedule(client, workspace)["appointments"][0]["status"] == "confirmed"
    cancelled = approve(client, path, cancellation)
    assert cancelled["result"]["appointment_id"] == original["result"]["appointment_id"]
    assert schedule(client, workspace)["appointments"][0]["status"] == "cancelled"
    independent = task_view(
        client, path, "waiting_approval", after_action=cancellation["id"]
    )
    assert independent["pending_action"]["preview"]["房源"] == titles[1]


def test_approval_conflict_uses_a_fresh_card_and_keeps_the_conflicting_entry(
    client, monkeypatch
):
    use_demo_mode(monkeypatch)
    workspace, path, titles, _ = task_fixture(client)
    stream(client, path, TASK_TEXT)
    first = task_view(client, path, "waiting_approval")["pending_action"]
    blocker = listing(client, workspace, "另一个已确认预约")
    blocker_id = add_appointment(
        client, blocker, "08:30", "08:45", workspace_id=workspace
    )
    failed = approve(client, path, first)
    assert failed["status"] == "failed"
    assert failed["result"]["code"] == "insufficient_travel_buffer"
    view = task_view(client, path, "waiting_approval", after_action=first["id"])
    alternative = view["pending_action"]
    assert alternative["preview"]["房源"] == titles[0]
    assert "09:30–10:00" in alternative["preview"]["新时段"]
    assert approve(client, path, first) == failed
    assert [item["id"] for item in schedule(client, workspace)["appointments"]] == [
        blocker_id
    ]
    approve(client, path, alternative)
    assert len(schedule(client, workspace)["appointments"]) == 2
    task_view(client, path, "waiting_approval", after_action=alternative["id"])


def test_proposal_conflict_offers_a_checked_slot_without_writing(client, monkeypatch):
    use_demo_mode(monkeypatch)
    workspace, path, titles, _ = task_fixture(client)
    blocker = listing(client, workspace, "已确认的行程")
    blocker_id = add_appointment(
        client, blocker, "09:00", "09:30", workspace_id=workspace
    )
    stream(client, path, TASK_TEXT)
    pending = task_view(client, path, "waiting_approval")["pending_action"]
    assert pending["preview"]["房源"] == titles[0]
    assert "10:00–10:30" in pending["preview"]["新时段"]
    assert [item["id"] for item in schedule(client, workspace)["appointments"]] == [
        blocker_id
    ]


def test_stale_reschedule_checks_current_times_after_restart_before_renewing_approval(
    client, monkeypatch
):
    use_demo_mode(monkeypatch)
    workspace, path, _, _ = task_fixture(client)
    stream(client, path, TASK_TEXT)
    first = task_view(client, path, "waiting_approval")["pending_action"]
    original = approve(client, path, first)
    second = task_view(client, path, "waiting_approval", after_action=first["id"])
    pending = second["pending_action"]["id"]
    revision_text = " 全部改到 2035-06-10 下午。\n"
    response = client.post(
        revise_url(path, second),
        json={"pending_action_id": pending, "text": revision_text},
    )
    assert response.status_code == 200
    proposal = task_view(client, path, "waiting_approval", after_action=pending)[
        "pending_action"
    ]
    appointment_id = original["result"]["appointment_id"]
    confirm(
        client,
        draft(
            client,
            operation="reschedule",
            appointment_id=appointment_id,
            slot=slot("08:00", "08:30"),
            workspace_id=workspace,
        )["id"],
        workspace_id=workspace,
    )
    commit = db.SqliteConnection.commit

    class ProcessExit(BaseException):
        pass

    def exit_after_failed_approval(connection):
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT id FROM agent_pending_actions WHERE id = %s AND status = 'failed'",
                (proposal["id"],),
            )
            failed = cursor.fetchone() is not None
        commit(connection)
        if failed:
            raise ProcessExit()

    with monkeypatch.context() as crash:
        crash.setattr(db.SqliteConnection, "commit", exit_after_failed_approval)
        interrupted = TestClient(app, raise_server_exceptions=False).post(
            f"{path}/approvals/{proposal['id']}/approve"
        )
        assert interrupted.status_code == 500
    persisted = client.get(path).json()
    assert persisted["task"]["status"] == "running"
    assert persisted["pending_action"] is None
    failed = persisted["resolved_actions"][-1]
    assert failed["id"] == proposal["id"]
    assert failed["result"]["code"] == "stale_viewing_draft"

    with TestClient(app) as restarted:
        resumed = task_view(
            restarted, path, "waiting_approval", after_action=proposal["id"]
        )
        renewed = resumed["pending_action"]
        assert resumed["task"]["id"] == second["task"]["id"]
        assert [turn["text"] for turn in resumed["turns"] if turn["text"]] == [
            TASK_TEXT,
            revision_text,
        ]
        assert len(resumed["turns"]) == len(persisted["turns"]) + 1
        assert approve(restarted, path, proposal) == failed
        assert "08:00–08:30" in renewed["preview"]["原时段"]
        assert renewed["preview"]["新时段"] == proposal["preview"]["新时段"]
        [before] = schedule(restarted, workspace)["appointments"]
        assert before["revision"] == 2
        receipt = approve(restarted, path, renewed)
        assert receipt["status"] == "approved"
        assert approve(restarted, path, renewed) == receipt
        [after] = schedule(restarted, workspace)["appointments"]
        assert after["id"] == appointment_id
        assert after["revision"] == 3
        following = task_view(
            restarted, path, "waiting_approval", after_action=renewed["id"]
        )
        assert len(following["turns"]) == len(resumed["turns"]) + 1


def test_no_replacement_outside_requested_window_preserves_other_work(
    client, monkeypatch
):
    use_demo_mode(monkeypatch)
    workspace, path, titles, _ = task_fixture(client)
    stream(client, path, TASK_TEXT)
    first = task_view(client, path, "waiting_approval")
    pending = first["pending_action"]["id"]
    text = f"{titles[0]}改到 2035-06-10 下午。"
    assert (
        client.post(
            revise_url(path, first), json={"pending_action_id": pending, "text": text}
        ).status_code
        == 200
    )
    proposal = task_view(client, path, "waiting_approval", after_action=pending)[
        "pending_action"
    ]
    blocker = listing(client, workspace, "已占满下午")
    occupied = {
        key: value.replace("2035-06-05", "2035-06-10")
        for key, value in slot("13:00", "18:00").items()
    }
    blocker_id = confirm(
        client,
        draft(
            client,
            operation="create",
            listing_id=blocker,
            slot=occupied,
            workspace_id=workspace,
        )["id"],
        workspace_id=workspace,
    )
    assert approve(client, path, proposal)["result"]["code"] == "viewing_overlap"
    view = task_view(client, path, "waiting_approval", after_action=proposal["id"])
    assert "没有可用的替代时间" in view["turns"][-1]["reply"]
    assert view["pending_action"]["preview"]["房源"] == titles[1]
    assert "2035-06-05" in view["pending_action"]["preview"]["新时段"]
    assert [item["id"] for item in schedule(client, workspace)["appointments"]] == [
        blocker_id
    ]


def test_an_already_moved_appointment_needs_no_new_card_or_write(client, monkeypatch):
    use_demo_mode(monkeypatch)
    workspace, path, titles, _ = task_fixture(client)
    stream(client, path, TASK_TEXT)
    first = task_view(client, path, "waiting_approval")["pending_action"]
    original = approve(client, path, first)
    second = task_view(client, path, "waiting_approval", after_action=first["id"])
    pending = second["pending_action"]["id"]
    assert (
        client.post(
            revise_url(path, second),
            json={"pending_action_id": pending, "text": "全部改到 2035-06-10 下午。"},
        ).status_code
        == 200
    )
    proposal = task_view(client, path, "waiting_approval", after_action=pending)[
        "pending_action"
    ]
    desired = {
        key: value.replace("2035-06-05", "2035-06-10")
        for key, value in slot("13:00", "13:30").items()
    }
    appointment_id = original["result"]["appointment_id"]
    confirm(
        client,
        draft(
            client,
            operation="reschedule",
            appointment_id=appointment_id,
            slot=desired,
            workspace_id=workspace,
        )["id"],
        workspace_id=workspace,
    )
    approve(client, path, proposal)
    following = task_view(client, path, "waiting_approval", after_action=proposal["id"])
    assert "当前日程已符合要求" in following["turns"][-1]["reply"]
    assert following["pending_action"]["preview"]["房源"] == titles[1]
    [appointment] = schedule(client, workspace)["appointments"]
    assert appointment["id"] == appointment_id
    assert appointment["revision"] == 2


def test_revision_preserves_an_appointment_cancelled_elsewhere(client, monkeypatch):
    use_demo_mode(monkeypatch)
    workspace, path, titles, _ = task_fixture(client)
    stream(client, path, TASK_TEXT)
    first = task_view(client, path, "waiting_approval")["pending_action"]
    appointment_id = approve(client, path, first)["result"]["appointment_id"]
    second = task_view(client, path, "waiting_approval", after_action=first["id"])
    confirm(
        client,
        draft(
            client,
            operation="cancel",
            appointment_id=appointment_id,
            workspace_id=workspace,
        )["id"],
        workspace_id=workspace,
    )

    pending = second["pending_action"]["id"]
    assert (
        client.post(
            revise_url(path, second),
            json={"pending_action_id": pending, "text": "全部改到 2035-06-10 下午。"},
        ).status_code
        == 200
    )

    following = task_view(client, path, "waiting_approval", after_action=pending)
    assert following["pending_action"]["preview"]["房源"] == titles[1]
    [appointment] = schedule(client, workspace)["appointments"]
    assert appointment["id"] == appointment_id
    assert appointment["status"] == "cancelled"
    second_action = following["pending_action"]
    approve(client, path, second_action)
    third = task_view(
        client, path, "waiting_approval", after_action=second_action["id"]
    )
    assert third["pending_action"]["preview"]["房源"] == titles[2]
    approve(client, path, third["pending_action"])
    finished = task_view(client, path, "completed")
    assert "原预约已取消" in finished["turns"][-1]["reply"]


def test_model_revises_the_order_with_mixed_viewing_operations(client, monkeypatch):
    workspace, path, titles, ids = task_fixture(client)
    initial = [
        (
            "manage_viewing",
            {"operation": "create", "listing_ref": title, "slot": slot(start, end)},
        )
        for title, (start, end) in zip(
            titles,
            [("09:00", "09:30"), ("11:00", "11:30"), ("13:00", "13:30")],
            strict=True,
        )
    ]
    revised_calls = []
    revision_text = "顺序反过来，排到下一天。"
    planning = Event()
    finish_planning = Event()

    def respond(request):
        messages = json.loads(request.content)["messages"]
        if revision_text in messages[-1]["content"]:
            planning.set()
            assert finish_planning.wait(8)
            return live_reply("openai", calls=revised_calls)
        return live_reply("openai", calls=initial)

    model_gateway(monkeypatch, "openai", initial, respond)
    stream(client, path, TASK_TEXT)
    first = task_view(client, path, "waiting_approval")["pending_action"]
    original_decision = approve(client, path, first)
    original = original_decision["result"]["appointment_id"]
    second = task_view(client, path, "waiting_approval", after_action=first["id"])
    for name, ref, start, end in zip(
        ("create", "create", "reschedule"),
        (ids[2], ids[1], original),
        ("09:00", "11:00", "13:00"),
        ("09:30", "11:30", "13:30"),
        strict=True,
    ):
        parameter = "appointment_id" if name == "reschedule" else "listing_ref"
        revised_calls.append(
            (
                "manage_viewing",
                {
                    "operation": name,
                    parameter: ref,
                    "slot": {
                        key: value.replace("2035-06-05", "2035-06-06")
                        for key, value in slot(start, end).items()
                    },
                },
            )
        )
    pending = second["pending_action"]["id"]
    data = {"pending_action_id": pending, "text": revision_text}
    try:
        assert client.post(revise_url(path, second), json=data).status_code == 200
        assert planning.wait(5)
        running = client.get(path).json()
        assert running["task"]["status"] == "running"
        assert running["pending_action"] is None
        stale = client.post(f"{path}/approvals/{pending}/approve")
        assert stale.status_code == 409
        assert stale.json()["detail"]["code"] == "action_expired"
        assert approve(client, path, first) == original_decision
        assert (
            client.post(revise_url(path, second), json=data).json()["detail"]["code"]
            == "task_revision_conflict"
        )
    finally:
        finish_planning.set()
    for title in reversed(titles):
        view = task_view(client, path, "waiting_approval", after_action=pending)
        action = view["pending_action"]
        assert action["preview"]["房源"] == title
        assert "2035-06-06" in action["preview"]["新时段"]
        assert view["turns"][-1]["trace"]["decision_source"] == "model"
        assert approve(client, path, action)["status"] == "approved"
        pending = action["id"]
    task_view(client, path, "completed")
    appointments = schedule(client, workspace)["appointments"]
    assert [item["listing_id"] for item in appointments] == list(reversed(ids))
    assert appointments[-1]["id"] == original


def test_model_can_identify_a_cancellation_elsewhere_in_the_schedule(
    client, monkeypatch
):
    workspace, path, titles, _ = task_fixture(client)
    outside_title = "独立日程的预约"
    outside = listing(client, workspace, outside_title)
    appointment_id = add_appointment(
        client, outside, "07:00", "07:30", workspace_id=workspace
    )
    initial = [
        (
            "manage_viewing",
            {"operation": "create", "listing_ref": title, "slot": slot(start, end)},
        )
        for title, (start, end) in zip(
            titles,
            [("09:00", "09:30"), ("11:00", "11:30"), ("13:00", "13:30")],
            strict=True,
        )
    ]
    revision_text = f"把{outside_title}从日程里删掉。"

    def respond(request):
        messages = json.loads(request.content)["messages"]
        if revision_text in messages[-1]["content"]:
            return live_reply(
                "openai",
                calls=[
                    (
                        "manage_viewing",
                        {"operation": "cancel", "appointment_id": appointment_id},
                    )
                ],
            )
        return live_reply("openai", calls=initial)

    model_gateway(monkeypatch, "openai", initial, respond)
    stream(client, path, TASK_TEXT)
    first = task_view(client, path, "waiting_approval")
    pending = first["pending_action"]["id"]
    response = client.post(
        revise_url(path, first),
        json={"pending_action_id": pending, "text": revision_text},
    )
    assert response.status_code == 200, response.text
    revised = task_view(client, path, "waiting_approval", after_action=pending)
    cancellation = revised["pending_action"]
    assert cancellation["preview"]["操作类型"] == "取消"
    assert cancellation["preview"]["房源"] == outside_title
    assert schedule(client, workspace)["appointments"][0]["status"] == "confirmed"
    assert (
        approve(client, path, cancellation)["result"]["appointment_id"]
        == appointment_id
    )
    assert schedule(client, workspace)["appointments"][0]["status"] == "cancelled"
    following = task_view(
        client, path, "waiting_approval", after_action=cancellation["id"]
    )
    assert following["pending_action"]["preview"]["房源"] == titles[0]
