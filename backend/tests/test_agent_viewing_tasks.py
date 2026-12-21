import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from sqlite3 import OperationalError
from threading import Barrier, Event
from time import monotonic, sleep

from fastapi.testclient import TestClient
from test_agent_viewings import (
    add_appointment,
    listing,
    schedule,
    session_path,
    set_availability,
    slot,
    use_demo_mode,
)
from test_agent_viewings import client as client
from test_sqlite_backend import database_file as database_file
from test_streaming_parallel_cancel import live_reply, model_gateway
from test_workspaces import create_workspace, stream

from app import db
from app.agent import stream as agent_stream
from app.main import app

TASK_TEXT = (
    "安排 2035-06-05 看房：西湖一居 09:00 到 09:30，"
    "滨江开间 11:00 到 11:30，余杭两居 13:00 到 13:30。"
)


def task_fixture(client):
    workspace = create_workspace(client)["id"]
    titles = ["西湖一居", "滨江开间", "余杭两居"]
    ids = [listing(client, workspace, title) for title in titles]
    return workspace, session_path(client, workspace), titles, ids


def task_view(client, path, status, *, after_action=None):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        response = client.get(path)
        assert response.status_code == 200, response.text
        view = response.json()
        if (view.get("task") or {}).get("status") == status and (
            after_action is None or view["task"]["pending_action_id"] != after_action
        ):
            return view
        sleep(0.025)
    raise AssertionError(view)


def test_saved_viewings_pause_and_continue_in_the_same_demo_task(client, monkeypatch):
    use_demo_mode(monkeypatch)
    workspace, path, titles, ids = task_fixture(client)
    text = TASK_TEXT
    event, first_turn = stream(client, path, text)[-1]
    assert event == "completed"
    assert (
        first_turn["trace"]["result"]["pending_action"]["preview"]["房源"] == titles[0]
    )

    for index, title in enumerate(titles):
        view = task_view(client, path, "waiting_approval")
        action = view["pending_action"]
        assert action["preview"]["房源"] == title
        assert len(view["turns"]) == index + 1
        assert all(turn["task_id"] == view["task"]["id"] for turn in view["turns"])
        assert [turn["text"] for turn in view["turns"]] == [text] + [""] * index
        blocked = client.post(
            f"{path}/turns/stream",
            json={"request_id": f"{10 + index:032x}", "text": "请先查询日程"},
        )
        assert blocked.status_code == 409
        endpoint = f"{path}/approvals/{action['id']}/approve"
        approved = client.post(endpoint)
        assert approved.status_code == 200, approved.text
        assert approved.json()["result"]["listing_id"] == ids[index]
        assert client.post(endpoint).json() == approved.json()
        if index + 1 < len(titles):
            task_view(client, path, "waiting_approval", after_action=action["id"])

    final = task_view(client, path, "completed")
    assert final["pending_action"] is None
    assert [turn["text"] for turn in final["turns"]] == [text, "", "", ""]
    assert all(title in final["turns"][-1]["reply"] for title in titles)
    assert [
        item["listing_id"] for item in schedule(client, workspace)["appointments"]
    ] == ids


def test_first_decision_wins_and_stopping_expires_only_unresolved_viewing(
    client, monkeypatch
):
    use_demo_mode(monkeypatch)
    workspace, path, titles, ids = task_fixture(client)
    stream(client, path, TASK_TEXT)
    first = task_view(client, path, "waiting_approval")["pending_action"]
    assert client.post(f"{path}/approvals/{first['id']}/approve").status_code == 200
    second_view = task_view(client, path, "waiting_approval", after_action=first["id"])
    second = second_view["pending_action"]
    assert second["preview"]["房源"] == titles[1]
    decision_url = f"{path}/approvals/{second['id']}"
    # Once a decision commits, even simultaneous replays from two windows see it.
    rejected = client.post(f"{decision_url}/reject")
    assert rejected.status_code == 200
    barrier = Barrier(2)

    def submit(decision):
        barrier.wait(timeout=5)
        return client.post(f"{decision_url}/{decision}")

    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(submit, ("reject", "approve")))
    assert responses[0].json() == rejected.json()
    assert responses[1].status_code == 409
    third_view = task_view(client, path, "waiting_approval", after_action=second["id"])
    third = third_view["pending_action"]
    assert third["preview"]["房源"] == titles[2]
    assert len(third_view["turns"]) == 3
    stop_url = f"{path}/tasks/{third_view['task']['id']}/stop"
    stopped = client.post(stop_url)
    assert stopped.status_code == 200, stopped.text
    assert stopped.json()["task"]["status"] == "stopped"
    assert client.post(stop_url).json() == stopped.json()
    assert client.post(f"{path}/approvals/{third['id']}/approve").status_code == 409
    final = client.get(path).json()
    assert final["pending_action"] is None
    assert [
        (action["id"], action["status"]) for action in final["resolved_actions"]
    ] == [
        (first["id"], "approved"),
        (second["id"], "rejected"),
        (third["id"], "expired"),
    ]
    assert [
        "已加入本地日程" in final["turns"][-1]["reply"],
        "已拒绝" in final["turns"][-1]["reply"],
        "中止后未办理" in final["turns"][-1]["reply"],
    ] == [True, True, True]
    assert [
        item["listing_id"] for item in schedule(client, workspace)["appointments"]
    ] == ids[:1]


def test_viewing_task_records_failed_approval_against_current_workspace(
    client, monkeypatch
):
    use_demo_mode(monkeypatch)
    workspace, path, titles, ids = task_fixture(client)
    stream(client, path, TASK_TEXT)
    first = task_view(client, path, "waiting_approval")["pending_action"]
    set_availability(
        client, ids[0], "off_market", "离线夹具标记已租出", workspace_id=workspace
    )
    endpoint = f"{path}/approvals/{first['id']}/approve"
    failure = client.post(endpoint)
    assert failure.status_code == 200, failure.text
    assert failure.json()["status"] == "failed"
    assert failure.json()["result"]["code"] == "listing_off_market"
    assert client.post(endpoint).json() == failure.json()
    following = task_view(client, path, "waiting_approval", after_action=first["id"])
    assert following["pending_action"]["preview"]["房源"] == titles[1]
    assert following["resolved_actions"] == [failure.json()]
    reply = following["turns"][-1]["reply"]
    assert titles[0] in reply and "下架" in reply and reply.count("已跳过") == 1
    assert schedule(client, workspace)["appointments"] == []


def test_startup_resumes_committed_approval_after_dispatch_was_interrupted(
    client, monkeypatch
):
    use_demo_mode(monkeypatch)
    workspace, path, titles, ids = task_fixture(client)
    stream(client, path, TASK_TEXT)
    first = task_view(client, path, "waiting_approval")["pending_action"]

    # Interrupt dispatch after the HTTP transaction commits, as an exit at that point would.
    with monkeypatch.context() as crash:
        crash.setattr(agent_stream, "start_turn", lambda *_args, **_kwargs: None)
        approved = client.post(f"{path}/approvals/{first['id']}/approve")
        assert approved.status_code == 200, approved.text
    before_startup = client.get(path).json()
    assert before_startup["task"]["status"] == "running"
    assert before_startup["pending_action"] is None
    assert schedule(client, workspace)["appointments"][0]["listing_id"] == ids[0]

    with TestClient(app) as restarted:
        resumed = task_view(
            restarted, path, "waiting_approval", after_action=first["id"]
        )
        assert resumed["task"]["id"] == before_startup["task"]["id"]
        assert resumed["pending_action"]["preview"]["房源"] == titles[1]
        assert len(resumed["turns"]) == 2
        assert (
            restarted.post(f"{path}/approvals/{first['id']}/approve").json()
            == approved.json()
        )
        assert [
            item["listing_id"]
            for item in schedule(restarted, workspace)["appointments"]
        ] == ids[:1]


def test_approval_commit_with_lost_acknowledgment_reuses_the_appointment(
    client, monkeypatch
):
    use_demo_mode(monkeypatch)
    workspace, path, titles, ids = task_fixture(client)
    stream(client, path, TASK_TEXT)
    initial = task_view(client, path, "waiting_approval")
    first = initial["pending_action"]
    commit = db.SqliteConnection.commit
    lost_ack = Event()

    def lose_ack_after_write(connection):
        with connection.cursor() as cursor:
            cursor.execute("SELECT id FROM viewing_appointments")
            should_disconnect = cursor.fetchone() is not None and not lost_ack.is_set()
        commit(connection)
        if should_disconnect:
            lost_ack.set()
            raise OperationalError("offline fixture: write committed, ack lost")

    monkeypatch.setattr(db.SqliteConnection, "commit", lose_ack_after_write)
    endpoint = f"{path}/approvals/{first['id']}/approve"
    receipt = client.post(endpoint)
    assert lost_ack.is_set()
    assert receipt.status_code == 200, receipt.text
    assert receipt.json()["status"] == "approved"
    following = task_view(client, path, "waiting_approval", after_action=first["id"])
    assert following["task"]["id"] == initial["task"]["id"]
    assert following["pending_action"]["preview"]["房源"] == titles[1]
    assert following["resolved_actions"] == [receipt.json()]
    assert len(following["turns"]) == 2
    assert client.post(endpoint).json() == receipt.json()
    assert [
        item["listing_id"] for item in schedule(client, workspace)["appointments"]
    ] == ids[:1]


def test_uncommitted_approval_is_verified_before_offering_fresh_approval(
    client, monkeypatch
):
    use_demo_mode(monkeypatch)
    workspace, path, titles, ids = task_fixture(client)
    stream(client, path, TASK_TEXT)
    initial = task_view(client, path, "waiting_approval")
    first = initial["pending_action"]
    committing, disconnect = Event(), Event()
    commit = db.SqliteConnection.commit

    def lose_write_before_commit(connection):
        with connection.cursor() as cursor:
            cursor.execute("SELECT id FROM viewing_appointments")
            if cursor.fetchone() and not committing.is_set():
                committing.set()
                assert disconnect.wait(timeout=5)
                raise OperationalError("offline fixture: connection lost before commit")
        commit(connection)

    monkeypatch.setattr(db.SqliteConnection, "commit", lose_write_before_commit)
    endpoint = f"{path}/approvals/{first['id']}/approve"
    with ThreadPoolExecutor(max_workers=1) as pool:
        approval = pool.submit(client.post, endpoint)
        try:
            assert committing.wait(timeout=5)
            checking = client.get(path).json()
            assert checking["task"]["status"] == "verifying"
            assert checking["pending_action"] is None
            assert checking["resolved_actions"][0]["status"] == "verifying"
            summaries = client.get(f"/api/workspaces/{workspace}/sessions").json()
            assert summaries[0]["has_pending"] is False
            assert schedule(client, workspace)["appointments"] == []
            revision = client.post(
                f"{path}/tasks/{checking['task']['id']}/revise",
                json={"pending_action_id": first["id"], "text": "全部改到周日。"},
            )
            assert revision.status_code == 409
            assert revision.json()["detail"]["code"] == "task_revision_conflict"
            repeated = client.post(endpoint)
            assert repeated.status_code == 200, repeated.text
            assert repeated.json() == checking["resolved_actions"][0]
            assert client.get(path).json()["turns"] == initial["turns"]
        finally:
            disconnect.set()
        receipt = approval.result(timeout=5)
    assert receipt.status_code == 200, receipt.text
    assert receipt.json()["result"]["code"] == "approval_not_applied"
    following = task_view(client, path, "waiting_approval", after_action=first["id"])
    assert following["task"]["id"] == initial["task"]["id"]
    fresh = following["pending_action"]
    assert fresh["preview"]["房源"] == titles[0]
    assert client.post(endpoint).json() == receipt.json()
    assert schedule(client, workspace)["appointments"] == []
    assert client.post(f"{path}/approvals/{fresh['id']}/approve").status_code == 200
    assert [
        item["listing_id"] for item in schedule(client, workspace)["appointments"]
    ] == ids[:1]


def test_stopping_while_checking_survives_a_restart_before_the_write(
    client, monkeypatch
):
    use_demo_mode(monkeypatch)
    workspace, path, _, _ = task_fixture(client)
    stream(client, path, TASK_TEXT)
    initial = task_view(client, path, "waiting_approval")
    first = initial["pending_action"]
    accepted, disconnect = Event(), Event()
    commit = db.SqliteConnection.commit

    class ProcessExit(BaseException):
        pass

    def stop_after_acceptance_commit(connection):
        with connection.cursor() as cursor:
            cursor.execute("SELECT id FROM agent_tasks WHERE status = 'verifying'")
            should_exit = cursor.fetchone() is not None and not accepted.is_set()
        commit(connection)
        if should_exit:
            accepted.set()
            assert disconnect.wait(timeout=5)
            raise ProcessExit()

    monkeypatch.setattr(db.SqliteConnection, "commit", stop_after_acceptance_commit)
    endpoint = f"{path}/approvals/{first['id']}/approve"
    stop_url = f"{path}/tasks/{initial['task']['id']}/stop"
    with ThreadPoolExecutor(max_workers=1) as pool:
        approval = pool.submit(
            TestClient(app, raise_server_exceptions=False).post, endpoint
        )
        try:
            assert accepted.wait(timeout=5)
            stopped = client.post(stop_url)
            assert stopped.status_code == 200, stopped.text
            assert stopped.json()["task"]["stop_requested"] is True
            assert stopped.json()["pending_action"] is None
        finally:
            disconnect.set()
        assert approval.result(timeout=5).status_code == 500

    with TestClient(app) as restarted:
        final = task_view(restarted, path, "stopped")
        assert final["task"]["id"] == initial["task"]["id"]
        assert final["pending_action"] is None
        assert final["resolved_actions"][0]["result"]["code"] == "approval_not_applied"
        assert "中止后未办理" in final["turns"][-1]["reply"]
        assert schedule(restarted, workspace)["appointments"] == []
        assert restarted.post(stop_url).json() == final


def test_streaming_model_plan_keeps_order_and_reuses_tool_approvals(
    client, monkeypatch
):
    workspace, path, titles, ids = task_fixture(client)
    calls = [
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
    model_gateway(
        monkeypatch,
        "openai",
        calls,
        lambda _request: live_reply("openai", text="让我先核对。", calls=calls),
    )
    events = stream(client, path, "帮我依次看西湖一居、滨江开间和余杭两居。")
    assert any(kind == "delta" for kind, _ in events)
    completed_kind, initial = events[-1]
    assert completed_kind == "completed"
    assert initial["mode"] == "model"
    assert "让我先核对" not in initial["reply"]
    assert "看房计划" in initial["reply"]
    action_id = None
    for title in titles:
        view = task_view(client, path, "waiting_approval", after_action=action_id)
        card = view["pending_action"]
        assert card["preview"]["房源"] == title
        action_id = card["id"]
        assert client.post(f"{path}/approvals/{action_id}/approve").status_code == 200
    result = task_view(client, path, "completed")
    assert [turn["mode"] for turn in result["turns"]] == ["model"] * 4
    assert result["turns"][1]["trace"]["decision_source"] == "model"
    assert [
        item["listing_id"] for item in schedule(client, workspace)["appointments"]
    ] == ids


def test_stream_transport_cancelled_after_request_commit_leaves_task_running(
    client, monkeypatch
):
    use_demo_mode(monkeypatch)
    workspace, path, titles, _ = task_fixture(client)
    other_path = session_path(client, workspace)
    request_id = "a" * 32
    registered, transport_closed = Event(), Event()
    commit = db.SqliteConnection.commit

    def hold_response_after_registration(connection):
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT request_id FROM agent_turn_requests WHERE request_id = %s",
                (request_id,),
            )
            should_pause = cursor.fetchone() is not None and not registered.is_set()
        commit(connection)
        if should_pause:
            registered.set()
            assert transport_closed.wait(timeout=5)

    monkeypatch.setattr(db.SqliteConnection, "commit", hold_response_after_registration)

    async def disconnect():
        url = f"{path}/turns/stream"
        scope = {
            "type": "http",
            "http_version": "1.1",
            "asgi": {"version": "3.0"},
            "scheme": "http",
            "method": "POST",
            "path": url,
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
        }

        async def receive():
            return {
                "type": "http.request",
                "body": json.dumps(
                    {"request_id": request_id, "text": TASK_TEXT}
                ).encode(),
            }

        async def send(_message):
            raise AssertionError("fixture closes the transport before a reply")

        call = asyncio.create_task(app(scope, receive, send))
        assert await asyncio.to_thread(registered.wait, 5)
        call.cancel()
        try:
            await call
        except asyncio.CancelledError:
            pass
        finally:
            transport_closed.set()

    asyncio.run(disconnect())
    assert stream(client, other_path, "请查询看房日程")[-1][0] == "completed"
    waiting = task_view(client, path, "waiting_approval")
    assert waiting["pending_action"]["preview"]["房源"] == titles[0]
    assert [turn["text"] for turn in waiting["turns"]] == [TASK_TEXT]


def test_demo_suggests_spaced_slots_around_existing_appointments(client, monkeypatch):
    use_demo_mode(monkeypatch)
    workspace, path, titles, _ = task_fixture(client)
    existing = listing(client, workspace, "已排看房")
    existing_id = add_appointment(
        client, existing, "09:00", "09:30", workspace_id=workspace
    )
    _, turn = stream(
        client, path, "安排 2035-06-05 依次看房：西湖一居、滨江开间、余杭两居。"
    )[-1]
    proposal = task_view(client, path, "waiting_approval")["pending_action"]
    assert proposal["preview"]["房源"] == titles[0]
    assert "10:00–10:30" in proposal["preview"]["新时段"]
    assert "11:00–11:30" in turn["reply"] and "12:00–12:30" in turn["reply"]
    assert [item["id"] for item in schedule(client, workspace)["appointments"]] == [
        existing_id
    ]


def test_opposing_windows_can_resolve_a_new_card_only_once(client, monkeypatch):
    use_demo_mode(monkeypatch)
    workspace, path, titles, ids = task_fixture(client)
    stream(client, path, TASK_TEXT)
    action = task_view(client, path, "waiting_approval")["pending_action"]
    barrier = Barrier(2)

    def decide(operation):
        barrier.wait(timeout=5)
        return client.post(f"{path}/approvals/{action['id']}/{operation}")

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(decide, ("approve", "reject")))
    assert sorted(response.status_code for response in results) == [200, 409]
    [winner] = [response.json() for response in results if response.status_code == 200]
    resumed = task_view(client, path, "waiting_approval", after_action=action["id"])
    assert resumed["resolved_actions"] == [winner]
    assert resumed["pending_action"]["preview"]["房源"] == titles[1]
    assert len(resumed["turns"]) == 2
    expected = ids[:1] if winner["status"] == "approved" else []
    assert [
        item["listing_id"] for item in schedule(client, workspace)["appointments"]
    ] == expected


def test_legacy_chat_uses_its_existing_single_viewing_approval_flow(
    client, monkeypatch
):
    use_demo_mode(monkeypatch)
    listing(client, "default", "西湖一居")
    listing(client, "default", "滨江开间")
    listing(client, "default", "余杭两居")
    credentials = client.post("/api/agent/sessions").json()
    path = f"/api/agent/sessions/{credentials['id']}"
    headers = {"Authorization": f"Bearer {credentials['token']}"}

    result = client.post(f"{path}/turns", headers=headers, json={"text": TASK_TEXT})
    assert result.status_code == 201, result.text
    assert result.json()["task_id"] is None
    single = client.post(
        f"{path}/turns",
        headers=headers,
        json={"text": "安排 2035-06-05 看房：西湖一居 09:00 到 09:30。"},
    )
    assert single.status_code == 201
    assert single.json()["trace"]["result"]["pending_action"]["status"] == "pending"
    accepted = client.post(f"{path}/turns", headers=headers, json={"text": "批准"})
    assert accepted.status_code == 201
    assert len(schedule(client, "default")["appointments"]) == 1


def test_demo_fits_suggested_slots_into_the_requested_afternoon(client, monkeypatch):
    use_demo_mode(monkeypatch)
    _, path, _, _ = task_fixture(client)
    _, turn = stream(
        client, path, "帮我约看西湖一居、滨江开间、余杭两居，2035-06-05 下午。"
    )[-1]
    assert (
        "13:00–13:30" in turn["trace"]["result"]["pending_action"]["preview"]["新时段"]
    )
    assert "14:00–14:30" in turn["reply"] and "15:00–15:30" in turn["reply"]


def test_single_card_blocks_another_window_and_can_be_revised(client, monkeypatch):
    use_demo_mode(monkeypatch)
    workspace, path, _, ids = task_fixture(client)
    stream(client, path, "安排 2035-06-05 看房：西湖一居 09:00 到 09:30。")
    first = task_view(client, path, "waiting_approval")
    old = first["pending_action"]["id"]
    task = first["task"]
    assert task["can_revise"]
    assert (
        client.post(
            f"{path}/turns/stream", json={"text": "查一下日程", "request_id": "c" * 32}
        ).status_code
        == 409
    )
    assert client.post(
        f"{path}/tasks/{task['id']}/revise",
        json={
            "pending_action_id": old,
            "text": "西湖一居改到2035-06-06 10:00 到 10:30",
        },
    ).is_success
    revised = task_view(client, path, "waiting_approval", after_action=old)
    assert revised["task"]["id"] == task["id"]
    assert client.post(f"{path}/approvals/{old}/approve").status_code == 409
    assert schedule(client, workspace)["appointments"] == []
    card = revised["pending_action"]
    assert "2035-06-06" in card["preview"]["新时段"]
    assert client.post(f"{path}/approvals/{card['id']}/approve").is_success
    final = task_view(client, path, "completed")
    assert final["task"]["id"] == task["id"]
    assert "西湖一居" in final["turns"][-1]["reply"]
    assert "2035-06-06（周三）10:00–10:30" in final["turns"][-1]["reply"]
    assert schedule(client, workspace)["appointments"][0]["listing_id"] == ids[0]


def test_single_write_recovers_after_prolonged_verification_outage(client, monkeypatch):
    use_demo_mode(monkeypatch)
    workspace, path, _, _ = task_fixture(client)
    stream(client, path, "安排 2035-06-05 看房：西湖一居 09:00 到 09:30。")
    first = task_view(client, path, "waiting_approval")["pending_action"]
    endpoint = f"{path}/approvals/{first['id']}/approve"
    commit = db.SqliteConnection.commit
    disconnected = Event()

    def lose_ack(connection):
        with connection.cursor() as cursor:
            cursor.execute("SELECT id FROM agent_tasks WHERE status='verifying'")
            accepted = cursor.fetchone()
        commit(connection)
        if accepted and not disconnected.is_set():
            disconnected.set()
            raise RuntimeError("offline exit after accepting decision")

    with monkeypatch.context() as attempt:
        attempt.setattr(db.SqliteConnection, "commit", lose_ack)
        assert (
            TestClient(app, raise_server_exceptions=False).post(endpoint).status_code
            == 500
        )
    assert client.get(path).json()["task"]["status"] == "verifying"
    attempts = []
    verify = agent_stream.verify_workspace_action

    def unavailable(*args):
        attempts.append(monotonic())
        if len(attempts) <= 5:
            raise OperationalError("offline fixture")
        return verify(*args)

    monkeypatch.setattr(agent_stream, "verify_workspace_action", unavailable)
    agent_stream.recover_viewing_tasks()
    assert client.post(endpoint).json()["status"] == "verifying"
    fresh = task_view(client, path, "waiting_approval", after_action=first["id"])
    assert len(attempts) == 6
    assert len(fresh["turns"]) == 2
    assert client.post(endpoint).json()["status"] == "failed"
    assert schedule(client, workspace)["appointments"] == []


def test_restart_restores_single_card_saved_as_completed_by_old_version(
    client, monkeypatch
):
    use_demo_mode(monkeypatch)
    workspace, path, _, _ = task_fixture(client)
    stream(client, path, "安排 2035-06-05 看房：西湖一居 09:00 到 09:30。")
    view = task_view(client, path, "waiting_approval")
    task_id = view["task"]["id"]
    with db.connect() as connection, connection.cursor() as cursor:
        cursor.execute("SELECT state_json FROM agent_tasks WHERE id=%s", (task_id,))
        state = json.loads(cursor.fetchone()["state_json"])
        state.update(status="completed", items=[], request_text=None)
        cursor.execute(
            "UPDATE agent_tasks SET status='completed',state_json=%s WHERE id=%s",
            (json.dumps(state), task_id),
        )
        connection.commit()
    with monkeypatch.context() as outage:

        def unavailable():
            raise OperationalError("database unavailable at startup")

        outage.setattr(agent_stream.store, "connect", unavailable)
        agent_stream.recover_viewing_tasks()
    restored = task_view(client, path, "waiting_approval")
    assert restored["task"]["can_revise"]
    assert (
        client.post(
            f"{path}/turns/stream", json={"text": "查一下日程", "request_id": "c" * 32}
        ).status_code
        == 409
    )
    assert client.post(f"{path}/tasks/{task_id}/stop").is_success
    assert (
        client.post(
            f"{path}/approvals/{view['pending_action']['id']}/approve"
        ).status_code
        == 409
    )
    assert schedule(client, workspace)["appointments"] == []
