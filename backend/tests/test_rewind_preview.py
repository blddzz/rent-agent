from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event

from test_agent_rewind import checked, send, workspace_session
from test_agent_viewing_tasks import TASK_TEXT, task_fixture, task_view
from test_agent_viewings import client as client
from test_agent_viewings import schedule, use_demo_mode
from test_batch_approval import search
from test_sqlite_backend import database_file as database_file
from test_streaming_parallel_cancel import live_reply, model_gateway
from test_workspaces import stream


def preview(client, path, target):
    return checked(client.post(f"{path}/rewind/preview", json=target))


def confirm(client, path, target, impact):
    return checked(
        client.post(f"{path}/rewind", json=target | {"version": impact["version"]})
    )


def test_preview_is_read_only_and_an_approval_changes_the_confirmation(
    client, monkeypatch
):
    use_demo_mode(monkeypatch)
    workspace, path, titles, ids = task_fixture(client)
    target = {"turn_id": send(client, path, TASK_TEXT)["id"]}
    before = task_view(client, path, "waiting_approval")
    impact = preview(client, path, target)
    assert impact["restored_text"] == TASK_TEXT
    assert TASK_TEXT in impact["messages"]
    assert titles[0] in str(impact["invalidated_cards"])
    assert impact["applied_changes"] == []
    assert checked(client.get(path)) == before
    first = before["pending_action"]["id"]
    checked(client.post(f"{path}/approvals/{first}/approve"))
    second = task_view(client, path, "waiting_approval", after_action=first)
    updated = confirm(client, path, target, impact)["preview"]
    assert updated["version"] != impact["version"]
    assert titles[0] in str(updated["applied_changes"])
    assert titles[1] in str(updated["invalidated_cards"])
    assert checked(client.get(path))["turns"] == second["turns"]
    result = confirm(client, path, target, updated)
    view = checked(client.get(path))
    assert result["session"] == view
    assert view["turns"] == [] and view["task"] is None
    assert view["pending_action"] is None
    assert view["resolved_actions"][0]["id"] == first
    assert client.post(
        f"{path}/approvals/{second['pending_action']['id']}/approve"
    ).status_code in (404, 409)
    assert [
        a["listing_id"] for a in schedule(client, workspace)["appointments"]
    ] == ids[:1]


def test_rewind_preserves_only_the_approved_save_selection(client, monkeypatch):
    workspace, path, _ = search(client, monkeypatch)
    stream(client, path, "保存第三套，第二套和第一套并安排周六看房。", number=2)
    before = task_view(client, path, "waiting_approval")
    target = {"turn_id": before["turns"][-1]["id"]}
    save = before["pending_action"]["id"]
    url = f"{path}/approvals/{save}/approve"
    choice = {"selected_ids": ["source-1", "source-3"]}
    receipt = checked(client.post(url, json=choice))
    following = task_view(client, path, "waiting_approval", after_action=save)
    viewing = following["pending_action"]["id"]
    impact = preview(client, path, target)
    (change,) = impact["applied_changes"]
    assert "西兴 3" in change and "西兴 1" in change and "西兴 2" not in change
    assert "3 套" not in change
    confirm(client, path, target, impact)
    assert client.post(f"{path}/approvals/{viewing}/approve").status_code in (404, 409)
    view = checked(client.get(path))
    assert receipt in view["resolved_actions"]
    assert view["pending_action"] is None
    assert view["task"]["id"] != before["task"]["id"]
    assert view["task"]["status"] == "completed"
    facts = schedule(client, workspace)
    assert sorted(c["title"] for c in facts["candidates"]) == ["西兴 1", "西兴 3"]
    assert not facts["appointments"]


def test_revision_rewind_keeps_old_card_expired_and_allows_new_request(
    client, monkeypatch
):
    use_demo_mode(monkeypatch)
    _, path, _, _ = task_fixture(client)
    initial = send(client, path, TASK_TEXT)
    view = task_view(client, path, "waiting_approval")
    old = view["pending_action"]["id"]
    text = " 全部改到 2035-06-10 下午。 "
    checked(
        client.post(
            f"{path}/tasks/{initial['task_id']}/revise",
            json={"pending_action_id": old, "text": text},
        )
    )
    revised = task_view(client, path, "waiting_approval", after_action=old)
    target = {"turn_id": revised["turns"][1]["id"]}
    checked(
        client.post(
            f"{path}/rewind/preview", json={"turn_id": revised["turns"][-1]["id"]}
        ),
        404,
    )
    impact = preview(client, path, target)
    assert impact["restored_text"] == text
    confirm(client, path, target, impact)
    restored = checked(client.get(path))
    assert restored["turns"] == [initial]
    assert restored["task"]["status"] == "stopped"
    assert restored["task"]["pending_action_id"] is None
    assert restored["pending_action"] is None
    assert client.post(f"{path}/approvals/{old}/approve").status_code == 409
    send(client, path, "查一下日程", 2)


def test_answer_rewind_preserves_question_and_removes_answer_and_card(
    client, monkeypatch
):
    use_demo_mode(monkeypatch)
    workspace, path, titles, _ = task_fixture(client)
    question = send(client, path, f"帮我安排{titles[0]}看房。")
    waiting = task_view(client, path, "waiting_input")
    answer = {"request_id": "b" * 32, "text": "2035-06-05 14:00 到 14:30"}
    checked(client.post(f"{path}/tasks/{question['task_id']}/answer", json=answer))
    proposal = task_view(client, path, "waiting_approval")
    target = {"input_id": answer["request_id"]}
    impact = preview(client, path, target)
    assert impact["messages"] == [answer["text"], proposal["turns"][-1]["reply"]]
    assert confirm(client, path, target, impact)["restored_text"] == answer["text"]
    view = checked(client.get(path))
    assert view["turns"] == waiting["turns"]
    assert view["task_inputs"] == view["task"]["inputs"] == []
    assert view["pending_action"] is None
    assert schedule(client, workspace)["appointments"] == []


@contextmanager
def gated_request(client, monkeypatch, path, number=51):
    entered, release = Event(), Event()

    def gateway(request):
        entered.set()
        assert release.wait(8)
        return live_reply("openai", text="测试回复")

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as pool:
        model_gateway(patch, "openai", [], gateway)
        future = pool.submit(stream, client, path, "按原条件继续找房", number)
        try:
            assert entered.wait(6)
            yield checked(client.get(path)), release, future
        finally:
            release.set()


def test_running_request_rewind_stops_stream_and_preserves_prior_conditions(
    client, monkeypatch
):
    use_demo_mode(monkeypatch)
    _, _, path = workspace_session(client)
    before = send(client, path, "杭州找房，预算3500元，租12个月")
    prior = checked(client.get(path))
    with gated_request(client, monkeypatch, path) as (running, release, future):
        target = {"request_id": running["active_request"]["request_id"]}
        impact = preview(client, path, target)
        assert checked(client.get(path))["task"]["status"] == "running"
        result = confirm(client, path, target, impact)
        assert result["restored_text"] == "按原条件继续找房"
        release.set()
        assert future.result(timeout=6)[-1][0] == "cancelled"
    restored = checked(client.get(path))
    assert restored["active_request"] is None
    assert restored["turns"] == [before]
    assert restored["facts"] == prior["facts"]


def steer(client, path, view, identifier, text):
    return checked(
        client.post(
            f"{path}/tasks/{view['task']['id']}/steer",
            json={"request_id": identifier * 32, "text": text},
        )
    )["input"]


def test_middle_steering_rewind_restores_earlier_budget_in_the_same_batch(
    client, monkeypatch
):
    _, _, path = workspace_session(client)
    with gated_request(client, monkeypatch, path) as (running, release, future):
        first = steer(client, path, running, "a", "这次月租上限 3600 元，租12个月")
        middle = steer(client, path, running, "b", " 月租上限改成 3100 元 ")
        last = steer(client, path, running, "c", "这次优先安静")
        release.set()
        assert future.result(timeout=6)[-1][0] == "completed"
    view = checked(client.get(path))
    assert view["facts"]["temporary_search"]["max_monthly_rent_cny"] == 3100
    target = {"input_id": middle["id"]}
    impact = preview(client, path, target)
    assert impact["messages"][:2] == [middle["text"], last["text"]]
    result = confirm(client, path, target, impact)
    assert result["restored_text"] == middle["text"]
    restored = checked(client.get(path))
    assert restored["turns"] == view["turns"][:1]
    assert [i["id"] for i in restored["task_inputs"]] == [first["id"]]
    criteria = restored["facts"]["temporary_search"]
    assert criteria["max_monthly_rent_cny"] == 3600 and criteria["lease_months"] == 12
    assert not criteria["preferences_text"]
    with gated_request(client, monkeypatch, path, number=52) as (_, release, future):
        target = {"input_id": first["id"]}
        impact = preview(client, path, target)
        assert impact["messages"] == [first["text"], "按原条件继续找房"]
        confirm(client, path, target, impact)
        release.set()
        assert future.result(timeout=6)[-1][0] == "cancelled"
    assert not checked(client.get(path))["task_inputs"]
    assert checked(client.get(path))["facts"]["temporary_search"] is None


def test_rewind_pending_steering_keeps_request_and_discards_late_reply(
    client, monkeypatch
):
    _, _, path = workspace_session(client)
    with gated_request(client, monkeypatch, path) as (running, release, future):
        first = steer(client, path, running, "a", "这次月租上限 3600 元，租12个月")
        middle = steer(client, path, running, "b", "预算改成 3100 元")
        target = {"input_id": middle["id"]}
        impact = preview(client, path, target)
        assert impact["messages"] == [middle["text"]]
        result = confirm(client, path, target, impact)
        release.set()
        assert future.result(timeout=6)[-1][0] == "cancelled"
    restored = checked(client.get(path))
    assert result["session"] == restored
    assert restored["task"]["status"] == "stopped"
    assert [i["id"] for i in restored["task_inputs"]] == [first["id"]]
    assert restored["facts"]["temporary_search"]["max_monthly_rent_cny"] == 3600
    assert [(t["text"], t["reply"]) for t in restored["turns"]] == [
        ("按原条件继续找房", "")
    ]


def test_accepted_write_blocks_rewind_until_result_is_reviewed(client, monkeypatch):
    from app import db

    use_demo_mode(monkeypatch)
    workspace, path, titles, ids = task_fixture(client)
    target = {"turn_id": send(client, path, TASK_TEXT)["id"]}
    action = task_view(client, path, "waiting_approval")["pending_action"]
    accepted, release = Event(), Event()
    commit = db.SqliteConnection.commit

    def pause_after_acceptance(connection):
        with connection.cursor() as cursor:
            cursor.execute("SELECT id FROM agent_tasks WHERE status = 'verifying'")
            pause = cursor.fetchone() is not None and not accepted.is_set()
        commit(connection)
        if pause:
            accepted.set()
            assert release.wait(8)

    monkeypatch.setattr(db.SqliteConnection, "commit", pause_after_acceptance)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(client.post, f"{path}/approvals/{action['id']}/approve")
        try:
            assert accepted.wait(5)
            impact = preview(client, path, target)
            assert impact["verifying"] and not impact["applied_changes"]
            assert confirm(client, path, target, impact) == {"preview": impact}
            assert checked(client.get(path))["task"]["status"] == "verifying"
        finally:
            release.set()
        assert checked(future.result(timeout=5))["status"] == "approved"
    task_view(client, path, "waiting_approval", after_action=action["id"])
    updated = confirm(client, path, target, impact)["preview"]
    assert not updated["verifying"] and titles[0] in str(updated["applied_changes"])
    confirm(client, path, target, updated)
    assert checked(client.get(path))["resolved_actions"][0]["status"] == "approved"
    assert [
        a["listing_id"] for a in schedule(client, workspace)["appointments"]
    ] == ids[:1]


def test_rewind_after_first_delta_closes_stream_without_saving_fragment(
    client, monkeypatch
):
    import asyncio

    import httpx
    from test_streaming_parallel_cancel import MEDIA_TYPE, packet

    _, _, path = workspace_session(client)
    idle, closed = Event(), Event()

    class PartialReply(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield packet({"choices": [{"index": 0, "delta": {"content": "正在输出"}}]})
            idle.set()
            await asyncio.wait_for(asyncio.Event().wait(), timeout=8)

        async def aclose(self):
            closed.set()

    model_gateway(
        monkeypatch,
        "openai",
        [],
        lambda _: httpx.Response(200, stream=PartialReply(), headers=MEDIA_TYPE),
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(stream, client, path, "帮我找房", 72)
        assert idle.wait(5)
        active = checked(client.get(path))["active_request"]
        target = {"request_id": active["request_id"]}
        impact = preview(client, path, target)
        assert not closed.is_set()
        confirm(client, path, target, impact)
        assert future.result(timeout=5)[-1][0] == "cancelled"
    assert closed.wait(2)
    view = checked(client.get(path))
    assert (
        view["turns"] == [] and view["active_request"] is None and view["task"] is None
    )


def test_request_preview_tracks_the_entire_task_when_stream_finishes(
    client, monkeypatch
):
    _, _, path = workspace_session(client)
    with gated_request(client, monkeypatch, path) as (running, release, future):
        target = {"request_id": running["active_request"]["request_id"]}
        original = preview(client, path, target)
        first = steer(client, path, running, "a", "杭州月租上限 3600 元")
        release.set()
        assert future.result(timeout=6)[-1][0] == "completed"
    use_demo_mode(monkeypatch)
    send(client, path, "查一下日程", 52)
    changed = confirm(client, path, target, original)["preview"]
    assert changed["messages"][0] == original["restored_text"]
    assert first["text"] in changed["messages"]
    assert "查一下日程" in changed["messages"]
    confirm(client, path, target, changed)
    assert checked(client.get(path))["turns"] == []


def test_workspace_rewind_requires_current_preview_after_other_window_sent(client):
    _, _, path = workspace_session(client)
    target = {"turn_id": send(client, path, "第一条消息")["id"]}
    stale = preview(client, path, target)
    send(client, path, "另一窗口的新消息", 2)
    before = checked(client.get(path))
    for payload in (target, target | {"version": stale["version"]}):
        changed = checked(client.post(f"{path}/rewind", json=payload))
        assert "另一窗口的新消息" in changed["preview"]["messages"]
        assert checked(client.get(path)) == before
    assert confirm(client, path, target, changed["preview"])["removed_turns"] == 2
