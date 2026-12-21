from test_agent_phase2 import external as external
from test_agent_viewing_tasks import task_fixture, task_view
from test_agent_viewings import client as client
from test_sqlite_backend import database_file as database_file
from test_streaming_parallel_cancel import live_reply, model_gateway
from test_workspaces import stream

from app.agent.stream import recover_viewing_tasks


def searches(start, count):
    # City, budget and lease are locked. Vary the actual platform search keyword.
    return [
        ("search_listings", {"scope": "platform", "keyword": f"测试商圈{i}"})
        for i in range(start, start + count)
    ]


def test_parallel_overflow_resumes_only_remaining_calls_once(
    client, monkeypatch, external
):
    _, path, _, _ = task_fixture(client)
    batches = iter(
        [searches(i, 3) for i in (0, 3, 6)] + [searches(9, 2), searches(11, 3), []]
    )
    model_gateway(
        monkeypatch, "openai", [], lambda _: live_reply("openai", calls=next(batches))
    )
    event, turn = stream(
        client, path, "杭州租房预算4000元，租12个月，分商圈查平台房源"
    )[-1]
    assert event == "completed"
    assert len(turn["trace"]["steps"]) == 12
    task = client.get(path).json()["task"]
    assert task["status"] == "waiting_continue"
    assert "12" in task["question"] and "筛选房源" in task["question"]
    recover_viewing_tasks()
    assert client.get(path).json()["task"] == task
    url = f"{path}/tasks/{task['id']}/continue"
    data = {"after_turn_id": turn["id"]}
    assert client.post(url, json=data).status_code == 200
    final = task_view(client, path, "completed")
    assert [len(t["trace"]["steps"]) for t in final["turns"]] == [12, 2]
    assert [
        step["arguments"]["keyword"]
        for item in final["turns"]
        for step in item["trace"]["steps"]
    ] == [f"测试商圈{i}" for i in range(14)]
    assert client.post(url, json=data).status_code == 200
    assert client.get(path).json()["turns"] == final["turns"]


def test_twelfth_proposal_waits_for_approval_before_next_item(
    client, monkeypatch, external
):
    from test_agent_mixed_tasks import decide
    from test_agent_viewings import schedule, slot

    workspace, path, titles, _ = task_fixture(client)
    calls = [
        (
            "manage_viewing",
            {
                "operation": "create",
                "listing_ref": title,
                "slot": slot("09:00", "09:30"),
            },
        )
        for title in titles[:2]
    ]
    batches = iter([searches(i, 3) for i in (0, 3, 6)] + [searches(9, 2) + calls])
    model_gateway(
        monkeypatch, "openai", [], lambda _: live_reply("openai", calls=next(batches))
    )
    _, turn = stream(
        client,
        path,
        "杭州租房预算4000元，租12个月，分商圈查平台房源后安排西湖一居、滨江开间看房",
    )[-1]
    assert len(turn["trace"]["steps"]) == 12
    first = task_view(client, path, "waiting_approval")["pending_action"]
    decide(client, path, first, "reject")
    second = task_view(client, path, "waiting_approval", after_action=first["id"])[
        "pending_action"
    ]
    assert second["preview"]["房源"] == titles[1]
    assert schedule(client, workspace)["appointments"] == []


def test_restart_between_batches_preserves_used_calls_and_trace(
    client, monkeypatch, external
):
    import pytest

    from app.agent import service, store
    from app.agent.policy import Decision
    from app.integrations.model import Model

    workspace, path, _, _ = task_fixture(client)
    session = path.split("/")[-1]
    text = "杭州租房预算4000元，租12个月，分商圈查平台房源"
    request = store.register_turn(
        session, None, "e" * 32, text, workspace_id=workspace, task_mode="model"
    )
    batches = iter([searches(11, 3), []])
    model_gateway(
        monkeypatch, "openai", [], lambda _: live_reply("openai", calls=next(batches))
    )
    before = iter([searches(i, 3) for i in (0, 3, 6)] + [searches(9, 2)])

    def choose(*args, **kwargs):
        batch = next(before, None)
        if not batch:
            raise SystemExit
        return [Decision(name, args, "model") for name, args in batch]

    with monkeypatch.context() as crash:
        crash.setattr(Model, "choose_many", choose)
        with pytest.raises(SystemExit):
            service.run_turn(
                session,
                None,
                text,
                request_id=request.request_id,
                workspace_id=workspace,
            )
    recover_viewing_tasks()
    view = task_view(client, path, "waiting_continue")
    assert len(view["turns"][0]["trace"]["steps"]) == 12
    stopped = client.post(f"{path}/tasks/{view['task']['id']}/stop").json()
    assert stopped["task"]["status"] == "stopped"
    recover_viewing_tasks()
    assert client.get(path).json()["task"] == stopped["task"]


def test_two_failures_for_one_listing_do_not_block_an_independent_proposal(
    client, monkeypatch
):
    from test_agent_viewings import schedule, slot

    workspace, path, titles, _ = task_fixture(client)

    def propose(title, hour):
        return (
            "manage_viewing",
            {
                "operation": "create",
                "listing_ref": title,
                "slot": slot(f"{hour}:00", f"{hour}:30"),
            },
        )

    batches = iter(
        [
            [propose("不存在的一居", 10)],
            [propose("不存在的一居", 11)],
            [propose("不存在的一居", 12), propose(titles[0], 13)],
            [],
        ]
    )
    model_gateway(
        monkeypatch, "openai", [], lambda _: live_reply("openai", calls=next(batches))
    )
    _, turn = stream(client, path, "安排不存在的一居和西湖一居看房")[-1]
    assert [s["status"] for s in turn["trace"]["steps"]] == [
        "blocked",
        "blocked",
        "needs_input",
    ]
    assert client.get(path).json()["pending_action"]["preview"]["房源"] == titles[0]
    assert schedule(client, workspace)["appointments"] == []
    card = client.get(path).json()["pending_action"]
    assert client.post(f"{path}/approvals/{card['id']}/reject").is_success
    summary = task_view(client, path, "completed")["turns"][-1]["reply"]
    assert "已停止自动重试" in summary
    assert "_" not in summary
    assert "请先筛选或补录" in summary


def test_context_overflow_preserves_original_and_waits_for_narrower_scope(
    client, monkeypatch
):
    from app.agent import service

    _, path, _, _ = task_fixture(client)
    model_gateway(
        monkeypatch,
        "openai",
        [],
        lambda _: live_reply("openai", text="已按缩小后的范围核对。"),
    )
    settings = service.settings()
    settings.context_tokens = 10000
    original = "帮我核对这些条件。" + "安静采光交通" * 325
    event, turn = stream(client, path, original)[-1]
    assert event == "completed"
    task = client.get(path).json()["task"]
    assert task["status"] == "waiting_input"
    assert "缩小" in task["question"]
    assert turn["text"] == original
    settings.context_tokens = 32000
    assert (
        client.post(
            f"{path}/tasks/{task['id']}/answer",
            json={"request_id": "f" * 32, "text": "只核对交通。"},
        ).status_code
        == 200
    )
    resumed = task_view(client, path, "completed")
    assert resumed["turns"][0]["text"] == original
    assert resumed["turns"][-1]["reply"] == "已按缩小后的范围核对。"


def test_demo_long_plan_preserves_failed_items_and_requires_approval_after_continue(
    client, monkeypatch
):
    from test_agent_viewings import listing, schedule, set_availability, use_demo_mode

    use_demo_mode(monkeypatch)
    workspace, path, titles, _ = task_fixture(client)
    invalid = [f"测试房源{i:02d}" for i in range(12)]
    for title in invalid:
        listing_id = listing(client, workspace, title)
        set_availability(
            client,
            listing_id,
            "off_market",
            "离线夹具已下架",
            workspace_id=workspace,
        )
    request = (
        "安排看房："
        + "，".join(f"{title} 2035-06-05 09:00 到 09:30" for title in invalid)
        + f"，{titles[0]} 2035-06-05 11:00 到 11:30。"
    )
    _, turn = stream(client, path, request)[-1]
    assert len(turn["trace"]["steps"]) == 12
    view = client.get(path).json()
    task = view["task"]
    assert task["status"] == "waiting_continue"
    assert view["pending_action"] is None
    assert titles[0] in task["question"]
    url = f"{path}/tasks/{task['id']}/continue"
    assert (
        client.post(
            url, json={"after_turn_id": task["continue_after_turn_id"]}
        ).status_code
        == 200
    )
    card = task_view(client, path, "waiting_approval")["pending_action"]
    assert card["preview"]["房源"] == titles[0]
    assert schedule(client, workspace)["appointments"] == []


def test_exact_cap_defers_proposal_and_old_click_cannot_advance_next_pause(
    client, monkeypatch, external
):
    from test_agent_viewings import schedule, slot

    workspace, path, titles, _ = task_fixture(client)
    card = (
        "manage_viewing",
        {
            "operation": "create",
            "listing_ref": titles[0],
            "slot": slot("09:00", "09:30"),
        },
    )
    batches = iter([searches(i, 3) for i in range(0, 24, 3)] + [[card], []])
    model_gateway(
        monkeypatch, "openai", [], lambda _: live_reply("openai", calls=next(batches))
    )
    _, turn = stream(
        client, path, "杭州租房预算4000元，租12个月，分商圈查平台房源后安排西湖一居看房"
    )[-1]
    first = client.get(path).json()["task"]
    assert first["status"] == "waiting_continue"
    url = f"{path}/tasks/{first['id']}/continue"
    data = {"after_turn_id": turn["id"]}
    assert client.post(url, json=data).status_code == 200
    second = task_view(client, path, "waiting_continue")
    assert second["pending_action"] is None
    assert len(second["turns"]) == 2
    assert client.post(url, json=data).json()["task"] == second["task"]
    assert (
        client.post(
            url, json={"after_turn_id": second["task"]["continue_after_turn_id"]}
        ).status_code
        == 200
    )
    waiting = task_view(client, path, "waiting_approval")
    assert waiting["pending_action"]["preview"]["房源"] == titles[0]
    assert schedule(client, workspace)["appointments"] == []
    assert [len(t["trace"]["steps"]) for t in waiting["turns"]] == [12, 12, 1]


def test_repeated_failure_prompts_model_to_move_to_independent_item(
    client, monkeypatch
):
    from test_agent_viewings import slot

    _, path, titles, _ = task_fixture(client)

    def proposal(title):
        return [
            (
                "manage_viewing",
                {
                    "operation": "create",
                    "listing_ref": title,
                    "slot": slot("09:00", "09:30"),
                },
            )
        ]

    batches = iter([proposal("不存在的一居")] * 3 + [proposal(titles[1]), []])
    model_gateway(
        monkeypatch, "openai", [], lambda _: live_reply("openai", calls=next(batches))
    )
    _, turn = stream(client, path, "请安排不存在的一居和滨江开间看房")[-1]
    assert len(turn["trace"]["steps"]) == 3
    assert "停止自动重试" in turn["trace"]["steps"][1]["summary"]
    assert client.get(path).json()["pending_action"]["preview"]["房源"] == titles[1]


def test_compaction_keeps_original_history_and_resumed_facts(
    client, monkeypatch, external
):
    _, path, _, _ = task_fixture(client)
    requests = []
    batches = iter(
        [[]] * 7 + [searches(i, 3) for i in range(0, 12, 3)] + [searches(12, 1), []]
    )

    def gateway(request):
        requests.append(request.content.decode())
        return live_reply("openai", calls=next(batches), text="已核对。")

    model_gateway(monkeypatch, "openai", [], gateway)
    for number in range(1, 8):
        stream(client, path, "请核对租赁条款。" + "普通租赁条款" * 220, number=number)
    previous = client.get(path).json()["turns"]
    _, turn = stream(
        client, path, "杭州租房预算4000元，租12个月，分商圈查平台房源", number=8
    )[-1]
    paused = client.get(path).json()
    assert paused["summary"]
    task = paused["task"]
    assert task["status"] == "waiting_continue"
    assert (
        client.post(
            f"{path}/tasks/{task['id']}/continue", json={"after_turn_id": turn["id"]}
        ).status_code
        == 200
    )
    final = task_view(client, path, "completed")
    assert final["turns"][:-2] == previous
    assert final["facts"]["temporary_search"]["max_monthly_rent_cny"] == 4000
    assert "同任务续跑事实" in requests[-1] and "4000" in requests[-1]


def test_continue_skips_rejected_reschedule_even_when_slot_changes(
    client, monkeypatch, external
):
    from test_agent_mixed_tasks import decide
    from test_agent_viewings import add_appointment, listing, session_path, slot
    from test_workspaces import create_workspace

    workspace = create_workspace(
        client, city="杭州", max_monthly_rent_cny=4000, lease_months=12
    )["id"]
    titles = ["西湖一居", "滨江开间"]
    ids = [listing(client, workspace, title) for title in titles]
    path = session_path(client, workspace)
    appointment = add_appointment(
        client, ids[0], "09:00", "09:30", workspace_id=workspace
    )

    def change(hour):
        return (
            "manage_viewing",
            {
                "operation": "reschedule",
                "appointment_id": appointment,
                "slot": slot(f"{hour}:00", f"{hour}:30"),
            },
        )

    independent = (
        "manage_viewing",
        {
            "operation": "create",
            "listing_ref": titles[1],
            "slot": slot("16:00", "16:30"),
        },
    )
    calls = [change(11), *searches(0, 12), change(13), independent]
    model_gateway(
        monkeypatch, "openai", [], lambda _: live_reply("openai", calls=calls)
    )
    stream(
        client,
        path,
        "杭州租房预算4000元，租12个月，将西湖一居看房改期，分商圈查平台房源后安排滨江开间看房",
    )
    first = task_view(client, path, "waiting_approval")["pending_action"]
    decide(client, path, first, "reject")
    paused = task_view(client, path, "waiting_continue")["task"]
    assert (
        client.post(
            f"{path}/tasks/{paused['id']}/continue",
            json={"after_turn_id": paused["continue_after_turn_id"]},
        ).status_code
        == 200
    )
    card = task_view(client, path, "waiting_approval")["pending_action"]
    assert card["preview"]["房源"] == titles[1]


def test_conflicting_slots_do_not_publish_one_arbitrarily(client, monkeypatch):
    from test_agent_viewings import schedule, slot

    workspace, path, titles, _ = task_fixture(client)
    calls = [
        (
            "manage_viewing",
            {
                "operation": "create",
                "listing_ref": title,
                "slot": slot(f"{hour}:00", f"{hour}:30"),
            },
        )
        for title, hour in ((titles[0], 10), (titles[0], 11), (titles[1], 13))
    ]
    model_gateway(
        monkeypatch, "openai", [], lambda _: live_reply("openai", calls=calls)
    )
    stream(client, path, "帮我安排西湖一居和滨江开间看房。")
    card = client.get(path).json()["pending_action"]
    assert card["preview"]["房源"] == titles[1]
    assert schedule(client, workspace)["appointments"] == []
    assert client.post(f"{path}/approvals/{card['id']}/approve").is_success
    waiting = task_view(client, path, "waiting_input")
    task = waiting["task"]
    assert all(value in task["question"] for value in (titles[0], "10:00", "11:00"))
    assert client.post(
        f"{path}/tasks/{task['id']}/answer",
        json={"request_id": "f" * 32, "text": "选11:00 到 11:30"},
    ).is_success
    revised = task_view(client, path, "waiting_approval")
    assert revised["task"]["id"] == task["id"]
    assert revised["pending_action"]["preview"]["房源"] == titles[0]
    assert "11:00" in revised["pending_action"]["preview"]["新时段"]
    assert len(schedule(client, workspace)["appointments"]) == 1
    assert client.post(f"{path}/tasks/{task['id']}/stop").is_success
    assert len(schedule(client, workspace)["appointments"]) == 1
