import pytest
from test_agent_viewing_tasks import task_view
from test_agent_viewings import (
    add_appointment,
    listing,
    schedule,
    session_path,
    slot,
    use_demo_mode,
)
from test_agent_viewings import client as client
from test_sqlite_backend import database_file as database_file
from test_streaming_parallel_cancel import live_reply, model_gateway
from test_workspaces import create_workspace, stream

from app.integrations import listing_sources
from evals.dialogue_fixtures import FixtureSources


def mixed_workspace(client, monkeypatch, source):
    use_demo_mode(monkeypatch)
    workspace = create_workspace(
        client, city="杭州", max_monthly_rent_cny=4000, lease_months=6
    )["id"]
    saved = listing(client, workspace, "本地一居")
    path = session_path(client, workspace)
    fixture = FixtureSources(source, workspace, local=False)
    monkeypatch.setattr(
        listing_sources.ListingSourceOrchestrator,
        "search",
        lambda _source, query: fixture.search(query),
    )
    monkeypatch.setattr(listing_sources, "resolve_external", fixture.resolve)
    _, turn = stream(client, path, "在安居客找杭州房源")[-1]
    assert turn["trace"]["status"] == "ok", turn
    return workspace, path, saved


def decide(client, path, action, operation):
    response = client.post(f"{path}/approvals/{action['id']}/{operation}")
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.parametrize("approve_save", [True, False])
def test_model_resumes_saved_and_independent_viewings(
    client, monkeypatch, approve_save
):
    workspace, path, saved = mixed_workspace(client, monkeypatch, "expired")
    calls = [
        ("save_external_candidate", {"listing_ref": "西兴里开间"}),
        (
            "manage_viewing",
            {
                "operation": "create",
                "listing_ref": "西兴里开间",
                "slot": slot("09:00", "09:30"),
            },
        ),
        (
            "manage_viewing",
            {
                "operation": "create",
                "listing_ref": "本地一居",
                "slot": slot("11:00", "11:30"),
            },
        ),
    ]
    model_gateway(
        monkeypatch,
        "openai",
        calls,
        lambda _: live_reply("openai", text="我先核对。", calls=calls),
    )
    events = stream(
        client, path, "保存西兴里开间后约看，同时安排已有的本地一居看房。", number=2
    )
    assert any(kind == "delta" for kind, _ in events)
    assert events[-1][0] == "completed"
    assert events[-1][1]["task_id"]
    first = task_view(client, path, "waiting_approval")["pending_action"]
    assert first["tool"] == "save_external_candidate"
    assert schedule(client, workspace)["appointments"] == []
    resolved = decide(client, path, first, "approve" if approve_save else "reject")
    next_view = task_view(client, path, "waiting_approval", after_action=first["id"])
    following = next_view["pending_action"]
    expected = []
    if approve_save:
        [external] = resolved["result"]["listings"]
        assert external["external_source"]["snapshot_fallback"] is True
        assert following["tool"] == "manage_viewing"
        assert following["preview"]["房源"] == "西兴里开间"
        for risk in ("2026-12-01", "实时核验未命中", "联系前请先核实在租状态"):
            assert risk in external["source_note"]
            assert risk in following["preview"]["在租状态"]
            assert risk in next_view["turns"][-1]["reply"]
        assert "本地日程" in following["preview"]["时间影响"]
        assert schedule(client, workspace)["appointments"] == []
        assert (
            decide(client, path, following, "approve")["result"]["listing_id"]
            == external["id"]
        )
        candidate = next(
            item
            for item in schedule(client, workspace)["candidates"]
            if item["id"] == external["id"]
        )
        assert candidate["availability"] is None
        expected.append(external["id"])
        following = task_view(
            client, path, "waiting_approval", after_action=following["id"]
        )["pending_action"]

    assert following["preview"]["房源"] == "本地一居"
    assert decide(client, path, following, "approve")["result"]["listing_id"] == saved
    expected.append(saved)
    final = task_view(client, path, "completed")
    assert final["pending_action"] is None
    assert (
        "已跳过" in final["turns"][-1]["reply"]
        if not approve_save
        else "已保存" in final["turns"][-1]["reply"]
    )
    assert [
        item["listing_id"] for item in schedule(client, workspace)["appointments"]
    ] == expected


def reschedule_requests(client, monkeypatch):
    workspace = create_workspace(client)["id"]
    path = session_path(client, workspace)
    titles = ["本地静音小屋", "本地高价大屋", "本地西湖小屋"]
    calls = []
    for title, hour in zip(titles, (9, 12, 15), strict=True):
        appointment = add_appointment(
            client,
            listing(client, workspace, title),
            f"{hour:02}:00",
            f"{hour:02}:30",
            workspace_id=workspace,
        )
        calls.append(
            (
                "manage_viewing",
                {
                    "operation": "reschedule",
                    "appointment_id": appointment,
                    "slot": slot(f"{hour + 1}:00", f"{hour + 1}:30"),
                },
            )
        )
    model_gateway(
        monkeypatch, "openai", calls, lambda _: live_reply("openai", calls=calls)
    )
    return workspace, path, titles


@pytest.mark.parametrize(
    "text",
    [
        "别改期。",
        "先别改期。",
        "不要分别改期。",
        "分别改期到 10 点、13 点、16 点看房，但先别改期。",
    ],
)
def test_declined_reschedule_leaves_no_approval_or_change(client, monkeypatch, text):
    workspace, path, _ = reschedule_requests(client, monkeypatch)
    before = schedule(client, workspace)
    event, turn = stream(client, path, text)[-1]
    assert event == "completed"
    assert turn["trace"]["steps"][0]["result"]["code"] == "viewing_not_requested"
    assert client.get(path).json()["pending_action"] is None
    assert schedule(client, workspace) == before


def test_reschedule_each_viewing_requires_separate_approval(client, monkeypatch):
    workspace, path, titles = reschedule_requests(client, monkeypatch)
    text = "请把本地静音小屋、本地高价大屋和本地西湖小屋分别改期到 10 点、13 点、16 点看房。"
    before = schedule(client, workspace)["appointments"]
    event, turn = stream(client, path, text)[-1]
    assert event == "completed"
    assert turn["task_id"], turn["trace"]
    assert schedule(client, workspace)["appointments"] == before

    previous = None
    starts = [item["slot"]["starts_at"] for item in before]
    for index, (title, utc_hour) in enumerate(
        zip(titles, ("02", "05", "08"), strict=True)
    ):
        view = task_view(client, path, "waiting_approval", after_action=previous)
        action = view["pending_action"]
        assert action["preview"]["房源"] == title
        assert action["preview"]["操作类型"] == "改期"
        decide(client, path, action, "approve")
        previous = action["id"]
        starts[index] = f"2035-06-05T{utc_hour}:00:00Z"
        assert [
            item["slot"]["starts_at"]
            for item in schedule(client, workspace)["appointments"]
        ] == starts
    assert task_view(client, path, "completed")["pending_action"] is None


def test_demo_mixes_all_writes_and_searches_after_the_new_budget(client, monkeypatch):
    workspace, path, local = mixed_workspace(client, monkeypatch, "expired")
    appointment = add_appointment(
        client, local, "11:00", "11:30", workspace_id=workspace
    )
    response = client.post(
        "/api/listings",
        params={"workspace_id": workspace},
        json={
            "title": "上调后纳入",
            "city": "杭州",
            "monthly_rent_cny": 4300,
            "min_lease_months": 6,
        },
    )
    assert response.status_code == 201, response.text
    text = (
        "保存西兴里开间后约看 2035-06-05 09:00 到 09:30；"
        "将本地一居的看房改期到 2035-06-05 13:00 到 13:30；"
        "补录《手录一居》杭州，月租 3100 元，租期 6 个月；"
        "安排手录一居 2035-06-05 15:00 到 15:30 看房；"
        "记住这条记忆：优先安静；以后都按 4500 元找；然后只搜索工作区房源。"
    )
    kind, initial = stream(client, path, text, number=2)[-1]
    assert kind == "completed", initial
    assert initial["task_id"]
    approval_id = None
    cards = [
        ("save_external_candidate", "approve"),
        ("manage_viewing", "approve"),
        ("manage_viewing", "reject"),
        ("import_listing", "reject"),
        ("record_workspace_memory", "reject"),
        ("update_workspace_preferences", "approve"),
    ]
    for index, (tool, operation) in enumerate(cards):
        view = task_view(client, path, "waiting_approval", after_action=approval_id)
        action = view["pending_action"]
        assert view["task"]["id"] == initial["task_id"]
        assert action["tool"] == tool, view["turns"][-1]
        if index == 2:
            assert "11:00–11:30" in action["preview"]["原时段"]
            assert "13:00–13:30" in action["preview"]["新时段"]
        current = next(
            row
            for row in client.get("/api/workspaces").json()
            if row["id"] == workspace
        )
        assert current["max_monthly_rent_cny"] == 4000
        decided = decide(client, path, action, operation)
        assert decided["status"] == (
            "approved" if operation == "approve" else "rejected"
        )
        approval_id = action["id"]
    final = task_view(client, path, "completed")
    assert [action["tool"] for action in final["resolved_actions"]] == [
        tool for tool, _ in cards
    ]
    assert (
        "手录一居" in final["turns"][-1]["reply"]
        and "已跳过" in final["turns"][-1]["reply"]
    )
    assert any(
        result["title"] == "上调后纳入"
        for result in final["turns"][-1]["trace"]["result"]["matches"]
    )
    assert final["facts"]["max_monthly_rent_cny"] == 4500
    records = client.get("/api/listings", params={"workspace_id": workspace}).json()
    assert "手录一居" not in {record["title"] for record in records}
    [old] = [
        item
        for item in schedule(client, workspace)["appointments"]
        if item["id"] == appointment
    ]
    assert old["slot"]["starts_at"] == "2035-06-05T03:00:00Z"


def test_demo_save_alone_needs_approval_and_leaves_schedule_empty(client, monkeypatch):
    workspace, path, _ = mixed_workspace(client, monkeypatch, "normal")
    _, turn = stream(client, path, "把西兴里开间加入候选。", number=2)[-1]
    card = turn["trace"]["result"]["pending_action"]
    assert card["tool"] == "save_external_candidate"
    assert card["status"] == "pending"
    records_before = client.get(
        "/api/listings", params={"workspace_id": workspace}
    ).json()
    assert {record["title"] for record in records_before} == {"本地一居"}
    decide(client, path, card, "approve")
    assert client.get(path).json()["pending_action"] is None
    records_after = client.get(
        "/api/listings", params={"workspace_id": workspace}
    ).json()
    assert {record["title"] for record in records_after} == {"本地一居", "西兴里开间"}
    assert schedule(client, workspace)["appointments"] == []


def test_demo_does_not_offer_a_viewing_for_a_listing_only_requested_to_be_saved(
    client, monkeypatch
):
    workspace, path, saved = mixed_workspace(client, monkeypatch, "normal")
    stream(
        client,
        path,
        "保存西兴里开间并安排本地一居 2035-06-05 11:00 到 11:30 看房。",
        number=2,
    )
    first = task_view(client, path, "waiting_approval")["pending_action"]
    assert first["tool"] == "save_external_candidate"
    decide(client, path, first, "approve")
    next_card = task_view(client, path, "waiting_approval", after_action=first["id"])[
        "pending_action"
    ]
    assert next_card["preview"]["房源"] == "本地一居"
    decide(client, path, next_card, "approve")
    task_view(client, path, "completed")
    assert [
        apt["listing_id"] for apt in schedule(client, workspace)["appointments"]
    ] == [saved]


def test_model_emits_parallel_read_progress_before_a_mixed_approval(
    client, monkeypatch
):
    workspace, path, _ = mixed_workspace(client, monkeypatch, "expired")
    calls = [
        ("list_viewings", {}),
        ("search_listings", {"scope": "platform", "providers": ["anjuke"]}),
        ("save_external_candidate", {"listing_ref": "西兴里开间"}),
        ("record_workspace_memory", {"content": "优先采光"}),
    ]
    model_gateway(
        monkeypatch, "openai", calls, lambda _: live_reply("openai", calls=calls)
    )
    events = stream(
        client,
        path,
        "查我的看房日程，同时查安居客。保存西兴里开间，记住这条记忆：优先采光。",
        number=2,
    )
    starts = [
        payload
        for kind, payload in events
        if kind == "progress" and payload["stage"] == "parallel_started"
    ]
    assert [payload["tools"] for payload in starts] == [
        ["list_viewings", "search_listings"]
    ]
    assert events[-1][1]["metrics"]["parallel_steps"] == 2
    first = task_view(client, path, "waiting_approval")["pending_action"]
    assert first["tool"] == "save_external_candidate"
    decide(client, path, first, "reject")
    second = task_view(client, path, "waiting_approval", after_action=first["id"])[
        "pending_action"
    ]
    assert second["tool"] == "record_workspace_memory"
    decide(client, path, second, "approve")
    task_view(client, path, "completed")
    [memory] = client.get(f"/api/workspaces/{workspace}/memories").json()
    assert memory["content"] == "优先采光"


@pytest.mark.parametrize("mode", ["demo", "model"])
def test_search_after_lease_approval_keeps_the_workspace_budget(
    client, monkeypatch, mode
):
    use_demo_mode(monkeypatch)
    workspace = create_workspace(
        client, city="杭州", max_monthly_rent_cny=4000, lease_months=6
    )["id"]
    path = session_path(client, workspace)
    for title, rent in (("预算内长租", 3800), ("超预算长租", 4700)):
        response = client.post(
            "/api/listings",
            params={"workspace_id": workspace},
            json={
                "title": title,
                "city": "杭州",
                "monthly_rent_cny": rent,
                "min_lease_months": 12,
            },
        )
        assert response.status_code == 201, response.text

    calls = [
        ("update_workspace_preferences", {"lease_months": 12}),
        (
            "search_listings",
            {"scope": "workspace", "max_monthly_rent_cny": 5000, "lease_months": 6},
        ),
    ]
    if mode == "model":
        model_gateway(
            monkeypatch, "openai", calls, lambda _: live_reply("openai", calls=calls)
        )
    stream(client, path, "更新长期租期为 12 个月，然后只搜索工作区房源。")
    proposal = task_view(client, path, "waiting_approval")["pending_action"]
    assert proposal["tool"] == "update_workspace_preferences"
    decide(client, path, proposal, "approve")

    final = task_view(client, path, "completed")
    trace = final["turns"][-1]["trace"]
    assert trace["arguments"]["lease_months"] == 12
    assert trace["arguments"]["max_monthly_rent_cny"] == 4000
    assert [record["title"] for record in trace["result"]["matches"]] == ["预算内长租"]


def test_revision_after_snapshot_save_preserves_independent_memory(client, monkeypatch):
    workspace, path, _ = mixed_workspace(client, monkeypatch, "expired")
    stream(
        client,
        path,
        "保存西兴里开间后约看 2035-06-05 09:00 到 09:30；记住这条记忆：优先安静。",
        number=2,
    )
    save = task_view(client, path, "waiting_approval")["pending_action"]
    saved = decide(client, path, save, "approve")
    view = task_view(client, path, "waiting_approval", after_action=save["id"])
    old = view["pending_action"]
    assert old["tool"] == "manage_viewing"
    response = client.post(
        f"{path}/tasks/{view['task']['id']}/revise",
        json={"pending_action_id": old["id"], "text": "全部改到 2035-06-10 下午。"},
    )
    assert response.status_code == 200, response.text
    new = task_view(client, path, "waiting_approval", after_action=old["id"])[
        "pending_action"
    ]
    assert "2035-06-10" in new["preview"]["新时段"]
    assert "实时核验未命中" in new["preview"]["在租状态"]
    assert schedule(client, workspace)["appointments"] == []
    assert (
        decide(client, path, new, "approve")["result"]["listing_id"]
        == saved["result"]["listing_ids"][0]
    )
    memory = task_view(client, path, "waiting_approval", after_action=new["id"])[
        "pending_action"
    ]
    assert memory["tool"] == "record_workspace_memory"
    decide(client, path, memory, "reject")
    final = task_view(client, path, "completed")
    assert [a["status"] for a in final["resolved_actions"]] == [
        "approved",
        "expired",
        "approved",
        "rejected",
    ]
    assert len(schedule(client, workspace)["appointments"]) == 1


@pytest.mark.parametrize("mode", ["demo", "model"])
@pytest.mark.parametrize(
    ("tool", "original", "initial", "revision", "changes", "field", "expected"),
    [
        (
            "record_workspace_memory",
            "记住这条记忆：优先安静",
            {"content": "优先安静"},
            "改成优先采光",
            {"content": "优先采光"},
            "内容",
            "优先采光",
        ),
        (
            "update_workspace_preferences",
            "以后都按4500元找",
            {"max_monthly_rent_cny": 4500},
            "预算改成3500元",
            {"max_monthly_rent_cny": 3500},
            "月租上限",
            3500,
        ),
        (
            "import_listing",
            "补录《手录一居》杭州，月租3100元，租期6个月",
            {"title": "手录一居", "city": "杭州", "monthly_rent_cny": 3100},
            "月租改成3200元",
            {"monthly_rent_cny": 3200},
            "月租",
            3200,
        ),
    ],
)
def test_revision_replaces_only_current_write(
    client,
    monkeypatch,
    mode,
    tool,
    original,
    initial,
    revision,
    changes,
    field,
    expected,
):
    workspace, path, _ = mixed_workspace(client, monkeypatch, "normal")
    if mode == "model":
        calls = iter([[(tool, initial)], [], [(tool, initial | changes)]])

        def gateway(_):
            batch = next(calls)
            return (
                live_reply("openai", calls=batch)
                if batch
                else live_reply("openai", text="请核对。")
            )

        model_gateway(monkeypatch, "openai", [], gateway)
    stream(client, path, original, number=2)
    before = task_view(client, path, "waiting_approval")
    card = before["pending_action"]
    assert card["tool"] == tool
    assert client.post(
        f"{path}/tasks/{before['task']['id']}/revise",
        json={"text": revision, "pending_action_id": card["id"]},
    ).is_success
    after = task_view(client, path, "waiting_approval", after_action=card["id"])
    new = after["pending_action"]
    assert new["tool"] == tool and new["preview"][field] == expected
    assert after["task"]["id"] == before["task"]["id"]
    assert client.post(f"{path}/approvals/{card['id']}/approve").status_code == 409
    assert client.get(f"/api/workspaces/{workspace}/memories").json() == []
    assert len(schedule(client, workspace)["candidates"]) == 1
    assert (
        next(w for w in client.get("/api/workspaces").json() if w["id"] == workspace)[
            "max_monthly_rent_cny"
        ]
        == 4000
    )
    assert decide(client, path, new, "approve")["status"] == "approved"
    task_view(client, path, "completed")


def test_revision_resolves_appointment_only_plan_from_latest_schedule(
    client, monkeypatch
):
    with monkeypatch.context() as initial:
        workspace, path, titles = reschedule_requests(client, initial)
        before = schedule(client, workspace)["appointments"]
        stream(client, path, "将三套看房预约分别改期。")
    first = task_view(client, path, "waiting_approval")
    old = first["pending_action"]["id"]
    new_slot = slot("10:30", "11:00")
    calls = [
        (
            "manage_viewing",
            {
                "operation": "reschedule",
                "appointment_id": before[0]["id"],
                "slot": new_slot,
            },
        )
    ]
    model_gateway(
        monkeypatch, "openai", calls, lambda _: live_reply("openai", calls=calls)
    )
    assert client.post(
        f"{path}/tasks/{first['task']['id']}/revise",
        json={"pending_action_id": old, "text": "第一套改到10:30到11:00，其他不变。"},
    ).is_success
    card = task_view(client, path, "waiting_approval", after_action=old)[
        "pending_action"
    ]
    assert card["preview"]["房源"] == titles[0] and "10:30" in card["preview"]["新时段"]
    assert schedule(client, workspace)["appointments"] == before
    decide(client, path, card, "reject")
    following = task_view(client, path, "waiting_approval", after_action=card["id"])
    assert following["pending_action"]["preview"]["房源"] == titles[1]


@pytest.mark.parametrize(
    "omitted",
    [
        (),
        ("manage_viewing",),
        ("search_listings",),
        ("update_workspace_preferences",),
        ("update_workspace_preferences", "search_listings"),
        ("manage_viewing", "update_workspace_preferences", "search_listings"),
    ],
)
@pytest.mark.parametrize("approve_budget", [True, False])
def test_model_mixed_plan_resumes_explicit_requests(
    client, monkeypatch, omitted, approve_budget
):
    workspace, path, _ = mixed_workspace(client, monkeypatch, "expired")
    calls = [
        ("save_external_candidate", {"listing_ref": "西兴里开间"}),
        (
            "manage_viewing",
            {
                "operation": "create",
                "listing_ref": "西兴里开间",
                "slot": slot("09:00", "09:30"),
            },
        ),
        (
            "import_listing",
            {
                "title": "手录庭院",
                "city": "杭州",
                "monthly_rent_cny": 3500,
                "min_lease_months": 6,
            },
        ),
        ("record_workspace_memory", {"content": "优先采光"}),
        ("update_workspace_preferences", {"max_monthly_rent_cny": 4500}),
        ("search_listings", {"scope": "workspace"}),
    ]
    proposed = [(name, args) for name, args in calls if name not in omitted]
    model_gateway(
        monkeypatch, "openai", proposed, lambda _: live_reply("openai", calls=proposed)
    )
    stream(
        client,
        path,
        "保存西兴里开间并在 2035-06-05 09:00 到 09:30 约看。补录房源：手录庭院，杭州，月租3500，租期6个月。记住这条记忆：优先采光。以后都按 4500 元找，然后只搜索工作区房源。",
        number=2,
    )
    previous = None
    for tool, _ in calls[:-1]:
        if tool == "manage_viewing":
            continue
        view = task_view(client, path, "waiting_approval", after_action=previous)
        action = view["pending_action"]
        assert action["tool"] == tool
        if not previous:
            plan = view["turns"][-1]["reply"]
            assert plan.count("更新找房条件") == 1
            assert plan.count("筛选房源") == 1
            assert plan.index("筛选房源") > plan.index("更新找房条件")
            assert plan.count("09:00–09:30") == 1
            assert "2、西兴里开间" in plan
        if tool == "update_workspace_preferences":
            assert action["preview"]["月租上限"] == 4500
            assert view["facts"]["max_monthly_rent_cny"] == 4000
        reject = not previous or (
            tool == "update_workspace_preferences" and not approve_budget
        )
        decide(client, path, action, "reject" if reject else "approve")
        previous = action["id"]
    completed = task_view(client, path, "completed")
    final = completed["turns"][-1]
    searches = [
        step
        for turn in completed["turns"][1:]
        for step in turn["trace"]["steps"]
        if step["tool"] == "search_listings"
    ]
    assert len(searches) == int(approve_budget)
    current = next(
        w for w in client.get("/api/workspaces").json() if w["id"] == workspace
    )
    assert current["max_monthly_rent_cny"] == (4500 if approve_budget else 4000)
    assert "西兴里开间，已跳过" in final["reply"]
    assert "前提「保存平台房源 · 西兴里开间」未生效" in final["reply"]
    [memory] = client.get(f"/api/workspaces/{workspace}/memories").json()
    assert memory["content"] == "优先采光"
    if approve_budget:
        assert final["trace"]["arguments"]["scope"] == "workspace"
        assert final["trace"]["arguments"]["max_monthly_rent_cny"] == 4500
        assert "手录庭院" in [r["title"] for r in final["trace"]["result"]["matches"]]
    else:
        assert "前提「更新找房条件」未生效" in final["reply"]
    assert schedule(client, workspace)["appointments"] == []


@pytest.mark.parametrize(
    "instruction",
    [
        "以后都按4000元找",
        "这次按4600元找",
        "这套房源月租3500元",
        "以后找采光好的房源",
        "不要以后都按4600元找",
        "暂时不要修改，今后按4600元找",
        "仅本次，今后都按4600元找",
        "以后按这套月租3500元找",
        "以后按4600元找，或者按4800元找",
        "以后都按4600元找？",
        "如果以后都按4600元找",
        "假如，今后都按4600元找",
        "以后按4600或4700元找",
        "以后按4600元找，今后按4700元找",
        "以后按4600元找，预算上限4700元",
        "以后按4600元找，但先别改预算",
    ],
)
def test_partial_plan_does_not_authorize_budget_from_incidental_amounts(
    client, monkeypatch, instruction
):
    _, path, _ = mixed_workspace(client, monkeypatch, "normal")
    calls = [
        ("save_external_candidate", {"listing_ref": "西兴里开间"}),
        ("record_workspace_memory", {"content": "优先采光"}),
    ]
    model_gateway(
        monkeypatch, "openai", calls, lambda _: live_reply("openai", calls=calls)
    )
    _, initial = stream(
        client,
        path,
        f"保存西兴里开间。记住这条记忆：优先采光。{instruction}，然后只搜索工作区房源。",
        number=2,
    )[-1]
    assert "记录决策记忆" in initial["reply"]
    assert "更新找房条件" not in initial["reply"]


@pytest.mark.parametrize(
    "tail", ["", "，然后不要只搜索工作区房源", "，最后仅查工作区房源"]
)
def test_partial_preference_proposal_preserves_lease_and_search_scope(
    client, monkeypatch, tail
):
    _, path, _ = mixed_workspace(client, monkeypatch, "normal")
    calls = [
        ("record_workspace_memory", {"content": "优先采光"}),
        ("update_workspace_preferences", {"lease_months": 12}),
    ]
    if tail:
        calls.insert(0, ("search_listings", {"scope": "workspace"}))
    model_gateway(
        monkeypatch, "openai", calls, lambda _: live_reply("openai", calls=calls)
    )
    _, initial = stream(
        client,
        path,
        f"记住这条记忆：优先采光。更新长期租期为12个月。今后都按4,600元找{tail}。",
        number=2,
    )[-1]
    assert initial["reply"].count("更新找房条件") == 1
    assert initial["reply"].count("筛选房源") == int("最后" in tail)
    memory = task_view(client, path, "waiting_approval")["pending_action"]
    decide(client, path, memory, "reject")
    action = task_view(client, path, "waiting_approval", after_action=memory["id"])[
        "pending_action"
    ]
    assert action["preview"]["计划租住月数"] == 12
    assert action["preview"]["月租上限"] == 4600
    decide(client, path, action, "approve")
    completed = task_view(client, path, "completed")
    assert completed["facts"]["max_monthly_rent_cny"] == 4600
    assert completed["facts"]["lease_months"] == 12
    assert sum(
        step["tool"] == "search_listings"
        for turn in completed["turns"][1:]
        for step in turn["trace"]["steps"]
    ) == int("最后" in tail)


@pytest.mark.parametrize(("budget", "calls_with_budget"), [(4000, False), (4600, True)])
def test_mixed_search_uses_current_budget_once_per_explicit_request(
    client, monkeypatch, budget, calls_with_budget
):
    _, path, _ = mixed_workspace(client, monkeypatch, "normal")
    search = ("search_listings", {"scope": "workspace"})
    update = ("update_workspace_preferences", {"max_monthly_rent_cny": budget})
    calls = [search, ("record_workspace_memory", {"content": "优先采光"})]
    if calls_with_budget:
        calls.extend([update, update])
    calls.extend(
        [
            search,
            ("search_listings", {"scope": "workspace", "max_monthly_rent_cny": 3500}),
        ]
    )
    model_gateway(
        monkeypatch, "openai", calls, lambda _: live_reply("openai", calls=calls)
    )
    stream(
        client,
        path,
        f"先搜索工作区房源。记住这条记忆：优先采光。以后按{budget}元找，然后只搜索工作区房源。",
        number=2,
    )
    memory = task_view(client, path, "waiting_approval")["pending_action"]
    decide(client, path, memory, "reject")
    if calls_with_budget:
        action = task_view(client, path, "waiting_approval", after_action=memory["id"])[
            "pending_action"
        ]
        assert action["preview"]["月租上限"] == budget
        decide(client, path, action, "approve")
    completed = task_view(client, path, "completed")
    assert [
        step["arguments"]["max_monthly_rent_cny"]
        for turn in completed["turns"][1:]
        for step in turn["trace"]["steps"]
        if step["tool"] == "search_listings"
    ] == [4000, budget]


@pytest.mark.parametrize("included", [False, True])
def test_saved_viewing_requires_one_separate_approval(client, monkeypatch, included):
    workspace, path, _ = mixed_workspace(client, monkeypatch, "normal")
    calls = [("save_external_candidate", {"listing_ref": "第一套"})]
    if included:
        calls.append(
            (
                "manage_viewing",
                {
                    "operation": "create",
                    "listing_ref": "西兴里开间",
                    "slot": slot("09:00", "09:30"),
                },
            )
        )
    model_gateway(
        monkeypatch, "openai", calls, lambda _: live_reply("openai", calls=calls)
    )
    stream(client, path, "保存西兴里开间后约看 2035-06-05 09:00 至 09:30。", number=2)
    initial = task_view(client, path, "waiting_approval")
    assert initial["turns"][-1]["reply"].count("09:00–09:30") == 1
    save = initial["pending_action"]
    saved = decide(client, path, save, "approve")["result"]["listing_ids"]
    card = task_view(client, path, "waiting_approval", after_action=save["id"])[
        "pending_action"
    ]
    assert card["tool"] == "manage_viewing"
    assert schedule(client, workspace)["appointments"] == []
    decide(client, path, card, "approve")
    task_view(client, path, "completed")
    assert [
        a["listing_id"] for a in schedule(client, workspace)["appointments"]
    ] == saved


@pytest.mark.parametrize(
    "request_text",
    [
        "只保存西兴里开间",
        "保存西兴里开间并在 2035-06-05 09:00 到 09:30 约看？",
        "保存西兴里开间并在 2035-06-05 10:00 到 09:30 约看",
        "保存西兴里开间，暂不在 2035-06-05 09:00 到 09:30 约看西兴里开间",
        "保存西兴里开间，不要约看 2035-06-05 09:00 到 09:30",
        "保存西兴里开间并在 2035-06-05 09:00 到 09:30 约看另一套",
        "保存西兴里开间并在 2035-06-05 09:00 到 09:30 约看本地一居",
    ],
)
def test_model_never_infers_viewing_from_save_alone(client, monkeypatch, request_text):
    workspace, path, _ = mixed_workspace(client, monkeypatch, "normal")
    calls = [
        ("save_external_candidate", {"listing_ref": "西兴里开间"}),
        ("record_workspace_memory", {"content": "优先采光"}),
    ]
    model_gateway(
        monkeypatch, "openai", calls, lambda _: live_reply("openai", calls=calls)
    )
    stream(client, path, request_text + "。记住这条记忆：优先采光。", number=2)
    save = task_view(client, path, "waiting_approval")["pending_action"]
    decide(client, path, save, "approve")
    card = task_view(client, path, "waiting_approval", after_action=save["id"])[
        "pending_action"
    ]
    assert card["tool"] == "record_workspace_memory"
    assert schedule(client, workspace)["appointments"] == []


@pytest.mark.parametrize("selected", ["source-1", "source-2"])
def test_model_recovers_only_explicit_subset_of_batch(client, monkeypatch, selected):
    from test_batch_approval import search

    workspace, path, _ = search(client, monkeypatch, 2)
    calls = [("save_external_candidate", {"listing_refs": ["第一套", "第二套"]})]
    model_gateway(
        monkeypatch, "openai", calls, lambda _: live_reply("openai", calls=calls)
    )
    stream(
        client,
        path,
        "保存第一套和第二套，只约看第二套 2035-06-05 10:00 到 10:30。",
        number=2,
    )
    initial = task_view(client, path, "waiting_approval")
    assert "2、西兴 2" in initial["turns"][-1]["reply"]
    save = initial["pending_action"]
    result = client.post(
        f"{path}/approvals/{save['id']}/approve", json={"selected_ids": [selected]}
    )
    assert result.json()["status"] == "approved"
    if selected == "source-2":
        card = task_view(client, path, "waiting_approval", after_action=save["id"])[
            "pending_action"
        ]
        assert card["preview"]["房源"] == "西兴 2"
        decide(client, path, card, "reject")
    final = task_view(client, path, "completed")
    if selected == "source-1":
        assert "西兴 2，已跳过" in final["turns"][-1]["reply"]
    assert schedule(client, workspace)["appointments"] == []


def test_unsuccessful_save_skips_recovered_viewing(client, monkeypatch):
    from test_batch_approval import search

    workspace, path, _ = search(client, monkeypatch, 2, incomplete=("1",))

    def missing(selection):
        raise listing_sources.ListingSourceError(
            "source_offer_missing", "实时核验未命中", 404
        )

    monkeypatch.setattr(listing_sources, "resolve_external", missing)
    calls = [
        ("save_external_candidate", {"listing_ref": "第一套"}),
        ("record_workspace_memory", {"content": "优先采光"}),
    ]
    model_gateway(
        monkeypatch, "openai", calls, lambda _: live_reply("openai", calls=calls)
    )
    stream(
        client,
        path,
        "保存第一套并约看 2035-06-05 10:00 到 10:30。记住这条记忆：优先采光。",
        number=2,
    )
    save = task_view(client, path, "waiting_approval")["pending_action"]
    assert decide(client, path, save, "approve")["status"] == "failed"
    card = task_view(client, path, "waiting_approval", after_action=save["id"])[
        "pending_action"
    ]
    assert card["tool"] == "record_workspace_memory"
    decide(client, path, card, "reject")
    final = task_view(client, path, "completed")
    assert "西兴 1，已跳过" in final["turns"][-1]["reply"]
    assert schedule(client, workspace)["appointments"] == []
