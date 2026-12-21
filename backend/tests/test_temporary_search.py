import pytest
from test_agent_phase2 import fake_model
from test_agent_viewing_tasks import task_view
from test_hitl_and_memories import checked
from test_hitl_and_memories import client as client
from test_workspaces import create_session, create_workspace, stream

from app.agent import service
from app.agent.policy import Decision
from app.integrations import listing_sources, maps
from evals.dialogue_fixtures import FixtureSources, _offer


@pytest.fixture
def search_workspace(client):
    workspace = create_workspace(
        client,
        city="杭州",
        max_monthly_rent_cny=4000,
        lease_months=12,
        destination_address="杭州东站",
    )["id"]
    for title, city, rent, lease in (
        ("地铁公寓", "杭州", 3800, 12),
        ("安静庭院", "杭州", 4300, 12),
        ("超预算公寓", "杭州", 4600, 12),
        ("超租期公寓", "杭州", 4200, 18),
        ("租期待补全", "杭州", 4100, None),
        ("异地公寓", "上海", 4200, 12),
    ):
        response = client.post(
            "/api/listings",
            params={"workspace_id": workspace},
            json={
                "title": title,
                "city": city,
                "monthly_rent_cny": rent,
                "min_lease_months": lease,
                "address": {"安静庭院": "黄龙体育中心", "地铁公寓": "武林广场"}.get(
                    title
                ),
            },
        )
        assert response.status_code == 201, response.text
    return workspace


def new_search_session(client, workspace):
    session = create_session(client, workspace)["id"]
    return f"/api/workspaces/{workspace}/sessions/{session}"


def send(client, path, message, number):
    name, response = stream(client, path, message, number=number)[-1]
    assert name == "completed", response
    return response


def answer(client, path, message, number):
    waiting = task_view(client, path, "waiting_input")
    task_id = waiting["task"]["id"]
    checked(
        client.post(
            f"{path}/tasks/{task_id}/answer",
            json={"request_id": f"{number:032x}", "text": message},
        )
    )
    continued = task_view(client, path, "completed")
    assert continued["task"]["id"] == task_id
    return continued["turns"][-1]


@pytest.mark.parametrize("mode", ["demo", "model"])
def test_temporary_budget_changes_search_without_writing_workspace(
    client, search_workspace, monkeypatch, mode
):
    path = new_search_session(client, search_workspace)
    if mode == "model":
        fake_model(
            monkeypatch, Decision("search_listings", {"scope": "workspace"}, "model")
        )
    turn = send(client, path, "预算改成 4500，优先安静", 1)
    result = turn["trace"]["result"]
    assert [item["title"] for item in result["matches"]] == ["安静庭院", "地铁公寓"]
    assert len(result["pending_ids"]) == 1
    assert result["effective_criteria"] == {
        "city": "杭州",
        "max_monthly_rent_cny": 4500,
        "lease_months": 12,
        "preferences_text": "安静优先",
        "destination_address": "杭州东站",
    }
    profiles = checked(client.get("/api/workspaces"))
    profile = next(item for item in profiles if item["id"] == search_workspace)
    assert profile["max_monthly_rent_cny"] == 4000
    assert profile["preferences_text"] == ""
    assert checked(client.get(f"/api/workspaces/{search_workspace}/memories")) == []


@pytest.mark.parametrize("mode", ["demo", "model"])
def test_continuing_search_uses_temporary_criteria_even_after_session_reload(
    client, search_workspace, monkeypatch, mode
):
    path = new_search_session(client, search_workspace)
    if mode == "model":
        fake_model(
            monkeypatch, Decision("search_listings", {"scope": "workspace"}, "model")
        )
    send(client, path, "预算改成 4500，优先安静", 1)
    checked(client.get(path))
    if mode == "model":
        fake_model(
            monkeypatch,
            Decision(
                "search_listings",
                {
                    "scope": "workspace",
                    "max_monthly_rent_cny": 4000,
                    "lease_months": 18,
                },
                "model",
            ),
        )
    turn = send(client, path, "再换一批", 2)
    result = turn["trace"]["result"]
    assert {item["title"] for item in result["matches"]} == {"地铁公寓", "安静庭院"}
    assert result["effective_criteria"]["lease_months"] == 12
    assert result["effective_criteria"]["preferences_text"] == "安静优先"

    other = new_search_session(client, search_workspace)
    if mode == "model":
        fake_model(
            monkeypatch, Decision("search_listings", {"scope": "workspace"}, "model")
        )
    result = send(client, other, "找工作区房源", 1)["trace"]["result"]
    assert [item["title"] for item in result["matches"]] == ["地铁公寓"]
    assert result["effective_criteria"]["preferences_text"] == ""


@pytest.mark.parametrize("mode", ["demo", "model"])
def test_restoring_budget_only_and_starting_an_independent_search(
    client, search_workspace, monkeypatch, mode
):
    path = new_search_session(client, search_workspace)

    def search(text, number):
        if mode == "model":
            fake_model(
                monkeypatch,
                Decision(
                    "search_listings",
                    {
                        "scope": "workspace",
                        "max_monthly_rent_cny": 4500,
                    },
                    "model",
                ),
            )
        return send(client, path, text, number)["trace"]["result"]

    search("预算改成 4500，优先安静", 1)
    restored = search("按原预算找", 2)
    assert [item["title"] for item in restored["matches"]] == ["地铁公寓"]
    assert restored["effective_criteria"]["preferences_text"] == "安静优先"
    independent = search("开始一次独立的新找房，查工作区房源", 3)
    assert [item["title"] for item in independent["matches"]] == ["地铁公寓"]
    assert independent["effective_criteria"]["preferences_text"] == ""


@pytest.mark.parametrize("mode", ["demo", "model"])
def test_ambiguous_search_waits_for_the_users_choice(
    client, search_workspace, monkeypatch, mode
):
    path = new_search_session(client, search_workspace)
    if mode == "model":
        fake_model(
            monkeypatch, Decision("search_listings", {"scope": "workspace"}, "model")
        )
    send(client, path, "预算改成4500，优先安静", 1)
    if mode == "model":
        fake_model(
            monkeypatch, Decision("search_listings", {"scope": "workspace"}, "model")
        )
    events = stream(client, path, "帮我找房", number=2)
    assert not any(data.get("stage") == "tool_started" for _, data in events)
    name, turn = events[-1]
    assert name == "completed"
    assert turn["trace"]["status"] == "needs_input"
    assert turn["trace"]["result"]["missing_fields"] == ["search_continuation"]

    if mode == "model":
        fake_model(
            monkeypatch, Decision("search_listings", {"scope": "workspace"}, "model")
        )
    resumed = answer(client, path, "沿用", 3)["trace"]["result"]
    assert {item["title"] for item in resumed["matches"]} == {"地铁公寓", "安静庭院"}


@pytest.mark.parametrize("mode", ["demo", "model"])
def test_long_term_search_changes_require_approval_and_reach_other_sessions(
    client, search_workspace, monkeypatch, mode
):
    path = new_search_session(client, search_workspace)
    other = new_search_session(client, search_workspace)
    profile_url = f"/api/workspaces/{search_workspace}"

    def propose(text, tool, args, number):
        if mode == "model":
            fake_model(monkeypatch, Decision(tool, args, "model"))
        trace = send(client, path, text, number)["trace"]
        assert trace["status"] == "needs_input"
        action = trace["result"]["pending_action"]
        assert action["tool"] == tool
        return f"{path}/approvals/{action['id']}"

    budget = {"max_monthly_rent_cny": 4500}
    action = propose("以后都按4500元找", "update_workspace_preferences", budget, 1)
    assert checked(client.post(f"{action}/reject"))["status"] == "rejected"
    assert checked(client.get(other))["facts"]["max_monthly_rent_cny"] == 4000

    action = propose("以后都按4500元找", "update_workspace_preferences", budget, 2)
    assert checked(client.post(f"{action}/approve"))["status"] == "approved"
    assert checked(client.get(other))["facts"]["max_monthly_rent_cny"] == 4500

    memory = {"content": "安静优先", "category": "preference"}
    action = propose("把安静优先记下来", "record_workspace_memory", memory, 3)
    assert checked(client.get(f"{profile_url}/memories")) == []
    assert checked(client.post(f"{action}/reject"))["status"] == "rejected"
    assert checked(client.get(f"{profile_url}/memories")) == []

    action = propose("把安静优先记下来", "record_workspace_memory", memory, 4)
    assert checked(client.post(f"{action}/approve"))["status"] == "approved"
    [saved] = checked(client.get(f"{profile_url}/memories"))
    assert (saved["content"], saved["category"]) == ("安静优先", "preference")

    if mode == "model":
        fake_model(
            monkeypatch, Decision("search_listings", {"scope": "workspace"}, "model")
        )
    results = send(client, other, "在工作区找房", 1)["trace"]["result"]
    assert [row["title"] for row in results["matches"]] == ["安静庭院", "地铁公寓"]
    assert results["effective_criteria"]["preferences_text"] == "安静优先"


@pytest.mark.parametrize("mode", ["demo", "model"])
def test_platform_continuation_keeps_city_budget_and_lease_and_reports_missing_lease(
    client, search_workspace, monkeypatch, mode
):
    fixtures = FixtureSources("normal", search_workspace, local=False)
    fixtures.offers.update(
        {
            "quiet": _offer("quiet", "安静庭院", 4300, months=6),
            "unknown": _offer("unknown", "租期待补全", 4100, months=None),
        }
    )
    monkeypatch.setattr(
        listing_sources.ListingSourceOrchestrator,
        "search",
        lambda _, query: fixtures.search(query),
    )
    path = new_search_session(client, search_workspace)
    for number, text in enumerate(
        ("预算改成4500，想租六个月，找平台房源", "再换一批"), 1
    ):
        if mode == "model":
            fake_model(
                monkeypatch,
                Decision(
                    "search_listings",
                    {
                        "scope": "platform",
                        "city": "上海",
                        "max_monthly_rent_cny": 4900,
                        "lease_months": 12,
                    },
                    "model",
                ),
            )
        result = send(client, path, text, number)["trace"]["result"]
        assert set(result["pending_ids"]) == {"qianjiang", "unknown"}
        assert {listing["id"] for listing in result["external_matches"]} - set(
            result["pending_ids"]
        ) == {"xixing", "bingjiang", "quiet"}
        assert result["effective_criteria"]["city"] == "杭州"
        assert result["effective_criteria"]["max_monthly_rent_cny"] == 4500
        assert result["effective_criteria"]["lease_months"] == 6


def test_demo_continuation_uses_the_explicitly_requested_workspace_scope(
    client, search_workspace, monkeypatch
):
    fixtures = FixtureSources("temporary_search", search_workspace, local=False)
    monkeypatch.setattr(
        listing_sources.ListingSourceOrchestrator,
        "search",
        lambda _, query: fixtures.search(query),
    )
    path = new_search_session(client, search_workspace)
    send(client, path, "预算改成4500，优先安静", 1)
    send(client, path, "按刚才的条件继续找平台房源", 2)
    assert (
        send(client, path, "再换一批", 3)["trace"]["arguments"]["scope"] == "platform"
    )

    trace = send(client, path, "按刚才的条件继续查工作区房源", 4)["trace"]
    assert trace["arguments"]["scope"] == "workspace"
    result = trace["result"]
    assert [row["title"] for row in result["matches"]] == ["安静庭院", "地铁公寓"]
    assert len(result["pending_ids"]) == 1
    assert result["effective_criteria"]["max_monthly_rent_cny"] == 4500
    assert result["effective_criteria"]["lease_months"] == 12
    assert result["effective_criteria"]["preferences_text"] == "安静优先"


@pytest.mark.parametrize("mode", ["demo", "model"])
def test_dealbreaker_exception_waits_for_confirmation_and_stays_in_this_search(
    client, search_workspace, monkeypatch, mode
):
    path = new_search_session(client, search_workspace)
    profile_url = f"/api/workspaces/{search_workspace}"
    response = client.post(
        "/api/listings",
        params={"workspace_id": search_workspace},
        json={
            "title": "合租次卧",
            "city": "杭州",
            "monthly_rent_cny": 2200,
            "min_lease_months": 3,
        },
    )
    assert response.status_code == 201
    original = checked(
        client.post(
            f"{profile_url}/memories",
            json={
                "content": "不接受合租",
                "category": "dealbreaker",
            },
        ),
        201,
    )

    def plan_search():
        if mode == "model":
            fake_model(
                monkeypatch,
                Decision("search_listings", {"scope": "workspace"}, "model"),
            )

    plan_search()
    assert [
        row["title"]
        for row in send(client, path, "帮我找房", 1)["trace"]["result"]["matches"]
    ] == ["地铁公寓"]
    plan_search()
    events = stream(client, path, "这次也可以考虑合租，继续找", number=2)
    assert not any(data.get("stage") == "tool_started" for _, data in events)
    assert events[-1][1]["trace"]["result"]["missing_fields"] == [
        "dealbreaker_confirmation"
    ]
    plan_search()
    result = answer(client, path, "确认临时放宽", 3)["trace"]["result"]
    assert "合租次卧" in {row["title"] for row in result["matches"]}
    assert checked(client.get(f"{profile_url}/memories")) == [original]
    plan_search()
    other = new_search_session(client, search_workspace)
    assert [
        row["title"]
        for row in send(client, other, "帮我找房", 1)["trace"]["result"]["matches"]
    ] == ["地铁公寓"]


@pytest.mark.parametrize("mode", ["demo", "model"])
def test_compare_shortest_commute_uses_the_current_search_results(
    client, search_workspace, monkeypatch, mode
):
    monkeypatch.setattr(service, "get_map_provider", maps.DemoMap)
    monkeypatch.setattr(
        maps,
        "DEMO_ESTIMATES",
        {
            ("杭州", "武林广场", "杭州", "杭州东站"): 22 * 60,
            ("杭州", "黄龙体育中心", "杭州", "杭州东站"): 36 * 60,
        },
    )
    path = new_search_session(client, search_workspace)
    if mode == "model":
        fake_model(
            monkeypatch, Decision("search_listings", {"scope": "workspace"}, "model")
        )
    send(client, path, "预算改成4500，优先安静", 1)
    if mode == "model":
        fake_model(
            monkeypatch,
            Decision("compare_listings", {"listing_refs": ["安静庭院"]}, "model"),
        )
    result = send(client, path, "看看其中通勤最短的", 2)["trace"]["result"]
    assert [item["listing"]["title"] for item in result["items"]] == [
        "地铁公寓",
        "安静庭院",
    ]
    assert result["effective_criteria"]["max_monthly_rent_cny"] == 4500
    assert result["effective_criteria"]["preferences_text"] == "安静优先"


@pytest.mark.parametrize("mode", ["demo", "model"])
def test_saving_a_platform_listing_uses_the_temporary_budget(
    client, search_workspace, monkeypatch, mode
):
    fixtures = FixtureSources("temporary_search", search_workspace, local=False)
    monkeypatch.setattr(
        listing_sources.ListingSourceOrchestrator,
        "search",
        lambda _, query: fixtures.search(query),
    )
    monkeypatch.setattr(listing_sources, "resolve_external", fixtures.resolve)
    path = new_search_session(client, search_workspace)
    if mode == "model":
        fake_model(
            monkeypatch, Decision("search_listings", {"scope": "platform"}, "model")
        )
    result = send(client, path, "预算改成4500，优先安静，找平台房源", 1)["trace"][
        "result"
    ]
    assert result["external_matches"][0]["title"] == "安静平台一居"
    if mode == "model":
        fake_model(
            monkeypatch,
            Decision(
                "save_external_candidate", {"listing_ref": "安静平台一居"}, "model"
            ),
        )
    trace = send(client, path, "保存安静平台一居到候选", 2)["trace"]
    result = trace["result"]
    action = result["pending_action"]
    receipt = checked(client.post(f"{path}/approvals/{action['id']}/approve"))
    assert receipt["status"] == "approved"
    result = receipt["result"]
    assert result["listing"]["title"] == "安静平台一居"
    assert checked(client.get(path))["facts"]["max_monthly_rent_cny"] == 4000


@pytest.mark.parametrize(
    "decision",
    [
        Decision(
            "update_workspace_preferences", {"max_monthly_rent_cny": 4500}, "model"
        ),
        Decision("record_workspace_memory", {"content": "安静优先"}, "model"),
    ],
)
def test_model_cannot_propose_long_term_changes_for_a_temporary_search(
    client, search_workspace, monkeypatch, decision
):
    path = new_search_session(client, search_workspace)
    fake_model(monkeypatch, decision)
    result = send(client, path, "预算改成4500，优先安静", 1)["trace"]["result"]
    assert "pending_action" not in result
    assert checked(client.get(path))["pending_action"] is None


@pytest.mark.parametrize("mode", ["demo", "model"])
def test_rewind_discards_newer_temporary_conditions_and_keeps_earlier_ones(
    client, search_workspace, monkeypatch, mode
):
    path = new_search_session(client, search_workspace)

    def search(text, number):
        if mode == "model":
            fake_model(
                monkeypatch,
                Decision("search_listings", {"scope": "workspace"}, "model"),
            )
        return send(client, path, text, number)

    search("预算改成4500，优先安静", 1)
    later = search("预算改成3900，优先采光", 2)
    assert [row["title"] for row in later["trace"]["result"]["matches"]] == ["地铁公寓"]

    from test_agent_rewind import versioned_target

    rewind = checked(
        client.post(f"{path}/rewind", json=versioned_target(client, path, later))
    )
    assert rewind["removed_turns"] == 1
    kept = search("按刚才的条件继续找", 3)["trace"]["result"]
    assert [row["title"] for row in kept["matches"]] == ["安静庭院", "地铁公寓"]
    assert kept["effective_criteria"]["max_monthly_rent_cny"] == 4500
    assert kept["effective_criteria"]["preferences_text"] == "安静优先"
    assert checked(client.get(path))["facts"]["max_monthly_rent_cny"] == 4000


@pytest.mark.parametrize("mode", ["demo", "model"])
@pytest.mark.parametrize("scope,label", [("workspace", "工作区"), ("platform", "平台")])
def test_strict_monthly_ceiling(
    client, search_workspace, monkeypatch, mode, scope, label
):
    fixtures = FixtureSources("normal", search_workspace, local=False)
    monkeypatch.setattr(
        listing_sources.ListingSourceOrchestrator,
        "search",
        lambda _, query: fixtures.search(query),
    )
    path = new_search_session(client, search_workspace)
    if mode == "model":
        fake_model(
            monkeypatch,
            Decision(
                "search_listings",
                {"scope": scope, "max_monthly_rent_cny": 4000},
                "model",
            ),
        )
    result = send(client, path, f"找{label}房源，月租不能超过3000元", 1)["trace"][
        "result"
    ]
    assert result["effective_criteria"]["max_monthly_rent_cny"] == 3000
    assert not result.get("matches")
    assert (
        checked(client.get(new_search_session(client, search_workspace)))["facts"][
            "max_monthly_rent_cny"
        ]
        == 4000
    )


def test_unclear_rent_limit_needs_input(client, search_workspace):
    path = new_search_session(client, search_workspace)
    turn = send(client, path, "找工作区房源，月租不能超过3000或3500元", 1)
    assert "上限" in turn["reply"]
    assert checked(client.get(path))["task"]["status"] == "waiting_input"
    assert not answer(client, path, "月租上限3000元", 2)["trace"]["result"]["matches"]
