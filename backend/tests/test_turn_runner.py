import json
from datetime import date
from threading import Barrier, get_ident

import pytest
from pydantic import ValidationError
from test_external_search_stream import FixtureAdapter, _offer, install_orchestrator
from test_sqlite_backend import database_file as database_file

from app.agent import approvals, service, store
from app.agent.errors import AgentError, TurnCancellation, TurnCancelled
from app.agent.models import Candidate, ContextMetrics, Facts, Trace, TraceStep
from app.agent.policy import Decision, NativeReply
from app.agent.tool_registry import ReadContext, WriteContext
from app.agent.turn_runner import _merge_trace
from app.init_db import initialize_database
from app.integrations import listing_sources
from app.integrations.listing_sources import ExternalSearchResult
from app.integrations.maps import DemoMap
from app.integrations.model import AgentSettings, Model, ModelError
from app.rental import listings, workspaces
from app.rental.commute import MapDestinationPoint, MapListingPoint, MapResolveResult

OLD_DESTINATION = "杭州西站"
NEW_DESTINATION = "杭州东站"
SEARCH_TEXT = f"帮我找房，公司在{NEW_DESTINATION}。"
SEARCH = Decision(
    "search_listings", {"scope": "workspace", "max_monthly_rent_cny": 4000}, "model"
)
EXTERNAL_SEARCH = Decision(
    "search_listings", {"scope": "platform", "max_monthly_rent_cny": 3500}, "model"
)
PREFERENCES = Decision(
    "update_workspace_preferences",
    {"preferences_text": "靠近地铁", "destination_address": NEW_DESTINATION},
    "model",
)
RESPOND = NativeReply("请查看上面的处理结果。")
EMPTY = {"matches": [], "pending_confirmation": [], "empty_reason": "no_city_matches"}


@pytest.fixture
def session(database_file, monkeypatch):
    initialize_database()
    workspace = workspaces.create_workspace(
        workspaces.WorkspaceCreate(
            name="回合测试",
            city="杭州",
            max_monthly_rent_cny=4000,
            lease_months=6,
            destination_address=OLD_DESTINATION,
        )
    )
    monkeypatch.setattr(
        service, "settings", lambda: AgentSettings(_env_file=None, mode="model")
    )
    return store.create_workspace_session(workspace.id, None)


def run_turn(session, text, **kwargs):
    return service.run_turn(
        session.id, session.token, text, workspace_id=session.workspace_id, **kwargs
    )


def session_view(session):
    return store.read_session(
        session.id, session.token, None, "model", workspace_id=session.workspace_id
    )


def approve_card(session, turn):
    return service.resolve_workspace_action(
        session.workspace_id,
        session.id,
        turn.trace.result["pending_action"]["id"],
        approve=True,
    )


def use_demo_mode(monkeypatch):
    monkeypatch.setattr(
        service, "settings", lambda: AgentSettings(_env_file=None, mode="demo")
    )


def workspace_state(session):
    with store.connect() as connection, connection.cursor() as cursor:
        return workspaces.read_workspace(cursor, session.workspace_id)


def plan(monkeypatch, *batches):
    decisions = iter(batches)
    monkeypatch.setattr(Model, "choose_many", lambda *_args, **_kwargs: next(decisions))


@pytest.mark.parametrize(
    ("model", "payload"),
    [
        (
            Candidate,
            {"id": "offer", "title": "房源", "city": "杭州", "monthly_rent_cny": 3000},
        ),
        (
            listings.ExternalSource,
            {
                "provider": "guanyu",
                "reference": "offer",
                "url": "https://www.iguanyu.com/offer",
                "queried_at": "2026-01-01T08:00:00Z",
                "rent_from_cny": 3000,
                "rent_to_cny": 3000,
            },
        ),
    ],
)
def test_listing_snapshots_accept_only_known_optional_commute_statuses(model, payload):
    assert model.model_validate(payload).commute_status is None
    assert (
        model.model_validate(payload | {"commute_status": None}).commute_status is None
    )
    assert (
        model.model_validate(
            payload | {"commute_status": "route_not_found"}
        ).commute_status
        == "route_not_found"
    )
    with pytest.raises(ValidationError, match="commute_status"):
        model.model_validate(payload | {"commute_status": "unknown_status"})


def test_platform_search_keeps_the_unified_district_order_and_reuses_map(
    session, monkeypatch
):
    offers = {
        "上城区": [_offer("company", 2400, 6, "上城区")],
        "西湖区": [
            _offer(f"neighbor-{index}", 2800, None if index == 0 else 6, "西湖区")
            for index in range(5)
        ],
    }
    searched = []
    destinations = []

    def fetch(keyword, _page):
        searched.append(keyword)
        return listing_sources.ProviderSnapshot(offers.get(keyword, []))

    class OfflineMap(DemoMap):
        async def resolve_map(self, items, destination):
            destinations.append(destination.address)
            return MapResolveResult(
                mode="amap",
                destination=MapDestinationPoint(
                    **destination.model_dump(), precision="exact"
                ),
                items=[
                    MapListingPoint(
                        **item.model_dump(),
                        straight_distance_meters=900
                        if item.id == "neighbor-0"
                        else 2400,
                        duration_seconds=600 if item.id == "neighbor-0" else 1200,
                        commute_status="estimated",
                        precision="exact",
                        source="amap",
                    )
                    for item in items
                ],
            )

    workspaces.update_workspace(
        session.workspace_id,
        workspaces.WorkspaceUpdate(destination_address=NEW_DESTINATION),
    )
    offline_map = OfflineMap()
    monkeypatch.setattr(service, "get_map_provider", lambda: offline_map)
    install_orchestrator(
        monkeypatch, ["guanyu"], fetch_page=fetch, map_provider=offline_map
    )
    plan(
        monkeypatch,
        [Decision("search_listings", {"scope": "platform"}, "model")],
        RESPOND,
    )

    turn = run_turn(session, "帮我找平台房源。")

    assert [step.tool for step in turn.trace.steps] == [
        "search_listings",
    ]
    assert searched == ["上城区", "西湖区"]
    assert destinations == [NEW_DESTINATION]
    result = turn.trace.result
    assert result["district_search"] == {
        "mode": "district_priority",
        "destination_address": NEW_DESTINATION,
        "company_district": "上城区",
        "adjacent_districts": ["西湖区"],
        "used_city_fallback": False,
        "sort_basis": "distance_commute",
        "available_districts": [],
        "effective_districts": ["上城区", "西湖区"],
    }
    assert result["search_args"]["target_count"] == 6
    assert result["ids"][:2] == ["neighbor-0", "company"]
    nearest = result["external_matches"][0]["external_source"]
    assert (
        nearest
        | {
            "match_tier": "adjacent_district",
            "match_district": "西湖区",
            "matched_keyword": "西湖区",
            "distance_meters": 900,
            "transit_duration_seconds": 600,
            "commute_status": "estimated",
            "coord_precision": "exact",
        }
        == nearest
    )
    assert [point["id"] for point in result["map_context"]["items"]] == result["ids"]
    summary = turn.trace.steps[0].summary
    assert all(
        label in summary
        for label in (
            "上城区",
            "西湖区",
            "公司同区 1 套",
            "邻近区 5 套",
            "距离",
            "10 分钟",
        )
    )


@pytest.mark.parametrize("mode", ["demo", "model"])
@pytest.mark.parametrize(
    ("reply", "district"),
    [
        ("普陀区", "普陀区"),
        ("在普陀", "普陀区"),
        ("全城找房", None),
        ("跳过分区", None),
        ("不限区", None),
    ],
)
def test_platform_search_resumes_after_a_district_reply(
    session, monkeypatch, mode, reply, district
):
    destination = "无名办公点甲乙"
    workspaces.update_workspace(
        session.workspace_id,
        workspaces.WorkspaceUpdate(city="上海", destination_address=destination),
    )
    # Create the session after setting the city's stored search conditions.
    session = store.create_workspace_session(session.workspace_id, None)
    monkeypatch.setattr(
        service, "settings", lambda: AgentSettings(_env_file=None, mode=mode)
    )
    searched = []

    def fetch(keyword, _page):
        searched.append(keyword)
        return listing_sources.ProviderSnapshot([])

    install_orchestrator(monkeypatch, ["guanyu"], fetch_page=fetch)
    natural_reply = "你上班的地方在哪个区？如果不确定，我也可以帮你在整个上海找。"
    if mode == "model":

        def choose_initial(_model, messages, _tools, **_kwargs):
            if messages[-1]["content"] != "帮我在冠寓找平台房源。":
                return NativeReply(natural_reply)
            instructions = messages[0]["content"]
            assert "平台搜索的 keyword" in instructions
            assert '"pending_district_search"' not in messages[-2]["content"]
            return [
                Decision(
                    "search_listings",
                    {"scope": "platform", "providers": ["guanyu"]},
                    "model",
                )
            ]

        monkeypatch.setattr(Model, "choose_many", choose_initial)
    first = run_turn(session, "帮我在冠寓找平台房源。")
    assert first.trace.status == "needs_input"
    assert first.trace.result["missing"] == ["destination_district"]
    assert (
        first.trace.result["district_search"]["mode"]
        == "district_confirmation_required"
    )
    assert first.trace.result["search_args"]["destination_address"] == destination
    assert first.trace.result["external_matches"] == []
    if mode == "model":
        assert first.reply == natural_reply
        assert session_view(session).turns[0].reply == natural_reply
    else:
        assert all(
            label in first.reply
            for label in (destination, "行政区", "全城找房", "跳过分区")
        )
    assert not searched

    if mode == "model":

        def choose(_model, messages, _tools, **_kwargs):
            if messages[-1]["content"] == reply:
                instructions = messages[0]["content"]
                assert (
                    "用户补充通勤区（如‘在普陀’）用 target_district" in instructions
                    and "skip_district_priority=true" in instructions
                )
                assert '"pending_district_search"' in messages[-2]["content"]
                return [
                    Decision(
                        "search_listings",
                        {"scope": "platform"}
                        | (
                            {"target_district": district}
                            if district
                            else {"skip_district_priority": True}
                        ),
                        "model",
                    )
                ]
            return RESPOND

        monkeypatch.setattr(Model, "choose_many", choose)
    second = run_turn(session, reply)
    assert second.trace.status == "ok"
    assert [
        step.arguments["scope"]
        for step in second.trace.steps
        if step.tool == "search_listings"
    ] == ["platform"]
    args = second.trace.result["search_args"]
    assert args["destination_address"] == destination
    assert args["providers"] == ["guanyu"]
    assert args["target_district"] == district
    assert args["skip_district_priority"] is (district is None)
    metadata = second.trace.result["district_search"]
    assert metadata["mode"] == (
        "district_priority" if district else "citywide_override"
    )
    assert metadata["company_district"] == district
    if district:
        assert searched[0] == district and metadata["adjacent_districts"]
    else:
        assert searched == [None]


@pytest.mark.parametrize(
    "historical_tool", ["search_external_listings", "search_listings"]
)
def test_district_reply_resumes_the_stored_platform_query(
    session, monkeypatch, historical_tool
):
    use_demo_mode(monkeypatch)
    destination = "无名办公点甲乙"
    workspaces.update_workspace(
        session.workspace_id,
        workspaces.WorkspaceUpdate(city="上海", destination_address=destination),
    )
    search_args = {
        "city": "上海",
        "destination_address": destination,
        "providers": ["guanyu"],
    }
    arguments = search_args | (
        {"scope": "platform"} if historical_tool == "search_listings" else {}
    )
    historical_step = TraceStep(
        tool=historical_tool,
        arguments=arguments,
        status="needs_input",
        result={"missing": ["destination_district"], "search_args": search_args},
    )
    # An older multi-tool turn may have a workspace search as its primary trace.
    history = Trace(
        tool="search_listings",
        arguments={"scope": "workspace"},
        steps=[historical_step],
    )
    metrics = ContextMetrics(
        load_ms=0, sql_queries=0, estimated_input_tokens=0, output_reserved=0
    )
    with store.load_for_turn(session.id, None, workspace_id=session.workspace_id) as (
        cursor,
        context,
        started,
    ):
        store.save_turn(
            cursor,
            session.id,
            context,
            "平台也查一下。",
            "公司在哪个区？",
            "demo",
            history,
            metrics,
            started_at=started,
        )

    install_orchestrator(
        monkeypatch,
        ["guanyu"],
        fetch_page=lambda *_: listing_sources.ProviderSnapshot([]),
    )

    assert session_view(session).turns[0].trace == history
    interim = run_turn(session, "只查工作区候选房源。")
    assert interim.trace.arguments["scope"] == "workspace"
    resumed = run_turn(session, "在普陀")
    assert (resumed.trace.tool, resumed.trace.arguments["scope"]) == (
        "search_listings",
        "platform",
    )
    assert {
        key: resumed.trace.result["search_args"][key] for key in search_args
    } == search_args
    assert resumed.trace.result["district_search"]["company_district"] == "普陀区"


@pytest.mark.parametrize("mode", ["demo", "model"])
def test_platform_search_uses_a_workplace_stated_for_this_turn(
    session, monkeypatch, mode
):
    monkeypatch.setattr(
        service, "settings", lambda: AgentSettings(_env_file=None, mode=mode)
    )
    install_orchestrator(
        monkeypatch,
        ["guanyu"],
        fetch_page=lambda *_: listing_sources.ProviderSnapshot([]),
    )
    if mode == "model":
        # An explicit tool destination takes priority over the rule extractor.
        plan(
            monkeypatch,
            [
                Decision(
                    "search_listings",
                    {"scope": "platform", "destination_address": "西兴地铁站"},
                    "model",
                )
            ],
            RESPOND,
        )
    turn = run_turn(session, "帮我找平台房源，我临时在西兴地铁站办公。")
    args = turn.trace.result["search_args"]
    assert args["destination_address"] == "西兴地铁站"
    assert turn.trace.result["district_search"]["company_district"] == "滨江区"
    assert workspace_state(session).destination_address == OLD_DESTINATION


def test_external_search_drops_a_workspace_destination_from_another_city(
    session, monkeypatch
):
    install_orchestrator(
        monkeypatch,
        ["guanyu"],
        fetch_page=lambda *_: listing_sources.ProviderSnapshot([]),
    )
    plan(
        monkeypatch,
        [Decision("search_listings", {"scope": "platform", "city": "上海"}, "model")],
        RESPOND,
    )
    turn = run_turn(session, "找上海的平台房源。")
    assert turn.trace.result["search_args"]["destination_address"] is None
    assert "district_search" not in turn.trace.result


@pytest.mark.parametrize(
    ("city", "destination", "company_district", "text", "search_district"),
    [
        ("杭州", OLD_DESTINATION, "余杭区", "在西湖找平台房源。", "西湖区"),
        (
            "上海",
            "普陀区新国脉大厦",
            "普陀区",
            "帮我在浦东找 5000 以内的平台房源",
            "浦东新区",
        ),
    ],
)
def test_demo_platform_search_uses_an_explicit_district_as_the_search_keyword(
    session, monkeypatch, city, destination, company_district, text, search_district
):
    workspaces.update_workspace(
        session.workspace_id,
        workspaces.WorkspaceUpdate(city=city, destination_address=destination),
    )
    session = store.create_workspace_session(session.workspace_id, None)
    monkeypatch.setattr(
        service, "settings", lambda: AgentSettings(_env_file=None, mode="demo")
    )
    searched = []
    offer = _offer("district-offer", 3000, 6, search_district).model_copy(
        update={"city": city}
    )

    def fetch(keyword, _page):
        searched.append(keyword)
        return listing_sources.ProviderSnapshot([offer])

    install_orchestrator(
        monkeypatch,
        ["guanyu"],
        fetch_page=fetch,
    )
    result = run_turn(session, text).trace.result

    assert result["district_search"]["mode"] == "cross_district_keyword"
    assert result["district_search"]["company_district"] == company_district
    assert result["search_args"]["target_district"] is None
    assert result["keyword"] == search_district
    assert searched == [search_district]
    [listing] = result["external_matches"]
    assert listing["external_source"]["match_tier"] == "keyword_direct"
    assert listing["external_source"]["match_district"] == search_district


def test_temporary_destination_in_a_new_city_does_not_carry_the_old_address_forward(
    session, monkeypatch
):
    install_orchestrator(
        monkeypatch,
        ["guanyu"],
        fetch_page=lambda *_: listing_sources.ProviderSnapshot([]),
    )
    plan(
        monkeypatch,
        [Decision("search_listings", {"scope": "platform", "city": "上海"}, "model")],
        RESPOND,
    )
    turn = run_turn(session, "在上海找平台房源，我临时在普陀区办公。")
    assert turn.trace.result["search_args"]["destination_address"] == "普陀区"
    workspace = workspace_state(session)
    assert (workspace.city, workspace.destination_address) == ("杭州", OLD_DESTINATION)


@pytest.mark.parametrize("expired", [False, True])
def test_saving_district_and_city_fallback_offers_verifies_each_actual_keyword(
    session, monkeypatch, expired
):
    offers = {
        "上城区": _offer("10.1", 2500, 3, "上城区"),
        "西湖区": _offer("10.2", 2400, 3, "西湖区"),
        None: _offer("10.3", 1000, 3, "余杭区"),
    }
    matched = {offer.id: keyword for keyword, offer in offers.items()}
    looked_up = {}

    class Platform(FixtureAdapter):
        def resolve_offer(self, selection, *, context):
            looked_up[selection.reference] = (
                selection.keyword,
                selection.model_fields_set,
            )
            if expired or selection.keyword not in offers:
                raise listing_sources.ListingSourceError(
                    "source_offer_missing", "未查到挂牌。", 404
                )
            return offers[selection.keyword]

    adapter = Platform(
        "guanyu",
        None,
        lambda keyword, _: listing_sources.ProviderSnapshot(
            [offers[keyword]] if keyword in offers else []
        ),
    )
    config = listing_sources.ListingSourceSettings(_env_file=None, provider="guanyu")
    orchestrator = listing_sources.ListingSourceOrchestrator(
        adapters={"guanyu": adapter},
        settings_provider=lambda: config,
        map_provider=DemoMap(),
    )
    monkeypatch.setattr(
        listing_sources, "get_listing_source_orchestrator", lambda: orchestrator
    )
    search = Decision(
        "search_listings", {"scope": "platform", "keyword": NEW_DESTINATION}, "model"
    )
    save = Decision("save_external_candidate", {"listing_refs": list(matched)}, "model")
    plan(monkeypatch, [search], RESPOND, [save], RESPOND)
    first = run_turn(session, f"公司在{NEW_DESTINATION}，请查平台房源。")

    assert first.trace.result["district_search"]["used_city_fallback"]
    rows = first.trace.result["external_matches"]
    assert [row["external_source"]["match_tier"] for row in rows] == [
        "company_district",
        "adjacent_district",
        "city_fallback",
    ]
    found = session_view(session).facts.candidates
    assert {entry.reference: entry.matched_keyword for entry in found} == matched
    assert {entry.keyword for entry in found} == {NEW_DESTINATION}

    proposal = run_turn(session, "把这三套平台房源加入候选。")
    assert proposal.trace.status == "needs_input"
    assert looked_up == {}
    saved = approve_card(session, proposal)

    assert saved.status == "approved"
    assert {ref: keyword for ref, (keyword, _) in looked_up.items()} == matched
    assert all("matched_keyword" in fields for _, fields in looked_up.values())
    records = listings.list_listings(workspace_id=session.workspace_id)
    assert {
        record.external_source.reference: record.external_source.matched_keyword
        for record in records
    } == matched
    assert {record.external_source.snapshot_fallback for record in records} == {expired}
    if expired:
        assert saved.result["snapshot_fallback_ids"]
        assert all("在租状态待核实" in record.source_note for record in records)
        assert all("2026-01-01" in record.source_note for record in records)
        assert {record.external_source.match_tier for record in records} == {
            "company_district",
            "adjacent_district",
            "city_fallback",
        }


@pytest.mark.parametrize("batching", ["serial", "parallel", "duplicate_at_limit"])
def test_turn_can_reply_after_reaching_the_tool_cap(session, monkeypatch, batching):
    planned = 0

    def choose(_model, messages, tools, **_kwargs):
        nonlocal planned
        assert "search_listings" in tools
        if planned == service.MAX_AGENT_STEPS:
            assert "不要再调用任何工具" in messages[-1]["content"]
            return RESPOND
        size = (
            min(3, service.MAX_AGENT_STEPS - planned) if batching == "parallel" else 1
        )
        batch = [
            Decision(
                "search_listings",
                {"scope": "workspace", "max_monthly_rent_cny": 3000 + index},
                "model",
            )
            for index in range(planned, planned + size)
        ]
        if batching == "duplicate_at_limit" and planned == service.MAX_AGENT_STEPS - 1:
            batch.insert(
                0,
                Decision(
                    "search_listings",
                    {"scope": "workspace", "max_monthly_rent_cny": 3000},
                ),
            )
        planned += size
        return batch

    monkeypatch.setattr(Model, "choose_many", choose)
    turn = run_turn(session, "按不同月租上限逐档比较工作区候选。")
    assert [step.tool for step in turn.trace.steps] == [
        "search_listings"
    ] * service.MAX_AGENT_STEPS
    assert [
        step.result["effective_criteria"]["max_monthly_rent_cny"]
        for step in turn.trace.steps
    ] == list(range(3000, 3012))
    assert turn.reply == RESPOND.text
    assert session_view(session).turns == [turn]


@pytest.mark.parametrize("parallel", [False, True])
def test_locked_budget_does_not_count_equivalent_searches_twice(
    session, monkeypatch, parallel
):
    searches = [
        Decision(
            "search_listings", {"scope": "workspace", "max_monthly_rent_cny": rent}
        )
        for rent in (3000, 3001, 3002)
    ]
    batches = [searches] if parallel else [[search] for search in searches]
    plan(monkeypatch, *batches, RESPOND)
    progress = []
    turn = run_turn(session, "帮我找房", on_progress=progress.append)
    (step,) = turn.trace.steps
    assert step.result["effective_criteria"]["max_monthly_rent_cny"] == 4000
    assert step.parallel_group is None
    assert [event["stage"] for event in progress].count("tool_started") == 1
    assert session_view(session).turns == [turn]


def test_initial_model_failure_with_known_destination_persists_error_turn(
    session, monkeypatch
):
    def fail_planning(self, *_args, **_kwargs):
        self.record_usage({"input_tokens": 18, "output_tokens": 2})
        raise ModelError("模型服务暂不可用。")

    def unexpected_write(*_args):
        pytest.fail("A failed plan cannot write workspace preferences")

    monkeypatch.setattr(Model, "choose_many", fail_planning)
    monkeypatch.setattr(WriteContext, "update_preferences", unexpected_write)

    turn = run_turn(
        session, f"帮我在上海找房，租三个月，预算2000以内，公司在{NEW_DESTINATION}。"
    )

    assert turn.reply == "模型服务暂不可用。"
    assert turn.trace.tool == "model"
    assert turn.trace.status == "error"
    assert turn.trace.result == {"code": "model_unavailable"}
    assert turn.metrics.actual_input_tokens == 18
    assert turn.metrics.actual_output_tokens == 2
    assert turn.metrics.actual_total_tokens == 20
    assert session_view(session).turns == [turn]
    assert workspace_state(session).destination_address == OLD_DESTINATION


def test_followup_model_failure_keeps_platform_listings_and_reports_unsaved_request(
    session, monkeypatch, caplog
):
    def choose(_model, messages, _tools, **_kwargs):
        if messages[-1]["content"] == "请根据工具结果继续处理上面的请求。":
            raise ModelError("private fixture detail")
        return [SEARCH, EXTERNAL_SEARCH]

    def execute(decision, *_args, **_kwargs):
        if decision == SEARCH:
            return "杭州\n该城市暂无候选。", Trace(
                tool=decision.name,
                arguments=decision.arguments,
                result={"matches": [], "pending_ids": []},
            )
        return "杭州\n1. 地铁站旁房源", Trace(
            tool=decision.name,
            arguments=decision.arguments,
            result={"external_matches": [{"id": "platform-1"}]},
        )

    monkeypatch.setattr(Model, "choose_many", choose)
    monkeypatch.setattr(service, "execute", execute)
    turn = run_turn(session, "请推荐两套加入候选。")

    assert turn.trace.result["followup_error"] == "model_unavailable"
    assert "model_unavailable" in caplog.text
    assert "private fixture detail" not in caplog.text + turn.reply
    assert "该城市暂无候选" not in turn.reply
    assert turn.reply.count("杭州") == 1
    assert "地铁站旁房源" in turn.reply
    assert "未完成保存" in turn.reply


def test_serial_empty_search_keeps_current_hits_and_deduplicates_reply(
    session, monkeypatch
):
    local = listings.import_listing(
        listings.ListingInput(
            title="工作区开间", city="杭州", monthly_rent_cny=3100, min_lease_months=3
        ),
        workspace_id=session.workspace_id,
    )
    monkeypatch.setattr(
        listing_sources.ListingSourceOrchestrator,
        "search",
        lambda *_args, **_kwargs: ExternalSearchResult(
            matches=[], pending_confirmation=[], empty_reason="no_city_matches"
        ),
    )
    batches = iter(
        (
            [SEARCH],
            [
                SEARCH._replace(
                    arguments=SEARCH.arguments | {"max_monthly_rent_cny": 3500}
                )
            ],
            [EXTERNAL_SEARCH],
        )
    )

    def choose(*_args, **_kwargs):
        if batch := next(batches, None):
            return batch
        raise ModelError("离线模型服务不可用")

    monkeypatch.setattr(Model, "choose_many", choose)
    turn = run_turn(session, "请查工作区和平台房源")

    assert [record.id for record in session_view(session).facts.candidates] == [
        local.id
    ]
    assert turn.trace.result.get("code") is None
    assert turn.trace.steps[-1].result["code"] == "no_city_matches"
    assert turn.reply.count(local.title) == 1
    assert "该城市暂无候选" not in turn.reply


def test_prompt_distinguishes_saved_listings_from_platform_results(
    session, monkeypatch
):
    saved = listings.import_listing(
        listings.ListingInput(
            title="已保存开间", city="杭州", monthly_rent_cny=3100, min_lease_months=3
        ),
        workspace_id=session.workspace_id,
    )
    platform = saved.model_copy(update={"id": "temporary", "title": "平台开间"})
    monkeypatch.setattr(
        listing_sources.ListingSourceOrchestrator,
        "search",
        lambda *_args, **_kwargs: ExternalSearchResult(
            matches=[platform], pending_confirmation=[], empty_reason=None
        ),
    )

    def choose(_model, messages, _tools, **_kwargs):
        if messages[-1]["content"] == SEARCH_TEXT:
            state = json.loads(messages[-2]["content"].removeprefix("结构化事实："))
            assert state["workspace"]["saved_listing_count"] == 1
            assert state["workspace"]["saved_listing_titles"] == [saved.title]
            return [SEARCH, EXTERNAL_SEARCH]
        *_, observation = json.loads(messages[-2]["content"].split("\n", 1)[1])
        assert {
            row["id"]: row["saved_in_workspace"]
            for row in observation["state_changes"]["candidates"]
        } == {saved.id: True, platform.id: False}
        assert "实时核验未命中" not in messages[0]["content"]
        return RESPOND

    monkeypatch.setattr(Model, "choose_many", choose)
    assert run_turn(session, SEARCH_TEXT).reply == RESPOND.text


@pytest.mark.parametrize("new_address", [None, "上海普陀"])
def test_city_change_uses_only_a_valid_new_destination(
    session, monkeypatch, new_address
):
    record = listings.import_listing(
        listings.ListingInput(
            title="普陀开间", city="上海", monthly_rent_cny=3100, min_lease_months=3
        ),
        workspace_id=session.workspace_id,
    )
    monkeypatch.setattr(
        listing_sources.ListingSourceOrchestrator,
        "search",
        lambda *_args, **_kwargs: ExternalSearchResult(
            matches=[record], pending_confirmation=[], empty_reason=None
        ),
    )
    checked = []

    def resolve_map(_access, _items, destination):
        checked.append(destination.address)
        return None

    monkeypatch.setattr(ReadContext, "resolve_map", resolve_map)
    search = Decision("search_listings", {"scope": "platform", "city": "上海"}, "model")
    text = "帮我换上海找平台房源。"
    if new_address:
        text = f"公司调到{new_address}，{text}"
    compare = Decision(
        "compare_listings",
        {
            "listing_refs": ["第一套"],
            "destination": {"city": "上海", "address": OLD_DESTINATION},
        },
        "model",
    )

    def choose(_model, messages, _tools, **_kwargs):
        if messages[-1]["content"].startswith("请根据工具结果继续处理上面的请求。"):
            [observation] = json.loads(messages[-2]["content"].split("\n", 1)[1])
            if observation["tool"] == search.name:
                assert (
                    observation["state_changes"]["destination_address"] == new_address
                )
                return [compare]
            return RESPOND
        return [search]

    monkeypatch.setattr(Model, "choose_many", choose)
    turn = run_turn(session, text + "比较第一套的通勤。")

    assert checked == ([new_address] if new_address else [])
    assert workspace_state(session).destination_address == OLD_DESTINATION
    search_summary = turn.trace.steps[0].summary
    assert OLD_DESTINATION not in search_summary
    step = turn.trace.steps[1]
    if new_address is None:
        assert "城市已变更，新通勤地待补充" in search_summary
        assert step.arguments["destination"] is None
        assert "城市已变更，新通勤地待补充" in step.summary
    else:
        assert step.arguments["destination"] == {"city": "上海", "address": new_address}


def test_viewing_receipts_name_listing_and_use_beijing_weekdays(session, monkeypatch):
    title = "滨江小屋"
    listings.import_listing(
        listings.ListingInput(
            title=title, city="杭州", monthly_rent_cny=3100, min_lease_months=3
        ),
        workspace_id=session.workspace_id,
    )
    original = {"starts_at": "2035-06-05T02:00:00Z", "ends_at": "2035-06-05T02:30:00Z"}
    changed = {"starts_at": "2035-06-06T02:00:00Z", "ends_at": "2035-06-06T02:30:00Z"}
    create = Decision(
        "manage_viewing",
        {"operation": "create", "listing_ref": title, "slot": original},
        "model",
    )
    move = Decision(
        "manage_viewing", {"operation": "reschedule", "slot": changed}, "model"
    )
    plan(monkeypatch, [SEARCH], RESPOND, [create], RESPOND, [move], RESPOND)
    run_turn(session, "找工作区候选房源")
    proposal = run_turn(session, f"安排{title}看房").trace.steps[0]
    action_id = proposal.result["pending_action"]["id"]
    confirmed = service.resolve_workspace_action(
        session.workspace_id, session.id, action_id, approve=True
    )
    repeated = service.resolve_workspace_action(
        session.workspace_id, session.id, action_id, approve=True
    )
    moved = run_turn(session, "改期看房").trace.steps[0]
    action_id = moved.result["pending_action"]["id"]
    rejected = service.resolve_workspace_action(
        session.workspace_id, session.id, action_id, approve=False
    )
    original_label = "2035-06-05（周二）10:00–10:30"
    for receipt in (proposal.summary, confirmed.summary, repeated.summary):
        assert title in receipt and original_label in receipt
    assert rejected.status == "rejected"
    assert rejected.preview["原时段"] == original_label
    assert rejected.preview["新时段"] == "2035-06-06（周三）10:00–10:30"
    assert rejected.preview["房源"] == title


def test_search_and_compare_disclose_unknown_costs_but_respect_explicit_zero(
    session, monkeypatch
):
    for title, management in [("管理费缺失", None), ("管理费已核对", 0)]:
        listings.import_listing(
            listings.ListingInput(
                title=title,
                city="杭州",
                monthly_rent_cny=3100,
                min_lease_months=3,
                monthly_management_fee_cny=management,
                agency_fee_cny=0,
                deposit_cny=0,
            ),
            workspace_id=session.workspace_id,
        )
    compare = Decision(
        "compare_listings", {"listing_refs": ["第一套", "第二套"]}, "model"
    )
    plan(monkeypatch, [SEARCH], [compare], RESPOND)
    turn = run_turn(session, "筛选工作区并比较费用")
    for step in turn.trace.steps[:2]:
        unknown, known = (
            next(line for line in step.summary.splitlines() if title in line)
            for title in ("管理费缺失", "管理费已核对")
        )
        assert "管理费未提供（不可按 0 元或无管理费估算）" in unknown
        assert "未提供" not in known


@pytest.mark.parametrize("needs_minimal", [False, True], ids=["compact", "minimal"])
def test_followup_budget_retry_can_finish_reply_without_workspace_prompt(
    session, monkeypatch, needs_minimal
):
    prefix = []
    tool_pool = []
    preferences = "后台脱敏偏好" * 100
    if needs_minimal:
        workspaces.update_workspace(
            session.workspace_id,
            workspaces.WorkspaceUpdate(preferences_text=preferences),
        )

    def choose(_model, messages, tools, **_kwargs):
        if messages[-1]["content"] == SEARCH_TEXT:
            prefix.extend(messages)
            tool_pool.extend(tools)
            assert "结构化事实：" in messages[-2]["content"]
            assert (preferences in messages[-2]["content"]) is needs_minimal
            return [SEARCH]
        assert list(tools) == tool_pool
        if needs_minimal:
            assert messages[:-2] == [prefix[0], prefix[-1]]
        else:
            assert messages[:-2] == prefix
        assert "本轮工具调用及结果" in messages[-2]["content"]
        assert "fixture-399" not in messages[-2]["content"]
        return NativeReply("已完成本轮筛选。")

    def execute(decision, _text, context, *_args, **_kwargs):
        if decision.name == SEARCH.name:
            context.facts = Facts(
                candidates=[
                    Candidate(
                        id=f"fixture-{index}",
                        title="样例",
                        city="杭州",
                        monthly_rent_cny=2000,
                    )
                    for index in range(400)
                ]
            )
            summary = "筛选完成。" * (100 if needs_minimal else 1)
            return summary, Trace(tool=decision.name, arguments=decision.arguments)
        return decision.arguments["message"], Trace(
            tool=decision.name, arguments=decision.arguments
        )

    monkeypatch.setattr(
        service,
        "settings",
        lambda: AgentSettings(
            _env_file=None,
            mode="model",
            context_tokens=13800 if needs_minimal else 12300,
            output_tokens=650,
        ),
    )
    monkeypatch.setattr(Model, "choose_many", choose)
    monkeypatch.setattr(service, "execute", execute)

    turn = run_turn(session, SEARCH_TEXT)

    assert turn.reply == "已完成本轮筛选。"
    assert "followup_error" not in turn.trace.result
    assert len(session_view(session).facts.candidates) == 400


def test_parallel_search_uses_destination_and_facts_in_batch_order(
    session, monkeypatch
):
    search_text = f"{SEARCH_TEXT}月租上限3500元。"
    progress = []
    delta = []
    monkeypatch.setattr(
        ReadContext,
        "search_external",
        lambda *_args, **_kwargs: ExternalSearchResult(**EMPTY),
    )
    final = NativeReply("请查看筛选结果。")

    def choose(_model, messages, _tools, *, on_delta=None, **_kwargs):
        if messages[-1]["content"] == search_text:
            assert on_delta is not None
            state = json.loads(messages[-2]["content"].removeprefix("结构化事实："))
            assert state["workspace"]["destination_address"] == OLD_DESTINATION
            return [SEARCH, EXTERNAL_SEARCH]
        *_, observation = json.loads(messages[-2]["content"].split("\n", 1)[1])
        assert observation["state_changes"]["destination_address"] == NEW_DESTINATION
        assert observation["state_changes"]["max_monthly_rent_cny"] == 3500
        on_delta("请查看")
        return final

    monkeypatch.setattr(Model, "choose_many", choose)
    turn = run_turn(
        session, search_text, on_progress=progress.append, on_delta=delta.append
    )

    assert turn.reply == final.text
    assert delta == ["请查看"]
    assert turn.metrics.parallel_steps == 2
    assert [step.tool for step in turn.trace.steps] == [
        SEARCH.name,
        EXTERNAL_SEARCH.name,
    ]
    assert [event["stage"] for event in progress[:6]] == [
        "planning",
        "parallel_started",
        "tool_started",
        "tool_started",
        "tool_finished",
        "tool_finished",
    ]
    assert [event["tool"] for event in progress[4:6]] == [
        SEARCH.name,
        EXTERNAL_SEARCH.name,
    ]
    assert [event["parallel_group"] for event in progress[2:6]] == [1, 1, 1, 1]
    assert [(event["step"], event["parallel_index"]) for event in progress[2:6]] == [
        (1, 0),
        (1, 1),
        (1, 0),
        (1, 1),
    ]
    assert [
        step.result["effective_criteria"]["max_monthly_rent_cny"]
        for step in turn.trace.steps
    ] == [3500, 3500]
    assert workspace_state(session).destination_address == OLD_DESTINATION
    assert session_view(session).facts.max_monthly_rent_cny == 4000
    assert workspace_state(session).max_monthly_rent_cny == 4000


def test_parallel_search_shares_explicit_conditions_without_updating_workspace(
    session, monkeypatch
):
    workspace = workspaces.create_workspace(workspaces.WorkspaceCreate(name="短租需求"))
    session = store.create_workspace_session(workspace.id, None)
    destination = "上海普陀区新国脉大厦"
    stated_conditions = "城市上海，租三个月，预算2000以内，公司在上海普陀区新国脉大厦。"
    filters = []

    def search_external(_orchestrator, query):
        filters.append(query.listing_filters().model_dump())
        assert query.destination_address == destination
        return ExternalSearchResult(**EMPTY)

    monkeypatch.setattr(
        listing_sources.ListingSourceOrchestrator, "search", search_external
    )
    plan(
        monkeypatch,
        [
            Decision(
                "search_listings",
                {"scope": "workspace", "city": "上海", "max_monthly_rent_cny": 2000},
                "model",
            ),
            Decision(
                "search_listings", {"scope": "platform", "lease_months": 3}, "model"
            ),
        ],
        NativeReply("已按短租条件筛选。"),
    )

    turn = run_turn(session, stated_conditions)

    assert "workspace_synced" not in turn.trace.result
    assert filters == [
        {"city": "上海", "max_monthly_rent_cny": 2000, "lease_months": 3}
    ]
    assert workspace_state(session).model_dump(
        include={"city", "max_monthly_rent_cny", "lease_months", "destination_address"}
    ) == dict.fromkeys((*filters[0], "destination_address"))
    assert session_view(session).facts.model_dump(
        include=set(filters[0])
    ) == dict.fromkeys(filters[0])
    new_session = store.create_workspace_session(workspace.id, None)
    assert session_view(new_session).facts.model_dump(
        include=set(filters[0])
    ) == dict.fromkeys(filters[0])


def test_model_asking_for_other_conditions_does_not_save_workplace(
    session, monkeypatch
):
    plan(monkeypatch, NativeReply("请问租多久？"))
    turn = run_turn(session, f"公司在{NEW_DESTINATION}，帮我找房。")

    assert "workspace_synced" not in turn.trace.result
    assert workspace_state(session).destination_address == OLD_DESTINATION
    assert workspace_state(session).lease_months == 6


def test_query_does_not_sync_hypothetical_search_conditions(session, monkeypatch):
    plan(
        monkeypatch,
        [
            Decision(
                "search_listings",
                {
                    "scope": "workspace",
                    "city": "上海",
                    "max_monthly_rent_cny": 2000,
                    "lease_months": 3,
                },
                "model",
            )
        ],
        NativeReply("这是按假设查询的结果。"),
    )
    before = workspace_state(session)
    turn = run_turn(
        session, "假设在上海租三个月，预算2000以内，公司在上海站，能找到吗？"
    )
    fields = {"city", "max_monthly_rent_cny", "lease_months", "destination_address"}

    assert "workspace_synced" not in turn.trace.result
    assert workspace_state(session).model_dump(include=fields) == before.model_dump(
        include=fields
    )


@pytest.mark.parametrize(
    ("keyword", "clean_keyword", "near_district", "fallback"),
    [
        ("拱墅区  东站 附近", "拱墅区 东站", "拱墅", False),
        ("西湖区　黄龙体育中心 周围", "西湖区 黄龙体育中心", "江干", True),
    ],
)
def test_external_search_ranks_nearby_platform_listings_before_cheaper_distant_ones(
    session, monkeypatch, keyword, clean_keyword, near_district, fallback
):
    def listing(index, district, rent):
        return listings.Listing(
            id=f"platform-{index}",
            title=f"样例小区 {index}",
            city="杭州",
            district=district,
            monthly_rent_cny=rent,
            source_kind="external",
            source_name="样例平台",
            snapshot_date=date(2026, 1, 1),
        )

    requested = []
    records = [listing(i, "萧山", 1000) for i in range(6)]
    nearby = listing(6, near_district, 2400)

    def search_external(_orchestrator, query):
        requested.append(query.keyword)
        return ExternalSearchResult(
            **(EMPTY | {"pending_confirmation": [*records, nearby]})
        )

    class FixtureMap:
        async def resolve_map(self, items, destination):
            assert destination.address == NEW_DESTINATION
            return MapResolveResult(
                mode="amap",
                items=[
                    MapListingPoint(
                        **item.model_dump(),
                        straight_distance_meters=5000
                        if item.id == nearby.id
                        else 50000,
                        duration_seconds=1200 if item.id == nearby.id else 5400,
                        commute_status="estimated",
                        source="amap",
                    )
                    for item in items
                ],
            )

    monkeypatch.setattr(
        listing_sources.ListingSourceOrchestrator, "search", search_external
    )
    monkeypatch.setattr(service, "get_map_provider", FixtureMap)
    plan(
        monkeypatch,
        [
            Decision(
                "search_listings", {"scope": "platform", "keyword": keyword}, "model"
            )
        ],
        NativeReply("请查看平台房源。"),
    )

    turn = run_turn(session, SEARCH_TEXT)

    assert turn.trace.result["external_matches"][0]["id"] == nearby.id
    assert requested == [clean_keyword]
    assert len(turn.trace.result["external_matches"]) == 6
    assert turn.trace.result["map_context"]["items"][0]["id"] == nearby.id
    assert len(turn.trace.result["map_context"]["items"]) == 6
    assert session_view(session).facts.candidates[0].id == nearby.id
    assert turn.trace.result.get("keyword_fallback", False) is fallback
    assert ("同城预算内" in turn.trace.steps[0].summary) is fallback


def test_read_fanout_has_no_cursor_and_approval_proposal_locks_once(
    session, monkeypatch
):
    plan(monkeypatch, [SEARCH, EXTERNAL_SEARCH], [PREFERENCES], RESPOND)
    barrier = Barrier(2, timeout=5)
    caller_thread = get_ident()
    read_threads = set()
    events = []
    lock_turn_state = store.lock_turn_state
    init_write_context = WriteContext.__init__
    update_preferences = WriteContext.update_preferences

    def record_read(access):
        assert type(access) is ReadContext
        assert not hasattr(access, "cursor")
        assert access.workspace_id == session.workspace_id
        assert get_ident() != caller_thread
        read_threads.add(get_ident())
        barrier.wait()

    def search(access, _filters):
        record_read(access)
        return listings.ListingSearchResult(**EMPTY)

    def search_external(access, _filters, **_kwargs):
        record_read(access)
        return ExternalSearchResult(**EMPTY)

    def lock(*args, **kwargs):
        assert get_ident() == caller_thread
        assert len(read_threads) == 2
        events.append("lock")
        return lock_turn_state(*args, **kwargs)

    def init_write(access, cursor, workspace_id, **kwargs):
        assert events == ["lock"]
        events.append("write_context")
        init_write_context(access, cursor, workspace_id, **kwargs)

    def update(access, data):
        assert type(access) is WriteContext
        assert access.workspace_id == session.workspace_id
        events.append("update_preferences")
        return update_preferences(access, data)

    monkeypatch.setattr(ReadContext, "search", search)
    monkeypatch.setattr(ReadContext, "search_external", search_external)
    monkeypatch.setattr(store, "lock_turn_state", lock)
    monkeypatch.setattr(WriteContext, "__init__", init_write)
    monkeypatch.setattr(WriteContext, "update_preferences", update)

    turn = run_turn(session, f"{SEARCH_TEXT}请记住这个通勤地点和靠近地铁的偏好。")

    assert events == ["lock", "write_context"]
    assert turn.trace.tool == PREFERENCES.name
    assert turn.trace.status == "needs_input"
    assert "workspace_synced" not in turn.trace.result
    assert workspace_state(session).destination_address == OLD_DESTINATION


def test_next_turn_searches_candidates_after_approving_preferences(
    session, monkeypatch
):
    saved = listings.import_listing(
        listings.ListingInput(
            title="杭州样本开间", city="杭州", monthly_rent_cny=3200, min_lease_months=3
        ),
        workspace_id=session.workspace_id,
    )
    monkeypatch.setattr(service, "get_map_provider", DemoMap)
    plan(monkeypatch, [PREFERENCES], RESPOND)

    turn = run_turn(session, f"{SEARCH_TEXT}请记住这个通勤地点和靠近地铁的偏好。")

    assert [(step.tool, step.status) for step in turn.trace.steps] == [
        (PREFERENCES.name, "needs_input"),
    ]
    assert workspace_state(session).destination_address == OLD_DESTINATION

    assert approve_card(session, turn).status == "approved"
    assert workspace_state(session).destination_address == NEW_DESTINATION
    plan(monkeypatch, [SEARCH], RESPOND)
    search = run_turn(session, "按新偏好查工作区的候选房源。")
    assert search.trace.result["ids"] == [saved.id]


def test_cancellation_after_writing_rolls_back_turn_and_preferences(
    session, monkeypatch
):
    plan(monkeypatch, [PREFERENCES], RESPOND)
    proposal = run_turn(session, "请记住新通勤地点。")
    assert proposal.trace.status == "needs_input"
    use_demo_mode(monkeypatch)
    cancellation = TurnCancellation()
    update_preferences = WriteContext.update_preferences

    def cancel_after_write(access, data):
        updated = update_preferences(access, data)
        assert updated.destination_address == NEW_DESTINATION
        assert cancellation.request()
        return updated

    monkeypatch.setattr(WriteContext, "update_preferences", cancel_after_write)
    with pytest.raises(TurnCancelled):
        run_turn(session, "批准", cancel_event=cancellation)

    assert workspace_state(session).destination_address == OLD_DESTINATION
    view = session_view(session)
    assert view.turns == [proposal]
    assert view.pending_action is not None and view.pending_action.status == "pending"


def test_demo_chat_approval_rolls_back_savepoint_and_persists_blocked_turn(
    session, monkeypatch
):
    plan(monkeypatch, [PREFERENCES], RESPOND)
    proposal = run_turn(session, "通勤目的地有变。")
    action_id = proposal.trace.result["pending_action"]["id"]
    use_demo_mode(monkeypatch)
    execute_approved = approvals.execute_approved

    def fail_after_write(tool, arguments, facts, access):
        execute_approved(tool, arguments, facts, access)
        facts.max_monthly_rent_cny = 3000
        raise AgentError("approval_write_failed", "暂时无法完成待审批操作。")

    with monkeypatch.context() as patch:
        patch.setattr(approvals, "execute_approved", fail_after_write)
        blocked = run_turn(session, "批准。")

    saved = session_view(session)
    assert blocked.trace.status == "blocked"
    assert blocked.trace.result == {"code": "approval_write_failed"}
    assert saved.turns == [proposal, blocked]
    assert saved.pending_action is not None and saved.pending_action.id == action_id
    assert saved.facts.max_monthly_rent_cny == 4000
    assert workspace_state(session).destination_address == OLD_DESTINATION

    approved = run_turn(session, "批准。")
    assert approved.trace.result["pending_action"]["status"] == "approved"
    assert workspace_state(session).destination_address == NEW_DESTINATION
    assert run_turn(session, "批准。").trace.result == {"code": "no_pending_action"}


def test_demo_search_keeps_workplace_as_a_temporary_condition(session, monkeypatch):
    use_demo_mode(monkeypatch)
    turn = run_turn(session, SEARCH_TEXT)
    assert (
        turn.trace.result["effective_criteria"]["destination_address"]
        == NEW_DESTINATION
    )
    assert workspace_state(session).destination_address == OLD_DESTINATION
    temporary = session_view(session).facts.temporary_search
    assert temporary and temporary.destination_address == NEW_DESTINATION


def test_merge_trace_uses_last_business_step_and_deduplicates_lists():
    search = TraceStep(
        tool="search_listings",
        arguments={"scope": "platform"},
        result={"ids": ["a", "b"], "keyword": "查找", "map_context": {"point": 1}},
    )
    comparison = TraceStep(
        tool="compare_listings",
        arguments={"listing_refs": ["b"]},
        decision_source="model",
        result={
            "ids": ["b", "c", "d"],
            "items": [{"id": "b"}],
            "map_context": {"point": 2},
            "listing_id": "b",
        },
    )

    trace = _merge_trace([search, comparison])

    assert trace.tool == comparison.tool
    assert trace.arguments == comparison.arguments
    assert trace.status == comparison.status
    assert trace.decision_source == comparison.decision_source
    assert trace.result == {
        "ids": ["a", "b", "c", "d"],
        "items": [{"id": "b"}],
        "keyword": "查找",
        "map_context": {"point": 2},
        "listing_id": "b",
    }
    assert trace.steps == [search, comparison]


@pytest.mark.parametrize(
    ("text", "reply"),
    [
        ("刚才为什么这么推荐？", "请看前面的筛选依据。"),
        ("比较前两套，也查一下合同押金规定。", "请先提供要比较的房源。"),
    ],
)
def test_model_can_answer_from_context_or_ask_for_missing_information(
    session, monkeypatch, text, reply
):
    def choose(_model, _messages, tools, **_kwargs):
        assert {"compare_listings", "rental_knowledge"} <= tools.keys()
        return NativeReply(reply)

    monkeypatch.setattr(Model, "choose_many", choose)
    turn = run_turn(session, text)

    assert turn.trace.tool == "direct_reply"
    assert turn.trace.status == "ok"
    assert turn.trace.steps == []
    assert turn.reply == reply


def test_model_observes_approval_and_can_only_describe_it(session, monkeypatch):
    def choose(_model, messages, tools, **_kwargs):
        assert "update_workspace_preferences" in tools
        if not messages[-1]["content"].startswith("请根据工具结果继续处理上面的请求。"):
            return [PREFERENCES]
        assert "不要再调用任何工具" in messages[-1]["content"]
        assert "needs_input" in messages[-2]["content"]
        return NativeReply("请在下方确认通勤偏好。")

    monkeypatch.setattr(Model, "choose_many", choose)
    turn = run_turn(session, "通勤目的地可能要调整。")

    assert turn.reply == "请在下方确认通勤偏好。"
    assert turn.trace.status == "needs_input"
    assert turn.trace.result["pending_action"]["status"] == "pending"
    assert [step.tool for step in turn.trace.steps] == [
        "update_workspace_preferences",
    ]
    assert workspace_state(session).destination_address == OLD_DESTINATION


@pytest.mark.parametrize("retry", ["different", "repeated"])
def test_model_can_recover_a_blocked_tool_once_and_keep_earlier_results(
    session, monkeypatch, retry
):
    blocked = Decision("compare_listings", {"listing_refs": ["缺失房源"]}, "model")
    retry_decision = (
        Decision("compare_listings", {"listing_refs": ["另一套缺失房源"]}, "model")
        if retry == "different"
        else blocked
    )
    third = Decision("compare_listings", {"listing_refs": ["第三套缺失房源"]}, "model")
    choices = iter([[SEARCH], [blocked], [retry_decision], [third]])
    prompts = []

    def choose(_model, messages, _tools, **_kwargs):
        prompts.append(messages[-2]["content"])
        return next(choices)

    monkeypatch.setattr(Model, "choose_many", choose)
    turn = run_turn(session, "帮我找房再比较。")

    assert "listing_reference_unresolved" in prompts[2]
    assert len(turn.trace.steps) == (3 if retry == "different" else 2)
    assert turn.trace.steps[0].summary in turn.reply
    assert turn.trace.steps[-1].status == "blocked"

    plan(monkeypatch, [blocked], RESPOND)
    next_turn = run_turn(session, "再试一次比较。")
    assert [step.tool for step in next_turn.trace.steps] == [blocked.name]
    assert session_view(session).turns == [turn, next_turn]


def test_success_resets_consecutive_failures_for_the_same_tool(session, monkeypatch):
    title = "工作区开间"
    listings.import_listing(
        listings.ListingInput(
            title=title, city="杭州", monthly_rent_cny=3100, min_lease_months=3
        ),
        workspace_id=session.workspace_id,
    )

    def compare(*references):
        return Decision("compare_listings", {"listing_refs": list(references)}, "model")

    plan(
        monkeypatch,
        [SEARCH],
        [compare("缺失房源")],
        [compare(title)],
        [compare("另一套缺失房源")],
        [compare("第一套")],
        RESPOND,
    )

    turn = run_turn(session, "查一下候选房源，再比较它们的费用。")

    assert [
        step.status for step in turn.trace.steps if step.tool == "compare_listings"
    ] == [
        "blocked",
        "ok",
        "blocked",
        "ok",
    ]
    assert turn.reply == RESPOND.text


@pytest.mark.parametrize(
    ("text", "amount"),
    [
        ("帮我找杭州的房子，预算4500以内。", 4500),
        ("4500以下", 4500),
        ("预算4500", 4500),
        ("月租3500", 3500),
        ("4500以内", 4500),
    ],
)
def test_demo_search_accepts_budget_without_currency_unit(
    session, monkeypatch, text, amount
):
    monkeypatch.setattr(
        service, "settings", lambda: AgentSettings(_env_file=None, mode="demo")
    )

    turn = run_turn(session, text)

    assert turn.trace.tool == "search_listings"
    assert turn.trace.arguments["max_monthly_rent_cny"] == amount


@pytest.mark.parametrize(
    ("mode", "first_search", "text"),
    [
        ("demo", SEARCH, "先看工作区已有房源，不够再去平台找。"),
        ("model", SEARCH, "先看工作区已有房源，不够再去平台找。"),
        ("model", EXTERNAL_SEARCH, "先查工作区已保存的候选，没有合适的就到平台上搜。"),
    ],
)
def test_workspace_search_can_fall_back_to_platform_when_the_request_allows_it(
    session, monkeypatch, mode, first_search, text
):
    monkeypatch.setattr(
        service, "settings", lambda: AgentSettings(_env_file=None, mode=mode)
    )
    offer = _offer("workspace-fallback", 3000, 6, "余杭区")
    install_orchestrator(
        monkeypatch,
        ["guanyu"],
        fetch_page=lambda *_args: listing_sources.ProviderSnapshot([offer]),
    )
    decisions = enumerate([first_search, EXTERNAL_SEARCH, RESPOND])

    def choose(_model, messages, tools, **_kwargs):
        assert mode == "model"
        index, decision = next(decisions)
        if isinstance(decision, NativeReply):
            return decision
        assert decision.name in tools
        if index == 1:
            assert "no_city_matches" in messages[-2]["content"]
        return [decision]

    monkeypatch.setattr(Model, "choose_many", choose)
    turn = run_turn(session, text)
    expected = ["search_listings"]
    assert turn.trace.steps[0].arguments["scope"] == "workspace"
    if mode == "model":
        expected += ["search_listings"]
        assert turn.trace.steps[1].arguments["scope"] == "platform"
        assert [item.reference for item in session_view(session).facts.candidates] == [
            "workspace-fallback"
        ]
    assert [step.tool for step in turn.trace.steps] == expected


@pytest.mark.parametrize(
    "text",
    [
        "先查工作区已保存的候选，不要再去平台找。",
        "只看工作区已有房源，平台房源暂时不考虑。",
        "继续查工作区已有房源，不用去平台搜。",
    ],
)
def test_workspace_search_does_not_follow_an_unrequested_platform_plan(
    session, monkeypatch, text
):
    plan(monkeypatch, [EXTERNAL_SEARCH], RESPOND)
    turn = run_turn(session, text)
    assert [s.arguments["scope"] for s in turn.trace.steps] == ["workspace"]
    assert session_view(session).facts.search_scopes == ["workspace"]


@pytest.mark.parametrize("context_tokens", [32_000, 12_800])
def test_workspace_candidate_title_index_fits_context_budget(
    session, monkeypatch, context_tokens
):
    titles = {f"房源{number}·" + "长标题" * 20 for number in range(22)}
    for title in sorted(titles):
        listings.import_listing(
            listings.ListingInput(title=title, city="杭州", monthly_rent_cny=3000),
            workspace_id=session.workspace_id,
        )
    monkeypatch.setattr(
        service,
        "settings",
        lambda: AgentSettings(
            _env_file=None, mode="model", context_tokens=context_tokens
        ),
    )

    def choose(_model, messages, _tools, **_kwargs):
        state = json.loads(messages[-2]["content"].removeprefix("结构化事实："))
        workspace = state["workspace"]
        index = workspace["saved_listing_titles"]
        assert workspace["saved_listing_count"] == 22
        assert set(index) <= {title[:64] for title in titles}
        if context_tokens == 32_000:
            assert len(index) == 20
        else:
            assert 0 < len(index) < 20
        return RESPOND

    monkeypatch.setattr(Model, "choose_many", choose)
    turn = run_turn(session, "接下来要考虑哪些因素？")

    assert (
        turn.metrics.estimated_input_tokens + turn.metrics.output_reserved
        <= context_tokens
    )
    assert session_view(session).turns == [turn]


@pytest.mark.parametrize("external_matches", [False, True])
def test_parallel_search_retains_workspace_results_and_prioritizes_platform(
    session, monkeypatch, external_matches
):
    local = listings.import_listing(
        listings.ListingInput(
            title="工作区开间", city="杭州", monthly_rent_cny=3100, min_lease_months=3
        ),
        workspace_id=session.workspace_id,
    )
    platform = listings.Listing(
        id="parallel-platform",
        title="平台开间",
        city="杭州",
        monthly_rent_cny=2800,
        min_lease_months=3,
        source_kind="external",
        source_name="离线平台",
        snapshot_date=date(2026, 6, 1),
    )
    monkeypatch.setattr(
        listing_sources.ListingSourceOrchestrator,
        "search",
        lambda *_args, **_kwargs: ExternalSearchResult(
            matches=[platform] if external_matches else [],
            pending_confirmation=[],
            empty_reason=None if external_matches else "no_city_matches",
        ),
    )
    plan(monkeypatch, [SEARCH, EXTERNAL_SEARCH], RESPOND)

    run_turn(session, SEARCH_TEXT)

    expected = [platform.id, local.id] if external_matches else [local.id]
    assert [record.id for record in session_view(session).facts.candidates] == expected


def test_session_candidate_merge_keeps_twelve_across_searches(session, monkeypatch):
    for number in range(6):
        listings.import_listing(
            listings.ListingInput(
                title=f"工作区房源{number}",
                city="杭州",
                monthly_rent_cny=3000 + number,
                min_lease_months=3,
            ),
            workspace_id=session.workspace_id,
        )

    def fetch(keyword, _page):
        return listing_sources.ProviderSnapshot(
            [_offer(f"{keyword}-{number}", 3000 + number, 6) for number in range(6)]
        )

    def lookup(keyword):
        return Decision(
            "search_listings",
            {"scope": "platform", "keyword": keyword, "skip_district_priority": True},
            "model",
        )

    install_orchestrator(monkeypatch, ["guanyu"], fetch_page=fetch)
    plan(monkeypatch, [SEARCH, lookup("上城区")], [lookup("滨江区")], RESPOND)

    turn = run_turn(session, "查一下工作区和平台房源，两个片区都看看。")

    local, first_platform, _ = turn.trace.steps
    assert all(len(step.result["ids"]) == 6 for step in turn.trace.steps[:3])
    assert len(set(turn.trace.result["ids"])) == 18
    expected = first_platform.result["ids"] + local.result["ids"]
    assert [item.id for item in session_view(session).facts.candidates] == expected

    imported = Decision(
        "import_listing",
        {"title": "新增开间", "city": "杭州", "monthly_rent_cny": 3000},
        "model",
    )
    plan(monkeypatch, [imported], RESPOND)
    action = run_turn(session, "还有一套杭州开间，月租3000。").trace.result[
        "pending_action"
    ]
    assert [item.id for item in session_view(session).facts.candidates] == expected

    approved = service.resolve_workspace_action(
        session.workspace_id, session.id, action["id"], approve=True
    )
    assert approved.result is not None
    assert [item.id for item in session_view(session).facts.candidates] == [
        approved.result["listing_id"],
        *expected[:11],
    ]


def test_history_prompt_uses_preview_and_db_keeps_full_trace(session, monkeypatch):
    def choose(_model, messages, _tools, **_kwargs):
        if messages[-1]["content"] == SEARCH_TEXT:
            return [EXTERNAL_SEARCH]
        if messages[-1]["content"] == "请根据工具结果继续处理上面的请求。":
            return RESPOND
        history = next(
            message for message in messages if message["role"] == "assistant"
        )
        trace = json.loads(history["content"].split("\n", 1)[1])
        assert trace["tool"] == EXTERNAL_SEARCH.name
        assert trace["status"] == "ok" and trace["scope"] == "platform"
        assert "raw-map-marker" not in history["content"]
        assert "raw-source-marker" not in history["content"]
        return RESPOND

    execute = service.execute

    def with_full_result(decision, *args, **kwargs):
        reply, trace = execute(decision, *args, **kwargs)
        if decision.arguments.get("scope") == "platform":
            trace.result["map_context"] = {"details": "raw-map-marker"}
            trace.result["external_matches"] = [
                {"id": "platform-1", "raw": "raw-source-marker"}
            ]
        return reply, trace

    monkeypatch.setattr(service, "execute", with_full_result)
    monkeypatch.setattr(
        listing_sources.ListingSourceOrchestrator,
        "search",
        lambda *_args, **_kwargs: ExternalSearchResult(**EMPTY),
    )
    monkeypatch.setattr(Model, "choose_many", choose)
    run_turn(session, SEARCH_TEXT)
    run_turn(session, "刚才筛选的结果如何？")

    first = session_view(session).turns[0]
    assert first.trace.result["map_context"] == {"details": "raw-map-marker"}
    assert (
        first.trace.steps[0].result["external_matches"][0]["raw"] == "raw-source-marker"
    )


@pytest.mark.parametrize(
    "text",
    [
        "中介原文：房源：湖滨小屋，杭州，月租3000。请识别并提示风险，别保存。",
        "请评估风险。中介原文：房源：湖滨小屋，杭州，月租3000，建议保存聊天记录。",
        "中介原文：“房源：湖滨小屋，杭州，月租3000。”请评估风险，别保存。",
        "中介原文：杭州湖滨小屋，月租3000。",
    ],
)
def test_demo_reviews_broker_text_without_an_approval(session, monkeypatch, text):
    use_demo_mode(monkeypatch)
    turn = run_turn(session, text)

    assert turn.trace.tool == "direct_reply" and not turn.trace.steps
    assert all(term in turn.reply for term in ("杭州", "3000", "最短租期", "押金"))
    assert "pending_action" not in turn.trace.result
    assert not listings.list_listings(workspace_id=session.workspace_id)


def test_demo_explicitly_imports_broker_text_only_after_approval(session, monkeypatch):
    use_demo_mode(monkeypatch)
    proposed = run_turn(
        session,
        "请补录。中介原文：“房源：湖滨小屋，杭州，月租3000，押金交3个月。不要保存聊天记录。”",
    )

    assert proposed.trace.tool == "import_listing"
    assert proposed.trace.result["pending_action"]["status"] == "pending"
    assert not listings.list_listings(workspace_id=session.workspace_id)

    approved = run_turn(session, "批准")
    assert approved.trace.result["pending_action"]["status"] == "approved"
    [saved] = listings.list_listings(workspace_id=session.workspace_id)
    assert (saved.title, saved.monthly_rent_cny, saved.min_lease_months) == (
        "湖滨小屋",
        3000,
        None,
    )


def test_demo_review_does_not_use_a_deposit_as_monthly_rent(session, monkeypatch):
    use_demo_mode(monkeypatch)
    turn = run_turn(
        session, "中介原文：房源：湖滨小屋，杭州，押金1000元。请识别并提示风险。"
    )

    assert "待补充：月租" in turn.reply
    assert "1000" not in turn.reply


def test_fused_platform_search_does_not_block_parallel_workspace_search(
    session, monkeypatch
):
    saved = listings.import_listing(
        listings.ListingInput(
            title="工作区开间", city="杭州", monthly_rent_cny=3100, min_lease_months=3
        ),
        workspace_id=session.workspace_id,
    )

    def search(*_args, **_kwargs):
        raise listing_sources.ListingSourceError(
            "source_rate_limited", "平台限流。", 429
        )

    monkeypatch.setattr(listing_sources.ListingSourceOrchestrator, "search", search)
    platform = Decision("search_listings", {"scope": "platform", "keyword": "西兴"})
    workspace = Decision("search_listings", {"scope": "workspace"})
    plan(
        monkeypatch,
        [platform],
        [platform._replace(arguments=platform.arguments | {"keyword": "滨江"})],
        [
            platform._replace(arguments=platform.arguments | {"keyword": "黄龙"}),
            workspace,
        ],
        RESPOND,
    )

    turn = run_turn(session, "查一下平台房源和工作区候选房源。")

    assert [
        (step.arguments.get("scope"), step.status) for step in turn.trace.steps
    ] == [
        ("platform", "blocked"),
        ("platform", "blocked"),
        ("workspace", "ok"),
    ]
    assert turn.trace.result["ids"] == [saved.id]


@pytest.mark.parametrize("include_duplicate", [False, True])
def test_failed_tool_cannot_retry_twice_in_parallel(
    session, monkeypatch, include_duplicate
):
    attempts = []

    def search(_orchestrator, query):
        attempts.append(query.keyword)
        raise listing_sources.ListingSourceError(
            "source_rate_limited", "平台限流。", 429
        )

    def lookup(keyword):
        return Decision(
            "search_listings", {"scope": "platform", "keyword": keyword}, "model"
        )

    monkeypatch.setattr(listing_sources.ListingSourceOrchestrator, "search", search)
    plan(
        monkeypatch,
        [lookup("西兴")],
        ([lookup("西兴")] if include_duplicate else [])
        + [lookup("滨江"), lookup("黄龙")],
        RESPOND,
    )

    run_turn(session, "帮我查平台房源。")

    assert attempts == ["西兴", "滨江"]


def test_model_can_compare_an_imported_listing_after_approval(session, monkeypatch):
    imported = Decision(
        "import_listing",
        {"title": "西兴新开间", "city": "杭州", "monthly_rent_cny": 3100},
        "model",
    )
    compare = Decision("compare_listings", {"listing_refs": ["第一套"]}, "model")
    plan(monkeypatch, [imported], RESPOND, [compare], RESPOND)

    proposal = run_turn(session, "补录杭州西兴新开间，月租3100，再比一下费用。")
    assert [(step.tool, step.status) for step in proposal.trace.steps] == [
        (imported.name, "needs_input"),
    ]
    assert approve_card(session, proposal).status == "approved"
    turn = run_turn(session, "比一下这套的费用。")

    assert [(step.tool, step.status) for step in turn.trace.steps] == [
        (compare.name, "ok")
    ]
    assert turn.trace.result["items"][0]["listing"]["title"] == "西兴新开间"
    assert turn.trace.result["items"][0]["costs"]["monthly_known_total_cny"] == 3100


def test_search_model_observation_separates_missing_commute_from_estimates(
    session, monkeypatch
):
    for title, address in [("临河开间", "西兴地铁站"), ("花园一居", None)]:
        listings.import_listing(
            listings.ListingInput(
                title=title,
                city="杭州",
                monthly_rent_cny=3200,
                min_lease_months=3,
                address=address,
            ),
            workspace_id=session.workspace_id,
        )
    monkeypatch.setattr(service, "get_map_provider", DemoMap)
    prompts = []

    def choose(_model, messages, *args, **kwargs):
        prompts.append([m["content"] for m in messages])
        return [SEARCH] if len(prompts) == 1 else RESPOND

    monkeypatch.setattr(Model, "choose_many", choose)
    turn = run_turn(session, "查工作区房源，公司在杭州东站，比较通勤和隔音。")
    points = {
        p["title"]: p["duration_seconds"]
        for p in turn.trace.result["map_context"]["items"]
    }
    assert points["临河开间"] and points["花园一居"] is None
    summary = turn.trace.steps[0].summary
    assert "演示估算公交" in next(
        line for line in summary.splitlines() if "临河开间" in line
    )
    assert "公交时长未知" in next(
        line for line in summary.splitlines() if "花园一居" in line
    )
    assert "公交时长未知" in prompts[-1][-2]
    assert "隔音" in prompts[-1][0] and "户型" in prompts[-1][0]
