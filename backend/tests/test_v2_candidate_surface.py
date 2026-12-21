from datetime import timedelta
from threading import Event
from time import monotonic, sleep

from fastapi.testclient import TestClient

from app.agent_core import ToolExecutionContext, ToolRegistry
from app.db import use_database_settings
from app.llm import ToolCallBlock, ToolResultBlock
from app.rental import listings, workspaces
from app.rental.candidate_facts import CandidateFactsService, VerificationFact
from app.rental_agent.candidate_tools import register_candidate_compare_tool
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.db_init import initialize_v2_database
from app.rental_agent.search import register_search_tools
from app.rental_agent.viewing_writes import register_viewing_tools
from app.v2_main import create_v2_app
from tests.support.scripted_model import ScriptedModelProvider, ScriptedStep
from tests.test_v2_candidate_facts import offer


def test_page_and_tool_share_facts_without_model_and_isolate_workspace(tmp_path):
    import json

    config = V2DatabaseSettings(
        _env_file=None, sqlite_path=str(tmp_path / "surface.db")
    )
    initialize_v2_database(config)
    db = config.to_database_settings()
    with use_database_settings(db, reject_v1=True):
        workspaces.update_workspace(
            "default",
            workspaces.WorkspaceUpdate(
                city="杭州",
                max_monthly_rent_cny=3600,
                lease_months=6,
            ),
        )
        other = workspaces.create_workspace(
            workspaces.WorkspaceCreate(name="另一个工作区")
        )
        saved = listings.save_external_listing(offer(1))
        private = listings.import_listing(
            listings.ListingInput(
                title="私有",
                city="杭州",
                monthly_rent_cny=1000,
            ),
            workspace_id=other.id,
        )
    calls = []

    def fetch(item):
        calls.append(item.id)
        fresh = item.model_copy(deep=True)
        fresh.monthly_rent_cny = 3800
        fresh.external_source.rent_from_cny = 3800
        fresh.external_source.rent_to_cny = 3800
        fresh.external_source.queried_at += timedelta(days=1)
        fresh.external_source.snapshot_fallback = False
        return VerificationFact(status="verified", listing=fresh)

    service = CandidateFactsService(db, fetch)
    app = create_v2_app(
        db_settings=config, model_provider=None, candidate_service=service
    )
    with TestClient(app) as client:
        path = "/api/workspaces/default/candidates"
        local = client.get(path)
        assert local.status_code == 200 and local.headers["cache-control"] == "no-store"
        assert local.json()["items"][0]["listing"]["monthly_rent_cny"] == 3500
        assert calls == []
        assert client.post(path + "/refresh", json={"force": True}).status_code == 200
        assert client.get(f"/api/workspaces/{other.id}/candidates").json()["total"] == 1
        assert (
            client.post(path + "/refresh", json={"ids": [private.id]}).status_code
            == 404
        )
        assert client.get(path).json()["items"][0]["classification"] == "excluded"
    registry = ToolRegistry()
    register_candidate_compare_tool(registry, service)
    tool = registry.get("compare_listings")
    assert tool is not None
    ctx = ToolExecutionContext(
        scope_id="default",
        session_id="s",
        task_id="t",
        history_generation=0,
        tool_call_id="c",
        call_index=0,
        step_number=1,
        cancel_event=Event(),
        report_progress=lambda *_: None,
    )
    result = tool.invoke({"listing_ids": [saved.id]}, ctx)
    model = json.loads(result.model_content)
    assert model["items"][0]["monthly_rent_cny"] == 3800
    assert model["items"][0]["classification"] == "excluded"
    assert private.id not in result.model_content
    assert len(calls) == 1


def test_full_workspace_facts_reach_the_offline_model(tmp_path):
    import json

    config = V2DatabaseSettings(_env_file=None, sqlite_path=str(tmp_path / "model.db"))
    initialize_v2_database(config)
    db = config.to_database_settings()
    with use_database_settings(db, reject_v1=True):
        workspaces.update_workspace(
            "default",
            workspaces.WorkspaceUpdate(
                city="杭州",
                max_monthly_rent_cny=3600,
                lease_months=6,
                destination_address="示例园区",
            ),
        )
        for n in range(30):
            listings.save_external_listing(
                offer(
                    n,
                    3200 if n == 0 else 3000 if n == 1 else 3500,
                    None if n == 1 else 6,
                )
            )

    def fetch(record):
        fresh = record.model_copy(deep=True)
        fresh.external_source.queried_at += timedelta(days=1)
        fresh.external_source.snapshot_fallback = False
        return VerificationFact(status="verified", listing=fresh)

    provider = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(
                        id="cmp",
                        name="compare_listings",
                        arguments={"page_size": 5, "page": 2},
                    ),
                ),
                stop_reason="tool_use",
            ),
            ScriptedStep(chunks=("已核对",)),
        ]
    )
    service = CandidateFactsService(db, fetch)
    app = create_v2_app(
        db_settings=config, model_provider=provider, candidate_service=service
    )
    with TestClient(app) as client:
        page = client.post(
            "/api/workspaces/default/candidates/compare",
            json={"page": 2, "page_size": 5},
        ).json()
        session = client.post("/api/workspaces/default/sessions", json={}).json()
        path = f"/api/workspaces/default/sessions/{session['id']}"
        snap = client.get(path).json()
        sent = client.post(
            path + "/messages",
            json={
                "client_request_id": "compare_1",
                "history_generation": snap["history_generation"],
                "text": "比较全部候选",
            },
        )
        assert sent.status_code == 202, sent.text
        deadline = monotonic() + 15
        while monotonic() < deadline:
            snap = client.get(path).json()
            if not snap["active_task"]:
                break
            sleep(0.02)
        assert not snap["active_task"] and len(provider.requests) == 2
    blocks = [
        b
        for m in provider.requests[-1].messages
        for b in m.content
        if isinstance(b, ToolResultBlock) and b.name == "compare_listings"
    ]
    assert len(blocks) == 1
    result = json.loads(blocks[0].content)
    assert result["total"] == page["total"] == 30
    assert (
        result["stats_scope"] == "full_workspace" and result["display_scope"] == "page"
    )
    assert (
        result["cheapest_qualified"]["id"]
        == page["cheapest_qualified"]["listing"]["id"]
    )
    assert result["cheapest_qualified"]["monthly_rent_cny"] == 3200
    assert result["cheapest_pending"]["monthly_rent_cny"] == 3000
    assert result["cheapest_qualified"]["known_costs"]["unknown_fields"] == [
        "monthly_management_fee_cny",
        "agency_fee_cny",
        "deposit_cny",
    ]
    assert result["cheapest_qualified"]["commute"]["status"] == "missing_origin"


def test_v2_external_save_entry_resets_verification_for_new_snapshot(
    tmp_path, monkeypatch
):
    config = V2DatabaseSettings(
        _env_file=None, sqlite_path=str(tmp_path / "external-save.db")
    )
    initialize_v2_database(config)
    db = config.to_database_settings()
    with use_database_settings(db, reject_v1=True):
        workspaces.update_workspace(
            "default",
            workspaces.WorkspaceUpdate(
                city="杭州",
                max_monthly_rent_cny=3600,
                lease_months=6,
            ),
        )
        saved = listings.save_external_listing(offer(2))

    def fetch(record):
        fresh = record.model_copy(deep=True)
        fresh.external_source.queried_at += timedelta(days=1)
        fresh.external_source.snapshot_fallback = False
        return VerificationFact(
            status="verified",
            listing=fresh,
            observed_at=fresh.external_source.queried_at,
        )

    service = CandidateFactsService(db, fetch)
    assert (
        service.refresh("default", [saved.id], force=True).items[0].verification.status
        == "verified"
    )

    newer = offer(2, rent=3300)
    assert newer.external_source is not None
    newer.external_source.queried_at += timedelta(days=2)
    newer.external_source.snapshot_fallback = False
    monkeypatch.setattr(
        "app.api.listings.listing_sources.resolve_external", lambda _: newer
    )
    app = create_v2_app(
        db_settings=config, model_provider=None, candidate_service=service
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/listings/external/save",
            json={
                "city": "杭州",
                "max_monthly_rent_cny": 3600,
                "lease_months": 6,
                "reference": "ref2",
                "provider": "fang",
            },
        )
    assert response.status_code == 201, response.text
    item = service.local("default").items[0]
    assert item.verification.status == "snapshot"
    assert item.verification.checked_at is None
    assert item.listing.monthly_rent_cny == 3300


def _invoke_compare_tool(service, args=None):
    registry = ToolRegistry()
    register_candidate_compare_tool(registry, service)
    tool = registry.get("compare_listings")
    assert tool is not None
    context = ToolExecutionContext(
        scope_id="default",
        session_id="comparison-session",
        task_id="comparison-task",
        history_generation=0,
        tool_call_id="comparison-call",
        call_index=0,
        step_number=1,
        cancel_event=Event(),
        report_progress=lambda *_: None,
    )
    return tool.invoke(args or {}, context)


def test_candidate_read_tool_descriptions_explain_scope_and_added_facts(tmp_path):
    config = V2DatabaseSettings(
        _env_file=None, sqlite_path=str(tmp_path / "tool-descriptions.db")
    )
    initialize_v2_database(config)
    db = config.to_database_settings()
    registry = ToolRegistry()
    register_search_tools(registry, db_settings=db)
    register_viewing_tools(registry, db_settings=db)
    register_candidate_compare_tool(
        registry,
        CandidateFactsService(db, lambda _: VerificationFact(status="not_found")),
    )

    search = registry.get("search_listings")
    viewings = registry.get("list_viewings")
    compare = registry.get("compare_listings")
    assert search is not None and viewings is not None and compare is not None
    assert "providers" in search.description
    assert "skip_district_priority" in search.description
    assert "两者独立" in search.description
    assert "全城策略" in search.description
    assert "district" in search.description
    assert "平台本次返回项" in search.description
    assert "来源说明" in viewings.description and "记录时间" in viewings.description
    assert "普通搜索" in viewings.description and "非实时核验" in viewings.description
    assert "workspace" in compare.description and "全部候选" in compare.description
    assert (
        "listing_ids" in compare.description and "snapshot_ids" in compare.description
    )
    assert "重复传入" in compare.description and "费用" in compare.description
    assert "通勤" in compare.description
    assert "items_index" in compare.description


def test_compare_model_content_references_only_unique_same_page_cheapest_items(
    tmp_path,
):
    import json

    config = V2DatabaseSettings(
        _env_file=None, sqlite_path=str(tmp_path / "compare-projection.db")
    )
    initialize_v2_database(config)
    db = config.to_database_settings()
    with use_database_settings(db, reject_v1=True):
        workspaces.update_workspace(
            "default",
            workspaces.WorkspaceUpdate(
                city="杭州", max_monthly_rent_cny=3600, lease_months=6
            ),
        )
        for item in (
            offer(31, 3200),
            offer(32, 3200),  # A tie remains a valid exact item reference.
            offer(33, 2800, None),
        ):
            listings.save_external_listing(item)

    service = CandidateFactsService(db, lambda _: VerificationFact(status="not_found"))
    result = _invoke_compare_tool(service, {"page_size": 10})
    model_payload = json.loads(result.model_content)
    page_items = model_payload["items"]
    for key in ("cheapest_qualified", "cheapest_pending"):
        entry = model_payload[key]
        assert set(entry) == {"id", "monthly_rent_cny", "items_index"}
        pointed_item = page_items[entry["items_index"]]
        assert pointed_item["id"] == entry["id"]
        assert pointed_item == result.details[key]

    qualified_ties = [
        item
        for item in page_items
        if item["classification"] == "qualified" and item["monthly_rent_cny"] == 3200
    ]
    assert len(qualified_ties) == 2
    assert model_payload["cheapest_qualified"]["id"] in {
        item["id"] for item in qualified_ties
    }
    assert "known_costs" in result.details["cheapest_qualified"]
    assert "commute" in result.details["cheapest_qualified"]
    assert "items_index" not in result.details["cheapest_qualified"]


def test_compare_keeps_full_cheapest_item_when_page_id_is_ambiguous_or_missing(
    tmp_path, monkeypatch
):
    import json

    config = V2DatabaseSettings(
        _env_file=None, sqlite_path=str(tmp_path / "compare-ambiguous.db")
    )
    initialize_v2_database(config)
    db = config.to_database_settings()
    with use_database_settings(db, reject_v1=True):
        workspaces.update_workspace(
            "default",
            workspaces.WorkspaceUpdate(
                city="杭州", max_monthly_rent_cny=3600, lease_months=6
            ),
        )
        for item in (offer(41, 3200), offer(42, 3500)):
            listings.save_external_listing(item)

    service = CandidateFactsService(db, lambda _: VerificationFact(status="not_found"))
    original_page = service.compare("default", refresh=False, page_size=10)
    cheapest = original_page.cheapest_qualified
    assert cheapest is not None

    ambiguous_page = original_page.model_copy(
        update={"items": [cheapest, cheapest], "cheapest_qualified": cheapest}
    )
    monkeypatch.setattr(service, "compare", lambda *_args, **_kwargs: ambiguous_page)
    ambiguous_result = _invoke_compare_tool(service)
    ambiguous_payload = json.loads(ambiguous_result.model_content)
    assert "items_index" not in ambiguous_payload["cheapest_qualified"]
    assert (
        ambiguous_payload["cheapest_qualified"]
        == ambiguous_result.details["cheapest_qualified"]
    )

    mismatched_item = cheapest.model_copy(update={"reasons": ["different full item"]})
    mismatched_page = original_page.model_copy(
        update={"items": [mismatched_item], "cheapest_qualified": cheapest}
    )
    monkeypatch.setattr(service, "compare", lambda *_args, **_kwargs: mismatched_page)
    mismatched_result = _invoke_compare_tool(service)
    mismatched_payload = json.loads(mismatched_result.model_content)
    assert "items_index" not in mismatched_payload["cheapest_qualified"]
    assert (
        mismatched_payload["cheapest_qualified"]
        == mismatched_result.details["cheapest_qualified"]
    )

    other_item = next(
        item for item in original_page.items if item.listing.id != cheapest.listing.id
    )
    paged_result = original_page.model_copy(
        update={
            "items": [other_item],
            "page": 2,
            "display_scope": "page",
            "cheapest_qualified": cheapest,
        }
    )
    monkeypatch.setattr(service, "compare", lambda *_args, **_kwargs: paged_result)
    out_of_page_result = _invoke_compare_tool(service)
    out_of_page_payload = json.loads(out_of_page_result.model_content)
    assert "items_index" not in out_of_page_payload["cheapest_qualified"]
    assert (
        out_of_page_payload["cheapest_qualified"]
        == out_of_page_result.details["cheapest_qualified"]
    )


def test_compare_model_projection_exposes_compact_fact_basis_without_expanding_details(
    tmp_path,
):
    import json
    from datetime import UTC, datetime

    from app.rental.commute import Commute, MapListingInput, MapResolveResult, Place

    class _PartialMapProvider:
        async def transit(
            self, origins: set[Place], destination: Place
        ) -> dict[Place, Commute]:
            del destination
            return {
                origin: (
                    Commute(
                        status="estimated",
                        source="demo",
                        duration_seconds=1200,
                    )
                    if "星湖街" in origin.address
                    else Commute(status="route_not_found")
                )
                for origin in origins
            }

        async def resolve_map(
            self, items: list[MapListingInput], destination: Place | None
        ) -> MapResolveResult:
            del items, destination
            return MapResolveResult(mode="demo")

    config = V2DatabaseSettings(
        _env_file=None, sqlite_path=str(tmp_path / "compare-fact-basis.db")
    )
    initialize_v2_database(config)
    db = config.to_database_settings()
    with use_database_settings(db, reject_v1=True):
        workspaces.update_workspace(
            "default",
            workspaces.WorkspaceUpdate(
                city="杭州",
                max_monthly_rent_cny=4000,
                lease_months=6,
                destination_address="示例园区",
            ),
        )
        q_measured = offer(51, 3200, 6).model_copy(
            update={"address": "西湖区星湖街18号"}
        )
        q_unmeasured = offer(52, 3400, 6).model_copy(
            update={"address": "西湖区无路线路99号"}
        )
        pending_item = offer(53, 2900, None).model_copy(
            update={"address": "西湖区星湖街20号"}
        )
        saved_measured = listings.save_external_listing(q_measured)
        saved_unmeasured = listings.save_external_listing(q_unmeasured)
        saved_pending = listings.save_external_listing(pending_item)

    service = CandidateFactsService(
        db,
        lambda _: VerificationFact(status="not_found"),
        map_provider=_PartialMapProvider(),
    )

    # 1. Full workspace compare: measured vs unmeasured qualified items, incomplete separation, no UI expansion.
    full_res = _invoke_compare_tool(service, {"page_size": 10})
    assert "comparison_facts" not in full_res.details
    full_model = json.loads(full_res.model_content)
    facts = full_model["comparison_facts"]
    assert facts["source_scope"] == "workspace"
    assert facts["candidates_already_in_workspace"] is True
    assert facts["page_scope"] == "all_selected"
    assert facts["qualified_total"] == 2
    assert facts["incomplete_total"] == 1
    assert facts["page_qualified_commute_measured_ids"] == [saved_measured.id]
    assert facts["page_qualified_commute_unmeasured_ids"] == [saved_unmeasured.id]
    assert facts["page_incomplete_ids"] == [saved_pending.id]
    assert "shortest_commute" not in facts
    assert any("已测算且可比" in line for line in facts["limits"])
    assert any("待补全" in line and "不承诺可租" in line for line in facts["limits"])
    assert any("繁华" in line for line in facts["limits"])
    assert any("重复建议保存" in line for line in facts["limits"])

    # 2. Paged compare: explicitly flags current_page_only so model does not extrapolate to full set.
    paged_res = _invoke_compare_tool(service, {"page": 1, "page_size": 1})
    assert "comparison_facts" not in paged_res.details
    paged_facts = json.loads(paged_res.model_content)["comparison_facts"]
    assert paged_facts["page_scope"] == "current_page_only"
    assert any("分页子集" in line for line in paged_facts["limits"])

    # 3. Platform snapshot compare: identifies which snapshot_id is already saved in workspace.
    unsaved_platform = offer(54, 3100, 6).model_copy(
        update={"address": "西湖区星湖街88号"}
    )
    assert q_measured.external_source is not None
    snap_saved = q_measured.model_copy(
        update={
            "external_source": q_measured.external_source.model_copy(
                update={"queried_at": datetime(2026, 12, 16, 6, 0, tzinfo=UTC)}
            )
        }
    ).model_dump(mode="json")
    snap_unsaved = unsaved_platform.model_dump(mode="json")
    sid_saved = listings.compute_snapshot_id("default", snap_saved)
    sid_unsaved = listings.compute_snapshot_id("default", snap_unsaved)

    from app.db import connect

    with (
        use_database_settings(db, reject_v1=True),
        connect() as conn,
        conn.cursor() as cur,
    ):
        cur.execute(
            "INSERT INTO sessions (id, scope_id, title, created_at, updated_at) "
            "VALUES ('comparison-session', 'default', '比较', '2026-12-16 06:00:00', '2026-12-16 06:00:00')"
        )
        cur.execute(
            """INSERT INTO messages (session_id, role, kind, content_json, structured_json, created_at)
            VALUES ('comparison-session', 'tool_result', 'tool_result', '[]', %s, '2026-12-16 06:00:00')""",
            (
                json.dumps(
                    {
                        "scope": "platform",
                        "workspace_id": "default",
                        "platform_snapshots_by_id": {
                            sid_saved: snap_saved,
                            sid_unsaved: snap_unsaved,
                        },
                    }
                ),
            ),
        )
        conn.commit()

    pf_res = _invoke_compare_tool(
        service,
        {"scope": "platform", "snapshot_ids": [sid_saved, sid_unsaved]},
    )
    assert "comparison_facts" not in pf_res.details
    pf_facts = json.loads(pf_res.model_content)["comparison_facts"]
    assert pf_facts["source_scope"] == "platform"
    assert pf_facts["candidates_already_in_workspace"] is False
    assert pf_facts["already_in_workspace_ids"] == [sid_saved]
    assert any("重复建议保存" in line for line in pf_facts["limits"])
