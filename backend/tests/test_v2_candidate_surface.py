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


def _seed_platform_search_session(
    db,
    *,
    scope_id: str,
    session_id: str,
    records: list[listings.Listing],
) -> tuple[dict[str, dict[str, object]], dict[str, str]]:
    """Run search_listings(scope='platform'), persist its structured result, and return saved flags."""
    import json
    from datetime import UTC, datetime

    from app.db import connect
    from app.integrations.listing_sources import ExternalSearchResult, SourceStatus

    class _FakePlatformSearch:
        def iter_search(self, _query):
            yield ExternalSearchResult(
                matches=records,
                pending_confirmation=[],
                empty_reason=None,
                source_statuses=[
                    SourceStatus(
                        provider="guanyu",
                        label="冠寓",
                        status="ok",
                        count=len(records),
                    )
                ],
            )

    registry = ToolRegistry()
    register_search_tools(
        registry, db_settings=db, platform_search=_FakePlatformSearch()
    )
    search_tool = registry.get("search_listings")
    assert search_tool is not None
    result = search_tool.invoke(
        {"scope": "platform", "page_size": 20},
        ToolExecutionContext(
            scope_id=scope_id,
            session_id=session_id,
            task_id=f"search-{scope_id}",
            history_generation=0,
            tool_call_id=f"call-{scope_id}",
            call_index=0,
            step_number=1,
            cancel_event=Event(),
            report_progress=lambda *_: None,
        ),
    )
    assert not result.is_error and result.structured is not None
    now_sql = datetime(2026, 12, 16, 6, 0, tzinfo=UTC).replace(tzinfo=None)
    with (
        use_database_settings(db, reject_v1=True),
        connect() as conn,
        conn.cursor() as cur,
    ):
        cur.execute(
            "INSERT INTO sessions (id, scope_id, title, created_at, updated_at) "
            "VALUES (%s, %s, '平台搜索', %s, %s)",
            (session_id, scope_id, now_sql, now_sql),
        )
        cur.execute(
            "INSERT INTO messages (session_id, role, kind, content_json, structured_json, created_at) "
            "VALUES (%s, 'tool_result', 'tool_result', '[]', %s, %s)",
            (session_id, json.dumps(result.structured, ensure_ascii=False), now_sql),
        )
        conn.commit()
    model_payload = json.loads(result.model_content)
    saved_by_id = {
        str(item["id"]): bool(item.get("already_in_workspace", False))
        for item in model_payload["matches"]
    }
    sid_by_id = {
        str(item["id"]): str(item["snapshot_id"]) for item in result.details["matches"]
    }
    return {
        item_id: {"saved": saved_by_id[item_id], "snapshot_id": sid_by_id[item_id]}
        for item_id in saved_by_id
    }, sid_by_id


def _invoke_compare_in_scope(service, *, scope_id: str, session_id: str, args):
    registry = ToolRegistry()
    register_candidate_compare_tool(registry, service)
    tool = registry.get("compare_listings")
    assert tool is not None
    return tool.invoke(
        args,
        ToolExecutionContext(
            scope_id=scope_id,
            session_id=session_id,
            task_id=f"cmp-{scope_id}",
            history_generation=0,
            tool_call_id=f"cmp-call-{scope_id}",
            call_index=0,
            step_number=1,
            cancel_event=Event(),
            report_progress=lambda *_: None,
        ),
    )


def _insert_legacy_external(
    cur,
    *,
    workspace_id: str,
    record: listings.Listing,
) -> None:
    """Persist an external listing with an irregular historical local ID directly."""
    assert record.external_source is not None
    listings.insert_listing(cur, record, workspace_id=workspace_id)
    cur.execute(
        "INSERT INTO listing_external_sources (listing_id, metadata_json) VALUES (%s, %s)",
        (record.id, record.external_source.model_dump_json()),
    )


def test_platform_compare_matches_saved_source_identity_like_search_across_workspaces(
    tmp_path,
):
    import json

    from pydantic import HttpUrl

    from app.db import connect

    config = V2DatabaseSettings(
        _env_file=None, sqlite_path=str(tmp_path / "source-identity-parity.db")
    )
    initialize_v2_database(config)
    db = config.to_database_settings()
    with use_database_settings(db, reject_v1=True):
        workspaces.update_workspace(
            "default",
            workspaces.WorkspaceUpdate(
                city="杭州", max_monthly_rent_cny=4000, lease_months=6
            ),
        )
        other = workspaces.create_workspace(
            workspaces.WorkspaceCreate(
                name="其他工作区",
                city="杭州",
                max_monthly_rent_cny=4000,
                lease_months=6,
            )
        )
        saved_default_a = offer(101, 3200, 6).model_copy(
            update={"id": "legacy-default-001"}
        )
        saved_default_b = offer(102, 3100, 6).model_copy(
            update={
                "id": "legacy-default-002",
                "external_source": offer(102, 3100, 6).external_source.model_copy(
                    update={"provider": "fang"}
                ),
            }
        )
        saved_other = offer(201, 3000, 6).model_copy(
            update={
                "id": "legacy-other-001",
                "external_source": offer(201, 3000, 6).external_source.model_copy(
                    update={"provider": "wellcee"}
                ),
            }
        )
        listings.save_external_listing(saved_default_a, workspace_id="default")
        listings.confirm_listing_fields(
            saved_default_a.id,
            listings.ListingCorrection(min_lease_months=12),
            workspace_id="default",
        )
        listings.save_external_listing(saved_default_b, workspace_id="default")
        listings.import_listing(
            listings.ListingInput(title="手动房源", city="杭州", monthly_rent_cny=2900),
            workspace_id="default",
        )
        with connect() as conn, conn.cursor() as cur:
            _insert_legacy_external(cur, workspace_id=other.id, record=saved_other)
            conn.commit()

    def platform_candidate(
        item_id: str,
        *,
        provider: listings.ExternalProvider,
        reference: str,
        url: str,
        rent: int = 3400,
    ) -> listings.Listing:
        base = offer(101, rent, 6)
        assert base.external_source is not None
        return base.model_copy(
            update={
                "id": item_id,
                "external_source": base.external_source.model_copy(
                    update={
                        "provider": provider,
                        "reference": reference,
                        "url": HttpUrl(url),
                    }
                ),
            }
        )

    platform_records = [
        platform_candidate(
            "fresh-101",
            provider="guanyu",
            reference="ref101",
            url="HTTPS://EXAMPLE.INVALID/offer/101",
            rent=3450,
        ),
        platform_candidate(
            "fresh-102",
            provider="fang",
            reference="ref102",
            url="https://example.invalid/offer/102",
            rent=3350,
        ),
        platform_candidate(
            "fresh-201",
            provider="wellcee",
            reference="ref201",
            url="https://example.invalid/offer/201",
            rent=3250,
        ),
        platform_candidate(
            "diff-provider",
            provider="fang",
            reference="ref101",
            url="https://example.invalid/offer/101",
        ),
        platform_candidate(
            "diff-ref",
            provider="guanyu",
            reference="ref1010",
            url="https://example.invalid/offer/101",
        ),
        platform_candidate(
            "diff-url",
            provider="guanyu",
            reference="ref101",
            url="https://example.invalid/offer/101?unit=2",
        ),
    ]

    default_meta, default_sids = _seed_platform_search_session(
        db, scope_id="default", session_id="pf-default", records=platform_records
    )
    other_meta, other_sids = _seed_platform_search_session(
        db, scope_id=other.id, session_id="pf-other", records=platform_records
    )

    assert {k for k, v in default_meta.items() if v["saved"]} == {
        "fresh-101",
        "fresh-102",
    }
    assert {k for k, v in other_meta.items() if v["saved"]} == {"fresh-201"}

    service = CandidateFactsService(db, lambda _: VerificationFact(status="not_found"))
    ordered_default_ids = [
        default_sids["fresh-102"],
        default_sids["diff-url"],
        default_sids["diff-ref"],
        default_sids["diff-provider"],
        default_sids["fresh-201"],
        default_sids["fresh-101"],
    ]
    default_res = _invoke_compare_in_scope(
        service,
        scope_id="default",
        session_id="pf-default",
        args={"scope": "platform", "snapshot_ids": ordered_default_ids},
    )
    assert not default_res.is_error
    assert "comparison_facts" not in default_res.details
    default_model = json.loads(default_res.model_content)
    default_facts = default_model["comparison_facts"]
    assert default_facts["candidates_already_in_workspace"] is False
    assert default_facts["already_in_workspace_ids"] == [
        default_sids["fresh-102"],
        default_sids["fresh-101"],
    ]
    assert any("重复建议保存" in line for line in default_facts["limits"])

    by_id = {item["id"]: item for item in default_model["items"]}
    item_101 = by_id[default_sids["fresh-101"]]
    assert item_101["monthly_rent_cny"] == 3450
    assert item_101["min_lease_months"] == 6
    assert item_101["confirmed_fields"] == []
    assert "legacy-default-001" not in default_res.model_content
    assert [item["id"] for item in default_model["items"]] == ordered_default_ids

    other_res = _invoke_compare_in_scope(
        service,
        scope_id=other.id,
        session_id="pf-other",
        args={
            "scope": "platform",
            "snapshot_ids": [other_sids["fresh-101"], other_sids["fresh-201"]],
        },
    )
    assert not other_res.is_error
    other_facts = json.loads(other_res.model_content)["comparison_facts"]
    assert other_facts["already_in_workspace_ids"] == [other_sids["fresh-201"]]

    # Cross-workspace snapshot_id remains rejected.
    cross_res = _invoke_compare_in_scope(
        service,
        scope_id=other.id,
        session_id="pf-other",
        args={"scope": "platform", "snapshot_ids": [default_sids["fresh-101"]]},
    )
    assert cross_res.is_error


def test_platform_compare_queries_only_workspace_external_sources(
    tmp_path, monkeypatch
):
    import json

    from app.db import SqliteCursor, connect

    config = V2DatabaseSettings(
        _env_file=None, sqlite_path=str(tmp_path / "source-projection.db")
    )
    initialize_v2_database(config)
    db = config.to_database_settings()
    with use_database_settings(db, reject_v1=True):
        workspaces.update_workspace(
            "default",
            workspaces.WorkspaceUpdate(
                city="杭州", max_monthly_rent_cny=4000, lease_months=6
            ),
        )
        saved = offer(301, 3200, 6).model_copy(update={"id": "legacy-proj-301"})
        listings.save_external_listing(saved, workspace_id="default")
        listings.confirm_listing_fields(
            saved.id,
            listings.ListingCorrection(monthly_rent_cny=3150, min_lease_months=12),
            workspace_id="default",
        )
        listings.import_listing(
            listings.ListingInput(
                title="本地无来源", city="杭州", monthly_rent_cny=2800
            ),
            workspace_id="default",
        )

    platform_records = [
        offer(301, 3400, 6).model_copy(update={"id": "new-301"}),
        offer(302, 3300, 6).model_copy(update={"id": "new-302"}),
        offer(303, 3250, 6).model_copy(update={"id": "new-303"}),
    ]
    _, sids = _seed_platform_search_session(
        db, scope_id="default", session_id="pf-proj", records=platform_records
    )

    executed_sql: list[str] = []
    pre_compare_sql: list[str] = []
    original_execute = SqliteCursor.execute
    original_read_listings = listings.read_listings
    in_compare_external = False

    def spy_execute(self, sql: str, params=None):
        executed_sql.append(sql)
        return original_execute(self, sql, params)

    def guard_read_listings(*args, **kwargs):
        if not in_compare_external:
            raise AssertionError(
                "platform compare lookup must not call listings.read_listings"
            )
        return original_read_listings(*args, **kwargs)

    service = CandidateFactsService(db, lambda _: VerificationFact(status="not_found"))
    original_compare_external = service.compare_external

    def spy_compare_external(*args, **kwargs):
        nonlocal in_compare_external
        pre_compare_sql.extend(executed_sql)
        in_compare_external = True
        try:
            return original_compare_external(*args, **kwargs)
        finally:
            in_compare_external = False

    monkeypatch.setattr(SqliteCursor, "execute", spy_execute)
    monkeypatch.setattr(listings, "read_listings", guard_read_listings)
    monkeypatch.setattr(service, "compare_external", spy_compare_external)
    result = _invoke_compare_in_scope(
        service,
        scope_id="default",
        session_id="pf-proj",
        args={
            "scope": "platform",
            "snapshot_ids": [sids["new-302"], sids["new-301"], sids["new-303"]],
        },
    )
    assert not result.is_error
    facts = json.loads(result.model_content)["comparison_facts"]
    assert facts["already_in_workspace_ids"] == [sids["new-301"]]
    source_queries = [
        sql for sql in pre_compare_sql if "listing_external_sources" in sql.lower()
    ]
    # One lightweight external-source query, no confirmations join or full listings columns.
    assert len(source_queries) == 1
    query = source_queries[0].lower()
    assert "listing_field_confirmations" not in query
    assert "workspace_id" in query
    assert "select *" not in query
    assert "l.title" not in query and "l.address" not in query
    assert "l.monthly_rent_cny" not in query
    with (
        use_database_settings(db, reject_v1=True),
        connect() as conn,
        conn.cursor() as cur,
    ):
        assert len(listings.read_external_sources(cur, workspace_id="default")) == 1


def _snapshot_listing_db(sqlite_path):
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(sqlite_path)) as conn:
        return {
            "listings": conn.execute(
                "SELECT id, workspace_id, title, monthly_rent_cny, min_lease_months "
                "FROM listings ORDER BY id"
            ).fetchall(),
            "confirmations": conn.execute(
                "SELECT listing_id, field_name, value_json "
                "FROM listing_field_confirmations ORDER BY listing_id, field_name"
            ).fetchall(),
            "appointments": conn.execute(
                "SELECT id, listing_id, status, revision "
                "FROM viewing_appointments ORDER BY id"
            ).fetchall(),
            "drafts": conn.execute(
                "SELECT id, operation, listing_id, appointment_id, status "
                "FROM viewing_drafts ORDER BY id"
            ).fetchall(),
            "availability": conn.execute(
                "SELECT listing_id, availability_status, source_note "
                "FROM viewing_listing_availability ORDER BY listing_id"
            ).fetchall(),
        }


def _seed_listing_with_viewing_records(
    *,
    workspace_id: str,
    title: str,
    monthly_rent_cny: int,
    address: str,
    slot_day: int,
    confirm: listings.ListingCorrection,
):
    from datetime import UTC, datetime

    from app.rental import viewings

    item = listings.import_listing(
        listings.ListingInput(
            title=title,
            city="杭州",
            monthly_rent_cny=monthly_rent_cny,
            min_lease_months=6,
            address=address,
        ),
        workspace_id=workspace_id,
    )
    listings.confirm_listing_fields(item.id, confirm, workspace_id=workspace_id)
    create_draft = viewings.create_draft(
        viewings.CreateDraft(
            operation="create",
            listing_id=item.id,
            slot=viewings.ViewingSlot(
                starts_at=datetime(2030, 6, slot_day, 1, 0, tzinfo=UTC),
                ends_at=datetime(2030, 6, slot_day, 1, 30, tzinfo=UTC),
            ),
        ),
        workspace_id=workspace_id,
    )
    confirmed_draft = viewings.confirm_draft(create_draft.id, workspace_id=workspace_id)
    assert confirmed_draft.result_appointment_id is not None
    reschedule_draft = viewings.create_draft(
        viewings.RescheduleDraft(
            operation="reschedule",
            appointment_id=confirmed_draft.result_appointment_id,
            slot=viewings.ViewingSlot(
                starts_at=datetime(2030, 6, slot_day, 3, 0, tzinfo=UTC),
                ends_at=datetime(2030, 6, slot_day, 3, 30, tzinfo=UTC),
            ),
        ),
        workspace_id=workspace_id,
    )
    viewings.record_availability(
        item.id,
        viewings.ListingAvailabilityInput(
            status="available", source_note=f"{title}可看"
        ),
        workspace_id=workspace_id,
    )
    return item, confirmed_draft.result_appointment_id, reschedule_draft.id


def test_v2_unmounts_legacy_listing_routes_and_keeps_workspace_isolation_and_v1_intact(
    tmp_path, monkeypatch
):
    from app import db as app_db
    from app.api import listings as listings_api
    from app.init_db import initialize_database
    from app.integrations.maps import DemoMap, get_map_provider
    from app.main import app as v1_app

    v2_sqlite = tmp_path / "v2-legacy-surface.db"
    config = V2DatabaseSettings(_env_file=None, sqlite_path=str(v2_sqlite))
    initialize_v2_database(config)
    v2_db = config.to_database_settings()
    with use_database_settings(v2_db, reject_v1=True):
        workspaces.update_workspace(
            "default",
            workspaces.WorkspaceUpdate(
                city="杭州", max_monthly_rent_cny=4000, lease_months=6
            ),
        )
        other = workspaces.create_workspace(
            workspaces.WorkspaceCreate(
                name="另一工作区",
                city="杭州",
                max_monthly_rent_cny=4000,
                lease_months=6,
            )
        )
        default_item, default_appt_id, default_draft_id = (
            _seed_listing_with_viewing_records(
                workspace_id="default",
                title="默认房源",
                monthly_rent_cny=3400,
                address="西兴地铁站",
                slot_day=5,
                confirm=listings.ListingCorrection(monthly_rent_cny=3450),
            )
        )
        other_item, other_appt_id, other_draft_id = _seed_listing_with_viewing_records(
            workspace_id=other.id,
            title="私有房源",
            monthly_rent_cny=3200,
            address="滨江区示例路1号",
            slot_day=6,
            confirm=listings.ListingCorrection(deposit_cny=3200),
        )

    service = CandidateFactsService(
        v2_db,
        lambda _: VerificationFact(status="not_found"),
        map_provider=DemoMap(),
    )
    v2_app = create_v2_app(
        db_settings=config, model_provider=None, candidate_service=service
    )
    v2_paths = v2_app.openapi()["paths"]
    assert "/api/listings/compare" not in v2_paths
    assert "/api/listings/{listing_id}" not in v2_paths

    initial_snapshot = _snapshot_listing_db(v2_sqlite)
    with TestClient(v2_app) as client:
        for params in ({}, {"workspace_id": "default"}, {"workspace_id": other.id}):
            assert (
                client.post(
                    "/api/listings/compare",
                    params=params,
                    json={"listing_ids": [other_item.id], "destination": None},
                ).status_code
                == 404
            )
            assert _snapshot_listing_db(v2_sqlite) == initial_snapshot

            assert (
                client.patch(
                    f"/api/listings/{other_item.id}",
                    params=params,
                    json={"monthly_rent_cny": 1999},
                ).status_code
                == 404
            )
            assert _snapshot_listing_db(v2_sqlite) == initial_snapshot

            assert (
                client.delete(
                    f"/api/listings/{other_item.id}", params=params
                ).status_code
                == 404
            )
            assert _snapshot_listing_db(v2_sqlite) == initial_snapshot

        # V2 workspace-scoped candidate routes: missing workspace and wrong workspace mutate nothing.
        for bad_ws in ("missing-ws", "default"):
            prefix = f"/api/workspaces/{bad_ws}/candidates"
            assert (
                client.post(
                    f"{prefix}/compare",
                    json={"ids": [other_item.id], "refresh": False},
                ).status_code
                == 404
            )
            assert (
                client.post(
                    f"{prefix}/{other_item.id}/confirm",
                    json={"monthly_rent_cny": 2000},
                ).status_code
                == 404
            )
            assert client.delete(f"{prefix}/{other_item.id}").status_code == 404
            assert _snapshot_listing_db(v2_sqlite) == initial_snapshot

        # Shared platform and viewing routes stay mounted with custom route_class behavior.
        sources_resp = client.get("/api/listings/external/sources")
        assert sources_resp.status_code == 200
        assert sources_resp.headers["cache-control"] == "no-store"
        stream_resp = client.get(
            "/api/listings/external/search/stream",
            params={"city": "杭州", "max_monthly_rent_cny": 0, "lease_months": 6},
        )
        assert stream_resp.status_code == 200
        assert "text/event-stream" in stream_resp.headers["content-type"]
        assert "event: error" in stream_resp.text
        auth_resp = client.get("/api/listings/external/auth/no-such-session")
        assert auth_resp.status_code == 404
        assert auth_resp.headers["cache-control"] == "no-store"
        assert [row["id"] for row in client.get("/api/listings").json()] == [
            default_item.id
        ]
        schedule = client.get("/api/viewings", params={"workspace_id": "default"})
        assert schedule.status_code == 200
        assert [a["id"] for a in schedule.json()["appointments"]] == [default_appt_id]
        assert [d["id"] for d in schedule.json()["drafts"]] == [default_draft_id]

        # Correct workspace succeeds and persists exact DB changes without affecting other workspace.
        other_prefix = f"/api/workspaces/{other.id}/candidates"
        compared = client.post(
            f"{other_prefix}/compare",
            json={"ids": [other_item.id], "refresh": False},
        )
        assert compared.status_code == 200, compared.text
        assert [item["listing"]["id"] for item in compared.json()["items"]] == [
            other_item.id
        ]

        confirmed = client.post(
            f"{other_prefix}/{other_item.id}/confirm",
            json={"monthly_rent_cny": 3100},
        )
        assert confirmed.status_code == 200, confirmed.text
        after_confirm = _snapshot_listing_db(v2_sqlite)
        assert (other_item.id, "monthly_rent_cny", "3100") in after_confirm[
            "confirmations"
        ]
        assert (other_item.id, "deposit_cny", "3200") in after_confirm["confirmations"]
        assert (
            other_item.id,
            other.id,
            "私有房源",
            3200,
            6,
        ) in after_confirm["listings"]
        assert [r for r in after_confirm["listings"] if r[0] == default_item.id] == [
            r for r in initial_snapshot["listings"] if r[0] == default_item.id
        ]
        assert [
            r for r in after_confirm["confirmations"] if r[0] == default_item.id
        ] == [r for r in initial_snapshot["confirmations"] if r[0] == default_item.id]

        deleted = client.delete(f"{other_prefix}/{other_item.id}")
        assert deleted.status_code == 200, deleted.text
        assert deleted.json() == {"deleted": True, "id": other_item.id}
        after_delete = _snapshot_listing_db(v2_sqlite)
        assert after_delete == {
            "listings": [
                r for r in initial_snapshot["listings"] if r[0] == default_item.id
            ],
            "confirmations": [
                r for r in initial_snapshot["confirmations"] if r[0] == default_item.id
            ],
            "appointments": [
                r for r in initial_snapshot["appointments"] if r[1] == default_item.id
            ],
            "drafts": [
                r for r in initial_snapshot["drafts"] if r[2] == default_item.id
            ],
            "availability": [
                r for r in initial_snapshot["availability"] if r[0] == default_item.id
            ],
        }
        assert all(row[0] != other_appt_id for row in after_delete["appointments"])
        assert all(row[0] != other_draft_id for row in after_delete["drafts"])

    # V1 API keeps listings.router prefix and full compare/patch/delete behavior.
    assert listings_api.router.prefix == "/api"
    v1_paths = v1_app.openapi()["paths"]
    assert "post" in v1_paths["/api/listings/compare"]
    assert "patch" in v1_paths["/api/listings/{listing_id}"]
    assert "delete" in v1_paths["/api/listings/{listing_id}"]

    v1_sqlite = tmp_path / "v1-legacy-surface.db"
    monkeypatch.setenv("RENT_DB_BACKEND", "sqlite")
    monkeypatch.setenv("RENT_DB_SQLITE_PATH", str(v1_sqlite))
    monkeypatch.setenv("RENT_DB_AUTO_INIT", "false")
    monkeypatch.setitem(v1_app.dependency_overrides, get_map_provider, DemoMap)
    app_db.get_database_settings.cache_clear()
    try:
        initialize_database()
        v1_item, v1_appt_id, v1_draft_id = _seed_listing_with_viewing_records(
            workspace_id="default",
            title="V1房源",
            monthly_rent_cny=3300,
            address="西兴地铁站",
            slot_day=7,
            confirm=listings.ListingCorrection(monthly_rent_cny=3300),
        )
        with TestClient(v1_app) as v1_client:
            patched = v1_client.patch(
                f"/api/listings/{v1_item.id}", json={"deposit_cny": 3500}
            )
            assert patched.status_code == 200, patched.text
            v1_after_patch = _snapshot_listing_db(v1_sqlite)
            assert (v1_item.id, "deposit_cny", "3500") in v1_after_patch[
                "confirmations"
            ]

            compared_v1 = v1_client.post(
                "/api/listings/compare",
                json={"listing_ids": [v1_item.id], "destination": None},
            )
            assert compared_v1.status_code == 200, compared_v1.text
            assert compared_v1.json()["items"][0]["listing"]["deposit_cny"] == 3500

            removed_v1 = v1_client.delete(f"/api/listings/{v1_item.id}")
            assert removed_v1.status_code == 200, removed_v1.text
            assert removed_v1.json() == {"deleted": True, "id": v1_item.id}
            v1_after_delete = _snapshot_listing_db(v1_sqlite)
            assert v1_after_delete == {
                "listings": [],
                "confirmations": [],
                "appointments": [],
                "drafts": [],
                "availability": [],
            }
            assert v1_appt_id != v1_draft_id
    finally:
        app_db.get_database_settings.cache_clear()
