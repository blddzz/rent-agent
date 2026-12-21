"""Domain and adapter tests for #64 rental search, hard filters, and field layering."""

import json
from collections.abc import Iterator, Mapping
from datetime import UTC, date, datetime
from threading import Event
from typing import Literal

from pydantic import HttpUrl

from app.agent_core import ToolExecutionContext, ToolRegistry
from app.db import connect, use_database_settings
from app.integrations.listing_source_errors import ListingSourceError
from app.integrations.listing_sources import (
    DistrictSearch,
    ExternalSearchQuery,
    ExternalSearchResult,
    ExternalSearchStarted,
    ExternalSourceResult,
    SourceStatus,
)
from app.rental import listings, memories, viewings, workspaces
from app.rental.search_service import (
    SearchCriteria,
    evaluate_listings_search,
    project_item_for_model,
)
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.db_init import initialize_v2_database
from app.rental_agent.search import register_search_tools


def _make_listing(
    listing_id: str,
    *,
    title: str | None = None,
    city: str = "杭州",
    district: str | None = "滨江区",
    rent: int = 3500,
    min_lease: int | None = 6,
    address: str | None = "滨江区江南大道1号",
    source_kind: Literal["demo", "manual", "agent", "external"] = "manual",
    source_name: str = "用户手动录入",
    snapshot_date: date = date(2026, 12, 1),
    management_fee: int | None = None,
    agency_fee: int | None = None,
    deposit: int | None = None,
    external_source: listings.ExternalSource | None = None,
    source_note: str | None = None,
) -> listings.Listing:
    return listings.Listing(
        id=listing_id,
        title=title or f"房源 {listing_id}",
        city=city,
        district=district,
        monthly_rent_cny=rent,
        min_lease_months=min_lease,
        address=address,
        monthly_management_fee_cny=management_fee,
        agency_fee_cny=agency_fee,
        deposit_cny=deposit,
        source_kind=source_kind,
        source_name=source_name,
        source_note=source_note,
        snapshot_date=snapshot_date,
        external_source=external_source,
    )


def _dummy_context(
    scope_id: str = "default",
    events: list[tuple[str, dict[str, object]]] | None = None,
) -> ToolExecutionContext:
    def report(stage: str, data: Mapping[str, object] | None = None) -> None:
        if events is not None:
            events.append((stage, dict(data or {})))

    return ToolExecutionContext(
        scope_id=scope_id,
        session_id="sess_test",
        task_id="task_test",
        history_generation=0,
        tool_call_id="call_test",
        call_index=0,
        step_number=1,
        cancel_event=Event(),
        report_progress=report,
    )


def test_full_scope_cheapest_qualified_pending_and_missing_location():
    # 30 candidates:
    # - newest 20 items are 3600..5500 (rent > 3400)
    # - H_OLD (outside latest 20) is 3200, lease 6 -> cheapest QUALIFIED!
    # - H_PENDING is 2900, min_lease_months=None -> PENDING (must NOT win cheapest_qualified!)
    # - H_NO_LOC has no address and no district -> missing_address_and_district, no synthetic coords.
    # - H_RISEN rose to 3800 with budget 3600 -> over_budget (excluded, retained).
    # - H_SHORT has min_lease_months=12 > lease_months=6 -> lease_too_short.
    # - H_OFF is off_market.
    records: list[listings.Listing] = []
    for i in range(20):
        records.append(
            _make_listing(
                f"H_NEW_{i:02d}",
                rent=3500 + (i % 2) * 50,
                min_lease=6,
                snapshot_date=date(2026, 12, 15),
                management_fee=100,
            )
        )
    records.append(
        _make_listing(
            "H_OLD_CHEAP",
            title="早先收藏低价合格房",
            rent=3200,
            min_lease=6,
            snapshot_date=date(2026, 11, 1),
            source_kind="demo",
            source_name="演示房源",
        )
    )
    records.append(
        _make_listing(
            "H_PENDING_CHEAP",
            title="租期未知低价房",
            rent=2900,
            min_lease=None,
            address=None,
            district=None,
            snapshot_date=date(2026, 12, 10),
        )
    )
    records.append(
        _make_listing(
            "H_RISEN",
            title="涨价房源",
            rent=3800,
            min_lease=6,
            snapshot_date=date(2026, 12, 12),
        )
    )
    records.append(
        _make_listing(
            "H_SHORT",
            title="最短租期太长",
            rent=3300,
            min_lease=12,
            snapshot_date=date(2026, 12, 12),
        )
    )
    records.append(
        _make_listing(
            "H_OFF",
            title="已下架房源",
            rent=3100,
            min_lease=6,
            snapshot_date=date(2026, 12, 12),
        )
    )
    while len(records) < 30:
        idx = len(records)
        records.append(
            _make_listing(
                f"H_FILL_{idx}",
                rent=4200,
                min_lease=6,
                snapshot_date=date(2026, 12, 1),
            )
        )

    result = evaluate_listings_search(
        records,
        SearchCriteria(city="杭州", max_monthly_rent_cny=3600, lease_months=6),
        availability_map={"H_OFF": "off_market"},
        dealbreakers=("顶楼", "隔断"),
        page=1,
        page_size=5,
        sort_by="default",
    )

    assert result.stats.total_candidates_scanned == 30
    assert result.stats.cheapest_qualified is not None
    assert result.stats.cheapest_qualified["id"] == "H_OLD_CHEAP"
    assert result.stats.cheapest_qualified["monthly_rent_cny"] == 3200
    assert result.stats.cheapest_pending is not None
    assert result.stats.cheapest_pending["id"] == "H_PENDING_CHEAP"
    assert result.stats.cheapest_pending["monthly_rent_cny"] == 2900
    assert result.stats.scope_coverage == "page"
    assert result.stats.is_partial_page is True

    # Missing address & district must NOT synthesize coords/distance.
    pending_item = next(
        item for item in result.pending_confirmation if item["id"] == "H_PENDING_CHEAP"
    )
    assert pending_item["location_status"] == "missing_address_and_district"
    commute = pending_item["commute"]
    assert isinstance(commute, dict)
    assert commute["status"] == "missing_origin"
    assert pending_item["missing_fields"] == ["min_lease_months"]
    known_costs = pending_item["known_costs"]
    assert isinstance(known_costs, dict)
    assert known_costs["unknown_fields"] == [
        "monthly_management_fee_cny",
        "agency_fee_cny",
        "deposit_cny",
    ]

    # Demo snapshot discloses date and verification status.
    old_item = next(item for item in result.all_matches if item["id"] == "H_OLD_CHEAP")
    assert old_item["snapshot_date"] == "2026-11-01"
    assert old_item["verification_status"] == "demo_snapshot_unverified"
    assert old_item["needs_verification"] is True

    # Excluded reasons are explicit.
    excl_by_id = {item["id"]: item for item in result.excluded}
    for listing_id, expected_code in (
        ("H_RISEN", "over_budget"),
        ("H_SHORT", "lease_too_short"),
        ("H_OFF", "off_market"),
    ):
        reasons = excl_by_id[listing_id]["exclusion_reasons"]
        assert isinstance(reasons, list)
        assert reasons[0]["code"] == expected_code


def test_temporary_district_override_exclusion_undo_and_no_long_term_mutation(
    tmp_path,
):
    v2_db = V2DatabaseSettings(
        _env_file=None, sqlite_path=str(tmp_path / "search-ws.db")
    )
    initialize_v2_database(v2_db)
    active_db = v2_db.to_database_settings()

    with use_database_settings(active_db, reject_v1=True):
        ws = workspaces.update_workspace(
            "default",
            workspaces.WorkspaceUpdate(
                city="杭州", max_monthly_rent_cny=4000, lease_months=6
            ),
        )
        memories.create_memory(
            ws.id,
            memories.WorkspaceMemoryCreate(
                content="绝不接受顶楼", category="dealbreaker"
            ),
        )
        h_bj = listings.import_listing(
            listings.ListingInput(
                title="滨江精装顶楼一居",
                city="杭州",
                district="滨江区",
                monthly_rent_cny=4400,
                min_lease_months=6,
                address="滨江区网商路1号",
            ),
            workspace_id=ws.id,
        )
        h_xh = listings.import_listing(
            listings.ListingInput(
                title="西湖地铁一居",
                city="杭州",
                district="西湖区",
                monthly_rent_cny=4400,
                min_lease_months=6,
                address="西湖区文三路1号",
            ),
            workspace_id=ws.id,
        )
        h_ok = listings.import_listing(
            listings.ListingInput(
                title="滨江合规房源",
                city="杭州",
                district="滨江区",
                monthly_rent_cny=3900,
                min_lease_months=6,
                address="滨江区江南大道10号",
            ),
            workspace_id=ws.id,
        )
        listings.confirm_listing_fields(
            h_ok.id, listings.ListingCorrection(monthly_rent_cny=3950)
        )
        # Record explicit availability status (verified via DB join in workspace search).
        viewings.record_availability(
            h_xh.id,
            viewings.ListingAvailabilityInput(
                status="available", source_note="仍可看房"
            ),
        )

    class _NoopPlatform:
        def iter_search(self, query: ExternalSearchQuery):
            raise AssertionError("platform search should not be called")

    registry = ToolRegistry()
    register_search_tools(
        registry, db_settings=active_db, platform_search=_NoopPlatform()
    )
    tool = registry.get("search_listings")
    assert tool is not None and tool.contextual_handler is not None

    # 1. Missing or invalid scope rejected.
    bad_scope = tool.contextual_handler({"scope": "both"}, _dummy_context(ws.id))
    assert bad_scope.is_error is True

    # 2. Temporary override: Binjiang 4500, other districts stay 4000, exclude h_ok.
    r1 = tool.contextual_handler(
        {
            "scope": "workspace",
            "district_max_rent_overrides": {"滨江": 4500},
            "exclude_ids": [h_ok.id],
        },
        _dummy_context(ws.id),
    )
    assert r1.is_error is False
    m1 = json.loads(r1.model_content)
    assert [item["id"] for item in m1["matches"]] == [h_bj.id]
    # Dealbreaker conflict flagged for verification.
    assert m1["matches"][0]["needs_verification"] is True
    assert m1["matches"][0]["dealbreaker_conflicts"]
    excl1 = {
        item["id"]: item["exclusion_reasons"][0]["code"] for item in m1["excluded"]
    }
    assert excl1[h_xh.id] == "over_budget"  # Xihu still 4000!
    assert excl1[h_ok.id] == "excluded_by_request"

    # 3. Undo temporary override and exclusion -> Binjiang back to 4000, h_ok returns.
    r2 = tool.contextual_handler({"scope": "workspace"}, _dummy_context(ws.id))
    m2 = json.loads(r2.model_content)
    assert [item["id"] for item in m2["matches"]] == [h_ok.id]
    excl2 = {
        item["id"]: item["exclusion_reasons"][0]["code"] for item in m2["excluded"]
    }
    assert excl2[h_bj.id] == "over_budget"
    assert excl2[h_xh.id] == "over_budget"

    # Long-term workspace settings MUST remain untouched (4000).
    with (
        use_database_settings(active_db, reject_v1=True),
        connect() as conn,
        conn.cursor() as cur,
    ):
        cur.execute(
            "SELECT max_monthly_rent_cny FROM workspaces WHERE id = %s", (ws.id,)
        )
        assert cur.fetchone() == {"max_monthly_rent_cny": 4000}


def test_platform_search_progress_partial_failure_timeout_and_three_channels(tmp_path):
    v2_db = V2DatabaseSettings(
        _env_file=None, sqlite_path=str(tmp_path / "search-plat.db")
    )
    initialize_v2_database(v2_db)
    active_db = v2_db.to_database_settings()

    with use_database_settings(active_db, reject_v1=True):
        workspaces.update_workspace(
            "default",
            workspaces.WorkspaceUpdate(
                city="杭州", max_monthly_rent_cny=4000, lease_months=6
            ),
        )

    now = datetime(2026, 12, 16, 4, 0, tzinfo=UTC)
    ext_listing = _make_listing(
        "plat_1",
        title="冠寓滨江快照",
        rent=3500,
        min_lease=6,
        source_kind="external",
        source_name="龙湖冠寓",
        snapshot_date=date(2026, 12, 15),
        source_note="按 2026-12-15 查询快照保存，实时核验未命中，在租状态待核实",
        external_source=listings.ExternalSource(
            provider="guanyu",
            reference="gy_001",
            url=HttpUrl("https://example.com/guanyu/gy_001"),
            queried_at=now,
            rent_from_cny=3400,
            rent_to_cny=3600,
            snapshot_fallback=True,
            photo_url=HttpUrl("https://example.com/photo.jpg"),
        ),
    )

    class _PartialPlatform:
        def __init__(self, mode: str) -> None:
            self.mode = mode

        def iter_search(
            self, query: ExternalSearchQuery
        ) -> Iterator[
            ExternalSearchStarted | ExternalSourceResult | ExternalSearchResult
        ]:
            if self.mode == "all_fail":
                raise ListingSourceError("source_unavailable", "平台查询超时", 504)
            yield ExternalSearchStarted(
                city=query.city, providers=["guanyu", "fang"], keyword=query.keyword
            )
            yield ExternalSourceResult(
                provider="guanyu",
                status=SourceStatus(
                    provider="guanyu",
                    label="龙湖冠寓",
                    status="ok",
                    count=1,
                    cache_status="live",
                ),
                matches=[ext_listing],
                pending_confirmation=[],
                partial=True,
            )
            yield ExternalSourceResult(
                provider="fang",
                status=SourceStatus(
                    provider="fang",
                    label="房天下",
                    status="unavailable",
                    count=0,
                    message="请求超时",
                ),
                partial=True,
            )
            yield ExternalSearchResult(
                matches=[ext_listing],
                pending_confirmation=[],
                empty_reason=None,
                partial=True,
                cache_status="live",
                source_statuses=[
                    SourceStatus(
                        provider="guanyu",
                        label="龙湖冠寓",
                        status="ok",
                        count=1,
                        cache_status="live",
                    ),
                    SourceStatus(
                        provider="fang",
                        label="房天下",
                        status="unavailable",
                        count=0,
                        message="请求超时",
                    ),
                ],
            )

    registry = ToolRegistry()
    register_search_tools(
        registry, db_settings=active_db, platform_search=_PartialPlatform("partial")
    )
    tool = registry.get("search_listings")
    assert tool is not None and tool.contextual_handler is not None

    progress_events: list[tuple[str, dict]] = []
    res = tool.contextual_handler(
        {"scope": "platform", "district": "滨江"},
        _dummy_context(events=progress_events),
    )
    assert res.is_error is False
    stages = [s for s, _ in progress_events]
    assert "source_started" in stages
    assert stages.count("source_completed") == 2

    # Three-channel verification:
    # - model_content omits photo_url and full platform_snapshots
    # - details includes photo_url / url for UI
    # - structured holds platform_snapshots for host (#65)
    assert "photo.jpg" not in res.model_content
    assert "platform_snapshots" not in res.model_content
    assert res.details is not None
    assert "photo.jpg" in json.dumps(res.details, ensure_ascii=False)
    assert res.structured is not None
    platform_snapshots = res.structured["platform_snapshots"]
    assert isinstance(platform_snapshots, dict)
    assert "guanyu:gy_001" in platform_snapshots

    model_payload = json.loads(res.model_content)
    assert model_payload["partial"] is True
    assert (
        model_payload["matches"][0]["verification_status"]
        == "snapshot_fallback_unverified"
    )
    assert model_payload["matches"][0]["needs_verification"] is True

    # Total failure / timeout returns explicit error result with zero fake listings.
    fail_reg = ToolRegistry()
    register_search_tools(
        fail_reg, db_settings=active_db, platform_search=_PartialPlatform("all_fail")
    )
    fail_tool = fail_reg.get("search_listings")
    assert fail_tool is not None and fail_tool.contextual_handler is not None
    fail_res = fail_tool.contextual_handler({"scope": "platform"}, _dummy_context())
    assert fail_res.is_error is True
    fail_payload = json.loads(fail_res.model_content)
    assert fail_payload["error_code"] == "source_unavailable"


def _setup_default_workspace(tmp_path, db_name: str):
    v2_db = V2DatabaseSettings(_env_file=None, sqlite_path=str(tmp_path / db_name))
    initialize_v2_database(v2_db)
    active_db = v2_db.to_database_settings()
    with use_database_settings(active_db, reject_v1=True):
        workspaces.update_workspace(
            "default",
            workspaces.WorkspaceUpdate(
                city="杭州", max_monthly_rent_cny=4000, lease_months=6
            ),
        )
    return active_db


def _make_external_listing(
    listing_id: str, ref: str, rent: int = 3500
) -> listings.Listing:
    return _make_listing(
        listing_id,
        title=f"外部房源 {listing_id}",
        rent=rent,
        min_lease=6,
        source_kind="external",
        source_name="龙湖冠寓",
        snapshot_date=date(2026, 12, 16),
        external_source=listings.ExternalSource(
            provider="guanyu",
            reference=ref,
            url=HttpUrl(f"https://example.com/guanyu/{ref}"),
            queried_at=datetime(2026, 12, 16, 4, 0, tzinfo=UTC),
            rent_from_cny=rent,
            rent_to_cny=rent,
            photo_url=HttpUrl(f"https://example.com/{ref}.jpg"),
        ),
    )


def test_workspace_vs_platform_stats_scope_never_claims_full_site_cheapest(tmp_path):
    records = [
        _make_listing(f"W_{i:02d}", rent=3500 + i * 10, min_lease=6) for i in range(30)
    ]
    ws_eval = evaluate_listings_search(
        records,
        SearchCriteria(city="杭州", max_monthly_rent_cny=4000, lease_months=6),
        page=1,
        page_size=5,
    )
    assert ws_eval.stats.scope_coverage == "page"
    assert ws_eval.stats.is_partial_page is True
    assert ws_eval.stats.stats_scope == "full_source"
    assert ws_eval.stats.display_scope == "page"
    assert ws_eval.stats.matched_returned_count == 5
    assert ws_eval.stats.pending_returned_count == 0
    assert ws_eval.stats.cheapest_qualified is not None
    assert ws_eval.stats.cheapest_qualified["id"] == "W_00"
    assert ws_eval.stats.cheapest_qualified["stats_scope"] == "full_source"
    assert any("已扫描的全部候选" in w for w in ws_eval.warnings)

    ws_full_eval = evaluate_listings_search(
        records[:3],
        SearchCriteria(city="杭州", max_monthly_rent_cny=4000, lease_months=6),
        page=1,
        page_size=20,
    )
    assert ws_full_eval.stats.scope_coverage == "full"
    assert ws_full_eval.stats.is_partial_page is False
    assert ws_full_eval.stats.stats_scope == "full_source"
    assert ws_full_eval.stats.display_scope == "all"

    active_db = _setup_default_workspace(tmp_path, "plat-scope.db")
    ext_listing = _make_external_listing("plat_p1", "gy_p1", rent=3500)

    class _SinglePagePlatform:
        def iter_search(
            self, query: ExternalSearchQuery
        ) -> Iterator[
            ExternalSearchStarted | ExternalSourceResult | ExternalSearchResult
        ]:
            yield ExternalSearchStarted(
                city=query.city, providers=["guanyu"], keyword=query.keyword
            )
            yield ExternalSourceResult(
                provider="guanyu",
                status=SourceStatus(
                    provider="guanyu",
                    label="龙湖冠寓",
                    status="ok",
                    count=1,
                    cache_status="live",
                ),
                matches=[ext_listing],
                partial=False,
            )
            yield ExternalSearchResult(
                matches=[ext_listing],
                pending_confirmation=[],
                empty_reason=None,
                partial=False,
                cache_status="live",
                source_statuses=[
                    SourceStatus(
                        provider="guanyu",
                        label="龙湖冠寓",
                        status="ok",
                        count=1,
                        cache_status="live",
                    )
                ],
            )

    reg = ToolRegistry()
    register_search_tools(
        reg, db_settings=active_db, platform_search=_SinglePagePlatform()
    )
    tool = reg.get("search_listings")
    assert tool is not None and tool.contextual_handler is not None

    # External page=1 with partial=False still has NO full-site coverage evidence.
    res_p1 = tool.contextual_handler({"scope": "platform", "page": 1}, _dummy_context())
    assert res_p1.is_error is False
    p1 = json.loads(res_p1.model_content)
    assert p1["stats"]["scope_coverage"] == "page"
    assert p1["stats"]["is_partial_page"] is True
    assert p1["stats"]["stats_scope"] == "query_page"
    assert p1["stats"]["display_scope"] == "query_page"
    assert p1["stats"]["matched_returned_count"] == 1
    assert p1["stats"]["cheapest_qualified"]["stats_scope"] == "query_page"
    assert any("不代表平台全量最低价" in w for w in p1["warnings"])
    assert not any("已扫描全量" in w for w in p1["warnings"])
    assert res_p1.details is not None
    assert "仅当前查询页" in str(res_p1.details["summary"])

    # External page=2 keeps page number in both stats and warnings.
    res_p2 = tool.contextual_handler({"scope": "platform", "page": 2}, _dummy_context())
    p2 = json.loads(res_p2.model_content)
    assert p2["stats"]["page"] == 2
    assert p2["stats"]["stats_scope"] == "query_page"
    assert any("第 2 页" in w for w in p2["warnings"])


def test_platform_partial_results_preserved_on_timeout_error_and_missing_summary(
    tmp_path,
):
    active_db = _setup_default_workspace(tmp_path, "plat-partial.db")
    ext_listing = _make_external_listing("plat_ok_1", "gy_ok_1", rent=3500)

    class _FaultyPlatform:
        def __init__(self, mode: str) -> None:
            self.mode = mode

        def iter_search(
            self, query: ExternalSearchQuery
        ) -> Iterator[
            ExternalSearchStarted | ExternalSourceResult | ExternalSearchResult
        ]:
            yield ExternalSearchStarted(
                city=query.city, providers=["guanyu", "fang"], keyword=query.keyword
            )
            if self.mode == "empty_stream":
                return
            if self.mode == "all_unavailable":
                yield ExternalSourceResult(
                    provider="guanyu",
                    status=SourceStatus(
                        provider="guanyu",
                        label="龙湖冠寓",
                        status="unavailable",
                        count=0,
                        message="Cookie path /secret/x",
                        setup_command="uv run setup --cookie /secret/x",
                    ),
                    partial=True,
                )
                yield ExternalSearchResult(
                    matches=[],
                    pending_confirmation=[],
                    empty_reason=None,
                    partial=False,
                    cache_status="live",
                    source_statuses=[
                        SourceStatus(
                            provider="guanyu",
                            label="龙湖冠寓",
                            status="unavailable",
                            count=0,
                            message="Cookie path /secret/x",
                            setup_command="uv run setup --cookie /secret/x",
                        )
                    ],
                )
                return
            if self.mode == "fail_then_timeout":
                yield ExternalSourceResult(
                    provider="guanyu",
                    status=SourceStatus(
                        provider="guanyu",
                        label="龙湖冠寓",
                        status="unavailable",
                        count=0,
                        message="diag /secret/dir",
                        setup_command="uv run setup --cookie /secret/dir",
                    ),
                    partial=True,
                )
                raise TimeoutError("fang timed out")
            if self.mode == "ok_empty_then_timeout":
                yield ExternalSourceResult(
                    provider="guanyu",
                    status=SourceStatus(
                        provider="guanyu",
                        label="龙湖冠寓",
                        status="ok",
                        count=0,
                        cache_status="live",
                    ),
                    matches=[],
                    partial=False,
                )
                raise TimeoutError("fang timed out")

            yield ExternalSourceResult(
                provider="guanyu",
                status=SourceStatus(
                    provider="guanyu",
                    label="龙湖冠寓",
                    status="ok",
                    count=1,
                    cache_status="live",
                ),
                matches=[ext_listing],
                partial=False,
            )
            if self.mode == "ok_then_timeout":
                raise TimeoutError("fang timed out")
            if self.mode == "ok_then_source_error":
                raise ListingSourceError(
                    "source_auth_required",
                    "cookie missing at C:\\secret\\cookie.json; run uv run secret",
                    401,
                )
            if self.mode == "ok_then_missing_summary":
                return

    def _run(mode: str):
        reg = ToolRegistry()
        register_search_tools(
            reg, db_settings=active_db, platform_search=_FaultyPlatform(mode)
        )
        tool = reg.get("search_listings")
        assert tool is not None and tool.contextual_handler is not None
        return tool.contextual_handler({"scope": "platform"}, _dummy_context())

    # A. Success from guanyu preserved when fang times out.
    res_to = _run("ok_then_timeout")
    assert res_to.is_error is False
    data_to = json.loads(res_to.model_content)
    assert data_to["partial"] is True
    assert [m["id"] for m in data_to["matches"]] == ["plat_ok_1"]
    assert data_to["stats"]["stats_scope"] == "partial_query_page"
    assert data_to["partial_failures"][0]["code"] == "source_timeout"
    assert any("source_timeout" in w for w in data_to["warnings"])
    assert any("fang" in w for w in data_to["warnings"])

    # B. Success from guanyu preserved when fang raises ListingSourceError; raw path redacted.
    res_err = _run("ok_then_source_error")
    assert res_err.is_error is False
    data_err = json.loads(res_err.model_content)
    assert data_err["partial"] is True
    assert [m["id"] for m in data_err["matches"]] == ["plat_ok_1"]
    assert data_err["partial_failures"][0]["code"] == "source_auth_required"
    assert "C:\\secret\\cookie.json" not in res_err.model_content
    assert "uv run secret" not in res_err.model_content
    assert res_err.details is not None
    assert res_err.details["partial_failures"] == data_err["partial_failures"]
    assert "message" not in data_err["partial_failures"][0]
    assert res_err.structured is not None
    raw_failures = res_err.structured["partial_failures"]
    assert isinstance(raw_failures, list)
    assert "C:\\secret\\cookie.json" in str(raw_failures[0]["message"])

    # C. Missing final ExternalSearchResult marks partial=True and keeps records.
    res_ms = _run("ok_then_missing_summary")
    assert res_ms.is_error is False
    data_ms = json.loads(res_ms.model_content)
    assert data_ms["partial"] is True
    assert [m["id"] for m in data_ms["matches"]] == ["plat_ok_1"]
    assert data_ms["stats"]["stats_scope"] == "partial_query_page"
    assert any("未返回最终汇总" in w for w in data_ms["warnings"])

    # D. Empty stream without any source status or summary fails explicitly.
    res_empty = _run("empty_stream")
    assert res_empty.is_error is True
    assert json.loads(res_empty.model_content)["error_code"] == "source_incomplete"

    # E. All sources unavailable with zero records fails explicitly and redacts host text.
    res_all_u = _run("all_unavailable")
    assert res_all_u.is_error is True
    assert json.loads(res_all_u.model_content)["error_code"] == "source_unavailable"
    assert "/secret/x" not in res_all_u.model_content

    assert "/secret/x" not in str(res_all_u.details)
    assert "/secret/x" in str(res_all_u.structured)

    # F. Truly successful empty source (ok, 0 items) preserved when another times out.
    res_ok0 = _run("ok_empty_then_timeout")
    assert res_ok0.is_error is False
    data_ok0 = json.loads(res_ok0.model_content)
    assert data_ok0["partial"] is True
    assert data_ok0["stats"]["stats_scope"] == "partial_query_page"

    # G. Failed source followed by timeout fails explicitly and redacts setup_command/message.
    res_ft = _run("fail_then_timeout")
    assert res_ft.is_error is True
    assert json.loads(res_ft.model_content)["error_code"] == "source_timeout"
    assert "setup_command" not in res_ft.model_content
    assert "/secret/dir" not in res_ft.model_content


def test_model_channel_allowlists_source_status_and_district_search(tmp_path):
    active_db = _setup_default_workspace(tmp_path, "plat-allowlist.db")
    ext_listing = _make_external_listing("plat_al", "gy_al", rent=3500)
    secret_cmd = "uv run auth --profile /host/profile"
    secret_msg = "diagnostic /host/path"
    private_dest = "私密公司大楼18层"

    class _LeakyMetaPlatform:
        def iter_search(
            self, query: ExternalSearchQuery
        ) -> Iterator[
            ExternalSearchStarted | ExternalSourceResult | ExternalSearchResult
        ]:
            ok_status = SourceStatus(
                provider="guanyu",
                label="龙湖冠寓",
                status="ok",
                count=1,
                cache_status="live",
                message=secret_msg,
                setup_command=secret_cmd,
            )
            auth_status = SourceStatus(
                provider="fang",
                label="房天下",
                status="auth_required",
                count=0,
                message=secret_msg,
                setup_command=secret_cmd,
            )
            district_meta = DistrictSearch(
                mode="district_priority",
                destination_address=private_dest,
                company_district="滨江区",
                adjacent_districts=["西湖区"],
                used_city_fallback=False,
                sort_basis="distance_commute",
                available_districts=["滨江区", "西湖区"],
                effective_districts=["滨江区"],
            )
            yield ExternalSearchStarted(
                city=query.city, providers=["guanyu", "fang"], keyword=query.keyword
            )
            yield ExternalSourceResult(
                provider="guanyu", status=ok_status, matches=[ext_listing]
            )
            yield ExternalSourceResult(
                provider="fang", status=auth_status, partial=True
            )
            yield ExternalSearchResult(
                matches=[ext_listing],
                pending_confirmation=[],
                empty_reason=None,
                partial=True,
                cache_status="live",
                source_statuses=[ok_status, auth_status],
                district_search=district_meta,
            )

    reg = ToolRegistry()
    register_search_tools(
        reg, db_settings=active_db, platform_search=_LeakyMetaPlatform()
    )
    tool = reg.get("search_listings")
    assert tool is not None and tool.contextual_handler is not None
    events: list[tuple[str, dict]] = []
    res = tool.contextual_handler({"scope": "platform"}, _dummy_context(events=events))
    assert res.is_error is False

    # Model channel strips setup_command, raw message, and destination_address in district_search.
    for forbidden in (
        "setup_command",
        secret_cmd,
        secret_msg,
        "/host/profile",
        "/host/path",
        private_dest,
    ):
        assert forbidden not in res.model_content

    model_payload = json.loads(res.model_content)
    fang_status = next(
        s for s in model_payload["source_statuses"] if s["provider"] == "fang"
    )
    assert fang_status["status"] == "auth_required"
    assert "reason" in fang_status
    assert "message" not in fang_status
    assert "setup_command" not in fang_status
    assert model_payload["district_search"] == {
        "mode": "district_priority",
        "company_district": "滨江区",
        "adjacent_districts": ["西湖区"],
        "used_city_fallback": False,
        "sort_basis": "distance_commute",
        "available_districts": ["滨江区", "西湖区"],
        "effective_districts": ["滨江区"],
    }

    assert res.details is not None
    assert res.details["source_statuses"] == model_payload["source_statuses"]
    assert private_dest in json.dumps(res.details, ensure_ascii=False)
    completed_events = [d for s, d in events if s == "source_completed"]
    assert completed_events[1]["source_status"] == fang_status
    assert fang_status["reason"] in completed_events[1]["summary"]
    public = json.dumps([res.details, events], ensure_ascii=False)
    for forbidden in ("setup_command", secret_cmd, secret_msg):
        assert forbidden not in public

    # Host structured channel preserves full records.
    assert res.structured is not None
    structured_json = json.dumps(res.structured, ensure_ascii=False)
    assert secret_cmd in structured_json
    assert secret_msg in structured_json
    assert private_dest in structured_json

    # Item model projection strictly allowlists keys.
    projected = project_item_for_model(
        {
            "id": "x1",
            "title": "房源",
            "monthly_rent_cny": 3500,
            "internal_host_path": "/secret/host",
            "exclusion_reasons": [{"code": "over_budget", "label": "超出预算"}],
        }
    )
    assert "internal_host_path" not in projected
    assert projected["exclusion_reasons"] == [
        {"code": "over_budget", "label": "超出预算"}
    ]


def test_missing_invalid_location_and_exclusion_reason_regression():
    blank_loc = listings.Listing.model_construct(
        id="BLANK_LOC",
        title="空白区位房源",
        city="杭州",
        district="   ",
        monthly_rent_cny=3500,
        min_lease_months=6,
        address="   ",
        source_kind="manual",
        source_name="用户手动录入",
        snapshot_date=date(2026, 12, 1),
        confirmed_fields={},
    )
    records = [
        blank_loc,
        _make_listing(
            "UNKNOWN_LOC", rent=3400, min_lease=6, district="未知", address=None
        ),
        _make_listing(
            "HIST_DIST", rent=3300, min_lease=6, district="江干区", address=None
        ),
    ]
    res = evaluate_listings_search(
        records,
        SearchCriteria(
            city="杭州", max_monthly_rent_cny=4000, lease_months=6, district="滨江"
        ),
    )
    assert res.matches == []
    assert res.empty_reason == "district_unconfirmed"
    pending_by_id = {item["id"]: item for item in res.pending_confirmation}
    assert set(pending_by_id) == {"BLANK_LOC", "UNKNOWN_LOC"}
    for item in pending_by_id.values():
        assert item["district"] is None
        assert item["location_status"] == "missing_address_and_district"
        commute = item["commute"]
        assert isinstance(commute, dict)
        assert commute["status"] == "missing_origin"
        assert item["missing_fields"] == ["district"]
    excl_by_id = {item["id"]: item for item in res.excluded}
    reasons = excl_by_id["HIST_DIST"]["exclusion_reasons"]
    assert isinstance(reasons, list)
    assert reasons[0]["code"] == "district_mismatch"


def test_model_content_short_tags_projection_and_boundaries(tmp_path):
    active_db = _setup_default_workspace(tmp_path, "search-tags.db")
    now = datetime(2026, 12, 16, 4, 0, tzinfo=UTC)

    def _ext(
        listing_id: str,
        ref: str,
        *,
        rent: int = 3500,
        min_lease: int | None = 6,
        title: str = "平台房源",
        tags: list[str] | None = None,
        source_note: str | None = None,
    ) -> listings.Listing:
        return _make_listing(
            listing_id,
            title=title,
            rent=rent,
            min_lease=min_lease,
            address="滨江区江南大道88号私密门牌",
            source_kind="external",
            source_name="龙湖冠寓",
            snapshot_date=date(2026, 12, 16),
            source_note=source_note,
            external_source=listings.ExternalSource(
                provider="guanyu",
                reference=ref,
                url=HttpUrl(f"https://example.com/guanyu/{ref}"),
                queried_at=now,
                rent_from_cny=rent,
                rent_to_cny=rent,
                photo_url=HttpUrl(f"https://example.com/{ref}-photo.jpg"),
                tags=tags or [],
            ),
        )

    plat_cap = _ext(
        "plat_cap",
        "gy_cap",
        rent=3500,
        tags=[
            "  ",
            "新",
            "  独立阳台  ",
            "无阳台",
            "正好十个字符的标签名",
            "超过十个字符的标签名称",
            "朝南",
            "精装",
            "独立阳台",
            "近地铁",
            "押一付一",
        ],
        source_note="仅后台核验备注",
    )
    plat_pending = _ext(
        "plat_pending",
        "gy_pending",
        rent=3400,
        min_lease=None,
        tags=["无阳台", "不可养宠"],
        source_note="房东私下补充备注",
    )
    plat_empty = _ext(
        "plat_empty",
        "gy_empty",
        rent=3600,
        title="含独立阳台标题但无可用标签",
        tags=[" ", "有", "超过十个字符的标签名称"],
        source_note="备注提及独立阳台",
    )
    plat_excluded = _ext(
        "plat_excl",
        "gy_excl",
        rent=4500,
        tags=["独立阳台", "精装"],
    )

    class _TaggedPlatform:
        def iter_search(
            self, query: ExternalSearchQuery
        ) -> Iterator[
            ExternalSearchStarted | ExternalSourceResult | ExternalSearchResult
        ]:
            status = SourceStatus(
                provider="guanyu",
                label="龙湖冠寓",
                status="ok",
                count=4,
                cache_status="live",
            )
            yield ExternalSearchStarted(
                city=query.city, providers=["guanyu"], keyword=query.keyword
            )
            yield ExternalSourceResult(
                provider="guanyu",
                status=status,
                matches=[plat_cap, plat_empty, plat_excluded],
                pending_confirmation=[plat_pending],
            )
            yield ExternalSearchResult(
                matches=[plat_cap, plat_empty, plat_excluded],
                pending_confirmation=[plat_pending],
                empty_reason=None,
                partial=False,
                cache_status="live",
                source_statuses=[status],
            )

    with use_database_settings(active_db, reject_v1=True):
        ws_saved = listings.save_external_listing(
            _ext(
                "ws_saved_seed",
                "ws_gy_1",
                rent=3500,
                title="已保存平台房源",
                tags=["独立阳台", "近地铁"],
            ),
            workspace_id="default",
        )
        ws_manual = listings.import_listing(
            listings.ListingInput(
                title="手动房源无标签",
                city="杭州",
                district="滨江区",
                monthly_rent_cny=3600,
                min_lease_months=6,
                address="滨江区江南大道100号",
            ),
            workspace_id="default",
        )
        ws_excl = listings.save_external_listing(
            _ext(
                "ws_excl_seed",
                "ws_gy_excl",
                rent=4600,
                title="超预算已保存房源",
                tags=["无阳台"],
            ),
            workspace_id="default",
        )

    reg = ToolRegistry()
    register_search_tools(reg, db_settings=active_db, platform_search=_TaggedPlatform())
    tool = reg.get("search_listings")
    assert tool is not None and tool.contextual_handler is not None

    plat_res = tool.contextual_handler({"scope": "platform"}, _dummy_context())
    assert plat_res.is_error is False
    plat_payload = json.loads(plat_res.model_content)
    plat_matches = {item["id"]: item for item in plat_payload["matches"]}
    assert plat_matches["plat_cap"]["tags"] == [
        "独立阳台",
        "无阳台",
        "正好十个字符的标签名",
        "朝南",
        "精装",
        "近地铁",
    ]
    assert "tags" not in plat_matches["plat_empty"]
    assert plat_payload["pending_confirmation"][0]["id"] == "plat_pending"
    assert plat_payload["pending_confirmation"][0]["tags"] == ["无阳台", "不可养宠"]
    assert plat_payload["excluded"][0]["id"] == "plat_excl"
    assert "tags" not in plat_payload["excluded"][0]

    for forbidden in (
        "photo.jpg",
        "https://example.com/",
        "仅后台核验备注",
        "房东私下补充备注",
        "备注提及独立阳台",
        "私密门牌",
        "source_note",
    ):
        assert forbidden not in plat_res.model_content
    assert plat_res.details is not None
    assert "gy_cap-photo.jpg" in json.dumps(plat_res.details, ensure_ascii=False)
    assert plat_res.structured is not None
    platform_snapshots = plat_res.structured["platform_snapshots"]
    assert isinstance(platform_snapshots, dict)
    assert "guanyu:gy_cap" in platform_snapshots

    ws_res = tool.contextual_handler({"scope": "workspace"}, _dummy_context())
    assert ws_res.is_error is False
    ws_payload = json.loads(ws_res.model_content)
    ws_matches = {item["id"]: item for item in ws_payload["matches"]}
    assert ws_matches[ws_saved.id]["tags"] == ["独立阳台", "近地铁"]
    assert "tags" not in ws_matches[ws_manual.id]
    ws_excl_item = next(
        item for item in ws_payload["excluded"] if item["id"] == ws_excl.id
    )
    assert "tags" not in ws_excl_item
