"""Deterministic hard-filtering, full-scope stats, and layered projections for listing search."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from app.db import TransactionCursor
from app.rental.comparison import calculate_costs
from app.rental.districts import normalize_district, resolve_keyword_district
from app.rental.external_search import platform_listing_district
from app.rental.listings import Listing, confirmation_conflicts
from app.rental.search_preferences import excluded_terms, matches_any_term

SearchEmptyReason = Literal[
    "no_source_records",
    "no_city_matches",
    "no_district_matches",
    "all_excluded",
    "all_off_market",
    "quote_conflict",
    "field_conflict",
    "over_budget",
    "lease_unconfirmed",
    "district_unconfirmed",
    "lease_too_short",
]
SearchSortBy = Literal["rent_asc", "rent_desc", "default"]
AvailabilityLabel = Literal["available", "off_market", "unknown"]
LocationStatus = Literal["has_address", "district_only", "missing_address_and_district"]
SourceCoverage = Literal["full_source", "query_page"]
StatsScope = Literal[
    "full_source", "partial_source", "query_page", "partial_query_page"
]
DisplayScope = Literal["all", "page", "query_page", "query_page_slice"]
VerificationStatus = Literal[
    "demo_snapshot_unverified",
    "snapshot_fallback_unverified",
    "quote_conflict",
    "off_market",
    "platform_snapshot",
    "workspace_record",
]
_PLACEHOLDER_DISTRICTS = frozenset(
    {"未知", "暂无", "待定", "待确认", "不详", "无", "不限"}
)


@dataclass(frozen=True)
class SearchCriteria:
    city: str
    max_monthly_rent_cny: int
    lease_months: int
    district: str | None = None
    district_max_rent_overrides: Mapping[str, int] | None = None
    exclude_ids: Sequence[str] = ()
    keyword: str | None = None


@dataclass(frozen=True)
class SearchStats:
    total_candidates_scanned: int
    matched_count: int
    pending_count: int
    excluded_count: int
    cheapest_qualified: dict[str, object] | None
    cheapest_pending: dict[str, object] | None
    scope_coverage: Literal["full", "page"]
    is_partial_page: bool
    page: int
    page_size: int
    has_more: bool
    stats_scope: StatsScope = "full_source"
    display_scope: DisplayScope = "all"
    matched_returned_count: int = 0
    pending_returned_count: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "total_candidates_scanned": self.total_candidates_scanned,
            "matched_count": self.matched_count,
            "pending_count": self.pending_count,
            "excluded_count": self.excluded_count,
            "cheapest_qualified": self.cheapest_qualified,
            "cheapest_pending": self.cheapest_pending,
            "scope_coverage": self.scope_coverage,
            "is_partial_page": self.is_partial_page,
            "page": self.page,
            "page_size": self.page_size,
            "has_more": self.has_more,
            "stats_scope": self.stats_scope,
            "display_scope": self.display_scope,
            "matched_returned_count": self.matched_returned_count,
            "pending_returned_count": self.pending_returned_count,
        }


@dataclass(frozen=True)
class EvaluatedSearchResult:
    all_matches: list[dict[str, object]]
    matches: list[dict[str, object]]
    all_pending: list[dict[str, object]]
    pending_confirmation: list[dict[str, object]]
    excluded: list[dict[str, object]]
    empty_reason: SearchEmptyReason | None
    stats: SearchStats
    warnings: list[str]
    normalized_district: str | None
    normalized_overrides: dict[str, int]


def read_workspace_availability_map(
    cursor: TransactionCursor, workspace_id: str
) -> dict[str, str]:
    """Read current availability statuses for all listings in a workspace (read-only)."""
    cursor.execute(
        """
        SELECT a.listing_id, a.availability_status
        FROM viewing_listing_availability a
        JOIN listings l ON l.id = a.listing_id
        WHERE l.workspace_id = %s
        """,
        (workspace_id,),
    )
    return {
        str(row["listing_id"]): str(row["availability_status"])
        for row in cursor.fetchall()
    }


def normalize_district_overrides(
    city: str, raw: Mapping[str, int] | None
) -> dict[str, int]:
    if not raw:
        return {}
    normalized: dict[str, int] = {}
    for key, budget in raw.items():
        clean_key = key.strip()
        if not clean_key:
            continue
        canonical = normalize_district(city, clean_key) or clean_key
        normalized[canonical] = int(budget)
    return normalized


def _city_key(city: str) -> str:
    return city.strip().removesuffix("市")


def _effective_listing_district(listing: Listing) -> str | None:
    raw_district = (listing.district or "").strip()
    if raw_district and raw_district not in _PLACEHOLDER_DISTRICTS:
        return (
            normalize_district(listing.city, raw_district)
            or resolve_keyword_district(listing.city, raw_district)
            or raw_district
        )
    return platform_listing_district(listing)


def _listing_matches_keyword(listing: Listing, keyword: str) -> bool:
    needle = keyword.strip().casefold()
    if not needle:
        return True
    tags = listing.external_source.tags if listing.external_source else []
    fields = (
        listing.title,
        listing.district or "",
        listing.address or "",
        listing.layout or "",
        listing.source_note or "",
        *tags,
    )
    return any(needle in value.casefold() for value in fields if value)


_LEADING_EXCLUSION_VERB = re.compile(r"^(?:接受|考虑|租|要|允许)\s*")


def _dealbreaker_conflicts(listing: Listing, dealbreakers: Sequence[str]) -> list[str]:
    conflicts: list[str] = []
    for content in dealbreakers:
        raw_terms = excluded_terms(content)
        terms = tuple(
            cleaned
            for term in raw_terms
            if len(cleaned := _LEADING_EXCLUSION_VERB.sub("", term).strip()) > 1
        )
        if not terms:
            cleaned = content.strip()
            terms = (cleaned,) if 1 < len(cleaned) <= 20 else ()
        if terms and matches_any_term(listing, terms):
            conflicts.append(content)
    return conflicts


def _build_commute_payload(
    listing: Listing, location_status: LocationStatus
) -> dict[str, object]:
    source = listing.external_source
    if source is not None and source.commute_status is not None:
        return {
            "status": source.commute_status,
            "duration_seconds": source.transit_duration_seconds,
            "distance_meters": source.distance_meters,
            "coord_precision": source.coord_precision,
        }
    if location_status == "missing_address_and_district":
        return {
            "status": "missing_origin",
            "duration_seconds": None,
            "distance_meters": None,
            "coord_precision": None,
            "reason": "缺少地址与有效区位，未合成坐标或距离",
        }
    if location_status == "district_only":
        return {
            "status": "missing_origin",
            "duration_seconds": None,
            "distance_meters": None,
            "coord_precision": None,
            "reason": "仅有行政区位，缺少详细地址，未估算精确通勤耗时",
        }
    return {
        "status": "not_requested",
        "duration_seconds": None,
        "distance_meters": None,
        "coord_precision": None,
    }


def _verification_info(
    listing: Listing,
    availability_status: AvailabilityLabel,
    conflicts: Sequence[str],
) -> tuple[VerificationStatus, bool, str | None]:
    source = listing.external_source
    snapshot_str = listing.snapshot_date.isoformat()
    if availability_status == "off_market":
        return "off_market", True, "该房源已标记下架，不可新建或改期看房预约"
    if listing.rent_quote_conflict and source is not None:
        return (
            "quote_conflict",
            True,
            (
                f"报价冲突：已确认月租 {listing.monthly_rent_cny} 元，"
                f"平台最新区间 {source.rent_from_cny}-{source.rent_to_cny} 元，请核对"
            ),
        )
    if source is not None and source.snapshot_fallback:
        return (
            "snapshot_fallback_unverified",
            True,
            f"按 {snapshot_str} 查询快照保存，实时核验未命中，在租状态待核实",
        )
    if listing.source_kind == "demo":
        return (
            "demo_snapshot_unverified",
            True,
            f"演示房源历史快照（{snapshot_str}），不代表当前真实在租信息，联系前请先核实",
        )
    if conflicts:
        return (
            "platform_snapshot" if source is not None else "workspace_record",
            True,
            "命中工作区硬性雷区关键词，需进一步核实",
        )
    if source is not None:
        return "platform_snapshot", False, None
    return "workspace_record", False, None


def _project_listing(
    listing: Listing,
    *,
    availability_status: AvailabilityLabel,
    conflicts: list[str],
    missing_fields: list[str] | None = None,
    exclusion_reasons: list[dict[str, str]] | None = None,
) -> dict[str, object]:
    effective_district = _effective_listing_district(listing)
    if listing.address and listing.address.strip():
        location_status: LocationStatus = "has_address"
    elif effective_district:
        location_status = "district_only"
    else:
        location_status = "missing_address_and_district"

    costs = calculate_costs(listing)
    v_status, needs_verification, v_note = _verification_info(
        listing, availability_status, conflicts
    )
    source = listing.external_source
    item: dict[str, object] = {
        "id": listing.id,
        "title": listing.title,
        "city": listing.city,
        "district": effective_district,
        "layout": listing.layout,
        "area_sqm": listing.area_sqm,
        "monthly_rent_cny": listing.monthly_rent_cny,
        "min_lease_months": listing.min_lease_months,
        "source_kind": listing.source_kind,
        "source_name": listing.source_name,
        "snapshot_date": listing.snapshot_date.isoformat(),
        "availability_status": availability_status,
        "verification_status": v_status,
        "needs_verification": needs_verification,
        "verification_note": v_note,
        "rent_quote_conflict": listing.rent_quote_conflict,
        "confirmed_fields": sorted(listing.confirmed_fields.keys()),
        "known_costs": costs.model_dump(),
        "location_status": location_status,
        "commute": _build_commute_payload(listing, location_status),
        "dealbreaker_conflicts": conflicts,
        "source_note": listing.source_note,
    }
    if source is not None:
        item["provider"] = source.provider
        item["reference"] = source.reference
        item["queried_at"] = source.queried_at.isoformat()
        item["rent_range"] = [source.rent_from_cny, source.rent_to_cny]
        item["snapshot_fallback"] = source.snapshot_fallback
        item["match_tier"] = source.match_tier
        item["floor"] = source.floor
        item["tags"] = list(source.tags)
        # UI-only fields stripped by project_item_for_model().
        item["url"] = str(source.url)
        item["photo_url"] = str(source.photo_url) if source.photo_url else None
    if missing_fields is not None:
        item["missing_fields"] = list(missing_fields)
    if exclusion_reasons is not None:
        item["exclusion_reasons"] = list(exclusion_reasons)
    return item


_MODEL_ALLOWED_ITEM_KEYS = frozenset(
    {
        "id",
        "snapshot_id",
        "title",
        "city",
        "district",
        "layout",
        "area_sqm",
        "monthly_rent_cny",
        "min_lease_months",
        "source_kind",
        "source_name",
        "snapshot_date",
        "availability_status",
        "verification_status",
        "needs_verification",
        "verification_note",
        "rent_quote_conflict",
        "confirmed_fields",
        "known_costs",
        "location_status",
        "commute",
        "dealbreaker_conflicts",
        "provider",
        "reference",
        "queried_at",
        "rent_range",
        "snapshot_fallback",
        "match_tier",
        "floor",
        "missing_fields",
        "exclusion_reasons",
    }
)


def project_item_for_model(item: Mapping[str, object]) -> dict[str, object]:
    """Allowlist model-visible fields before sending listing records to the model."""
    return {
        key: value
        for key, value in item.items()
        if key in _MODEL_ALLOWED_ITEM_KEYS and value is not None
    }


def _cheapest_summary(
    items: Sequence[Mapping[str, object]],
    *,
    stats_scope: StatsScope,
    include_missing: bool = False,
) -> dict[str, object] | None:
    if not items:
        return None
    best = min(
        items,
        key=lambda item: (int(str(item["monthly_rent_cny"])), str(item["id"])),
    )
    summary: dict[str, object] = {
        "id": best["id"],
        "title": best["title"],
        "monthly_rent_cny": best["monthly_rent_cny"],
        "district": best.get("district"),
        "snapshot_date": best["snapshot_date"],
        "source_kind": best["source_kind"],
        "stats_scope": stats_scope,
    }
    if include_missing:
        summary["missing_fields"] = best.get("missing_fields", [])
    return summary


def evaluate_listings_search(
    records: Sequence[Listing],
    criteria: SearchCriteria,
    *,
    availability_map: Mapping[str, str] | None = None,
    dealbreakers: Sequence[str] = (),
    sort_by: SearchSortBy = "rent_asc",
    page: int = 1,
    page_size: int = 20,
    apply_keyword_filter: bool = False,
    source_partial: bool = False,
    source_coverage: SourceCoverage = "full_source",
    display_page: int | None = None,
) -> EvaluatedSearchResult:
    """Apply deterministic hard filters, pending classification, and full-scope stats."""
    avail_lookup = availability_map or {}
    norm_city = _city_key(criteria.city)
    norm_district = (
        normalize_district(criteria.city, criteria.district)
        or criteria.district.strip()
        if criteria.district and criteria.district.strip()
        else None
    )
    norm_overrides = normalize_district_overrides(
        criteria.city, criteria.district_max_rent_overrides
    )
    exclude_set = {item.strip() for item in criteria.exclude_ids if item.strip()}

    matches: list[dict[str, object]] = []
    pending: list[dict[str, object]] = []
    excluded: list[dict[str, object]] = []
    warnings: list[str] = []

    city_matched_count = 0
    excluded_in_city_count = 0
    district_matched_count = 0
    after_exclude_count = 0
    after_avail_count = 0
    quote_conflict_count = 0
    field_conflict_count = 0
    within_budget_count = 0

    for listing in records:
        if (
            apply_keyword_filter
            and criteria.keyword
            and not _listing_matches_keyword(listing, criteria.keyword)
        ):
            continue

        raw_avail = avail_lookup.get(listing.id)
        availability_status: AvailabilityLabel = (
            "off_market"
            if raw_avail == "off_market"
            else ("available" if raw_avail == "available" else "unknown")
        )
        conflicts = _dealbreaker_conflicts(listing, dealbreakers)
        effective_district = _effective_listing_district(listing)
        source_ref = (
            listing.external_source.reference if listing.external_source else None
        )

        reasons: list[dict[str, str]] = []
        if listing.id in exclude_set or (source_ref and source_ref in exclude_set):
            if _city_key(listing.city) == norm_city:
                excluded_in_city_count += 1
            reasons.append(
                {
                    "code": "excluded_by_request",
                    "label": "仅本次排除",
                    "detail": "租客要求本次排除该房源（未修改工作区长期条件或预约）",
                }
            )
            excluded.append(
                _project_listing(
                    listing,
                    availability_status=availability_status,
                    conflicts=conflicts,
                    exclusion_reasons=reasons,
                )
            )
            continue

        if _city_key(listing.city) != norm_city:
            reasons.append(
                {
                    "code": "city_mismatch",
                    "label": "城市不匹配",
                    "detail": f"房源位于 {listing.city}，目标城市为 {criteria.city}",
                }
            )
            excluded.append(
                _project_listing(
                    listing,
                    availability_status=availability_status,
                    conflicts=conflicts,
                    exclusion_reasons=reasons,
                )
            )
            continue
        city_matched_count += 1

        if (
            norm_district is not None
            and effective_district is not None
            and effective_district != norm_district
        ):
            reasons.append(
                {
                    "code": "district_mismatch",
                    "label": "行政区不匹配",
                    "detail": f"房源位于 {effective_district}，目标区域为 {norm_district}",
                }
            )
            excluded.append(
                _project_listing(
                    listing,
                    availability_status=availability_status,
                    conflicts=conflicts,
                    exclusion_reasons=reasons,
                )
            )
            continue
        district_matched_count += 1
        after_exclude_count += 1

        if availability_status == "off_market":
            reasons.append(
                {
                    "code": "off_market",
                    "label": "已下架",
                    "detail": "该房源已标记下架，不计入可约合格候选",
                }
            )
            excluded.append(
                _project_listing(
                    listing,
                    availability_status=availability_status,
                    conflicts=conflicts,
                    exclusion_reasons=reasons,
                )
            )
            continue
        after_avail_count += 1

        if listing.rent_quote_conflict:
            quote_conflict_count += 1
            reasons.append(
                {
                    "code": "quote_conflict",
                    "label": "报价冲突",
                    "detail": "已确认月租与来源报价不一致，请核对后再判断是否合格",
                }
            )
            excluded.append(
                _project_listing(
                    listing,
                    availability_status=availability_status,
                    conflicts=conflicts,
                    exclusion_reasons=reasons,
                )
            )
            continue

        if "min_lease_months" in confirmation_conflicts(listing):
            field_conflict_count += 1
            reasons.append(
                {
                    "code": "lease_conflict",
                    "label": "租期冲突",
                    "detail": "已确认最短租期与来源不一致，请核对后再判断是否合格",
                }
            )
            excluded.append(
                _project_listing(
                    listing,
                    availability_status=availability_status,
                    conflicts=conflicts,
                    exclusion_reasons=reasons,
                )
            )
            continue

        applicable_budget = (
            norm_overrides[effective_district]
            if effective_district is not None and effective_district in norm_overrides
            else criteria.max_monthly_rent_cny
        )
        if listing.monthly_rent_cny > applicable_budget:
            budget_note = (
                f"月租 {listing.monthly_rent_cny} 元高于当前预算 {applicable_budget} 元"
            )
            if effective_district in norm_overrides:
                budget_note += f"（{effective_district}临时放宽口径）"
            reasons.append(
                {
                    "code": "over_budget",
                    "label": "超出预算",
                    "detail": budget_note,
                }
            )
            excluded.append(
                _project_listing(
                    listing,
                    availability_status=availability_status,
                    conflicts=conflicts,
                    exclusion_reasons=reasons,
                )
            )
            continue
        within_budget_count += 1

        missing_fields: list[str] = []
        if norm_district is not None and effective_district is None:
            missing_fields.append("district")
        if listing.min_lease_months is None:
            missing_fields.append("min_lease_months")

        if missing_fields:
            pending.append(
                _project_listing(
                    listing,
                    availability_status=availability_status,
                    conflicts=conflicts,
                    missing_fields=missing_fields,
                )
            )
            continue

        assert listing.min_lease_months is not None
        if listing.min_lease_months > criteria.lease_months:
            reasons.append(
                {
                    "code": "lease_too_short",
                    "label": "最短租期不符",
                    "detail": (
                        f"要求至少租 {listing.min_lease_months} 个月，"
                        f"高于计划租期 {criteria.lease_months} 个月"
                    ),
                }
            )
            excluded.append(
                _project_listing(
                    listing,
                    availability_status=availability_status,
                    conflicts=conflicts,
                    exclusion_reasons=reasons,
                )
            )
            continue

        matches.append(
            _project_listing(
                listing,
                availability_status=availability_status,
                conflicts=conflicts,
            )
        )

    if sort_by == "rent_asc":
        matches.sort(
            key=lambda item: (int(str(item["monthly_rent_cny"])), str(item["id"]))
        )
        pending.sort(
            key=lambda item: (int(str(item["monthly_rent_cny"])), str(item["id"]))
        )
    elif sort_by == "rent_desc":
        matches.sort(
            key=lambda item: (-int(str(item["monthly_rent_cny"])), str(item["id"]))
        )
        pending.sort(
            key=lambda item: (-int(str(item["monthly_rent_cny"])), str(item["id"]))
        )

    empty_reason: SearchEmptyReason | None = None
    if not matches:
        if not records:
            empty_reason = "no_source_records"
        elif city_matched_count == 0:
            empty_reason = (
                "all_excluded" if excluded_in_city_count > 0 else "no_city_matches"
            )
        elif district_matched_count == 0:
            empty_reason = "no_district_matches"
        elif after_exclude_count == 0:
            empty_reason = "all_excluded"
        elif after_avail_count == 0:
            empty_reason = "all_off_market"
        elif quote_conflict_count == after_avail_count:
            empty_reason = "quote_conflict"
        elif quote_conflict_count + field_conflict_count == after_avail_count:
            empty_reason = "field_conflict"
        elif within_budget_count == 0:
            empty_reason = "over_budget"
        elif pending:
            has_lease_missing = any(
                isinstance(fields := item.get("missing_fields"), list)
                and "min_lease_months" in fields
                for item in pending
            )
            empty_reason = (
                "lease_unconfirmed" if has_lease_missing else "district_unconfirmed"
            )
        else:
            empty_reason = "lease_too_short"

    safe_page = max(1, page)
    stats_page = max(1, display_page) if display_page is not None else safe_page
    safe_page_size = max(1, page_size)
    start = (safe_page - 1) * safe_page_size
    end = start + safe_page_size
    paged_matches = matches[start:end]
    paged_pending = pending[start:end]
    has_more = end < len(matches) or end < len(pending)
    local_sliced = start > 0 or has_more
    if source_coverage == "query_page":
        stats_scope: StatsScope = (
            "partial_query_page" if source_partial else "query_page"
        )
        display_scope: DisplayScope = (
            "query_page_slice" if local_sliced else "query_page"
        )
    else:
        stats_scope = "partial_source" if source_partial else "full_source"
        display_scope = "page" if local_sliced else "all"
    is_partial_page = source_partial or source_coverage == "query_page" or local_sliced

    if any(
        item.get("verification_status") == "demo_snapshot_unverified"
        for item in matches + pending
    ):
        warnings.append(
            "结果包含演示房源历史快照，不代表当前真实在租状态，联系前请先核实。"
        )
    if any(
        item.get("verification_status") == "snapshot_fallback_unverified"
        for item in matches + pending
    ):
        warnings.append("结果包含实时核验未命中的查询快照，在租状态待核实。")
    if any(item.get("rent_quote_conflict") for item in matches + pending + excluded):
        warnings.append("存在已确认月租与平台最新报价区间不一致的报价冲突，请核对。")
    if any(item.get("dealbreaker_conflicts") for item in matches + pending):
        warnings.append("部分房源命中硬性雷区关键词，需进一步核实。")
    if stats_scope == "query_page":
        warning = (
            f"平台仅返回当前查询页（第 {stats_page} 页）结果，无全站抓全证据；"
            "数量与最低月租仅基于本页已返回记录，不代表平台全量最低价。"
        )
        if local_sliced:
            warning += " 当前展示为本页分页子集。"
        warnings.append(warning)
    elif stats_scope == "partial_query_page":
        warning = (
            f"平台仅返回当前查询页（第 {stats_page} 页）且部分来源失败或未完成，"
            "无全站抓全证据；数量与最低月租仅基于本次成功返回记录，不代表平台全量最低价。"
        )
        if local_sliced:
            warning += " 当前展示为本页分页子集。"
        warnings.append(warning)
    elif stats_scope == "partial_source":
        warning = "当前仅取得局部来源结果，数量与最低月租统计仅覆盖本次已返回记录，不代表全量。"
        if local_sliced:
            warning += " 当前展示为分页子集。"
        warnings.append(warning)
    elif local_sliced:
        warnings.append(
            "当前仅展示分页子集，数量与最低月租统计基于本次已扫描的全部候选。"
        )

    stats = SearchStats(
        total_candidates_scanned=len(records),
        matched_count=len(matches),
        pending_count=len(pending),
        excluded_count=len(excluded),
        cheapest_qualified=_cheapest_summary(matches, stats_scope=stats_scope),
        cheapest_pending=_cheapest_summary(
            pending, stats_scope=stats_scope, include_missing=True
        ),
        scope_coverage="page" if is_partial_page else "full",
        is_partial_page=is_partial_page,
        page=stats_page,
        page_size=safe_page_size,
        has_more=has_more,
        stats_scope=stats_scope,
        display_scope=display_scope,
        matched_returned_count=len(paged_matches),
        pending_returned_count=len(paged_pending),
    )
    return EvaluatedSearchResult(
        all_matches=matches,
        matches=paged_matches,
        all_pending=pending,
        pending_confirmation=paged_pending,
        excluded=excluded,
        empty_reason=empty_reason,
        stats=stats,
        warnings=warnings,
        normalized_district=norm_district,
        normalized_overrides=norm_overrides,
    )
