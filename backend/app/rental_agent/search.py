"""V2 rental search tool adapter, progress emitter, and independent registration entrypoint."""

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.agent_core import (
    PreparedAttachment,
    StoredMessageRecord,
    ToolExecutionContext,
    ToolExecutionResult,
    ToolRegistry,
    ToolSpec,
    build_model_messages,
)
from app.db import DatabaseSettings, connect, use_database_settings
from app.integrations.listing_source_errors import ListingSourceError
from app.integrations.listing_sources import (
    ExternalSearchQuery,
    ExternalSearchResult,
    ExternalSearchStarted,
    ExternalSourceResult,
    get_listing_source_orchestrator,
)
from app.llm import ModelMessage, TextBlock
from app.rental import listings, memories, workspaces
from app.rental.candidate_facts import source_identity
from app.rental.districts import normalize_district
from app.rental.search_service import (
    EvaluatedSearchResult,
    SearchCriteria,
    SearchSortBy,
    evaluate_listings_search,
    normalize_district_overrides,
    project_item_for_model,
    read_workspace_availability_map,
)

SEARCH_LISTINGS_TOOL_NAME = "search_listings"
_MAX_MODEL_EXCLUDED_ITEMS = 25
_MAX_MODEL_TAGS = 6
_MIN_MODEL_TAG_LENGTH = 2
_MAX_MODEL_TAG_LENGTH = 10
_PUBLIC_SOURCE_STATUS_KEYS = frozenset(
    {
        "provider",
        "label",
        "status",
        "count",
        "cache_status",
        "stale",
        "revalidating",
        "updated_at",
    }
)
_SOURCE_STATE_REASONS: dict[str, str] = {
    "auth_required": "需要租客完成平台连接授权",
    "verification_required": "需要租客完成平台验证",
    "unsupported_city": "该来源暂不支持当前城市",
    "unavailable": "该来源当前不可用或查询失败",
}
_SOURCE_STATE_ERROR_CODES: dict[str, str] = {
    "auth_required": "source_auth_required",
    "verification_required": "source_verification_required",
    "unsupported_city": "source_city_unsupported",
    "unavailable": "source_unavailable",
}
_MODEL_DISTRICT_SEARCH_KEYS = frozenset(
    {
        "mode",
        "company_district",
        "adjacent_districts",
        "used_city_fallback",
        "sort_basis",
        "available_districts",
        "effective_districts",
    }
)
_UI_DISTRICT_SEARCH_KEYS = _MODEL_DISTRICT_SEARCH_KEYS | frozenset(
    {"destination_address"}
)
_ERROR_CODE_MESSAGES: dict[str, str] = {
    "source_timeout": "外部平台房源查询超时，请稍后重试。",
    "source_auth_required": "外部平台需要完成平台连接授权后才能查询。",
    "source_verification_required": "外部平台需要完成验证后才能查询。",
    "source_city_unsupported": "当前外部平台暂不支持所选城市。",
    "source_disabled": "当前未启用可用的外部平台房源来源。",
    "source_incomplete": "外部平台查询未返回完整汇总，请稍后重试。",
    "source_unavailable": "外部平台房源来源当前不可用，请稍后重试。",
}


def _public_source_status(raw: Mapping[str, object]) -> dict[str, object]:
    projected = {
        key: raw[key]
        for key in _PUBLIC_SOURCE_STATUS_KEYS
        if key in raw and raw[key] is not None
    }
    state = raw.get("status")
    if isinstance(state, str) and state != "ok":
        projected["reason"] = _SOURCE_STATE_REASONS.get(
            state, "该来源当前不可用或查询失败"
        )
    return projected


def _project_district_search_for_model(raw: Mapping[str, object]) -> dict[str, object]:
    return {
        key: raw[key]
        for key in _MODEL_DISTRICT_SEARCH_KEYS
        if key in raw and raw[key] is not None
    }


def _project_district_search_for_ui(raw: Mapping[str, object]) -> dict[str, object]:
    return {
        key: raw[key]
        for key in _UI_DISTRICT_SEARCH_KEYS
        if key in raw and raw[key] is not None
    }


def _public_partial_failures(
    items: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    return [
        {
            key: item[key]
            for key in ("code", "reason")
            if key in item and item[key] is not None
        }
        for item in items
    ]


def _safe_source_error_message(code: str, fallback: str) -> str:
    return _ERROR_CODE_MESSAGES.get(code, fallback)


def _uniform_failure_code(statuses: Sequence[Mapping[str, object]]) -> str:
    states = {str(s.get("status")) for s in statuses if s.get("status")}
    if len(states) == 1:
        only = next(iter(states))
        return _SOURCE_STATE_ERROR_CODES.get(only, "source_unavailable")
    return "source_unavailable"


class PlatformSearchPort(Protocol):
    def iter_search(
        self, query: ExternalSearchQuery
    ) -> Iterator[
        ExternalSearchStarted | ExternalSourceResult | ExternalSearchResult
    ]: ...


class SearchListingsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scope: Literal["workspace", "platform"]
    city: str | None = None
    max_monthly_rent_cny: int | None = Field(default=None, strict=True, gt=0)
    lease_months: int | None = Field(default=None, strict=True, gt=0)
    district: str | None = None
    district_max_rent_overrides: dict[str, int] | None = None
    keyword: str | None = None
    exclude_ids: list[str] = Field(default_factory=list)
    sort_by: SearchSortBy = "rent_asc"
    page: int = Field(default=1, strict=True, ge=1, le=5)
    page_size: int = Field(default=20, strict=True, ge=1, le=50)
    providers: list[listings.ExternalProvider] | None = None
    destination_address: str | None = None
    skip_district_priority: bool = False
    refresh: bool = False


SEARCH_LISTINGS_SCHEMA: dict[str, object] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["scope"],
    "properties": {
        "scope": {
            "type": "string",
            "enum": ["workspace", "platform"],
            "description": "沿用最近明确来源，单改条件不扩源，明确双源分查。",
        },
        "city": {"type": "string", "description": "临时城市，省略用长期条件。"},
        "max_monthly_rent_cny": {
            "type": "integer",
            "minimum": 1,
            "description": "临时月租上限（不改长期条件；续用须重传，恢复则省略）。",
        },
        "lease_months": {
            "type": "integer",
            "minimum": 1,
            "description": "临时租期（月），省略用长期条件。",
        },
        "district": {"type": "string", "description": "限定行政区。"},
        "district_max_rent_overrides": {
            "type": "object",
            "additionalProperties": {"type": "integer", "minimum": 1},
            "description": '按区临时月租上限，如 {"滨江": 4500}，其余区用基础上限。',
        },
        "keyword": {
            "type": "string",
            "description": "明确文本包含或地铁/商圈；软体验不用。工作区多字段匹配，名称核标题；平台交来源。",
        },
        "exclude_ids": {
            "type": "array",
            "items": {"type": "string"},
            "description": "仅本次排除的房源 ID 或平台 reference；耗尽无新房时如实答，可回指同源同条件已展项。",
        },
        "sort_by": {
            "type": "string",
            "enum": ["rent_asc", "rent_desc", "default"],
            "default": "rent_asc",
        },
        "page": {"type": "integer", "minimum": 1, "maximum": 5, "default": 1},
        "page_size": {"type": "integer", "minimum": 1, "maximum": 50, "default": 20},
        "providers": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": ["guanyu", "fang", "wellcee", "anjuke", "beike", "lianjia"],
            },
        },
        "destination_address": {"type": "string"},
        "skip_district_priority": {"type": "boolean", "default": False},
        "refresh": {"type": "boolean", "default": False},
    },
}


def _error_result(
    code: str,
    message: str,
    *,
    scope: str | None = None,
    structured_message: str | None = None,
    extra: Mapping[str, object] | None = None,
    public_extra: Mapping[str, object] | None = None,
    structured_extra: Mapping[str, object] | None = None,
) -> ToolExecutionResult:
    base_payload: dict[str, object] = {
        "error_code": code,
        **({"scope": scope} if scope is not None else {}),
        **(dict(extra) if extra else {}),
    }
    model_payload: dict[str, object] = {
        **base_payload,
        "message": message,
        **(dict(public_extra) if public_extra else {}),
    }
    details_payload: dict[str, object] = {
        "status": "failed",
        "summary": message,
        **base_payload,
        "message": message,
        **(dict(public_extra) if public_extra else {}),
    }
    structured_payload: dict[str, object] = {
        "status": "failed",
        **base_payload,
        "message": structured_message or message,
        **(dict(structured_extra) if structured_extra else {}),
    }
    return ToolExecutionResult(
        model_content=json.dumps(model_payload, ensure_ascii=False),
        details=details_payload,
        structured=structured_payload,
        is_error=True,
    )


def _read_workspace_defaults(
    db_settings: DatabaseSettings, workspace_id: str
) -> tuple[workspaces.Workspace, list[str], list[listings.Listing], dict[str, str]]:
    with (
        use_database_settings(db_settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        ws_row = workspaces.require_workspace(cursor, workspace_id)
        ws = workspaces.row_to_workspace(
            ws_row | {"session_count": 0, "listing_count": 0, "pending_count": 0}
        )
        mems = memories._read_memories(cursor, workspace_id)
        dealbreakers = [m.content for m in mems if m.category == "dealbreaker"]
        records = listings.read_listings(cursor, None, workspace_id=workspace_id)
        avail_map = read_workspace_availability_map(cursor, workspace_id)
        return ws, dealbreakers, records, avail_map


def _build_applied_criteria(
    ws: workspaces.Workspace,
    args: SearchListingsArgs,
    *,
    effective_city: str,
    effective_max_rent: int,
    effective_lease: int,
    effective_dest: str | None,
    norm_district: str | None,
    norm_overrides: dict[str, int],
) -> dict[str, object]:
    long_term = {
        "city": ws.city,
        "max_monthly_rent_cny": ws.max_monthly_rent_cny,
        "lease_months": ws.lease_months,
        "destination_address": ws.destination_address,
    }
    effective = {
        "city": effective_city,
        "max_monthly_rent_cny": effective_max_rent,
        "lease_months": effective_lease,
        "district": norm_district,
        "district_max_rent_overrides": norm_overrides,
        "exclude_ids": list(
            dict.fromkeys(i.strip() for i in args.exclude_ids if i.strip())
        ),
        "keyword": args.keyword,
        "destination_address": effective_dest,
        "page": args.page,
        "page_size": args.page_size,
        "sort_by": args.sort_by,
    }
    temporary_overrides: dict[str, object] = {}
    if effective_city != ws.city:
        temporary_overrides["city"] = effective_city
    if effective_max_rent != ws.max_monthly_rent_cny:
        temporary_overrides["max_monthly_rent_cny"] = effective_max_rent
    if effective_lease != ws.lease_months:
        temporary_overrides["lease_months"] = effective_lease
    if norm_district is not None:
        temporary_overrides["district"] = norm_district
    if norm_overrides:
        temporary_overrides["district_max_rent_overrides"] = norm_overrides
    if effective["exclude_ids"]:
        temporary_overrides["exclude_ids"] = effective["exclude_ids"]
    if effective_dest != ws.destination_address:
        temporary_overrides["destination_address"] = effective_dest
    return {
        "long_term": long_term,
        "effective": effective,
        "temporary_overrides": temporary_overrides,
    }


def _platform_query_budget(
    base_budget: int,
    norm_district: str | None,
    norm_overrides: Mapping[str, int],
) -> int:
    if not norm_overrides:
        return base_budget
    if norm_district is not None and norm_district in norm_overrides:
        return max(base_budget, norm_overrides[norm_district])
    return max(base_budget, *norm_overrides.values())


def _record_binding_key(rec: listings.Listing) -> tuple[object, ...]:
    source = rec.external_source
    assert source is not None
    return (
        rec.id,
        source.provider,
        source.reference,
        str(source.url),
        rec.monthly_rent_cny,
        source.queried_at.isoformat(),
        rec.snapshot_date.isoformat(),
        rec.title,
        rec.min_lease_months,
        source.rent_from_cny,
        source.rent_to_cny,
    )


def _item_binding_key(item: Mapping[str, object]) -> tuple[object, ...] | None:
    item_id = item.get("id")
    provider = item.get("provider")
    reference = item.get("reference")
    url = item.get("url")
    rent = item.get("monthly_rent_cny")
    queried_at = item.get("queried_at")
    snapshot_date = item.get("snapshot_date")
    title = item.get("title")
    rent_range = item.get("rent_range")
    if (
        not isinstance(item_id, str)
        or not isinstance(provider, str)
        or not isinstance(reference, str)
        or not isinstance(url, str)
        or not isinstance(rent, int)
        or isinstance(rent, bool)
        or not isinstance(queried_at, str)
        or not isinstance(snapshot_date, str)
        or not isinstance(title, str)
        or not isinstance(rent_range, (list, tuple))
        or len(rent_range) != 2
    ):
        return None
    return (
        item_id,
        provider,
        reference,
        url,
        rent,
        queried_at,
        snapshot_date,
        title,
        item.get("min_lease_months"),
        rent_range[0],
        rent_range[1],
    )


def _normalize_model_tags(raw_tags: object) -> list[str]:
    """Keep up to 6 existing short tags (2-10 chars) without truncation or filtering negations."""
    if not isinstance(raw_tags, Sequence) or isinstance(
        raw_tags, (str, bytes, bytearray)
    ):
        return []
    tags: list[str] = []
    seen: set[str] = set()
    for raw in raw_tags:
        if not isinstance(raw, str):
            continue
        tag = raw.strip()
        if not (_MIN_MODEL_TAG_LENGTH <= len(tag) <= _MAX_MODEL_TAG_LENGTH):
            continue
        key = tag.casefold()
        if key in seen:
            continue
        seen.add(key)
        tags.append(tag)
        if len(tags) == _MAX_MODEL_TAGS:
            break
    return tags


def _project_items_for_model(
    items: Sequence[Mapping[str, object]],
    saved_keys: set[tuple[str, str, str]],
) -> tuple[list[dict[str, object]], bool]:
    projected: list[dict[str, object]] = []
    has_saved = False
    for item in items:
        model_item = project_item_for_model(item)
        tags = _normalize_model_tags(item.get("tags"))
        if tags:
            model_item["tags"] = tags
        provider, reference, url = (
            item.get("provider"),
            item.get("reference"),
            item.get("url"),
        )
        if (
            saved_keys
            and isinstance(provider, str)
            and isinstance(reference, str)
            and isinstance(url, str)
            and (provider, reference, url) in saved_keys
        ):
            model_item["already_in_workspace"] = True
            has_saved = True
        projected.append(model_item)
    return projected, has_saved


def _model_search_warnings(
    base_warnings: Sequence[str],
    *,
    applied_criteria: Mapping[str, object],
    evaluated: EvaluatedSearchResult,
    has_saved_in_platform: bool,
) -> list[str]:
    extra: list[str] = []
    effective = applied_criteria.get("effective")
    has_excludes = isinstance(effective, Mapping) and bool(effective.get("exclude_ids"))
    if (
        has_excludes
        and evaluated.stats.stats_scope == "full_source"
        and evaluated.stats.matched_count == 0
        and evaluated.empty_reason == "all_excluded"
    ):
        extra.append(
            "排除指定房源后当前来源无更多新合格项，请如实答（仅在历史有同来源同条件已展示合格项时才可回指），勿扩源或删 exclude_ids 重查。"
        )
    if has_saved_in_platform:
        extra.append(
            "部分平台房源已在工作区候选中（already_in_workspace=true），勿重复建议保存。"
        )
    return list(dict.fromkeys([*base_warnings, *extra]))


def _build_model_search_payload(
    *,
    scope: Literal["workspace", "platform"],
    source_label: str,
    applied_criteria: dict[str, object],
    evaluated: EvaluatedSearchResult,
    stats_dict: dict[str, object],
    public_matches: Sequence[Mapping[str, object]],
    public_pending: Sequence[Mapping[str, object]],
    all_warnings: Sequence[str],
    workspace_records: Sequence[listings.Listing],
    partial: bool,
    cache_status: str | None,
    source_statuses: Sequence[Mapping[str, object]],
    district_search: Mapping[str, object] | None,
    partial_failures: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    saved_keys = (
        {key for rec in workspace_records if (key := source_identity(rec)) is not None}
        if scope == "platform"
        else set()
    )
    model_matches, saved_m = _project_items_for_model(public_matches, saved_keys)
    model_pending, saved_p = _project_items_for_model(public_pending, saved_keys)
    model_excluded = [
        project_item_for_model(item)
        for item in evaluated.excluded[:_MAX_MODEL_EXCLUDED_ITEMS]
    ]
    warnings = _model_search_warnings(
        all_warnings,
        applied_criteria=applied_criteria,
        evaluated=evaluated,
        has_saved_in_platform=saved_m or saved_p,
    )
    model_payload: dict[str, object] = {
        "scope": scope,
        "source_label": source_label,
        "applied_criteria": applied_criteria,
        "empty_reason": evaluated.empty_reason,
        "partial": partial,
        "stats": stats_dict,
        "matches": model_matches,
        "pending_confirmation": model_pending,
        "excluded": model_excluded,
        "excluded_truncated": len(evaluated.excluded) > _MAX_MODEL_EXCLUDED_ITEMS,
        "warnings": warnings,
    }
    if cache_status is not None:
        model_payload["cache_status"] = cache_status
    if source_statuses:
        model_payload["source_statuses"] = [
            _public_source_status(status) for status in source_statuses
        ]
    if district_search is not None:
        model_payload["district_search"] = _project_district_search_for_model(
            district_search
        )
    if partial_failures:
        model_payload["partial_failures"] = _public_partial_failures(partial_failures)
    effective = applied_criteria["effective"]
    if scope == "platform":
        warnings.append(
            "平台仅返回本次查询页；未返回不证明上下架或仍在租，旧报价可与本次上限比较。"
        )
        if isinstance(effective, Mapping) and effective.get("keyword"):
            warnings.append("平台关键词交来源查询，返回项未作本地字面过滤。")
    elif isinstance(effective, Mapping) and effective.get("keyword"):
        warnings.append(
            "工作区关键词按标题、区、地址、户型、备注和标签文本匹配，不能证明体验。"
        )
    return model_payload


def _package_search_result(
    *,
    scope: Literal["workspace", "platform"],
    workspace_id: str,
    applied_criteria: dict[str, object],
    evaluated,
    source_records: Sequence[listings.Listing],
    workspace_records: Sequence[listings.Listing] = (),
    partial: bool = False,
    cache_status: str | None = None,
    source_statuses: Sequence[Mapping[str, object]] = (),
    district_search: Mapping[str, object] | None = None,
    partial_failures: Sequence[Mapping[str, object]] = (),
    extra_warnings: Sequence[str] = (),
) -> ToolExecutionResult:
    source_label = "工作区候选房源" if scope == "workspace" else "外部平台房源"
    stats_dict = evaluated.stats.to_dict()
    platform_snapshots: dict[str, object] = {}
    platform_snapshots_by_id: dict[str, object] = {}
    ambiguous_snapshot_detected = False
    if scope == "platform":
        records_by_binding: dict[tuple[object, ...], dict[str, dict[str, object]]] = {}
        snapshots_by_ref: dict[str, dict[str, dict[str, object]]] = {}
        for rec in source_records:
            if rec.external_source is None:
                continue
            snapshot = rec.model_dump(mode="json")
            sid = listings.compute_snapshot_id(workspace_id, snapshot)
            records_by_binding.setdefault(_record_binding_key(rec), {})[sid] = snapshot
            ref_key = f"{rec.external_source.provider}:{rec.external_source.reference}"
            snapshots_by_ref.setdefault(ref_key, {})[sid] = snapshot
        for ref_key, sid_map in snapshots_by_ref.items():
            if len(sid_map) == 1:
                platform_snapshots[ref_key] = next(iter(sid_map.values()))

        def _attach_snapshot_ids(
            items: Sequence[dict[str, object]],
        ) -> list[dict[str, object]]:
            nonlocal ambiguous_snapshot_detected
            enriched: list[dict[str, object]] = []
            for item in items:
                bind_key = _item_binding_key(item)
                candidates = (
                    records_by_binding.get(bind_key, {}) if bind_key is not None else {}
                )
                if len(candidates) == 1:
                    sid, snapshot = next(iter(candidates.items()))
                    platform_snapshots_by_id[sid] = snapshot
                    enriched.append({**item, "snapshot_id": sid})
                else:
                    if len(candidates) > 1:
                        ambiguous_snapshot_detected = True
                    enriched.append(dict(item))
            return enriched

        public_matches = _attach_snapshot_ids(evaluated.matches)
        public_pending = _attach_snapshot_ids(evaluated.pending_confirmation)
    else:
        public_matches = list(evaluated.matches)
        public_pending = list(evaluated.pending_confirmation)

    warning_items = [*evaluated.warnings, *extra_warnings]
    if ambiguous_snapshot_detected:
        warning_items.append(
            "部分平台房源存在快照绑定歧义，已拒绝关联 snapshot_id（不可直接批量保存）。"
        )
    all_warnings = list(dict.fromkeys(warning_items))
    model_payload = _build_model_search_payload(
        scope=scope,
        source_label=source_label,
        applied_criteria=applied_criteria,
        evaluated=evaluated,
        stats_dict=stats_dict,
        public_matches=public_matches,
        public_pending=public_pending,
        all_warnings=all_warnings,
        workspace_records=workspace_records,
        partial=partial,
        cache_status=cache_status,
        source_statuses=source_statuses,
        district_search=district_search,
        partial_failures=partial_failures,
    )

    summary = (
        f"{source_label}：合格 {evaluated.stats.matched_count} 套，"
        f"待补全 {evaluated.stats.pending_count} 套，"
        f"排除 {evaluated.stats.excluded_count} 套"
    )
    if scope == "platform":
        if partial:
            summary += f"（第 {evaluated.stats.page} 页，部分来源结果）"
        else:
            summary += f"（第 {evaluated.stats.page} 页，仅当前查询页）"
    elif evaluated.stats.display_scope == "page":
        summary += (
            f"（已扫描全部 {evaluated.stats.total_candidates_scanned} 套，"
            f"当前展示第 {evaluated.stats.page} 页）"
        )

    details_payload: dict[str, object] = {
        "scope": scope,
        "source_label": source_label,
        "summary": summary,
        "applied_criteria": applied_criteria,
        "empty_reason": evaluated.empty_reason,
        "partial": partial,
        "stats": stats_dict,
        "matches": public_matches,
        "pending_confirmation": public_pending,
        "excluded": list(evaluated.excluded),
        "warnings": all_warnings,
    }
    if cache_status is not None:
        details_payload["cache_status"] = cache_status
    if source_statuses:
        details_payload["source_statuses"] = [
            _public_source_status(status) for status in source_statuses
        ]
    if district_search is not None:
        details_payload["district_search"] = _project_district_search_for_ui(
            district_search
        )
    if partial_failures:
        details_payload["partial_failures"] = _public_partial_failures(partial_failures)

    structured_payload: dict[str, object] = {
        "scope": scope,
        "workspace_id": workspace_id,
        "applied_criteria": applied_criteria,
        "empty_reason": evaluated.empty_reason,
        "partial": partial,
        "stats": stats_dict,
        "match_ids": [item["id"] for item in evaluated.all_matches],
        "pending_ids": [item["id"] for item in evaluated.all_pending],
        "excluded_ids": [item["id"] for item in evaluated.excluded],
        "source_statuses": [dict(status) for status in source_statuses],
        "platform_snapshots": platform_snapshots,
        **(
            {"platform_snapshots_by_id": platform_snapshots_by_id}
            if scope == "platform"
            else {}
        ),
    }
    if district_search is not None:
        structured_payload["district_search"] = dict(district_search)
    if partial_failures:
        structured_payload["partial_failures"] = [
            dict(item) for item in partial_failures
        ]
    return ToolExecutionResult(
        model_content=json.dumps(model_payload, ensure_ascii=False),
        details=details_payload,
        structured=structured_payload,
        is_error=False,
    )


_SEARCH_LISTINGS_DESCRIPTION = (
    "搜索房源，沿用最近明确来源，单改条件不扩源，明确双源并查。"
    "providers 选平台，skip_district_priority=true 启用全城策略，两者独立。全城省略 district，传入仍筛。"
    "临时条件与 exclude_ids 仅本次有效；续用须重传，恢复则省略。"
    "统计按工作区或平台本次返回项，单页不推全量或上下架变化。"
)


def _merge_platform_empty_reason(evaluated, final_event: ExternalSearchResult | None):
    if (
        evaluated.empty_reason == "no_source_records"
        and final_event is not None
        and final_event.empty_reason is not None
    ):
        return replace(evaluated, empty_reason=final_event.empty_reason)  # type: ignore[arg-type]
    return evaluated


def build_search_listings_tool(
    *,
    db_settings: DatabaseSettings,
    platform_search: PlatformSearchPort | None = None,
) -> ToolSpec:
    """Create the consolidated read-only search_listings tool (workspace | platform)."""

    def handler(
        raw_args: dict[str, object], context: ToolExecutionContext
    ) -> ToolExecutionResult:
        try:
            args = SearchListingsArgs.model_validate(raw_args)
        except ValidationError:
            return _error_result(
                "invalid_search_arguments",
                "scope 必须显式指定为 'workspace' 或 'platform'，请检查筛选参数后重试；同时查询两类来源请分别发起两次调用。",
            )

        try:
            ws, dealbreakers, ws_records, avail_map = _read_workspace_defaults(
                db_settings, context.scope_id
            )
        except workspaces.WorkspaceError as error:
            return _error_result(error.code, str(error), scope=args.scope)

        effective_city = (args.city or ws.city or "").strip() or None
        effective_max_rent = (
            args.max_monthly_rent_cny
            if args.max_monthly_rent_cny is not None
            else ws.max_monthly_rent_cny
        )
        effective_lease = (
            args.lease_months if args.lease_months is not None else ws.lease_months
        )
        effective_dest = (
            args.destination_address
            if args.destination_address is not None
            else ws.destination_address
        )

        missing_criteria: list[str] = []
        if not effective_city:
            missing_criteria.append("city")
        if effective_max_rent is None:
            missing_criteria.append("max_monthly_rent_cny")
        if effective_lease is None:
            missing_criteria.append("lease_months")
        if missing_criteria:
            return _error_result(
                "missing_search_criteria",
                f"缺少必需找房条件：{', '.join(missing_criteria)}，请补充城市、月租预算上限与计划租期。",
                scope=args.scope,
                extra={"missing_fields": missing_criteria},
            )

        assert (
            effective_city is not None
            and effective_max_rent is not None
            and effective_lease is not None
        )
        if args.district_max_rent_overrides:
            for k, v in args.district_max_rent_overrides.items():
                if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
                    return _error_result(
                        "invalid_search_arguments",
                        f"行政区预算覆盖 {k!r} 必须为正整数。",
                        scope=args.scope,
                    )

        norm_overrides = normalize_district_overrides(
            effective_city, args.district_max_rent_overrides
        )
        norm_district = (
            normalize_district(effective_city, args.district) or args.district.strip()
            if args.district and args.district.strip()
            else None
        )
        criteria = SearchCriteria(
            city=effective_city,
            max_monthly_rent_cny=effective_max_rent,
            lease_months=effective_lease,
            district=norm_district,
            district_max_rent_overrides=norm_overrides,
            exclude_ids=args.exclude_ids,
            keyword=args.keyword,
        )

        if args.scope == "workspace":
            context.report_progress(
                "workspace_search",
                {
                    "summary": f"正在全量筛选工作区候选房源（共 {len(ws_records)} 套）",
                    "scope": "workspace",
                    "candidate_count": len(ws_records),
                },
            )
            evaluated = evaluate_listings_search(
                ws_records,
                criteria,
                availability_map=avail_map,
                dealbreakers=dealbreakers,
                sort_by=args.sort_by,
                page=args.page,
                page_size=args.page_size,
                apply_keyword_filter=True,
            )
            applied = _build_applied_criteria(
                ws,
                args,
                effective_city=effective_city,
                effective_max_rent=effective_max_rent,
                effective_lease=effective_lease,
                effective_dest=effective_dest,
                norm_district=evaluated.normalized_district,
                norm_overrides=evaluated.normalized_overrides,
            )
            return _package_search_result(
                scope="workspace",
                workspace_id=context.scope_id,
                applied_criteria=applied,
                evaluated=evaluated,
                source_records=ws_records,
            )

        # scope == "platform"
        orchestrator = (
            platform_search
            if platform_search is not None
            else get_listing_source_orchestrator()
        )
        query_budget = _platform_query_budget(
            effective_max_rent, norm_district, norm_overrides
        )
        # Resolve canonical district name when district is provided.
        query = ExternalSearchQuery(
            city=effective_city,
            max_monthly_rent_cny=query_budget,
            lease_months=effective_lease,
            refresh=args.refresh,
            providers=args.providers,
            keyword=args.keyword,
            page=args.page,
            destination_address=effective_dest,
            target_district=args.district,
            skip_district_priority=args.skip_district_priority,
        )
        final_event: ExternalSearchResult | None = None
        source_records_by_provider: dict[str, list[listings.Listing]] = {}
        final_records: list[listings.Listing] | None = None
        started_providers: list[str] = []
        status_by_provider: dict[str, dict[str, object]] = {}
        any_source_partial = False
        interruption_error: tuple[str, str, str] | None = None
        try:
            for event in orchestrator.iter_search(query):
                if context.cancel_event.is_set():
                    return _error_result(
                        "cancelled",
                        "平台查询已停止。",
                        scope="platform",
                    )
                if isinstance(event, ExternalSearchStarted):
                    for provider in event.providers:
                        if provider not in started_providers:
                            started_providers.append(provider)
                    context.report_progress(
                        "source_started",
                        {
                            "summary": f"正在查询外部平台房源（{event.city}）",
                            "scope": "platform",
                            "city": event.city,
                            "providers": list(event.providers),
                            "keyword": event.keyword,
                        },
                    )
                elif isinstance(event, ExternalSourceResult):
                    status_dump = event.status.model_dump(mode="json")
                    status_by_provider[event.provider] = status_dump
                    any_source_partial = any_source_partial or bool(event.partial)
                    source_records_by_provider[event.provider] = [
                        *event.matches,
                        *event.pending_confirmation,
                    ]
                    ui_status = _public_source_status(status_dump)
                    context.report_progress(
                        "source_completed",
                        {
                            "summary": (
                                f"{event.status.label} 返回 {event.status.count} 套"
                                if event.status.status == "ok"
                                else f"{event.status.label} 查询异常：{ui_status['reason']}"
                            ),
                            "scope": "platform",
                            "provider": event.provider,
                            "source_status": ui_status,
                        },
                    )
                elif isinstance(event, ExternalSearchResult):
                    final_event = event
                    for status in event.source_statuses:
                        status_by_provider[status.provider] = status.model_dump(
                            mode="json"
                        )
                    final_records = [*event.matches, *event.pending_confirmation]
        except TimeoutError:
            interruption_error = (
                "source_timeout",
                _safe_source_error_message(
                    "source_timeout", "外部平台房源查询超时，请稍后重试。"
                ),
                "外部平台房源查询超时，请稍后重试。",
            )
        except ListingSourceError as error:
            interruption_error = (
                error.code,
                _safe_source_error_message(
                    error.code, "外部平台房源查询失败，请稍后重试。"
                ),
                str(error),
            )

        merged_records = (
            final_records
            if final_records is not None
            else [rec for recs in source_records_by_provider.values() for rec in recs]
        )
        merged_statuses = list(status_by_provider.values())
        missing_providers = [
            provider
            for provider in started_providers
            if provider not in status_by_provider
        ]
        failed_providers = [
            str(status.get("provider"))
            for status in merged_statuses
            if status.get("status") != "ok" and status.get("provider")
        ]
        has_ok_source = any(status.get("status") == "ok" for status in merged_statuses)
        has_failed_source = bool(failed_providers)
        missing_final_summary = final_event is None
        has_usable_result = has_ok_source or bool(merged_records)

        if interruption_error is not None and not has_usable_result:
            err_code, model_err_msg, raw_err_msg = interruption_error
            return _error_result(
                err_code,
                model_err_msg,
                scope="platform",
                structured_message=raw_err_msg,
                public_extra={
                    "source_statuses": [
                        _public_source_status(s) for s in merged_statuses
                    ]
                },
                structured_extra={"source_statuses": merged_statuses},
            )
        if missing_final_summary and not has_usable_result:
            err_code = (
                _uniform_failure_code(merged_statuses)
                if merged_statuses
                else "source_incomplete"
            )
            model_err_msg = _safe_source_error_message(
                err_code, "外部平台查询未返回完整汇总，请稍后重试。"
            )
            return _error_result(
                err_code,
                model_err_msg,
                scope="platform",
                public_extra={
                    "source_statuses": [
                        _public_source_status(s) for s in merged_statuses
                    ]
                },
                structured_extra={"source_statuses": merged_statuses},
            )
        if merged_statuses and not has_usable_result:
            err_code = _uniform_failure_code(merged_statuses)
            model_err_msg = _safe_source_error_message(
                err_code, "外部平台房源来源当前不可用，请稍后重试。"
            )
            return _error_result(
                err_code,
                model_err_msg,
                scope="platform",
                public_extra={
                    "source_statuses": [
                        _public_source_status(s) for s in merged_statuses
                    ]
                },
                structured_extra={"source_statuses": merged_statuses},
            )

        partial_failures: list[dict[str, object]] = []
        extra_warnings: list[str] = []
        if interruption_error is not None:
            err_code, model_err_msg, raw_err_msg = interruption_error
            partial_failures.append(
                {
                    "code": err_code,
                    "reason": model_err_msg,
                    "message": raw_err_msg,
                }
            )
            extra_warnings.append(
                f"部分平台来源查询中断（{err_code}）：{model_err_msg}"
            )
        if missing_final_summary:
            extra_warnings.append(
                "平台查询流未返回最终汇总，当前仅保留已返回的局部来源结果。"
            )
        if missing_providers:
            extra_warnings.append(
                f"以下平台来源未返回状态：{', '.join(missing_providers)}。"
            )
        if failed_providers:
            extra_warnings.append(
                f"以下平台来源查询失败或不可用：{', '.join(failed_providers)}。"
            )

        partial = (
            (bool(final_event.partial) if final_event is not None else True)
            or any_source_partial
            or has_failed_source
            or bool(missing_providers)
            or interruption_error is not None
            or missing_final_summary
        )
        cache_status = final_event.cache_status if final_event is not None else None
        district_meta = (
            final_event.district_search.model_dump(mode="json")
            if final_event is not None and final_event.district_search is not None
            else None
        )

        evaluated = evaluate_listings_search(
            merged_records,
            criteria,
            availability_map=avail_map,
            dealbreakers=dealbreakers,
            sort_by=args.sort_by,
            page=1,
            page_size=args.page_size,
            apply_keyword_filter=False,
            source_partial=partial,
            source_coverage="query_page",
            display_page=args.page,
        )
        evaluated = _merge_platform_empty_reason(evaluated, final_event)

        applied = _build_applied_criteria(
            ws,
            args,
            effective_city=effective_city,
            effective_max_rent=effective_max_rent,
            effective_lease=effective_lease,
            effective_dest=effective_dest,
            norm_district=evaluated.normalized_district,
            norm_overrides=evaluated.normalized_overrides,
        )
        return _package_search_result(
            scope="platform",
            workspace_id=context.scope_id,
            applied_criteria=applied,
            evaluated=evaluated,
            source_records=merged_records,
            workspace_records=ws_records,
            partial=partial,
            cache_status=cache_status,
            source_statuses=merged_statuses,
            district_search=district_meta,
            partial_failures=partial_failures,
            extra_warnings=extra_warnings,
        )

    return ToolSpec.with_context(
        name=SEARCH_LISTINGS_TOOL_NAME,
        description=_SEARCH_LISTINGS_DESCRIPTION,
        input_schema=SEARCH_LISTINGS_SCHEMA,
        read_only=True,
        contextual_handler=handler,
    )


def register_search_tools(
    registry: ToolRegistry,
    *,
    db_settings: DatabaseSettings,
    platform_search: PlatformSearchPort | None = None,
) -> ToolSpec:
    """Independent registration entrypoint for wiring #64 search into any ToolRegistry."""
    spec = build_search_listings_tool(
        db_settings=db_settings,
        platform_search=platform_search,
    )
    registry.register(spec)
    return spec


class RentalSearchContextPolicy:
    """Minimal dynamic ContextPolicy supplying long-term workspace facts without persisting them."""

    def __init__(self, *, db_settings: DatabaseSettings) -> None:
        self._db_settings = db_settings

    def assemble_messages(
        self,
        scope_id: str,
        history: Sequence[StoredMessageRecord],
        *,
        current_message_id: int | None = None,
        ephemeral_attachments: Sequence[PreparedAttachment] = (),
    ) -> tuple[ModelMessage, ...]:
        ws_line = ""
        try:
            with (
                use_database_settings(self._db_settings, reject_v1=True),
                connect() as connection,
                connection.cursor() as cursor,
            ):
                ws_row = workspaces.require_workspace(cursor, scope_id)
                mems = memories._read_memories(cursor, scope_id)
            dealbreakers = [m.content for m in mems if m.category == "dealbreaker"]
            ws_line = (
                f"当前工作区长期条件：城市={ws_row['city'] or '未设置'}，"
                f"月租上限={ws_row['max_monthly_rent_cny'] or '未设置'}，"
                f"计划租期={ws_row['lease_months'] or '未设置'}个月，"
                f"通勤目的地={ws_row['destination_address'] or '未设置'}。"
            )
            if dealbreakers:
                ws_line += f"硬性雷区：{'; '.join(dealbreakers)}。"
        except Exception:
            ws_line = "当前工作区长期条件读取失败，请显式确认条件。"

        system_text = (
            "你是租房助手。调用 search_listings 时必须显式区分 scope='workspace' 与 scope='platform'，"
            "续查沿用最近明确来源，单改预算不扩源；临时放宽与排除通过本次参数传递（不修改长期条件）；"
            "区分合格、待补全与排除原因；严格遵循 stats_scope 口径，不得把平台查询页（query_page/partial_query_page）的最低价说成平台全量最低价；"
            "如实披露快照日期、报价冲突、待核实状态与缺失费用/地址。\n" + ws_line
        )
        base = build_model_messages(
            history,
            current_message_id=current_message_id,
            ephemeral_attachments=ephemeral_attachments,
        )
        return (
            ModelMessage(role="system", content=(TextBlock(text=system_text),)),
            *base,
        )
