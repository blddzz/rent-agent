"""Model-mode V2 dialogue diagnostics projection, attribution, and Markdown renderer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from evals.v2_dialogue_assessment import (
    CORE_05_GOAL_SPEC_INDEX,
    assess_dialogue_case,
    group_turns_by_user_turn,
)
from evals.v2_dialogue_evidence import (
    ALLOWED_APPROVAL_STATUSES,
    ALLOWED_DECISIONS,
    ALLOWED_FAILURE_STAGES,
    ALLOWED_SEARCH_STATS_SCOPES,
    ALLOWED_SOURCE_FAILURE_CODES,
    ALLOWED_TASK_STATUSES,
    ALLOWED_TOOL_ERROR_CODES,
    OFFLINE_FIXTURE_CITIES,
    OFFLINE_FIXTURE_DESTINATIONS,
    OFFLINE_FIXTURE_DISTRICTS,
    OFFLINE_FIXTURE_EMPTY_REASONS,
    OFFLINE_FIXTURE_MEMORIES,
    OFFLINE_FIXTURE_PROVIDERS,
    OFFLINE_FIXTURE_SCOPES,
    OFFLINE_FIXTURE_SORT_BY,
    OFFLINE_FIXTURE_SOURCE_STATUSES,
    OFFLINE_FIXTURE_TITLES,
    SIMULATOR_ERROR_CODES,
    IdAnonymizer,
    ObservedModelProvider,
    analyze_candidate_sets,
    audit_tool_arguments,
    audit_tool_summary,
    build_platform_verdicts,
    extract_expected_platform_plan,
    fallback_unassessed_assessment,
    safe_choice,
    safe_error_code,
    safe_http_status,
    safe_int,
    safe_seq,
    sanitize_anonymized_id,
    sanitize_criteria,
    sanitize_db_summary,
    sanitize_fixture_string,
    sanitize_input_text,
    sanitize_reply_text,
    sanitize_tool_name,
    summarize_efficiency,
)
from evals.v2_dialogue_intents import ExtraRejectRule, extra_reject_rules_for_case
from evals.v2_dialogue_offline import CASES, source_cases

_ALLOWED_MODES = frozenset({"model", "offline"})
_ALLOWED_MODEL_PROVIDERS = frozenset({"responses", "openai", "anthropic"})
_ALLOWED_TOOL_EVENT_STATUSES = frozenset(
    {"completed", "rejected", "skipped", "failed", "error", "unknown"}
)
_ALLOWED_SOURCE_KINDS = frozenset({"agent", "external", "manual", "demo", "seed"})
_ALLOWED_COMMUTE_STATUSES = frozenset(
    {"estimated", "exact", "missing_origin", "not_requested", "unavailable", "unknown"}
)
_ALLOWED_CLASSIFICATIONS = frozenset(
    {"qualified", "incomplete", "excluded", "criteria_missing", "unknown"}
)
_ALLOWED_DISTRICT_MODES = frozenset(
    {"explicit_district", "company_district", "city_wide", "fallback", "unknown"}
)
_ALLOWED_SORT_BASIS = frozenset(
    {"rent_asc", "rent_desc", "distance", "district", "default", "unknown"}
)
_ALLOWED_STATS_SCOPES = ALLOWED_SEARCH_STATS_SCOPES
_ALLOWED_COMPARISON_STATS_SCOPES = ALLOWED_SEARCH_STATS_SCOPES | frozenset(
    {"full_workspace", "full_selection"}
)
_FULL_COMPARISON_STATS_SCOPES = frozenset(
    {"full_workspace", "full_selection", "full_source"}
)
_ALLOWED_DISPLAY_SCOPES = frozenset({"all", "page", "query_page", "query_page_slice"})
_EVAL_BLOCKER_CODES = frozenset(
    {
        *SIMULATOR_ERROR_CODES,
        "model_not_configured",
        "invalid_model_config",
        "invalid_model_url",
        "disallowed_endpoint",
        "redirect_blocked",
        "intent_ambiguous",
        "intent_missing_args",
        "assessment_error",
        "judge_error",
        "unexpected_exception",
    }
)
_ROOT_CAUSE_TO_PRIMARY_CATEGORY = {
    "passed": "passed",
    "model_parameter_error": "model_behavior",
    "model_behavior": "model_behavior",
    "execution_deviation": "program_bug",
    "source_failure": "program_bug",
    "eval_blocker": "eval_blocker",
    "insufficient_evidence": "insufficient_evidence",
    "strict_path_difference": "strict_path_difference",
}


def _as_mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _safe_tool_error_code(raw_code: object) -> str | None:
    if isinstance(raw_code, str) and raw_code in ALLOWED_TOOL_ERROR_CODES:
        return raw_code
    return None


def _sanitize_district_value(raw_district: object) -> str | None:
    if raw_district is None:
        return None
    val, status = sanitize_fixture_string(
        raw_district, allowed=OFFLINE_FIXTURE_DISTRICTS
    )
    return val if status == "fixture_verified" else "[REDACTED]"


def _sanitize_district_overrides(raw_overrides: object) -> dict[str, int] | None:
    if not isinstance(raw_overrides, Mapping):
        return None
    out: dict[str, int] = {}
    for raw_k, raw_v in raw_overrides.items():
        budget = safe_int(raw_v)
        if budget is None:
            continue
        safe_k = _sanitize_district_value(raw_k) or "[REDACTED]"
        if safe_k == "[REDACTED]" and safe_k in out:
            safe_k = f"[REDACTED]_{len(out) + 1}"
        out[safe_k] = budget
    return out


def _sanitize_applied_criteria_section(
    raw_section: object, *, id_anonymizer: IdAnonymizer
) -> dict[str, Any]:
    if not isinstance(raw_section, Mapping):
        return {}
    out: dict[str, Any] = {}
    if "city" in raw_section:
        city_val, _ = sanitize_fixture_string(
            raw_section.get("city"), allowed=OFFLINE_FIXTURE_CITIES
        )
        out["city"] = city_val
    if "max_monthly_rent_cny" in raw_section:
        out["max_monthly_rent_cny"] = safe_int(raw_section.get("max_monthly_rent_cny"))
    if "lease_months" in raw_section:
        out["lease_months"] = safe_int(raw_section.get("lease_months"))
    if "district" in raw_section:
        out["district"] = _sanitize_district_value(raw_section.get("district"))
    if "district_max_rent_overrides" in raw_section:
        out["district_max_rent_overrides"] = _sanitize_district_overrides(
            raw_section.get("district_max_rent_overrides")
        )
    if "destination_address" in raw_section:
        dest_val, _ = sanitize_fixture_string(
            raw_section.get("destination_address"), allowed=OFFLINE_FIXTURE_DESTINATIONS
        )
        out["destination_address"] = dest_val
    if "keyword" in raw_section:
        kw = raw_section.get("keyword")
        if kw is None:
            out["keyword"] = None
        else:
            kw_val, _ = sanitize_fixture_string(kw)
            out["keyword"] = kw_val
    if "exclude_ids" in raw_section:
        raw_excl = safe_seq(raw_section.get("exclude_ids"))
        out["exclude_ids"] = [
            ref
            for raw_id in raw_excl
            if (ref := sanitize_anonymized_id(raw_id, anonymizer=id_anonymizer)[0])
            is not None
        ]
    if "page" in raw_section:
        out["page"] = safe_int(raw_section.get("page"))
    if "page_size" in raw_section:
        out["page_size"] = safe_int(raw_section.get("page_size"))
    if "sort_by" in raw_section:
        sort_val = raw_section.get("sort_by")
        out["sort_by"] = sort_val if sort_val in OFFLINE_FIXTURE_SORT_BY else "unknown"
    return out


def _sanitize_district_search(raw_ds: object) -> dict[str, Any] | None:
    if not isinstance(raw_ds, Mapping):
        return None
    adj = [
        _sanitize_district_value(d) or "[REDACTED]"
        for d in safe_seq(raw_ds.get("adjacent_districts"))
    ]
    avail = [
        _sanitize_district_value(d) or "[REDACTED]"
        for d in safe_seq(raw_ds.get("available_districts"))
    ]
    eff = [
        _sanitize_district_value(d) or "[REDACTED]"
        for d in safe_seq(raw_ds.get("effective_districts"))
    ]
    return {
        "mode": safe_choice(
            raw_ds.get("mode"), _ALLOWED_DISTRICT_MODES, fallback="unknown"
        ),
        "company_district": _sanitize_district_value(raw_ds.get("company_district")),
        "adjacent_districts": adj,
        "used_city_fallback": bool(raw_ds.get("used_city_fallback", False)),
        "sort_basis": safe_choice(
            raw_ds.get("sort_basis"), _ALLOWED_SORT_BASIS, fallback="unknown"
        ),
        "available_districts": avail,
        "effective_districts": eff,
    }


def _sanitize_source_statuses(raw_statuses: object) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for st in safe_seq(raw_statuses):
        if not isinstance(st, Mapping):
            continue
        provider = st.get("provider")
        status = st.get("status")
        cache_status = st.get("cache_status")
        result.append(
            {
                "provider": provider
                if provider in OFFLINE_FIXTURE_PROVIDERS
                else "unknown_provider",
                "status": status
                if status in OFFLINE_FIXTURE_SOURCE_STATUSES
                else "unknown",
                "count": safe_int(st.get("count")),
                "cache_status": cache_status
                if cache_status in ("live", "cached", "stale", "miss", "none")
                else None,
            }
        )
    return result


def _sanitize_stats_dict(raw_stats: object) -> dict[str, Any] | None:
    if not isinstance(raw_stats, Mapping):
        return None
    out: dict[str, Any] = {}
    for key in (
        "total_candidates_scanned",
        "matched_count",
        "pending_count",
        "excluded_count",
        "page",
        "page_size",
        "matched_returned_count",
        "pending_returned_count",
    ):
        val = safe_int(raw_stats.get(key))
        if val is not None:
            out[key] = val
    for bool_key in ("is_partial_page", "has_more"):
        val_b = raw_stats.get(bool_key)
        if isinstance(val_b, bool):
            out[bool_key] = val_b
    if raw_stats.get("stats_scope") in _ALLOWED_STATS_SCOPES:
        out["stats_scope"] = raw_stats["stats_scope"]
    if raw_stats.get("display_scope") in _ALLOWED_DISPLAY_SCOPES:
        out["display_scope"] = raw_stats["display_scope"]
    return out


def _project_search_event_payload(
    details: Mapping[str, Any],
    structured: Mapping[str, Any],
    *,
    id_anonymizer: IdAnonymizer,
) -> dict[str, Any]:
    raw_scope = details.get("scope") or structured.get("scope")
    scope = raw_scope if raw_scope in OFFLINE_FIXTURE_SCOPES else "unknown"
    raw_applied = details.get("applied_criteria")
    if not isinstance(raw_applied, Mapping):
        raw_applied = structured.get("applied_criteria")
    applied = (
        {
            "long_term": _sanitize_applied_criteria_section(
                raw_applied.get("long_term"), id_anonymizer=id_anonymizer
            ),
            "effective": _sanitize_applied_criteria_section(
                raw_applied.get("effective"), id_anonymizer=id_anonymizer
            ),
            "temporary_overrides": _sanitize_applied_criteria_section(
                raw_applied.get("temporary_overrides"), id_anonymizer=id_anonymizer
            ),
        }
        if isinstance(raw_applied, Mapping)
        else None
    )
    raw_statuses = details.get("source_statuses")
    if not isinstance(raw_statuses, Sequence):
        raw_statuses = structured.get("source_statuses")
    raw_partial_failures = details.get("partial_failures")
    if not isinstance(raw_partial_failures, Sequence):
        raw_partial_failures = structured.get("partial_failures")
    partial_failure_codes = [
        code
        for item in safe_seq(raw_partial_failures)
        if isinstance(item, Mapping)
        and (code := _safe_tool_error_code(item.get("code"))) is not None
    ]
    raw_stats = details.get("stats")
    if not isinstance(raw_stats, Mapping):
        raw_stats = structured.get("stats")
    stats = _sanitize_stats_dict(raw_stats)
    raw_empty = details.get("empty_reason")
    if raw_empty is None:
        raw_empty = structured.get("empty_reason")
    empty_reason = raw_empty if raw_empty in OFFLINE_FIXTURE_EMPTY_REASONS else None
    raw_matches = safe_seq(details.get("matches"))
    raw_pending = safe_seq(details.get("pending_confirmation"))
    raw_excluded = safe_seq(details.get("excluded"))
    excluded_ids_struct = safe_seq(structured.get("excluded_ids"))
    excluded_count = (
        len(raw_excluded)
        if isinstance(details.get("excluded"), Sequence)
        else (
            len(excluded_ids_struct)
            if isinstance(structured.get("excluded_ids"), Sequence)
            else None
        )
    )
    raw_ds = details.get("district_search")
    if not isinstance(raw_ds, Mapping):
        raw_ds = structured.get("district_search")
    return {
        "scope": scope,
        "applied_criteria": applied,
        "district_search": _sanitize_district_search(raw_ds),
        "source_statuses": _sanitize_source_statuses(raw_statuses),
        "partial_failures": partial_failure_codes,
        "partial": bool(details.get("partial", structured.get("partial", False))),
        "empty_reason": empty_reason,
        "stats": stats,
        "excluded_count": excluded_count,
        "match_items": list(raw_matches),
        "pending_items": list(raw_pending),
        "excluded_items": list(raw_excluded),
    }


def _project_comparison_event_payload(
    details: Mapping[str, Any],
    *,
    id_anonymizer: IdAnonymizer,
) -> dict[str, Any]:
    raw_scope = details.get("scope")
    scope = raw_scope if raw_scope in OFFLINE_FIXTURE_SCOPES else "unknown"
    items_out: list[dict[str, Any]] = []
    durations: list[tuple[str, int]] = []
    for item in safe_seq(details.get("items")):
        if not isinstance(item, Mapping):
            continue
        id_ref, _ = sanitize_anonymized_id(item.get("id"), anonymizer=id_anonymizer)
        title_val, _ = sanitize_fixture_string(
            item.get("title"), allowed=OFFLINE_FIXTURE_TITLES
        )
        commute = item.get("commute")
        commute_status = (
            safe_choice(
                commute.get("status"), _ALLOWED_COMMUTE_STATUSES, fallback="unknown"
            )
            if isinstance(commute, Mapping)
            else "unknown"
        )
        duration_sec = (
            safe_int(commute.get("duration_seconds"))
            if isinstance(commute, Mapping)
            else None
        )
        if title_val and title_val != "[REDACTED]" and duration_sec is not None:
            durations.append((title_val, duration_sec))
        items_out.append(
            {
                "id_ref": id_ref,
                "title": title_val or "[REDACTED]",
                "classification": safe_choice(
                    item.get("classification"),
                    _ALLOWED_CLASSIFICATIONS,
                    fallback="unknown",
                ),
                "commute_status": commute_status,
                "duration_seconds": duration_sec,
            }
        )
    shortest_title = min(durations, key=lambda x: x[1])[0] if durations else None
    stats_scope = (
        details.get("stats_scope")
        if details.get("stats_scope") in _ALLOWED_COMPARISON_STATS_SCOPES
        else None
    )
    display_scope = (
        details.get("display_scope")
        if details.get("display_scope") in _ALLOWED_DISPLAY_SCOPES
        else None
    )
    return {
        "scope": scope,
        "stats_scope": stats_scope,
        "display_scope": display_scope,
        "page": safe_int(details.get("page")),
        "page_size": safe_int(details.get("page_size")),
        "total": safe_int(details.get("total")),
        "qualified_count": safe_int(details.get("qualified_count")),
        "incomplete_count": safe_int(details.get("incomplete_count")),
        "excluded_count": safe_int(details.get("excluded_count")),
        "items": items_out,
        "shortest_title": shortest_title,
    }


def _project_tool_event(
    raw_event: Mapping[str, Any],
    *,
    call_anonymizer: IdAnonymizer,
    batch_anonymizer: IdAnonymizer,
    id_anonymizer: IdAnonymizer,
    correlation_index: _RequestCorrelationIndex,
    turn_idx: int,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Sanitize one raw tool_event and keep internal match/pending raw lists only transiently."""
    call_ref, call_status = sanitize_anonymized_id(
        raw_event.get("tool_call_id"), anonymizer=call_anonymizer
    )
    batch_ref, _ = sanitize_anonymized_id(
        raw_event.get("batch_message_id"), anonymizer=batch_anonymizer, allow_int=True
    )
    tool = sanitize_tool_name(raw_event.get("tool_name"))
    status = safe_choice(
        raw_event.get("status"), _ALLOWED_TOOL_EVENT_STATUSES, fallback="unknown"
    )
    details = _as_mapping(raw_event.get("details"))
    structured = _as_mapping(raw_event.get("structured"))
    err_code = _safe_tool_error_code(
        details.get("error_code") or structured.get("error_code")
    )
    req_index = correlation_index.resolve_request_index(
        turn_idx, call_ref=call_ref, batch_ref=batch_ref
    )

    search_proj: dict[str, Any] | None = None
    internal_search_raw: dict[str, Any] | None = None
    comp_proj: dict[str, Any] | None = None
    if tool == "search_listings":
        raw_proj = _project_search_event_payload(
            details, structured, id_anonymizer=id_anonymizer
        )
        internal_search_raw = raw_proj
        search_proj = {
            "scope": raw_proj["scope"],
            "applied_criteria": raw_proj["applied_criteria"],
            "district_search": raw_proj["district_search"],
            "source_statuses": raw_proj["source_statuses"],
            "partial_failures": raw_proj["partial_failures"],
            "partial": raw_proj["partial"],
            "empty_reason": raw_proj["empty_reason"],
            "stats": raw_proj["stats"],
            "match_count": len(raw_proj["match_items"])
            if status != "skipped"
            else None,
            "pending_count": len(raw_proj["pending_items"])
            if status != "skipped"
            else None,
            "excluded_count": raw_proj["excluded_count"]
            if status != "skipped"
            else None,
            "has_fabricated_results_while_skipped": (
                status == "skipped"
                and bool(raw_proj["match_items"] or raw_proj["pending_items"])
            ),
        }
    elif tool == "compare_listings" and status != "skipped":
        comp_proj = _project_comparison_event_payload(
            details, id_anonymizer=id_anonymizer
        )

    event_out = {
        "call_ref": call_ref,
        "call_id_status": call_status,
        "batch_ref": batch_ref,
        "request_index": req_index,
        "tool": tool,
        "call_index": safe_int(raw_event.get("call_index")),
        "completion_order": safe_int(raw_event.get("completion_order")),
        "duration_ms": safe_int(raw_event.get("duration_ms")),
        "status": status,
        "error_code": err_code,
        "search_projection": search_proj,
        "comparison_projection": comp_proj,
    }
    return event_out, internal_search_raw


@dataclass(frozen=True)
class _TurnRequestSlice:
    start: int | None
    end: int | None
    status: str
    requests: list[Mapping[str, Any]]
    call_ref_to_request_index: dict[str, int]
    call_ref_to_audit: dict[str, dict[str, Any]]

    def search_receipts(
        self, observations: Sequence[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        # The request carrying a tool result can differ from the one that issued it.
        indices = {
            req["request_index"]
            for req in self.requests
            if safe_int(req.get("request_index")) is not None
        }
        return [
            obs for obs in observations if obs.get("receipt_request_index") in indices
        ]


@dataclass(frozen=True)
class _RequestCorrelationIndex:
    """Single-source per-turn call lookup and (batch_ref, call_ref) correlation index."""

    turn_slices: list[_TurnRequestSlice]
    batch_call_to_request_index: dict[tuple[str, str], int | None]

    def resolve_request_index(
        self,
        turn_idx: int,
        *,
        call_ref: object,
        batch_ref: object,
    ) -> int | None:
        if not isinstance(call_ref, str) or not call_ref or call_ref == "[REDACTED]":
            return None
        if isinstance(batch_ref, str) and batch_ref and batch_ref != "[REDACTED]":
            key = (batch_ref, call_ref)
            if key in self.batch_call_to_request_index:
                return self.batch_call_to_request_index[key]
        turn_slice = self.turn_slices[turn_idx]
        return turn_slice.call_ref_to_request_index.get(call_ref)


def _build_request_correlation_index(
    raw_turns: Sequence[Mapping[str, Any]],
    model_requests: Sequence[Mapping[str, Any]],
    *,
    provider_present: bool,
    call_anonymizer: IdAnonymizer,
    batch_anonymizer: IdAnonymizer,
) -> _RequestCorrelationIndex:
    """Build per-turn request call lookups once and index (batch_ref, call_ref) links."""
    turn_slices: list[_TurnRequestSlice] = []
    batch_call_request_candidates: dict[tuple[str, str], set[int | None]] = {}
    active_pending_card_counts: dict[tuple[str, str], int] = {}
    seen_pending_card_ids: set[str] = set()

    for turn in raw_turns:
        raw_start, raw_end, range_status, turn_requests = _resolve_turn_request_slice(
            turn, model_requests, provider_present=provider_present
        )
        if range_status == "mapped":
            (
                call_ref_to_req_idx,
                call_ref_to_audit,
                req_indices_by_call_ref,
            ) = _build_request_call_lookup(turn_requests)
        else:
            call_ref_to_req_idx, call_ref_to_audit, req_indices_by_call_ref = (
                {},
                {},
                {},
            )

        _index_turn_events_for_correlation(
            turn.get("tool_events"),
            req_indices_by_call_ref=req_indices_by_call_ref,
            has_unmapped_requests=(
                range_status != "mapped"
                and (safe_int(turn.get("model_calls")) or 0) > 0
            ),
            active_pending_card_counts=active_pending_card_counts,
            candidates=batch_call_request_candidates,
            call_anonymizer=call_anonymizer,
            batch_anonymizer=batch_anonymizer,
        )
        _index_pending_card_for_correlation(
            turn.get("pending_card"),
            req_indices_by_call_ref=req_indices_by_call_ref,
            active_pending_card_counts=active_pending_card_counts,
            seen_pending_card_ids=seen_pending_card_ids,
            candidates=batch_call_request_candidates,
            call_anonymizer=call_anonymizer,
            batch_anonymizer=batch_anonymizer,
        )

        turn_slices.append(
            _TurnRequestSlice(
                start=raw_start,
                end=raw_end,
                status=range_status,
                requests=turn_requests,
                call_ref_to_request_index=call_ref_to_req_idx,
                call_ref_to_audit=call_ref_to_audit,
            )
        )

    batch_call_to_request_index: dict[tuple[str, str], int | None] = {
        key: next(iter(request_indices)) if len(request_indices) == 1 else None
        for key, request_indices in batch_call_request_candidates.items()
    }
    return _RequestCorrelationIndex(
        turn_slices=turn_slices,
        batch_call_to_request_index=batch_call_to_request_index,
    )


def _index_turn_events_for_correlation(
    raw_events: object,
    *,
    req_indices_by_call_ref: Mapping[str, set[int]],
    has_unmapped_requests: bool,
    active_pending_card_counts: dict[tuple[str, str], int],
    candidates: dict[tuple[str, str], set[int | None]],
    call_anonymizer: IdAnonymizer,
    batch_anonymizer: IdAnonymizer,
) -> None:
    if not isinstance(raw_events, Sequence) or isinstance(raw_events, (str, bytes)):
        return
    for event in raw_events:
        if not isinstance(event, Mapping):
            continue
        pair = _anonymize_batch_call_pair(
            raw_call_id=event.get("tool_call_id"),
            raw_batch_id=event.get("batch_message_id"),
            call_anonymizer=call_anonymizer,
            batch_anonymizer=batch_anonymizer,
        )
        if pair is None:
            continue
        if active_pending_card_counts.get(pair, 0) > 0:
            active_pending_card_counts[pair] -= 1
            continue
        _record_batch_call_request_candidate(
            pair=pair,
            req_indices_by_call_ref=req_indices_by_call_ref,
            include_unmapped_source=has_unmapped_requests,
            candidates=candidates,
        )


def _index_pending_card_for_correlation(
    pending_card: object,
    *,
    req_indices_by_call_ref: Mapping[str, set[int]],
    active_pending_card_counts: dict[tuple[str, str], int],
    seen_pending_card_ids: set[str],
    candidates: dict[tuple[str, str], set[int | None]],
    call_anonymizer: IdAnonymizer,
    batch_anonymizer: IdAnonymizer,
) -> None:
    if not isinstance(pending_card, Mapping):
        return
    pair = _anonymize_batch_call_pair(
        raw_call_id=pending_card.get("tool_call_id"),
        raw_batch_id=pending_card.get("trigger_message_id"),
        call_anonymizer=call_anonymizer,
        batch_anonymizer=batch_anonymizer,
    )
    if pair is None:
        return
    raw_card_id = pending_card.get("id")
    card_identity = (
        str(raw_card_id)
        if (isinstance(raw_card_id, str) and raw_card_id)
        or (isinstance(raw_card_id, int) and not isinstance(raw_card_id, bool))
        else None
    )
    if card_identity is not None and card_identity in seen_pending_card_ids:
        return
    if card_identity is not None:
        seen_pending_card_ids.add(card_identity)
    _record_batch_call_request_candidate(
        pair=pair,
        req_indices_by_call_ref=req_indices_by_call_ref,
        include_unmapped_source=True,
        candidates=candidates,
    )
    active_pending_card_counts[pair] = active_pending_card_counts.get(pair, 0) + 1


def _build_request_call_lookup(
    turn_requests: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, int], dict[str, dict[str, Any]], dict[str, set[int]]]:
    request_indices_by_call_ref: dict[str, set[int]] = {}
    audits_by_call_ref: dict[str, list[dict[str, Any]]] = {}
    for req in turn_requests:
        req_idx = safe_int(req.get("request_index"))
        for tc in safe_seq(req.get("tool_calls")):
            if not isinstance(tc, Mapping):
                continue
            cref = tc.get("call_ref")
            if isinstance(cref, str) and cref and cref != "[REDACTED]":
                if req_idx is not None:
                    request_indices_by_call_ref.setdefault(cref, set()).add(req_idx)
                audits_by_call_ref.setdefault(cref, []).append(dict(tc))
    call_ref_to_req_index = {
        cref: next(iter(indices))
        for cref, indices in request_indices_by_call_ref.items()
        if len(indices) == 1
    }
    call_ref_to_audit = {
        cref: audits[0]
        for cref, audits in audits_by_call_ref.items()
        if len(audits) == 1
    }
    return call_ref_to_req_index, call_ref_to_audit, request_indices_by_call_ref


def _resolve_turn_request_slice(
    turn: Mapping[str, Any],
    model_requests: Sequence[Mapping[str, Any]],
    *,
    provider_present: bool,
) -> tuple[int | None, int | None, str, list[Mapping[str, Any]]]:
    raw_start = safe_int(turn.get("request_start"))
    raw_end = safe_int(turn.get("request_end"))
    if not provider_present or raw_start is None or raw_end is None:
        return raw_start, raw_end, "missing", []
    if raw_start < 0 or raw_end < raw_start or raw_end > len(model_requests):
        return raw_start, raw_end, "out_of_bounds", []
    return raw_start, raw_end, "mapped", list(model_requests[raw_start:raw_end])


def _anonymize_batch_call_pair(
    *,
    raw_call_id: object,
    raw_batch_id: object,
    call_anonymizer: IdAnonymizer,
    batch_anonymizer: IdAnonymizer,
) -> tuple[str, str] | None:
    call_ref, _ = sanitize_anonymized_id(raw_call_id, anonymizer=call_anonymizer)
    batch_ref, _ = sanitize_anonymized_id(
        raw_batch_id, anonymizer=batch_anonymizer, allow_int=True
    )
    if (
        isinstance(call_ref, str)
        and call_ref
        and call_ref != "[REDACTED]"
        and isinstance(batch_ref, str)
        and batch_ref
        and batch_ref != "[REDACTED]"
    ):
        return (batch_ref, call_ref)
    return None


def _record_batch_call_request_candidate(
    *,
    pair: tuple[str, str],
    req_indices_by_call_ref: Mapping[str, set[int]],
    include_unmapped_source: bool,
    candidates: dict[tuple[str, str], set[int | None]],
) -> None:
    _, call_ref = pair
    req_indices = req_indices_by_call_ref.get(call_ref)
    if req_indices:
        candidates.setdefault(pair, set()).update(req_indices)
    elif include_unmapped_source:
        candidates.setdefault(pair, set()).add(None)


def _audit_to_raw_like_args(audit: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Reconstruct closed-set typed dict from a sanitized tool_call audit."""
    if not isinstance(audit, Mapping):
        return None
    per_field = audit.get("per_field")
    if not isinstance(per_field, Mapping):
        return None
    out: dict[str, Any] = {}
    for key, info in per_field.items():
        if not isinstance(info, Mapping):
            continue
        st = info.get("status")
        if st in (
            "valid_enum",
            "valid_bool",
            "valid_int",
            "valid_enum_list",
            "fixture_verified",
        ):
            out[key] = info.get("value")
        elif st in ("valid_str_list", "anonymized_id_list"):
            out[key] = list(safe_seq(info.get("items")))
        elif st == "valid_int_dict" and isinstance(info.get("entries"), Mapping):
            out[key] = dict(info["entries"])
        elif st == "nested_object":
            nested = _audit_to_raw_like_args(info)
            if nested is not None:
                out[key] = nested
        elif key in ("district", "target_district"):
            # Keep explicit presence visible to downstream diagnostics without
            # copying a hidden value into the raw-like projection.
            out[key] = None if st == "explicit_null" else "[REDACTED]"
    return out


def _match_platform_request(
    *,
    platform_requests: Sequence[Mapping[str, Any]],
    consumed_indices: set[int],
    executed_count_in_turn: int,
    event_criteria: Mapping[str, Any] | None,
) -> Mapping[str, Any] | None:
    """Pair platform_requests safely without guessing across parallel ambiguities."""
    available = [
        (i, q)
        for i, q in enumerate(platform_requests)
        if i not in consumed_indices and isinstance(q, Mapping)
    ]
    if not available:
        return None
    if len(platform_requests) == 1 and executed_count_in_turn == 1:
        idx, q = available[0]
        consumed_indices.add(idx)
        return q
    if isinstance(event_criteria, Mapping):
        c_city = event_criteria.get("city")
        c_rent = event_criteria.get("max_monthly_rent_cny")
        c_lease = event_criteria.get("lease_months")
        matches = [
            (i, q)
            for i, q in available
            if (c_city is None or q.get("city") == c_city)
            and (c_rent is None or q.get("max_monthly_rent_cny") == c_rent)
            and (c_lease is None or q.get("lease_months") == c_lease)
        ]
        if len(matches) == 1:
            idx, q = matches[0]
            consumed_indices.add(idx)
            return q
    return None


def _build_district_diagnostics(
    *,
    req_args: Mapping[str, Any] | None,
    applied_criteria: Mapping[str, Any] | None,
    district_search: Mapping[str, Any] | None,
    expected_platform_plan: Mapping[str, Any] | None = None,
    platform_query: Mapping[str, Any] | None = None,
    request_unmapped: bool = False,
) -> dict[str, Any]:
    req_district = (
        _sanitize_district_value(req_args.get("district"))
        if isinstance(req_args, Mapping) and req_args.get("district") is not None
        else None
    )
    req_overrides = (
        _sanitize_district_overrides(req_args.get("district_max_rent_overrides"))
        if isinstance(req_args, Mapping)
        and req_args.get("district_max_rent_overrides") is not None
        else None
    )
    eff = _as_mapping(
        applied_criteria.get("effective")
        if isinstance(applied_criteria, Mapping)
        else None
    )
    eff_district = (
        _sanitize_district_value(eff.get("district"))
        if eff.get("district") is not None
        else None
    )
    eff_overrides = (
        _sanitize_district_overrides(eff.get("district_max_rent_overrides"))
        if eff.get("district_max_rent_overrides") is not None
        else None
    )
    target_alignment = _evaluate_target_district_alignment(
        req_args=req_args,
        expected_platform_plan=expected_platform_plan,
        platform_query=platform_query,
        request_unmapped=request_unmapped,
    )
    return {
        "requested_district": req_district,
        "effective_district": eff_district,
        "requested_overrides": req_overrides,
        "effective_overrides": eff_overrides,
        "district_search": district_search,
        "target_alignment": target_alignment,
    }


def _evaluate_target_district_alignment(
    *,
    req_args: Mapping[str, Any] | None,
    expected_platform_plan: Mapping[str, Any] | None,
    platform_query: Mapping[str, Any] | None,
    request_unmapped: bool,
) -> dict[str, Any]:
    def district_value(
        source: Mapping[str, Any] | None, keys: Sequence[str]
    ) -> tuple[bool, bool, str | None]:
        if not isinstance(source, Mapping):
            return False, False, None
        key = next((candidate for candidate in keys if candidate in source), None)
        if key is None:
            return False, False, None
        raw_value = source.get(key)
        if raw_value is None:
            return True, True, None
        safe_value = _sanitize_district_value(raw_value)
        if safe_value in (None, "[REDACTED]"):
            return True, False, None
        return True, True, safe_value

    req_present, req_known, requested = district_value(
        req_args, ("district", "target_district")
    )
    if isinstance(req_args, Mapping) and not request_unmapped and not req_present:
        req_known = True
    exp_present, exp_known, expected = district_value(
        expected_platform_plan, ("district", "target_district")
    )
    if (
        not exp_known
        and isinstance(expected_platform_plan, Mapping)
        and expected_platform_plan.get("skip_district_priority") is True
    ):
        exp_known, expected = True, None
    exec_present, exec_known, executed = district_value(
        platform_query, ("target_district",)
    )

    result: dict[str, Any] = {
        "status": "not_applicable",
        "expected": expected,
        "requested": requested,
        "executed": executed,
        "attribution_hint": None,
        "mismatch_reasons": [],
    }
    if request_unmapped:
        result.update(
            status="missing_evidence",
            mismatch_reasons=["unmapped_platform_request_evidence"],
        )
        return result

    if req_present and not req_known:
        result.update(
            status="missing_evidence",
            mismatch_reasons=["missing_requested_target_district_evidence"],
        )
        return result
    if exp_present and not exp_known:
        result.update(
            status="missing_evidence",
            mismatch_reasons=["missing_expected_target_district_evidence"],
        )
        return result
    if exec_present and not exec_known:
        result.update(
            status="missing_evidence",
            mismatch_reasons=["missing_executed_target_district_evidence"],
        )
        return result

    if exp_known and req_known and requested != expected:
        result.update(
            status="mismatched",
            attribution_hint="model_parameter_error",
            mismatch_reasons=["requested_target_district_mismatch"],
        )
        return result

    comparison_known = exp_known or (req_known and requested is not None)
    if not comparison_known:
        return result
    if not req_known:
        result.update(
            status="missing_evidence",
            mismatch_reasons=["missing_requested_target_district_evidence"],
        )
        return result
    if not exec_known:
        result.update(
            status="missing_evidence",
            mismatch_reasons=["missing_executed_target_district_evidence"],
        )
        return result

    comparison_target = requested if requested is not None else expected
    if executed != comparison_target:
        result.update(
            status="mismatched",
            attribution_hint="execution_deviation",
            mismatch_reasons=["executed_target_district_mismatch"],
        )
    else:
        result["status"] = "matched"
    return result


def _evaluate_criteria_alignment(
    *,
    req_args: Mapping[str, Any] | None,
    applied_criteria: Mapping[str, Any] | None,
    trace_criteria: Mapping[str, Any] | None,
    expected_effective: Mapping[str, Any] | None,
    simulated: bool = False,
) -> dict[str, Any]:
    applied = _as_mapping(applied_criteria)
    eff = _as_mapping(applied.get("effective"))
    if not eff and isinstance(trace_criteria, Mapping):
        eff = {
            k: v
            for k, v in trace_criteria.items()
            if k
            in (
                "city",
                "max_monthly_rent_cny",
                "lease_months",
                "destination_address",
            )
        }
    mismatch_fields: list[str] = []
    attribution_hint: str | None = None
    for key in ("city", "max_monthly_rent_cny", "lease_months"):
        req_val = req_args.get(key) if isinstance(req_args, Mapping) else None
        eff_val = eff.get(key)
        exp_val = (
            expected_effective.get(key)
            if isinstance(expected_effective, Mapping)
            else None
        )
        if req_val is not None and eff_val is not None and req_val != eff_val:
            mismatch_fields.append(key)
            if exp_val is None or req_val == exp_val:
                attribution_hint = "execution_deviation"
        elif exp_val is not None and eff_val is not None and eff_val != exp_val:
            mismatch_fields.append(key)
            if req_val is not None and req_val != exp_val:
                attribution_hint = "model_parameter_error"
            elif attribution_hint is None:
                # The simulator's private target is not an argument sent to the tool.
                attribution_hint = (
                    "insufficient_evidence" if simulated else "execution_deviation"
                )

    status = "matched" if not mismatch_fields else "mismatched"
    if not eff and not expected_effective:
        status = "missing_evidence"
    return {
        "status": status,
        "mismatch_fields": mismatch_fields,
        "attribution_hint": attribution_hint,
        "long_term": _as_mapping(applied.get("long_term")),
        "effective": eff,
        "temporary_overrides": applied.get("temporary_overrides"),
    }


def _unique_search_receipt(
    observations: Sequence[dict[str, Any]], scope: str, *, call_ref: str | None = None
) -> dict[str, Any] | None:
    matches = [
        obs
        for obs in observations
        if obs.get("scope") == scope
        and (call_ref is None or obs.get("tool_call_ref") == call_ref)
    ]
    return matches[0] if len(matches) == 1 else None


@dataclass(frozen=True)
class _TurnSearchContext:
    expected_platform_plan: Mapping[str, Any] | None
    expected_search_results: Mapping[str, Any]
    platform_requests: list[Mapping[str, Any]]
    simulated: bool
    prior_workspace_defaults: Mapping[str, Any] | None
    id_anonymizer: IdAnonymizer


def _build_turn_search_context(
    *,
    turn: Mapping[str, Any],
    spec: Mapping[str, Any],
    id_anonymizer: IdAnonymizer,
    prior_workspace_defaults: Mapping[str, Any] | None,
) -> _TurnSearchContext:
    expect = _as_mapping(spec.get("expect"))
    return _TurnSearchContext(
        expected_platform_plan=extract_expected_platform_plan(spec),
        expected_search_results=_as_mapping(expect.get("search_results")),
        platform_requests=[
            q for q in safe_seq(turn.get("platform_requests")) if isinstance(q, Mapping)
        ],
        simulated="simulation_goal" in turn,
        prior_workspace_defaults=prior_workspace_defaults,
        id_anonymizer=id_anonymizer,
    )


def _effective_exclude_ids(
    criteria: Mapping[str, Any], req_args: Mapping[str, Any] | None
) -> Sequence[Any]:
    exclude_applied = safe_seq(criteria.get("exclude_ids"))
    if not exclude_applied and isinstance(req_args, Mapping):
        exclude_applied = safe_seq(req_args.get("exclude_ids"))
    return exclude_applied


def _skipped_search_diagnostic(
    *,
    scope: str,
    call_ref: Any = None,
    batch_ref: Any = None,
    request_index: Any = None,
    error_code: Any = None,
) -> dict[str, Any]:
    return {
        "scope": scope,
        "status": "skipped",
        "call_ref": call_ref,
        "batch_ref": batch_ref,
        "request_index": request_index,
        "error_code": error_code,
        "criteria": {"status": "skipped", "fields": {}},
        "criteria_diagnostics": {"status": "skipped"},
        "district_diagnostics": {},
        "candidate_analysis": {
            "scope": scope,
            "match_count": None,
            "matches": [],
            "match_refs": [],
            "redacted_match_titles": 0,
            "pending_count": None,
            "pending": [],
            "pending_refs": [],
            "redacted_pending_titles": 0,
            "excluded_count": None,
            "excluded_items": [],
            "exclude_ids_applied": [],
            "empty_reason": None,
            "empty_basis_status": "skipped",
            "pending_basis_status": "skipped",
            "dedup_basis_status": "skipped",
            "missing_fields": [],
        },
        "providers_verdict": {
            "status": "not_applicable",
            "reason": "skipped_trace",
        },
        "skip_district_priority_verdict": {
            "status": "not_applicable",
            "reason": "skipped_trace",
        },
    }


def _evaluate_search_diagnostic_body(
    *,
    ctx: _TurnSearchContext,
    scope: str,
    req_args: Mapping[str, Any] | None,
    request_unmapped: bool,
    effective_criteria: Mapping[str, Any],
    candidate_analysis: dict[str, Any],
    source_statuses: Sequence[Mapping[str, Any]],
    executed_pf_count: int,
    consumed_pf_reqs: set[int],
    applied_criteria: Mapping[str, Any] | None = None,
    trace_criteria: Mapping[str, Any] | None = None,
    district_search: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    is_platform = scope == "platform"
    pf_query = (
        _match_platform_request(
            platform_requests=ctx.platform_requests,
            consumed_indices=consumed_pf_reqs,
            executed_count_in_turn=executed_pf_count,
            event_criteria=effective_criteria,
        )
        if is_platform
        else None
    )
    district_diag = _build_district_diagnostics(
        req_args=req_args,
        applied_criteria=applied_criteria,
        district_search=district_search,
        expected_platform_plan=ctx.expected_platform_plan if is_platform else None,
        platform_query=pf_query,
        request_unmapped=request_unmapped if is_platform else False,
    )
    exp_eff = _as_mapping(ctx.expected_search_results.get(scope)).get(
        "effective_criteria"
    )
    criteria_diag = _evaluate_criteria_alignment(
        req_args=req_args,
        applied_criteria=applied_criteria,
        trace_criteria=trace_criteria,
        simulated=ctx.simulated,
        expected_effective=exp_eff
        if isinstance(exp_eff, Mapping)
        else ctx.prior_workspace_defaults,
    )
    if is_platform:
        providers_verdict, skip_verdict = build_platform_verdicts(
            req_args=req_args,
            platform_query=pf_query,
            source_statuses=source_statuses,
            expected_plan=ctx.expected_platform_plan,
            request_unmapped=request_unmapped,
        )
    else:
        providers_verdict = {
            "status": "not_applicable",
            "reason": "workspace_scope",
        }
        skip_verdict = {
            "status": "not_applicable",
            "reason": "workspace_scope",
        }
    return {
        "criteria": sanitize_criteria(
            effective_criteria, scope=scope, id_anonymizer=ctx.id_anonymizer
        ),
        "criteria_diagnostics": criteria_diag,
        "district_diagnostics": district_diag,
        "candidate_analysis": candidate_analysis,
        "providers_verdict": providers_verdict,
        "skip_district_priority_verdict": skip_verdict,
    }


def _extract_fallback_reasoning_args(
    turn: Mapping[str, Any],
) -> dict[str, list[Mapping[str, Any]]]:
    reasoning_args_by_scope: dict[str, list[Mapping[str, Any]]] = {
        "workspace": [],
        "platform": [],
    }
    for entry in safe_seq(turn.get("reasoning")):
        if not isinstance(entry, Mapping):
            continue
        for arg_entry in safe_seq(entry.get("arguments")):
            if (
                isinstance(arg_entry, Mapping)
                and arg_entry.get("tool") == "search_listings"
            ):
                args = arg_entry.get("args")
                if isinstance(args, Mapping) and args.get("scope") in (
                    "workspace",
                    "platform",
                ):
                    reasoning_args_by_scope[str(args["scope"])].append(args)
    return reasoning_args_by_scope


def _build_turn_search_diagnostics(
    *,
    turn: Mapping[str, Any],
    spec: Mapping[str, Any],
    turn_events: Sequence[dict[str, Any]],
    internal_raw_by_event_idx: Mapping[int, dict[str, Any]],
    call_ref_to_audit: Mapping[str, dict[str, Any]],
    observations: Sequence[dict[str, Any]],
    id_anonymizer: IdAnonymizer,
    prior_workspace_defaults: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    search_events = [
        (i, ev)
        for i, ev in enumerate(turn_events)
        if ev.get("tool") == "search_listings"
    ]
    if not search_events:
        # Fallback when tool_events are missing (e.g. legacy partial failure): build from new_traces safely
        # without pairing parallel completion order blindly.
        return _fallback_search_diagnostics_from_traces(
            turn=turn,
            spec=spec,
            observations=observations,
            id_anonymizer=id_anonymizer,
            prior_workspace_defaults=prior_workspace_defaults,
        )

    ctx = _build_turn_search_context(
        turn=turn,
        spec=spec,
        id_anonymizer=id_anonymizer,
        prior_workspace_defaults=prior_workspace_defaults,
    )
    executed_pf_count = sum(
        1
        for _, ev in search_events
        if ev.get("status") != "skipped"
        and isinstance(ev.get("search_projection"), Mapping)
        and ev["search_projection"].get("scope") == "platform"
    )
    consumed_pf_reqs: set[int] = set()
    diagnostics: list[dict[str, Any]] = []
    for idx, ev in search_events:
        proj = _as_mapping(ev.get("search_projection"))
        raw_proj = internal_raw_by_event_idx.get(idx, {})
        scope = str(proj.get("scope") or "unknown")
        call_ref = ev.get("call_ref")
        if ev.get("status") == "skipped":
            diagnostics.append(
                _skipped_search_diagnostic(
                    scope=scope,
                    call_ref=call_ref,
                    batch_ref=ev.get("batch_ref"),
                    request_index=ev.get("request_index"),
                    error_code=ev.get("error_code"),
                )
            )
            continue

        req_audit = (
            call_ref_to_audit.get(call_ref) if isinstance(call_ref, str) else None
        )
        req_args = _audit_to_raw_like_args(req_audit)
        obs = (
            _unique_search_receipt(observations, scope, call_ref=call_ref)
            if req_audit is not None and ev.get("request_index") is not None
            else None
        )
        applied_criteria = (
            proj.get("applied_criteria")
            if isinstance(proj.get("applied_criteria"), Mapping)
            else None
        )
        eff_criteria = (
            applied_criteria.get("effective")
            if applied_criteria is not None
            and isinstance(applied_criteria.get("effective"), Mapping)
            else {}
        )
        match_items = raw_proj.get("match_items") or ()
        pending_items = raw_proj.get("pending_items") or ()
        excluded_count = (
            raw_proj.get("excluded_count")
            if raw_proj.get("excluded_count") is not None
            else (obs.get("excluded_count") if obs else None)
        )
        candidate_analysis = analyze_candidate_sets(
            scope=scope,
            matches=[m.get("title") for m in match_items if isinstance(m, Mapping)],
            pending=[p.get("title") for p in pending_items if isinstance(p, Mapping)],
            empty_reason=proj.get("empty_reason")
            or (obs.get("empty_reason") if obs else None),
            stats=proj.get("stats") or (obs.get("stats") if obs else None),
            excluded_count=excluded_count,
            excluded_items=raw_proj.get("excluded_items") or (),
            exclude_ids_applied=_effective_exclude_ids(eff_criteria, req_args),
            match_items=match_items,
            pending_items=pending_items,
            id_anonymizer=id_anonymizer,
        )
        body = _evaluate_search_diagnostic_body(
            ctx=ctx,
            scope=scope,
            req_args=req_args,
            request_unmapped=req_args is None,
            effective_criteria=eff_criteria,
            candidate_analysis=candidate_analysis,
            source_statuses=proj.get("source_statuses") or [],
            executed_pf_count=executed_pf_count,
            consumed_pf_reqs=consumed_pf_reqs,
            applied_criteria=applied_criteria,
            trace_criteria=None,
            district_search=proj.get("district_search")
            if isinstance(proj.get("district_search"), Mapping)
            else None,
        )
        diagnostics.append(
            {
                "scope": scope,
                "status": ev.get("status"),
                "call_ref": call_ref,
                "batch_ref": ev.get("batch_ref"),
                "request_index": ev.get("request_index"),
                "error_code": ev.get("error_code"),
                "partial_failures": proj.get("partial_failures") or [],
                **body,
            }
        )
    return diagnostics


def _fallback_search_diagnostics_from_traces(
    *,
    turn: Mapping[str, Any],
    spec: Mapping[str, Any],
    observations: Sequence[dict[str, Any]],
    id_anonymizer: IdAnonymizer,
    prior_workspace_defaults: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    ctx = _build_turn_search_context(
        turn=turn,
        spec=spec,
        id_anonymizer=id_anonymizer,
        prior_workspace_defaults=prior_workspace_defaults,
    )
    reasoning_args_by_scope = _extract_fallback_reasoning_args(turn)
    traces = [
        tr
        for tr in safe_seq(turn.get("new_traces"))
        if isinstance(tr, Mapping) and tr.get("tool") == "search_listings"
    ]
    exec_counts = {
        "workspace": sum(
            1
            for tr in traces
            if tr.get("status") != "skipped" and tr.get("scope") == "workspace"
        ),
        "platform": sum(
            1
            for tr in traces
            if tr.get("status") != "skipped" and tr.get("scope") == "platform"
        ),
    }
    consumed_pf: set[int] = set()
    diagnostics: list[dict[str, Any]] = []
    for tr in traces:
        raw_scope = tr.get("scope")
        scope = raw_scope if raw_scope in ("workspace", "platform") else "unknown"
        if tr.get("status") == "skipped":
            diagnostics.append(_skipped_search_diagnostic(scope=scope))
            continue

        # Only map request args cleanly when 1:1 for that scope in the turn.
        scope_reqs = reasoning_args_by_scope.get(scope, ())
        unmapped = len(scope_reqs) != exec_counts.get(scope, 0) or len(scope_reqs) > 1
        req_args = scope_reqs[0] if (not unmapped and scope_reqs) else None
        obs = (
            _unique_search_receipt(observations, scope)
            if exec_counts.get(scope, 0) == 1
            else None
        )
        tr_criteria = (
            tr.get("criteria") if isinstance(tr.get("criteria"), Mapping) else {}
        )
        candidate_analysis = analyze_candidate_sets(
            scope=scope,
            matches=safe_seq(tr.get("matches")),
            pending=safe_seq(tr.get("pending")),
            empty_reason=obs.get("empty_reason") if obs else None,
            stats=obs.get("stats") if obs else None,
            excluded_count=obs.get("excluded_count") if obs else None,
            exclude_ids_applied=_effective_exclude_ids(tr_criteria, req_args),
            match_items=safe_seq(tr.get("match_facts")),
            pending_items=safe_seq(tr.get("pending_facts")),
            id_anonymizer=id_anonymizer,
        )
        body = _evaluate_search_diagnostic_body(
            ctx=ctx,
            scope=scope,
            req_args=req_args,
            request_unmapped=unmapped,
            effective_criteria=tr_criteria,
            candidate_analysis=candidate_analysis,
            source_statuses=[
                st
                for st in safe_seq(tr.get("source_statuses"))
                if isinstance(st, Mapping)
            ],
            executed_pf_count=exec_counts["platform"],
            consumed_pf_reqs=consumed_pf,
            applied_criteria=None,
            trace_criteria=tr_criteria,
            district_search=None,
        )
        diagnostics.append(
            {
                "scope": scope,
                "status": tr.get("status")
                if tr.get("status") in _ALLOWED_TOOL_EVENT_STATUSES
                else "completed",
                "call_ref": None,
                "batch_ref": None,
                "request_index": None,
                "error_code": None,
                "partial_failures": [],
                **body,
            }
        )
    return diagnostics


def _unique_preserve_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _register_scope_title_ref(
    known_ids_by_scope: dict[str, dict[str, set[str]]],
    *,
    scope: object,
    title: object,
    ref: object,
) -> None:
    if scope not in ("workspace", "platform") or not isinstance(ref, str) or not ref:
        return
    title_val, title_status = sanitize_fixture_string(
        title, allowed=OFFLINE_FIXTURE_TITLES
    )
    if title_status != "fixture_verified" or title_val is None:
        return
    known_ids_by_scope.setdefault(str(scope), {}).setdefault(title_val, set()).add(ref)


def _extract_workspace_db_refs(
    db_obj: object, *, id_anonymizer: IdAnonymizer
) -> tuple[list[str] | None, list[tuple[object, str]]]:
    if not isinstance(db_obj, Mapping):
        return None, []
    raw_facts = db_obj.get("listing_facts")
    if not isinstance(raw_facts, Sequence) or isinstance(raw_facts, (str, bytes)):
        return None, []
    refs: list[str] = []
    pairs: list[tuple[object, str]] = []
    for item in raw_facts:
        if not isinstance(item, Mapping):
            continue
        id_ref, _ = sanitize_anonymized_id(item.get("id"), anonymizer=id_anonymizer)
        if id_ref is not None:
            refs.append(id_ref)
            pairs.append((item.get("title"), id_ref))
    return _unique_preserve_order(refs), pairs


def _collect_turn_known_ids(
    known_ids_by_scope: dict[str, dict[str, set[str]]],
    *,
    turn: Mapping[str, Any],
    search_diags: Sequence[Mapping[str, Any]],
    turn_events: Sequence[Mapping[str, Any]],
    id_anonymizer: IdAnonymizer,
) -> list[str] | None:
    ws_all_refs, ws_pairs = _extract_workspace_db_refs(
        turn.get("db"), id_anonymizer=id_anonymizer
    )
    for title, id_ref in ws_pairs:
        _register_scope_title_ref(
            known_ids_by_scope, scope="workspace", title=title, ref=id_ref
        )
    for sd in search_diags:
        if sd.get("status") == "skipped":
            continue
        scope = sd.get("scope")
        if scope not in ("workspace", "platform"):
            continue
        ca = _as_mapping(sd.get("candidate_analysis"))
        for key in ("match_refs", "pending_refs", "excluded_items"):
            for item in safe_seq(ca.get(key)):
                if not isinstance(item, Mapping):
                    continue
                ref = (
                    item.get("snapshot_ref") or item.get("id_ref")
                    if scope == "platform"
                    else item.get("id_ref")
                )
                _register_scope_title_ref(
                    known_ids_by_scope,
                    scope=scope,
                    title=item.get("title"),
                    ref=ref,
                )
    for ev in turn_events:
        if ev.get("tool") != "compare_listings" or ev.get("status") == "skipped":
            continue
        proj = ev.get("comparison_projection")
        if not isinstance(proj, Mapping):
            continue
        scope = proj.get("scope")
        for item in safe_seq(proj.get("items")):
            if isinstance(item, Mapping):
                _register_scope_title_ref(
                    known_ids_by_scope,
                    scope=scope,
                    title=item.get("title"),
                    ref=item.get("id_ref"),
                )
    return ws_all_refs


def _resolve_expected_comparison_scope(
    args: Mapping[str, Any],
    *,
    tools_expect: Sequence[str],
    known_ids_by_scope: Mapping[str, Mapping[str, set[str]]],
) -> tuple[str | None, str | None]:
    raw_scope = args.get("scope")
    if raw_scope in ("workspace", "platform"):
        return str(raw_scope), None
    tool_scopes = {
        s for s in ("workspace", "platform") if f"compare_listings:{s}" in tools_expect
    }
    if len(tool_scopes) == 1:
        return next(iter(tool_scopes)), None
    if args.get("snapshot_ids") and not args.get("listing_ids"):
        return "platform", None
    if args.get("listing_ids") and not args.get("snapshot_ids"):
        return "workspace", None
    listing_refs = [r for r in safe_seq(args.get("listing_refs")) if isinstance(r, str)]
    if listing_refs:
        matched = [
            s
            for s in ("workspace", "platform")
            if all(known_ids_by_scope.get(s, {}).get(t) for t in listing_refs)
        ]
        if len(matched) == 1:
            return matched[0], None
        if len(matched) == 2:
            return None, "ambiguous_expected_comparison_scope"
    return None, "unresolved_expected_comparison_scope"


def _resolve_plan_call_expected_refs(
    call: Mapping[str, Any],
    *,
    tools_expect: Sequence[str],
    known_ids_by_scope: Mapping[str, Mapping[str, set[str]]],
    id_anonymizer: IdAnonymizer,
) -> tuple[str | None, list[str], str | None]:
    args = _as_mapping(call.get("arguments"))
    exp_scope, scope_err = _resolve_expected_comparison_scope(
        args, tools_expect=tools_expect, known_ids_by_scope=known_ids_by_scope
    )
    if exp_scope is None:
        return None, [], scope_err or "unresolved_expected_comparison_scope"
    id_key = "snapshot_ids" if exp_scope == "platform" else "listing_ids"
    raw_ids = [r for r in safe_seq(args.get(id_key)) if isinstance(r, str)]
    if raw_ids:
        refs = [
            ref
            for raw_id in raw_ids
            if (ref := sanitize_anonymized_id(raw_id, anonymizer=id_anonymizer)[0])
            is not None
        ]
        return exp_scope, _unique_preserve_order(refs), None

    listing_refs = [r for r in safe_seq(args.get("listing_refs")) if isinstance(r, str)]
    if not listing_refs:
        return None, [], "missing_expected_comparison_scope"
    scope_map = known_ids_by_scope.get(exp_scope, {})
    resolved: list[str] = []
    for title in listing_refs:
        ids = scope_map.get(title, set())
        if not ids:
            return None, [], "unresolved_expected_listing_ref"
        if len(ids) > 1:
            return None, [], "ambiguous_expected_id_mapping"
        resolved.append(next(iter(ids)))
    return exp_scope, _unique_preserve_order(resolved), None


def _collect_plan_compare_calls(spec: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    calls: list[Mapping[str, Any]] = []
    for step in safe_seq(spec.get("plan")):
        items = (
            step
            if isinstance(step, Sequence) and not isinstance(step, (str, bytes))
            else [step]
        )
        for call in items:
            if isinstance(call, Mapping) and call.get("tool") == "compare_listings":
                calls.append(call)
    return calls


def _extract_expected_comparison_plan(
    spec: Mapping[str, Any],
    *,
    known_ids_by_scope: Mapping[str, Mapping[str, set[str]]],
    id_anonymizer: IdAnonymizer,
) -> dict[str, Any]:
    expect = _as_mapping(spec.get("expect"))
    tools_expect = [t for t in safe_seq(expect.get("tools")) if isinstance(t, str)]
    plan_calls = _collect_plan_compare_calls(spec)
    if not plan_calls:
        expects_compare = ("shortest_commute" in expect) or any(
            t == "compare_listings" or t.startswith("compare_listings:")
            for t in tools_expect
        )
        return {
            "status": "missing_plan" if expects_compare else "not_specified",
            "reason": "missing_expected_comparison_scope",
            "plans_by_scope": {},
        }

    plans_by_scope: dict[str, list[str]] = {}
    for call in plan_calls:
        exp_scope, expected_refs, err = _resolve_plan_call_expected_refs(
            call,
            tools_expect=tools_expect,
            known_ids_by_scope=known_ids_by_scope,
            id_anonymizer=id_anonymizer,
        )
        if err is not None or exp_scope is None:
            return {
                "status": "unassessed",
                "reason": err or "unresolved_expected_comparison_scope",
                "plans_by_scope": {},
            }
        if exp_scope in plans_by_scope:
            return {
                "status": "unassessed",
                "reason": "ambiguous_expected_comparison_scope",
                "plans_by_scope": {},
            }
        plans_by_scope[exp_scope] = expected_refs

    return {"status": "resolved", "reason": None, "plans_by_scope": plans_by_scope}


def _extract_requested_comparison_scope(
    req_audit: Mapping[str, Any] | None, *, actual_scope: object
) -> tuple[str, list[str]]:
    req_args = _audit_to_raw_like_args(req_audit)
    if req_args is None:
        return "unknown", []
    if actual_scope == "platform":
        refs = _unique_preserve_order(
            [
                str(r)
                for r in safe_seq(req_args.get("snapshot_ids"))
                if isinstance(r, str)
            ]
        )
        return ("explicit_ids" if refs else "unknown"), refs
    if "listing_ids" in req_args and req_args.get("listing_ids") is not None:
        refs = _unique_preserve_order(
            [
                str(r)
                for r in safe_seq(req_args.get("listing_ids"))
                if isinstance(r, str)
            ]
        )
        return "explicit_ids", refs
    if actual_scope == "workspace":
        return "all_workspace", []
    return "unknown", []


def _evaluate_request_vs_expected(
    *,
    expected_refs: Sequence[str],
    requested_scope_mode: str,
    requested_refs: Sequence[str],
    ws_all_refs: Sequence[str] | None,
) -> tuple[str, list[str], list[str]]:
    if requested_scope_mode == "explicit_ids":
        source_refs: Sequence[str] = requested_refs
    elif requested_scope_mode == "all_workspace" and ws_all_refs is not None:
        source_refs = ws_all_refs
    else:
        return "missing_evidence", [], []
    req_missing = [r for r in expected_refs if r not in source_refs]
    req_extra = [r for r in source_refs if r not in expected_refs]
    req_status = "mismatched" if (req_missing or req_extra) else "matched"
    return req_status, req_missing, req_extra


def _stats_count_status(total: int | None, expected_count: int) -> str:
    if total is None:
        return "unknown"
    if total == expected_count:
        return "matched"
    return "under_count" if total < expected_count else "over_count"


def _evaluate_unpaginated_coverage(
    *,
    expected_refs: Sequence[str],
    requested_scope_mode: str,
    requested_refs: Sequence[str],
    displayed_refs: Sequence[str],
    req_status: str,
    req_missing: Sequence[str],
    req_extra: Sequence[str],
    display_scope: object,
    total: int | None,
    full_stats_available: bool,
) -> dict[str, Any]:
    missing_expected_refs = [r for r in expected_refs if r not in displayed_refs]
    unexpected_refs = (
        [r for r in requested_refs if r not in displayed_refs]
        if requested_scope_mode == "explicit_ids"
        else []
    )
    extra_refs = [r for r in displayed_refs if r not in expected_refs]
    stats_status = (
        "mismatched"
        if display_scope == "all" and total is not None and total != len(displayed_refs)
        else _stats_count_status(total, len(expected_refs))
    )
    has_mismatch = bool(
        missing_expected_refs
        or unexpected_refs
        or extra_refs
        or req_missing
        or req_extra
        or (total is not None and total != len(expected_refs))
        or stats_status == "mismatched"
    )
    return {
        "coverage_status": "scope_mismatch" if has_mismatch else "complete",
        "unassessed_reason": None,
        "missing_expected_refs": missing_expected_refs,
        "unexpected_refs": unexpected_refs,
        "extra_refs": extra_refs,
        "request_vs_expected_status": req_status,
        "stats_vs_expected_status": stats_status,
        "is_paginated": False,
        "full_stats_available": full_stats_available,
    }


def _evaluate_paginated_coverage(
    *,
    expected_refs: Sequence[str],
    displayed_extra: Sequence[str],
    req_status: str,
    req_missing: Sequence[str],
    req_extra: Sequence[str],
    total: int | None,
    full_stats_available: bool,
    is_paginated: bool,
) -> dict[str, Any]:
    missing_expected_refs = list(req_missing)
    extra_refs = _unique_preserve_order([*displayed_extra, *req_extra])
    if full_stats_available and total is not None:
        stats_status = _stats_count_status(total, len(expected_refs))
        if stats_status != "matched" or missing_expected_refs or extra_refs:
            cov_status, reason = "scope_mismatch", None
        elif req_status == "matched":
            cov_status, reason = "complete", None
        else:
            cov_status, reason = "unassessed", "paginated_without_request_id_evidence"
    else:
        stats_status = "missing_evidence"
        reason = "missing_full_comparison_stats"
        cov_status = (
            "scope_mismatch" if (missing_expected_refs or extra_refs) else "unassessed"
        )
    return {
        "coverage_status": cov_status,
        "unassessed_reason": reason,
        "missing_expected_refs": missing_expected_refs,
        "unexpected_refs": [],
        "extra_refs": extra_refs,
        "request_vs_expected_status": req_status,
        "stats_vs_expected_status": stats_status,
        "is_paginated": is_paginated,
        "full_stats_available": full_stats_available,
    }


def _has_full_comparison_stats(stats_scope: object, total: int | None) -> bool:
    return stats_scope in _FULL_COMPARISON_STATS_SCOPES and total is not None


def _comparison_pagination_state(
    proj: Mapping[str, Any], *, displayed_count: int
) -> tuple[object, int | None, bool, bool, bool]:
    stats_scope = proj.get("stats_scope")
    display_scope = proj.get("display_scope")
    page = safe_int(proj.get("page"))
    page_size = safe_int(proj.get("page_size"))
    total = safe_int(proj.get("total"))
    full_stats_available = _has_full_comparison_stats(stats_scope, total)
    is_paginated = (
        display_scope in ("page", "query_page", "query_page_slice")
        or (page is not None and page > 1)
        or (display_scope is None and total is not None and total > displayed_count)
    )
    expected_slice_nonempty = (
        total is not None
        and page_size is not None
        and page_size > 0
        and max(0, min(page_size, total - ((page or 1) - 1) * page_size)) > 0
    )
    missing_items = displayed_count == 0 and (
        not is_paginated or expected_slice_nonempty
    )
    return display_scope, total, full_stats_available, is_paginated, missing_items


def _assess_aligned_comparison_coverage(
    *,
    expected_refs: Sequence[str],
    requested_scope_mode: str,
    requested_refs: Sequence[str],
    ws_all_refs: Sequence[str] | None,
    displayed_refs: Sequence[str],
    proj: Mapping[str, Any],
) -> dict[str, Any]:
    (
        display_scope,
        total,
        full_stats_available,
        is_paginated,
        missing_items,
    ) = _comparison_pagination_state(proj, displayed_count=len(displayed_refs))
    req_status, req_missing, req_extra = _evaluate_request_vs_expected(
        expected_refs=expected_refs,
        requested_scope_mode=requested_scope_mode,
        requested_refs=requested_refs,
        ws_all_refs=ws_all_refs,
    )
    if expected_refs and missing_items:
        stats_status = (
            _stats_count_status(total, len(expected_refs))
            if full_stats_available
            else "missing_evidence"
        )
        return {
            "coverage_status": "missing_evidence",
            "unassessed_reason": "missing_comparison_items",
            "missing_expected_refs": [],
            "unexpected_refs": [],
            "extra_refs": [],
            "request_vs_expected_status": req_status,
            "stats_vs_expected_status": stats_status,
            "is_paginated": is_paginated,
            "full_stats_available": full_stats_available,
        }

    unpaginated_complete = (not is_paginated) and (
        display_scope == "all"
        or (full_stats_available and total == len(displayed_refs))
    )
    if unpaginated_complete:
        return _evaluate_unpaginated_coverage(
            expected_refs=expected_refs,
            requested_scope_mode=requested_scope_mode,
            requested_refs=requested_refs,
            displayed_refs=displayed_refs,
            req_status=req_status,
            req_missing=req_missing,
            req_extra=req_extra,
            display_scope=display_scope,
            total=total,
            full_stats_available=full_stats_available,
        )
    displayed_extra = [r for r in displayed_refs if r not in expected_refs]
    return _evaluate_paginated_coverage(
        expected_refs=expected_refs,
        displayed_extra=displayed_extra,
        req_status=req_status,
        req_missing=req_missing,
        req_extra=req_extra,
        total=total,
        full_stats_available=full_stats_available,
        is_paginated=is_paginated,
    )


def _fallback_comparison_diagnostics_from_traces(
    turn: Mapping[str, Any],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for tr in safe_seq(turn.get("new_traces")):
        if not isinstance(tr, Mapping) or tr.get("tool") != "compare_listings":
            continue
        commutes = safe_seq(tr.get("commutes"))
        titles = [
            sanitize_fixture_string(c.get("title"), allowed=OFFLINE_FIXTURE_TITLES)[0]
            for c in commutes
            if isinstance(c, Mapping)
        ]
        out.append(
            {
                "call_ref": None,
                "batch_ref": None,
                "request_index": None,
                "scope": "workspace",
                "expected_scope": None,
                "expected_refs": [],
                "requested_scope_mode": "unknown",
                "requested_refs": [],
                "compared_refs": [],
                "displayed_refs": [],
                "coverage_status": "missing_evidence" if not titles else "unmapped",
                "unassessed_reason": "missing_comparison_evidence"
                if not titles
                else None,
                "missing_expected_refs": [],
                "unexpected_refs": [],
                "extra_refs": [],
                "request_vs_expected_status": "missing_evidence",
                "stats_vs_expected_status": "missing_evidence",
                "is_paginated": False,
                "full_stats_available": False,
                "stats_scope": None,
                "display_scope": None,
                "page": None,
                "page_size": None,
                "total": len(commutes),
                "qualified_count": None,
                "incomplete_count": None,
                "excluded_count": None,
                "shortest_title": None,
            }
        )
    return out


def _seed_comparison_local_known_ids(
    turn: Mapping[str, Any],
    comp_events: Sequence[Mapping[str, Any]],
    known_ids_by_scope: Mapping[str, Mapping[str, set[str]]] | None,
    id_anonymizer: IdAnonymizer,
) -> tuple[dict[str, dict[str, set[str]]], list[str] | None]:
    local_known: dict[str, dict[str, set[str]]] = {
        sc: {t: set(refs) for t, refs in mp.items()}
        for sc, mp in (known_ids_by_scope or {}).items()
    }
    db_ws_refs, ws_pairs = _extract_workspace_db_refs(
        turn.get("db"), id_anonymizer=id_anonymizer
    )
    for title, id_ref in ws_pairs:
        _register_scope_title_ref(
            local_known, scope="workspace", title=title, ref=id_ref
        )
    for ev in comp_events:
        proj = ev.get("comparison_projection")
        if not isinstance(proj, Mapping):
            continue
        for item in safe_seq(proj.get("items")):
            if isinstance(item, Mapping):
                _register_scope_title_ref(
                    local_known,
                    scope=proj.get("scope"),
                    title=item.get("title"),
                    ref=item.get("id_ref"),
                )
    return local_known, db_ws_refs


def _build_unmatched_comparison_verdict(
    proj: Mapping[str, Any],
    expected_plan: Mapping[str, Any],
    turn_scopes_executed: set[object],
) -> tuple[str | None, dict[str, Any]]:
    is_paginated = proj.get("display_scope") in (
        "page",
        "query_page",
        "query_page_slice",
    )
    full_stats = _has_full_comparison_stats(
        proj.get("stats_scope"), safe_int(proj.get("total"))
    )
    plans_by_scope = expected_plan["plans_by_scope"]
    if expected_plan["status"] == "resolved":
        unmatched = [sc for sc in plans_by_scope if sc not in turn_scopes_executed]
        if unmatched:
            expected_scope = unmatched[0] if len(unmatched) == 1 else None
            return expected_scope, {
                "coverage_status": "source_mismatch",
                "unassessed_reason": None,
                "missing_expected_refs": [],
                "unexpected_refs": [],
                "extra_refs": [],
                "request_vs_expected_status": "source_mismatch",
                "stats_vs_expected_status": "source_mismatch",
                "is_paginated": is_paginated,
                "full_stats_available": full_stats,
            }
        reason = "missing_expected_comparison_scope"
    else:
        reason = str(expected_plan["reason"] or "missing_expected_comparison_scope")
    return None, {
        "coverage_status": "unassessed",
        "unassessed_reason": reason,
        "missing_expected_refs": [],
        "unexpected_refs": [],
        "extra_refs": [],
        "request_vs_expected_status": "unassessed",
        "stats_vs_expected_status": "unassessed",
        "is_paginated": is_paginated,
        "full_stats_available": full_stats,
    }


def _build_turn_comparison_diagnostics(
    *,
    turn: Mapping[str, Any],
    spec: Mapping[str, Any],
    turn_events: Sequence[dict[str, Any]],
    call_ref_to_audit: Mapping[str, dict[str, Any]],
    prior_search_match_refs: Sequence[str] = (),
    id_anonymizer: IdAnonymizer,
    known_ids_by_scope: Mapping[str, Mapping[str, set[str]]] | None = None,
    ws_all_refs: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    del prior_search_match_refs  # Deprecated: never infer expectations from last hit.
    comp_events = [
        ev
        for ev in turn_events
        if ev.get("tool") == "compare_listings" and ev.get("status") != "skipped"
    ]
    if not comp_events:
        return _fallback_comparison_diagnostics_from_traces(turn)

    local_known, db_ws_refs = _seed_comparison_local_known_ids(
        turn, comp_events, known_ids_by_scope, id_anonymizer
    )
    effective_ws_all_refs = db_ws_refs if ws_all_refs is None else list(ws_all_refs)
    expected_plan = _extract_expected_comparison_plan(
        spec, known_ids_by_scope=local_known, id_anonymizer=id_anonymizer
    )
    turn_scopes_executed = {
        ev["comparison_projection"].get("scope")
        for ev in comp_events
        if isinstance(ev.get("comparison_projection"), Mapping)
    }

    out: list[dict[str, Any]] = []
    for ev in comp_events:
        proj = ev.get("comparison_projection")
        if not isinstance(proj, Mapping):
            continue
        call_ref = ev.get("call_ref")
        actual_scope = proj.get("scope")
        req_audit = (
            call_ref_to_audit.get(call_ref) if isinstance(call_ref, str) else None
        )
        req_mode, req_refs = _extract_requested_comparison_scope(
            req_audit, actual_scope=actual_scope
        )
        displayed_refs = [
            str(item["id_ref"])
            for item in safe_seq(proj.get("items"))
            if isinstance(item, Mapping) and isinstance(item.get("id_ref"), str)
        ]
        plans_by_scope = expected_plan["plans_by_scope"]
        if expected_plan["status"] == "resolved" and actual_scope in plans_by_scope:
            expected_scope: str | None = str(actual_scope)
            expected_refs = list(plans_by_scope[expected_scope])
            verdict = _assess_aligned_comparison_coverage(
                expected_refs=expected_refs,
                requested_scope_mode=req_mode,
                requested_refs=req_refs,
                ws_all_refs=effective_ws_all_refs,
                displayed_refs=displayed_refs,
                proj=proj,
            )
        else:
            expected_refs = []
            expected_scope, verdict = _build_unmatched_comparison_verdict(
                proj, expected_plan, turn_scopes_executed
            )

        out.append(
            {
                "call_ref": call_ref,
                "batch_ref": ev.get("batch_ref"),
                "request_index": ev.get("request_index"),
                "scope": actual_scope,
                "expected_scope": expected_scope,
                "expected_refs": expected_refs,
                "requested_scope_mode": req_mode,
                "requested_refs": req_refs,
                "compared_refs": displayed_refs,
                "displayed_refs": displayed_refs,
                **verdict,
                "stats_scope": proj.get("stats_scope"),
                "display_scope": proj.get("display_scope"),
                "page": proj.get("page"),
                "page_size": proj.get("page_size"),
                "total": proj.get("total"),
                "qualified_count": proj.get("qualified_count"),
                "incomplete_count": proj.get("incomplete_count"),
                "excluded_count": proj.get("excluded_count"),
                "shortest_title": proj.get("shortest_title"),
            }
        )
    return out


def _detect_skip_anomalies(
    *,
    turn: Mapping[str, Any],
    turn_events: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    anomalies: list[dict[str, Any]] = []
    decision = turn.get("decision")
    by_batch: dict[str | None, list[dict[str, Any]]] = {}
    for ev in turn_events:
        by_batch.setdefault(ev.get("batch_ref"), []).append(ev)

    for batch_ref, events in by_batch.items():
        rejected_indices = [
            cidx
            for e in events
            if e.get("status") == "rejected"
            and (cidx := safe_int(e.get("call_index"))) is not None
        ]
        earliest_reject = min(rejected_indices) if rejected_indices else None
        for ev in events:
            if ev.get("status") != "skipped":
                continue
            cidx = safe_int(ev.get("call_index"))
            valid_after_reject = (
                decision == "reject"
                and earliest_reject is not None
                and cidx is not None
                and cidx > earliest_reject
            )
            if not valid_after_reject:
                anomalies.append(
                    {
                        "call_ref": ev.get("call_ref"),
                        "batch_ref": batch_ref,
                        "tool": ev.get("tool"),
                        "reason": "unexpected_skipped_tool",
                    }
                )
            proj = ev.get("search_projection")
            if isinstance(proj, Mapping) and (
                proj.get("has_fabricated_results_while_skipped")
                or proj.get("match_count")
                or proj.get("pending_count")
            ):
                anomalies.append(
                    {
                        "call_ref": ev.get("call_ref"),
                        "batch_ref": batch_ref,
                        "tool": ev.get("tool"),
                        "reason": "skipped_fabricated_results",
                    }
                )
    return anomalies


def _sanitize_approval_diagnostics(
    turn: Mapping[str, Any],
    *,
    call_anonymizer: IdAnonymizer,
    batch_anonymizer: IdAnonymizer,
    card_anonymizer: IdAnonymizer,
    id_anonymizer: IdAnonymizer,
) -> dict[str, Any]:
    raw_decision = turn.get("decision")
    decision = (
        None
        if raw_decision is None
        else safe_choice(raw_decision, ALLOWED_DECISIONS, fallback="unknown")
    )
    decision_card_ref, _ = sanitize_anonymized_id(
        turn.get("decision_card_id"), anonymizer=card_anonymizer
    )
    raw_card = turn.get("pending_card")
    pending_card: dict[str, Any] | None = None
    if isinstance(raw_card, Mapping):
        card_ref, _ = sanitize_anonymized_id(
            raw_card.get("id"), anonymizer=card_anonymizer
        )
        call_ref, _ = sanitize_anonymized_id(
            raw_card.get("tool_call_id"), anonymizer=call_anonymizer
        )
        trigger_ref, _ = sanitize_anonymized_id(
            raw_card.get("trigger_message_id"),
            anonymizer=batch_anonymizer,
            allow_int=True,
        )
        tool_name = sanitize_tool_name(raw_card.get("tool_name"))
        raw_args = raw_card.get("arguments")
        args_audit = (
            audit_tool_arguments(tool_name, raw_args, id_anonymizer=id_anonymizer)
            if isinstance(raw_args, Mapping)
            else None
        )
        pending_card = {
            "card_ref": card_ref,
            "tool": tool_name,
            "status": safe_choice(
                raw_card.get("status"), ALLOWED_APPROVAL_STATUSES, fallback="unknown"
            ),
            "call_ref": call_ref,
            "trigger_ref": trigger_ref,
            "args_audit": args_audit,
        }

    approvals_out: list[dict[str, Any]] = []
    for raw_a in safe_seq(turn.get("approvals")):
        if not isinstance(raw_a, Mapping):
            continue
        card_ref, _ = sanitize_anonymized_id(
            raw_a.get("id"), anonymizer=card_anonymizer
        )
        call_ref, _ = sanitize_anonymized_id(
            raw_a.get("tool_call_id"), anonymizer=call_anonymizer
        )
        trigger_ref, _ = sanitize_anonymized_id(
            raw_a.get("trigger_message_id"),
            anonymizer=batch_anonymizer,
            allow_int=True,
        )
        res = raw_a.get("result") if isinstance(raw_a.get("result"), Mapping) else {}
        listing_ref, _ = sanitize_anonymized_id(
            res.get("listing_id"), anonymizer=id_anonymizer
        )
        approvals_out.append(
            {
                "card_ref": card_ref,
                "tool": sanitize_tool_name(raw_a.get("tool")),
                "status": safe_choice(
                    raw_a.get("status"), ALLOWED_APPROVAL_STATUSES, fallback="unknown"
                ),
                "call_ref": call_ref,
                "trigger_ref": trigger_ref,
                "result_status": safe_choice(
                    res.get("status"), ALLOWED_APPROVAL_STATUSES, fallback="none"
                )
                if res
                else None,
                "listing_ref": listing_ref,
            }
        )
    return {
        "decision": decision,
        "decision_card_ref": decision_card_ref,
        "pending_card": pending_card,
        "approvals": approvals_out,
    }


def _compute_db_diff(
    prev_db: object, curr_db: object, *, id_anonymizer: IdAnonymizer
) -> dict[str, Any]:
    if not isinstance(curr_db, Mapping):
        return {"status": "missing"}
    if not isinstance(prev_db, Mapping):
        return {"status": "initial"}

    prev_budget = safe_int(prev_db.get("budget"))
    curr_budget = safe_int(curr_db.get("budget"))
    prev_ws = _as_mapping(prev_db.get("workspace"))
    curr_ws = _as_mapping(curr_db.get("workspace"))
    ws_changed = [
        k
        for k in (
            "city",
            "max_monthly_rent_cny",
            "lease_months",
            "destination_address",
            "preferences_text",
        )
        if prev_ws.get(k) != curr_ws.get(k)
    ]

    def _facts_map(db_map: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
        out: dict[str, Mapping[str, Any]] = {}
        for item in safe_seq(db_map.get("listing_facts")):
            if isinstance(item, Mapping) and item.get("id") is not None:
                out[str(item["id"])] = item
        return out

    prev_facts = _facts_map(prev_db)
    curr_facts = _facts_map(curr_db)
    added_listings = []
    for raw_id, item in curr_facts.items():
        if raw_id in prev_facts:
            continue
        id_ref, _ = sanitize_anonymized_id(raw_id, anonymizer=id_anonymizer)
        title_val, _ = sanitize_fixture_string(
            item.get("title"), allowed=OFFLINE_FIXTURE_TITLES
        )
        city_val, _ = sanitize_fixture_string(
            item.get("city"), allowed=OFFLINE_FIXTURE_CITIES
        )
        added_listings.append(
            {
                "id_ref": id_ref,
                "title": title_val or "[REDACTED]",
                "city": city_val,
                "monthly_rent_cny": safe_int(item.get("monthly_rent_cny")),
                "min_lease_months": safe_int(item.get("min_lease_months")),
                "source_kind": safe_choice(
                    item.get("source_kind"), _ALLOWED_SOURCE_KINDS, fallback="unknown"
                ),
            }
        )
    removed_listings = []
    for raw_id, item in prev_facts.items():
        if raw_id in curr_facts:
            continue
        id_ref, _ = sanitize_anonymized_id(raw_id, anonymizer=id_anonymizer)
        title_val, _ = sanitize_fixture_string(
            item.get("title"), allowed=OFFLINE_FIXTURE_TITLES
        )
        removed_listings.append({"id_ref": id_ref, "title": title_val or "[REDACTED]"})

    prev_mems = [
        str(m) for m in safe_seq(prev_db.get("memories")) if isinstance(m, str)
    ]
    curr_mems = [
        str(m) for m in safe_seq(curr_db.get("memories")) if isinstance(m, str)
    ]
    added_memories = [
        sanitize_fixture_string(m, allowed=OFFLINE_FIXTURE_MEMORIES)[0] or "[REDACTED]"
        for m in curr_mems
        if m not in prev_mems
    ]
    prev_appts = safe_int(prev_db.get("appointments"))
    curr_appts = safe_int(curr_db.get("appointments"))
    appts_delta = (
        curr_appts - prev_appts
        if prev_appts is not None and curr_appts is not None
        else None
    )
    return {
        "status": "computed",
        "budget_changed": prev_budget != curr_budget,
        "budget_before": prev_budget,
        "budget_after": curr_budget,
        "workspace_changed_fields": ws_changed,
        "added_listings": added_listings,
        "removed_listings": removed_listings,
        "added_memories": added_memories,
        "appointments_delta": appts_delta,
    }


def _build_comparison_deviations(
    turn_no: int, comparison_diagnostics: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    deviations: list[dict[str, Any]] = []
    for comp in comparison_diagnostics:
        cov = comp.get("coverage_status")
        refs = {
            "turn": turn_no,
            "request_index": comp.get("request_index"),
            "call_ref": comp.get("call_ref"),
            "batch_ref": comp.get("batch_ref"),
        }
        if cov == "source_mismatch":
            deviations.append(
                {
                    "category": "model_parameter_error",
                    "reason_code": "comparison_source_mismatch",
                    "error_turn": turn_no,
                    "scope": "compare_listings",
                    "expected": {"scope": comp.get("expected_scope")},
                    "actual": {"scope": comp.get("scope")},
                    "refs": refs,
                }
            )
            continue
        if cov != "scope_mismatch":
            continue
        req_mismatch = comp.get("request_vs_expected_status") == "mismatched"
        if req_mismatch:
            cat = "model_parameter_error"
        elif comp.get("requested_scope_mode") in (
            "explicit_ids",
            "all_workspace",
        ) or comp.get("unexpected_refs"):
            cat = "execution_deviation"
        else:
            cat = "model_parameter_error"
        deviations.append(
            {
                "category": cat,
                "reason_code": "comparison_scope_mismatch",
                "error_turn": turn_no,
                "scope": "compare_listings",
                "expected": {
                    "expected_refs": list(safe_seq(comp.get("expected_refs"))),
                    "missing_expected_refs": list(
                        safe_seq(comp.get("missing_expected_refs"))
                    ),
                },
                "actual": {
                    "requested_refs": list(safe_seq(comp.get("requested_refs"))),
                    "compared_refs": list(safe_seq(comp.get("compared_refs"))),
                    "extra_refs": list(safe_seq(comp.get("extra_refs"))),
                    "unexpected_refs": list(safe_seq(comp.get("unexpected_refs"))),
                    "total": comp.get("total"),
                    "stats_scope": comp.get("stats_scope"),
                    "display_scope": comp.get("display_scope"),
                },
                "refs": refs,
            }
        )
    return deviations


def _collect_comparison_unassessed_items(
    turn_reports: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for t in turn_reports:
        for comp in safe_seq(t.get("comparison_diagnostics")):
            if not isinstance(comp, Mapping):
                continue
            cov = comp.get("coverage_status")
            reason = comp.get("unassessed_reason")
            target = (
                f"turn:{t['turn']}:"
                f"{comp.get('call_ref') or comp.get('scope') or 'compare_listings'}"
            )
            if cov == "unassessed" or reason:
                items.append(
                    {
                        "scope": "comparison_coverage",
                        "target": target,
                        "reason": str(reason or "comparison_unassessed"),
                    }
                )
            elif cov == "missing_evidence":
                items.append(
                    {
                        "scope": "comparison_coverage",
                        "target": target,
                        "reason": "missing_comparison_evidence",
                    }
                )
    return items


def _build_invalid_tool_argument_deviations(
    turn_no: int, turn_requests: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    deviations: list[dict[str, Any]] = []
    for req in turn_requests:
        req_idx = safe_int(req.get("request_index"))
        for tc in safe_seq(req.get("tool_calls")):
            if isinstance(tc, Mapping) and not tc.get("closed_set_valid"):
                deviations.append(
                    {
                        "category": "model_parameter_error",
                        "reason_code": "invalid_tool_arguments",
                        "error_turn": turn_no,
                        "scope": f"tool_call:{sanitize_tool_name(tc.get('tool'))}",
                        "expected": {"closed_set_valid": True},
                        "actual": {
                            "unknown_field_count": tc.get("unknown_field_count"),
                            "type_errors": list(safe_seq(tc.get("type_errors"))),
                            "enum_errors": list(safe_seq(tc.get("enum_errors"))),
                            "range_errors": list(safe_seq(tc.get("range_errors"))),
                        },
                        "refs": {
                            "turn": turn_no,
                            "request_index": req_idx,
                            "call_ref": tc.get("call_ref"),
                        },
                    }
                )
    return deviations


def _build_search_deviation(
    *,
    turn_no: int,
    sd: Mapping[str, Any],
    category: str,
    reason_code: str,
    expected: dict[str, Any],
    actual: dict[str, Any],
) -> dict[str, Any]:
    scope = str(sd.get("scope") or "unknown")
    return {
        "category": category,
        "reason_code": reason_code,
        "error_turn": turn_no,
        "scope": f"search_listings:{scope}",
        "expected": expected,
        "actual": actual,
        "refs": {
            "turn": turn_no,
            "request_index": sd.get("request_index"),
            "call_ref": sd.get("call_ref"),
            "batch_ref": sd.get("batch_ref"),
        },
    }


def _build_search_source_and_provider_deviations(
    turn_no: int, sd: Mapping[str, Any]
) -> list[dict[str, Any]]:
    deviations: list[dict[str, Any]] = []
    pv = sd.get("providers_verdict") or {}
    health = pv.get("source_health_verdict") or {}
    pv_reasons = set(safe_seq(pv.get("mismatch_reasons")))
    err_code = sd.get("error_code")

    if (
        health.get("status") == "mismatched"
        or (isinstance(err_code, str) and err_code in ALLOWED_SOURCE_FAILURE_CODES)
    ) and "requested_providers_mismatch" not in pv_reasons:
        deviations.append(
            _build_search_deviation(
                turn_no=turn_no,
                sd=sd,
                category="source_failure",
                reason_code=err_code or "source_status_not_ok",
                expected={"source_status": "ok"},
                actual={
                    "source_statuses": pv.get("source_statuses") or [],
                    "health_status": health.get("status"),
                },
            )
        )
    if pv.get("status") != "mismatched":
        return deviations
    if (
        "requested_providers_mismatch" in pv_reasons
        or "invalid_provider_in_request" in pv_reasons
    ):
        deviations.append(
            _build_search_deviation(
                turn_no=turn_no,
                sd=sd,
                category="model_parameter_error",
                reason_code="providers_mismatch",
                expected={"providers": pv.get("expected")},
                actual={
                    "requested": pv.get("requested"),
                    "executed": pv.get("executed"),
                },
            )
        )
    elif "executed_providers_mismatch" in pv_reasons:
        deviations.append(
            _build_search_deviation(
                turn_no=turn_no,
                sd=sd,
                category="execution_deviation",
                reason_code="executed_providers_mismatch",
                expected={"providers": pv.get("requested") or pv.get("expected")},
                actual={"executed": pv.get("executed")},
            )
        )
    return deviations


def _build_search_filter_deviations(
    turn_no: int, sd: Mapping[str, Any]
) -> list[dict[str, Any]]:
    deviations: list[dict[str, Any]] = []
    sv = sd.get("skip_district_priority_verdict") or {}
    sv_reasons = set(safe_seq(sv.get("mismatch_reasons")))
    if sv.get("status") == "mismatched":
        if "requested_flag_mismatch" in sv_reasons:
            deviations.append(
                _build_search_deviation(
                    turn_no=turn_no,
                    sd=sd,
                    category="model_parameter_error",
                    reason_code="skip_district_priority_mismatch",
                    expected={"skip_district_priority": sv.get("expected")},
                    actual={
                        "requested": sv.get("requested"),
                        "executed": sv.get("executed"),
                    },
                )
            )
        elif "executed_flag_mismatch" in sv_reasons:
            deviations.append(
                _build_search_deviation(
                    turn_no=turn_no,
                    sd=sd,
                    category="execution_deviation",
                    reason_code="executed_flag_mismatch",
                    expected={"skip_district_priority": sv.get("requested")},
                    actual={"executed": sv.get("executed")},
                )
            )

    cd = sd.get("criteria_diagnostics") or {}
    if cd.get("status") == "mismatched":
        hint = cd.get("attribution_hint") or "execution_deviation"
        deviations.append(
            _build_search_deviation(
                turn_no=turn_no,
                sd=sd,
                category=hint,
                reason_code=(
                    "requested_criteria_mismatch"
                    if hint == "model_parameter_error"
                    else "effective_criteria_mismatch"
                ),
                expected={"mismatch_fields": cd.get("mismatch_fields")},
                actual={"effective": cd.get("effective")},
            )
        )

    district_alignment = (sd.get("district_diagnostics") or {}).get(
        "target_alignment"
    ) or {}
    if district_alignment.get("status") == "mismatched":
        category = district_alignment.get("attribution_hint") or "execution_deviation"
        deviations.append(
            _build_search_deviation(
                turn_no=turn_no,
                sd=sd,
                category=category,
                reason_code="target_district_mismatch",
                expected={"target_district": district_alignment.get("expected")},
                actual={
                    "requested": district_alignment.get("requested"),
                    "executed": district_alignment.get("executed"),
                },
            )
        )
    return deviations


def _build_search_candidate_deviations(
    turn_no: int, sd: Mapping[str, Any]
) -> list[dict[str, Any]]:
    ca = sd.get("candidate_analysis") or {}
    if ca.get("dedup_basis_status") == "insufficient_dedup_evidence":
        return [
            _build_search_deviation(
                turn_no=turn_no,
                sd=sd,
                category="insufficient_evidence",
                reason_code="insufficient_dedup_evidence",
                expected={"dedup_basis_status": "verified_all_excluded"},
                actual={
                    "dedup_basis_status": ca.get("dedup_basis_status"),
                    "excluded_count": ca.get("excluded_count"),
                    "empty_reason": ca.get("empty_reason"),
                },
            )
        ]
    if ca.get("empty_basis_status") == "missing":
        return [
            _build_search_deviation(
                turn_no=turn_no,
                sd=sd,
                category="insufficient_evidence",
                reason_code="empty_basis_missing",
                expected={"empty_basis_status": "explicit_empty_reason"},
                actual={"missing_fields": ca.get("missing_fields")},
            )
        ]
    return []


def _build_search_deviations(
    turn_no: int, search_diagnostics: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    deviations: list[dict[str, Any]] = []
    for sd in search_diagnostics:
        if sd.get("status") == "skipped":
            continue
        deviations.extend(_build_search_source_and_provider_deviations(turn_no, sd))
        deviations.extend(_build_search_filter_deviations(turn_no, sd))
        deviations.extend(_build_search_candidate_deviations(turn_no, sd))
    return deviations


def _build_skip_anomaly_deviations(
    turn_no: int, skip_anomalies: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    return [
        {
            "category": "execution_deviation",
            "reason_code": str(sa.get("reason") or "unexpected_skipped_tool"),
            "error_turn": turn_no,
            "scope": str(sa.get("tool") or "tool"),
            "expected": {"status": "completed"},
            "actual": {"status": "skipped"},
            "refs": {
                "turn": turn_no,
                "call_ref": sa.get("call_ref"),
                "batch_ref": sa.get("batch_ref"),
            },
        }
        for sa in skip_anomalies
    ]


def _build_failed_tool_event_deviations(
    turn_no: int,
    turn_events: Sequence[Mapping[str, Any]],
    existing_deviations: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    # Keep equality-based list lookup so call_ref=None deduplicates like prior scans.
    seen_call_refs = [d.get("refs", {}).get("call_ref") for d in existing_deviations]
    deviations: list[dict[str, Any]] = []
    for ev in turn_events:
        call_ref = ev.get("call_ref")
        if ev.get("status") not in ("failed", "error") or call_ref in seen_call_refs:
            continue
        seen_call_refs.append(call_ref)
        err_code = ev.get("error_code")
        cat = (
            "source_failure"
            if isinstance(err_code, str) and err_code in ALLOWED_SOURCE_FAILURE_CODES
            else "execution_deviation"
        )
        deviations.append(
            {
                "category": cat,
                "reason_code": err_code or "tool_execution_failed",
                "error_turn": turn_no,
                "scope": str(ev.get("tool") or "tool"),
                "expected": {"status": "completed"},
                "actual": {"status": ev.get("status"), "error_code": err_code},
                "refs": {
                    "turn": turn_no,
                    "request_index": ev.get("request_index"),
                    "call_ref": call_ref,
                    "batch_ref": ev.get("batch_ref"),
                },
            }
        )
    return deviations


def _extract_turn_deviations(
    *,
    turn_no: int,
    turn_requests: Sequence[Mapping[str, Any]],
    turn_events: Sequence[Mapping[str, Any]],
    search_diagnostics: Sequence[Mapping[str, Any]],
    comparison_diagnostics: Sequence[Mapping[str, Any]],
    skip_anomalies: Sequence[Mapping[str, Any]],
    approval_diag: Mapping[str, Any],
    db_diff: Mapping[str, Any],
) -> list[dict[str, Any]]:
    deviations: list[dict[str, Any]] = []
    # 1. Invalid tool arguments on model requests.
    deviations.extend(_build_invalid_tool_argument_deviations(turn_no, turn_requests))
    # 2. Search diagnostics deviations (source failure vs model parameter vs execution vs dedup/empty).
    deviations.extend(_build_search_deviations(turn_no, search_diagnostics))
    # 3. Comparison scope deviations.
    deviations.extend(_build_comparison_deviations(turn_no, comparison_diagnostics))
    # 4. Skip anomalies.
    deviations.extend(_build_skip_anomaly_deviations(turn_no, skip_anomalies))
    # 5. Failed tool events (deduped by call_ref, including None) and rejected write persistence.
    deviations.extend(
        _build_failed_tool_event_deviations(turn_no, turn_events, deviations)
    )
    if (
        approval_diag.get("decision") == "reject"
        and db_diff.get("status") == "computed"
        and (
            db_diff.get("budget_changed")
            or db_diff.get("added_listings")
            or db_diff.get("added_memories")
            or (db_diff.get("appointments_delta") or 0) != 0
        )
    ):
        deviations.append(
            {
                "category": "execution_deviation",
                "reason_code": "rejected_write_persisted",
                "error_turn": turn_no,
                "scope": "db",
                "expected": {"db_changed": False},
                "actual": {"db_changed": True},
                "refs": {
                    "turn": turn_no,
                    "card_ref": approval_diag.get("decision_card_ref"),
                },
            }
        )
    return deviations


def _sanitize_failure(raw_failure: object) -> dict[str, Any] | None:
    if not isinstance(raw_failure, Mapping):
        return None
    stage = safe_choice(
        raw_failure.get("stage"), ALLOWED_FAILURE_STAGES, fallback="execution"
    )
    error_code = safe_error_code(raw_failure.get("error_code"))
    judge_loc = raw_failure.get("judge_location")
    safe_loc = (
        judge_loc if isinstance(judge_loc, str) and len(judge_loc) <= 120 else None
    )
    if safe_loc is not None and any(
        ch in safe_loc for ch in ("\\", "/", "sk-", "http")
    ):
        safe_loc = None
    return {
        "stage": stage,
        "error_code": error_code,
        "failed_turn": safe_int(raw_failure.get("failed_turn")),
        "task_status": None
        if raw_failure.get("task_status") is None
        else safe_choice(
            raw_failure.get("task_status"), ALLOWED_TASK_STATUSES, fallback="unknown"
        ),
        "http_status": safe_http_status(raw_failure.get("http_status")),
        "judge_location": safe_loc,
    }


def _resolve_root_cause_and_first_deviation(
    *,
    passed: bool,
    failure: Mapping[str, Any] | None,
    assessment: Mapping[str, Any],
    turn_deviations: Sequence[dict[str, Any]],
    turn_count: int,
    model_calls_total: int,
) -> tuple[str, str, dict[str, Any] | None]:
    if failure is not None:
        stage = str(failure.get("stage") or "execution")
        error_code = str(failure.get("error_code") or "unknown_error")
        discovered_turn = safe_int(failure.get("failed_turn"))
        if discovered_turn is None and stage == "judge" and turn_count > 0:
            discovered_turn = turn_count

        if stage == "config" or error_code in _EVAL_BLOCKER_CODES:
            dev = {
                "category": "eval_blocker",
                "reason_code": error_code,
                "error_turn": discovered_turn if stage != "config" else None,
                "discovered_turn": discovered_turn,
                "discovered_stage": stage,
                "scope": "config" if stage == "config" else "eval",
                "expected": "configured" if stage == "config" else "eval_ready",
                "actual": error_code,
                "refs": {
                    "stage": stage,
                    "error_code": error_code,
                    **(
                        {"turn": discovered_turn} if discovered_turn is not None else {}
                    ),
                },
            }
            return "eval_blocker", "eval_blocker", dev

        if stage == "timeout":
            dev = {
                "category": "insufficient_evidence",
                "reason_code": error_code,
                "error_turn": discovered_turn,
                "discovered_turn": discovered_turn,
                "discovered_stage": "timeout",
                "scope": "turn",
                "expected": "completed",
                "actual": error_code,
                "refs": {"stage": "timeout", "turn": discovered_turn},
            }
            return "insufficient_evidence", "insufficient_evidence", dev

        if turn_deviations:
            first = dict(turn_deviations[0])
            first["discovered_turn"] = discovered_turn or first.get("error_turn")
            first["discovered_stage"] = stage
            if failure.get("judge_location"):
                first["refs"] = {
                    **dict(first.get("refs") or {}),
                    "judge_location": failure["judge_location"],
                }
            cat = str(first["category"])
            return (
                cat,
                _ROOT_CAUSE_TO_PRIMARY_CATEGORY.get(cat, "model_behavior"),
                first,
            )

        if stage == "approval":
            cat = (
                "eval_blocker"
                if error_code in ("intent_ambiguous", "intent_missing_args")
                else "model_behavior"
            )
            dev = {
                "category": cat,
                "reason_code": error_code,
                "error_turn": discovered_turn,
                "discovered_turn": discovered_turn,
                "discovered_stage": "approval",
                "scope": "approval",
                "expected": "valid_approval_intent",
                "actual": error_code,
                "refs": {"stage": "approval", "turn": discovered_turn},
            }
            return cat, _ROOT_CAUSE_TO_PRIMARY_CATEGORY[cat], dev

        if stage in ("http", "task"):
            dev = {
                "category": "execution_deviation",
                "reason_code": error_code,
                "error_turn": discovered_turn,
                "discovered_turn": discovered_turn,
                "discovered_stage": stage,
                "scope": stage,
                "expected": "completed",
                "actual": error_code,
                "refs": {
                    "stage": stage,
                    "turn": discovered_turn,
                    "http_status": failure.get("http_status"),
                },
            }
            return "execution_deviation", "program_bug", dev

        # Fallback judge failure without earlier turn deviation
        dev = {
            "category": "model_behavior",
            "reason_code": error_code,
            "error_turn": discovered_turn,
            "discovered_turn": discovered_turn,
            "discovered_stage": stage,
            "scope": "strict_judge",
            "expected": "passed",
            "actual": error_code,
            "refs": {
                "stage": stage,
                "turn": discovered_turn,
                "judge_location": failure.get("judge_location"),
            },
        }
        return "model_behavior", "model_behavior", dev

    if (
        turn_count == 0
        or model_calls_total == 0
        or assessment.get("overall_status") == "unassessed"
    ):
        dev = {
            "category": "insufficient_evidence",
            "reason_code": "insufficient_run_evidence",
            "error_turn": None,
            "discovered_turn": None,
            "discovered_stage": "diagnostics",
            "scope": "run",
            "expected": "observed_turns_and_requests",
            "actual": {
                "turn_count": turn_count,
                "model_calls_total": model_calls_total,
            },
            "refs": {},
        }
        return "insufficient_evidence", "insufficient_evidence", dev

    if turn_deviations:
        first = dict(turn_deviations[0])
        first["discovered_turn"] = first.get("error_turn")
        first["discovered_stage"] = "diagnostics"
        cat = str(first["category"])
        return cat, _ROOT_CAUSE_TO_PRIMARY_CATEGORY.get(cat, "model_behavior"), first

    if passed and assessment.get("overall_status") == "passed":
        return "passed", "passed", None

    exec_order = assessment.get("execution_order")
    hard = assessment.get("hard_failures")
    if (
        not passed
        and assessment.get("overall_status") == "passed"
        and isinstance(hard, Mapping)
        and hard.get("status") == "passed"
        and isinstance(exec_order, Mapping)
        and exec_order.get("status") == "equivalent_reordered"
    ):
        return "strict_path_difference", "strict_path_difference", None

    return "model_behavior", "model_behavior", None


def _is_approval_path_difference(
    failure: Mapping[str, Any] | None, assessment: Mapping[str, Any]
) -> bool:
    """A strict mismatch may be explained by a verified change in approvals."""
    if not failure or failure.get("error_code") != "judge_failed":
        return False
    order = _as_mapping(assessment.get("execution_order"))
    return assessment.get("overall_status") == "passed" and any(
        tag in ("extra_rejected_proposal", "reordered_independent_writes")
        for tag in safe_seq(order.get("tags"))
    )


def _step_expectations(
    specs: list[dict[str, Any]],
    turns: Sequence[Mapping[str, Any]],
    *,
    simulated: bool,
    group_approvals: bool,
) -> list[dict[str, Any]]:
    """Align expected facts only. Keep all request ranges on the raw timeline."""
    if simulated:
        # The ambiguous prompt and its follow-ups share the continuation search.
        by_goal: dict[int | None, dict[str, Any]] = {
            goal: specs[index] for goal, index in CORE_05_GOAL_SPEC_INDEX.items()
        }
        return [by_goal.get(safe_int(t.get("simulation_goal")), {}) for t in turns]
    if group_approvals:
        return [
            spec
            for spec, group in zip(specs, group_turns_by_user_turn(turns), strict=False)
            for _ in group
        ]
    return specs


def _resolve_report_assessment(
    *,
    safe_case: str,
    raw_turns: Sequence[Mapping[str, Any]],
    report: Mapping[str, Any],
    expected_count: int,
    http_calls: int,
    safe_failure: Mapping[str, Any] | None,
    simulated: bool,
    extra_rules: Sequence[ExtraRejectRule],
) -> dict[str, Any]:
    report_assessment = report.get("assessment")
    if isinstance(report_assessment, Mapping):
        return dict(report_assessment)
    if safe_case in CASES and raw_turns:
        try:
            return assess_dialogue_case(
                safe_case,
                raw_turns,
                failure=safe_failure,
                http_calls=http_calls,
                max_http_calls=safe_int(report.get("max_http_calls")),
                platform_queries=safe_int(report.get("platform_queries")) or 0,
                match_intents=True,
                simulated=simulated,
                extra_reject_rules=extra_rules,
            )
        except Exception:
            return fallback_unassessed_assessment(expected_turns=expected_count)
    return fallback_unassessed_assessment(expected_turns=expected_count)


def _project_turn_events(
    turn: Mapping[str, Any],
    *,
    turn_no: int,
    turn_idx: int,
    call_anonymizer: IdAnonymizer,
    batch_anonymizer: IdAnonymizer,
    id_anonymizer: IdAnonymizer,
    correlation_index: _RequestCorrelationIndex,
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]], list[dict[str, Any]]]:
    raw_events = turn.get("tool_events")
    turn_events: list[dict[str, Any]] = []
    internal_raw_by_idx: dict[int, dict[str, Any]] = {}
    if isinstance(raw_events, Sequence) and not isinstance(raw_events, (str, bytes)):
        for ev_raw in raw_events:
            if not isinstance(ev_raw, Mapping):
                continue
            proj_ev, raw_search_info = _project_tool_event(
                ev_raw,
                call_anonymizer=call_anonymizer,
                batch_anonymizer=batch_anonymizer,
                id_anonymizer=id_anonymizer,
                correlation_index=correlation_index,
                turn_idx=turn_idx,
            )
            if raw_search_info is not None:
                internal_raw_by_idx[len(turn_events)] = raw_search_info
            turn_events.append(proj_ev)
        return turn_events, internal_raw_by_idx, []
    if safe_seq(turn.get("new_traces")):
        return (
            turn_events,
            internal_raw_by_idx,
            [
                {
                    "scope": "tool_events",
                    "target": f"turn:{turn_no}",
                    "reason": "missing_tool_events",
                }
            ],
        )
    return turn_events, internal_raw_by_idx, []


def _collect_unassessed_items(
    *,
    extra_unassessed: Sequence[dict[str, Any]],
    turn_reports: Sequence[Mapping[str, Any]],
    redacted_reply_turns: Sequence[int],
    efficiency: Mapping[str, Any],
    assessment: Mapping[str, Any],
) -> list[dict[str, Any]]:
    unassessed_items: list[dict[str, Any]] = list(extra_unassessed)
    if redacted_reply_turns:
        unassessed_items.append(
            {
                "scope": "reply_text",
                "target": f"turns:{redacted_reply_turns}",
                "reason": "reply_prose_redacted_for_safety",
            }
        )
    for t in turn_reports:
        for sd in t["search_diagnostics"]:
            missing = sd["candidate_analysis"]["missing_fields"]
            if missing:
                unassessed_items.append(
                    {
                        "scope": "search_candidates",
                        "target": f"turn:{t['turn']}:{sd['scope']}",
                        "reason": "missing_search_candidate_evidence",
                        "missing_fields": missing,
                    }
                )
            if sd["providers_verdict"].get("status") == "missing_evidence":
                unassessed_items.append(
                    {
                        "scope": "platform_providers",
                        "target": f"turn:{t['turn']}",
                        "reason": "missing_platform_provider_evidence",
                    }
                )
            source_health = sd["providers_verdict"].get("source_health_verdict") or {}
            if source_health.get("status") == "missing_evidence":
                unassessed_items.append(
                    {
                        "scope": "platform_source_health",
                        "target": f"turn:{t['turn']}",
                        "reason": "missing_platform_source_health_evidence",
                    }
                )
            if sd["skip_district_priority_verdict"].get("status") == "missing_evidence":
                unassessed_items.append(
                    {
                        "scope": "skip_district_priority",
                        "target": f"turn:{t['turn']}",
                        "reason": "missing_skip_district_priority_evidence",
                    }
                )
            target_alignment = sd["district_diagnostics"].get("target_alignment") or {}
            if target_alignment.get("status") == "missing_evidence":
                unassessed_items.append(
                    {
                        "scope": "platform_target_district",
                        "target": f"turn:{t['turn']}:{sd['scope']}",
                        "reason": "missing_target_district_evidence",
                    }
                )
    unassessed_items.extend(_collect_comparison_unassessed_items(turn_reports))
    usage = efficiency["token_usage"]
    if usage["status"] in ("missing", "not_called"):
        unassessed_items.append(
            {
                "scope": "token_usage",
                "target": "model_requests",
                "reason": f"token_usage_{usage['status']}",
            }
        )
    if usage["cache_status"] in ("missing", "partial"):
        unassessed_items.append(
            {
                "scope": "cache_usage",
                "target": "model_requests",
                "reason": f"cache_telemetry_{usage['cache_status']}",
            }
        )
    manual_review = assessment.get("manual_review")
    if isinstance(manual_review, Mapping) and manual_review.get("required"):
        unassessed_items.append(
            {
                "scope": "manual_review",
                "target": "prose_semantics",
                "reason": "manual_review_pending",
            }
        )
    return unassessed_items


def _summarize_safety(
    *,
    model_requests: Sequence[Mapping[str, Any]],
    turn_reports: Sequence[Mapping[str, Any]],
    redacted_reply_turns: list[int],
) -> dict[str, Any]:
    return {
        "raw_traces_written_to_disk": False,
        "raw_ids_exposed": False,
        "thinking_blocks_detected": sum(
            1 for r in model_requests if r.get("had_thinking_blocks")
        ),
        "thinking_content_exposed": False,
        "redacted_reply_turns": redacted_reply_turns,
        "redacted_input_turns": [
            t["turn"] for t in turn_reports if t["input_sanitization"]["redacted"]
        ],
        "invalid_tool_argument_calls": sum(
            1
            for r in model_requests
            for c in safe_seq(r.get("tool_calls"))
            if isinstance(c, Mapping) and not c.get("closed_set_valid")
        ),
    }


def build_model_diagnostics(
    *,
    case: str,
    turns: Sequence[Mapping[str, Any]],
    provider: ObservedModelProvider | None,
    report: Mapping[str, Any],
) -> dict[str, Any]:
    """Build sanitized, closed-set per-turn/per-request diagnostics for model evals."""
    safe_case = case if case in CASES else "unknown_case"
    expected_specs: list[dict[str, Any]] = (
        list(source_cases()[safe_case]["turns"]) if safe_case in CASES else []
    )
    raw_turns = [t for t in safe_seq(turns) if isinstance(t, Mapping)]
    report_map = _as_mapping(report)
    interaction = report_map.get("interaction")
    simulated = safe_case == "core-05" and interaction == "simulated"
    intent_mode = interaction == "intent" or simulated
    extra_rules = extra_reject_rules_for_case(safe_case) if intent_mode else ()

    id_anonymizer = (
        provider.id_anonymizer
        if provider is not None
        else IdAnonymizer(prefix="id_ref")
    )
    call_anonymizer = (
        provider.call_anonymizer
        if provider is not None
        else IdAnonymizer(prefix="call_ref")
    )
    batch_anonymizer = IdAnonymizer(prefix="batch_ref")
    card_anonymizer = IdAnonymizer(prefix="card_ref")

    model_requests = list(provider.records) if provider is not None else []
    observations = (
        list(provider.latest_search_observations) if provider is not None else []
    )
    trusted_replies = (
        frozenset(provider.trusted_fixture_replies)
        if provider is not None
        else frozenset()
    )
    is_offline_fixture = bool(
        getattr(provider, "_is_offline_fixture", False)
        if provider is not None
        else False
    )

    report_mode = safe_choice(report_map.get("mode"), _ALLOWED_MODES, fallback="model")
    safe_provider_name = (
        report_map.get("model_provider")
        if report_map.get("model_provider") in _ALLOWED_MODEL_PROVIDERS
        else None
    )
    safe_model_name = (
        "configured" if report_map.get("model_name") == "configured" else "unconfigured"
    )
    safe_failure = _sanitize_failure(report_map.get("failure"))
    expected_count = len(CORE_05_GOAL_SPEC_INDEX) if simulated else len(expected_specs)
    assessment = _resolve_report_assessment(
        safe_case=safe_case,
        raw_turns=raw_turns,
        report=report_map,
        expected_count=expected_count,
        http_calls=len(model_requests),
        safe_failure=safe_failure,
        simulated=simulated,
        extra_rules=extra_rules,
    )

    turn_reports: list[dict[str, Any]] = []
    all_deviations: list[dict[str, Any]] = []
    extra_unassessed: list[dict[str, Any]] = []
    known_ids_by_scope: dict[str, dict[str, set[str]]] = {}
    latest_ws_all_refs: list[str] | None = None
    prev_db: Mapping[str, Any] | None = None

    correlation_index = _build_request_correlation_index(
        raw_turns,
        model_requests,
        provider_present=provider is not None,
        call_anonymizer=call_anonymizer,
        batch_anonymizer=batch_anonymizer,
    )
    expected_specs = _step_expectations(
        expected_specs,
        raw_turns,
        simulated=simulated,
        group_approvals=bool(extra_rules),
    )
    for idx, turn in enumerate(raw_turns):
        turn_no = safe_int(turn.get("turn")) or (idx + 1)
        spec = expected_specs[idx] if idx < len(expected_specs) else {}

        turn_slice = correlation_index.turn_slices[idx]
        range_status = turn_slice.status
        turn_requests = turn_slice.requests
        if range_status == "missing" and (safe_int(turn.get("model_calls")) or 0) > 0:
            extra_unassessed.append(
                {
                    "scope": "request_range",
                    "target": f"turn:{turn_no}",
                    "reason": "missing_request_slice",
                }
            )
        elif range_status == "out_of_bounds":
            extra_unassessed.append(
                {
                    "scope": "request_range",
                    "target": f"turn:{turn_no}",
                    "reason": "request_slice_out_of_bounds",
                }
            )

        turn_events, internal_raw_by_idx, missing_events = _project_turn_events(
            turn,
            turn_no=turn_no,
            turn_idx=idx,
            call_anonymizer=call_anonymizer,
            batch_anonymizer=batch_anonymizer,
            id_anonymizer=id_anonymizer,
            correlation_index=correlation_index,
        )
        extra_unassessed.extend(missing_events)

        prev_ws_defaults = (
            prev_db.get("workspace")
            if isinstance(prev_db, Mapping)
            and isinstance(prev_db.get("workspace"), Mapping)
            else None
        )
        search_diags = _build_turn_search_diagnostics(
            turn=turn,
            spec=spec,
            turn_events=turn_events,
            internal_raw_by_event_idx=internal_raw_by_idx,
            call_ref_to_audit=turn_slice.call_ref_to_audit,
            observations=turn_slice.search_receipts(observations),
            id_anonymizer=id_anonymizer,
            prior_workspace_defaults=prev_ws_defaults,
        )
        turn_ws_all_refs = _collect_turn_known_ids(
            known_ids_by_scope,
            turn=turn,
            search_diags=search_diags,
            turn_events=turn_events,
            id_anonymizer=id_anonymizer,
        )
        if turn_ws_all_refs is not None:
            latest_ws_all_refs = turn_ws_all_refs
        comparison_diags = _build_turn_comparison_diagnostics(
            turn=turn,
            spec=spec,
            turn_events=turn_events,
            call_ref_to_audit=turn_slice.call_ref_to_audit,
            id_anonymizer=id_anonymizer,
            known_ids_by_scope=known_ids_by_scope,
            ws_all_refs=latest_ws_all_refs,
        )

        skip_anomalies = _detect_skip_anomalies(turn=turn, turn_events=turn_events)
        approval_diag = _sanitize_approval_diagnostics(
            turn,
            call_anonymizer=call_anonymizer,
            batch_anonymizer=batch_anonymizer,
            card_anonymizer=card_anonymizer,
            id_anonymizer=id_anonymizer,
        )
        curr_db = turn.get("db") if isinstance(turn.get("db"), Mapping) else None
        db_diff = _compute_db_diff(prev_db, curr_db, id_anonymizer=id_anonymizer)
        if curr_db is not None:
            prev_db = curr_db

        turn_devs = _extract_turn_deviations(
            turn_no=turn_no,
            turn_requests=turn_requests,
            turn_events=turn_events,
            search_diagnostics=search_diags,
            comparison_diagnostics=comparison_diags,
            skip_anomalies=skip_anomalies,
            approval_diag=approval_diag,
            db_diff=db_diff,
        )
        all_deviations.extend(turn_devs)

        reply_sanitization = sanitize_reply_text(
            turn.get("reply"),
            is_offline_fixture_context=is_offline_fixture,
            trusted_replies=trusted_replies if is_offline_fixture else None,
        )
        turn_reports.append(
            {
                "turn": turn_no,
                "input_sanitization": sanitize_input_text(turn.get("input")),
                "reply_sanitization": reply_sanitization,
                "decision": approval_diag["decision"],
                "decision_card_ref": approval_diag["decision_card_ref"],
                "task_status": safe_choice(
                    turn.get("task_status"), ALLOWED_TASK_STATUSES, fallback="unknown"
                ),
                "pending": None
                if turn.get("pending") is None
                else sanitize_tool_name(turn.get("pending")),
                "model_calls": safe_int(turn.get("model_calls")) or 0,
                "request_range": {
                    "start": turn_slice.start,
                    "end": turn_slice.end,
                    "status": range_status,
                    "request_indices": [
                        r.get("request_index")
                        for r in turn_requests
                        if safe_int(r.get("request_index")) is not None
                    ],
                },
                "requests": turn_requests,
                "tool_events": turn_events,
                "search_diagnostics": search_diags,
                "comparison_diagnostics": comparison_diags,
                "skip_anomalies": skip_anomalies,
                "approval_diagnostics": approval_diag,
                "db_summary": sanitize_db_summary(curr_db),
                "db_diff": db_diff,
                "deviations": turn_devs,
            }
        )

    platform_queries = safe_int(report_map.get("platform_queries")) or 0
    efficiency = summarize_efficiency(model_requests, platform_queries=platform_queries)
    passed = bool(report_map.get("passed", False))

    # Keep the strict failure in the report. Let the existing path-difference
    # classifier handle verified approval reorderings without a factual deviation.
    approval_difference = intent_mode and _is_approval_path_difference(
        safe_failure, assessment
    )
    root_cause, primary_category, first_dev = _resolve_root_cause_and_first_deviation(
        passed=passed,
        failure=None if approval_difference else safe_failure,
        assessment=assessment,
        turn_deviations=all_deviations,
        turn_count=len(turn_reports),
        model_calls_total=efficiency["model_calls_total"],
    )

    redacted_turns = [
        t["turn"] for t in turn_reports if t["reply_sanitization"]["redacted"]
    ]
    unassessed_items = _collect_unassessed_items(
        extra_unassessed=extra_unassessed,
        turn_reports=turn_reports,
        redacted_reply_turns=redacted_turns,
        efficiency=efficiency,
        assessment=assessment,
    )
    safety = _summarize_safety(
        model_requests=model_requests,
        turn_reports=turn_reports,
        redacted_reply_turns=redacted_turns,
    )

    return {
        "schema_version": "v2_model_diagnostics_1",
        "case": safe_case,
        "mode": report_mode,
        "passed": passed,
        "primary_category": primary_category,
        "root_cause": root_cause,
        "verification_scope": "facts_and_traces_only",
        "manual_review_required": True,
        "provider_status": "observed" if provider is not None else "missing",
        "model_provider": safe_provider_name,
        "model_name": safe_model_name,
        "failure": safe_failure,
        "first_provable_deviation": first_dev,
        "deviations": all_deviations,
        "assessment": assessment,
        "efficiency": efficiency,
        "tool_argument_audit_summary": audit_tool_summary(turn_reports, model_requests),
        "safety": safety,
        "unassessed_items": unassessed_items,
        "turns": turn_reports,
        "model_requests": model_requests,
    }


def render_model_diagnostics(diagnostics: Mapping[str, Any]) -> str:
    """Render sanitized model diagnostics dictionary into human-readable Markdown."""
    case = str(diagnostics.get("case") or "unknown_case")
    passed = bool(diagnostics.get("passed", False))
    primary_category = str(diagnostics.get("primary_category") or "unknown")
    root_cause = str(diagnostics.get("root_cause") or "unknown")
    eff = _as_mapping(diagnostics.get("efficiency"))
    usage = _as_mapping(eff.get("token_usage"))
    req_totals = _as_mapping(eff.get("request_volume_totals"))
    tool_totals = _as_mapping(eff.get("tool_result_volume_totals"))
    safety = _as_mapping(diagnostics.get("safety"))

    lines: list[str] = [
        f"# V2 Model Dialogue Diagnostics: {case}",
        "",
        "## Summary",
        "",
        f"- **Case**: `{case}` | **Passed**: `{passed}` | **Primary Category**: `{primary_category}` | **Root Cause**: `{root_cause}`",
        f"- **Provider**: `{diagnostics.get('model_provider')}` (`model_name={diagnostics.get('model_name')}`, `provider_status={diagnostics.get('provider_status')}`)",
        f"- **Efficiency**: `model_calls_total={eff.get('model_calls_total', 0)}`, `total_request_duration_ms={eff.get('total_request_duration_ms')}`, "
        f"`estimated_input_tokens_total={req_totals.get('estimated_input_tokens_total', 0)}`, "
        f"`latest_tool_result_bytes_total={tool_totals.get('latest_tool_result_bytes_total', 0)}`",
        f"- **Token Usage**: `status={usage.get('status')}`, `input={usage.get('input_tokens')}`, "
        f"`output={usage.get('output_tokens')}`, `total={usage.get('total_tokens')}`, "
        f"`cache_read={usage.get('cache_read_tokens')}` (`{usage.get('cache_read_status')}`), "
        f"`cache_write={usage.get('cache_write_tokens')}` (`{usage.get('cache_write_status')}`)",
        f"- **Safety**: `raw_ids_exposed={safety.get('raw_ids_exposed', False)}`, "
        f"`thinking_blocks_detected={safety.get('thinking_blocks_detected', 0)}`, "
        f"`redacted_reply_turns={safety.get('redacted_reply_turns', [])}`",
    ]

    failure = diagnostics.get("failure")
    if isinstance(failure, Mapping):
        lines.append(
            f"- **Failure**: `stage={failure.get('stage')}`, `error_code={failure.get('error_code')}`, "
            f"`failed_turn={failure.get('failed_turn')}`, `judge_location={failure.get('judge_location')}`"
        )

    first_dev = diagnostics.get("first_provable_deviation")
    if isinstance(first_dev, Mapping):
        lines.extend(
            [
                "",
                "## First Provable Deviation",
                "",
                f"- **Category**: `{first_dev.get('category')}` | **Reason**: `{first_dev.get('reason_code')}` | **Scope**: `{first_dev.get('scope')}`",
                f"- **Turns**: `error_turn={first_dev.get('error_turn')}`, `discovered_turn={first_dev.get('discovered_turn')}`, `discovered_stage={first_dev.get('discovered_stage')}`",
                f"- **Expected**: `{first_dev.get('expected')}`",
                f"- **Actual**: `{first_dev.get('actual')}`",
                f"- **Refs**: `{first_dev.get('refs')}`",
            ]
        )

    lines.extend(["", "## Per-Turn Traceability", ""])
    for turn in safe_seq(diagnostics.get("turns")):
        if not isinstance(turn, Mapping):
            continue
        inp = turn.get("input_sanitization") or {}
        rep = turn.get("reply_sanitization") or {}
        inp_text = (
            inp.get("text")
            if not inp.get("redacted")
            else f"[REDACTED:{inp.get('status')}]"
        )
        rep_text = (
            rep.get("text")
            if not rep.get("redacted")
            else f"[REDACTED:{rep.get('reason')}]"
        )
        rr = turn.get("request_range") or {}
        lines.append(
            f"### Turn {turn.get('turn')} (`task_status={turn.get('task_status')}`, `decision={turn.get('decision')}`, "
            f"`requests={rr.get('start')}..{rr.get('end')}` `{rr.get('status')}`)"
        )
        lines.append(f"- Input: {inp_text}")
        lines.append(f"- Reply: {rep_text}")

        for req in safe_seq(turn.get("requests")):
            if not isinstance(req, Mapping):
                continue
            ru = req.get("usage") or {}
            rv = req.get("request_volume") or {}
            tv = req.get("tool_result_volume") or {}
            ov = req.get("output_volume") or {}
            lines.append(
                f"  - Request #{req.get('request_index')} (`{req.get('method')}`, `duration_ms={req.get('duration_ms')}`, "
                f"`stop={req.get('stop_reason')}`): in={ru.get('input_tokens')}, out={ru.get('output_tokens')}, "
                f"cache_read={ru.get('cache_read_tokens')}, req_bytes={rv.get('request_bytes')}, "
                f"latest_tool_bytes={tv.get('latest_tool_result_bytes')}, out_bytes={ov.get('response_text_bytes')}"
            )

        for ev in safe_seq(turn.get("tool_events")):
            if not isinstance(ev, Mapping):
                continue
            lines.append(
                f"  - ToolEvent `{ev.get('tool')}` (`call_ref={ev.get('call_ref')}`, `batch_ref={ev.get('batch_ref')}`, "
                f"`req={ev.get('request_index')}`, `call_index={ev.get('call_index')}`, "
                f"`completion_order={ev.get('completion_order')}`, `duration_ms={ev.get('duration_ms')}`, "
                f"`status={ev.get('status')}`, `error_code={ev.get('error_code')}`)"
            )

        for sd in safe_seq(turn.get("search_diagnostics")):
            if not isinstance(sd, Mapping):
                continue
            ca = sd.get("candidate_analysis") or {}
            if sd.get("status") == "skipped":
                lines.append(
                    f"  - Search `{sd.get('scope')}` (`call_ref={sd.get('call_ref')}`): status=skipped"
                )
                continue
            lines.append(
                f"  - Search `{sd.get('scope')}` (`call_ref={sd.get('call_ref')}`): "
                f"matches={ca.get('match_count')}, pending={ca.get('pending_count')}, "
                f"excluded={ca.get('excluded_count')}, empty_basis={ca.get('empty_basis_status')}, "
                f"dedup_basis={ca.get('dedup_basis_status')}, "
                f"providers={(sd.get('providers_verdict') or {}).get('status')}, "
                f"skip_district_priority={(sd.get('skip_district_priority_verdict') or {}).get('status')}"
            )

        for comp in safe_seq(turn.get("comparison_diagnostics")):
            if not isinstance(comp, Mapping):
                continue
            lines.append(
                f"  - Compare (`call_ref={comp.get('call_ref')}`, `scope={comp.get('scope')}`): "
                f"coverage={comp.get('coverage_status')}, compared={len(safe_seq(comp.get('compared_refs')))}, "
                f"displayed_shortest_available={comp.get('shortest_title')} "
                "(本页已显示可用耗时中的最短，含非合格项，不代表合格排名)"
            )

        for sa in safe_seq(turn.get("skip_anomalies")):
            if isinstance(sa, Mapping):
                lines.append(
                    f"  - SkipAnomaly (`call_ref={sa.get('call_ref')}`, `tool={sa.get('tool')}`): `{sa.get('reason')}`"
                )

        app = turn.get("approval_diagnostics") or {}
        if app.get("pending_card") or app.get("approvals"):
            pc = app.get("pending_card")
            if isinstance(pc, Mapping):
                lines.append(
                    f"  - PendingCard (`card_ref={pc.get('card_ref')}`, `tool={pc.get('tool')}`, "
                    f"`call_ref={pc.get('call_ref')}`, `trigger_ref={pc.get('trigger_ref')}`, `status={pc.get('status')}`)"
                )
            for a in safe_seq(app.get("approvals")):
                if isinstance(a, Mapping):
                    lines.append(
                        f"  - Approval (`card_ref={a.get('card_ref')}`, `tool={a.get('tool')}`, "
                        f"`status={a.get('status')}`, `call_ref={a.get('call_ref')}`, `trigger_ref={a.get('trigger_ref')}`)"
                    )

        diff = turn.get("db_diff") or {}
        if diff.get("status") == "computed":
            lines.append(
                f"  - DB Diff: budget_changed={diff.get('budget_changed')} ({diff.get('budget_before')}->{diff.get('budget_after')}), "
                f"added_listings={len(safe_seq(diff.get('added_listings')))}, "
                f"added_memories={len(safe_seq(diff.get('added_memories')))}, "
                f"appointments_delta={diff.get('appointments_delta')}"
            )

    unassessed = safe_seq(diagnostics.get("unassessed_items"))
    if unassessed:
        lines.extend(["", "## Unassessed Items", ""])
        for item in unassessed:
            if isinstance(item, Mapping):
                lines.append(
                    f"- `{item.get('scope')}` (`{item.get('target')}`): `{item.get('reason')}`"
                )
    return "\n".join(lines) + "\n"
