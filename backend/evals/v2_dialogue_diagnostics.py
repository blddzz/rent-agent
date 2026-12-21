"""Isolated V2 offline dialogue diagnostics runner (core-05 and mixed-08 only)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import Any

from evals.v2_dialogue_assessment import assess_dialogue_case
from evals.v2_dialogue_evidence import (
    ALLOWED_APPROVAL_STATUSES as _ALLOWED_APPROVAL_STATUSES,
)
from evals.v2_dialogue_evidence import (
    ALLOWED_DECISIONS as _ALLOWED_DECISIONS,
)
from evals.v2_dialogue_evidence import (
    ALLOWED_FAILURE_STAGES as _ALLOWED_FAILURE_STAGES,
)
from evals.v2_dialogue_evidence import (
    ALLOWED_TASK_STATUSES as _ALLOWED_TASK_STATUSES,
)
from evals.v2_dialogue_evidence import (
    IdAnonymizer,
    ObservedModelProvider,
    analyze_candidate_sets,
    audit_tool_arguments,
    safe_exception_name,
    sanitize_reply_text,
    sanitize_tool_name,
)
from evals.v2_dialogue_evidence import (
    audit_tool_summary as _audit_tool_summary,
)
from evals.v2_dialogue_evidence import (
    build_platform_verdicts as _build_platform_verdicts,
)
from evals.v2_dialogue_evidence import (
    classify_primary_category as _classify_primary_category,
)
from evals.v2_dialogue_evidence import (
    extract_expected_platform_plan as _extract_expected_platform_plan,
)
from evals.v2_dialogue_evidence import (
    fallback_unassessed_assessment as _fallback_unassessed_assessment,
)
from evals.v2_dialogue_evidence import (
    safe_choice as _safe_choice,
)
from evals.v2_dialogue_evidence import (
    safe_error_code as _safe_error_code,
)
from evals.v2_dialogue_evidence import (
    safe_http_status as _safe_http_status,
)
from evals.v2_dialogue_evidence import (
    safe_int as _safe_int,
)
from evals.v2_dialogue_evidence import (
    safe_judge_reason as _safe_judge_reason,
)
from evals.v2_dialogue_evidence import (
    safe_seq as _safe_seq,
)
from evals.v2_dialogue_evidence import (
    sanitize_criteria as _sanitize_criteria,
)
from evals.v2_dialogue_evidence import (
    sanitize_db_summary as _sanitize_db_summary,
)
from evals.v2_dialogue_evidence import (
    sanitize_input_text as _sanitize_input_text,
)
from evals.v2_dialogue_evidence import (
    summarize_efficiency as _summarize_efficiency,
)
from evals.v2_dialogue_judge import assert_case, assert_model_case
from evals.v2_dialogue_model_diagnostics import (
    build_model_diagnostics,
    render_model_diagnostics,
)
from evals.v2_dialogue_offline import (
    CASES,
    DialogueTurnFailure,
    OfflineModel,
    execute_v2_case,
    offline_only,
    source_cases,
)

__all__ = [
    "build_model_diagnostics",
    "main",
    "render_model_diagnostics",
    "run_diagnostic_case",
    "write_diagnostic_artifacts",
]


def _extract_turn_tool_audits(
    raw_reasoning: object, *, id_anonymizer: IdAnonymizer | None = None
) -> list[dict[str, Any]]:
    audits: list[dict[str, Any]] = []
    for entry in _safe_seq(raw_reasoning):
        if not isinstance(entry, Mapping):
            continue
        for arg_entry in _safe_seq(entry.get("arguments")):
            if not isinstance(arg_entry, Mapping):
                continue
            audits.append(
                audit_tool_arguments(
                    arg_entry.get("tool"),
                    arg_entry.get("args"),
                    id_anonymizer=id_anonymizer,
                )
            )
    return audits


def _extract_search_request_args(
    raw_reasoning: object, *, scope: str
) -> list[Mapping[str, Any]]:
    matched: list[Mapping[str, Any]] = []
    for entry in _safe_seq(raw_reasoning):
        if not isinstance(entry, Mapping):
            continue
        for arg_entry in _safe_seq(entry.get("arguments")):
            if not isinstance(arg_entry, Mapping):
                continue
            if arg_entry.get("tool") != "search_listings":
                continue
            args = arg_entry.get("args")
            if isinstance(args, Mapping) and args.get("scope") == scope:
                matched.append(args)
    return matched


def _pop_matching_search_observation(
    observations: Sequence[dict[str, Any]],
    consumed_indices: set[int],
    *,
    scope: str,
) -> dict[str, Any] | None:
    for idx, obs in enumerate(observations):
        if idx in consumed_indices:
            continue
        if obs.get("scope") == scope:
            consumed_indices.add(idx)
            return obs
    return None


def _build_search_diagnostics(
    turn: Mapping[str, Any],
    spec: Mapping[str, Any],
    observations: Sequence[dict[str, Any]],
    consumed_obs: set[int],
    *,
    id_anonymizer: IdAnonymizer | None = None,
) -> list[dict[str, Any]]:
    diagnostics: list[dict[str, Any]] = []
    expected_platform_plan = _extract_expected_platform_plan(spec)
    platform_requests = [
        q for q in _safe_seq(turn.get("platform_requests")) if isinstance(q, Mapping)
    ]
    pf_query_cursor = 0
    ws_req_args = _extract_search_request_args(turn.get("reasoning"), scope="workspace")
    pf_req_args = _extract_search_request_args(turn.get("reasoning"), scope="platform")
    executed_pf_traces = sum(
        1
        for tr in _safe_seq(turn.get("new_traces"))
        if isinstance(tr, Mapping)
        and tr.get("tool") == "search_listings"
        and tr.get("status") != "skipped"
        and tr.get("scope") == "platform"
    )
    total_pf_exec = executed_pf_traces + max(
        0, len(platform_requests) - executed_pf_traces
    )
    pf_req_unmapped = len(pf_req_args) != total_pf_exec
    ws_req_cursor = 0
    pf_req_cursor = 0

    for trace in _safe_seq(turn.get("new_traces")):
        if not isinstance(trace, Mapping) or trace.get("tool") != "search_listings":
            continue
        raw_scope = trace.get("scope")
        scope = raw_scope if raw_scope in ("workspace", "platform") else "unknown"
        if trace.get("status") == "skipped":
            diagnostics.append(
                {
                    "scope": scope,
                    "status": "skipped",
                    "orphan_platform_request": False,
                    "criteria": {"status": "skipped", "fields": {}},
                    "candidate_analysis": {
                        "scope": scope,
                        "match_count": None,
                        "matches": [],
                        "redacted_match_titles": 0,
                        "pending_count": None,
                        "pending": [],
                        "redacted_pending_titles": 0,
                        "excluded_count": None,
                        "empty_reason": None,
                        "empty_basis_status": "skipped",
                        "pending_basis_status": "skipped",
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
            )
            continue
        obs = _pop_matching_search_observation(observations, consumed_obs, scope=scope)
        candidate_analysis = analyze_candidate_sets(
            scope=scope,
            matches=_safe_seq(trace.get("matches")),
            pending=_safe_seq(trace.get("pending")),
            empty_reason=obs.get("empty_reason") if obs is not None else None,
            stats=obs.get("stats") if obs is not None else None,
            excluded_count=obs.get("excluded_count") if obs is not None else None,
        )

        if scope == "platform":
            if pf_req_unmapped:
                req_args = None
            else:
                req_args = (
                    pf_req_args[pf_req_cursor]
                    if pf_req_cursor < len(pf_req_args)
                    else None
                )
                pf_req_cursor += 1
            pf_query = (
                platform_requests[pf_query_cursor]
                if pf_query_cursor < len(platform_requests)
                else None
            )
            pf_query_cursor += 1
            statuses = [
                st
                for st in _safe_seq(trace.get("source_statuses"))
                if isinstance(st, Mapping)
            ]
            providers_verdict, skip_verdict = _build_platform_verdicts(
                req_args=req_args,
                platform_query=pf_query,
                source_statuses=statuses,
                expected_plan=expected_platform_plan,
                request_unmapped=pf_req_unmapped,
            )
        else:
            if ws_req_cursor < len(ws_req_args):
                ws_req_cursor += 1
            providers_verdict = {
                "status": "not_applicable",
                "reason": "workspace_scope",
            }
            skip_verdict = {
                "status": "not_applicable",
                "reason": "workspace_scope",
            }

        diagnostics.append(
            {
                "scope": scope,
                "orphan_platform_request": False,
                "criteria": _sanitize_criteria(
                    trace.get("criteria"), scope=scope, id_anonymizer=id_anonymizer
                ),
                "candidate_analysis": candidate_analysis,
                "providers_verdict": providers_verdict,
                "skip_district_priority_verdict": skip_verdict,
            }
        )

    while pf_query_cursor < len(platform_requests):
        pf_query = platform_requests[pf_query_cursor]
        pf_query_cursor += 1
        if pf_req_unmapped:
            req_args = None
        else:
            req_args = (
                pf_req_args[pf_req_cursor] if pf_req_cursor < len(pf_req_args) else None
            )
            pf_req_cursor += 1
        providers_verdict, skip_verdict = _build_platform_verdicts(
            req_args=req_args,
            platform_query=pf_query,
            source_statuses=(),
            expected_plan=expected_platform_plan,
            request_unmapped=pf_req_unmapped,
        )
        diagnostics.append(
            {
                "scope": "platform",
                "orphan_platform_request": True,
                "criteria": {"status": "missing", "fields": {}},
                "candidate_analysis": analyze_candidate_sets(
                    scope="platform",
                    matches=(),
                    pending=(),
                    empty_reason=None,
                    stats=None,
                ),
                "providers_verdict": providers_verdict,
                "skip_district_priority_verdict": skip_verdict,
            }
        )
    return diagnostics


def _sanitize_turn(
    turn: Mapping[str, Any],
    *,
    default_turn: int,
    spec: Mapping[str, Any],
    observations: Sequence[dict[str, Any]],
    consumed_obs: set[int],
    id_anonymizer: IdAnonymizer | None = None,
    trusted_replies: AbstractSet[str] | None = None,
) -> dict[str, Any]:
    turn_no = _safe_int(turn.get("turn"))
    raw_decision = turn.get("decision")
    raw_pending = turn.get("pending")
    traces_summary = [
        {
            "tool": sanitize_tool_name(tr.get("tool")),
            "scope": tr.get("scope")
            if tr.get("scope") in ("workspace", "platform")
            else None,
            "match_count": len(_safe_seq(tr.get("matches"))),
            "pending_count": len(_safe_seq(tr.get("pending"))),
        }
        for tr in _safe_seq(turn.get("new_traces"))
        if isinstance(tr, Mapping)
    ]
    approvals_summary = [
        {
            "tool": sanitize_tool_name(a.get("tool")),
            "status": _safe_choice(
                a.get("status"), _ALLOWED_APPROVAL_STATUSES, fallback="unknown"
            ),
        }
        for a in _safe_seq(turn.get("approvals"))
        if isinstance(a, Mapping)
    ]
    return {
        "turn": turn_no if turn_no is not None else default_turn,
        "input_sanitization": _sanitize_input_text(turn.get("input")),
        "reply_sanitization": sanitize_reply_text(
            turn.get("reply"),
            is_offline_fixture_context=True,
            trusted_replies=trusted_replies,
        ),
        "decision": None
        if raw_decision is None
        else _safe_choice(raw_decision, _ALLOWED_DECISIONS, fallback="unknown"),
        "task_status": _safe_choice(
            turn.get("task_status"), _ALLOWED_TASK_STATUSES, fallback="unknown"
        ),
        "pending": None if raw_pending is None else sanitize_tool_name(raw_pending),
        "model_calls": _safe_int(turn.get("model_calls")) or 0,
        "tool_call_audits": _extract_turn_tool_audits(
            turn.get("reasoning"), id_anonymizer=id_anonymizer
        ),
        "traces_summary": traces_summary,
        "search_diagnostics": _build_search_diagnostics(
            turn, spec, observations, consumed_obs, id_anonymizer=id_anonymizer
        ),
        "approvals": approvals_summary,
        "db_summary": _sanitize_db_summary(turn.get("db")),
    }


def _run_strict_judges(
    case: str,
    raw_turns: list[dict[str, Any]],
    expected_specs: list[dict[str, Any]],
    *,
    run_completed: bool,
) -> dict[str, dict[str, Any]]:
    if not run_completed or len(raw_turns) != len(expected_specs):
        skipped = {
            "status": "skipped",
            "reason": "judge_skipped_due_to_incomplete_run",
            "location": None,
        }
        return {"assert_case": dict(skipped), "assert_model_case": dict(skipped)}

    results: dict[str, dict[str, Any]] = {}
    for name, fn in (
        ("assert_case", lambda: assert_case(case, raw_turns, expected_specs)),
        ("assert_model_case", lambda: assert_model_case(case, raw_turns)),
    ):
        try:
            fn()
            results[name] = {"status": "passed", "reason": None, "location": None}
        except AssertionError as exc:
            results[name] = {
                "status": "failed",
                "reason": _safe_judge_reason(exc),
                "location": None,
            }
        except Exception as exc:
            results[name] = {
                "status": "error",
                "reason": f"exception:{safe_exception_name(exc)}",
                "location": None,
            }
    return results


def _collect_unassessed_items(
    *,
    strict_judges: Mapping[str, Mapping[str, Any]],
    turn_reports: Sequence[Mapping[str, Any]],
    efficiency: Mapping[str, Any],
    assessment: Mapping[str, Any],
    assessment_error: bool = False,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if assessment_error:
        items.append(
            {
                "scope": "assessment",
                "target": "assess_dialogue_case",
                "reason": "assessment_error",
            }
        )
    for judge_name, verdict in strict_judges.items():
        if verdict["status"] in ("skipped", "error"):
            items.append(
                {
                    "scope": "strict_judges",
                    "target": judge_name,
                    "reason": verdict["reason"],
                }
            )

    redacted_turns = [
        t["turn"] for t in turn_reports if t["reply_sanitization"]["redacted"]
    ]
    if redacted_turns:
        items.append(
            {
                "scope": "reply_text",
                "target": f"turns:{redacted_turns}",
                "reason": "reply_prose_redacted_for_safety",
            }
        )

    for turn in turn_reports:
        for sd in turn["search_diagnostics"]:
            missing = sd["candidate_analysis"]["missing_fields"]
            if missing:
                items.append(
                    {
                        "scope": "search_candidates",
                        "target": f"turn:{turn['turn']}:{sd['scope']}",
                        "reason": "missing_search_candidate_evidence",
                        "missing_fields": missing,
                    }
                )
            if sd["providers_verdict"].get("status") == "missing_evidence":
                items.append(
                    {
                        "scope": "platform_providers",
                        "target": f"turn:{turn['turn']}",
                        "reason": "missing_platform_provider_evidence",
                    }
                )
            if sd["skip_district_priority_verdict"].get("status") == "missing_evidence":
                items.append(
                    {
                        "scope": "skip_district_priority",
                        "target": f"turn:{turn['turn']}",
                        "reason": "missing_skip_district_priority_evidence",
                    }
                )

    usage = efficiency["token_usage"]
    if usage["status"] in ("missing", "not_called"):
        items.append(
            {
                "scope": "token_usage",
                "target": "model_requests",
                "reason": f"token_usage_{usage['status']}",
            }
        )
    if usage["cache_status"] in ("missing", "partial"):
        items.append(
            {
                "scope": "cache_usage",
                "target": "model_requests",
                "reason": f"cache_telemetry_{usage['cache_status']}",
            }
        )

    manual_review = assessment.get("manual_review")
    if isinstance(manual_review, Mapping) and manual_review.get("required"):
        items.append(
            {
                "scope": "manual_review",
                "target": "prose_semantics",
                "reason": "manual_review_pending",
            }
        )
    return items


def run_diagnostic_case(case: str, root: Path) -> dict[str, Any]:
    """Run one V2 offline case under strict isolation and emit sanitized diagnostics."""
    if case not in CASES:
        raise ValueError(f"unsupported offline case: {case}")

    expected_specs: list[dict[str, Any]] = list(source_cases()[case]["turns"])

    raw_turns: list[dict[str, Any]] = []
    platform_queries = 0
    failure: dict[str, Any] | None = None
    id_anonymizer = IdAnonymizer(prefix="id_ref")

    with offline_only():
        inner_model = OfflineModel(case)
        provider = ObservedModelProvider(
            inner_model, is_offline_fixture=True, id_anonymizer=id_anonymizer
        )

        try:
            result = execute_v2_case(
                case,
                root,
                model_provider=provider,
                call_counter=lambda: provider.call_count,
                include_trace_status=True,
                fail_on_terminal_error=True,
                match_intents=True,
            )
            raw_turns = list(result.get("turns") or ())
            platform_queries = int(result.get("platform_queries") or 0)
        except DialogueTurnFailure as exc:
            raw_turns = list(exc.turns)
            if isinstance(exc.partial_turn, Mapping):
                partial_turn_no = _safe_int(exc.partial_turn.get("turn")) or _safe_int(
                    exc.failed_turn
                )
                partial_already_recorded = any(
                    (_safe_int(turn.get("turn")) or index + 1) == partial_turn_no
                    for index, turn in enumerate(raw_turns)
                    if isinstance(turn, Mapping)
                )
                if not partial_already_recorded:
                    raw_turns.append(exc.partial_turn)
            platform_queries = int(exc.platform_queries)
            stage = _safe_choice(
                exc.stage, _ALLOWED_FAILURE_STAGES, fallback="execution"
            )
            failure = {
                "stage": stage,
                "error_code": _safe_error_code(exc.error_code),
                "error_type": "DialogueTurnFailure",
                "failed_turn": _safe_int(exc.failed_turn),
                "task_status": None
                if exc.task_status is None
                else _safe_choice(
                    exc.task_status, _ALLOWED_TASK_STATUSES, fallback="unknown"
                ),
                "http_status": _safe_http_status(exc.http_status),
                "location": None,
            }
        except Exception as exc:
            failure = {
                "stage": "execution",
                "error_code": "unexpected_exception",
                "error_type": safe_exception_name(exc),
                "failed_turn": None,
                "task_status": None,
                "http_status": None,
                "location": None,
            }

    model_requests = list(provider.records)
    observations = list(provider.latest_search_observations)
    trusted_replies = frozenset(provider.trusted_fixture_replies)
    consumed_obs: set[int] = set()

    turn_reports = [
        _sanitize_turn(
            turn,
            default_turn=idx + 1,
            spec=expected_specs[idx] if idx < len(expected_specs) else {},
            observations=observations,
            consumed_obs=consumed_obs,
            id_anonymizer=id_anonymizer,
            trusted_replies=trusted_replies,
        )
        for idx, turn in enumerate(raw_turns)
        if isinstance(turn, Mapping)
    ]

    strict_judges = _run_strict_judges(
        case,
        raw_turns,
        expected_specs,
        run_completed=(failure is None),
    )

    assessment_error = False
    try:
        assessment = assess_dialogue_case(
            case,
            raw_turns,
            failure=failure,
            http_calls=provider.call_count,
            max_http_calls=None,
            platform_queries=platform_queries,
            match_intents=True,
        )
    except Exception as exc:
        assessment_error = True
        if failure is None:
            failure = {
                "stage": "execution",
                "error_code": "assessment_error",
                "error_type": safe_exception_name(exc),
                "failed_turn": None,
                "task_status": None,
                "http_status": None,
                "location": None,
            }
        try:
            assessment = assess_dialogue_case(
                case,
                (),
                failure=failure,
                http_calls=provider.call_count,
                max_http_calls=None,
                platform_queries=platform_queries,
                match_intents=True,
            )
        except Exception:
            assessment = _fallback_unassessed_assessment(
                expected_turns=len(expected_specs)
            )

    efficiency = _summarize_efficiency(
        model_requests, platform_queries=platform_queries
    )
    primary_category = _classify_primary_category(
        failure=failure,
        strict_judges=strict_judges,
        assessment=assessment,
        turn_count=len(turn_reports),
        model_calls_total=efficiency["model_calls_total"],
        assessment_error=assessment_error,
    )
    unassessed_items = _collect_unassessed_items(
        strict_judges=strict_judges,
        turn_reports=turn_reports,
        efficiency=efficiency,
        assessment=assessment,
        assessment_error=assessment_error,
    )

    safety = {
        "offline_isolation_active": True,
        "raw_traces_written_to_disk": False,
        "thinking_blocks_detected": sum(
            1 for r in model_requests if r["had_thinking_blocks"]
        ),
        "thinking_content_exposed": False,
        "redacted_reply_turns": [
            t["turn"] for t in turn_reports if t["reply_sanitization"]["redacted"]
        ],
        "redacted_input_turns": [
            t["turn"] for t in turn_reports if t["input_sanitization"]["redacted"]
        ],
        "invalid_tool_argument_calls": sum(
            1
            for r in model_requests
            for c in r["tool_calls"]
            if not c["closed_set_valid"]
        ),
    }

    return {
        "case": case,
        "mode": "offline",
        "passed": primary_category == "passed",
        "primary_category": primary_category,
        "runtime_flags": {
            "offline_isolation_active": True,
            "match_intents_supported": True,
            "match_intents_requested": True,
            "assessment_match_intents": True,
        },
        "failure": failure,
        "strict_judges": strict_judges,
        "assessment": assessment,
        "efficiency": efficiency,
        "tool_argument_audit_summary": _audit_tool_summary(
            turn_reports, model_requests
        ),
        "safety": safety,
        "unassessed_items": unassessed_items,
        "turns": turn_reports,
        "model_requests": model_requests,
    }


def _render_markdown(reports: Sequence[Mapping[str, Any]]) -> str:
    lines: list[str] = [
        "# V2 Offline Dialogue Diagnostics Report",
        "",
        "## Overview",
        "",
        "| Case | Passed | Primary Category | assert_case | assert_model_case | assessment | Calls (stream/gen) | Usage Status | Cache Status |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for report in reports:
        eff = report["efficiency"]
        usage = eff["token_usage"]
        judges = report["strict_judges"]
        lines.append(
            f"| {report['case']} | {report['passed']} | {report['primary_category']} | "
            f"{judges['assert_case']['status']} | {judges['assert_model_case']['status']} | "
            f"{report['assessment']['overall_status']} | "
            f"{eff['model_calls_total']} ({eff['stream_calls']}/{eff['generate_calls']}) | "
            f"{usage['status']} | {usage['cache_status']} |"
        )

    for report in reports:
        eff = report["efficiency"]
        usage = eff["token_usage"]
        safety = report["safety"]
        lines.extend(
            [
                "",
                f"## Case: {report['case']}",
                "",
                f"- **Passed**: `{report['passed']}` (`primary_category={report['primary_category']}`)",
                f"- **Runtime Flags**: `offline_isolation_active={report['runtime_flags']['offline_isolation_active']}`, "
                f"`match_intents_supported={report['runtime_flags']['match_intents_supported']}`, "
                f"`match_intents_requested={report['runtime_flags']['match_intents_requested']}`, "
                f"`assessment_match_intents={report['runtime_flags']['assessment_match_intents']}`",
                f"- **Efficiency**: `model_calls_total={eff['model_calls_total']}`, "
                f"`platform_queries={eff['platform_queries']}`, "
                f"`estimated_input_tokens_total={eff['request_volume_totals']['estimated_input_tokens_total']}` (`estimated`), "
                f"`latest_tool_result_chars_total={eff['tool_result_volume_totals']['latest_tool_result_chars_total']}`",
                f"- **Token Usage**: `status={usage['status']}`, `input={usage['input_tokens']}`, "
                f"`output={usage['output_tokens']}`, `total={usage['total_tokens']}`, "
                f"`cache_read={usage['cache_read_tokens']}` (`{usage['cache_read_status']}`), "
                f"`cache_write={usage['cache_write_tokens']}` (`{usage['cache_write_status']}`)",
                f"- **Safety**: `raw_traces_written_to_disk={safety['raw_traces_written_to_disk']}`, "
                f"`thinking_blocks_detected={safety['thinking_blocks_detected']}`, "
                f"`redacted_reply_turns={safety['redacted_reply_turns']}`",
            ]
        )
        if report["failure"] is not None:
            f = report["failure"]
            lines.append(
                f"- **Failure**: `stage={f['stage']}`, `error_code={f['error_code']}`, "
                f"`error_type={f['error_type']}`, `failed_turn={f['failed_turn']}`"
            )

        lines.extend(["", "### Turns", ""])
        for turn in report["turns"]:
            inp = turn["input_sanitization"]
            rep = turn["reply_sanitization"]
            inp_text = (
                inp["text"] if not inp["redacted"] else f"[REDACTED:{inp['status']}]"
            )
            rep_text = (
                rep["text"] if not rep["redacted"] else f"[REDACTED:{rep['reason']}]"
            )
            lines.append(
                f"- **Turn {turn['turn']}** (`task_status={turn['task_status']}`, "
                f"`calls={turn['model_calls']}`, `decision={turn['decision']}`): "
                f"input={inp_text} | reply={rep_text}"
            )
            for sd in turn["search_diagnostics"]:
                ca = sd["candidate_analysis"]
                if sd.get("status") == "skipped":
                    lines.append(
                        f"  - Search `{sd['scope']}`: status=skipped, "
                        f"providers={sd['providers_verdict']['status']}, "
                        f"skip_district_priority={sd['skip_district_priority_verdict']['status']}"
                    )
                    continue
                lines.append(
                    f"  - Search `{sd['scope']}`: matches={ca['match_count']}, "
                    f"pending={ca['pending_count']}, excluded={ca['excluded_count']}, "
                    f"empty_basis={ca['empty_basis_status']}, missing={ca['missing_fields']}, "
                    f"providers={sd['providers_verdict']['status']}, "
                    f"skip_district_priority={sd['skip_district_priority_verdict']['status']}"
                )

        if report["unassessed_items"]:
            lines.extend(["", "### Unassessed Items", ""])
            for item in report["unassessed_items"]:
                lines.append(
                    f"- `{item['scope']}` (`{item['target']}`): `{item['reason']}`"
                )
    return "\n".join(lines) + "\n"


def write_diagnostic_artifacts(
    reports: Sequence[Mapping[str, Any]], out_dir: Path
) -> dict[str, Path]:
    """Write sanitized index, JSON report, and Markdown report to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "index.json"
    diag_json_path = out_dir / "diagnostics.json"
    diag_md_path = out_dir / "diagnostics.md"

    index_payload = {
        "schema_version": "v2_diagnostics_index_1",
        "mode": "offline",
        "cases": [r["case"] for r in reports],
        "overall_passed": bool(reports) and all(bool(r["passed"]) for r in reports),
        "artifacts": {
            "index": "index.json",
            "diagnostics_json": "diagnostics.json",
            "diagnostics_md": "diagnostics.md",
        },
        "case_summaries": [
            {
                "case": r["case"],
                "passed": r["passed"],
                "primary_category": r["primary_category"],
                "assert_case": r["strict_judges"]["assert_case"]["status"],
                "assert_model_case": r["strict_judges"]["assert_model_case"]["status"],
                "assessment": r["assessment"]["overall_status"],
                "model_calls_total": r["efficiency"]["model_calls_total"],
                "usage_status": r["efficiency"]["token_usage"]["status"],
                "cache_status": r["efficiency"]["token_usage"]["cache_status"],
                "unassessed_count": len(r["unassessed_items"]),
            }
            for r in reports
        ],
    }

    index_path.write_text(
        json.dumps(index_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    diag_json_path.write_text(
        json.dumps(list(reports), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    diag_md_path.write_text(_render_markdown(reports), encoding="utf-8")
    return {
        "index": index_path,
        "diagnostics_json": diag_json_path,
        "diagnostics_md": diag_md_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["offline"], default="offline")
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    selected_cases = list(dict.fromkeys(args.case or CASES))
    reports = [run_diagnostic_case(case, args.out) for case in selected_cases]
    write_diagnostic_artifacts(reports, args.out)

    for report in reports:
        status = "PASS" if report["passed"] else "FAIL"
        eff = report["efficiency"]
        usage = eff["token_usage"]
        print(
            f"{report['case']}: {status}, category={report['primary_category']}, "
            f"calls={eff['model_calls_total']}, usage={usage['status']}, "
            f"cache={usage['cache_status']}"
        )
    if not all(report["passed"] for report in reports):
        sys.exit(1)


if __name__ == "__main__":
    main()
