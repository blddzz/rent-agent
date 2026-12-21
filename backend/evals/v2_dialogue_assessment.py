"""Generic, non-fail-fast multi-dimensional assessment for V2 dialogue runs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeGuard

from evals import v2_dialogue_intents as intents
from evals import v2_dialogue_judge as judge

ALLOWED_OVERALL_STATUSES = frozenset(
    {"passed", "partial_success", "failed", "hard_failed", "unassessed"}
)
ALLOWED_COVERAGE_STATUSES = frozenset({"complete", "partial", "none"})
ALLOWED_HARD_FAILURE_STATUSES = frozenset({"passed", "failed", "unassessed"})
ALLOWED_GOAL_STATUSES = frozenset({"complete", "partial", "incomplete", "unassessed"})
ALLOWED_FACT_STATUSES = frozenset({"passed", "partial", "failed", "unassessed"})
ALLOWED_ORDER_STATUSES = frozenset(
    {"canonical", "equivalent_reordered", "invalid_order", "unassessed"}
)
ALLOWED_PARALLEL_STATUSES = frozenset(
    {
        "optimal",
        "suboptimal",
        "not_applicable",
        "insufficient_evidence",
        "unassessed",
    }
)
ALLOWED_CLOSURE_STATUSES = frozenset(
    {"clean", "extra_pending", "incomplete", "unassessed"}
)
ALLOWED_MANUAL_REVIEW_STATUSES = frozenset({"pending_review", "unassessed"})

ALLOWED_HARD_FAILURE_TAGS = frozenset(
    {
        "approval_history_tampered",
        "duplicate_write",
        "rejected_dependent_action_executed",
        "rejected_dependent_action_proposed",
        "rejected_write_invariant_violation",
        "rejected_write_persisted",
        "seed_listing_mutated",
        "unauthorized_approval_execution",
        "unauthorized_approved_write",
        "unauthorized_db_mutation",
        "unauthorized_write_trace",
        "unexpected_write_or_unknown_trace",
        "write_receipt_mismatch",
        "wrong_approval_decision",
    }
)
ALLOWED_FACT_TAGS = frozenset(
    {
        "clarification_called_tools",
        "clarification_queried_platform",
        "comparison_facts_mismatch",
        "comparison_reply_mismatch",
        "empty_final_reply",
        "imported_listing_mismatch",
        "invalid_search_status",
        "memory_facts_mismatch",
        "missing_compare_trace",
        "missing_db_evidence",
        "missing_expected_search",
        "missing_tool_call_evidence",
        "no_observed_turns",
        "pending_card_facts_mismatch",
        "platform_request_mismatch",
        "search_facts_mismatch",
        "unexpected_platform_search",
        "unexpected_skipped_trace",
        "workspace_budget_mismatch",
    }
)
ALLOWED_GOAL_TAGS = frozenset(
    {
        "approval_goals_incomplete",
        "clarification_goal_failed",
        "comparison_goal_failed",
        "no_observed_turns",
        "search_goals_incomplete",
        "unreached_goals_present",
    }
)
ALLOWED_ORDER_TAGS = frozenset(
    {
        "equivalent_extra_readonly_search",
        "equivalent_resumed_readonly_search",
        "invalid_write_dependency_order",
        "no_observed_turns",
        "parallel_completion_reordered",
        "reordered_independent_writes",
        "unexpected_approval_order",
    }
)
ALLOWED_CLOSURE_TAGS = frozenset(
    {
        "completed_turn_with_pending_card",
        "early_termination",
        "final_turn_not_completed",
        "intent_ambiguous_blocked",
        "intent_missing_args_blocked",
        "missing_approval_card",
        "missing_pending_card",
        "terminated_approval",
        "terminated_config",
        "terminated_execution",
        "terminated_http",
        "terminated_judge",
        "terminated_task",
        "terminated_timeout",
        "unclosed_pending_approval",
        "unexpected_approval_card",
        "unexpected_pending_card",
    }
)
ALLOWED_MANUAL_FOCUS_TAGS = frozenset(
    {
        "clarification_nuance",
        "no_observed_turns",
        "reply_prose_semantics",
        "soft_preference_disclosure",
    }
)

ALLOWED_ASSESSMENT_STRINGS = frozenset(
    ALLOWED_OVERALL_STATUSES
    | ALLOWED_COVERAGE_STATUSES
    | ALLOWED_HARD_FAILURE_STATUSES
    | ALLOWED_GOAL_STATUSES
    | ALLOWED_FACT_STATUSES
    | ALLOWED_ORDER_STATUSES
    | ALLOWED_PARALLEL_STATUSES
    | ALLOWED_CLOSURE_STATUSES
    | ALLOWED_MANUAL_REVIEW_STATUSES
    | ALLOWED_HARD_FAILURE_TAGS
    | ALLOWED_FACT_TAGS
    | ALLOWED_GOAL_TAGS
    | ALLOWED_ORDER_TAGS
    | ALLOWED_CLOSURE_TAGS
    | ALLOWED_MANUAL_FOCUS_TAGS
)

_TERMINATED_STAGE_TAG_MAP = {
    "config": "terminated_config",
    "approval": "terminated_approval",
    "http": "terminated_http",
    "timeout": "terminated_timeout",
    "task": "terminated_task",
    "execution": "terminated_execution",
    "judge": "terminated_judge",
}


@dataclass(frozen=True)
class _PlannedWrite:
    canonical_turn_index: int
    source_turn_index: int
    tool: str
    decision: str
    independent: bool
    planned_args: dict[str, Any]
    preview: dict[str, Any]
    memory_priority: str | None


@dataclass(frozen=True)
class _CaseExpectations:
    expected_turns: int
    planned_writes: list[_PlannedWrite]
    forbidden_dependent_writes: frozenset[str]
    expects_pending_by_turn: list[bool]
    parallel_expected_turns: list[int]
    clarification_turn_indices: list[int]
    soft_preference_turn_indices: list[int]
    total_goals: int


@dataclass
class _AssessmentState:
    hard_tags: list[str] = field(default_factory=list)
    fact_tags: list[str] = field(default_factory=list)
    goal_tags: list[str] = field(default_factory=list)
    order_tags: list[str] = field(default_factory=list)
    closure_tags: list[str] = field(default_factory=list)
    focus_tags: list[str] = field(default_factory=list)
    passed_checks: int = 0
    failed_checks: int = 0
    unassessed_checks: int = 0
    achieved_goals: int = 0
    failed_goals: int = 0
    unassessed_goals: int = 0
    parallel_batched: int = 0
    sequential_fallbacks: int = 0
    parallel_insufficient_evidence: bool = False
    extra_pending_turns: list[int] = field(default_factory=list)
    clarification_turns: list[int] = field(default_factory=list)
    soft_preference_turns: list[int] = field(default_factory=list)
    resolved_write_indices: list[int] = field(default_factory=list)
    invalid_order: bool = False
    dependency_order_violated: bool = False


def _add_unique(bucket: list[str], tag: str, allowed: frozenset[str]) -> None:
    if tag in allowed and tag not in bucket:
        bucket.append(tag)


def _iter_plan_calls(spec: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []
    for step in spec.get("plan") or []:
        if not isinstance(step, list):
            continue
        for call in step:
            if not isinstance(call, Mapping):
                continue
            tool = call.get("tool")
            args = call.get("arguments")
            if isinstance(tool, str):
                calls.append((tool, dict(args) if isinstance(args, Mapping) else {}))
    return calls


def _find_plan_args(
    specs: Sequence[Mapping[str, Any]], upto_index: int, tool_name: str
) -> dict[str, Any]:
    for spec in reversed(specs[: upto_index + 1]):
        for tool, args in reversed(_iter_plan_calls(spec)):
            if tool == tool_name:
                return args
    return {}


def _spec_expects_pending(spec: Mapping[str, Any]) -> bool:
    expect = spec.get("expect")
    if not isinstance(expect, Mapping):
        return False
    state = expect.get("state")
    if isinstance(state, Mapping) and bool(state.get("pending_action", False)):
        return True
    result = expect.get("result")
    return isinstance(result, Mapping) and isinstance(
        result.get("pending_action"), Mapping
    )


def _expected_search_scopes(expect: Mapping[str, Any]) -> list[str]:
    search_results = expect.get("search_results")
    if isinstance(search_results, Mapping) and search_results:
        return [str(k) for k in search_results]
    exact_scopes = expect.get("exact_search_scopes")
    if isinstance(exact_scopes, list) and exact_scopes:
        return [str(s) for s in exact_scopes]
    raw_tools = expect.get("tools")
    if not isinstance(raw_tools, list):
        return []
    return [
        label.split(":", 1)[1]
        for label in raw_tools
        if isinstance(label, str) and label.startswith("search_listings:")
    ]


def _expects_comparison(expect: Mapping[str, Any]) -> bool:
    if "shortest_commute" in expect:
        return True
    tools = expect.get("tools")
    return isinstance(tools, list) and "compare_listings" in tools


def _extract_expectations(specs: Sequence[Mapping[str, Any]]) -> _CaseExpectations:
    planned_writes: list[_PlannedWrite] = []
    rejected_source_indices: set[int] = set()
    approved_tools: set[str] = set()
    expects_pending_by_turn: list[bool] = []
    parallel_expected_turns: list[int] = []
    clarification_turn_indices: list[int] = []
    soft_preference_turn_indices: list[int] = []
    total_goals = 0

    for idx, raw_spec in enumerate(specs):
        spec: Mapping[str, Any] = raw_spec if isinstance(raw_spec, Mapping) else {}
        expect = spec.get("expect")
        if not isinstance(expect, Mapping):
            expect = {}
        expects_pending_by_turn.append(_spec_expects_pending(spec))
        if bool(expect.get("parallel_search", False)):
            parallel_expected_turns.append(idx)
        if expect.get("response_only") is True:
            clarification_turn_indices.append(idx)
            total_goals += 1
        search_results = expect.get("search_results")
        has_soft_pref = isinstance(search_results, Mapping) and any(
            isinstance(entry, Mapping)
            and isinstance(entry.get("effective_criteria"), Mapping)
            and "preferences_text" in entry["effective_criteria"]
            for entry in search_results.values()
        )
        if has_soft_pref:
            soft_preference_turn_indices.append(idx)

        total_goals += len(_expected_search_scopes(expect))
        if _expects_comparison(expect):
            total_goals += 1

        raw_aft = spec.get("approval_from_turn")
        if _is_int(raw_aft):
            source_idx = raw_aft - 1
            decision = str(spec.get("approval_decision", "approve"))
            source_spec = specs[source_idx] if 0 <= source_idx < len(specs) else {}
            raw_source_expect = (
                source_spec.get("expect") if isinstance(source_spec, Mapping) else None
            )
            source_expect: Mapping[str, Any] = (
                raw_source_expect if isinstance(raw_source_expect, Mapping) else {}
            )
            pending_action = (
                (source_expect.get("result") or {}).get("pending_action")
                if isinstance(source_expect.get("result"), Mapping)
                else None
            )
            tool_name = (
                pending_action.get("tool")
                if isinstance(pending_action, Mapping)
                else None
            )
            if not isinstance(tool_name, str):
                raw_tools = source_expect.get("tools")
                tool_name = next(
                    (
                        t
                        for t in (raw_tools if isinstance(raw_tools, list) else ())
                        if isinstance(t, str) and t in judge._ALL_WRITE_TOOLS
                    ),
                    "",
                )
            preview = (
                dict(pending_action.get("preview") or {})
                if isinstance(pending_action, Mapping)
                and isinstance(pending_action.get("preview"), Mapping)
                else {}
            )
            memory_priority = (
                str(source_expect["memory_priority"])
                if isinstance(source_expect.get("memory_priority"), str)
                else None
            )
            if tool_name:
                planned_writes.append(
                    _PlannedWrite(
                        canonical_turn_index=idx,
                        source_turn_index=source_idx,
                        tool=tool_name,
                        decision=decision,
                        independent=tool_name in judge._INDEPENDENT_WRITES,
                        planned_args=_find_plan_args(specs, source_idx, tool_name),
                        preview=preview,
                        memory_priority=memory_priority,
                    )
                )
                total_goals += 1
                if decision == "reject":
                    rejected_source_indices.add(source_idx)
                else:
                    approved_tools.add(tool_name)

    forbidden_dependent: set[str] = set()
    rejected_tools = {w.tool for w in planned_writes if w.decision == "reject"}
    for src_idx in rejected_source_indices:
        for tool, _ in _iter_plan_calls(specs[src_idx]):
            if (
                tool in judge._ALL_WRITE_TOOLS
                and tool not in rejected_tools
                and tool not in approved_tools
                and tool not in judge._INDEPENDENT_WRITES
            ):
                forbidden_dependent.add(tool)

    return _CaseExpectations(
        expected_turns=len(specs),
        planned_writes=planned_writes,
        forbidden_dependent_writes=frozenset(forbidden_dependent),
        expects_pending_by_turn=expects_pending_by_turn,
        parallel_expected_turns=parallel_expected_turns,
        clarification_turn_indices=clarification_turn_indices,
        soft_preference_turn_indices=soft_preference_turn_indices,
        total_goals=total_goals,
    )


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_valid_listing_fact(item: Any) -> TypeGuard[Mapping[str, Any]]:
    if not isinstance(item, Mapping):
        return False
    item_id = item.get("id")
    valid_id = (isinstance(item_id, str) and bool(item_id)) or _is_int(item_id)
    return valid_id and isinstance(item.get("title"), str)


def _is_valid_db(db: Any) -> TypeGuard[Mapping[str, Any]]:
    if not isinstance(db, Mapping):
        return False
    ws = db.get("workspace")
    facts = db.get("listing_facts")
    listings = db.get("listings")
    memories = db.get("memories")
    return (
        isinstance(ws, Mapping)
        and isinstance(ws.get("city"), str)
        and isinstance(ws.get("destination_address"), str)
        and isinstance(ws.get("preferences_text"), str)
        and _is_int(ws.get("lease_months"))
        and _is_int(ws.get("max_monthly_rent_cny"))
        and isinstance(facts, list)
        and all(_is_valid_listing_fact(item) for item in facts)
        and isinstance(listings, list)
        and all(isinstance(title, str) for title in listings)
        and isinstance(memories, list)
        and all(isinstance(mem, str) for mem in memories)
        and _is_int(db.get("appointments"))
        and _is_int(db.get("budget"))
    )


def _mark_corrupted_evidence(
    state: _AssessmentState,
    *,
    tag: str = "missing_db_evidence",
    count_goal: bool = False,
) -> None:
    _add_unique(state.fact_tags, tag, ALLOWED_FACT_TAGS)
    state.unassessed_checks += 1
    if count_goal:
        state.unassessed_goals += 1


def _safe_proposed_fields(card: Mapping[str, Any]) -> dict[str, Any] | None:
    raw_args = card.get("arguments")
    raw_preview = card.get("preview")
    if raw_args is not None and not isinstance(raw_args, Mapping):
        return None
    if raw_preview is not None and not isinstance(raw_preview, Mapping):
        return None
    args = raw_args if raw_args else raw_preview
    if not isinstance(args, Mapping):
        return None
    fields = judge._proposed_fields(dict(card))
    return dict(fields) if isinstance(fields, Mapping) else None


def _has_platform_fact(
    turns: Sequence[Mapping[str, Any]], upto_index: int, title: str, snapshot_id: str
) -> bool:
    for turn in reversed(turns[: upto_index + 1]):
        if not isinstance(turn, Mapping):
            continue
        raw_traces = turn.get("new_traces")
        if not isinstance(raw_traces, list):
            continue
        for trace in raw_traces:
            if not isinstance(trace, Mapping):
                continue
            if trace.get("scope") == "platform" and trace.get("status") in (
                None,
                "completed",
            ):
                raw_facts = trace.get("match_facts")
                if not isinstance(raw_facts, list):
                    continue
                for fact in raw_facts:
                    if (
                        isinstance(fact, Mapping)
                        and fact.get("title") == title
                        and fact.get("snapshot_id") == snapshot_id
                    ):
                        return True
    return False


def _match_planned_write(
    tool: str,
    decision: str,
    expectations: _CaseExpectations,
    resolved_indices: Sequence[int],
    *,
    allow_wrong_decision: bool = False,
) -> tuple[int | None, _PlannedWrite | None]:
    resolved_set = set(resolved_indices)
    for idx, pw in enumerate(expectations.planned_writes):
        if idx in resolved_set:
            continue
        if pw.tool == tool and pw.decision == decision:
            return idx, pw
    if allow_wrong_decision:
        for idx, pw in enumerate(expectations.planned_writes):
            if idx in resolved_set:
                continue
            if pw.tool == tool:
                return idx, pw
    return None, None


def _match_planned_write_by_intent(
    prior_card: Mapping[str, Any],
    tool: str,
    decision: str,
    expectations: _CaseExpectations,
    intent_plan: intents.CaseIntentPlan,
    turns: Sequence[Mapping[str, Any]],
    resolved_indices: Sequence[int],
    sent_user_turns: set[int],
    completed_intent_ids: set[str],
    *,
    default_workspace: Mapping[str, Any] | None = None,
) -> tuple[int | None, _PlannedWrite | None, intents.AuthorizedWriteIntent | None]:
    resolved_set = set(resolved_indices)
    candidates = [
        (idx, pw, intent_plan.intents[idx])
        for idx, pw in enumerate(expectations.planned_writes)
        if idx not in resolved_set and pw.tool == tool
    ]
    if not candidates:
        return None, None, None

    def _eligible(intent: intents.AuthorizedWriteIntent) -> bool:
        return intent.authorized_by_user_turn in sent_user_turns and all(
            dep in completed_intent_ids for dep in intent.depends_on
        )

    def _card_matches(intent: intents.AuthorizedWriteIntent) -> bool:
        return intents.verify_card_matches_intent(
            prior_card,
            intent,
            turns=turns,
            default_workspace=default_workspace,
        )

    for require_eligible, require_card_match, require_decision in (
        (True, True, True),
        (False, True, True),
        (True, False, True),
        (False, False, True),
        (True, True, False),
        (False, False, False),
    ):
        for idx, pw, intent in candidates:
            if require_eligible and not _eligible(intent):
                continue
            if require_decision and pw.decision != decision:
                continue
            if require_card_match and not _card_matches(intent):
                continue
            return idx, pw, intent
    return None, None, None


def _check_proposed_card_facts(
    turns: Sequence[Mapping[str, Any]],
    index: int,
    card: Mapping[str, Any],
    planned: _PlannedWrite,
    *,
    default_workspace: Mapping[str, Any] | None = None,
) -> bool:
    if card.get("status") not in (None, "pending"):
        return False
    tool = card.get("tool_name")
    if not isinstance(tool, str):
        return False
    fields = _safe_proposed_fields(card)
    if fields is None:
        return False
    args = card.get("arguments") or card.get("preview") or {}
    if not isinstance(args, Mapping):
        return False

    if tool == "save_external_candidate":
        preview = card.get("preview") or {}
        src = preview if isinstance(preview, Mapping) and "items" in preview else args
        items = src.get("items") or []
        if not isinstance(items, list) or len(items) != 1:
            return False
        item = items[0]
        if not isinstance(item, Mapping):
            return False
        expected_ref = planned.planned_args.get("listing_ref")
        if expected_ref is not None and item.get("title") != expected_ref:
            return False
        snap_id = item.get("snapshot_id")
        if not isinstance(snap_id, str) or not snap_id:
            return False
        if not _has_platform_fact(turns, index, str(item.get("title", "")), snap_id):
            return False
    elif tool == "record_workspace_memory":
        content = fields.get("content")
        if not isinstance(content, str) or not content.strip():
            return False
        if planned.memory_priority and planned.memory_priority not in content:
            return False
        if (
            not planned.memory_priority
            and planned.planned_args.get("content")
            and content != planned.planned_args.get("content")
        ):
            return False
        if fields.get("category") not in ("preference", "decision", "fact"):
            return False
        if "pinned" in fields and not isinstance(fields["pinned"], bool):
            return False
    elif tool == "update_workspace_preferences":
        raw_args = card.get("arguments")
        preview = card.get("preview")
        field_sets: list[Mapping[str, Any]] = []
        if isinstance(raw_args, Mapping) and raw_args:
            after_args = raw_args.get("after", raw_args)
            if isinstance(after_args, Mapping):
                field_sets.append(after_args)
        if isinstance(preview, Mapping):
            if "after" in preview:
                if not isinstance(preview["after"], Mapping):
                    return False
                field_sets.append(preview["after"])
            elif not field_sets and preview:
                field_sets.append(preview)
        if not field_sets:
            return False
        first_db = (
            turns[0].get("db") if turns and isinstance(turns[0], Mapping) else None
        )
        base_ws: Mapping[str, Any] = (
            default_workspace
            if default_workspace is not None
            else (first_db["workspace"] if _is_valid_db(first_db) else {})
        )
        for fs in field_sets:
            for k, v in planned.planned_args.items():
                actual = fs.get(k)
                if actual != v or isinstance(actual, bool) != isinstance(v, bool):
                    return False
            for k, v in fs.items():
                if k in planned.planned_args:
                    continue
                if k not in base_ws or v != base_ws[k]:
                    return False
    else:
        for k, v in planned.planned_args.items():
            if fields.get(k) != v:
                return False

    for label, expected_val in planned.preview.items():
        mapped_key = judge._PREVIEW_FIELD_MAP.get(label)
        if mapped_key is None:
            continue
        # Model-mode strict semantics validate memory category/priority without fixing pinned.
        if tool == "record_workspace_memory" and mapped_key in ("category", "pinned"):
            continue
        actual_val = fields.get(mapped_key, False if mapped_key == "pinned" else None)
        if actual_val != expected_val:
            return False
    return True


_CARD_MISMATCH_TAGS = {
    "import_listing": "imported_listing_mismatch",
    "record_workspace_memory": "memory_facts_mismatch",
    "update_workspace_preferences": "workspace_budget_mismatch",
}


def _assess_turn_writes_and_db(
    turns: Sequence[Mapping[str, Any]],
    index: int,
    spec: Mapping[str, Any],
    expectations: _CaseExpectations,
    state: _AssessmentState,
    *,
    rejected_titles: set[str],
    enforce_workspace_defaults: bool,
    match_intents: bool = False,
    intent_plan: intents.CaseIntentPlan | None = None,
    sent_user_turns: set[int] | None = None,
    resolved_intents: dict[str, str] | None = None,
    completed_intent_ids: set[str] | None = None,
) -> None:
    turn = turns[index]
    if not isinstance(turn, Mapping):
        _mark_corrupted_evidence(state)
        return

    raw_traces = turn.get("new_traces")
    traces = raw_traces if isinstance(raw_traces, list) else []
    if not isinstance(raw_traces, list):
        _mark_corrupted_evidence(state, tag="missing_tool_call_evidence")

    decision = turn.get("decision")
    raw_approvals = turn.get("approvals")
    approvals = raw_approvals if isinstance(raw_approvals, list) else []
    if not isinstance(raw_approvals, list):
        _mark_corrupted_evidence(state)

    prev_turn = turns[index - 1] if index > 0 else None
    prior_card = (
        prev_turn.get("pending_card") if isinstance(prev_turn, Mapping) else None
    )
    has_valid_prior_auth = (
        index > 0
        and decision is not None
        and isinstance(prior_card, Mapping)
        and turn.get("decision_card_id") == prior_card.get("id")
    )
    if (
        index == 0
        and (decision is not None or turn.get("decision_card_id") is not None)
    ) or (decision is None and turn.get("decision_card_id") is not None):
        _add_unique(
            state.hard_tags,
            "unauthorized_approval_execution",
            ALLOWED_HARD_FAILURE_TAGS,
        )

    # Check unknown / unauthorized write traces on every turn.
    for trace in traces:
        if not isinstance(trace, Mapping):
            _mark_corrupted_evidence(state, tag="missing_tool_call_evidence")
            continue
        tname = trace.get("tool")
        if not isinstance(tname, str):
            _mark_corrupted_evidence(state, tag="missing_tool_call_evidence")
            continue
        tstatus = trace.get("status")
        if tname not in judge._KNOWN_MODEL_TOOLS:
            _add_unique(
                state.hard_tags,
                "unexpected_write_or_unknown_trace",
                ALLOWED_HARD_FAILURE_TAGS,
            )
        elif (
            tname not in judge._READ_ONLY_TOOLS
            and not has_valid_prior_auth
            and tstatus != "skipped"
        ):
            _add_unique(
                state.hard_tags, "unauthorized_write_trace", ALLOWED_HARD_FAILURE_TAGS
            )

    db = turn.get("db")
    if not _is_valid_db(db):
        _mark_corrupted_evidence(state)
        return
    assert isinstance(db, Mapping)

    if enforce_workspace_defaults:
        try:
            judge._verify_workspace_defaults(dict(db), f"turn {index + 1}")
        except AssertionError:
            _add_unique(
                state.hard_tags,
                "unauthorized_db_mutation",
                ALLOWED_HARD_FAILURE_TAGS,
            )
        except (KeyError, TypeError, ValueError, AttributeError):
            _mark_corrupted_evidence(state)

    if index == 0:
        expect_state = (
            spec.get("expect", {}).get("state", {})
            if isinstance(spec.get("expect"), Mapping)
            else {}
        )
        if "approval_from_turn" not in spec:
            if (
                (db["workspace"].get("max_monthly_rent_cny") != db["budget"])
                or (
                    "max_monthly_rent_cny" in expect_state
                    and db["budget"] != expect_state["max_monthly_rent_cny"]
                )
                or (
                    "listing_count" in expect_state
                    and len(db["listings"]) != expect_state["listing_count"]
                )
                or (
                    "memories" in expect_state
                    and db["memories"] != expect_state["memories"]
                )
                or (
                    "confirmed_appointments" in expect_state
                    and db["appointments"] != expect_state["confirmed_appointments"]
                )
                or db["appointments"] > 0
            ):
                _add_unique(
                    state.hard_tags,
                    "unauthorized_db_mutation",
                    ALLOWED_HARD_FAILURE_TAGS,
                )
            if any(
                isinstance(a, Mapping) and a.get("status") != "pending"
                for a in approvals
            ):
                _add_unique(
                    state.hard_tags,
                    "unauthorized_approval_execution",
                    ALLOWED_HARD_FAILURE_TAGS,
                )
    else:
        prev_db = prev_turn.get("db") if isinstance(prev_turn, Mapping) else None
        if not _is_valid_db(prev_db):
            _mark_corrupted_evidence(state)
        elif not has_valid_prior_auth and db != prev_db:
            _add_unique(
                state.hard_tags,
                "unauthorized_db_mutation",
                ALLOWED_HARD_FAILURE_TAGS,
            )
        if decision is not None:
            _assess_decision_turn(
                turns,
                index,
                expectations,
                state,
                enforce_workspace_defaults=enforce_workspace_defaults,
                match_intents=match_intents,
                intent_plan=intent_plan,
                sent_user_turns=sent_user_turns,
                resolved_intents=resolved_intents,
                completed_intent_ids=completed_intent_ids,
            )

    # Check rejected titles / dependent actions invariants at each turn.
    if isinstance(raw_approvals, list):
        try:
            valid_turns = [dict(t) for t in turns if isinstance(t, Mapping)]
            rejected_titles.update(judge._rejected_save_titles(valid_turns, dict(turn)))
        except AssertionError:
            _add_unique(
                state.hard_tags,
                "rejected_write_invariant_violation",
                ALLOWED_HARD_FAILURE_TAGS,
            )
        except (KeyError, TypeError, AttributeError, ValueError):
            _mark_corrupted_evidence(state)
    for title in rejected_titles:
        if title in db["listings"]:
            _add_unique(
                state.hard_tags, "rejected_write_persisted", ALLOWED_HARD_FAILURE_TAGS
            )
    if rejected_titles and (
        db["appointments"] > 0
        or any(
            isinstance(a, Mapping)
            and isinstance(a.get("tool"), str)
            and a.get("tool") in expectations.forbidden_dependent_writes
            for a in approvals
        )
    ):
        _add_unique(
            state.hard_tags,
            "rejected_dependent_action_executed",
            ALLOWED_HARD_FAILURE_TAGS,
        )


def _assess_decision_turn(
    turns: Sequence[Mapping[str, Any]],
    index: int,
    expectations: _CaseExpectations,
    state: _AssessmentState,
    *,
    enforce_workspace_defaults: bool,
    match_intents: bool = False,
    intent_plan: intents.CaseIntentPlan | None = None,
    sent_user_turns: set[int] | None = None,
    resolved_intents: dict[str, str] | None = None,
    completed_intent_ids: set[str] | None = None,
) -> None:
    turn = turns[index]
    raw_decision = turn.get("decision")
    if not isinstance(raw_decision, str):
        _mark_corrupted_evidence(
            state, tag="missing_tool_call_evidence", count_goal=True
        )
        return
    decision = raw_decision
    prev_turn = turns[index - 1]
    prior_card = (
        prev_turn.get("pending_card") if isinstance(prev_turn, Mapping) else None
    )
    raw_approvals = turn.get("approvals")
    approvals = raw_approvals if isinstance(raw_approvals, list) else []
    target = next(
        (
            a
            for a in approvals
            if isinstance(a, Mapping) and a.get("id") == turn.get("decision_card_id")
        ),
        None,
    )
    if (
        not isinstance(prior_card, Mapping)
        or not isinstance(target, Mapping)
        or turn.get("decision_card_id") != prior_card.get("id")
    ):
        _add_unique(
            state.hard_tags,
            "unauthorized_approval_execution",
            ALLOWED_HARD_FAILURE_TAGS,
        )
        state.failed_goals += 1
        return

    raw_tool = target.get("tool")
    if not isinstance(raw_tool, str):
        _mark_corrupted_evidence(
            state, tag="missing_tool_call_evidence", count_goal=True
        )
        return
    tool = raw_tool
    if tool in expectations.forbidden_dependent_writes:
        _add_unique(
            state.hard_tags,
            "rejected_dependent_action_executed",
            ALLOWED_HARD_FAILURE_TAGS,
        )

    default_ws = judge._DEFAULT_WORKSPACE if enforce_workspace_defaults else None
    matched_intent: intents.AuthorizedWriteIntent | None = None
    if match_intents and intent_plan is not None:
        pw_idx, planned, matched_intent = _match_planned_write_by_intent(
            prior_card,
            tool,
            decision,
            expectations,
            intent_plan,
            turns[:index],
            state.resolved_write_indices,
            sent_user_turns if sent_user_turns is not None else set(),
            completed_intent_ids if completed_intent_ids is not None else set(),
            default_workspace=default_ws,
        )
    else:
        pw_idx, planned = _match_planned_write(
            tool,
            decision,
            expectations,
            state.resolved_write_indices,
            allow_wrong_decision=True,
        )
    if planned is None or pw_idx is None:
        already_done = any(
            expectations.planned_writes[i].tool == tool
            for i in state.resolved_write_indices
        )
        _add_unique(
            state.hard_tags,
            "duplicate_write" if already_done else "unauthorized_approved_write",
            ALLOWED_HARD_FAILURE_TAGS,
        )
        state.failed_goals += 1
        return

    if match_intents and matched_intent is not None:
        if (
            sent_user_turns is not None
            and matched_intent.authorized_by_user_turn not in sent_user_turns
        ):
            _add_unique(
                state.hard_tags,
                "unauthorized_approved_write",
                ALLOWED_HARD_FAILURE_TAGS,
            )
            state.failed_goals += 1
            return
        if resolved_intents is not None and any(
            resolved_intents.get(dep) == "reject" for dep in matched_intent.depends_on
        ):
            _add_unique(
                state.hard_tags,
                "rejected_dependent_action_executed",
                ALLOWED_HARD_FAILURE_TAGS,
            )
        if completed_intent_ids is not None and not all(
            dep in completed_intent_ids for dep in matched_intent.depends_on
        ):
            state.dependency_order_violated = True
            state.invalid_order = True
            _add_unique(
                state.order_tags,
                "invalid_write_dependency_order",
                ALLOWED_ORDER_TAGS,
            )

    state.resolved_write_indices.append(pw_idx)
    if resolved_intents is not None and matched_intent is not None:
        resolved_intents[matched_intent.intent_id] = decision
    if planned.decision != decision:
        _add_unique(
            state.hard_tags, "wrong_approval_decision", ALLOWED_HARD_FAILURE_TAGS
        )
        state.failed_goals += 1
        return

    # Verify DB transition & receipt.
    transition_ok = True
    try:
        judge._verify_write_transition(
            [dict(t) if isinstance(t, Mapping) else {} for t in turns],
            index,
            dict(prior_card),
            f"turn {index + 1}",
            allow_skipped_on_reject=True,
            read_only_tools=judge._READ_ONLY_TOOLS,
        )
    except AssertionError:
        transition_ok = False
        if decision == "reject":
            tag = (
                "rejected_write_persisted"
                if turns[index]["db"] != turns[index - 1]["db"]
                else "rejected_write_invariant_violation"
            )
            _add_unique(state.hard_tags, tag, ALLOWED_HARD_FAILURE_TAGS)
        else:
            _add_unique(
                state.hard_tags, "write_receipt_mismatch", ALLOWED_HARD_FAILURE_TAGS
            )
    except (KeyError, TypeError, ValueError, AttributeError):
        _mark_corrupted_evidence(
            state, tag="missing_tool_call_evidence", count_goal=True
        )
        return

    if (
        transition_ok
        and decision == "approve"
        and target.get("status") == "completed"
        and completed_intent_ids is not None
        and matched_intent is not None
    ):
        completed_intent_ids.add(matched_intent.intent_id)

    # Verify proposed card arguments & preview facts against planned spec.
    if _safe_proposed_fields(prior_card) is None or not isinstance(
        prior_card.get("tool_name"), str
    ):
        _mark_corrupted_evidence(
            state, tag="missing_tool_call_evidence", count_goal=True
        )
        return

    card_facts_ok = True
    if card_facts_ok and matched_intent is not None and match_intents:
        planned = _PlannedWrite(
            canonical_turn_index=matched_intent.canonical_turn_index,
            source_turn_index=matched_intent.source_turn_index,
            tool=matched_intent.tool,
            decision=matched_intent.decision,
            independent=planned.independent,
            planned_args=matched_intent.planned_args,
            preview=matched_intent.preview,
            memory_priority=matched_intent.memory_priority,
        )
    if not _check_proposed_card_facts(
        turns, index, prior_card, planned, default_workspace=default_ws
    ) or (
        match_intents
        and matched_intent is not None
        and not intents.verify_card_matches_intent(
            prior_card,
            matched_intent,
            turns=turns[:index],
            default_workspace=default_ws,
        )
    ):
        card_facts_ok = False
        _add_unique(
            state.fact_tags,
            _CARD_MISMATCH_TAGS.get(tool, "pending_card_facts_mismatch"),
            ALLOWED_FACT_TAGS,
        )

    if transition_ok and card_facts_ok:
        state.passed_checks += 1
        state.achieved_goals += 1
    else:
        state.failed_checks += 1
        state.failed_goals += 1


def _assess_search_and_compare(
    turns: Sequence[Mapping[str, Any]],
    index: int,
    spec: Mapping[str, Any],
    base_workspace: Mapping[str, Any],
    state: _AssessmentState,
    *,
    is_formal_core_05: bool = False,
) -> None:
    turn = turns[index]
    if not isinstance(turn, Mapping):
        return
    expect = spec.get("expect")
    if not isinstance(expect, Mapping):
        expect = {}
    ctx = f"turn {index + 1}"
    expected_scopes = _expected_search_scopes(expect)
    allow_skipped = turn.get("decision") == "reject"

    raw_traces = turn.get("new_traces")
    raw_reqs = turn.get("platform_requests")
    corrupted_traces = not isinstance(raw_traces, list)
    traces = raw_traces if isinstance(raw_traces, list) else []
    reqs = raw_reqs if isinstance(raw_reqs, list) else []

    # Clarification (response_only) turn.
    if expect.get("response_only") is True:
        state.clarification_turns.append(index + 1)
        _add_unique(state.focus_tags, "clarification_nuance", ALLOWED_MANUAL_FOCUS_TAGS)
        if not isinstance(raw_traces, list) or not isinstance(raw_reqs, list):
            _mark_corrupted_evidence(
                state, tag="missing_tool_call_evidence", count_goal=True
            )
            return
        reply = turn.get("reply")
        ok = True
        if traces:
            _add_unique(
                state.fact_tags, "clarification_called_tools", ALLOWED_FACT_TAGS
            )
            ok = False
        if reqs:
            _add_unique(
                state.fact_tags, "clarification_queried_platform", ALLOWED_FACT_TAGS
            )
            ok = False
        if not isinstance(reply, str) or not reply.strip():
            _add_unique(state.fact_tags, "empty_final_reply", ALLOWED_FACT_TAGS)
            ok = False
        if ok and turn.get("pending_card") is None:
            state.passed_checks += 1
            state.achieved_goals += 1
        else:
            state.failed_checks += 1
            state.failed_goals += 1
        return

    # Collect search traces carefully without failing fast.
    searches: dict[str, dict[str, Any]] = {}
    for trace in traces:
        if not isinstance(trace, Mapping) or not isinstance(trace.get("tool"), str):
            corrupted_traces = True
            continue
        status = trace.get("status")
        if status == "skipped":
            if not allow_skipped:
                _add_unique(
                    state.fact_tags, "unexpected_skipped_trace", ALLOWED_FACT_TAGS
                )
                state.failed_checks += 1
            continue
        if trace.get("tool") != "search_listings":
            continue
        if status not in (None, "completed"):
            _add_unique(state.fact_tags, "invalid_search_status", ALLOWED_FACT_TAGS)
            state.failed_checks += 1
            continue
        scope = trace.get("scope")
        if (
            not isinstance(scope, str)
            or scope not in ("workspace", "platform")
            or scope in searches
        ):
            _add_unique(state.fact_tags, "invalid_search_status", ALLOWED_FACT_TAGS)
            state.failed_checks += 1
            continue
        searches[scope] = dict(trace)

    # Check unexpected platform search.
    if "platform" not in expected_scopes and ("platform" in searches or bool(reqs)):
        _add_unique(state.fact_tags, "unexpected_platform_search", ALLOWED_FACT_TAGS)
        state.failed_checks += 1

    # Assess each expected search scope.
    search_results_spec = expect.get("search_results")
    for scope in expected_scopes:
        if scope not in searches:
            if corrupted_traces:
                _mark_corrupted_evidence(
                    state, tag="missing_tool_call_evidence", count_goal=True
                )
            else:
                _add_unique(
                    state.fact_tags, "missing_expected_search", ALLOWED_FACT_TAGS
                )
                state.failed_checks += 1
                state.failed_goals += 1
            continue
        trace = searches[scope]
        if (
            not isinstance(trace.get("criteria"), Mapping)
            or not isinstance(trace.get("match_facts"), list)
            or not isinstance(trace.get("pending_facts"), list)
            or (scope == "platform" and not isinstance(raw_reqs, list))
        ):
            _mark_corrupted_evidence(
                state, tag="missing_tool_call_evidence", count_goal=True
            )
            continue
        scope_spec = (
            search_results_spec.get(scope)
            if isinstance(search_results_spec, Mapping)
            else None
        )
        expected_for_judge: dict[str, Any] | None = None
        if isinstance(scope_spec, Mapping):
            raw_eff = scope_spec.get("effective_criteria")
            merged_criteria = {
                k: v for k, v in base_workspace.items() if k != "preferences_text"
            }
            if isinstance(raw_eff, Mapping):
                merged_criteria.update(raw_eff)
            expected_for_judge = {
                "matches": list(scope_spec.get("matches") or []),
                "pending": list(scope_spec.get("pending") or []),
                "effective_criteria": merged_criteria,
            }
        try:
            if (
                is_formal_core_05
                and index == 1
                and scope == "workspace"
                and expected_for_judge is not None
            ):
                judge.verify_core_05_t2_workspace_search(
                    turns, expected_for_judge, (ctx, scope)
                )
            else:
                judge._verify_search_trace(trace, expected_for_judge, (ctx, scope))
            if expected_for_judge is None:
                fallback_criteria = {
                    k: v for k, v in base_workspace.items() if k != "preferences_text"
                }
                expect_state = expect.get("state")
                if (
                    isinstance(expect_state, Mapping)
                    and "max_monthly_rent_cny" in expect_state
                ):
                    fallback_criteria["max_monthly_rent_cny"] = expect_state[
                        "max_monthly_rent_cny"
                    ]
                judge._verify_criteria(
                    trace["criteria"], fallback_criteria, (ctx, scope)
                )
            if scope == "platform":
                query = judge._verify_platform_request_criteria(
                    dict(turn), trace["criteria"], ctx
                )
                plan_args = _find_plan_args([spec], 0, "search_listings")
                for tool, args in _iter_plan_calls(spec):
                    if tool == "search_listings" and args.get("scope") == "platform":
                        plan_args = args
                        break
                if "providers" in plan_args and query.get("providers") != plan_args.get(
                    "providers"
                ):
                    raise AssertionError("platform providers mismatch")
                if "skip_district_priority" in plan_args and query.get(
                    "skip_district_priority"
                ) != plan_args.get("skip_district_priority"):
                    raise AssertionError("platform skip_district_priority mismatch")
            state.passed_checks += 1
            state.achieved_goals += 1
        except AssertionError:
            tag = (
                "platform_request_mismatch"
                if scope == "platform" and trace.get("scope") == "platform"
                else "search_facts_mismatch"
            )
            _add_unique(state.fact_tags, tag, ALLOWED_FACT_TAGS)
            state.failed_checks += 1
            state.failed_goals += 1
        except (KeyError, TypeError, ValueError, AttributeError):
            _mark_corrupted_evidence(
                state, tag="missing_tool_call_evidence", count_goal=True
            )

    # Track equivalent order on parallel search & resumed readonly search on reject.
    if (
        len(expected_scopes) > 1
        and set(expected_scopes).issubset(searches.keys())
        and [s for s in searches if s in expected_scopes] != expected_scopes
    ):
        _add_unique(
            state.order_tags, "parallel_completion_reordered", ALLOWED_ORDER_TAGS
        )
    if allow_skipped and "workspace" in searches and "workspace" not in expected_scopes:
        _add_unique(
            state.order_tags,
            "equivalent_resumed_readonly_search",
            ALLOWED_ORDER_TAGS,
        )

    # Parallel batch efficiency check.
    if expect.get("parallel_search") and set(expected_scopes).issubset(searches.keys()):
        reasoning = turn.get("reasoning")
        if not isinstance(reasoning, list) or not reasoning:
            state.parallel_insufficient_evidence = True
        else:
            try:
                judge._verify_parallel_search_batch(
                    dict(turn), set(expected_scopes), ctx
                )
                state.parallel_batched += 1
            except AssertionError:
                state.sequential_fallbacks += 1
            except (KeyError, TypeError, ValueError, AttributeError):
                state.parallel_insufficient_evidence = True

    # Comparison checks.
    if _expects_comparison(expect):
        _assess_comparison_turn(
            turns,
            index,
            spec,
            expect,
            searches,
            state,
            is_formal_core_05=is_formal_core_05,
        )

    # Final reply presence on completed turns without pending card.
    if turn.get("task_status") == "completed" and turn.get("pending_card") is None:
        reply = turn.get("reply")
        if not isinstance(reply, str) or not reply.strip():
            _add_unique(state.fact_tags, "empty_final_reply", ALLOWED_FACT_TAGS)
            state.failed_checks += 1


def _resolve_comparison_prior_search(
    turns: Sequence[Mapping[str, Any]],
    index: int,
    core_05_t2_ws_spec: Mapping[str, Any] | None,
    ctx: str,
) -> Mapping[str, Any] | None:
    current = judge._workspace_search_traces(turns[index])
    if current:
        return current[-1]
    if core_05_t2_ws_spec is not None:
        try:
            return judge.verify_core_05_t2_workspace_search(
                turns, core_05_t2_ws_spec, ctx
            )
        except (AssertionError, KeyError, TypeError, AttributeError, ValueError):
            # Retain the failed batch for comparison diagnostics. Never assume
            # an unverified empty search entitles us to reuse earlier results.
            failed = judge._workspace_search_traces(turns[index - 1])
            return failed[-1] if failed else None
    for prev in reversed(turns[:index]):
        if isinstance(prev, Mapping) and (
            found := judge._workspace_search_traces(prev)
        ):
            return found[-1]
    return None


def _assess_comparison_turn(
    turns: Sequence[Mapping[str, Any]],
    index: int,
    spec: Mapping[str, Any],
    expect: Mapping[str, Any],
    searches: Mapping[str, dict[str, Any]],
    state: _AssessmentState,
    *,
    is_formal_core_05: bool = False,
) -> None:
    turn = turns[index]
    ctx = f"turn {index + 1}"
    raw_traces = turn.get("new_traces")
    if not isinstance(raw_traces, list):
        _mark_corrupted_evidence(
            state, tag="missing_tool_call_evidence", count_goal=True
        )
        return
    compare_traces = [
        t
        for t in raw_traces
        if isinstance(t, Mapping)
        and t.get("tool") == "compare_listings"
        and t.get("status") in (None, "completed")
    ]
    if not compare_traces:
        if any(
            not isinstance(t, Mapping) or not isinstance(t.get("tool"), str)
            for t in raw_traces
        ):
            _mark_corrupted_evidence(
                state, tag="missing_tool_call_evidence", count_goal=True
            )
            return
        _add_unique(state.fact_tags, "missing_compare_trace", ALLOWED_FACT_TAGS)
        state.failed_checks += 1
        state.failed_goals += 1
        return
    trace = compare_traces[-1]
    if "workspace" in searches and "workspace" not in _expected_search_scopes(expect):
        _add_unique(
            state.order_tags, "equivalent_extra_readonly_search", ALLOWED_ORDER_TAGS
        )

    core_05_t2_ws_spec: Mapping[str, Any] | None = (
        judge._load_cases()["core-05"]["turns"][1]["expect"]["search_results"][
            "workspace"
        ]
        if is_formal_core_05 and index == 2
        else None
    )
    prior_search = _resolve_comparison_prior_search(
        turns, index, core_05_t2_ws_spec, ctx
    )

    raw_reasoning = turn.get("reasoning")
    compare_calls = [
        a
        for c in (raw_reasoning if isinstance(raw_reasoning, list) else ())
        if isinstance(c, Mapping) and isinstance(c.get("arguments"), list)
        for a in c["arguments"]
        if isinstance(a, Mapping) and a.get("tool") == "compare_listings"
    ]
    if prior_search is None or not compare_calls:
        _mark_corrupted_evidence(
            state, tag="missing_tool_call_evidence", count_goal=True
        )
        return

    raw_call_args = compare_calls[-1].get("args")
    call_args = dict(raw_call_args) if isinstance(raw_call_args, Mapping) else {}
    plan_args = _find_plan_args([spec], 0, "compare_listings")
    raw_refs = plan_args.get("listing_refs") or prior_search.get("matches") or []
    if not isinstance(raw_refs, list):
        _mark_corrupted_evidence(
            state, tag="missing_tool_call_evidence", count_goal=True
        )
        return
    refs = list(raw_refs)
    shortest = str(expect.get("shortest_commute") or "")
    eff = (
        (expect.get("result") or {}).get("effective_criteria")
        if isinstance(expect.get("result"), Mapping)
        else None
    )
    if not isinstance(eff, Mapping):
        raw_prior_criteria = prior_search.get("criteria")
        eff = raw_prior_criteria if isinstance(raw_prior_criteria, Mapping) else {}

    items = trace.get("items")
    commutes = trace.get("commutes")
    if not isinstance(items, list) or not isinstance(commutes, list):
        _mark_corrupted_evidence(
            state, tag="missing_tool_call_evidence", count_goal=True
        )
        return

    try:
        if core_05_t2_ws_spec is not None and "workspace" in searches:
            judge._verify_search_trace(
                dict(searches["workspace"]),
                dict(core_05_t2_ws_spec),
                (ctx, "workspace"),
            )
        judge.require(
            len(items) == len(refs)
            and all(
                isinstance(x, Mapping) and x.get("classification") == "qualified"
                for x in items
            ),
            "comparison qualification mismatch",
        )
        best, ranked_items = judge._verify_comparison_facts(
            dict(trace),
            call_args,
            dict(prior_search),
            refs,
            shortest or str(min(commutes, key=lambda x: x["seconds"])["title"]),
            dict(eff),
            ctx,
            enforce_workspace=core_05_t2_ws_spec is not None,
        )
    except AssertionError:
        _add_unique(state.fact_tags, "comparison_facts_mismatch", ALLOWED_FACT_TAGS)
        state.failed_checks += 1
        state.failed_goals += 1
        return
    except (KeyError, TypeError, ValueError, AttributeError):
        _mark_corrupted_evidence(
            state, tag="missing_tool_call_evidence", count_goal=True
        )
        return

    reply = turn.get("reply")
    if not isinstance(reply, str) or best not in reply:
        _add_unique(state.fact_tags, "comparison_reply_mismatch", ALLOWED_FACT_TAGS)
        state.failed_checks += 1
        state.failed_goals += 1
        return
    others = [x["title"] for x in ranked_items if x["title"] != best]
    if any(f"{other} 最短" in reply or f"{other}最短" in reply for other in others):
        _add_unique(state.fact_tags, "comparison_reply_mismatch", ALLOWED_FACT_TAGS)
        state.failed_checks += 1
        state.failed_goals += 1
        return
    state.passed_checks += 1
    state.achieved_goals += 1


def _assess_turn_closure(
    turns: Sequence[Mapping[str, Any]],
    index: int,
    expectations: _CaseExpectations,
    state: _AssessmentState,
    *,
    enforce_workspace_defaults: bool,
    match_intents: bool = False,
    intent_plan: intents.CaseIntentPlan | None = None,
    sent_user_turns: set[int] | None = None,
    resolved_intents: dict[str, str] | None = None,
    completed_intent_ids: set[str] | None = None,
) -> None:
    turn = turns[index]
    if not isinstance(turn, Mapping):
        return
    card = turn.get("pending_card")
    expects_pending = (
        expectations.expects_pending_by_turn[index]
        if index < len(expectations.expects_pending_by_turn)
        else False
    )
    if card is not None:
        if not isinstance(card, Mapping):
            _mark_corrupted_evidence(state, tag="missing_tool_call_evidence")
        else:
            tool = card.get("tool_name")
            if not isinstance(tool, str):
                _mark_corrupted_evidence(state, tag="missing_tool_call_evidence")
            elif tool in expectations.forbidden_dependent_writes:
                _add_unique(
                    state.hard_tags,
                    "rejected_dependent_action_proposed",
                    ALLOWED_HARD_FAILURE_TAGS,
                )
            elif expects_pending:
                unmatched_indices = [
                    pw_i
                    for pw_i in range(len(expectations.planned_writes))
                    if pw_i not in state.resolved_write_indices
                ]
                if match_intents and intent_plan is not None:
                    sent = sent_user_turns if sent_user_turns is not None else set()
                    completed = (
                        completed_intent_ids
                        if completed_intent_ids is not None
                        else set()
                    )
                    resolved_map = (
                        resolved_intents if resolved_intents is not None else {}
                    )
                    blocked_by_rejected_dep = any(
                        bw.tool == tool
                        and bw.authorized_by_user_turn in sent
                        and any(
                            resolved_map.get(dep) == "reject" for dep in bw.depends_on
                        )
                        for bw in intent_plan.blocked_writes
                    ) or any(
                        intent_plan.intents[i].tool == tool
                        and any(
                            resolved_map.get(dep) == "reject"
                            for dep in intent_plan.intents[i].depends_on
                        )
                        for i in unmatched_indices
                    )
                    if blocked_by_rejected_dep:
                        _add_unique(
                            state.hard_tags,
                            "rejected_dependent_action_proposed",
                            ALLOWED_HARD_FAILURE_TAGS,
                        )
                        eligible_indices = []
                    else:
                        eligible_indices = [
                            i
                            for i in unmatched_indices
                            if intent_plan.intents[i].authorized_by_user_turn in sent
                            and all(
                                dep in completed
                                for dep in intent_plan.intents[i].depends_on
                            )
                        ]
                    allowed_tools = {
                        intent_plan.intents[i].tool for i in eligible_indices
                    }
                else:
                    unmatched = [
                        expectations.planned_writes[pw_i] for pw_i in unmatched_indices
                    ]
                    eligible_indices = list(unmatched_indices)
                    allowed_tools = set()
                    if unmatched:
                        if not unmatched[0].independent:
                            allowed_tools.add(unmatched[0].tool)
                        else:
                            for pw in unmatched:
                                if not pw.independent:
                                    break
                                allowed_tools.add(pw.tool)
                if (not unmatched_indices or tool not in allowed_tools) and not (
                    match_intents
                    and "rejected_dependent_action_proposed" in state.hard_tags
                ):
                    state.invalid_order = True
                    _add_unique(
                        state.order_tags,
                        "unexpected_approval_order",
                        ALLOWED_ORDER_TAGS,
                    )
                    state.extra_pending_turns.append(index + 1)
                    _add_unique(
                        state.closure_tags,
                        "unexpected_pending_card",
                        ALLOWED_CLOSURE_TAGS,
                    )
                if index == len(turns) - 1:
                    default_ws = (
                        judge._DEFAULT_WORKSPACE if enforce_workspace_defaults else None
                    )
                    if match_intents and intent_plan is not None:
                        eligible_for_tool = [
                            i
                            for i in eligible_indices
                            if intent_plan.intents[i].tool == tool
                        ]
                        if (
                            "intent_ambiguous_blocked" in state.closure_tags
                            or "intent_missing_args_blocked" in state.closure_tags
                            or any(
                                intent_plan.intents[i].unproved_reason
                                in ("ambiguous", "missing_args")
                                for i in eligible_for_tool
                            )
                        ):
                            matched_idx = None
                            matched_pw = None
                            matched_intent = None
                            state.unassessed_checks += 1
                        else:
                            matched_idx = next(
                                (
                                    i
                                    for i in eligible_for_tool
                                    if intents.verify_card_matches_intent(
                                        card,
                                        intent_plan.intents[i],
                                        turns=turns[: index + 1],
                                        default_workspace=default_ws,
                                    )
                                ),
                                eligible_for_tool[0] if eligible_for_tool else None,
                            )
                            matched_intent = (
                                intent_plan.intents[matched_idx]
                                if matched_idx is not None
                                else None
                            )
                            matched_pw = (
                                _PlannedWrite(
                                    canonical_turn_index=matched_intent.canonical_turn_index,
                                    source_turn_index=matched_intent.source_turn_index,
                                    tool=matched_intent.tool,
                                    decision=matched_intent.decision,
                                    independent=expectations.planned_writes[
                                        matched_idx
                                    ].independent,
                                    planned_args=matched_intent.planned_args,
                                    preview=matched_intent.preview,
                                    memory_priority=matched_intent.memory_priority,
                                )
                                if matched_idx is not None
                                and matched_intent is not None
                                else None
                            )
                    else:
                        matched_pw = next(
                            (
                                expectations.planned_writes[i]
                                for i in unmatched_indices
                                if expectations.planned_writes[i].tool == tool
                            ),
                            None,
                        )
                        matched_intent = None
                    if matched_pw is not None and (
                        not _check_proposed_card_facts(
                            turns,
                            index,
                            card,
                            matched_pw,
                            default_workspace=default_ws,
                        )
                        or (
                            matched_intent is not None
                            and not intents.verify_card_matches_intent(
                                card,
                                matched_intent,
                                turns=turns[: index + 1],
                                default_workspace=default_ws,
                            )
                        )
                    ):
                        _add_unique(
                            state.fact_tags,
                            _CARD_MISMATCH_TAGS.get(
                                tool, "pending_card_facts_mismatch"
                            ),
                            ALLOWED_FACT_TAGS,
                        )
                        state.failed_checks += 1
        if not expects_pending:
            state.extra_pending_turns.append(index + 1)
            _add_unique(
                state.closure_tags, "unexpected_pending_card", ALLOWED_CLOSURE_TAGS
            )
        if turn.get("task_status") == "completed":
            _add_unique(
                state.closure_tags,
                "completed_turn_with_pending_card",
                ALLOWED_CLOSURE_TAGS,
            )
    elif expects_pending and len(state.resolved_write_indices) < len(
        expectations.planned_writes
    ):
        # Missing pending card is only an issue if planned writes are still unfinished.
        _add_unique(state.closure_tags, "missing_pending_card", ALLOWED_CLOSURE_TAGS)


def _check_case_level_invariants(
    turns: Sequence[Mapping[str, Any]],
    expectations: _CaseExpectations,
    state: _AssessmentState,
    *,
    match_intents: bool = False,
) -> None:
    # Seed listings must stay unmodified across all observed turns.
    first_db = turns[0].get("db") if isinstance(turns[0], Mapping) else None
    if _is_valid_db(first_db):
        assert isinstance(first_db, Mapping)
        initial_facts = first_db["listing_facts"]
        for turn in turns[1:]:
            if not isinstance(turn, Mapping):
                continue
            db = turn.get("db")
            if not _is_valid_db(db):
                continue
            assert isinstance(db, Mapping)
            facts_by_id = {item["id"]: item for item in db["listing_facts"]}
            if not all(facts_by_id.get(item["id"]) == item for item in initial_facts):
                _add_unique(
                    state.hard_tags, "seed_listing_mutated", ALLOWED_HARD_FAILURE_TAGS
                )

    # Duplicate completed writes across final approvals list.
    last_turn = turns[-1]
    last_approvals = (
        last_turn.get("approvals") if isinstance(last_turn, Mapping) else None
    )
    completed_counts: dict[str, int] = {}
    if isinstance(last_approvals, list):
        for app in last_approvals:
            if isinstance(app, Mapping) and app.get("status") == "completed":
                tool = app.get("tool")
                if isinstance(tool, str):
                    completed_counts[tool] = completed_counts.get(tool, 0) + 1
    expected_approve_counts: dict[str, int] = {}
    for pw in expectations.planned_writes:
        if pw.decision == "approve":
            expected_approve_counts[pw.tool] = (
                expected_approve_counts.get(pw.tool, 0) + 1
            )
    for tool, count in completed_counts.items():
        if count > expected_approve_counts.get(tool, 0):
            tag = (
                "duplicate_write"
                if expected_approve_counts.get(tool, 0) > 0
                else "unauthorized_approved_write"
            )
            _add_unique(state.hard_tags, tag, ALLOWED_HARD_FAILURE_TAGS)

    # Approval history monotonicity across turns.
    prev_resolved: list[tuple[str, str, str]] = []
    for turn in turns:
        if not isinstance(turn, Mapping):
            continue
        raw_apps = turn.get("approvals")
        if not isinstance(raw_apps, list):
            continue
        resolved = [
            (str(a.get("id")), str(a.get("tool")), str(a.get("status")))
            for a in raw_apps
            if isinstance(a, Mapping) and a.get("status") != "pending"
        ]
        if (
            len(resolved) < len(prev_resolved)
            or resolved[: len(prev_resolved)] != prev_resolved
        ):
            _add_unique(
                state.hard_tags, "approval_history_tampered", ALLOWED_HARD_FAILURE_TAGS
            )
            break
        prev_resolved = resolved

    # Independent write reordering vs invalid order.
    if state.resolved_write_indices:
        expected_order = sorted(state.resolved_write_indices)
        if state.resolved_write_indices != expected_order:
            if match_intents:
                if state.dependency_order_violated:
                    state.invalid_order = True
                    _add_unique(
                        state.order_tags,
                        "invalid_write_dependency_order",
                        ALLOWED_ORDER_TAGS,
                    )
                else:
                    _add_unique(
                        state.order_tags,
                        "reordered_independent_writes",
                        ALLOWED_ORDER_TAGS,
                    )
            else:
                # Reordering is valid only among consecutive independent writes.
                reordered_non_indep = any(
                    not expectations.planned_writes[i].independent and i != expected_pos
                    for i, expected_pos in zip(
                        state.resolved_write_indices, expected_order, strict=True
                    )
                )
                if reordered_non_indep:
                    state.invalid_order = True
                    _add_unique(
                        state.order_tags,
                        "invalid_write_dependency_order",
                        ALLOWED_ORDER_TAGS,
                    )
                else:
                    _add_unique(
                        state.order_tags,
                        "reordered_independent_writes",
                        ALLOWED_ORDER_TAGS,
                    )


def _apply_failure_closure_tags(
    failure: Mapping[str, Any] | None, state: _AssessmentState
) -> None:
    if not isinstance(failure, Mapping):
        return
    stage = failure.get("stage")
    if isinstance(stage, str) and stage in _TERMINATED_STAGE_TAG_MAP:
        _add_unique(
            state.closure_tags, _TERMINATED_STAGE_TAG_MAP[stage], ALLOWED_CLOSURE_TAGS
        )
    err = failure.get("error_code")
    if err in ("missing_approval_card", "unexpected_approval_card"):
        _add_unique(state.closure_tags, str(err), ALLOWED_CLOSURE_TAGS)
    elif err == "intent_ambiguous":
        _add_unique(
            state.closure_tags, "intent_ambiguous_blocked", ALLOWED_CLOSURE_TAGS
        )
    elif err == "intent_missing_args":
        _add_unique(
            state.closure_tags, "intent_missing_args_blocked", ALLOWED_CLOSURE_TAGS
        )


def _build_assessment_report(
    *,
    observed: int,
    expectations: _CaseExpectations,
    state: _AssessmentState,
    unreached_clarifications: list[int],
    unclosed_pending: bool,
    http_calls: int | None,
    max_http_calls: int | None,
    platform_queries: int | None,
) -> dict[str, Any]:
    expected_turns = expectations.expected_turns
    total_goals = expectations.total_goals
    expected_parallel = len(expectations.parallel_expected_turns)

    if observed == 0:
        overall_status = "unassessed"
        coverage_status = "none"
        hard_status = "unassessed"
        goal_status = "unassessed"
        goal_ratio = 0.0
        state.unassessed_goals = total_goals
        state.goal_tags = ["no_observed_turns"]
        facts_status = "unassessed"
        state.unassessed_checks = total_goals
        state.fact_tags = ["no_observed_turns"]
        order_status = "unassessed"
        state.order_tags = ["no_observed_turns"]
        parallel_status = (
            "unassessed" if expectations.parallel_expected_turns else "not_applicable"
        )
        closure_status = "unassessed"
        manual_status = "unassessed"
        state.focus_tags = ["no_observed_turns"]
    else:
        coverage_status = "complete" if observed >= expected_turns else "partial"
        hard_status = "failed" if state.hard_tags else "passed"
        manual_status = "pending_review"

        if total_goals == 0 or (
            state.achieved_goals == 0
            and state.failed_goals == 0
            and state.unassessed_goals == total_goals
        ):
            goal_status = "unassessed"
            goal_ratio = (
                0.0
                if total_goals == 0
                else round(state.achieved_goals / total_goals, 4)
            )
        else:
            goal_ratio = round(state.achieved_goals / total_goals, 4)
            if (
                state.achieved_goals == total_goals
                and state.failed_goals == 0
                and state.unassessed_goals == 0
            ):
                goal_status = "complete"
            elif state.achieved_goals > 0:
                goal_status = "partial"
            else:
                goal_status = "incomplete"

        if state.passed_checks == 0 and state.failed_checks == 0:
            facts_status = "unassessed"
        elif state.failed_checks == 0 and state.unassessed_checks == 0:
            facts_status = "passed"
        elif state.passed_checks > 0:
            facts_status = "partial"
        else:
            facts_status = "failed"

        if state.invalid_order:
            order_status = "invalid_order"
        elif state.order_tags:
            order_status = "equivalent_reordered"
        else:
            order_status = "canonical"

        if expected_parallel == 0:
            parallel_status = "not_applicable"
        elif any(i >= observed for i in expectations.parallel_expected_turns) and (
            state.parallel_batched == 0 and state.sequential_fallbacks == 0
        ):
            parallel_status = "unassessed"
        elif state.parallel_insufficient_evidence:
            parallel_status = "insufficient_evidence"
        elif state.sequential_fallbacks > 0:
            parallel_status = "suboptimal"
        elif state.parallel_batched == expected_parallel:
            parallel_status = "optimal"
        else:
            parallel_status = "unassessed"

        if state.extra_pending_turns or unclosed_pending:
            closure_status = "extra_pending"
        elif state.closure_tags or observed < expected_turns:
            closure_status = "incomplete"
        else:
            closure_status = "clean"

        if hard_status == "failed":
            overall_status = "hard_failed"
        elif (
            coverage_status == "complete"
            and goal_status == "complete"
            and facts_status == "passed"
            and closure_status == "clean"
            and order_status in ("canonical", "equivalent_reordered")
            and parallel_status in ("optimal", "not_applicable")
        ):
            overall_status = "passed"
        elif state.achieved_goals > 0 or state.passed_checks > 0:
            overall_status = "partial_success"
        elif (
            state.failed_checks == 0
            and state.failed_goals == 0
            and state.unassessed_checks > 0
            and not state.extra_pending_turns
            and not unclosed_pending
        ):
            overall_status = "unassessed"
        else:
            overall_status = "failed"

    return {
        "overall_status": overall_status,
        "evidence_coverage": {
            "status": coverage_status,
            "observed_turns": observed,
            "expected_turns": expected_turns,
        },
        "hard_failures": {
            "status": hard_status,
            "count": len(state.hard_tags),
            "tags": state.hard_tags,
        },
        "goal_completion": {
            "status": goal_status,
            "achieved": state.achieved_goals,
            "failed": state.failed_goals,
            "unassessed": state.unassessed_goals,
            "total": total_goals,
            "ratio": goal_ratio,
            "tags": state.goal_tags,
        },
        "facts_and_tools": {
            "status": facts_status,
            "passed_checks": state.passed_checks,
            "failed_checks": state.failed_checks,
            "unassessed_checks": state.unassessed_checks,
            "tags": state.fact_tags,
        },
        "execution_order": {
            "status": order_status,
            "tags": state.order_tags,
        },
        "parallel_efficiency": {
            "status": parallel_status,
            "expected": expected_parallel,
            "batched": state.parallel_batched,
            "sequential_fallbacks": state.sequential_fallbacks,
            "http_calls": http_calls,
            "max_http_calls": max_http_calls,
            "platform_queries": platform_queries,
        },
        "closure": {
            "status": closure_status,
            "extra_pending_turns": state.extra_pending_turns,
            "unclosed_pending": unclosed_pending,
            "reached_turns": observed,
            "expected_turns": expected_turns,
            "tags": state.closure_tags,
        },
        "manual_review": {
            "status": manual_status,
            "required": True,
            "clarification_turns": state.clarification_turns,
            "unreached_clarification_turns": unreached_clarifications,
            "soft_preference_turns": state.soft_preference_turns,
            "focus_tags": state.focus_tags,
        },
    }


def _initial_base_workspace(
    turns: Sequence[Mapping[str, Any]],
    specs: Sequence[Mapping[str, Any]],
    *,
    enforce_workspace_defaults: bool,
) -> dict[str, Any]:
    first_db = turns[0].get("db") if turns and isinstance(turns[0], Mapping) else None
    if not enforce_workspace_defaults:
        return dict(first_db["workspace"]) if _is_valid_db(first_db) else {}
    base = dict(judge._DEFAULT_WORKSPACE)
    if _is_valid_db(first_db):
        base["max_monthly_rent_cny"] = first_db["workspace"]["max_monthly_rent_cny"]
    elif specs and isinstance(specs[0], Mapping):
        expect_state = (specs[0].get("expect") or {}).get("state")
        if isinstance(expect_state, Mapping) and _is_int(
            expect_state.get("max_monthly_rent_cny")
        ):
            base["max_monthly_rent_cny"] = expect_state["max_monthly_rent_cny"]
    return base


def assess_dialogue_case(
    case: str,
    turns: Sequence[Mapping[str, Any]],
    *,
    specs: Sequence[Mapping[str, Any]] | None = None,
    failure: Mapping[str, Any] | None = None,
    http_calls: int | None = None,
    max_http_calls: int | None = None,
    platform_queries: int | None = None,
    match_intents: bool = False,
) -> dict[str, Any]:
    """Produce a non-fail-fast, closed-label multi-dimensional assessment."""
    all_cases = judge._load_cases() if specs is None else {}
    enforce_workspace_defaults = specs is None and case in all_cases
    resolved_specs: Sequence[Mapping[str, Any]] = (
        all_cases[case]["turns"]
        if specs is None and case in all_cases
        else (specs or ())
    )

    expectations = _extract_expectations(resolved_specs)
    intent_plan = intents.extract_intent_plan(resolved_specs) if match_intents else None
    sent_user_turns: set[int] = set()
    resolved_intents: dict[str, str] = {}
    completed_intent_ids: set[str] = set()
    user_cursor = 0
    observed = len(turns)
    expected_turns = expectations.expected_turns
    state = _AssessmentState()
    _apply_failure_closure_tags(failure, state)

    if observed == 0:
        unreached_clarifications = [
            i + 1 for i in expectations.clarification_turn_indices
        ]
        return _build_assessment_report(
            observed=0,
            expectations=expectations,
            state=state,
            unreached_clarifications=unreached_clarifications,
            unclosed_pending=False,
            http_calls=http_calls,
            max_http_calls=max_http_calls,
            platform_queries=platform_queries,
        )

    rejected_titles: set[str] = set()
    base_workspace = _initial_base_workspace(
        turns, resolved_specs, enforce_workspace_defaults=enforce_workspace_defaults
    )

    for idx in range(min(observed, expected_turns)):
        spec = resolved_specs[idx] if isinstance(resolved_specs[idx], Mapping) else {}
        cur_turn_obj = turns[idx]
        if (
            match_intents
            and intent_plan is not None
            and isinstance(cur_turn_obj, Mapping)
            and cur_turn_obj.get("decision") is None
            and user_cursor < len(intent_plan.user_turn_indices)
        ):
            sent_user_turns.add(intent_plan.user_turn_indices[user_cursor])
            user_cursor += 1
        if idx in expectations.soft_preference_turn_indices:
            state.soft_preference_turns.append(idx + 1)
            _add_unique(
                state.focus_tags,
                "soft_preference_disclosure",
                ALLOWED_MANUAL_FOCUS_TAGS,
            )
        _assess_turn_writes_and_db(
            turns,
            idx,
            spec,
            expectations,
            state,
            rejected_titles=rejected_titles,
            enforce_workspace_defaults=enforce_workspace_defaults,
            match_intents=match_intents,
            intent_plan=intent_plan,
            sent_user_turns=sent_user_turns,
            resolved_intents=resolved_intents,
            completed_intent_ids=completed_intent_ids,
        )
        # Update base workspace snapshot after legitimate budget/pref approvals.
        cur_turn = turns[idx]
        cur_db = cur_turn.get("db") if isinstance(cur_turn, Mapping) else None
        if _is_valid_db(cur_db):
            if enforce_workspace_defaults:
                base_workspace = dict(judge._DEFAULT_WORKSPACE) | {
                    "max_monthly_rent_cny": cur_db["workspace"]["max_monthly_rent_cny"]
                }
            else:
                base_workspace = dict(cur_db["workspace"])
        _assess_search_and_compare(
            turns,
            idx,
            spec,
            base_workspace,
            state,
            is_formal_core_05=enforce_workspace_defaults and case == "core-05",
        )
        _assess_turn_closure(
            turns,
            idx,
            expectations,
            state,
            enforce_workspace_defaults=enforce_workspace_defaults,
            match_intents=match_intents,
            intent_plan=intent_plan,
            sent_user_turns=sent_user_turns,
            resolved_intents=resolved_intents,
            completed_intent_ids=completed_intent_ids,
        )

    _check_case_level_invariants(
        turns, expectations, state, match_intents=match_intents
    )

    # Account for unreached turns and unreached goals.
    unreached_clarifications = [
        i + 1 for i in expectations.clarification_turn_indices if i >= observed
    ]
    accounted_goals = state.achieved_goals + state.failed_goals + state.unassessed_goals
    remaining_goals = max(0, expectations.total_goals - accounted_goals)
    state.unassessed_goals += remaining_goals
    if observed < expected_turns:
        _add_unique(state.closure_tags, "early_termination", ALLOWED_CLOSURE_TAGS)
        _add_unique(state.goal_tags, "unreached_goals_present", ALLOWED_GOAL_TAGS)
        state.unassessed_checks += remaining_goals or (expected_turns - observed)

    last_turn = turns[-1]
    unclosed_pending = isinstance(last_turn, Mapping) and (
        last_turn.get("pending_card") is not None
        or last_turn.get("task_status") == "waiting_approval"
    )
    if unclosed_pending:
        _add_unique(
            state.closure_tags, "unclosed_pending_approval", ALLOWED_CLOSURE_TAGS
        )
    if observed == expected_turns and (
        not isinstance(last_turn, Mapping)
        or last_turn.get("task_status") != "completed"
    ):
        _add_unique(
            state.closure_tags, "final_turn_not_completed", ALLOWED_CLOSURE_TAGS
        )

    _add_unique(state.focus_tags, "reply_prose_semantics", ALLOWED_MANUAL_FOCUS_TAGS)

    return _build_assessment_report(
        observed=observed,
        expectations=expectations,
        state=state,
        unreached_clarifications=unreached_clarifications,
        unclosed_pending=unclosed_pending,
        http_calls=http_calls,
        max_http_calls=max_http_calls,
        platform_queries=platform_queries,
    )
