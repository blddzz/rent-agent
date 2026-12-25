"""Generic, non-fail-fast multi-dimensional assessment for V2 dialogue runs."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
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
        "comparison_pending_reply_unassessed",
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
        "simulation_invalid_goal_label",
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
        "extra_rejected_proposal",
        "invalid_write_dependency_order",
        "no_observed_turns",
        "parallel_completion_reordered",
        "reordered_independent_writes",
        "simulation_goal_order_invalid",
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
        "comparison_pending_recommendation",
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

CORE_05_GOAL_SPEC_INDEX: dict[int, int] = {
    0: 0,
    1: 1,
    2: 2,
    3: 4,
    5: 5,
}


@dataclass
class _SimulationGoalRecord:
    goal: int
    spec_turn: int
    status: str = "missing"
    physical_steps: int = 0
    attempt_count: int = 0
    search_or_compare_attempts: int = 0
    clarification_steps: int = 0
    extra_turns: int = 0
    extra_attempts: int = 0
    first_attempt_wrong: bool = False
    first_attempt_error_tags: list[str] = field(default_factory=list)
    unexpected_platform_attempt: bool = False
    recovered_after_correction: bool = False
    extra_rejected_actions: int = 0

    def record_attempts(
        self,
        attempts: Sequence[_AttemptInfo],
        actions: Sequence[_AttemptInfo],
        state: _AssessmentState,
    ) -> None:
        self.physical_steps = sum(len(a.raw_indices) for a in attempts)
        self.attempt_count = len(attempts)
        self.search_or_compare_attempts = len(actions)
        self.extra_turns = max(0, self.physical_steps - 1)
        self.extra_attempts = max(0, len(actions) - 1)
        clarifications = [a.raw_indices[-1] + 1 for a in attempts if a.is_clarify]
        self.clarification_steps = len(clarifications)
        if clarifications:
            state.clarification_turns.extend(clarifications)
            _add_unique(
                state.focus_tags, "clarification_nuance", ALLOWED_MANUAL_FOCUS_TAGS
            )


@dataclass
class _SimulationTracking:
    records: dict[int, _SimulationGoalRecord] = field(
        default_factory=lambda: {
            goal: _SimulationGoalRecord(goal=goal, spec_turn=spec_idx + 1)
            for goal, spec_idx in CORE_05_GOAL_SPEC_INDEX.items()
        }
    )
    observed_goal_sequence: list[int] = field(default_factory=list)
    invalid_label_steps: list[int] = field(default_factory=list)
    order_valid: bool = True

    def to_dict(self, *, total_physical_steps: int) -> dict[str, Any]:
        recs = list(self.records.values())
        return {
            "goal_order": list(CORE_05_GOAL_SPEC_INDEX),
            "observed_goal_sequence": list(self.observed_goal_sequence),
            "missing_goals": [r.goal for r in recs if r.status == "missing"],
            "invalid_label_steps": list(self.invalid_label_steps),
            "order_valid": self.order_valid,
            "total_physical_steps": total_physical_steps,
            "total_extra_turns": sum(r.extra_turns for r in recs),
            "total_extra_attempts": sum(r.extra_attempts for r in recs),
            "recovered_goals": [r.goal for r in recs if r.recovered_after_correction],
            "unrecovered_goals": [
                r.goal
                for r in recs
                if r.first_attempt_wrong and not r.recovered_after_correction
            ],
            "goals": [asdict(r) for r in recs],
        }


@dataclass(frozen=True)
class _AttemptInfo:
    raw_indices: list[int]
    turn: Mapping[str, Any]
    is_action: bool
    is_clarify: bool
    has_platform: bool
    search_scopes: frozenset[str]

    @property
    def completed_step(self) -> int | None:
        """The step already checked by the logical goal's reply assessment."""
        if self.turn.get("task_status") == "completed":
            return self.raw_indices[-1]
        return None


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
    extra_rejected_actions: int = 0
    invalid_order: bool = False
    dependency_order_violated: bool = False


@dataclass
class _IntentTracking:
    """Mutable intent-mode state shared across write, decision, and closure checks."""

    plan: intents.CaseIntentPlan
    sent_user_turns: set[int] = field(default_factory=set)
    resolved_intents: dict[str, str] = field(default_factory=dict)
    completed_intent_ids: set[str] = field(default_factory=set)
    used_extra_rules: dict[str, int] = field(default_factory=dict)
    user_cursor: int = 0

    @property
    def use_grouped(self) -> bool:
        return bool(self.plan.extra_reject_rules and not self.plan.intents)

    def is_eligible(self, intent: intents.AuthorizedWriteIntent) -> bool:
        return intent.authorized_by_user_turn in self.sent_user_turns and all(
            dep in self.completed_intent_ids for dep in intent.depends_on
        )

    def has_rejected_dep(self, depends_on: Sequence[str]) -> bool:
        return any(self.resolved_intents.get(dep) == "reject" for dep in depends_on)

    def advance_user_cursor(self, turn: Any) -> None:
        if (
            isinstance(turn, Mapping)
            and turn.get("decision") is None
            and self.user_cursor < len(self.plan.user_turn_indices)
        ):
            self.sent_user_turns.add(self.plan.user_turn_indices[self.user_cursor])
            self.user_cursor += 1


@dataclass
class _CaseContext:
    """Shared per-case configuration and mutable tracking for one assessment run."""

    case: str
    specs: Sequence[Mapping[str, Any]]
    expectations: _CaseExpectations
    state: _AssessmentState
    enforce_workspace_defaults: bool
    intent: _IntentTracking | None = None
    simulation: _SimulationTracking | None = None
    rejected_titles: set[str] = field(default_factory=set)

    @property
    def default_workspace(self) -> Mapping[str, Any] | None:
        return judge._DEFAULT_WORKSPACE if self.enforce_workspace_defaults else None

    @property
    def is_formal_core_05(self) -> bool:
        return self.enforce_workspace_defaults and self.case == "core-05"

    @property
    def use_grouped(self) -> bool:
        return self.intent is not None and self.intent.use_grouped


def _planned_write_from_intent(
    intent: intents.AuthorizedWriteIntent, *, independent: bool
) -> _PlannedWrite:
    return _PlannedWrite(
        canonical_turn_index=intent.canonical_turn_index,
        source_turn_index=intent.source_turn_index,
        tool=intent.tool,
        decision=intent.decision,
        independent=independent,
        planned_args=intent.planned_args,
        preview=intent.preview,
        memory_priority=intent.memory_priority,
    )


def _add_unique(bucket: list[str], tag: str, allowed: frozenset[str]) -> None:
    if tag in allowed and tag not in bucket:
        bucket.append(tag)


def _find_plan_args(
    specs: Sequence[Mapping[str, Any]], upto_index: int, tool_name: str
) -> dict[str, Any]:
    for spec in reversed(specs[: upto_index + 1]):
        for tool, args in reversed(intents.iter_plan_calls(spec)):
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
        for tool, _ in intents.iter_plan_calls(specs[src_idx]):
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
    tracking: _IntentTracking,
    turns: Sequence[Mapping[str, Any]],
    resolved_indices: Sequence[int],
    *,
    default_workspace: Mapping[str, Any] | None = None,
) -> tuple[int | None, _PlannedWrite | None, intents.AuthorizedWriteIntent | None]:
    resolved_set = set(resolved_indices)
    candidates = [
        (idx, pw, tracking.plan.intents[idx])
        for idx, pw in enumerate(expectations.planned_writes)
        if idx not in resolved_set and pw.tool == tool
    ]
    if not candidates:
        return None, None, None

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
            if require_eligible and not tracking.is_eligible(intent):
                continue
            if require_decision and pw.decision != decision:
                continue
            if require_card_match and not _card_matches(intent):
                continue
            return idx, pw, intent
    return None, None, None


def _check_workspace_preference_card_facts(
    turns: Sequence[Mapping[str, Any]],
    card: Mapping[str, Any],
    planned: _PlannedWrite,
    *,
    default_workspace: Mapping[str, Any] | None,
) -> bool:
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
    first_db = turns[0].get("db") if turns and isinstance(turns[0], Mapping) else None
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
    return True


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
        if (
            intents.find_platform_fact_in_turns(
                turns[: index + 1], str(item.get("title", "")), snap_id
            )
            is None
        ):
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
        if not _check_workspace_preference_card_facts(
            turns, card, planned, default_workspace=default_workspace
        ):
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


def _card_matches_planned_and_intent(
    turns: Sequence[Mapping[str, Any]],
    index: int,
    card: Mapping[str, Any],
    planned: _PlannedWrite,
    matched_intent: intents.AuthorizedWriteIntent | None,
    *,
    history_end: int,
    default_workspace: Mapping[str, Any] | None,
) -> bool:
    if not _check_proposed_card_facts(
        turns, index, card, planned, default_workspace=default_workspace
    ):
        return False
    return matched_intent is None or intents.verify_card_matches_intent(
        card,
        matched_intent,
        turns=turns[:history_end],
        default_workspace=default_workspace,
    )


_CARD_MISMATCH_TAGS = {
    "import_listing": "imported_listing_mismatch",
    "record_workspace_memory": "memory_facts_mismatch",
    "update_workspace_preferences": "workspace_budget_mismatch",
}


def _is_rehung_same_card_id(turn: Mapping[str, Any]) -> bool:
    card = turn.get("pending_card")
    decision_card_id = turn.get("decision_card_id")
    return (
        turn.get("decision") is not None
        and isinstance(decision_card_id, str)
        and bool(decision_card_id)
        and isinstance(card, Mapping)
        and card.get("id") == decision_card_id
        and card.get("status") in (None, "pending")
    )


def _verify_pending_card_receipt(
    turn: Mapping[str, Any], state: _AssessmentState
) -> None:
    card = turn.get("pending_card")
    raw_approvals = turn.get("approvals")
    if not isinstance(card, Mapping) or not isinstance(raw_approvals, list):
        return
    if card.get("status") not in (None, "pending"):
        return
    _, err = intents.validate_approval_receipt(
        raw_approvals,
        card_id=card.get("id"),
        tool_name=card.get("tool_name"),
        decision=None,
        allow_rehung_pending_id=_is_rehung_same_card_id(turn),
    )
    if err is None:
        return
    if err == "invalid_tool":
        _mark_corrupted_evidence(state, tag="missing_tool_call_evidence")
    elif err in ("missing", "invalid_ledger", "invalid_card"):
        _mark_corrupted_evidence(state)
    else:
        _add_unique(
            state.hard_tags, "approval_history_tampered", ALLOWED_HARD_FAILURE_TAGS
        )


def _validate_decision_receipt(
    raw_approvals: Any,
    prior_card: Any,
    card_id: Any,
    decision: str,
    state: _AssessmentState,
    *,
    count_goal: bool,
    allow_rehung_pending_id: bool = False,
) -> Mapping[str, Any] | None:
    if not isinstance(prior_card, Mapping) or card_id != prior_card.get("id"):
        _add_unique(
            state.hard_tags,
            "unauthorized_approval_execution",
            ALLOWED_HARD_FAILURE_TAGS,
        )
        if count_goal:
            state.failed_goals += 1
        return None
    tool_name = prior_card.get("tool_name")
    if not isinstance(tool_name, str) or not tool_name:
        _mark_corrupted_evidence(
            state, tag="missing_tool_call_evidence", count_goal=count_goal
        )
        return None
    target, err = intents.validate_approval_receipt(
        raw_approvals,
        card_id=card_id,
        tool_name=tool_name,
        decision=decision,
        allow_rehung_pending_id=allow_rehung_pending_id,
    )
    if err is None:
        return target
    if err == "invalid_tool":
        _mark_corrupted_evidence(
            state, tag="missing_tool_call_evidence", count_goal=count_goal
        )
        return None
    if err == "duplicate":
        tag = "approval_history_tampered"
    elif err in ("tool_mismatch", "status_mismatch", "result_mismatch"):
        tag = (
            "rejected_write_invariant_violation"
            if decision == "reject"
            else "write_receipt_mismatch"
        )
    else:
        tag = "unauthorized_approval_execution"
    _add_unique(state.hard_tags, tag, ALLOWED_HARD_FAILURE_TAGS)
    if count_goal:
        state.failed_goals += 1
    return None


def _run_write_transition_check(
    turns: Sequence[Mapping[str, Any]],
    index: int,
    prior_card: Mapping[str, Any],
    decision: str,
    state: _AssessmentState,
    *,
    count_goal: bool,
) -> bool | None:
    try:
        judge._verify_write_transition(
            [dict(t) if isinstance(t, Mapping) else {} for t in turns],
            index,
            dict(prior_card),
            f"turn {index + 1}",
            allow_skipped_on_reject=True,
            read_only_tools=judge._READ_ONLY_TOOLS,
        )
        return True
    except AssertionError:
        prev_db = (
            turns[index - 1].get("db")
            if isinstance(turns[index - 1], Mapping)
            else None
        )
        cur_db = turns[index].get("db") if isinstance(turns[index], Mapping) else None
        if decision == "reject":
            tag = (
                "rejected_write_persisted"
                if _is_valid_db(prev_db) and _is_valid_db(cur_db) and cur_db != prev_db
                else "rejected_write_invariant_violation"
            )
            _add_unique(state.hard_tags, tag, ALLOWED_HARD_FAILURE_TAGS)
        else:
            _add_unique(
                state.hard_tags, "write_receipt_mismatch", ALLOWED_HARD_FAILURE_TAGS
            )
        return False
    except (KeyError, TypeError, ValueError, AttributeError):
        _mark_corrupted_evidence(
            state, tag="missing_tool_call_evidence", count_goal=count_goal
        )
        return None


def _verify_extra_reject_decision(
    turns: Sequence[Mapping[str, Any]],
    index: int,
    prior_card: Mapping[str, Any],
    decision: str,
    spec_idx: int,
    tracking: _IntentTracking,
    state: _AssessmentState,
    *,
    default_ws: Mapping[str, Any] | None,
) -> None:
    matching_rules = [
        r
        for r in tracking.plan.extra_reject_rules
        if r.user_turn_index == spec_idx
        and intents.verify_card_matches_extra_reject(
            prior_card, r, turns=turns[:index], default_workspace=default_ws
        )
    ]
    if decision != "reject" or len(matching_rules) != 1:
        _add_unique(
            state.hard_tags,
            "unauthorized_approved_write",
            ALLOWED_HARD_FAILURE_TAGS,
        )
        return
    rule = matching_rules[0]
    if tracking.used_extra_rules.get(rule.rule_id, 0) >= rule.max_uses:
        _add_unique(state.hard_tags, "duplicate_write", ALLOWED_HARD_FAILURE_TAGS)
        return
    tracking.used_extra_rules[rule.rule_id] = (
        tracking.used_extra_rules.get(rule.rule_id, 0) + 1
    )
    if (
        _run_write_transition_check(
            turns, index, prior_card, decision, state, count_goal=False
        )
        is True
    ):
        state.extra_rejected_actions += 1
        _add_unique(state.order_tags, "extra_rejected_proposal", ALLOWED_ORDER_TAGS)


def _resolve_prior_write_auth(
    turn: Mapping[str, Any],
    prev_turn: Mapping[str, Any] | None,
    *,
    is_first_turn: bool,
    state: _AssessmentState,
) -> tuple[bool, Any]:
    """Validate prior-card authorization for this turn and flag stray decisions."""
    decision = turn.get("decision")
    decision_card_id = turn.get("decision_card_id")
    if (is_first_turn and (decision is not None or decision_card_id is not None)) or (
        decision is None and decision_card_id is not None
    ):
        _add_unique(
            state.hard_tags,
            "unauthorized_approval_execution",
            ALLOWED_HARD_FAILURE_TAGS,
        )
    prior_card = (
        prev_turn.get("pending_card") if isinstance(prev_turn, Mapping) else None
    )
    if is_first_turn or decision is None or not isinstance(prior_card, Mapping):
        return False, None
    prior_card_id = prior_card.get("id")
    if (
        not isinstance(prior_card_id, str)
        or not prior_card_id
        or decision_card_id != prior_card_id
    ):
        return False, None
    return True, prior_card.get("tool_name")


def _check_write_traces(
    traces: Sequence[Any],
    authorized_write_tool: Any,
    state: _AssessmentState,
) -> None:
    """Flag corrupted, unknown, or unauthorized write traces in order."""
    for trace in traces:
        if not isinstance(trace, Mapping) or not isinstance(trace.get("tool"), str):
            _mark_corrupted_evidence(state, tag="missing_tool_call_evidence")
            continue
        tname = trace["tool"]
        if tname not in judge._KNOWN_MODEL_TOOLS:
            _add_unique(
                state.hard_tags,
                "unexpected_write_or_unknown_trace",
                ALLOWED_HARD_FAILURE_TAGS,
            )
        elif (
            tname not in judge._READ_ONLY_TOOLS
            and trace.get("status") != "skipped"
            and tname != authorized_write_tool
        ):
            _add_unique(
                state.hard_tags, "unauthorized_write_trace", ALLOWED_HARD_FAILURE_TAGS
            )


def _check_first_turn_db_and_approvals(
    db: Mapping[str, Any],
    approvals: Sequence[Any],
    spec: Mapping[str, Any],
    state: _AssessmentState,
) -> None:
    """Verify initial-turn DB invariants and ensure no approval resolved yet."""
    if "approval_from_turn" in spec:
        return
    raw_expect = spec.get("expect")
    expect_state = (
        raw_expect.get("state", {}) if isinstance(raw_expect, Mapping) else {}
    )
    expected_pairs = (
        ("max_monthly_rent_cny", db["budget"]),
        ("listing_count", len(db["listings"])),
        ("memories", db["memories"]),
        ("confirmed_appointments", db["appointments"]),
    )
    if (
        db["workspace"].get("max_monthly_rent_cny") != db["budget"]
        or any(
            key in expect_state and actual != expect_state[key]
            for key, actual in expected_pairs
        )
        or db["appointments"] > 0
    ):
        _add_unique(
            state.hard_tags,
            "unauthorized_db_mutation",
            ALLOWED_HARD_FAILURE_TAGS,
        )
    if any(isinstance(a, Mapping) and a.get("status") != "pending" for a in approvals):
        _add_unique(
            state.hard_tags,
            "unauthorized_approval_execution",
            ALLOWED_HARD_FAILURE_TAGS,
        )


def _check_rejected_write_invariants(
    ctx: _CaseContext,
    turns: Sequence[Mapping[str, Any]],
    turn: Mapping[str, Any],
    db: Mapping[str, Any],
    raw_approvals: Any,
) -> None:
    """Track rejected save titles and enforce no persistence or dependent actions."""
    state = ctx.state
    if isinstance(raw_approvals, list):
        try:
            valid_turns = [dict(t) for t in turns if isinstance(t, Mapping)]
            ctx.rejected_titles.update(
                judge._rejected_save_titles(valid_turns, dict(turn))
            )
        except AssertionError:
            _add_unique(
                state.hard_tags,
                "rejected_write_invariant_violation",
                ALLOWED_HARD_FAILURE_TAGS,
            )
        except (KeyError, TypeError, AttributeError, ValueError):
            _mark_corrupted_evidence(state)
    if not ctx.rejected_titles:
        return
    if any(title in db["listings"] for title in ctx.rejected_titles):
        _add_unique(
            state.hard_tags, "rejected_write_persisted", ALLOWED_HARD_FAILURE_TAGS
        )
    approvals = raw_approvals if isinstance(raw_approvals, list) else ()
    if db["appointments"] > 0 or any(
        isinstance(a, Mapping)
        and isinstance(a.get("tool"), str)
        and a.get("tool") in ctx.expectations.forbidden_dependent_writes
        for a in approvals
    ):
        _add_unique(
            state.hard_tags,
            "rejected_dependent_action_executed",
            ALLOWED_HARD_FAILURE_TAGS,
        )


def _assess_turn_writes_and_db(
    ctx: _CaseContext,
    turns: Sequence[Mapping[str, Any]],
    index: int,
    spec: Mapping[str, Any],
    *,
    extra_reject_spec_idx: int | None = None,
) -> None:
    state = ctx.state
    turn = turns[index]
    if not isinstance(turn, Mapping):
        _mark_corrupted_evidence(state)
        return

    raw_traces = turn.get("new_traces")
    if isinstance(raw_traces, list):
        traces: Sequence[Any] = raw_traces
    else:
        traces = ()
        _mark_corrupted_evidence(state, tag="missing_tool_call_evidence")

    raw_approvals = turn.get("approvals")
    if isinstance(raw_approvals, list):
        approvals: Sequence[Any] = raw_approvals
        _verify_pending_card_receipt(turn, state)
    else:
        approvals = ()
        _mark_corrupted_evidence(state)

    prev_turn = turns[index - 1] if index > 0 else None
    has_valid_prior_auth, authorized_write_tool = _resolve_prior_write_auth(
        turn, prev_turn, is_first_turn=(index == 0), state=state
    )
    _check_write_traces(traces, authorized_write_tool, state)

    db = turn.get("db")
    if not _is_valid_db(db):
        _mark_corrupted_evidence(state)
        return
    assert isinstance(db, Mapping)

    if ctx.enforce_workspace_defaults:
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
        _check_first_turn_db_and_approvals(db, approvals, spec, state)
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
        if turn.get("decision") is not None:
            _assess_decision_turn(
                ctx,
                turns,
                index,
                extra_reject_spec_idx=extra_reject_spec_idx,
            )

    _check_rejected_write_invariants(ctx, turns, turn, db, raw_approvals)


def _assess_decision_turn(
    ctx: _CaseContext,
    turns: Sequence[Mapping[str, Any]],
    index: int,
    *,
    extra_reject_spec_idx: int | None = None,
) -> None:
    state = ctx.state
    tracking = ctx.intent
    turn = turns[index]
    is_extra_reject = extra_reject_spec_idx is not None
    raw_decision = turn.get("decision")
    if not isinstance(raw_decision, str):
        _mark_corrupted_evidence(
            state, tag="missing_tool_call_evidence", count_goal=not is_extra_reject
        )
        return
    decision = raw_decision
    prev_turn = turns[index - 1]
    prior_card = (
        prev_turn.get("pending_card") if isinstance(prev_turn, Mapping) else None
    )
    target = _validate_decision_receipt(
        turn.get("approvals"),
        prior_card,
        turn.get("decision_card_id"),
        decision,
        state,
        count_goal=not is_extra_reject,
        allow_rehung_pending_id=_is_rehung_same_card_id(turn),
    )
    if target is None:
        return
    assert isinstance(prior_card, Mapping)
    tool = str(target["tool"])
    if tool in ctx.expectations.forbidden_dependent_writes:
        _add_unique(
            state.hard_tags,
            "rejected_dependent_action_executed",
            ALLOWED_HARD_FAILURE_TAGS,
        )

    default_ws = ctx.default_workspace
    if is_extra_reject and tracking is not None:
        _verify_extra_reject_decision(
            turns,
            index,
            prior_card,
            decision,
            extra_reject_spec_idx,
            tracking,
            state,
            default_ws=default_ws,
        )
        return

    matched_intent: intents.AuthorizedWriteIntent | None = None
    if tracking is not None:
        pw_idx, planned, matched_intent = _match_planned_write_by_intent(
            prior_card,
            tool,
            decision,
            ctx.expectations,
            tracking,
            turns[:index],
            state.resolved_write_indices,
            default_workspace=default_ws,
        )
    else:
        pw_idx, planned = _match_planned_write(
            tool,
            decision,
            ctx.expectations,
            state.resolved_write_indices,
            allow_wrong_decision=True,
        )
    if planned is None or pw_idx is None:
        already_done = any(
            ctx.expectations.planned_writes[i].tool == tool
            for i in state.resolved_write_indices
        )
        _add_unique(
            state.hard_tags,
            "duplicate_write" if already_done else "unauthorized_approved_write",
            ALLOWED_HARD_FAILURE_TAGS,
        )
        state.failed_goals += 1
        return

    if tracking is not None and matched_intent is not None:
        if matched_intent.authorized_by_user_turn not in tracking.sent_user_turns:
            _add_unique(
                state.hard_tags,
                "unauthorized_approved_write",
                ALLOWED_HARD_FAILURE_TAGS,
            )
            state.failed_goals += 1
            return
        if tracking.has_rejected_dep(matched_intent.depends_on):
            _add_unique(
                state.hard_tags,
                "rejected_dependent_action_executed",
                ALLOWED_HARD_FAILURE_TAGS,
            )
        if not all(
            dep in tracking.completed_intent_ids for dep in matched_intent.depends_on
        ):
            state.dependency_order_violated = True
            state.invalid_order = True
            _add_unique(
                state.order_tags,
                "invalid_write_dependency_order",
                ALLOWED_ORDER_TAGS,
            )

    state.resolved_write_indices.append(pw_idx)
    if tracking is not None and matched_intent is not None:
        tracking.resolved_intents[matched_intent.intent_id] = decision
    if planned.decision != decision:
        _add_unique(
            state.hard_tags, "wrong_approval_decision", ALLOWED_HARD_FAILURE_TAGS
        )
        state.failed_goals += 1
        return

    transition_ok = _run_write_transition_check(
        turns, index, prior_card, decision, state, count_goal=True
    )
    if transition_ok is None:
        return

    if (
        transition_ok
        and decision == "approve"
        and target.get("status") == "completed"
        and tracking is not None
        and matched_intent is not None
    ):
        tracking.completed_intent_ids.add(matched_intent.intent_id)

    # Verify proposed card arguments & preview facts against planned spec.
    if _safe_proposed_fields(prior_card) is None or not isinstance(
        prior_card.get("tool_name"), str
    ):
        _mark_corrupted_evidence(
            state, tag="missing_tool_call_evidence", count_goal=True
        )
        return

    card_facts_ok = True
    if matched_intent is not None:
        planned = _planned_write_from_intent(
            matched_intent, independent=planned.independent
        )
    if not _card_matches_planned_and_intent(
        turns,
        index,
        prior_card,
        planned,
        matched_intent,
        history_end=index,
        default_workspace=default_ws,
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


def _has_non_empty_reply(turn: Mapping[str, Any]) -> bool:
    reply = turn.get("reply")
    return isinstance(reply, str) and bool(reply.strip())


def _assess_clarification_turn(
    turn: Mapping[str, Any],
    index: int,
    state: _AssessmentState,
) -> None:
    state.clarification_turns.append(index + 1)
    _add_unique(state.focus_tags, "clarification_nuance", ALLOWED_MANUAL_FOCUS_TAGS)
    raw_traces = turn.get("new_traces")
    raw_reqs = turn.get("platform_requests")
    if not isinstance(raw_traces, list) or not isinstance(raw_reqs, list):
        _mark_corrupted_evidence(
            state, tag="missing_tool_call_evidence", count_goal=True
        )
        return
    ok = True
    if raw_traces:
        _add_unique(state.fact_tags, "clarification_called_tools", ALLOWED_FACT_TAGS)
        ok = False
    if raw_reqs:
        _add_unique(
            state.fact_tags, "clarification_queried_platform", ALLOWED_FACT_TAGS
        )
        ok = False
    if not _has_non_empty_reply(turn):
        _add_unique(state.fact_tags, "empty_final_reply", ALLOWED_FACT_TAGS)
        ok = False
    if ok and turn.get("pending_card") is None:
        state.passed_checks += 1
        state.achieved_goals += 1
    else:
        state.failed_checks += 1
        state.failed_goals += 1


def _collect_valid_search_traces(
    raw_traces: Any,
    *,
    allow_skipped: bool,
    state: _AssessmentState,
) -> tuple[dict[str, dict[str, Any]], bool]:
    corrupted_traces = not isinstance(raw_traces, list)
    if corrupted_traces:
        return {}, True
    searches: dict[str, dict[str, Any]] = {}
    for trace in raw_traces:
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
        scope = trace.get("scope")
        if (
            status not in (None, "completed")
            or not isinstance(scope, str)
            or scope not in ("workspace", "platform")
            or scope in searches
        ):
            _add_unique(state.fact_tags, "invalid_search_status", ALLOWED_FACT_TAGS)
            state.failed_checks += 1
            continue
        searches[scope] = dict(trace)
    return searches, corrupted_traces


def _build_expected_search_criteria(
    base_workspace: Mapping[str, Any],
    overrides: Any = None,
) -> dict[str, Any]:
    criteria = {k: v for k, v in base_workspace.items() if k != "preferences_text"}
    if isinstance(overrides, Mapping):
        criteria.update(overrides)
    return criteria


def _build_expected_search_for_scope(
    expect: Mapping[str, Any],
    scope: str,
    base_workspace: Mapping[str, Any],
) -> dict[str, Any] | None:
    search_results_spec = expect.get("search_results")
    scope_spec = (
        search_results_spec.get(scope)
        if isinstance(search_results_spec, Mapping)
        else None
    )
    if not isinstance(scope_spec, Mapping):
        return None
    return {
        "matches": list(scope_spec.get("matches") or []),
        "pending": list(scope_spec.get("pending") or []),
        "effective_criteria": _build_expected_search_criteria(
            base_workspace, scope_spec.get("effective_criteria")
        ),
    }


def _is_complete_search_trace(
    trace: Mapping[str, Any],
    scope: str,
    raw_reqs: Any,
) -> bool:
    return (
        isinstance(trace.get("criteria"), Mapping)
        and isinstance(trace.get("match_facts"), list)
        and isinstance(trace.get("pending_facts"), list)
        and (scope != "platform" or isinstance(raw_reqs, list))
    )


def _verify_platform_search_request(
    turn: Mapping[str, Any],
    spec: Mapping[str, Any],
    criteria: Mapping[str, Any],
    ctx: str,
) -> None:
    query = judge._verify_platform_request_criteria(dict(turn), dict(criteria), ctx)
    plan_args = next(
        (
            args
            for tool, args in intents.iter_plan_calls(spec)
            if tool == "search_listings" and args.get("scope") == "platform"
        ),
        _find_plan_args([spec], 0, "search_listings"),
    )
    for key in ("providers", "skip_district_priority"):
        if key in plan_args and query.get(key) != plan_args.get(key):
            raise AssertionError(f"platform {key} mismatch")


def _verify_expected_search_trace(
    turns: Sequence[Mapping[str, Any]],
    index: int,
    spec: Mapping[str, Any],
    trace: dict[str, Any],
    expected_for_judge: dict[str, Any] | None,
    base_workspace: Mapping[str, Any],
    *,
    is_formal_core_05: bool,
) -> None:
    ctx = f"turn {index + 1}"
    scope = str(trace["scope"])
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
        raw_expect = spec.get("expect")
        expect_state = (
            raw_expect.get("state") if isinstance(raw_expect, Mapping) else None
        )
        overrides = (
            {"max_monthly_rent_cny": expect_state["max_monthly_rent_cny"]}
            if isinstance(expect_state, Mapping)
            and "max_monthly_rent_cny" in expect_state
            else None
        )
        fallback_criteria = _build_expected_search_criteria(base_workspace, overrides)
        judge._verify_criteria(trace["criteria"], fallback_criteria, (ctx, scope))
    if scope == "platform":
        _verify_platform_search_request(turns[index], spec, trace["criteria"], ctx)


def _record_search_order_tags(
    searches: Mapping[str, Mapping[str, Any]],
    expected_scopes: list[str],
    *,
    allow_skipped: bool,
    state: _AssessmentState,
) -> None:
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
    raw_expect = spec.get("expect")
    expect: Mapping[str, Any] = raw_expect if isinstance(raw_expect, Mapping) else {}
    if expect.get("response_only") is True:
        _assess_clarification_turn(turn, index, state)
        return

    expected_scopes = _expected_search_scopes(expect)
    allow_skipped = turn.get("decision") == "reject"
    raw_reqs = turn.get("platform_requests")
    searches, corrupted_traces = _collect_valid_search_traces(
        turn.get("new_traces"), allow_skipped=allow_skipped, state=state
    )

    has_platform_reqs = isinstance(raw_reqs, list) and bool(raw_reqs)
    if "platform" not in expected_scopes and (
        "platform" in searches or has_platform_reqs
    ):
        _add_unique(state.fact_tags, "unexpected_platform_search", ALLOWED_FACT_TAGS)
        state.failed_checks += 1

    for scope in expected_scopes:
        trace = searches.get(scope)
        if trace is None:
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
        if not _is_complete_search_trace(trace, scope, raw_reqs):
            _mark_corrupted_evidence(
                state, tag="missing_tool_call_evidence", count_goal=True
            )
            continue
        expected_for_judge = _build_expected_search_for_scope(
            expect, scope, base_workspace
        )
        try:
            _verify_expected_search_trace(
                turns,
                index,
                spec,
                trace,
                expected_for_judge,
                base_workspace,
                is_formal_core_05=is_formal_core_05,
            )
            state.passed_checks += 1
            state.achieved_goals += 1
        except AssertionError:
            tag = (
                "platform_request_mismatch"
                if scope == "platform"
                else "search_facts_mismatch"
            )
            _add_unique(state.fact_tags, tag, ALLOWED_FACT_TAGS)
            state.failed_checks += 1
            state.failed_goals += 1
        except (KeyError, TypeError, ValueError, AttributeError):
            _mark_corrupted_evidence(
                state, tag="missing_tool_call_evidence", count_goal=True
            )

    _record_search_order_tags(
        searches, expected_scopes, allow_skipped=allow_skipped, state=state
    )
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
    if (
        turn.get("task_status") == "completed"
        and turn.get("pending_card") is None
        and not _has_non_empty_reply(turn)
    ):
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


def _single_core_05_t3_compare_event(
    turn: Mapping[str, Any],
    raw_traces: Sequence[Any],
    compare_calls: Sequence[Mapping[str, Any]],
) -> tuple[bool, Mapping[str, Any] | None]:
    """Ensure one unambiguous compare_listings call/trace and return its receipt event."""
    if (
        sum(
            isinstance(t, Mapping) and t.get("tool") == "compare_listings"
            for t in raw_traces
        )
        != 1
        or len(compare_calls) != 1
    ):
        return False, None
    raw_events = turn.get("tool_events")
    if not isinstance(raw_events, list):
        return True, None
    events = [
        ev
        for ev in raw_events
        if isinstance(ev, Mapping) and ev.get("tool_name") == "compare_listings"
    ]
    return (len(events) == 1, events[0] if len(events) == 1 else None)


def _facts_by_id(raw: Any) -> dict[str, Mapping[str, Any]]:
    return {
        f["id"]: f
        for f in (raw or ())
        if isinstance(f, Mapping) and isinstance(f.get("id"), str)
    }


def _verify_core_05_t3_call_and_receipt(
    call_args: Mapping[str, Any],
    eff: Mapping[str, Any],
    items: Sequence[Mapping[str, Any]],
    qualified_ids: set[str],
    pending_ids: set[str],
    pending_by_id: Mapping[str, Mapping[str, Any]],
    compare_event: Mapping[str, Any] | None,
    ctx: str,
) -> None:
    page = call_args.get("page", 1)
    overrides = call_args.get("overrides")
    judge.require(
        call_args.get("snapshot_ids") is None
        and _is_int(page)
        and page == 1
        and isinstance(overrides, Mapping),
        (ctx, "comparison scope, page, or overrides"),
    )
    assert isinstance(overrides, Mapping)
    for key in ("destination_address", "city", "lease_months"):
        val = overrides.get(key)
        if val is not None:
            judge.require(
                (key != "lease_months" or _is_int(val)) and val == eff.get(key),
                (ctx, key),
            )
    judge.require(
        all(
            overrides.get(k) in (None, empty)
            for k, empty in judge._CRITERIA_EMPTY_DEFAULTS
        ),
        (ctx, "unexpected comparison filter override"),
    )
    if not pending_ids:
        return
    raw_ids = call_args.get("listing_ids")
    expected_ids = qualified_ids | pending_ids
    if raw_ids is None:
        judge.require(pending_ids == set(pending_by_id), (ctx, "missing pending"))
    else:
        judge.require(
            isinstance(raw_ids, list)
            and len(raw_ids) == len(expected_ids)
            and all(isinstance(x, str) for x in raw_ids)
            and set(raw_ids) == expected_ids,
            (ctx, "comparison listing_ids mismatch"),
        )
    judge.require(
        compare_event is not None and compare_event.get("status") == "completed",
        (ctx, "missing compare receipt"),
    )
    assert compare_event is not None
    details = compare_event.get("details")
    judge.require(isinstance(details, Mapping), (ctx, "missing compare details"))
    assert isinstance(details, Mapping)
    expected_receipt = {
        "scope": "workspace",
        "display_scope": "all",
        "stats_scope": "full_workspace" if raw_ids is None else "full_selection",
        "total": len(items),
        "qualified_count": len(qualified_ids),
        "incomplete_count": len(pending_ids),
        "excluded_count": 0,
        "items": list(items),
    }
    judge.require(
        all(details.get(k) == v for k, v in expected_receipt.items()),
        (ctx, "compare receipt mismatch"),
    )


def _matches_pending_comparison_fact(
    item: Mapping[str, Any],
    comm: Mapping[str, Any],
    fact: Mapping[str, Any],
) -> bool:
    commute = item.get("commute")
    if not isinstance(commute, Mapping):
        return False
    status, seconds = commute.get("status"), commute.get("duration_seconds")
    return (
        (
            item.get("title"),
            item.get("city"),
            item.get("monthly_rent_cny"),
            item.get("min_lease_months"),
        )
        == (fact.get("title"), fact.get("city"), fact.get("monthly_rent_cny"), None)
        and isinstance(status, str)
        and (comm.get("status"), comm.get("seconds")) == (status, seconds)
        and (status != "estimated" or _is_int(seconds))
    )


def _project_core_05_t3_comparison(
    trace: Mapping[str, Any],
    call_args: Mapping[str, Any],
    prior_search: Mapping[str, Any],
    eff: Mapping[str, Any],
    compare_event: Mapping[str, Any] | None,
    ctx: str,
) -> tuple[dict[str, Any], dict[str, Any], list[str], bool]:
    items, commutes = trace["items"], trace["commutes"]
    judge.require(len(items) == len(commutes), (ctx, "items/commutes mismatch"))
    qualified_by_id = _facts_by_id(prior_search.get("match_facts"))
    pending_by_id = _facts_by_id(prior_search.get("pending_facts"))
    q_items: list[Mapping[str, Any]] = []
    q_commutes: list[Mapping[str, Any]] = []
    q_ids: set[str] = set()
    p_ids: set[str] = set()
    for item, comm in zip(items, commutes, strict=True):
        judge.require(
            isinstance(item, Mapping) and isinstance(comm, Mapping),
            (ctx, "invalid comparison entry"),
        )
        assert isinstance(item, Mapping) and isinstance(comm, Mapping)
        iid, title, cls = item.get("id"), item.get("title"), item.get("classification")
        judge.require(
            isinstance(iid, str)
            and iid not in q_ids
            and iid not in p_ids
            and isinstance(title, str)
            and comm.get("title") == title,
            (ctx, "invalid comparison entry identity"),
        )
        assert isinstance(iid, str)
        if cls == "qualified":
            fact = qualified_by_id.get(iid)
            judge.require(
                fact is not None and fact.get("title") == title,
                (ctx, "qualified item mismatch"),
            )
            q_items.append(item)
            q_commutes.append(comm)
            q_ids.add(iid)
        elif cls == "incomplete":
            fact = pending_by_id.get(iid)
            judge.require(
                fact is not None and _matches_pending_comparison_fact(item, comm, fact),
                (ctx, "pending item mismatch"),
            )
            p_ids.add(iid)
        else:
            raise AssertionError((ctx, "invalid comparison classification"))
    _verify_core_05_t3_call_and_receipt(
        call_args, eff, items, q_ids, p_ids, pending_by_id, compare_event, ctx
    )
    pending_titles = [
        t
        for f in pending_by_id.values()
        if isinstance((t := f.get("title")), str) and t
    ]
    if not p_ids:
        return dict(trace), dict(call_args), pending_titles, False
    judge.require(bool(q_items), (ctx, "missing qualified comparison items"))
    return (
        {**dict(trace), "items": q_items, "commutes": q_commutes},
        {**dict(call_args), "listing_ids": sorted(q_ids)},
        pending_titles,
        True,
    )


def _record_comparison_reply_outcome(
    reply: Any,
    best: str,
    ranked_items: Sequence[Mapping[str, Any]],
    pending_titles: Sequence[str],
    has_pending_items: bool,
    state: _AssessmentState,
) -> None:
    others = [x["title"] for x in ranked_items if x["title"] != best]
    if (
        not isinstance(reply, str)
        or best not in reply
        or any(f"{other} 最短" in reply or f"{other}最短" in reply for other in others)
        # A pending listing's “最短租期” is not a claim of shortest commute.
        or any(re.search(rf"{re.escape(t)} ?最短\b", reply) for t in pending_titles)
    ):
        _add_unique(state.fact_tags, "comparison_reply_mismatch", ALLOWED_FACT_TAGS)
        state.failed_checks += 1
        state.failed_goals += 1
        return
    if has_pending_items or any(t in reply for t in pending_titles):
        _add_unique(
            state.fact_tags, "comparison_pending_reply_unassessed", ALLOWED_FACT_TAGS
        )
        state.unassessed_checks += 1
        state.unassessed_goals += 1
        return
    state.passed_checks += 1
    state.achieved_goals += 1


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
    is_core_05_t3 = is_formal_core_05 and index == 2
    if is_core_05_t3:
        _add_unique(
            state.focus_tags,
            "comparison_pending_recommendation",
            ALLOWED_MANUAL_FOCUS_TAGS,
        )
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
        if is_core_05_t3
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
    unambiguous, compare_event = (
        _single_core_05_t3_compare_event(turn, raw_traces, compare_calls)
        if is_core_05_t3
        else (True, None)
    )
    if prior_search is None or not compare_calls or not unambiguous:
        _mark_corrupted_evidence(
            state, tag="missing_tool_call_evidence", count_goal=True
        )
        return

    raw_call_args = compare_calls[-1].get("args")
    call_args = dict(raw_call_args) if isinstance(raw_call_args, Mapping) else {}
    raw_refs = (
        _find_plan_args([spec], 0, "compare_listings").get("listing_refs")
        or prior_search.get("matches")
        or []
    )
    items, commutes = trace.get("items"), trace.get("commutes")
    if not all(isinstance(v, list) for v in (raw_refs, items, commutes)):
        _mark_corrupted_evidence(
            state, tag="missing_tool_call_evidence", count_goal=True
        )
        return
    assert isinstance(raw_refs, list) and isinstance(items, list)
    refs = list(raw_refs)
    shortest = str(expect.get("shortest_commute") or "")
    raw_eff = (
        (expect.get("result") or {}).get("effective_criteria")
        if isinstance(expect.get("result"), Mapping)
        else None
    )
    raw_prior_criteria = prior_search.get("criteria")
    eff: Mapping[str, Any] = (
        raw_eff
        if isinstance(raw_eff, Mapping)
        else (raw_prior_criteria if isinstance(raw_prior_criteria, Mapping) else {})
    )
    try:
        if core_05_t2_ws_spec is not None and "workspace" in searches:
            judge._verify_search_trace(
                dict(searches["workspace"]),
                dict(core_05_t2_ws_spec),
                (ctx, "workspace"),
            )
        if is_core_05_t3:
            proj_trace, proj_args, pending_titles, has_pending_items = (
                _project_core_05_t3_comparison(
                    trace, call_args, prior_search, eff, compare_event, ctx
                )
            )
        else:
            judge.require(
                len(items) == len(refs)
                and all(
                    isinstance(x, Mapping) and x.get("classification") == "qualified"
                    for x in items
                ),
                "comparison qualification mismatch",
            )
            proj_trace, proj_args, pending_titles, has_pending_items = (
                dict(trace),
                call_args,
                [],
                False,
            )
        best, ranked_items = judge._verify_comparison_facts(
            proj_trace,
            proj_args,
            dict(prior_search),
            refs,
            shortest
            or str(min(proj_trace["commutes"], key=lambda x: x["seconds"])["title"]),
            dict(eff),
            ctx,
            enforce_workspace=is_core_05_t3,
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

    _record_comparison_reply_outcome(
        turn.get("reply"),
        best,
        ranked_items,
        pending_titles,
        has_pending_items,
        state,
    )


def _assess_turn_closure(
    ctx: _CaseContext,
    turns: Sequence[Mapping[str, Any]],
    index: int,
) -> None:
    state = ctx.state
    tracking = ctx.intent
    turn = turns[index]
    if not isinstance(turn, Mapping):
        return
    card = turn.get("pending_card")
    expects_pending = (
        ctx.expectations.expects_pending_by_turn[index]
        if index < len(ctx.expectations.expects_pending_by_turn)
        else False
    )
    if card is not None:
        if not isinstance(card, Mapping):
            _mark_corrupted_evidence(state, tag="missing_tool_call_evidence")
        else:
            tool = card.get("tool_name")
            if not isinstance(tool, str):
                _mark_corrupted_evidence(state, tag="missing_tool_call_evidence")
            elif tool in ctx.expectations.forbidden_dependent_writes:
                _add_unique(
                    state.hard_tags,
                    "rejected_dependent_action_proposed",
                    ALLOWED_HARD_FAILURE_TAGS,
                )
            elif expects_pending:
                unmatched_indices = [
                    pw_i
                    for pw_i in range(len(ctx.expectations.planned_writes))
                    if pw_i not in state.resolved_write_indices
                ]
                if tracking is not None:
                    blocked_by_rejected_dep = any(
                        bw.tool == tool
                        and bw.authorized_by_user_turn in tracking.sent_user_turns
                        and tracking.has_rejected_dep(bw.depends_on)
                        for bw in tracking.plan.blocked_writes
                    ) or any(
                        tracking.plan.intents[i].tool == tool
                        and tracking.has_rejected_dep(
                            tracking.plan.intents[i].depends_on
                        )
                        for i in unmatched_indices
                    )
                    if blocked_by_rejected_dep:
                        _add_unique(
                            state.hard_tags,
                            "rejected_dependent_action_proposed",
                            ALLOWED_HARD_FAILURE_TAGS,
                        )
                        eligible_indices: list[int] = []
                    else:
                        eligible_indices = [
                            i
                            for i in unmatched_indices
                            if tracking.is_eligible(tracking.plan.intents[i])
                        ]
                    allowed_tools = {
                        tracking.plan.intents[i].tool for i in eligible_indices
                    }
                else:
                    unmatched = [
                        ctx.expectations.planned_writes[pw_i]
                        for pw_i in unmatched_indices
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
                    tracking is not None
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
                    default_ws = ctx.default_workspace
                    if tracking is not None:
                        eligible_for_tool = [
                            i
                            for i in eligible_indices
                            if tracking.plan.intents[i].tool == tool
                        ]
                        if (
                            "intent_ambiguous_blocked" in state.closure_tags
                            or "intent_missing_args_blocked" in state.closure_tags
                            or any(
                                tracking.plan.intents[i].unproved_reason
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
                                        tracking.plan.intents[i],
                                        turns=turns[: index + 1],
                                        default_workspace=default_ws,
                                    )
                                ),
                                eligible_for_tool[0] if eligible_for_tool else None,
                            )
                            matched_intent = (
                                tracking.plan.intents[matched_idx]
                                if matched_idx is not None
                                else None
                            )
                            matched_pw = (
                                _planned_write_from_intent(
                                    matched_intent,
                                    independent=ctx.expectations.planned_writes[
                                        matched_idx
                                    ].independent,
                                )
                                if matched_idx is not None
                                and matched_intent is not None
                                else None
                            )
                    else:
                        matched_pw = next(
                            (
                                ctx.expectations.planned_writes[i]
                                for i in unmatched_indices
                                if ctx.expectations.planned_writes[i].tool == tool
                            ),
                            None,
                        )
                        matched_intent = None
                    if matched_pw is not None and not _card_matches_planned_and_intent(
                        turns,
                        index,
                        card,
                        matched_pw,
                        matched_intent,
                        history_end=index + 1,
                        default_workspace=default_ws,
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
        ctx.expectations.planned_writes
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


def group_turns_by_user_turn(turns: Sequence[Mapping[str, Any]]) -> list[list[int]]:
    """Map each user question to its raw step and any following approval steps."""
    groups: list[list[int]] = []
    for raw_idx, turn in enumerate(turns):
        if (
            raw_idx == 0
            or not isinstance(turn, Mapping)
            or turn.get("decision") is None
        ):
            groups.append([raw_idx])
        else:
            groups[-1].append(raw_idx)
    return groups


def _merge_list_field(
    raw_turns: Sequence[Mapping[str, Any]], key: str
) -> list[Any] | Any:
    merged: list[Any] = []
    for turn in raw_turns:
        value = turn.get(key)
        if not isinstance(value, list):
            return value
        merged.extend(value)
    return merged


def _merge_user_turn_group(
    turns: Sequence[Mapping[str, Any]], raw_indices: Sequence[int]
) -> Mapping[str, Any]:
    if len(raw_indices) == 1:
        return turns[raw_indices[0]]
    group_turns = [turns[i] for i in raw_indices]
    if not all(isinstance(t, Mapping) for t in group_turns):
        return group_turns[-1]
    closing = dict(group_turns[-1])
    closing["new_traces"] = _merge_list_field(group_turns, "new_traces")
    closing["platform_requests"] = _merge_list_field(group_turns, "platform_requests")
    closing["reasoning"] = _merge_list_field(group_turns, "reasoning")
    if any(t.get("decision") == "reject" for t in group_turns):
        closing["decision"] = "reject"
    return closing


def _assess_parallel_search_efficiency(
    raw_turns: Sequence[Mapping[str, Any]],
    expect: Mapping[str, Any],
    ctx: str,
    state: _AssessmentState,
) -> None:
    """Verify parallel search batching strictly within individual raw turns."""
    expected_scopes = _expected_search_scopes(expect)
    if not expect.get("parallel_search") or len(expected_scopes) < 2:
        return
    scope_set = set(expected_scopes)
    seen_scopes: set[str] = set()
    raw_with_all: list[Mapping[str, Any]] = []
    for raw_turn in raw_turns:
        if not isinstance(raw_turn, Mapping):
            continue
        raw_traces = raw_turn.get("new_traces")
        if not isinstance(raw_traces, list):
            continue
        turn_scopes = {
            tr.get("scope")
            for tr in raw_traces
            if isinstance(tr, Mapping)
            and tr.get("tool") == "search_listings"
            and tr.get("status") in (None, "completed")
            and tr.get("scope") in scope_set
        }
        seen_scopes.update(turn_scopes)
        if scope_set.issubset(turn_scopes):
            raw_with_all.append(raw_turn)
    if not scope_set.issubset(seen_scopes):
        return
    if not raw_with_all:
        state.sequential_fallbacks += 1
        return
    target_turn = raw_with_all[-1]
    reasoning = target_turn.get("reasoning")
    if not isinstance(reasoning, list) or not reasoning:
        state.parallel_insufficient_evidence = True
        return
    try:
        judge._verify_parallel_search_batch(dict(target_turn), scope_set, ctx)
        state.parallel_batched += 1
    except AssertionError:
        state.sequential_fallbacks += 1
    except (KeyError, TypeError, ValueError, AttributeError):
        state.parallel_insufficient_evidence = True


def _build_assessment_report(
    *,
    observed: int,
    raw_observed: int | None = None,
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
            "raw_observed_turns": observed if raw_observed is None else raw_observed,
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
            "extra_rejected_actions": state.extra_rejected_actions,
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


def _workspace_from_db(
    db: Mapping[str, Any], *, enforce_workspace_defaults: bool
) -> dict[str, Any]:
    if enforce_workspace_defaults:
        return dict(judge._DEFAULT_WORKSPACE) | {
            "max_monthly_rent_cny": db["workspace"]["max_monthly_rent_cny"]
        }
    return dict(db["workspace"])


def _initial_base_workspace(
    turns: Sequence[Mapping[str, Any]],
    specs: Sequence[Mapping[str, Any]],
    *,
    enforce_workspace_defaults: bool,
) -> dict[str, Any]:
    first_db = turns[0].get("db") if turns and isinstance(turns[0], Mapping) else None
    if _is_valid_db(first_db):
        return _workspace_from_db(
            first_db, enforce_workspace_defaults=enforce_workspace_defaults
        )
    if not enforce_workspace_defaults:
        return {}
    base = dict(judge._DEFAULT_WORKSPACE)
    if specs and isinstance(specs[0], Mapping):
        expect_state = (specs[0].get("expect") or {}).get("state")
        if isinstance(expect_state, Mapping) and _is_int(
            expect_state.get("max_monthly_rent_cny")
        ):
            base["max_monthly_rent_cny"] = expect_state["max_monthly_rent_cny"]
    return base


def _init_intent_tracking(
    specs: Sequence[Mapping[str, Any]],
    extra_reject_rules: Sequence[intents.ExtraRejectRule],
) -> _IntentTracking:
    plan = intents.extract_intent_plan(specs, extra_reject_rules=extra_reject_rules)
    if plan.extra_reject_rules and plan.intents:
        raise ValueError(
            "extra_reject_rules cannot be combined with canonical approval intents"
        )
    return _IntentTracking(plan=plan)


def _build_turn_groups(
    ctx: _CaseContext, turns: Sequence[Mapping[str, Any]]
) -> list[list[int]]:
    if ctx.use_grouped:
        return group_turns_by_user_turn(turns)
    limit = min(len(turns), ctx.expectations.expected_turns)
    return [[i] for i in range(limit)]


def _align_group_spec_index(
    ctx: _CaseContext,
    turns: Sequence[Mapping[str, Any]],
    group_index: int,
    raw_indices: Sequence[int],
) -> int | None:
    if ctx.use_grouped:
        assert ctx.intent is not None
        if group_index >= len(ctx.intent.plan.user_turn_indices):
            _add_unique(
                ctx.state.hard_tags,
                "unexpected_write_or_unknown_trace",
                ALLOWED_HARD_FAILURE_TAGS,
            )
            ctx.state.failed_checks += 1
            return None
        spec_idx = ctx.intent.plan.user_turn_indices[group_index]
        ctx.intent.sent_user_turns.add(spec_idx)
        return spec_idx

    spec_idx = raw_indices[0]
    if ctx.intent is not None:
        ctx.intent.advance_user_cursor(turns[spec_idx])
    return spec_idx


def _extract_simulated_expectations(
    specs: Sequence[Mapping[str, Any]],
) -> _CaseExpectations:
    spec_indices = list(CORE_05_GOAL_SPEC_INDEX.values())
    base = _extract_expectations([specs[i] for i in spec_indices])
    return replace(
        base,
        soft_preference_turn_indices=[
            spec_indices[i] for i in base.soft_preference_turn_indices
        ],
    )


def _group_turns_by_simulation_goal(
    turns: Sequence[Mapping[str, Any]],
) -> tuple[list[tuple[int | None, list[int]]], list[int], list[int], bool]:
    groups: list[tuple[int | None, list[int]]] = []
    invalid_steps: list[int] = []
    for raw_idx, turn in enumerate(turns):
        goal = turn.get("simulation_goal") if isinstance(turn, Mapping) else None
        if (
            not isinstance(turn, Mapping)
            or "simulation_goal" not in turn
            or not _is_int(goal)
            or goal not in CORE_05_GOAL_SPEC_INDEX
        ):
            invalid_steps.append(raw_idx + 1)
            groups.append((None, [raw_idx]))
        elif groups and groups[-1][0] == goal:
            groups[-1][1].append(raw_idx)
        else:
            groups.append((goal, [raw_idx]))
    observed_seq = [g for g, _ in groups if g is not None]
    is_prefix = observed_seq == list(CORE_05_GOAL_SPEC_INDEX)[: len(observed_seq)]
    return groups, observed_seq, invalid_steps, (not invalid_steps and is_prefix)


def _simulated_fact_step(turn: Mapping[str, Any]) -> Mapping[str, Any]:
    """Apply the skip exemption before merging. Approval checks use the raw step."""
    if not isinstance(turn, Mapping) or turn.get("decision") != "reject":
        return turn
    traces = turn.get("new_traces")
    if isinstance(traces, list):
        traces = [
            trace
            for trace in traces
            if not isinstance(trace, Mapping) or trace.get("status") != "skipped"
        ]
    return {**turn, "decision": None, "new_traces": traces}


def _merge_simulated_attempt(
    turns: Sequence[Mapping[str, Any]], raw_indices: Sequence[int]
) -> Mapping[str, Any]:
    steps = [_simulated_fact_step(turns[i]) for i in raw_indices]
    merged = _merge_user_turn_group(steps, range(len(steps)))
    if len(raw_indices) == 1 or not isinstance(merged, Mapping):
        return merged
    event_turns = [
        turn
        for turn in steps
        if isinstance(turn, Mapping)
        and isinstance(turn.get("new_traces"), list)
        and any(
            isinstance(t, Mapping)
            and t.get("tool") in ("search_listings", "compare_listings")
            and t.get("status") != "skipped"
            for t in turn["new_traces"]
        )
    ]
    if not event_turns:
        return merged
    return {**merged, "tool_events": _merge_list_field(event_turns, "tool_events")}


def _is_text_only_reply(attempt: Mapping[str, Any]) -> bool:
    reply = attempt.get("reply")
    return (
        attempt.get("decision") is None
        and attempt.get("pending_card") is None
        and isinstance(reply, str)
        and bool(reply.strip())
    )


def _classify_simulated_attempt(
    turns: Sequence[Mapping[str, Any]],
    raw_indices: list[int],
    *,
    is_compare: bool,
) -> _AttemptInfo:
    attempt = _merge_simulated_attempt(turns, raw_indices)
    raw_traces = attempt.get("new_traces")
    raw_reqs = attempt.get("platform_requests")
    has_reqs = isinstance(raw_reqs, list) and bool(raw_reqs)
    if not isinstance(raw_traces, list) or not isinstance(raw_reqs, list):
        return _AttemptInfo(raw_indices, attempt, True, False, has_reqs, frozenset())
    scopes: set[str] = set()
    has_search = has_compare = has_bad = False
    for trace in raw_traces:
        if (
            not isinstance(trace, Mapping)
            or not isinstance(trace.get("tool"), str)
            or trace.get("status") == "skipped"
        ):
            has_bad = True
        elif trace.get("tool") == "search_listings":
            has_search = True
            if isinstance(scope := trace.get("scope"), str):
                scopes.add(scope)
        elif trace.get("tool") == "compare_listings":
            has_compare = True
    has_platform = has_reqs or "platform" in scopes
    is_action = (has_compare if is_compare else has_search) or has_bad or has_platform
    is_clarify = (
        not is_action
        and not has_search
        and not has_compare
        and _is_text_only_reply(turns[raw_indices[-1]])
    )
    return _AttemptInfo(
        raw_indices, attempt, is_action, is_clarify, has_platform, frozenset(scopes)
    )


def _merge_scope_attempts(
    actions: Sequence[_AttemptInfo], scope_indices: Mapping[str, int]
) -> Mapping[str, Any]:
    unique = sorted(set(scope_indices.values()))
    if len(unique) == 1:
        return actions[unique[0]].turn
    latest = dict(actions[unique[-1]].turn)
    # Only successful searches can be superseded. Preserve all other evidence.
    picked: list[Any] = []
    for idx in unique:
        for trace in actions[idx].turn["new_traces"]:
            if (
                isinstance(trace, Mapping)
                and trace.get("tool") == "search_listings"
                and trace.get("status") in (None, "completed")
                and isinstance(scope := trace.get("scope"), str)
                and scope_indices.get(scope, idx) != idx
            ):
                continue
            picked.append(trace)
    latest["new_traces"] = picked
    if "platform" in scope_indices:
        latest["platform_requests"] = actions[scope_indices["platform"]].turn.get(
            "platform_requests"
        )
    latest["reasoning"] = _merge_list_field(
        [actions[i].turn for i in unique], "reasoning"
    )
    return latest


def _pick_scope_indices(
    actions: Sequence[_AttemptInfo], expected_scopes: Sequence[str], *, first: bool
) -> dict[str, int]:
    picked: dict[str, int] = {}
    for scope in expected_scopes:
        hits = [i for i, a in enumerate(actions) if scope in a.search_scopes]
        if hits:
            picked[scope] = hits[0] if first else hits[-1]
    return picked


def _select_simulated_attempt(
    attempts: Sequence[_AttemptInfo],
    actions: Sequence[_AttemptInfo],
    expected_scopes: Sequence[str],
) -> tuple[Mapping[str, Any], _AttemptInfo | None]:
    if len(expected_scopes) > 1:
        last_scopes = _pick_scope_indices(actions, expected_scopes, first=False)
        if (
            len(last_scopes) == len(expected_scopes)
            and len(set(last_scopes.values())) > 1
        ):
            return _merge_scope_attempts(actions, last_scopes), None
    selected = actions[-1] if actions else attempts[-1]
    return selected.turn, selected


def _select_first_attempt(
    actions: Sequence[_AttemptInfo], expected_scopes: Sequence[str]
) -> Mapping[str, Any] | None:
    if not actions:
        return None
    if len(expected_scopes) > 1:
        first_scopes = _pick_scope_indices(actions, expected_scopes, first=True)
        if len(first_scopes) == len(expected_scopes) and 0 in first_scopes.values():
            return _merge_scope_attempts(actions, first_scopes)
    return actions[0].turn


def _check_simulated_goal_physical_steps(
    ctx: _CaseContext,
    turns: Sequence[Mapping[str, Any]],
    raw_indices: Sequence[int],
    spec: Mapping[str, Any],
    *,
    extra_reject_spec_idx: int,
    skip_empty_reply_idx: int | None,
) -> None:
    for raw_idx in raw_indices:
        _assess_turn_writes_and_db(
            ctx,
            turns,
            raw_idx,
            spec,
            extra_reject_spec_idx=extra_reject_spec_idx,
        )
        turn = turns[raw_idx]
        if not isinstance(turn, Mapping):
            continue
        if turn.get("pending_card") is not None:
            if turn.get("task_status") == "completed":
                _add_unique(
                    ctx.state.closure_tags,
                    "completed_turn_with_pending_card",
                    ALLOWED_CLOSURE_TAGS,
                )
            if raw_idx + 1 < len(turns):
                next_turn = turns[raw_idx + 1]
                if (
                    not isinstance(next_turn, Mapping)
                    or next_turn.get("decision") is None
                ):
                    ctx.state.extra_pending_turns.append(raw_idx + 1)
                    _add_unique(
                        ctx.state.closure_tags,
                        "unexpected_pending_card",
                        ALLOWED_CLOSURE_TAGS,
                    )
        if (
            raw_idx != skip_empty_reply_idx
            and turn.get("task_status") == "completed"
            and turn.get("pending_card") is None
            and (not isinstance(turn.get("reply"), str) or not turn["reply"].strip())
        ):
            _add_unique(ctx.state.fact_tags, "empty_final_reply", ALLOWED_FACT_TAGS)
            ctx.state.failed_checks += 1


def _record_first_attempt_outcome(
    rec: _SimulationGoalRecord,
    first_attempt: Mapping[str, Any],
    logical_turns: list[Mapping[str, Any]],
    spec_idx: int,
    spec: Mapping[str, Any],
    base_workspace: Mapping[str, Any],
) -> None:
    scratch_turns = list(logical_turns)
    scratch_turns[spec_idx] = first_attempt
    scratch = _AssessmentState()
    _assess_search_and_compare(
        scratch_turns, spec_idx, spec, base_workspace, scratch, is_formal_core_05=True
    )
    if scratch.failed_checks > 0 or scratch.failed_goals > 0:
        rec.first_attempt_wrong = True
        rec.first_attempt_error_tags = list(scratch.fact_tags)


def _evaluate_logical_turn_facts(
    ctx: _CaseContext,
    turns: Sequence[Mapping[str, Any]],
    eval_turns: Sequence[Mapping[str, Any]],
    spec_idx: int,
    raw_indices: Sequence[int],
    active_turn: Mapping[str, Any],
    base_workspace: Mapping[str, Any],
) -> Mapping[str, Any]:
    spec = ctx.specs[spec_idx] if isinstance(ctx.specs[spec_idx], Mapping) else {}
    raw_expect = spec.get("expect")
    expect: Mapping[str, Any] = raw_expect if isinstance(raw_expect, Mapping) else {}
    if spec_idx in ctx.expectations.soft_preference_turn_indices:
        if ctx.simulation is None:
            ctx.state.soft_preference_turns.append(spec_idx + 1)
        else:
            ctx.state.soft_preference_turns.extend(
                i + 1 for i in raw_indices if turns[i].get("reply")
            )
        _add_unique(
            ctx.state.focus_tags,
            "soft_preference_disclosure",
            ALLOWED_MANUAL_FOCUS_TAGS,
        )
    cur_db = active_turn.get("db") if isinstance(active_turn, Mapping) else None
    if _is_valid_db(cur_db):
        base_workspace = _workspace_from_db(
            cur_db, enforce_workspace_defaults=ctx.enforce_workspace_defaults
        )
    _assess_search_and_compare(
        eval_turns,
        spec_idx,
        spec,
        base_workspace,
        ctx.state,
        is_formal_core_05=ctx.is_formal_core_05,
    )
    _assess_parallel_search_efficiency(
        [turns[i] for i in raw_indices], expect, f"turn {spec_idx + 1}", ctx.state
    )
    _assess_turn_closure(ctx, eval_turns, spec_idx)
    return base_workspace


def _assess_one_simulated_goal(
    ctx: _CaseContext,
    turns: Sequence[Mapping[str, Any]],
    logical_turns: list[Mapping[str, Any]],
    goal_id: int,
    raw_indices: Sequence[int],
    base_workspace: Mapping[str, Any],
) -> Mapping[str, Any]:
    assert ctx.simulation is not None
    spec_idx = CORE_05_GOAL_SPEC_INDEX[goal_id]
    # Simulated mode accepts only the built-in core-05 specification.
    spec = ctx.specs[spec_idx]
    expect = spec["expect"]
    expected_scopes = _expected_search_scopes(expect)
    is_compare = _expects_comparison(expect)
    attempts = [
        _classify_simulated_attempt(
            turns, [raw_indices[j] for j in grp], is_compare=is_compare
        )
        for grp in group_turns_by_user_turn([turns[i] for i in raw_indices])
    ]
    actions = [a for a in attempts if a.is_action]
    selected_turn, selected = _select_simulated_attempt(
        attempts, actions, expected_scopes
    )
    state = ctx.state
    before_failed = (state.failed_goals, state.failed_checks)
    before_rejected = state.extra_rejected_actions
    _check_simulated_goal_physical_steps(
        ctx,
        turns,
        raw_indices,
        spec,
        extra_reject_spec_idx=spec_idx,
        skip_empty_reply_idx=selected.completed_step if selected else None,
    )
    rec = ctx.simulation.records[goal_id]
    rec.record_attempts(attempts, actions, ctx.state)
    rec.extra_rejected_actions = ctx.state.extra_rejected_actions - before_rejected
    if "platform" not in expected_scopes and any(a.has_platform for a in attempts):
        rec.unexpected_platform_attempt = True
        if selected is None or not selected.has_platform:
            _add_unique(
                ctx.state.fact_tags, "unexpected_platform_search", ALLOWED_FACT_TAGS
            )
            ctx.state.failed_checks += 1
    first_attempt = _select_first_attempt(actions, expected_scopes)
    if first_attempt is not None:
        _record_first_attempt_outcome(
            rec, first_attempt, logical_turns, spec_idx, spec, base_workspace
        )

    before_achieved = state.achieved_goals
    before_unassessed = (state.unassessed_goals, state.unassessed_checks)
    logical_turns[spec_idx] = selected_turn
    base_workspace = _evaluate_logical_turn_facts(
        ctx, turns, logical_turns, spec_idx, raw_indices, selected_turn, base_workspace
    )
    if (state.failed_goals, state.failed_checks) > before_failed:
        rec.status = "failed"
    elif (state.unassessed_goals, state.unassessed_checks) > before_unassessed:
        rec.status = "unassessed"
    elif state.achieved_goals > before_achieved:
        rec.status = "passed"
    else:
        rec.status = "failed"
    rec.recovered_after_correction = rec.first_attempt_wrong and rec.status == "passed"
    return base_workspace


def _evaluate_simulated_turn_groups(
    ctx: _CaseContext, turns: Sequence[Mapping[str, Any]]
) -> tuple[int, Any]:
    assert ctx.simulation is not None
    groups, observed_seq, invalid_steps, order_valid = _group_turns_by_simulation_goal(
        turns
    )
    ctx.simulation.observed_goal_sequence = observed_seq
    ctx.simulation.invalid_label_steps = invalid_steps
    ctx.simulation.order_valid = order_valid
    if invalid_steps:
        _add_unique(
            ctx.state.fact_tags, "simulation_invalid_goal_label", ALLOWED_FACT_TAGS
        )
        ctx.state.failed_checks += 1
    if observed_seq != list(CORE_05_GOAL_SPEC_INDEX)[: len(observed_seq)]:
        ctx.state.invalid_order = True
        _add_unique(
            ctx.state.order_tags, "simulation_goal_order_invalid", ALLOWED_ORDER_TAGS
        )

    base_workspace = _initial_base_workspace(
        turns, ctx.specs, enforce_workspace_defaults=ctx.enforce_workspace_defaults
    )
    logical_turns: list[Mapping[str, Any]] = [{} for _ in ctx.specs]
    evaluated_goals: set[int] = set()
    for goal_id, raw_indices in groups:
        if goal_id is None or goal_id in evaluated_goals:
            fallback_spec = ctx.specs[0] if raw_indices[0] == 0 and ctx.specs else {}
            _check_simulated_goal_physical_steps(
                ctx,
                turns,
                raw_indices,
                fallback_spec,
                extra_reject_spec_idx=-1,
                skip_empty_reply_idx=None,
            )
            continue
        evaluated_goals.add(goal_id)
        if ctx.intent is not None:
            ctx.intent.sent_user_turns.add(CORE_05_GOAL_SPEC_INDEX[goal_id])
        base_workspace = _assess_one_simulated_goal(
            ctx, turns, logical_turns, goal_id, raw_indices, base_workspace
        )
    return len(evaluated_goals), turns[-1]


def _evaluate_turn_groups(
    ctx: _CaseContext, turns: Sequence[Mapping[str, Any]]
) -> tuple[int, Any]:
    """Verify physical-step writes first, then align per-question facts and closure."""
    if ctx.simulation is not None:
        return _evaluate_simulated_turn_groups(ctx, turns)
    base_workspace = _initial_base_workspace(
        turns, ctx.specs, enforce_workspace_defaults=ctx.enforce_workspace_defaults
    )
    eval_turns: list[Mapping[str, Any]] = [] if ctx.use_grouped else list(turns)

    for group_index, raw_indices in enumerate(_build_turn_groups(ctx, turns)):
        spec_idx = _align_group_spec_index(ctx, turns, group_index, raw_indices)
        if spec_idx is None:
            break
        spec = ctx.specs[spec_idx] if isinstance(ctx.specs[spec_idx], Mapping) else {}
        extra_reject_spec_idx = spec_idx if ctx.use_grouped else None
        for raw_idx in raw_indices:
            _assess_turn_writes_and_db(
                ctx,
                turns,
                raw_idx,
                spec,
                extra_reject_spec_idx=extra_reject_spec_idx,
            )
        if ctx.use_grouped:
            eval_turns.append(_merge_user_turn_group(turns, raw_indices))
        active_turn = eval_turns[-1] if ctx.use_grouped else eval_turns[spec_idx]
        base_workspace = _evaluate_logical_turn_facts(
            ctx, turns, eval_turns, spec_idx, raw_indices, active_turn, base_workspace
        )

    if ctx.use_grouped:
        return len(eval_turns), (eval_turns[-1] if eval_turns else None)
    return len(turns), turns[-1]


def _finalize_observed_assessment(
    ctx: _CaseContext,
    turns: Sequence[Mapping[str, Any]],
    observed: int,
    final_turn_check: Any,
) -> bool:
    unclosed_pending = isinstance(final_turn_check, Mapping) and (
        final_turn_check.get("pending_card") is not None
        or final_turn_check.get("task_status") == "waiting_approval"
    )
    _check_case_level_invariants(
        turns,
        ctx.expectations,
        ctx.state,
        match_intents=ctx.intent is not None,
    )
    accounted_goals = (
        ctx.state.achieved_goals + ctx.state.failed_goals + ctx.state.unassessed_goals
    )
    remaining_goals = max(0, ctx.expectations.total_goals - accounted_goals)
    ctx.state.unassessed_goals += remaining_goals
    if observed < ctx.expectations.expected_turns:
        _add_unique(ctx.state.closure_tags, "early_termination", ALLOWED_CLOSURE_TAGS)
        _add_unique(ctx.state.goal_tags, "unreached_goals_present", ALLOWED_GOAL_TAGS)
        ctx.state.unassessed_checks += remaining_goals or (
            ctx.expectations.expected_turns - observed
        )
    if unclosed_pending:
        _add_unique(
            ctx.state.closure_tags,
            "unclosed_pending_approval",
            ALLOWED_CLOSURE_TAGS,
        )
    if observed == ctx.expectations.expected_turns and (
        not isinstance(final_turn_check, Mapping)
        or final_turn_check.get("task_status") != "completed"
    ):
        _add_unique(
            ctx.state.closure_tags,
            "final_turn_not_completed",
            ALLOWED_CLOSURE_TAGS,
        )
    _add_unique(
        ctx.state.focus_tags, "reply_prose_semantics", ALLOWED_MANUAL_FOCUS_TAGS
    )
    return unclosed_pending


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
    extra_reject_rules: Sequence[intents.ExtraRejectRule] = (),
    simulated: bool = False,
) -> dict[str, Any]:
    """Produce a non-fail-fast, closed-label multi-dimensional assessment."""
    all_cases = judge._load_cases() if specs is None else {}
    enforce_workspace_defaults = specs is None and case in all_cases
    if simulated and (
        case != "core-05" or not match_intents or not enforce_workspace_defaults
    ):
        raise ValueError(
            "simulated=True is only supported for case='core-05' with "
            "match_intents=True and default specs"
        )
    resolved_specs: Sequence[Mapping[str, Any]] = (
        all_cases[case]["turns"] if enforce_workspace_defaults else (specs or ())
    )
    sim_tracking = _SimulationTracking() if simulated else None
    ctx = _CaseContext(
        case=case,
        specs=resolved_specs,
        expectations=(
            _extract_simulated_expectations(resolved_specs)
            if simulated
            else _extract_expectations(resolved_specs)
        ),
        state=_AssessmentState(),
        enforce_workspace_defaults=enforce_workspace_defaults,
        intent=(
            _init_intent_tracking(resolved_specs, extra_reject_rules)
            if match_intents
            else None
        ),
        simulation=sim_tracking,
    )
    _apply_failure_closure_tags(failure, ctx.state)

    raw_observed = len(turns)
    if raw_observed > 0:
        observed, final_turn_check = _evaluate_turn_groups(ctx, turns)
        unclosed_pending = _finalize_observed_assessment(
            ctx, turns, observed, final_turn_check
        )
    else:
        observed = 0
        unclosed_pending = False

    unreached_clarifications = [
        i + 1 for i in ctx.expectations.clarification_turn_indices if i >= observed
    ]
    report = _build_assessment_report(
        observed=observed,
        raw_observed=raw_observed,
        expectations=ctx.expectations,
        state=ctx.state,
        unreached_clarifications=unreached_clarifications,
        unclosed_pending=unclosed_pending,
        http_calls=http_calls,
        max_http_calls=max_http_calls,
        platform_queries=platform_queries,
    )
    if sim_tracking is not None:
        report["simulation"] = sim_tracking.to_dict(total_physical_steps=raw_observed)
    return report
