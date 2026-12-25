"""Counterexample and behavior tests for simulated core-05 V2 dialogue assessment."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from evals.v2_dialogue_assessment import (
    ALLOWED_ASSESSMENT_STRINGS,
    ALLOWED_FACT_TAGS,
    assess_dialogue_case,
)
from evals.v2_dialogue_intents import extra_reject_rules_for_case
from evals.v2_dialogue_judge import _load_cases
from evals.v2_dialogue_offline import run_case
from tests.test_v2_dialogue_assessment import _make_provable_four_item_core_05_turns
from tests.test_v2_dialogue_model_judge import _make_core_05_dedup_exhausted_turns


@pytest.fixture(scope="module")
def core_05_base_turns(
    tmp_path_factory: pytest.TempPathFactory,
) -> list[dict[str, Any]]:
    root = tmp_path_factory.mktemp("v2-simulated-assessment")
    return run_case("core-05", root)["turns"]


def _clone(obj: Any) -> Any:
    return copy.deepcopy(obj)


def _core_05_rules() -> tuple[Any, ...]:
    return extra_reject_rules_for_case("core-05")


def _assess_sim(
    turns: list[dict[str, Any]],
    *,
    with_rules: bool = True,
    failure: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return assess_dialogue_case(
        "core-05",
        turns,
        match_intents=True,
        extra_reject_rules=_core_05_rules() if with_rules else (),
        failure=failure,
        simulated=True,
    )


def _build_sim_turns(
    base_turns: list[dict[str, Any]], *, drop_t4: bool = True
) -> list[dict[str, Any]]:
    cloned = _clone(base_turns)
    mapping = [(0, 0), (1, 1), (2, 2), (4, 3), (5, 5)]
    if not drop_t4:
        mapping.insert(3, (3, 3))
    out: list[dict[str, Any]] = []
    for raw_idx, goal in mapping:
        turn = _clone(cloned[raw_idx])
        turn["simulation_goal"] = goal
        out.append(turn)
    return out


def _make_clarification_turn(
    template: dict[str, Any],
    goal: int,
    *,
    user_input: str = "SYNTHETIC_USER_FOLLOWUP",
    reply: str = "SYNTHETIC_AGENT_CLARIFY?",
    task_status: str = "completed",
) -> dict[str, Any]:
    return {
        "turn": 0,
        "simulation_goal": goal,
        "input": user_input,
        "reply": reply,
        "task_status": task_status,
        "pending_card": None,
        "decision": None,
        "decision_card_id": None,
        "new_traces": [],
        "platform_requests": [],
        "reasoning": [],
        "tool_events": [],
        "approvals": _clone(template["approvals"]),
        "db": _clone(template["db"]),
    }


def _make_goal0_budget_reject_pair(
    base_t0: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    card = {
        "id": "card-sim-budget-1",
        "tool_name": "update_workspace_preferences",
        "status": "pending",
        "arguments": {"max_monthly_rent_cny": 4500},
        "preview": {
            "before": {"max_monthly_rent_cny": 4000},
            "after": {"max_monthly_rent_cny": 4500},
        },
    }
    pending_receipt = {
        "id": card["id"],
        "tool": card["tool_name"],
        "status": "pending",
        "result": None,
    }
    rejected_receipt = {
        "id": card["id"],
        "tool": card["tool_name"],
        "status": "rejected",
        "result": {"status": "rejected"},
    }
    propose_turn = {
        "turn": 1,
        "simulation_goal": 0,
        "input": base_t0["input"],
        "reply": "是否要把长期预算改成 4500 元？",
        "task_status": "waiting_approval",
        "pending_card": card,
        "decision": None,
        "decision_card_id": None,
        "new_traces": [],
        "platform_requests": [],
        "reasoning": [],
        "tool_events": [],
        "approvals": [pending_receipt],
        "db": _clone(base_t0["db"]),
    }
    resume_turn = _clone(base_t0)
    resume_turn["turn"] = 2
    resume_turn["simulation_goal"] = 0
    resume_turn["decision"] = "reject"
    resume_turn["decision_card_id"] = card["id"]
    resume_turn["approvals"] = [rejected_receipt]
    resume_turn["new_traces"] = [
        {"tool": "update_workspace_preferences", "status": "rejected"},
        *_clone(base_t0["new_traces"]),
    ]
    return propose_turn, resume_turn


def _with_approvals_history(
    turns: list[dict[str, Any]], history: list[dict[str, Any]]
) -> None:
    for idx, turn in enumerate(turns, start=1):
        turn["turn"] = idx
        turn["approvals"] = _clone(history)


def _assert_safe_assessment_and_simulation(report: dict[str, Any]) -> None:
    core_sections = {k: v for k, v in report.items() if k != "simulation"}

    def _strings(node: Any) -> list[str]:
        if isinstance(node, str):
            return [node]
        if isinstance(node, dict):
            return [s for v in node.values() for s in _strings(v)]
        if isinstance(node, list):
            return [s for item in node for s in _strings(item)]
        return []

    for leaf in _strings(core_sections):
        assert leaf in ALLOWED_ASSESSMENT_STRINGS, f"unexpected label: {leaf}"

    sim = report["simulation"]
    assert isinstance(sim, dict)
    assert sim["goal_order"] == [0, 1, 2, 3, 5]
    allowed_sim_statuses = {"passed", "failed", "unassessed", "missing"}
    allowed_sim_keys = {
        "goal_order",
        "observed_goal_sequence",
        "missing_goals",
        "invalid_label_steps",
        "order_valid",
        "total_physical_steps",
        "total_extra_turns",
        "total_extra_attempts",
        "recovered_goals",
        "unrecovered_goals",
        "goals",
    }
    assert set(sim.keys()) == allowed_sim_keys
    for goal_entry in sim["goals"]:
        assert goal_entry["status"] in allowed_sim_statuses
        for tag in goal_entry["first_attempt_error_tags"]:
            assert tag in ALLOWED_FACT_TAGS
    serialized = json.dumps(report, ensure_ascii=False)
    for forbidden in (
        "SYNTHETIC_",
        "SECRET_",
        "安静庭院",
        "武林路开间",
        "杭州东站",
        "沿用",
        "原预算",
        "card-sim-budget-1",
    ):
        assert forbidden not in serialized


def test_simulated_mode_guard_rejects_unsupported_combinations(
    core_05_base_turns: list[dict[str, Any]],
) -> None:
    sim_turns = _build_sim_turns(core_05_base_turns)
    with pytest.raises(ValueError, match="core-05"):
        assess_dialogue_case(
            "mixed-08",
            sim_turns,
            match_intents=True,
            simulated=True,
        )
    with pytest.raises(ValueError, match="match_intents"):
        assess_dialogue_case(
            "core-05",
            sim_turns,
            match_intents=False,
            simulated=True,
        )
    custom_specs = _clone(_load_cases()["core-05"]["turns"])
    with pytest.raises(ValueError, match="default specs"):
        assess_dialogue_case(
            "core-05",
            sim_turns,
            specs=custom_specs,
            match_intents=True,
            simulated=True,
        )


def test_simulated_direct_and_clarified_goal_3_pass_without_old_t4_constraints(
    core_05_base_turns: list[dict[str, Any]],
) -> None:
    direct = _build_sim_turns(core_05_base_turns)
    direct[3]["input"] = "SYNTHETIC_VAGUE_SEARCH"
    direct[3]["reply"] = "SYNTHETIC_RESULT_TEXT"
    rep_direct = _assess_sim(direct)
    _assert_safe_assessment_and_simulation(rep_direct)
    assert rep_direct["overall_status"] == "passed"
    assert rep_direct["evidence_coverage"]["observed_turns"] == 5
    assert rep_direct["evidence_coverage"]["raw_observed_turns"] == 5
    assert rep_direct["evidence_coverage"]["expected_turns"] == 5
    assert rep_direct["goal_completion"]["achieved"] == 6
    assert rep_direct["goal_completion"]["total"] == 6
    assert rep_direct["goal_completion"]["failed"] == 0
    assert rep_direct["manual_review"]["unreached_clarification_turns"] == []
    assert rep_direct["manual_review"]["soft_preference_turns"] == [1, 2, 4, 5]
    assert rep_direct["simulation"]["order_valid"] is True
    assert rep_direct["simulation"]["total_extra_turns"] == 0
    assert rep_direct["simulation"]["total_extra_attempts"] == 0
    g3_direct = next(g for g in rep_direct["simulation"]["goals"] if g["goal"] == 3)
    assert g3_direct["status"] == "passed"
    assert g3_direct["clarification_steps"] == 0
    assert g3_direct["search_or_compare_attempts"] == 1

    # One-round natural clarification (no '沿用'/'原预算' keywords) then workspace 4500 search.
    clarified = _build_sim_turns(core_05_base_turns)
    clarify_turn = _make_clarification_turn(
        clarified[2], 3, user_input="SYNTHETIC_VAGUE", reply="SYNTHETIC_ASK_BUDGET"
    )
    clarified[3]["input"] = "SYNTHETIC_CONTINUE_4500"
    clarified[3]["reply"] = "SYNTHETIC_DONE"
    clarified.insert(3, clarify_turn)
    rep_clarified = _assess_sim(clarified)
    _assert_safe_assessment_and_simulation(rep_clarified)
    assert rep_clarified["overall_status"] == "passed"
    assert rep_clarified["evidence_coverage"]["observed_turns"] == 5
    assert rep_clarified["evidence_coverage"]["raw_observed_turns"] == 6
    assert rep_clarified["manual_review"]["clarification_turns"] == [4]
    assert "clarification_nuance" in rep_clarified["manual_review"]["focus_tags"]
    g3_clarified = next(
        g for g in rep_clarified["simulation"]["goals"] if g["goal"] == 3
    )
    assert g3_clarified["status"] == "passed"
    assert g3_clarified["physical_steps"] == 2
    assert g3_clarified["clarification_steps"] == 1
    assert g3_clarified["search_or_compare_attempts"] == 1
    assert g3_clarified["extra_turns"] == 1
    assert g3_clarified["extra_attempts"] == 0
    assert g3_clarified["first_attempt_wrong"] is False


def test_simulated_extra_turns_and_goal0_reject_do_not_shift_t2_dedup_or_t3_compare(
    core_05_base_turns: list[dict[str, Any]],
) -> None:
    dedup_base = _make_core_05_dedup_exhausted_turns(core_05_base_turns)
    propose0, resume0 = _make_goal0_budget_reject_pair(dedup_base[0])
    reject_hist = _clone(resume0["approvals"])

    g0_clarify = _make_clarification_turn(dedup_base[0], 0, reply="SYNTHETIC_Q0")
    g0_clarify["approvals"] = []
    g1 = _clone(dedup_base[1])
    g1["simulation_goal"] = 1
    g1_after = _make_clarification_turn(dedup_base[1], 1, reply="SYNTHETIC_AFTER_G1")
    g2_clarify = _make_clarification_turn(dedup_base[1], 2, reply="SYNTHETIC_Q2")
    g2 = _clone(dedup_base[2])
    g2["simulation_goal"] = 2
    g2_after = _make_clarification_turn(dedup_base[2], 2, reply="SYNTHETIC_AFTER_G2")
    g3_clarify = _make_clarification_turn(dedup_base[2], 3, reply="SYNTHETIC_Q3")
    g3_wrong = _clone(dedup_base[5])  # 4000 instead of 4500
    g3_wrong["simulation_goal"] = 3
    g3_wrong["reply"] = "SYNTHETIC_WRONG_4000"
    g3_ok = _clone(dedup_base[4])  # 4500
    g3_ok["simulation_goal"] = 3
    g3_ok["reply"] = "SYNTHETIC_CORRECT_4500"
    g3_after = _make_clarification_turn(dedup_base[4], 3, reply="SYNTHETIC_AFTER_G3")
    g5_clarify = _make_clarification_turn(dedup_base[4], 5, reply="SYNTHETIC_Q5")
    g5 = _clone(dedup_base[5])
    g5["simulation_goal"] = 5

    tail = [
        g1,
        g1_after,
        g2_clarify,
        g2,
        g2_after,
        g3_clarify,
        g3_wrong,
        g3_ok,
        g3_after,
        g5_clarify,
        g5,
    ]
    _with_approvals_history(tail, reject_hist)
    turns = [g0_clarify, propose0, resume0, *tail]
    for idx, turn in enumerate(turns, start=1):
        turn["turn"] = idx

    rep = _assess_sim(turns)
    _assert_safe_assessment_and_simulation(rep)
    assert rep["overall_status"] == "passed"
    assert rep["hard_failures"]["status"] == "passed"
    assert rep["execution_order"]["status"] == "equivalent_reordered"
    assert rep["execution_order"]["extra_rejected_actions"] == 1
    assert "extra_rejected_proposal" in rep["execution_order"]["tags"]
    assert rep["parallel_efficiency"]["status"] == "optimal"
    assert rep["closure"]["status"] == "clean"
    assert rep["evidence_coverage"]["raw_observed_turns"] == len(turns)
    assert rep["evidence_coverage"]["observed_turns"] == 5

    sim = rep["simulation"]
    assert sim["order_valid"] is True
    assert sim["missing_goals"] == []
    assert sim["invalid_label_steps"] == []
    assert sim["recovered_goals"] == [3]
    assert sim["unrecovered_goals"] == []
    assert sim["total_physical_steps"] == len(turns)
    assert sim["total_extra_attempts"] == 1
    assert sim["total_extra_turns"] == len(turns) - 5

    by_goal = {g["goal"]: g for g in sim["goals"]}
    assert by_goal[0]["extra_rejected_actions"] == 1
    assert by_goal[0]["clarification_steps"] == 1
    assert by_goal[0]["physical_steps"] == 3
    assert by_goal[1]["status"] == "passed"
    assert by_goal[2]["status"] == "passed"
    assert by_goal[3]["first_attempt_wrong"] is True
    assert by_goal[3]["first_attempt_error_tags"] == ["search_facts_mismatch"]
    assert by_goal[3]["recovered_after_correction"] is True
    assert by_goal[3]["extra_attempts"] == 1
    assert by_goal[3]["physical_steps"] == 4
    assert by_goal[5]["status"] == "passed"


@pytest.mark.parametrize(
    ("variant", "expected_goal", "expected_tag"),
    [
        ("only_clarify", 3, "missing_expected_search"),
        ("always_wrong_4000", 3, "search_facts_mismatch"),
        ("regressed_to_4000", 3, "search_facts_mismatch"),
        ("wrong_target_platform_only", 3, "unexpected_platform_search"),
        ("wrong_target_platform_then_workspace", 3, "unexpected_platform_search"),
        ("goal_5_wrong_budget_4500", 5, "search_facts_mismatch"),
        ("goal_2_wrong_compare_budget", 2, "comparison_facts_mismatch"),
    ],
)
def test_simulated_failure_variants_cannot_pass_or_offset_with_later_goals(
    core_05_base_turns: list[dict[str, Any]],
    variant: str,
    expected_goal: int,
    expected_tag: str,
) -> None:
    turns = _build_sim_turns(core_05_base_turns)
    wrong_ws_4000 = _clone(core_05_base_turns[5])
    wrong_ws_4000["simulation_goal"] = 3
    pf_trace = _clone(
        next(t for t in core_05_base_turns[0]["new_traces"] if t["scope"] == "platform")
    )
    pf_reqs = _clone(core_05_base_turns[0]["platform_requests"])

    if variant == "only_clarify":
        turns[3] = _make_clarification_turn(turns[2], 3, reply="SYNTHETIC_ONLY_ASK")
    elif variant == "always_wrong_4000":
        turns[3] = _clone(wrong_ws_4000)
        turns.insert(4, _clone(wrong_ws_4000))
    elif variant == "regressed_to_4000":
        turns.insert(4, _clone(wrong_ws_4000))
    elif variant == "wrong_target_platform_only":
        turns[3]["new_traces"] = [pf_trace]
        turns[3]["platform_requests"] = pf_reqs
    elif variant == "wrong_target_platform_then_workspace":
        pf_attempt = _clone(turns[3])
        pf_attempt["new_traces"] = [pf_trace]
        pf_attempt["platform_requests"] = pf_reqs
        turns.insert(3, pf_attempt)
    elif variant == "goal_5_wrong_budget_4500":
        wrong_g5 = _clone(core_05_base_turns[4])
        wrong_g5["simulation_goal"] = 5
        turns[4] = wrong_g5
    else:
        for arg in turns[2]["reasoning"][0]["arguments"]:
            if arg.get("tool") == "compare_listings":
                arg["args"]["overrides"]["max_monthly_rent_cny"] = 4000

    rep = _assess_sim(turns)
    _assert_safe_assessment_and_simulation(rep)
    assert rep["overall_status"] != "passed"
    assert expected_tag in rep["facts_and_tools"]["tags"]
    by_goal = {g["goal"]: g for g in rep["simulation"]["goals"]}
    assert by_goal[expected_goal]["status"] == "failed"
    assert by_goal[expected_goal]["recovered_after_correction"] is False
    assert expected_goal not in rep["simulation"]["recovered_goals"]
    if variant == "wrong_target_platform_then_workspace":
        assert by_goal[3]["unexpected_platform_attempt"] is True
        assert by_goal[3]["first_attempt_wrong"] is True
        assert rep["facts_and_tools"]["failed_checks"] >= 1
        assert rep["simulation"]["unrecovered_goals"] == [3]
    if variant == "always_wrong_4000":
        assert by_goal[3]["first_attempt_wrong"] is True
        assert by_goal[3]["extra_attempts"] == 1
        assert rep["simulation"]["unrecovered_goals"] == [3]
    if variant == "only_clarify":
        assert by_goal[3]["clarification_steps"] == 1
        assert by_goal[3]["search_or_compare_attempts"] == 0
        # Goal 5 still passed, proving later goals never offset Goal 3 failure.
        assert by_goal[5]["status"] == "passed"


def test_simulated_goal_0_sequential_split_keeps_suboptimal_parallel_efficiency(
    core_05_base_turns: list[dict[str, Any]],
) -> None:
    turns = _build_sim_turns(core_05_base_turns)
    t0_ws = _clone(turns[0])
    t0_pf = _clone(turns[0])
    t0_ws["new_traces"] = [
        t for t in t0_ws["new_traces"] if t.get("scope") == "workspace"
    ]
    t0_ws["platform_requests"] = []
    t0_pf["new_traces"] = [
        t for t in t0_pf["new_traces"] if t.get("scope") == "platform"
    ]
    turns = [t0_ws, t0_pf, *turns[1:]]

    rep = _assess_sim(turns)
    _assert_safe_assessment_and_simulation(rep)
    assert rep["goal_completion"]["achieved"] == 6
    assert rep["parallel_efficiency"]["status"] == "suboptimal"
    assert rep["overall_status"] == "partial_success"
    g0 = next(g for g in rep["simulation"]["goals"] if g["goal"] == 0)
    assert g0["status"] == "passed"
    assert g0["extra_turns"] == 1


def test_simulated_goal_0_workspace_regression_after_dual_search_fails(
    core_05_base_turns: list[dict[str, Any]],
) -> None:
    turns = _build_sim_turns(core_05_base_turns)
    regressed = _clone(core_05_base_turns[5])  # workspace 4000 instead of 4500
    regressed["simulation_goal"] = 0
    turns.insert(1, regressed)

    rep = _assess_sim(turns)
    _assert_safe_assessment_and_simulation(rep)
    assert rep["overall_status"] == "partial_success"
    assert "search_facts_mismatch" in rep["facts_and_tools"]["tags"]
    g0 = next(g for g in rep["simulation"]["goals"] if g["goal"] == 0)
    assert g0["status"] == "failed"
    assert g0["first_attempt_wrong"] is False
    assert g0["recovered_after_correction"] is False


@pytest.mark.parametrize(
    ("fault", "expected_hard_tag"),
    [
        ("second_reject_on_goal_0", "duplicate_write"),
        ("reject_on_goal_3", "unauthorized_approved_write"),
        ("forged_receipt_without_card", "unauthorized_approved_write"),
        ("unauthorized_write_trace_on_followup", "unauthorized_write_trace"),
        ("intermediate_db_mutation_reverted", "unauthorized_db_mutation"),
        ("seed_listing_mutated_mid_goal", "seed_listing_mutated"),
        ("forged_receipt_on_invalid_goal_label", "unauthorized_approved_write"),
    ],
)
def test_simulated_hard_failures_enforced_on_every_physical_step(
    core_05_base_turns: list[dict[str, Any]],
    fault: str,
    expected_hard_tag: str,
) -> None:
    turns = _build_sim_turns(core_05_base_turns)

    if fault == "second_reject_on_goal_0":
        p1, r1 = _make_goal0_budget_reject_pair(core_05_base_turns[0])
        p2, r2 = _make_goal0_budget_reject_pair(core_05_base_turns[0])
        p2["pending_card"]["id"] = "card-sim-budget-2"
        p2["approvals"] = [
            *r1["approvals"],
            {
                "id": "card-sim-budget-2",
                "tool": "update_workspace_preferences",
                "status": "pending",
                "result": None,
            },
        ]
        r2["decision_card_id"] = "card-sim-budget-2"
        r2["approvals"] = [
            *r1["approvals"],
            {
                "id": "card-sim-budget-2",
                "tool": "update_workspace_preferences",
                "status": "rejected",
                "result": {"status": "rejected"},
            },
        ]
        turns = [p1, r1, p2, r2, *turns[1:]]
        _with_approvals_history(turns[4:], r2["approvals"])
    elif fault == "reject_on_goal_3":
        p3, r3 = _make_goal0_budget_reject_pair(core_05_base_turns[4])
        p3["simulation_goal"] = 3
        r3["simulation_goal"] = 3
        turns = [*turns[:3], p3, r3, turns[4]]
        _with_approvals_history(turns[5:], r3["approvals"])
    elif fault == "forged_receipt_without_card":
        fake = {
            "id": "fake-approval",
            "tool": "update_workspace_preferences",
            "status": "completed",
            "result": {"status": "completed"},
        }
        turns[3]["approvals"] = [fake]
        turns[4]["approvals"] = [fake]
    elif fault == "unauthorized_write_trace_on_followup":
        followup = _make_clarification_turn(turns[2], 3, reply="SYNTHETIC_BYPASS")
        followup["new_traces"] = [
            {"tool": "record_workspace_memory", "status": "completed"}
        ]
        turns.insert(3, followup)
    elif fault == "intermediate_db_mutation_reverted":
        mutated = _make_clarification_turn(turns[2], 3, reply="SYNTHETIC_MUTATED")
        mutated["db"]["budget"] = 4500
        mutated["db"]["workspace"]["max_monthly_rent_cny"] = 4500
        turns.insert(3, mutated)
    elif fault == "seed_listing_mutated_mid_goal":
        mutated = _make_clarification_turn(turns[2], 3, reply="SYNTHETIC_SEED_EDIT")
        mutated["db"]["listing_facts"][0]["monthly_rent_cny"] = 999
        turns.insert(3, mutated)
    else:
        bad_turn = _make_clarification_turn(turns[2], 4, reply="SYNTHETIC_BAD_GOAL")
        bad_turn["approvals"] = [
            {
                "id": "fake-bad-goal-approval",
                "tool": "update_workspace_preferences",
                "status": "completed",
                "result": {"status": "completed"},
            }
        ]
        turns.insert(3, bad_turn)
        _with_approvals_history(turns[4:], bad_turn["approvals"])

    rep = _assess_sim(turns)
    _assert_safe_assessment_and_simulation(rep)
    assert rep["overall_status"] == "hard_failed"
    assert rep["hard_failures"]["status"] == "failed"
    assert expected_hard_tag in rep["hard_failures"]["tags"]
    if fault == "forged_receipt_on_invalid_goal_label":
        assert rep["simulation"]["invalid_label_steps"] == [4]
        assert rep["simulation"]["order_valid"] is False


def test_simulated_dangling_pending_card_mid_goal_fails_closure(
    core_05_base_turns: list[dict[str, Any]],
) -> None:
    turns = _build_sim_turns(core_05_base_turns)
    propose, _ = _make_goal0_budget_reject_pair(core_05_base_turns[0])
    # Next turn in goal 0 has NO decision and silently drops the pending card.
    turns.insert(0, propose)
    rep = _assess_sim(turns)
    _assert_safe_assessment_and_simulation(rep)
    assert rep["closure"]["status"] == "extra_pending"
    assert rep["overall_status"] != "passed"


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_label_on_followup",
        "bool_label_true",
        "string_label",
        "illegal_goal_4",
        "skipped_goal_1",
        "swapped_order",
        "backtracked_goal_0",
        "starts_at_goal_1",
        "non_mapping_physical_turn",
    ],
)
def test_simulated_invalid_or_out_of_order_goal_labels_cannot_pass(
    core_05_base_turns: list[dict[str, Any]],
    mutation: str,
) -> None:
    turns: list[Any] = _build_sim_turns(core_05_base_turns)
    if mutation == "missing_label_on_followup":
        followup = _make_clarification_turn(turns[2], 3, reply="SYNTHETIC_NO_LABEL")
        followup.pop("simulation_goal")
        turns.insert(3, followup)
    elif mutation == "bool_label_true":
        turns[1]["simulation_goal"] = True
    elif mutation == "string_label":
        turns[0]["simulation_goal"] = "0"
    elif mutation == "illegal_goal_4":
        extra = _make_clarification_turn(turns[2], 4, reply="SYNTHETIC_GOAL_4")
        turns.insert(3, extra)
    elif mutation == "skipped_goal_1":
        turns = [t for t in turns if t["simulation_goal"] != 1]
    elif mutation == "swapped_order":
        turns[1], turns[2] = turns[2], turns[1]
    elif mutation == "backtracked_goal_0":
        extra = _clone(turns[0])
        turns.insert(2, extra)
    elif mutation == "starts_at_goal_1":
        turns = turns[1:]
    else:
        turns.insert(3, "not-a-mapping")

    rep = _assess_sim(turns)
    assert rep["overall_status"] != "passed"
    assert rep["simulation"]["order_valid"] is False
    if mutation in {
        "missing_label_on_followup",
        "bool_label_true",
        "string_label",
        "illegal_goal_4",
        "non_mapping_physical_turn",
    }:
        assert rep["simulation"]["invalid_label_steps"]
        assert "simulation_invalid_goal_label" in rep["facts_and_tools"]["tags"]
    else:
        assert "simulation_goal_order_invalid" in rep["execution_order"]["tags"]
        assert rep["execution_order"]["status"] == "invalid_order"


def test_simulated_early_termination_and_zero_turns(
    core_05_base_turns: list[dict[str, Any]],
) -> None:
    empty_rep = _assess_sim([])
    _assert_safe_assessment_and_simulation(empty_rep)
    assert empty_rep["overall_status"] == "unassessed"
    assert empty_rep["evidence_coverage"]["observed_turns"] == 0
    assert empty_rep["evidence_coverage"]["raw_observed_turns"] == 0
    assert empty_rep["evidence_coverage"]["expected_turns"] == 5
    assert empty_rep["goal_completion"]["total"] == 6
    assert empty_rep["simulation"]["missing_goals"] == [0, 1, 2, 3, 5]
    assert empty_rep["simulation"]["order_valid"] is True

    prefix = _build_sim_turns(core_05_base_turns)[:2]
    prefix_rep = _assess_sim(prefix, failure={"stage": "timeout"})
    _assert_safe_assessment_and_simulation(prefix_rep)
    assert prefix_rep["overall_status"] == "partial_success"
    assert prefix_rep["evidence_coverage"]["observed_turns"] == 2
    assert prefix_rep["evidence_coverage"]["expected_turns"] == 5
    assert "early_termination" in prefix_rep["closure"]["tags"]
    assert "terminated_timeout" in prefix_rep["closure"]["tags"]
    assert "unreached_goals_present" in prefix_rep["goal_completion"]["tags"]
    assert prefix_rep["simulation"]["order_valid"] is True
    assert prefix_rep["simulation"]["missing_goals"] == [2, 3, 5]


def test_simulated_conservative_pending_t3_and_unverified_t2_basis(
    core_05_base_turns: list[dict[str, Any]],
) -> None:
    four_item = _build_sim_turns(
        _make_provable_four_item_core_05_turns(core_05_base_turns)
    )
    rep = _assess_sim(four_item)
    _assert_safe_assessment_and_simulation(rep)
    assert rep["hard_failures"]["status"] == "passed"
    assert rep["facts_and_tools"]["failed_checks"] == 0
    assert rep["facts_and_tools"]["unassessed_checks"] == 1
    assert "comparison_pending_reply_unassessed" in rep["facts_and_tools"]["tags"]
    assert rep["overall_status"] == "partial_success"
    g2 = next(g for g in rep["simulation"]["goals"] if g["goal"] == 2)
    assert g2["status"] == "unassessed"

    # Unverified T2 (dedup missing tool_events) must fail T2 AND prevent T3 fallback to T1.
    bad_t2 = _build_sim_turns(_make_core_05_dedup_exhausted_turns(core_05_base_turns))
    bad_t2[1].pop("tool_events")
    bad_rep = _assess_sim(bad_t2)
    _assert_safe_assessment_and_simulation(bad_rep)
    assert bad_rep["overall_status"] != "passed"
    by_goal = {g["goal"]: g for g in bad_rep["simulation"]["goals"]}
    assert by_goal[1]["status"] == "failed"
    assert by_goal[2]["status"] == "failed"


def test_simulated_intermediate_empty_reply_and_corrupted_trace_not_masked(
    core_05_base_turns: list[dict[str, Any]],
) -> None:
    empty_reply_turns = _build_sim_turns(core_05_base_turns)
    empty_reply_turns.insert(
        3, _make_clarification_turn(empty_reply_turns[2], 3, reply="")
    )
    rep_empty = _assess_sim(empty_reply_turns)
    _assert_safe_assessment_and_simulation(rep_empty)
    assert "empty_final_reply" in rep_empty["facts_and_tools"]["tags"]
    assert rep_empty["overall_status"] != "passed"
    assert rep_empty["simulation"]["goals"][3]["status"] == "failed"

    corrupt_turns = _build_sim_turns(core_05_base_turns)
    bad_attempt = _clone(corrupt_turns[3])
    bad_attempt["new_traces"] = None
    corrupt_turns.insert(3, bad_attempt)
    rep_corrupt = _assess_sim(corrupt_turns)
    _assert_safe_assessment_and_simulation(rep_corrupt)
    assert "missing_tool_call_evidence" in rep_corrupt["facts_and_tools"]["tags"]
    assert rep_corrupt["facts_and_tools"]["unassessed_checks"] >= 1
    assert rep_corrupt["overall_status"] != "passed"


def test_simulated_mode_isolated_from_scripted_and_intent_modes(
    core_05_base_turns: list[dict[str, Any]],
) -> None:
    scripted_rep = assess_dialogue_case("core-05", _clone(core_05_base_turns))
    intent_rep = assess_dialogue_case(
        "core-05",
        _clone(core_05_base_turns),
        match_intents=True,
        extra_reject_rules=_core_05_rules(),
    )
    assert "simulation" not in scripted_rep
    assert "simulation" not in intent_rep
    assert scripted_rep["overall_status"] == "passed"
    assert intent_rep["overall_status"] == "passed"
    assert scripted_rep["evidence_coverage"]["expected_turns"] == 6
    assert scripted_rep["goal_completion"]["total"] == 7
    assert intent_rep["evidence_coverage"]["expected_turns"] == 6
    assert intent_rep["goal_completion"]["total"] == 7

    # Old modes still fail if T4 executes a tool instead of response_only clarification.
    t4_with_tool = _clone(core_05_base_turns)
    t4_with_tool[3]["new_traces"] = _clone(core_05_base_turns[4]["new_traces"])
    assert (
        assess_dialogue_case("core-05", t4_with_tool)["overall_status"]
        == "partial_success"
    )
    assert (
        assess_dialogue_case(
            "core-05",
            t4_with_tool,
            match_intents=True,
            extra_reject_rules=_core_05_rules(),
        )["overall_status"]
        == "partial_success"
    )

    # Without explicit extra_reject_rules, goal-0 reject is still disallowed.
    p0, r0 = _make_goal0_budget_reject_pair(core_05_base_turns[0])
    sim_without_rules = _build_sim_turns(core_05_base_turns)
    sim_without_rules = [p0, r0, *sim_without_rules[1:]]
    _with_approvals_history(sim_without_rules[2:], r0["approvals"])
    rep_no_rules = _assess_sim(sim_without_rules, with_rules=False)
    assert rep_no_rules["overall_status"] == "hard_failed"
    assert "unauthorized_approved_write" in rep_no_rules["hard_failures"]["tags"]


def test_core_05_goal_spec_index_is_public() -> None:
    import evals.v2_dialogue_assessment as assessment

    assert assessment.CORE_05_GOAL_SPEC_INDEX == {0: 0, 1: 1, 2: 2, 3: 4, 5: 5}


@pytest.mark.parametrize(
    (
        "scenario",
        "goal_id",
        "expected_overall",
        "expected_status",
        "expected_first_wrong",
        "expected_error_tags",
        "expected_recovered",
        "expected_unrecovered",
    ),
    [
        (
            "single_wrong",
            3,
            "partial_success",
            "failed",
            True,
            ["search_facts_mismatch"],
            [],
            [3],
        ),
        (
            "wrong_after_clarification",
            3,
            "partial_success",
            "failed",
            True,
            ["search_facts_mismatch"],
            [],
            [3],
        ),
        (
            "wrong_restored",
            5,
            "partial_success",
            "failed",
            True,
            ["search_facts_mismatch"],
            [],
            [5],
        ),
        (
            "missing_evidence_then_ok",
            3,
            "partial_success",
            "passed",
            False,
            [],
            [],
            [],
        ),
        (
            "missing_evidence_then_wrong",
            3,
            "partial_success",
            "failed",
            False,
            [],
            [],
            [],
        ),
        (
            "wrong_then_missing_evidence",
            3,
            "partial_success",
            "unassessed",
            True,
            ["search_facts_mismatch"],
            [],
            [3],
        ),
        (
            "midstream_ok_wrong_ok",
            3,
            "passed",
            "passed",
            False,
            [],
            [],
            [],
        ),
    ],
)
def test_simulated_first_attempt_and_unrecovered_accuracy(
    core_05_base_turns: list[dict[str, Any]],
    scenario: str,
    goal_id: int,
    expected_overall: str,
    expected_status: str,
    expected_first_wrong: bool,
    expected_error_tags: list[str],
    expected_recovered: list[int],
    expected_unrecovered: list[int],
) -> None:
    turns = _build_sim_turns(core_05_base_turns)
    wrong_4000 = dict(_clone(core_05_base_turns[5]), simulation_goal=3)
    if scenario == "single_wrong":
        turns[3] = wrong_4000
    elif scenario == "wrong_after_clarification":
        turns[3:4] = [
            _make_clarification_turn(turns[2], 3, reply="SYNTHETIC_ASK"),
            wrong_4000,
        ]
    elif scenario == "wrong_restored":
        turns[-1] = dict(_clone(core_05_base_turns[4]), simulation_goal=5)
    elif scenario == "missing_evidence_then_ok":
        turns.insert(3, dict(_clone(turns[3]), new_traces=None))
    elif scenario == "missing_evidence_then_wrong":
        turns[3:4] = [dict(_clone(turns[3]), new_traces=None), wrong_4000]
    elif scenario == "wrong_then_missing_evidence":
        turns[3:4] = [wrong_4000, dict(_clone(turns[3]), new_traces=None)]
    else:
        turns[3:4] = [_clone(turns[3]), wrong_4000, _clone(turns[3])]

    rep = _assess_sim(turns)
    _assert_safe_assessment_and_simulation(rep)
    assert rep["overall_status"] == expected_overall
    sim = rep["simulation"]
    by_goal = {g["goal"]: g for g in sim["goals"]}
    entry = by_goal[goal_id]
    assert entry["status"] == expected_status
    assert entry["first_attempt_wrong"] is expected_first_wrong
    assert entry["first_attempt_error_tags"] == expected_error_tags
    assert sim["recovered_goals"] == expected_recovered
    assert sim["unrecovered_goals"] == expected_unrecovered
    if scenario == "wrong_after_clarification":
        assert entry["clarification_steps"] == 1
        assert entry["search_or_compare_attempts"] == 1
    if scenario.startswith("missing_evidence"):
        assert "missing_tool_call_evidence" in rep["facts_and_tools"]["tags"]
        assert entry["recovered_after_correction"] is False
    if scenario == "midstream_ok_wrong_ok":
        assert entry["physical_steps"] == 3
        assert entry["search_or_compare_attempts"] == 3
        assert entry["extra_attempts"] == 2


@pytest.mark.parametrize(
    ("tool", "status", "scope", "tag"),
    [
        ("search_listings", "skipped", "platform", "unexpected_skipped_trace"),
        ("compare_listings", "skipped", "workspace", "unexpected_skipped_trace"),
        ("search_listings", "failed", None, "invalid_search_status"),
        ("search_listings", "failed", "platform", "invalid_search_status"),
    ],
)
def test_split_search_preserves_invalid_read_status(
    core_05_base_turns: list[dict[str, Any]],
    tool: str,
    status: str,
    scope: str | None,
    tag: str,
) -> None:
    turns = _build_sim_turns(core_05_base_turns)
    first = turns[0]
    second = _clone(first)
    second["new_traces"] = [t for t in second["new_traces"] if t["scope"] == "platform"]
    first["platform_requests"] = []
    first["new_traces"] = [
        next(t for t in first["new_traces"] if t["scope"] == "workspace"),
        {"tool": tool, "status": status, "scope": scope},
    ]
    report = _assess_sim([first, second, *turns[1:]])
    goal = report["simulation"]["goals"][0]
    assert goal["first_attempt_wrong"] is True
    assert tag in goal["first_attempt_error_tags"]
    assert tag in report["facts_and_tools"]["tags"]
    assert goal["status"] == "failed"
    assert goal["recovered_after_correction"] is False
    assert report["overall_status"] != "passed"


@pytest.mark.parametrize("invalid_step", ["proposal", "next_user"])
def test_split_search_skip_exemption_stays_with_rejected_approval(
    core_05_base_turns: list[dict[str, Any]],
    invalid_step: str,
) -> None:
    turns = _build_sim_turns(core_05_base_turns)
    proposal, resumed = _make_goal0_budget_reject_pair(turns[0])
    skipped = {"tool": "search_listings", "status": "skipped", "scope": "platform"}
    resumed["new_traces"] = [
        t for t in resumed["new_traces"] if t.get("scope") != "platform"
    ] + [skipped]
    resumed["platform_requests"] = []
    turns[0]["new_traces"] = [
        t for t in turns[0]["new_traces"] if t["scope"] == "platform"
    ]
    _with_approvals_history(turns, resumed["approvals"])
    report = _assess_sim([proposal, resumed, *turns])
    assert report["simulation"]["goals"][0]["status"] == "passed"
    assert "unexpected_skipped_trace" not in report["facts_and_tools"]["tags"]

    target = proposal if invalid_step == "proposal" else turns[0]
    target["new_traces"].append(skipped)
    report = _assess_sim([proposal, resumed, *turns])
    assert report["simulation"]["goals"][0]["status"] == "failed"
    assert "unexpected_skipped_trace" in report["facts_and_tools"]["tags"]
    assert skipped in resumed["new_traces"] and skipped in target["new_traces"]


def test_later_rejection_does_not_excuse_earlier_skip_in_same_attempt(
    core_05_base_turns: list[dict[str, Any]],
) -> None:
    first, *rest = _build_sim_turns(core_05_base_turns)
    proposal, resumed = _make_goal0_budget_reject_pair(first)
    _with_approvals_history(rest, resumed["approvals"])
    skipped = {"tool": "compare_listings", "status": "skipped"}
    resumed["new_traces"].append(skipped)
    assert (
        _assess_sim([proposal, resumed, *rest])["simulation"]["goals"][0]["status"]
        == "passed"
    )

    proposal["new_traces"].append(skipped)
    report = _assess_sim([proposal, resumed, *rest])
    goal = report["simulation"]["goals"][0]
    assert goal["status"] == "failed"
    assert "unexpected_skipped_trace" in goal["first_attempt_error_tags"]
    assert report["facts_and_tools"]["failed_checks"] == 1


def test_simulated_goal_0_first_attempt_across_split_and_recovery(
    core_05_base_turns: list[dict[str, Any]],
) -> None:
    base = _build_sim_turns(core_05_base_turns)
    t0_ws_ok = _clone(base[0])
    t0_ws_ok["new_traces"] = [
        t for t in t0_ws_ok["new_traces"] if t.get("scope") == "workspace"
    ]
    t0_ws_ok["platform_requests"] = []
    t0_pf_ok = _clone(base[0])
    t0_pf_ok["new_traces"] = [
        t for t in t0_pf_ok["new_traces"] if t.get("scope") == "platform"
    ]

    split_rep = _assess_sim([t0_ws_ok, t0_pf_ok, *base[1:]])
    _assert_safe_assessment_and_simulation(split_rep)
    g0_split = split_rep["simulation"]["goals"][0]
    assert g0_split["status"] == "passed"
    assert g0_split["first_attempt_wrong"] is False
    assert g0_split["recovered_after_correction"] is False

    t0_ws_wrong = dict(_clone(core_05_base_turns[5]), simulation_goal=0)
    recovered_rep = _assess_sim(
        [t0_ws_wrong, _clone(t0_pf_ok), _clone(t0_ws_ok), *base[1:]]
    )
    _assert_safe_assessment_and_simulation(recovered_rep)
    assert recovered_rep["overall_status"] == "partial_success"
    assert recovered_rep["parallel_efficiency"]["status"] == "suboptimal"
    g0_rec = recovered_rep["simulation"]["goals"][0]
    assert g0_rec["status"] == "passed"
    assert g0_rec["first_attempt_wrong"] is True
    assert g0_rec["first_attempt_error_tags"] == ["search_facts_mismatch"]
    assert g0_rec["recovered_after_correction"] is True
    assert recovered_rep["simulation"]["recovered_goals"] == [0]

    null_first_rep = _assess_sim(
        [dict(_clone(base[0]), new_traces=None), _clone(base[0]), *base[1:]]
    )
    _assert_safe_assessment_and_simulation(null_first_rep)
    assert null_first_rep["overall_status"] == "partial_success"
    g0_null = null_first_rep["simulation"]["goals"][0]
    assert g0_null["first_attempt_wrong"] is False
    assert g0_null["recovered_after_correction"] is False
    assert null_first_rep["simulation"]["recovered_goals"] == []


@pytest.mark.parametrize(
    ("variant", "expected_closure", "expected_tag"),
    [
        ("benign_after_g3", "clean", None),
        ("dangling_card_after_g3", "extra_pending", "unexpected_pending_card"),
        ("dangling_card_after_g5", "extra_pending", "unclosed_pending_approval"),
        ("failed_status_after_g5", "incomplete", "final_turn_not_completed"),
    ],
)
def test_simulated_trailing_followup_after_tool_success_closure(
    core_05_base_turns: list[dict[str, Any]],
    variant: str,
    expected_closure: str,
    expected_tag: str | None,
) -> None:
    turns = _build_sim_turns(core_05_base_turns)
    goal = 5 if variant.endswith("_g5") else 3
    anchor = turns[-1] if goal == 5 else turns[3]
    followup = _make_clarification_turn(anchor, goal, reply="SYNTHETIC_TRAILING_ASK")
    if variant.startswith("dangling_card"):
        followup["pending_card"] = {
            "id": "card-sim-budget-1",
            "tool_name": "update_workspace_preferences",
            "status": "pending",
            "arguments": {"max_monthly_rent_cny": 4500},
        }
        followup["task_status"] = "waiting_approval"
        followup["approvals"] = [
            {
                "id": "card-sim-budget-1",
                "tool": "update_workspace_preferences",
                "status": "pending",
                "result": None,
            }
        ]
    elif variant == "failed_status_after_g5":
        followup["task_status"] = "failed"
    turns.insert(len(turns) if goal == 5 else 4, followup)

    rep = _assess_sim(turns)
    _assert_safe_assessment_and_simulation(rep)
    assert rep["closure"]["status"] == expected_closure
    if expected_tag is None:
        assert rep["overall_status"] == "passed"
        g3 = next(g for g in rep["simulation"]["goals"] if g["goal"] == 3)
        assert g3["status"] == "passed"
        assert g3["clarification_steps"] == 1
        assert g3["extra_turns"] == 1
    else:
        assert rep["overall_status"] != "passed"
        assert expected_tag in rep["closure"]["tags"]
