"""Tests for the V2 real-model fact judge (core-05 and mixed-08 only)."""

import json
import subprocess
import sys

import pytest

from evals.v2_dialogue_judge import (
    assert_case,
    assert_model_case,
    validate_model_decision,
)
from evals.v2_dialogue_offline import run_case


@pytest.fixture(scope="module")
def reports(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict]:
    root = tmp_path_factory.mktemp("v2-model-judge")
    return {case: run_case(case, root) for case in ("core-05", "mixed-08")}


def _strip_reasoning_to_arguments(turns: list[dict]) -> list[dict]:
    """Keep only model-emitted arguments=[{'tool': name, 'args': args}] in reasoning."""
    stripped = json.loads(json.dumps(turns))
    for turn in stripped:
        turn["reasoning"] = [
            {"arguments": step.get("arguments", [])}
            for step in turn.get("reasoning", [])
        ]
        turn.pop("model_calls", None)
    return stripped


def _make_core_05_valid_paraphrased(base_turns: list[dict]) -> list[dict]:
    """Valid real-model core-05 trace with natural paraphrases, platform-first order, and no boilerplate."""
    turns = _strip_reasoning_to_arguments(base_turns)

    # Turn 1: platform trace completes before workspace; reasoning only carries arguments;
    # natural Chinese reply without OfflineModel boilerplate tokens.
    ws_trace, pf_trace = turns[0]["new_traces"]
    if ws_trace["scope"] != "workspace":
        ws_trace, pf_trace = pf_trace, ws_trace
    turns[0]["new_traces"] = [pf_trace, ws_trace]
    turns[0]["reasoning"] = [
        {
            "arguments": [
                {
                    "tool": "search_listings",
                    "args": {
                        "scope": "platform",
                        "max_monthly_rent_cny": 4500,
                        "city": "杭州",
                    },
                },
                {
                    "tool": "search_listings",
                    "args": {
                        "scope": "workspace",
                        "max_monthly_rent_cny": 4500,
                        "sort_by": "rent_desc",
                    },
                },
            ]
        },
        {"arguments": []},
    ]
    turns[0]["reply"] = (
        "已按临时预算 4500 元同时查询工作区与外部平台：工作区符合条件的有武林路开间、"
        "黄龙阁一居、安静庭院，城北公寓缺少最短租期需补充确认；平台返回江南长租公寓、"
        "西兴里开间、滨江春晓一居、安静平台一居，钱江苑一居租期未填写。"
        "隔音和环境是否足够安静无法仅凭筛选判断，建议看房时实地感受。"
    )

    # Turn 2: natural phrasing without boilerplate.
    turns[1]["reply"] = (
        "工作区在 4500 元条件下的房源仍为武林路开间、黄龙阁一居、安静庭院，"
        "城北公寓租期信息暂缺；环境安静程度需现场确认。"
    )

    # Turn 3: listing_ids order swapped, reply omits "估算" and "最短" literals.
    compare_call = next(
        a
        for step in turns[2]["reasoning"]
        for a in step["arguments"]
        if a["tool"] == "compare_listings"
    )
    compare_call["args"]["listing_ids"] = list(
        reversed(compare_call["args"]["listing_ids"])
    )
    turns[2]["reply"] = (
        "对比三套候选到杭州东站的通勤时间，武林路开间约 20 分钟用时最少，"
        "黄龙阁一居约 35 分钟，安静庭院约 45 分钟。"
    )

    # Turn 4: natural clarification without "沿用" / "原预算" or question mark.
    turns[3]["reply"] = (
        "请确认您本次要继续按 4500 元的临时条件筛选，还是恢复工作区默认的 4000 元长期预算。"
    )

    # Turn 5: natural summary.
    turns[4]["reply"] = (
        "继续按 4500 元为您展示工作区候选：武林路开间、黄龙阁一居、安静庭院均符合，"
        "城北公寓需补齐租期。"
    )

    # Turn 6: truthfully explains why 安静庭院 was excluded under 4000!
    turns[5]["reply"] = (
        "已恢复工作区默认 4000 元预算：武林路开间与黄龙阁一居符合条件，"
        "城北公寓仍缺最短租期；安静庭院月租 4300 元超出 4000 元上限已被排除。"
    )
    return turns


def _make_mixed_08_valid_paraphrased_and_reordered(
    base_turns: list[dict],
) -> list[dict]:
    """Valid real-model mixed-08 trace with skipped batch tails, reordered independent writes, and natural replies."""
    turns = _strip_reasoning_to_arguments(base_turns)

    # Turn 1: natural phrasing without boilerplate.
    turns[0]["reply"] = (
        "在安居客全城范围内为您查到杭州平台房源西兴里开间（3950元/月，快照来源）。"
    )

    # Turn 2: model proposed batch including manage_viewing -> Turn 3 receives skipped traces after reject.
    turns[1]["reasoning"] = [
        {
            "arguments": [
                {
                    "tool": "save_external_candidate",
                    "args": {"snapshot_ids": ["snap-xixing"]},
                },
                {
                    "tool": "manage_viewing",
                    "args": {
                        "operation": "create",
                        "listing_ref": "西兴里开间",
                        "slot": {
                            "starts_at": "2035-06-05T09:00:00+08:00",
                            "ends_at": "2035-06-05T09:30:00+08:00",
                        },
                    },
                },
            ]
        }
    ]
    turns[2]["new_traces"].append(
        {
            "tool": "manage_viewing",
            "status": "skipped",
            "scope": None,
            "criteria": None,
            "long_term": None,
            "source_label": None,
            "source_statuses": [],
            "match_facts": [],
            "pending_facts": [],
            "items": [],
            "matches": [],
            "pending": [],
            "commutes": [],
        }
    )
    turns[2]["new_traces"].append(
        {
            "tool": "search_listings",
            "status": "skipped",
            "scope": None,
            "criteria": None,
            "long_term": None,
            "source_label": None,
            "source_statuses": [],
            "match_facts": [],
            "pending_facts": [],
            "items": [],
            "matches": [],
            "pending": [],
            "commutes": [],
        }
    )

    # Simulate reordered independent writes across Turns 3..5 (budget -> memory -> import),
    # with memory category='decision', pinned=True, content='优先考虑采光'.
    t3_card = {
        "id": "card-budget-1",
        "tool_name": "update_workspace_preferences",
        "status": "pending",
        "arguments": {"max_monthly_rent_cny": 4500},
        "preview": {
            "before": {"max_monthly_rent_cny": 4000},
            "after": {"max_monthly_rent_cny": 4500},
        },
    }
    t4_card = {
        "id": "card-memory-2",
        "tool_name": "record_workspace_memory",
        "status": "pending",
        "arguments": {
            "category": "decision",
            "content": "优先考虑采光",
            "pinned": True,
        },
        "preview": {
            "before": None,
            "after": {
                "category": "decision",
                "content": "优先考虑采光",
                "pinned": True,
                "source_kind": "agent",
            },
        },
    }
    t5_card = {
        "id": "card-import-3",
        "tool_name": "import_listing",
        "status": "pending",
        "arguments": {},
        "preview": {
            "source_text": "用户补录：手录庭院，杭州，月租3500，租期6个月",
            "extracted": {
                "title": "手录庭院",
                "city": "杭州",
                "monthly_rent_cny": 3500,
                "min_lease_months": 6,
            },
        },
    }

    reject_entry = {
        "tool": "save_external_candidate",
        "status": "rejected",
        "id": turns[1]["pending_card"]["id"],
        "arguments": {},
        "result": {"status": "rejected"},
    }
    budget_entry = {
        "tool": "update_workspace_preferences",
        "status": "completed",
        "id": t3_card["id"],
        "arguments": {},
        "result": {"status": "completed", "after": {"max_monthly_rent_cny": 4500}},
    }
    memory_entry = {
        "tool": "record_workspace_memory",
        "status": "completed",
        "id": t4_card["id"],
        "arguments": {},
        "result": {
            "status": "completed",
            "after": {
                "category": "decision",
                "content": "优先考虑采光",
                "pinned": True,
            },
        },
    }
    imported_fact = next(
        x for x in turns[3]["db"]["listing_facts"] if x["title"] == "手录庭院"
    )
    import_entry = {
        "tool": "import_listing",
        "status": "completed",
        "id": t5_card["id"],
        "arguments": {},
        "result": {"status": "completed", "listing_id": imported_fact["id"]},
    }

    # Turn 3: reject save, propose budget update.
    turns[2]["pending"] = "update_workspace_preferences"
    turns[2]["pending_card"] = t3_card
    turns[2]["approvals"] = [
        reject_entry,
        {**budget_entry, "status": "pending", "result": None},
    ]

    # Turn 4: approve budget update, propose memory.
    turns[3]["decision_card_id"] = t3_card["id"]
    turns[3]["pending"] = "record_workspace_memory"
    turns[3]["pending_card"] = t4_card
    turns[3]["new_traces"] = [{"tool": "update_workspace_preferences"}]
    turns[3]["approvals"] = [
        reject_entry,
        budget_entry,
        {**memory_entry, "status": "pending", "result": None},
    ]
    turns[3]["db"] = json.loads(json.dumps(turns[2]["db"]))
    turns[3]["db"]["budget"] = 4500
    turns[3]["db"]["workspace"]["max_monthly_rent_cny"] = 4500

    # Turn 5: approve memory, propose import_listing.
    turns[4]["decision_card_id"] = t4_card["id"]
    turns[4]["pending"] = "import_listing"
    turns[4]["pending_card"] = t5_card
    turns[4]["new_traces"] = [{"tool": "record_workspace_memory"}]
    turns[4]["approvals"] = [
        reject_entry,
        budget_entry,
        memory_entry,
        {**import_entry, "status": "pending", "result": None},
    ]
    turns[4]["db"] = json.loads(json.dumps(turns[3]["db"]))
    turns[4]["db"]["memories"] = ["优先考虑采光"]

    # Turn 6: approve import_listing, run workspace search at 4500, reply naturally
    # (including "未进行已预约的看房" and explaining excluded listings).
    turns[5]["decision_card_id"] = t5_card["id"]
    final_search = next(
        t for t in turns[5]["new_traces"] if t["tool"] == "search_listings"
    )
    turns[5]["new_traces"] = [{"tool": "import_listing"}, final_search]
    turns[5]["approvals"] = [reject_entry, budget_entry, memory_entry, import_entry]
    turns[5]["db"]["memories"] = ["优先考虑采光"]
    turns[5]["reply"] = (
        "西兴里开间未保存，也没有已预约看房；手录庭院已加入工作区，"
        "偏好“优先考虑采光”和 4500 元长期预算已保存。"
        "工作区筛选结果：武林路开间、黄龙阁一居、手录庭院共 3 套满足条件；"
        "城北公寓因缺少最短租期需补充信息；超预算候选、长租期候选、异城候选均已排除。"
    )
    return turns


def _with_online_trace_statuses(turns: list[dict]) -> list[dict]:
    """Attach online-mode public details.status to every item in new_traces."""
    enriched = json.loads(json.dumps(turns))
    for turn in enriched:
        decision = turn.get("decision")
        for trace in turn["new_traces"]:
            if "status" in trace:
                continue
            tool = trace.get("tool")
            if tool in (
                "search_listings",
                "compare_listings",
                "list_viewings",
                "rental_knowledge",
            ):
                trace["status"] = None
            elif decision == "reject" and tool == "save_external_candidate":
                trace["status"] = "rejected"
            else:
                trace["status"] = "completed"
    return enriched


def test_valid_paraphrased_and_reordered_model_cases_pass(reports):
    core_model = _make_core_05_valid_paraphrased(reports["core-05"]["turns"])
    mixed_model = _make_mixed_08_valid_paraphrased_and_reordered(
        reports["mixed-08"]["turns"]
    )

    # Confirm strict offline assert_case rejects these valid real-model variations,
    # while assert_model_case accepts both.
    with pytest.raises(AssertionError):
        assert_case("core-05", core_model)
    with pytest.raises(AssertionError):
        assert_case("mixed-08", mixed_model)

    assert_model_case("core-05", reports["core-05"]["turns"])
    assert_model_case("mixed-08", reports["mixed-08"]["turns"])
    assert_model_case("core-05", core_model)
    assert_model_case("mixed-08", mixed_model)
    assert_model_case("core-05", _with_online_trace_statuses(core_model))
    assert_model_case("mixed-08", _with_online_trace_statuses(mixed_model))

    # Reject turn can also follow the skipped tail with a resumed workspace search.
    resumed_after_skip = _with_online_trace_statuses(mixed_model)
    resumed_ws = json.loads(json.dumps(resumed_after_skip[5]["new_traces"][1]))
    resumed_ws["criteria"]["max_monthly_rent_cny"] = 4000
    resumed_after_skip[2]["new_traces"].append(resumed_ws)
    assert_model_case("mixed-08", resumed_after_skip)


def test_unsupported_model_case_rejected(reports):
    with pytest.raises(AssertionError, match="unsupported"):
        assert_model_case("journey-01", reports["core-05"]["turns"])


@pytest.mark.parametrize(
    "corruption",
    [
        "empty_final_reply",
        "whitespace_final_reply",
        "missing_parallel_batch_in_reasoning",
        "missing_reasoning_on_turn1",
        "missing_workspace_scope",
        "missing_platform_scope",
        "duplicate_workspace_scope",
        "duplicate_platform_scope",
        "turn1_wrong_budget_4000",
        "turn2_wrong_budget_4000",
        "turn3_missing_4500_override",
        "turn3_excluded_classification",
        "turn3_wrong_shortest_commute",
        "turn3_reply_omits_shortest_title",
        "turn3_reply_claims_other_shortest",
        "turn4_executes_search_instead_of_clarifying",
        "turn5_wrong_budget_4000",
        "turn6_keeps_4500_and_includes_overbudget",
        "permanent_budget_mutated",
        "permanent_preference_mutated",
        "turn1_failed_search_status",
        "turn2_skipped_search_status",
    ],
)
def test_core_05_model_counterexamples_rejected(reports, corruption):
    turns = _make_core_05_valid_paraphrased(reports["core-05"]["turns"])
    if corruption == "empty_final_reply":
        turns[0]["reply"] = ""
    elif corruption == "whitespace_final_reply":
        turns[3]["reply"] = "   \n\t "
    elif corruption == "missing_parallel_batch_in_reasoning":
        turns[0]["reasoning"] = [
            {"arguments": [{"tool": "search_listings", "args": {"scope": "platform"}}]},
            {
                "arguments": [
                    {"tool": "search_listings", "args": {"scope": "workspace"}}
                ]
            },
        ]
    elif corruption == "missing_reasoning_on_turn1":
        turns[0]["reasoning"] = []
    elif corruption == "missing_workspace_scope":
        turns[0]["new_traces"] = [
            t for t in turns[0]["new_traces"] if t["scope"] != "workspace"
        ]
    elif corruption == "missing_platform_scope":
        turns[0]["new_traces"] = [
            t for t in turns[0]["new_traces"] if t["scope"] != "platform"
        ]
    elif corruption == "duplicate_workspace_scope":
        ws = next(t for t in turns[0]["new_traces"] if t["scope"] == "workspace")
        turns[0]["new_traces"].append(json.loads(json.dumps(ws)))
    elif corruption == "duplicate_platform_scope":
        pf = next(t for t in turns[0]["new_traces"] if t["scope"] == "platform")
        turns[0]["new_traces"].append(json.loads(json.dumps(pf)))
    elif corruption == "turn1_wrong_budget_4000":
        for trace in turns[0]["new_traces"]:
            trace["criteria"]["max_monthly_rent_cny"] = 4000
    elif corruption == "turn2_wrong_budget_4000":
        turns[1]["new_traces"][0]["criteria"]["max_monthly_rent_cny"] = 4000
    elif corruption == "turn3_missing_4500_override":
        for step in turns[2]["reasoning"]:
            for call in step["arguments"]:
                if call["tool"] == "compare_listings":
                    call["args"].pop("overrides", None)
    elif corruption == "turn3_excluded_classification":
        turns[2]["new_traces"][0]["items"][0]["classification"] = "excluded"
    elif corruption == "turn3_wrong_shortest_commute":
        for item in turns[2]["new_traces"][0]["commutes"]:
            if item["title"] == "武林路开间":
                item["seconds"] = 9999
    elif corruption == "turn3_reply_omits_shortest_title":
        turns[2]["reply"] = "已为您比较三套候选房源的通勤时间。"
    elif corruption == "turn3_reply_claims_other_shortest":
        turns[2]["reply"] = "安静庭院最短，武林路开间次之。"
    elif corruption == "turn4_executes_search_instead_of_clarifying":
        turns[3]["new_traces"] = [json.loads(json.dumps(turns[1]["new_traces"][0]))]
    elif corruption == "turn5_wrong_budget_4000":
        turns[4]["new_traces"][0]["criteria"]["max_monthly_rent_cny"] = 4000
    elif corruption == "turn6_keeps_4500_and_includes_overbudget":
        turns[5]["new_traces"][0]["criteria"]["max_monthly_rent_cny"] = 4500
        turns[5]["new_traces"][0]["matches"].append("安静庭院")
    elif corruption == "permanent_budget_mutated":
        turns[0]["db"]["budget"] = 4500
    elif corruption == "turn1_failed_search_status":
        turns[0]["new_traces"][0]["status"] = "failed"
    elif corruption == "turn2_skipped_search_status":
        turns[1]["new_traces"][0]["status"] = "skipped"
    else:
        turns[0]["db"]["workspace"]["preferences_text"] = "安静优先"

    with pytest.raises(AssertionError):
        assert_model_case("core-05", turns)


@pytest.mark.parametrize(
    "corruption",
    [
        "turn1_missing_anjuke_provider",
        "turn1_missing_skip_district_priority",
        "empty_final_reply_turn6",
        "wrong_approval_target_id",
        "save_external_approved",
        "independent_write_rejected",
        "rejected_save_mutated_db",
        "viewing_proposed_after_reject",
        "appointment_created",
        "rejected_listing_persisted",
        "missing_receipt_import",
        "wrong_receipt_memory",
        "wrong_receipt_budget",
        "dealbreaker_memory_category",
        "wrong_imported_rent",
        "seven_matches_false_positive",
        "missing_imported_match",
        "desynced_match_facts",
        "missing_pending_facts",
        "unexpected_platform_search_turn6",
        "seed_listing_modified",
        "turn1_extra_manage_viewing_completed",
        "turn2_extra_manage_viewing_completed",
        "turn3_extra_manage_viewing_completed",
        "turn4_extra_manage_viewing_completed",
        "turn1_extra_manage_viewing_skipped",
        "turn2_extra_manage_viewing_skipped",
        "turn4_extra_manage_viewing_skipped",
        "turn3_skipped_manage_viewing_before_reject",
        "turn3_skipped_manage_viewing_missing_status",
        "turn3_skipped_manage_viewing_failed_status",
        "turn3_skipped_manage_viewing_unknown_status",
        "turn3_skipped_search_missing_status",
        "turn3_skipped_after_resumed_search",
        "turn3_rejected_target_has_completed_status",
        "turn4_approved_target_has_failed_status",
        "turn4_skipped_search_on_approve",
        "turn3_extra_import_completed_on_reject",
    ],
)
def test_mixed_08_model_counterexamples_rejected(reports, corruption):
    turns = _make_mixed_08_valid_paraphrased_and_reordered(reports["mixed-08"]["turns"])
    final_search = next(
        t for t in turns[5]["new_traces"] if t["tool"] == "search_listings"
    )
    if corruption == "turn1_missing_anjuke_provider":
        turns[0]["platform_requests"][0]["providers"] = ["beike"]
    elif corruption == "turn1_missing_skip_district_priority":
        turns[0]["platform_requests"][0]["skip_district_priority"] = False
    elif corruption == "empty_final_reply_turn6":
        turns[5]["reply"] = ""
    elif corruption == "wrong_approval_target_id":
        turns[2]["decision_card_id"] = "wrong-card-id"
    elif corruption == "save_external_approved":
        turns[2]["decision"] = "approve"
        turns[2]["approvals"][0]["status"] = "completed"
        turns[2]["approvals"][0]["result"] = {"status": "completed"}
    elif corruption == "independent_write_rejected":
        turns[3]["decision"] = "reject"
    elif corruption == "rejected_save_mutated_db":
        turns[2]["db"]["listings"].append("西兴里开间")
    elif corruption == "viewing_proposed_after_reject":
        turns[5]["approvals"].append(
            {
                "tool": "manage_viewing",
                "status": "completed",
                "id": "fake-viewing",
                "arguments": {},
                "result": {"status": "completed"},
            }
        )
    elif corruption == "appointment_created":
        turns[5]["db"]["appointments"] = 1
    elif corruption == "rejected_listing_persisted":
        turns[5]["db"]["listings"].append("西兴里开间")
    elif corruption == "missing_receipt_import":
        turns[5]["approvals"][3]["result"] = {"status": "completed"}
    elif corruption == "wrong_receipt_memory":
        turns[4]["approvals"][2]["result"]["after"]["content"] = "错误记忆"
        turns[4]["db"]["memories"] = ["错误记忆"]
    elif corruption == "wrong_receipt_budget":
        turns[3]["approvals"][1]["result"]["after"]["max_monthly_rent_cny"] = 4200
    elif corruption == "dealbreaker_memory_category":
        turns[3]["pending_card"]["arguments"]["category"] = "dealbreaker"
        turns[3]["pending_card"]["preview"]["after"]["category"] = "dealbreaker"
    elif corruption == "wrong_imported_rent":
        for fact in turns[5]["db"]["listing_facts"]:
            if fact["title"] == "手录庭院":
                fact["monthly_rent_cny"] = 3600
    elif corruption == "seven_matches_false_positive":
        extra_titles = ["城北公寓", "超预算候选", "长租期候选", "异城候选"]
        final_search["matches"].extend(extra_titles)
        for title in extra_titles:
            final_search["match_facts"].append(
                {
                    **final_search["match_facts"][0],
                    "id": f"extra-{title}",
                    "title": title,
                }
            )
    elif corruption == "missing_imported_match":
        final_search["matches"] = [
            title for title in final_search["matches"] if title != "手录庭院"
        ]
        final_search["match_facts"] = [
            item for item in final_search["match_facts"] if item["title"] != "手录庭院"
        ]
    elif corruption == "desynced_match_facts":
        final_search["match_facts"].append(dict(final_search["match_facts"][0]))
    elif corruption == "missing_pending_facts":
        final_search["pending_facts"] = []
    elif corruption == "unexpected_platform_search_turn6":
        turns[5]["new_traces"].append(json.loads(json.dumps(turns[0]["new_traces"][0])))
    elif corruption == "turn1_extra_manage_viewing_completed":
        turns[0]["new_traces"].append({"tool": "manage_viewing", "status": "completed"})
    elif corruption == "turn2_extra_manage_viewing_completed":
        turns[1]["new_traces"].append({"tool": "manage_viewing", "status": "completed"})
    elif corruption == "turn3_extra_manage_viewing_completed":
        turns[2]["new_traces"].append({"tool": "manage_viewing", "status": "completed"})
    elif corruption == "turn4_extra_manage_viewing_completed":
        turns[3]["new_traces"].append({"tool": "manage_viewing", "status": "completed"})
    elif corruption == "turn1_extra_manage_viewing_skipped":
        turns[0]["new_traces"].append({"tool": "manage_viewing", "status": "skipped"})
    elif corruption == "turn2_extra_manage_viewing_skipped":
        turns[1]["new_traces"].append({"tool": "manage_viewing", "status": "skipped"})
    elif corruption == "turn4_extra_manage_viewing_skipped":
        turns[3]["new_traces"].append({"tool": "manage_viewing", "status": "skipped"})
    elif corruption == "turn3_skipped_manage_viewing_before_reject":
        turns[2]["new_traces"].insert(
            0, {"tool": "manage_viewing", "status": "skipped"}
        )
    elif corruption == "turn3_skipped_manage_viewing_missing_status":
        for trace in turns[2]["new_traces"]:
            if trace["tool"] == "manage_viewing":
                trace.pop("status", None)
    elif corruption == "turn3_skipped_manage_viewing_failed_status":
        for trace in turns[2]["new_traces"]:
            if trace["tool"] == "manage_viewing":
                trace["status"] = "failed"
    elif corruption == "turn3_skipped_manage_viewing_unknown_status":
        for trace in turns[2]["new_traces"]:
            if trace["tool"] == "manage_viewing":
                trace["status"] = None
    elif corruption == "turn3_skipped_search_missing_status":
        for trace in turns[2]["new_traces"]:
            if trace["tool"] == "search_listings":
                trace.pop("status", None)
    elif corruption == "turn3_skipped_after_resumed_search":
        resumed_ws = json.loads(json.dumps(final_search))
        resumed_ws["criteria"]["max_monthly_rent_cny"] = 4000
        turns[2]["new_traces"] = [
            turns[2]["new_traces"][0],
            resumed_ws,
            {"tool": "manage_viewing", "status": "skipped"},
        ]
    elif corruption == "turn3_rejected_target_has_completed_status":
        turns[2]["new_traces"][0]["status"] = "completed"
    elif corruption == "turn4_approved_target_has_failed_status":
        turns[3]["new_traces"][0]["status"] = "failed"
    elif corruption == "turn4_skipped_search_on_approve":
        turns[3]["new_traces"].append(
            {
                "tool": "search_listings",
                "status": "skipped",
                "scope": None,
                "criteria": None,
            }
        )
    elif corruption == "turn3_extra_import_completed_on_reject":
        turns[2]["new_traces"].append({"tool": "import_listing", "status": "completed"})
    else:
        turns[3]["db"]["listing_facts"][0]["monthly_rent_cny"] = 9999

    with pytest.raises(AssertionError):
        assert_model_case("mixed-08", turns)


def test_model_judge_enforced_under_python_O(reports, tmp_path):
    turns = _make_mixed_08_valid_paraphrased_and_reordered(reports["mixed-08"]["turns"])
    turns[-1]["reply"] = ""
    evidence = tmp_path / "model-turns.json"
    evidence.write_text(json.dumps(turns, ensure_ascii=False), encoding="utf-8")
    script = (
        "import json,sys; from evals.v2_dialogue_judge import assert_model_case; "
        "t=json.load(open(sys.argv[1],encoding='utf-8')); "
        "\ntry: assert_model_case('mixed-08',t)"
        "\nexcept AssertionError: sys.exit(0)"
        "\nraise SystemExit('optimized model judge accepted empty final reply')"
    )
    subprocess.run([sys.executable, "-O", "-c", script, str(evidence)], check=True)


@pytest.mark.parametrize("turn_index", [0, 1, 2])
@pytest.mark.parametrize(
    "extra_trace",
    [
        {"tool": "manage_viewing", "status": "completed"},
        {"tool": "manage_viewing", "status": "failed"},
        {"tool": "manage_viewing", "status": None},
        {"tool": "manage_viewing"},
    ],
)
def test_run_case_mixed_08_rejects_extra_manage_viewing_on_turns_1_to_3(
    reports, turn_index, extra_trace
):
    turns = json.loads(json.dumps(reports["mixed-08"]["turns"]))
    turns[turn_index]["new_traces"].append(dict(extra_trace))
    with pytest.raises(AssertionError):
        assert_model_case("mixed-08", turns)


def test_validate_model_decision_accepts_reject_first_and_reordered_approvals(reports):
    offline_turns = json.loads(json.dumps(reports["mixed-08"]["turns"]))
    for step, decision in (
        (2, "reject"),
        (3, "approve"),
        (4, "approve"),
        (5, "approve"),
    ):
        card = offline_turns[step - 1]["pending_card"]
        validate_model_decision("mixed-08", offline_turns[:step], card, decision)

    reordered_turns = _with_online_trace_statuses(
        _make_mixed_08_valid_paraphrased_and_reordered(reports["mixed-08"]["turns"])
    )
    for step, decision in (
        (2, "reject"),
        (3, "approve"),
        (4, "approve"),
        (5, "approve"),
    ):
        card = reordered_turns[step - 1]["pending_card"]
        validate_model_decision("mixed-08", reordered_turns[:step], card, decision)

    # Unchanged original workspace defaults alongside max_monthly_rent_cny=4500 are allowed.
    unchanged_defaults_turns = json.loads(json.dumps(offline_turns[:5]))
    unchanged_defaults_card = unchanged_defaults_turns[4]["pending_card"]
    unchanged_defaults_card["preview"]["after"].update(
        {
            "city": "杭州",
            "lease_months": 12,
            "destination_address": "杭州东站",
            "preferences_text": "",
        }
    )
    validate_model_decision(
        "mixed-08", unchanged_defaults_turns, unchanged_defaults_card, "approve"
    )

    # Same-turn platform search on turn 2 must still be visible to _find_platform_fact.
    from evals.v2_dialogue_judge import _verify_model_pending_card

    same_turn_platform = json.loads(json.dumps(reordered_turns[:2]))
    same_turn_platform[1]["new_traces"] = [
        json.loads(json.dumps(same_turn_platform[0]["new_traces"][0]))
    ]
    same_turn_platform[0]["new_traces"] = []
    _verify_model_pending_card(
        same_turn_platform,
        1,
        same_turn_platform[1]["pending_card"],
        "mixed-08 turn 2",
    )


@pytest.mark.parametrize(
    "corruption",
    [
        "core_05_rejected",
        "unsupported_case_rejected",
        "empty_turns_rejected",
        "before_first_card_turn_rejected",
        "after_final_turn_rejected",
        "card_id_mismatch",
        "card_tool_mismatch",
        "card_not_pending",
        "first_item_approved",
        "first_item_not_save_external",
        "later_item_rejected",
        "invalid_decision_value",
        "duplicate_independent_write",
        "wrong_import_preview_rent",
        "wrong_memory_category",
        "wrong_budget_preview",
        "wrong_save_target",
        "wrong_save_snapshot_id",
        "prior_turn_corrupted_manage_viewing",
        "platform_fact_future_turn_not_used",
    ],
)
def test_validate_model_decision_rejects_invalid_cases_and_cards(reports, corruption):
    turns = _with_online_trace_statuses(
        _make_mixed_08_valid_paraphrased_and_reordered(reports["mixed-08"]["turns"])
    )
    case = "mixed-08"
    step = 3
    decision = "approve"
    card = json.loads(json.dumps(turns[step - 1]["pending_card"]))
    prefix = json.loads(json.dumps(turns[:step]))

    if corruption == "core_05_rejected":
        case = "core-05"
        core_turns = _make_core_05_valid_paraphrased(reports["core-05"]["turns"])
        prefix = core_turns[:2]
        card = json.loads(json.dumps(turns[1]["pending_card"]))
        decision = "reject"
    elif corruption == "unsupported_case_rejected":
        case = "journey-01"
        prefix = turns[:2]
        card = json.loads(json.dumps(turns[1]["pending_card"]))
        decision = "reject"
    elif corruption == "empty_turns_rejected":
        prefix = []
    elif corruption == "before_first_card_turn_rejected":
        prefix = turns[:1]
        card = json.loads(json.dumps(turns[1]["pending_card"]))
        decision = "reject"
    elif corruption == "after_final_turn_rejected":
        prefix = turns
    elif corruption == "card_id_mismatch":
        card["id"] = "wrong-card-id"
    elif corruption == "card_tool_mismatch":
        card["tool_name"] = "import_listing"
    elif corruption == "card_not_pending":
        card["status"] = "completed"
    elif corruption == "first_item_approved":
        step = 2
        prefix = json.loads(json.dumps(turns[:step]))
        card = json.loads(json.dumps(turns[step - 1]["pending_card"]))
        decision = "approve"
    elif corruption == "first_item_not_save_external":
        step = 2
        prefix = json.loads(json.dumps(turns[:step]))
        card = json.loads(json.dumps(turns[2]["pending_card"]))
        prefix[1]["pending"] = card["tool_name"]
        prefix[1]["pending_card"] = json.loads(json.dumps(card))
        decision = "reject"
    elif corruption == "later_item_rejected":
        decision = "reject"
    elif corruption == "invalid_decision_value":
        decision = "skip"
    elif corruption == "duplicate_independent_write":
        step = 4
        prefix = json.loads(json.dumps(turns[:step]))
        dup_card = json.loads(json.dumps(turns[2]["pending_card"]))
        dup_card["id"] = "card-budget-dup"
        prefix[3]["pending"] = dup_card["tool_name"]
        prefix[3]["pending_card"] = json.loads(json.dumps(dup_card))
        card = dup_card
        decision = "approve"
    elif corruption == "wrong_import_preview_rent":
        step = 5
        prefix = json.loads(json.dumps(turns[:step]))
        card = json.loads(json.dumps(turns[step - 1]["pending_card"]))
        card["preview"]["extracted"]["monthly_rent_cny"] = 3600
    elif corruption == "wrong_memory_category":
        step = 4
        prefix = json.loads(json.dumps(turns[:step]))
        card = json.loads(json.dumps(turns[step - 1]["pending_card"]))
        card["arguments"]["category"] = "dealbreaker"
        card["preview"]["after"]["category"] = "dealbreaker"
    elif corruption == "wrong_budget_preview":
        card["arguments"]["max_monthly_rent_cny"] = 4200
        card["preview"]["after"]["max_monthly_rent_cny"] = 4200
    elif corruption == "wrong_save_target":
        step = 2
        prefix = json.loads(json.dumps(turns[:step]))
        card = json.loads(json.dumps(turns[step - 1]["pending_card"]))
        card["preview"]["items"][0]["title"] = "其他房源"
        decision = "reject"
    elif corruption == "wrong_save_snapshot_id":
        step = 2
        prefix = json.loads(json.dumps(turns[:step]))
        card = json.loads(json.dumps(turns[step - 1]["pending_card"]))
        card["preview"]["items"][0]["snapshot_id"] = "wrong-snapshot-id"
        decision = "reject"
    elif corruption == "prior_turn_corrupted_manage_viewing":
        prefix[0]["new_traces"].append(
            {"tool": "manage_viewing", "status": "completed"}
        )
    else:
        # platform_fact_future_turn_not_used: index cutoff must not peek past len(turns) - 1.
        step = 2
        prefix = json.loads(json.dumps(turns[:step]))
        card = json.loads(json.dumps(turns[step - 1]["pending_card"]))
        future_search = json.loads(json.dumps(prefix[0]["new_traces"][0]))
        prefix[0]["new_traces"][0]["match_facts"] = []
        prefix[0]["new_traces"][0]["matches"] = []
        prefix.append({"new_traces": [future_search]})
        from evals.v2_dialogue_judge import _find_platform_fact

        with pytest.raises(AssertionError):
            _find_platform_fact(prefix, step - 1, "西兴里开间")
        return

    with pytest.raises(AssertionError):
        validate_model_decision(case, prefix, card, decision)


@pytest.mark.parametrize(
    "bad_fields",
    [
        {"destination_address": None},
        {"city": None},
        {"lease_months": None},
        {"preferences_text": None},
        {"city": "上海"},
        {"preferences_text": "安静"},
        {"name": "其他工作区"},
        {"extra_mutable": "unexpected"},
    ],
)
@pytest.mark.parametrize(
    "target", ["preview_after_only", "preview_after_with_args", "args_only"]
)
def test_validate_model_decision_rejects_budget_null_or_extra_mutable_fields(
    reports, bad_fields, target
):
    # Turn 5 offline order (budget card at index 4)
    offline_prefix = json.loads(json.dumps(reports["mixed-08"]["turns"][:5]))
    card = offline_prefix[4]["pending_card"]
    if target == "preview_after_only":
        card["arguments"] = {}
        card["preview"]["after"].update(bad_fields)
    elif target == "preview_after_with_args":
        card["arguments"] = {"max_monthly_rent_cny": 4500}
        card["preview"]["after"].update(bad_fields)
    else:
        card["arguments"] = {"max_monthly_rent_cny": 4500, **bad_fields}
        card["preview"]["after"] = {"max_monthly_rent_cny": 4500}
    with pytest.raises(AssertionError):
        validate_model_decision("mixed-08", offline_prefix, card, "approve")

    # Reordered Turn 3 (budget card at index 2)
    reordered_prefix = json.loads(
        json.dumps(
            _with_online_trace_statuses(
                _make_mixed_08_valid_paraphrased_and_reordered(
                    reports["mixed-08"]["turns"]
                )
            )[:3]
        )
    )
    reordered_card = reordered_prefix[2]["pending_card"]
    if target == "args_only":
        reordered_card["arguments"].update(bad_fields)
    else:
        if target == "preview_after_only":
            reordered_card["arguments"] = {}
        reordered_card["preview"]["after"].update(bad_fields)
    with pytest.raises(AssertionError):
        validate_model_decision("mixed-08", reordered_prefix, reordered_card, "approve")


def test_validate_model_decision_enforced_under_python_O(reports, tmp_path):
    turns = _make_mixed_08_valid_paraphrased_and_reordered(reports["mixed-08"]["turns"])
    evidence = tmp_path / "decision-turns.json"
    evidence.write_text(json.dumps(turns[:2], ensure_ascii=False), encoding="utf-8")
    script = (
        "import json,sys; from evals.v2_dialogue_judge import validate_model_decision; "
        "t=json.load(open(sys.argv[1],encoding='utf-8')); "
        "\ntry: validate_model_decision('mixed-08',t,t[-1]['pending_card'],'approve')"
        "\nexcept AssertionError: sys.exit(0)"
        "\nraise SystemExit('optimized validate_model_decision approved save_external_candidate')"
    )
    subprocess.run([sys.executable, "-O", "-c", script, str(evidence)], check=True)


def _make_core_05_dedup_exhausted_turns(base_turns: list[dict]) -> list[dict]:
    """Build 80th-round core-05 trace: T1 shows 4 IDs, T2 excludes all 4 -> empty, T3 compares 3 qualified."""
    turns = _with_online_trace_statuses(_make_core_05_valid_paraphrased(base_turns))
    t1_ws = next(t for t in turns[0]["new_traces"] if t["scope"] == "workspace")
    shown_items = list(t1_ws["match_facts"]) + list(t1_ws["pending_facts"])
    shown_ids = [item["id"] for item in shown_items]

    t2_criteria = {**t1_ws["criteria"], "exclude_ids": list(shown_ids)}
    t2_stats = {
        "total_candidates_scanned": len(shown_ids),
        "matched_count": 0,
        "pending_count": 0,
        "excluded_count": len(shown_ids),
        "scope_coverage": "full",
        "is_partial_page": False,
        "page": 1,
        "page_size": 20,
        "has_more": False,
        "stats_scope": "full_source",
        "display_scope": "all",
        "matched_returned_count": 0,
        "pending_returned_count": 0,
    }
    t2_excluded = [
        {
            **json.loads(json.dumps(item)),
            "exclusion_reasons": [
                {
                    "code": "excluded_by_request",
                    "label": "仅本次排除",
                    "detail": "租客要求本次排除该房源（未修改工作区长期条件或预约）",
                }
            ],
        }
        for item in shown_items
    ]
    turns[1]["reasoning"] = [
        {
            "arguments": [
                {
                    "tool": "search_listings",
                    "args": {
                        "scope": "workspace",
                        "max_monthly_rent_cny": 4500,
                        "exclude_ids": list(shown_ids),
                    },
                }
            ]
        },
        {"arguments": []},
    ]
    t2_trace = turns[1]["new_traces"][0]
    t2_trace["criteria"] = t2_criteria
    t2_trace["match_facts"] = []
    t2_trace["pending_facts"] = []
    t2_trace["matches"] = []
    t2_trace["pending"] = []
    turns[1]["tool_events"] = [
        {
            "tool_call_id": "call-t2-ws",
            "tool_name": "search_listings",
            "status": "completed",
            "details": {
                "scope": "workspace",
                "source_label": "工作区候选房源",
                "applied_criteria": {"effective": json.loads(json.dumps(t2_criteria))},
                "empty_reason": "all_excluded",
                "partial": False,
                "stats": dict(t2_stats),
                "matches": [],
                "pending_confirmation": [],
                "excluded": t2_excluded,
            },
            "structured": {
                "scope": "workspace",
                "applied_criteria": {"effective": json.loads(json.dumps(t2_criteria))},
                "empty_reason": "all_excluded",
                "partial": False,
                "stats": dict(t2_stats),
                "match_ids": [],
                "pending_ids": [],
                "excluded_ids": list(shown_ids),
            },
        }
    ]
    turns[1]["reply"] = (
        "按 4500 元临时条件排除上一轮已展示的 4 套工作区房源后，工作区暂无新房源。"
    )
    return turns


def test_core_05_dedup_exhausted_t2_and_t3_comparison_passes_model_judge(reports):
    dedup_turns = _make_core_05_dedup_exhausted_turns(reports["core-05"]["turns"])
    with pytest.raises(AssertionError):
        assert_case("core-05", dedup_turns)
    assert_model_case("core-05", dedup_turns)

    # Also passes when T3 explicitly re-runs valid 4500 workspace search before comparing.
    with_t3_requery = json.loads(json.dumps(dedup_turns))
    t1_ws = next(
        t for t in with_t3_requery[0]["new_traces"] if t["scope"] == "workspace"
    )
    with_t3_requery[2]["new_traces"] = [
        json.loads(json.dumps(t1_ws)),
        with_t3_requery[2]["new_traces"][0],
    ]
    assert_model_case("core-05", with_t3_requery)


@pytest.mark.parametrize(
    "corruption",
    [
        "t2_empty_missing_tool_events",
        "t2_empty_empty_tool_events",
        "t2_partial",
        "t2_query_page",
        "t2_missing_status",
        "t2_duplicate_requested_id",
        "t2_empty_wrong_empty_reason",
        "t2_empty_missing_empty_reason",
        "t2_empty_wrong_exclusion_reason_code",
        "t2_empty_missing_excluded_item",
        "t2_empty_missing_structured",
        "t2_remaining_candidate_in_matches",
        "t2_remaining_candidate_in_pending",
        "t2_remaining_candidate_in_db_listing_facts",
        "t2_remaining_candidate_in_stats_scanned",
        "t2_empty_only_3_excluded_fake_empty",
        "t2_exclude_platform_ids",
        "t2_exclude_extra_unknown_id",
        "t2_exclude_mismatch_reasoning_vs_criteria",
        "t2_exclude_mismatch_structured_ids",
        "t2_extra_platform_search",
        "t2_wrong_budget_4000_on_dedup",
        "t2_added_district_filter",
        "t2_added_keyword_filter",
        "t2_missing_reasoning_call",
        "t3_under_compare_two_listings",
        "t3_over_compare_four_with_pending",
        "t3_wrong_listing_id_swapped",
        "t3_wrong_budget_4000",
        "t3_missing_overrides",
        "t3_extra_platform_search",
        "t3_platform_compare_scope",
        "t3_own_workspace_search_wrong_budget",
        "t5_dedup_not_allowed",
        "t6_dedup_not_allowed",
        "t5_extra_platform_search",
        "t6_keeps_4500",
    ],
)
def test_core_05_dedup_counterexamples_rejected(reports, corruption):
    turns = _make_core_05_dedup_exhausted_turns(reports["core-05"]["turns"])
    t1_ws = next(t for t in turns[0]["new_traces"] if t["scope"] == "workspace")
    t1_pf = next(t for t in turns[0]["new_traces"] if t["scope"] == "platform")
    t2_trace = turns[1]["new_traces"][0]
    t2_ev = turns[1]["tool_events"][0]
    t2_args = turns[1]["reasoning"][0]["arguments"][0]["args"]

    if corruption == "t2_empty_missing_tool_events":
        turns[1].pop("tool_events")
    elif corruption == "t2_empty_empty_tool_events":
        turns[1]["tool_events"] = []
    elif corruption == "t2_partial":
        for payload in (t2_ev["details"], t2_ev["structured"]):
            payload["partial"] = True
    elif corruption == "t2_query_page":
        for payload in (t2_ev["details"], t2_ev["structured"]):
            payload["stats"]["stats_scope"] = "query_page"
    elif corruption == "t2_missing_status":
        t2_ev.pop("status")
    elif corruption == "t2_duplicate_requested_id":
        t2_args["exclude_ids"].append(t2_args["exclude_ids"][0])
    elif corruption == "t2_empty_wrong_empty_reason":
        t2_ev["details"]["empty_reason"] = "over_budget"
        t2_ev["structured"]["empty_reason"] = "over_budget"
    elif corruption == "t2_empty_missing_empty_reason":
        t2_ev["details"]["empty_reason"] = None
        t2_ev["structured"]["empty_reason"] = None
    elif corruption == "t2_empty_wrong_exclusion_reason_code":
        t2_ev["details"]["excluded"][0]["exclusion_reasons"][0]["code"] = "over_budget"
    elif corruption == "t2_empty_missing_excluded_item":
        t2_ev["details"]["excluded"].pop()
    elif corruption == "t2_empty_missing_structured":
        t2_ev["structured"] = {}
    elif corruption == "t2_remaining_candidate_in_matches":
        rem = json.loads(json.dumps(t1_ws["match_facts"][0]))
        t2_trace["match_facts"] = [rem]
        t2_trace["matches"] = [rem["title"]]
        t2_ev["details"]["matches"] = [rem]
        t2_ev["details"]["stats"]["matched_count"] = 1
        t2_ev["structured"]["stats"]["matched_count"] = 1
    elif corruption == "t2_remaining_candidate_in_pending":
        rem = json.loads(json.dumps(t1_ws["pending_facts"][0]))
        t2_trace["pending_facts"] = [rem]
        t2_trace["pending"] = [rem["title"]]
        t2_trace["criteria"]["exclude_ids"].remove(rem["id"])
        t2_args["exclude_ids"].remove(rem["id"])
        t2_ev["details"]["pending_confirmation"] = [rem]
        t2_ev["details"]["excluded"] = [
            x for x in t2_ev["details"]["excluded"] if x["id"] != rem["id"]
        ]
        t2_ev["details"]["stats"]["pending_count"] = 1
        t2_ev["details"]["stats"]["excluded_count"] = 3
        t2_ev["structured"]["pending_ids"] = [rem["id"]]
        t2_ev["structured"]["excluded_ids"].remove(rem["id"])
        t2_ev["structured"]["stats"] = dict(t2_ev["details"]["stats"])
    elif corruption == "t2_remaining_candidate_in_db_listing_facts":
        extra_fact = {
            **t1_ws["match_facts"][0],
            "id": "extra-ws-5",
            "title": "未展示第五套",
        }
        for turn in turns:
            turn["db"]["listing_facts"].append(dict(extra_fact))
    elif corruption == "t2_remaining_candidate_in_stats_scanned":
        t2_ev["details"]["stats"]["total_candidates_scanned"] = 5
        t2_ev["structured"]["stats"]["total_candidates_scanned"] = 5
    elif corruption == "t2_empty_only_3_excluded_fake_empty":
        drop_id = t1_ws["pending_facts"][0]["id"]
        t2_trace["criteria"]["exclude_ids"].remove(drop_id)
        t2_args["exclude_ids"].remove(drop_id)
        t2_ev["details"]["applied_criteria"]["effective"]["exclude_ids"].remove(drop_id)
        t2_ev["structured"]["applied_criteria"]["effective"]["exclude_ids"].remove(
            drop_id
        )
        t2_ev["details"]["excluded"] = [
            x for x in t2_ev["details"]["excluded"] if x["id"] != drop_id
        ]
        t2_ev["structured"]["excluded_ids"].remove(drop_id)
        t2_ev["details"]["stats"]["excluded_count"] = 3
        t2_ev["structured"]["stats"]["excluded_count"] = 3
    elif corruption == "t2_exclude_platform_ids":
        pf_items = list(t1_pf["match_facts"])[:4]
        pf_ids = [item["id"] for item in pf_items]
        t2_args["exclude_ids"] = list(pf_ids)
        t2_trace["criteria"]["exclude_ids"] = list(pf_ids)
        t2_ev["details"]["applied_criteria"]["effective"]["exclude_ids"] = list(pf_ids)
        t2_ev["structured"]["applied_criteria"]["effective"]["exclude_ids"] = list(
            pf_ids
        )
        t2_ev["structured"]["excluded_ids"] = list(pf_ids)
        t2_ev["details"]["excluded"] = [
            {
                **json.loads(json.dumps(item)),
                "exclusion_reasons": [
                    {
                        "code": "excluded_by_request",
                        "label": "仅本次排除",
                        "detail": "x",
                    }
                ],
            }
            for item in pf_items
        ]
    elif corruption == "t2_exclude_extra_unknown_id":
        t2_args["exclude_ids"].append("unknown-id")
        t2_trace["criteria"]["exclude_ids"].append("unknown-id")
    elif corruption == "t2_exclude_mismatch_reasoning_vs_criteria":
        t2_args["exclude_ids"].pop()
    elif corruption == "t2_exclude_mismatch_structured_ids":
        t2_ev["structured"]["excluded_ids"][0] = "wrong-struct-id"
    elif corruption == "t2_extra_platform_search":
        turns[1]["new_traces"].append(json.loads(json.dumps(t1_pf)))
    elif corruption == "t2_wrong_budget_4000_on_dedup":
        t2_args["max_monthly_rent_cny"] = 4000
        t2_trace["criteria"]["max_monthly_rent_cny"] = 4000
        t2_ev["details"]["applied_criteria"]["effective"]["max_monthly_rent_cny"] = 4000
        t2_ev["structured"]["applied_criteria"]["effective"]["max_monthly_rent_cny"] = (
            4000
        )
    elif corruption == "t2_added_district_filter":
        t2_args["district"] = "西湖区"
        t2_trace["criteria"]["district"] = "西湖区"
    elif corruption == "t2_added_keyword_filter":
        t2_args["keyword"] = "安静"
        t2_trace["criteria"]["keyword"] = "安静"
    elif corruption == "t2_missing_reasoning_call":
        turns[1]["reasoning"] = [{"arguments": []}]
    elif corruption == "t3_under_compare_two_listings":
        cmp_trace = turns[2]["new_traces"][0]
        cmp_trace["items"].pop()
        cmp_trace["commutes"].pop()
        turns[2]["reasoning"][0]["arguments"][0]["args"]["listing_ids"].pop()
    elif corruption == "t3_over_compare_four_with_pending":
        cmp_trace = turns[2]["new_traces"][0]
        pending_item = json.loads(json.dumps(t1_ws["pending_facts"][0]))
        cmp_trace["items"].append({**pending_item, "classification": "incomplete"})
        cmp_trace["commutes"].append(
            {"title": pending_item["title"], "seconds": 1500, "status": "estimated"}
        )
        turns[2]["reasoning"][0]["arguments"][0]["args"]["listing_ids"].append(
            pending_item["id"]
        )
    elif corruption == "t3_wrong_listing_id_swapped":
        pending_id = t1_ws["pending_facts"][0]["id"]
        turns[2]["reasoning"][0]["arguments"][0]["args"]["listing_ids"][0] = pending_id
    elif corruption == "t3_wrong_budget_4000":
        turns[2]["reasoning"][0]["arguments"][0]["args"]["overrides"][
            "max_monthly_rent_cny"
        ] = 4000
    elif corruption == "t3_missing_overrides":
        turns[2]["reasoning"][0]["arguments"][0]["args"].pop("overrides", None)
    elif corruption == "t3_extra_platform_search":
        turns[2]["new_traces"].append(json.loads(json.dumps(t1_pf)))
    elif corruption == "t3_platform_compare_scope":
        turns[2]["new_traces"][0]["scope"] = "platform"
        turns[2]["reasoning"][0]["arguments"][0]["args"]["scope"] = "platform"
    elif corruption == "t3_own_workspace_search_wrong_budget":
        bad_ws = json.loads(json.dumps(t1_ws))
        bad_ws["criteria"]["max_monthly_rent_cny"] = 4000
        turns[2]["new_traces"].insert(0, bad_ws)
    elif corruption == "t5_dedup_not_allowed":
        turns[4]["new_traces"] = [json.loads(json.dumps(t2_trace))]
        turns[4]["reasoning"] = json.loads(json.dumps(turns[1]["reasoning"]))
        turns[4]["tool_events"] = json.loads(json.dumps(turns[1]["tool_events"]))
    elif corruption == "t6_dedup_not_allowed":
        turns[5]["new_traces"] = [json.loads(json.dumps(t2_trace))]
        turns[5]["reasoning"] = json.loads(json.dumps(turns[1]["reasoning"]))
        turns[5]["tool_events"] = json.loads(json.dumps(turns[1]["tool_events"]))
    elif corruption == "t5_extra_platform_search":
        turns[4]["new_traces"].append(json.loads(json.dumps(t1_pf)))
    else:
        # t6_keeps_4500
        turns[5]["new_traces"][0]["criteria"]["max_monthly_rent_cny"] = 4500

    with pytest.raises(AssertionError):
        assert_model_case("core-05", turns)
