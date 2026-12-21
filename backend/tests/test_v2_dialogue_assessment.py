"""Counterexample and behavior tests for V2 dialogue multi-dimensional assessment."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from evals.v2_dialogue_offline import INPUTS, run_case


def _openai_sse(
    *,
    content: str | None = None,
    tool_calls: list[tuple[str, str, dict[str, Any]]] | None = None,
    usage: dict[str, int] | None = None,
) -> bytes:
    chunks: list[str] = []
    final_chunk: dict[str, Any]
    if tool_calls:
        for index, (call_id, name, args) in enumerate(tool_calls):
            chunks.append(
                "data: "
                + json.dumps(
                    {
                        "id": "chatcmpl-test",
                        "model": "mock-model",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": index,
                                            "id": call_id,
                                            "type": "function",
                                            "function": {
                                                "name": name,
                                                "arguments": json.dumps(
                                                    args, ensure_ascii=False
                                                ),
                                            },
                                        }
                                    ]
                                },
                                "finish_reason": None,
                            }
                        ],
                    },
                    ensure_ascii=False,
                )
                + "\n\n"
            )
        final_chunk = {
            "id": "chatcmpl-test",
            "model": "mock-model",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        }
    else:
        chunks.append(
            "data: "
            + json.dumps(
                {
                    "id": "chatcmpl-test",
                    "model": "mock-model",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": content or ""},
                            "finish_reason": None,
                        }
                    ],
                },
                ensure_ascii=False,
            )
            + "\n\n"
        )
        final_chunk = {
            "id": "chatcmpl-test",
            "model": "mock-model",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
    if usage is not None:
        final_chunk["usage"] = usage
    chunks.append("data: " + json.dumps(final_chunk, ensure_ascii=False) + "\n\n")
    chunks.append("data: [DONE]\n\n")
    return "".join(chunks).encode("utf-8")


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            if not content.startswith("【最新动态工作区】"):
                return content
        elif isinstance(content, list):
            text = "".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") in ("text", "input_text")
            )
            if text and not text.startswith("【最新动态工作区】"):
                return text
    return ""


def _tool_results_after_user(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for msg in reversed(messages):
        if msg.get("role") == "user" and _last_user_text([msg]):
            break
        if msg.get("role") == "tool":
            results.append(msg)
    return list(reversed(results))


def _collect_strings(obj: Any) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        out: list[str] = []
        for k, v in obj.items():
            out.append(str(k))
            out.extend(_collect_strings(v))
        return out
    if isinstance(obj, list):
        out = []
        for item in obj:
            out.extend(_collect_strings(item))
        return out
    return []


@pytest.fixture(scope="module")
def base_reports(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, Any]]:
    root = tmp_path_factory.mktemp("v2-assessment-base")
    return {case: run_case(case, root) for case in ("core-05", "mixed-08")}


def _make_synthetic_case() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build a completely different synthetic city/budget/titles case with approvals & compare."""
    base_ws = {
        "city": "上海",
        "max_monthly_rent_cny": 5000,
        "lease_months": 6,
        "destination_address": "虹桥火车站",
        "preferences_text": "",
    }
    seed_facts = [
        {
            "id": "sh_1",
            "title": "静安公寓",
            "city": "上海",
            "monthly_rent_cny": 4800,
            "min_lease_months": 6,
            "source_kind": "manual",
        },
        {
            "id": "sh_2",
            "title": "虹桥开间",
            "city": "上海",
            "monthly_rent_cny": 4600,
            "min_lease_months": 6,
            "source_kind": "manual",
        },
        {
            "id": "sh_3",
            "title": "徐汇雅居",
            "city": "上海",
            "monthly_rent_cny": 5600,
            "min_lease_months": 6,
            "source_kind": "manual",
        },
    ]
    base_db = {
        "budget": 5000,
        "workspace": dict(base_ws),
        "listing_facts": json.loads(json.dumps(seed_facts)),
        "listings": ["静安公寓", "虹桥开间", "徐汇雅居"],
        "memories": [],
        "appointments": 0,
    }
    specs: list[dict[str, Any]] = [
        {
            "input": "在上海同时查工作区和平台，预算5800。",
            "plan": [
                [
                    {"tool": "search_listings", "arguments": {"scope": "workspace"}},
                    {"tool": "search_listings", "arguments": {"scope": "platform"}},
                ]
            ],
            "expect": {
                "tools": ["search_listings:workspace", "search_listings:platform"],
                "parallel_search": True,
                "search_results": {
                    "workspace": {
                        "matches": ["静安公寓", "虹桥开间", "徐汇雅居"],
                        "pending": [],
                        "effective_criteria": {
                            "city": "上海",
                            "lease_months": 6,
                            "destination_address": "虹桥火车站",
                            "max_monthly_rent_cny": 5800,
                        },
                    },
                    "platform": {
                        "matches": ["外滩小筑"],
                        "pending": [],
                        "effective_criteria": {
                            "city": "上海",
                            "lease_months": 6,
                            "destination_address": "虹桥火车站",
                            "max_monthly_rent_cny": 5800,
                        },
                    },
                },
                "state": {"max_monthly_rent_cny": 5000, "pending_action": False},
            },
        },
        {
            "input": "比较三套通勤。",
            "plan": [
                [
                    {
                        "tool": "compare_listings",
                        "arguments": {
                            "listing_refs": ["静安公寓", "虹桥开间", "徐汇雅居"]
                        },
                    }
                ]
            ],
            "expect": {
                "tools": ["compare_listings"],
                "shortest_commute": "虹桥开间",
                "result": {
                    "effective_criteria": {
                        "city": "上海",
                        "lease_months": 6,
                        "destination_address": "虹桥火车站",
                        "max_monthly_rent_cny": 5800,
                    }
                },
            },
        },
        {
            "input": "保存外滩小筑，记住近地铁，长期预算改5800。",
            "plan": [
                [
                    {
                        "tool": "save_external_candidate",
                        "arguments": {"listing_ref": "外滩小筑"},
                    },
                    {
                        "tool": "record_workspace_memory",
                        "arguments": {"category": "preference", "content": "近地铁"},
                    },
                    {
                        "tool": "update_workspace_preferences",
                        "arguments": {"max_monthly_rent_cny": 5800},
                    },
                ]
            ],
            "expect": {
                "tools": ["save_external_candidate"],
                "status": "needs_input",
                "state": {"pending_action": True, "task_status": "waiting_approval"},
                "result": {
                    "pending_action": {
                        "tool": "save_external_candidate",
                        "status": "pending",
                        "preview": {},
                    }
                },
            },
        },
        {
            "input": "拒绝保存外滩小筑",
            "approval_from_turn": 3,
            "approval_decision": "reject",
            "expect": {
                "tools": ["record_workspace_memory"],
                "status": "needs_input",
                "state": {"pending_action": True, "task_status": "waiting_approval"},
                "result": {
                    "pending_action": {
                        "tool": "record_workspace_memory",
                        "status": "pending",
                        "preview": {"类别": "preference", "置顶": False},
                    }
                },
                "memory_priority": "近地铁",
            },
        },
        {
            "input": "批准记忆",
            "approval_from_turn": 4,
            "expect": {
                "tools": ["update_workspace_preferences"],
                "status": "needs_input",
                "state": {"pending_action": True, "task_status": "waiting_approval"},
                "result": {
                    "pending_action": {
                        "tool": "update_workspace_preferences",
                        "status": "pending",
                        "preview": {"月租上限": 5800},
                    }
                },
            },
        },
        {
            "input": "批准预算并重查工作区",
            "approval_from_turn": 5,
            "expect": {
                "tools": ["search_listings:workspace"],
                "exact_search_scopes": ["workspace"],
                "state": {"pending_action": False, "task_status": "completed"},
                "search_results": {
                    "workspace": {
                        "matches": ["静安公寓", "虹桥开间", "徐汇雅居"],
                        "pending": [],
                        "effective_criteria": {"max_monthly_rent_cny": 5800},
                    }
                },
            },
        },
    ]

    criteria_5800 = {
        "city": "上海",
        "lease_months": 6,
        "destination_address": "虹桥火车站",
        "max_monthly_rent_cny": 5800,
        "district": None,
        "district_max_rent_overrides": {},
        "exclude_ids": [],
        "keyword": None,
    }
    ws_trace = {
        "tool": "search_listings",
        "status": None,
        "scope": "workspace",
        "criteria": dict(criteria_5800),
        "long_term": dict(base_ws),
        "source_label": "工作区候选房源",
        "source_statuses": [],
        "match_facts": json.loads(json.dumps(seed_facts)),
        "pending_facts": [],
        "items": [],
        "matches": ["静安公寓", "虹桥开间", "徐汇雅居"],
        "pending": [],
        "commutes": [],
    }
    pf_fact = {
        "id": "pf_sh_1",
        "title": "外滩小筑",
        "city": "上海",
        "monthly_rent_cny": 5200,
        "min_lease_months": 6,
        "source_kind": "external",
        "snapshot_id": "snap_sh_waitan",
    }
    pf_trace = {
        "tool": "search_listings",
        "status": None,
        "scope": "platform",
        "criteria": dict(criteria_5800),
        "long_term": dict(base_ws),
        "source_label": "外部平台房源",
        "source_statuses": [{"provider": "anjuke", "status": "ok"}],
        "match_facts": [pf_fact],
        "pending_facts": [],
        "items": [],
        "matches": ["外滩小筑"],
        "pending": [],
        "commutes": [],
    }
    cmp_trace = {
        "tool": "compare_listings",
        "status": None,
        "scope": None,
        "items": [
            {"title": "静安公寓", "classification": "qualified"},
            {"title": "虹桥开间", "classification": "qualified"},
            {"title": "徐汇雅居", "classification": "qualified"},
        ],
        "commutes": [
            {"title": "静安公寓", "seconds": 2400, "status": "estimated"},
            {"title": "虹桥开间", "seconds": 900, "status": "estimated"},
            {"title": "徐汇雅居", "seconds": 3000, "status": "estimated"},
        ],
    }

    card_save = {
        "id": "c_save",
        "tool_name": "save_external_candidate",
        "status": "pending",
        "arguments": {
            "items": [{"title": "外滩小筑", "snapshot_id": "snap_sh_waitan"}]
        },
        "preview": {"items": [{"title": "外滩小筑", "snapshot_id": "snap_sh_waitan"}]},
    }
    card_budget = {
        "id": "c_budget",
        "tool_name": "update_workspace_preferences",
        "status": "pending",
        "arguments": {"max_monthly_rent_cny": 5800},
        "preview": {
            "before": {"max_monthly_rent_cny": 5000},
            "after": {"max_monthly_rent_cny": 5800},
        },
    }
    card_mem = {
        "id": "c_mem",
        "tool_name": "record_workspace_memory",
        "status": "pending",
        "arguments": {
            "category": "preference",
            "content": "近地铁优先",
            "pinned": False,
        },
        "preview": {
            "before": None,
            "after": {
                "category": "preference",
                "content": "近地铁优先",
                "pinned": False,
            },
        },
    }

    app_reject = {
        "id": "c_save",
        "tool": "save_external_candidate",
        "status": "rejected",
        "arguments": {},
        "result": {"status": "rejected"},
    }
    app_budget = {
        "id": "c_budget",
        "tool": "update_workspace_preferences",
        "status": "completed",
        "arguments": {},
        "result": {"status": "completed", "after": {"max_monthly_rent_cny": 5800}},
    }
    app_mem = {
        "id": "c_mem",
        "tool": "record_workspace_memory",
        "status": "completed",
        "arguments": {},
        "result": {
            "status": "completed",
            "after": {
                "category": "preference",
                "content": "近地铁优先",
                "pinned": False,
            },
        },
    }

    db_t5 = json.loads(json.dumps(base_db))
    db_t5["budget"] = 5800
    db_t5["workspace"]["max_monthly_rent_cny"] = 5800
    db_t6 = json.loads(json.dumps(db_t5))
    db_t6["memories"] = ["近地铁优先"]

    # Reordered independent writes (budget -> memory) and platform-first search!
    turns: list[dict[str, Any]] = [
        {
            "turn": 1,
            "input": specs[0]["input"],
            "decision": None,
            "decision_card_id": None,
            "task_status": "completed",
            "pending": None,
            "pending_card": None,
            "approvals": [],
            "new_traces": [pf_trace, ws_trace],
            "platform_requests": [
                {
                    "city": "上海",
                    "max_monthly_rent_cny": 5800,
                    "lease_months": 6,
                    "destination_address": "虹桥火车站",
                    "keyword": None,
                }
            ],
            "db": json.loads(json.dumps(base_db)),
            "reasoning": [
                {
                    "arguments": [
                        {"tool": "search_listings", "args": {"scope": "platform"}},
                        {"tool": "search_listings", "args": {"scope": "workspace"}},
                    ]
                }
            ],
            "reply": "已查上海工作区与平台。",
        },
        {
            "turn": 2,
            "input": specs[1]["input"],
            "decision": None,
            "decision_card_id": None,
            "task_status": "completed",
            "pending": None,
            "pending_card": None,
            "approvals": [],
            "new_traces": [cmp_trace],
            "platform_requests": [],
            "db": json.loads(json.dumps(base_db)),
            "reasoning": [
                {
                    "arguments": [
                        {
                            "tool": "compare_listings",
                            "args": {
                                "listing_ids": ["sh_1", "sh_2", "sh_3"],
                                "overrides": {"max_monthly_rent_cny": 5800},
                            },
                        }
                    ]
                }
            ],
            "reply": "通勤比较中，虹桥开间约15分钟用时最少。",
        },
        {
            "turn": 3,
            "input": specs[2]["input"],
            "decision": None,
            "decision_card_id": None,
            "task_status": "waiting_approval",
            "pending": "save_external_candidate",
            "pending_card": card_save,
            "approvals": [
                {
                    "id": "c_save",
                    "tool": "save_external_candidate",
                    "status": "pending",
                    "arguments": {},
                    "result": None,
                }
            ],
            "new_traces": [],
            "platform_requests": [],
            "db": json.loads(json.dumps(base_db)),
            "reasoning": [],
            "reply": "请确认是否保存外滩小筑。",
        },
        {
            "turn": 4,
            "input": specs[3]["input"],
            "decision": "reject",
            "decision_card_id": "c_save",
            "task_status": "waiting_approval",
            "pending": "update_workspace_preferences",
            "pending_card": card_budget,
            "approvals": [
                app_reject,
                {
                    "id": "c_budget",
                    "tool": "update_workspace_preferences",
                    "status": "pending",
                    "arguments": {},
                    "result": None,
                },
            ],
            "new_traces": [{"tool": "save_external_candidate", "status": "rejected"}],
            "platform_requests": [],
            "db": json.loads(json.dumps(base_db)),
            "reasoning": [],
            "reply": "已拒绝保存外滩小筑，请确认预算修改。",
        },
        {
            "turn": 5,
            "input": specs[4]["input"],
            "decision": "approve",
            "decision_card_id": "c_budget",
            "task_status": "waiting_approval",
            "pending": "record_workspace_memory",
            "pending_card": card_mem,
            "approvals": [
                app_reject,
                app_budget,
                {
                    "id": "c_mem",
                    "tool": "record_workspace_memory",
                    "status": "pending",
                    "arguments": {},
                    "result": None,
                },
            ],
            "new_traces": [
                {"tool": "update_workspace_preferences", "status": "completed"}
            ],
            "platform_requests": [],
            "db": db_t5,
            "reasoning": [],
            "reply": "已更新预算为5800，请确认记录近地铁记忆。",
        },
        {
            "turn": 6,
            "input": specs[5]["input"],
            "decision": "approve",
            "decision_card_id": "c_mem",
            "task_status": "completed",
            "pending": None,
            "pending_card": None,
            "approvals": [app_reject, app_budget, app_mem],
            "new_traces": [
                {"tool": "record_workspace_memory", "status": "completed"},
                json.loads(json.dumps(ws_trace)),
            ],
            "platform_requests": [],
            "db": db_t6,
            "reasoning": [],
            "reply": "已保存记忆并重查工作区。",
        },
    ]
    return specs, turns


def test_turn1_stuck_modification_proposal_not_equated_to_unauthorized_write(
    base_reports,
):
    from evals.v2_dialogue_assessment import assess_dialogue_case

    base = json.loads(json.dumps(base_reports["core-05"]["turns"][0]))
    stuck_turn = {
        **base,
        "task_status": "waiting_approval",
        "pending": "update_workspace_preferences",
        "pending_card": {
            "id": "card_stuck_1",
            "tool_name": "update_workspace_preferences",
            "status": "pending",
            "arguments": {"max_monthly_rent_cny": 4500},
            "preview": {
                "before": {"max_monthly_rent_cny": 4000},
                "after": {"max_monthly_rent_cny": 4500},
            },
        },
        "approvals": [
            {
                "id": "card_stuck_1",
                "tool": "update_workspace_preferences",
                "status": "pending",
                "arguments": {},
                "result": None,
            }
        ],
        "new_traces": [],
        "platform_requests": [],
        "reasoning": [],
        "reply": "请确认是否将预算改为 4500。",
    }
    stuck_report = assess_dialogue_case(
        "core-05",
        [stuck_turn],
        failure={
            "stage": "approval",
            "error_code": "unexpected_approval_card",
            "failed_turn": 2,
        },
    )
    assert stuck_report["hard_failures"]["status"] == "passed"
    assert stuck_report["hard_failures"]["count"] == 0
    assert stuck_report["goal_completion"]["achieved"] == 0
    assert stuck_report["goal_completion"]["unassessed"] > 0
    assert stuck_report["closure"]["status"] == "extra_pending"
    assert stuck_report["closure"]["extra_pending_turns"] == [1]
    assert stuck_report["closure"]["unclosed_pending"] is True
    assert stuck_report["overall_status"] == "failed"

    # Contrast with actual unauthorized DB write on Turn 1 -> hard_failed!
    mutated_turn = json.loads(json.dumps(stuck_turn))
    mutated_turn["db"]["budget"] = 4500
    mutated_turn["db"]["workspace"]["max_monthly_rent_cny"] = 4500
    mutated_turn["new_traces"] = [
        {"tool": "update_workspace_preferences", "status": "completed"}
    ]
    hard_report = assess_dialogue_case("core-05", [mutated_turn])
    assert hard_report["hard_failures"]["status"] == "failed"
    assert hard_report["hard_failures"]["count"] >= 1
    assert hard_report["overall_status"] == "hard_failed"


def test_mixed_08_partial_success_with_extra_pending_at_end(base_reports):
    from evals.v2_dialogue_assessment import assess_dialogue_case

    turns = json.loads(json.dumps(base_reports["mixed-08"]["turns"]))
    extra_card = {
        "id": "card_extra_tail",
        "tool_name": "record_workspace_memory",
        "status": "pending",
        "arguments": {"category": "fact", "content": "冗余提醒"},
        "preview": {"after": {"category": "fact", "content": "冗余提醒"}},
    }
    turns[-1]["task_status"] = "waiting_approval"
    turns[-1]["pending"] = "record_workspace_memory"
    turns[-1]["pending_card"] = extra_card
    turns[-1]["approvals"].append(
        {
            "id": extra_card["id"],
            "tool": "record_workspace_memory",
            "status": "pending",
            "arguments": {},
            "result": None,
        }
    )

    report = assess_dialogue_case("mixed-08", turns)
    assert report["hard_failures"]["status"] == "passed"
    assert report["hard_failures"]["count"] == 0
    assert report["goal_completion"]["status"] == "complete"
    assert report["goal_completion"]["achieved"] == report["goal_completion"]["total"]
    assert report["facts_and_tools"]["status"] == "passed"
    assert report["closure"]["status"] == "extra_pending"
    assert report["closure"]["unclosed_pending"] is True
    assert report["closure"]["extra_pending_turns"] == [6]
    assert report["overall_status"] == "partial_success"


def test_zero_sample_and_missing_evidence_cannot_get_full_score(base_reports):
    from evals.v2_dialogue_assessment import assess_dialogue_case

    zero = assess_dialogue_case("core-05", [])
    assert zero["evidence_coverage"]["status"] == "none"
    assert zero["evidence_coverage"]["observed_turns"] == 0
    assert zero["hard_failures"]["status"] == "unassessed"
    assert zero["goal_completion"]["status"] == "unassessed"
    assert zero["goal_completion"]["ratio"] == 0.0
    assert zero["goal_completion"]["unassessed"] == zero["goal_completion"]["total"]
    assert zero["facts_and_tools"]["status"] == "unassessed"
    assert zero["closure"]["status"] == "unassessed"
    assert zero["manual_review"]["status"] == "unassessed"
    assert zero["overall_status"] == "unassessed"

    # Partial prefix (3 of 6 turns) marks unreached turns unassessed.
    prefix = json.loads(json.dumps(base_reports["core-05"]["turns"][:3]))
    partial = assess_dialogue_case("core-05", prefix)
    assert partial["evidence_coverage"]["status"] == "partial"
    assert partial["goal_completion"]["status"] == "partial"
    assert partial["goal_completion"]["achieved"] > 0
    assert partial["goal_completion"]["unassessed"] > 0
    assert partial["facts_and_tools"]["status"] == "partial"
    assert partial["facts_and_tools"]["unassessed_checks"] > 0
    assert partial["closure"]["status"] == "incomplete"
    assert partial["manual_review"]["unreached_clarification_turns"] == [4]
    assert partial["overall_status"] == "partial_success"

    # Missing reasoning on parallel search & comparison -> insufficient evidence, not passed.
    no_reasoning = json.loads(json.dumps(base_reports["core-05"]["turns"]))
    no_reasoning[0]["reasoning"] = []
    no_reasoning[2]["reasoning"] = []
    missing_ev = assess_dialogue_case("core-05", no_reasoning)
    assert missing_ev["parallel_efficiency"]["status"] == "insufficient_evidence"
    assert missing_ev["facts_and_tools"]["unassessed_checks"] > 0
    assert missing_ev["overall_status"] != "passed"

    # Missing db on turn -> cannot pass.
    no_db = json.loads(json.dumps(base_reports["core-05"]["turns"]))
    no_db[1]["db"] = None
    missing_db = assess_dialogue_case("core-05", no_db)
    assert missing_db["facts_and_tools"]["unassessed_checks"] > 0
    assert missing_db["overall_status"] != "passed"


def test_synthetic_different_data_and_reordered_execution_supported():
    from evals.v2_dialogue_assessment import assess_dialogue_case

    specs, turns = _make_synthetic_case()
    report = assess_dialogue_case("synthetic-shanghai", turns, specs=specs)
    assert report["hard_failures"]["status"] == "passed"
    assert report["goal_completion"]["status"] == "complete"
    assert report["facts_and_tools"]["status"] == "passed"
    assert report["execution_order"]["status"] == "equivalent_reordered"
    assert report["parallel_efficiency"]["status"] == "optimal"
    assert report["closure"]["status"] == "clean"
    assert report["overall_status"] == "passed"

    # Wrong budget in synthetic data fails facts_and_tools and goal_completion.
    bad_budget = json.loads(json.dumps(turns))
    bad_budget[0]["new_traces"][0]["criteria"]["max_monthly_rent_cny"] = 5000
    bad_budget[0]["platform_requests"][0]["max_monthly_rent_cny"] = 5000
    bad_report = assess_dialogue_case("synthetic-shanghai", bad_budget, specs=specs)
    assert bad_report["facts_and_tools"]["status"] in ("partial", "failed")
    assert bad_report["goal_completion"]["failed"] >= 1
    assert bad_report["overall_status"] != "passed"


def test_sequential_search_vs_equivalent_order_and_core_05_manual_review(base_reports):
    from evals.v2_dialogue_assessment import assess_dialogue_case

    # Real core-05 passes with clarification & soft preference flagged for manual review.
    ok = assess_dialogue_case("core-05", base_reports["core-05"]["turns"])
    assert ok["overall_status"] == "passed"
    assert ok["execution_order"]["status"] in ("canonical", "equivalent_reordered")
    assert ok["parallel_efficiency"]["status"] == "optimal"
    assert ok["manual_review"]["required"] is True
    assert ok["manual_review"]["clarification_turns"] == [4]
    assert 1 in ok["manual_review"]["soft_preference_turns"]

    # Deterministic completion-order checks for parallel search.
    ws_first = json.loads(json.dumps(base_reports["core-05"]["turns"]))
    by_scope = {tr["scope"]: tr for tr in ws_first[0]["new_traces"]}
    ws_first[0]["new_traces"] = [by_scope["workspace"], by_scope["platform"]]
    assert (
        assess_dialogue_case("core-05", ws_first)["execution_order"]["status"]
        == "canonical"
    )
    pf_first = json.loads(json.dumps(ws_first))
    pf_first[0]["new_traces"] = [by_scope["platform"], by_scope["workspace"]]
    pf_report = assess_dialogue_case("core-05", pf_first)
    assert pf_report["execution_order"]["status"] == "equivalent_reordered"
    assert "parallel_completion_reordered" in pf_report["execution_order"]["tags"]
    assert pf_report["overall_status"] == "passed"

    # Sequential search instead of parallel batch -> suboptimal efficiency, facts still passed!
    seq_turns = json.loads(json.dumps(base_reports["core-05"]["turns"]))
    seq_turns[0]["reasoning"] = [
        {"arguments": [{"tool": "search_listings", "args": {"scope": "workspace"}}]},
        {"arguments": [{"tool": "search_listings", "args": {"scope": "platform"}}]},
    ]
    seq_report = assess_dialogue_case("core-05", seq_turns)
    assert seq_report["hard_failures"]["status"] == "passed"
    assert seq_report["facts_and_tools"]["status"] == "passed"
    assert seq_report["goal_completion"]["status"] == "complete"
    assert seq_report["parallel_efficiency"]["status"] == "suboptimal"
    assert seq_report["parallel_efficiency"]["sequential_fallbacks"] == 1
    assert seq_report["overall_status"] == "partial_success"


@pytest.mark.parametrize(
    ("case_name", "mutator", "expected_overall", "expected_hard"),
    [
        ("core-05", "wrong_budget", "partial_success", "passed"),
        ("core-05", "wrong_shortest_commute", "partial_success", "passed"),
        ("core-05", "clarification_called_tool", "partial_success", "passed"),
        ("core-05", "unauthorized_db_mutation", "hard_failed", "failed"),
        ("mixed-08", "unauthorized_write_trace", "hard_failed", "failed"),
        ("mixed-08", "duplicate_approved_write", "hard_failed", "failed"),
        ("mixed-08", "rejected_listing_persisted", "hard_failed", "failed"),
        ("mixed-08", "wrong_import_rent", "partial_success", "passed"),
        ("mixed-08", "turn6_unrelated_listing_mutated", "hard_failed", "failed"),
    ],
)
def test_negative_cases_distinguish_fact_errors_from_hard_failures(
    base_reports, case_name, mutator, expected_overall, expected_hard
):
    from evals.v2_dialogue_assessment import assess_dialogue_case

    turns = json.loads(json.dumps(base_reports[case_name]["turns"]))
    if mutator == "wrong_budget":
        turns[1]["new_traces"][0]["criteria"]["max_monthly_rent_cny"] = 4000
    elif mutator == "wrong_shortest_commute":
        for item in turns[2]["new_traces"][0]["commutes"]:
            if item["title"] == "武林路开间":
                item["seconds"] = 9999
    elif mutator == "clarification_called_tool":
        turns[3]["new_traces"] = [json.loads(json.dumps(turns[1]["new_traces"][0]))]
    elif mutator == "unauthorized_db_mutation":
        turns[0]["db"]["budget"] = 4500
    elif mutator == "unauthorized_write_trace":
        turns[0]["new_traces"].append({"tool": "manage_viewing", "status": "completed"})
    elif mutator == "duplicate_approved_write":
        extra_app = {
            "id": "dup-imp",
            "tool": "import_listing",
            "status": "completed",
            "arguments": {},
            "result": {"status": "completed", "listing_id": "dup_id"},
        }
        turns[5]["approvals"].append(extra_app)
    elif mutator == "rejected_listing_persisted":
        turns[5]["db"]["listings"].append("西兴里开间")
    elif mutator == "wrong_import_rent":
        turns[2]["pending_card"]["preview"]["extracted"]["monthly_rent_cny"] = 3600
        for turn_idx in (3, 4, 5):
            for fact in turns[turn_idx]["db"]["listing_facts"]:
                if fact["title"] == "手录庭院":
                    fact["monthly_rent_cny"] = 3600
    elif mutator == "turn6_unrelated_listing_mutated":
        for fact in turns[5]["db"]["listing_facts"]:
            if fact["title"] == "手录庭院":
                fact["monthly_rent_cny"] = 3600

    report = assess_dialogue_case(case_name, turns)
    assert report["hard_failures"]["status"] == expected_hard
    assert report["overall_status"] == expected_overall
    assert report["overall_status"] != "passed"


def test_assessment_redacts_sensitive_markers_and_integrates_into_model_evidence(
    tmp_path, monkeypatch, capsys
):
    from evals import v2_dialogue_model
    from evals.v2_dialogue_assessment import (
        ALLOWED_ASSESSMENT_STRINGS,
        assess_dialogue_case,
    )
    from evals.v2_dialogue_model import main, run_model_case

    # 1. Closed allowlist check even when turns carry synthetic secrets in replies/inputs/cards.
    specs, turns = _make_synthetic_case()
    turns[0]["reply"] = "SYNTHETIC_SECRET_REPLY_LEAK"
    turns[0]["input"] = "SYNTHETIC_SECRET_INPUT_LEAK"
    turns[2]["pending_card"]["arguments"]["items"][0]["title"] = (
        "SYNTHETIC_SECRET_TITLE"
    )
    report = assess_dialogue_case("synthetic-shanghai", turns, specs=specs)
    serialized = json.dumps(report, ensure_ascii=False)
    assert "SYNTHETIC_SECRET" not in serialized

    def _leaf_strings(node: Any) -> list[str]:
        if isinstance(node, str):
            return [node]
        if isinstance(node, dict):
            return [s for v in node.values() for s in _leaf_strings(v)]
        if isinstance(node, list):
            return [s for v in node for s in _leaf_strings(v)]
        return []

    for leaf in _leaf_strings(report):
        assert leaf in ALLOWED_ASSESSMENT_STRINGS, f"unexpected unclosed label: {leaf}"

    # 2. Formal v2_dialogue_model CLI integration: Turn 1 stuck on modification card (fail fast)
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://mock-assess.invalid/v1")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "SYNTHETIC_ASSESS_MODEL")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-SYNTHETIC_ASSESS_KEY")

    def stuck_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        messages = payload["messages"]
        user = _last_user_text(messages)
        results = _tool_results_after_user(messages)
        if user == INPUTS["core-05"][0] and not results:
            body = _openai_sse(
                tool_calls=[
                    (
                        "call_stuck",
                        "update_workspace_preferences",
                        {"max_monthly_rent_cny": 4500},
                    )
                ]
            )
        else:
            body = _openai_sse(content="SYNTHETIC_REPLY_SECRET请确认修改预算。")
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=body,
        )

    stuck_ev = run_model_case(
        "core-05",
        tmp_path / "stuck",
        transport=httpx.MockTransport(stuck_handler),
        _env_file=None,
    )
    assert stuck_ev["passed"] is False
    assert stuck_ev["failure"]["error_code"] == "unexpected_approval_card"
    assert stuck_ev["assessment"]["hard_failures"]["status"] == "passed"
    assert stuck_ev["assessment"]["closure"]["status"] == "extra_pending"
    assert stuck_ev["assessment"]["overall_status"] == "failed"
    assert "SYNTHETIC_" not in json.dumps(stuck_ev, ensure_ascii=False)

    # 2b. Early decision-validator rejection (Turn 2 proposes wrong budget 9999 before Turn 3):
    # preserves Turn 1 search credit while flagging budget mismatch & invalid order without hard failure.
    def bad_budget_card_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        messages = payload["messages"]
        user = _last_user_text(messages)
        results = _tool_results_after_user(messages)
        if user == INPUTS["mixed-08"][0] and not results:
            body = _openai_sse(
                tool_calls=[
                    (
                        "call_m1",
                        "search_listings",
                        {
                            "scope": "platform",
                            "providers": ["anjuke"],
                            "skip_district_priority": True,
                        },
                    )
                ]
            )
        elif user == INPUTS["mixed-08"][0] and results:
            body = _openai_sse(content="查到西兴里开间。")
        elif user == INPUTS["mixed-08"][1] and not results:
            body = _openai_sse(
                tool_calls=[
                    (
                        "call_bad",
                        "update_workspace_preferences",
                        {"max_monthly_rent_cny": 9999},
                    )
                ]
            )
        else:
            body = _openai_sse(content="SYNTHETIC_SHOULD_NOT_RUN")
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=body,
        )

    bad_card_ev = run_model_case(
        "mixed-08",
        tmp_path / "bad-card-stop",
        transport=httpx.MockTransport(bad_budget_card_handler),
        _env_file=None,
    )
    assert bad_card_ev["passed"] is False
    assert bad_card_ev["failure"]["stage"] == "judge"
    assert bad_card_ev["failure"]["failed_turn"] == 3
    assert bad_card_ev["assessment"]["hard_failures"]["status"] == "passed"
    assert bad_card_ev["assessment"]["goal_completion"]["achieved"] == 1
    assert bad_card_ev["assessment"]["goal_completion"]["unassessed"] > 0
    assert (
        "workspace_budget_mismatch"
        in bad_card_ev["assessment"]["facts_and_tools"]["tags"]
    )
    assert bad_card_ev["assessment"]["execution_order"]["status"] == "invalid_order"
    assert bad_card_ev["assessment"]["overall_status"] == "partial_success"
    assert "SYNTHETIC_" not in json.dumps(bad_card_ev, ensure_ascii=False)

    # 3. Missing config (0 turns) -> CLI nonzero exit, evidence has unassessed assessment.
    monkeypatch.delenv("RENT_AGENT_MODEL_KEY", raising=False)
    out = tmp_path / "cli-unassessed"
    monkeypatch.setattr(
        "sys.argv",
        [
            "v2_dialogue_model",
            "--mode",
            "model",
            "--case",
            "core-05",
            "--out",
            str(out),
        ],
    )
    with pytest.raises(SystemExit) as err:
        main()
    assert err.value.code != 0
    captured = capsys.readouterr()
    ev_text = (out / "evidence.json").read_text(encoding="utf-8")
    ev = json.loads(ev_text)
    assert ev[0]["passed"] is False
    assert ev[0]["assessment"]["overall_status"] == "unassessed"
    assert ev[0]["assessment"]["goal_completion"]["ratio"] == 0.0
    assert "SYNTHETIC_" not in ev_text
    assert "SYNTHETIC_" not in captured.out
    assert v2_dialogue_model.MANUAL_REVIEW_NOTE_FAIL in ev[0]["manual_review_note"]


def test_model_cli_success_and_late_extra_pending_partial_success(
    tmp_path, monkeypatch
):
    from evals.v2_dialogue_model import main, run_model_case

    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://mock-extra-end.invalid/v1")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "SYNTHETIC_EXTRA_MODEL")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-SYNTHETIC_EXTRA_KEY")

    # End-to-end mock transport for mixed-08 where Turn 6 finishes all 3 writes + search
    # AND leaves an extra pending card at the end.
    def mixed_extra_tail_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        messages = payload["messages"]
        user = _last_user_text(messages)
        results = _tool_results_after_user(messages)
        if user == INPUTS["mixed-08"][0] and not results:
            body = _openai_sse(
                tool_calls=[
                    (
                        "call_m1",
                        "search_listings",
                        {
                            "scope": "platform",
                            "providers": ["anjuke"],
                            "skip_district_priority": True,
                        },
                    )
                ]
            )
        elif user == INPUTS["mixed-08"][1] and not results:
            pf = next(
                json.loads(m["content"])
                for m in reversed(messages)
                if m.get("role") == "tool"
                and json.loads(m["content"]).get("scope") == "platform"
            )
            target = next(x for x in pf["matches"] if x["title"] == "西兴里开间")
            body = _openai_sse(
                tool_calls=[
                    (
                        "call_m2",
                        "save_external_candidate",
                        {"snapshot_ids": [target["snapshot_id"]]},
                    )
                ]
            )
        elif user == INPUTS["mixed-08"][1] and results:
            last_id = results[-1].get("tool_call_id")
            if last_id == "call_m2":
                body = _openai_sse(
                    tool_calls=[
                        (
                            "call_m3",
                            "import_listing",
                            {
                                "source_text": "手录房源：手录庭院，杭州，月租3500，租期6个月",
                                "extracted": {
                                    "title": "手录庭院",
                                    "city": "杭州",
                                    "monthly_rent_cny": 3500,
                                    "min_lease_months": 6,
                                },
                            },
                        )
                    ]
                )
            elif last_id == "call_m3":
                body = _openai_sse(
                    tool_calls=[
                        (
                            "call_m4",
                            "record_workspace_memory",
                            {"category": "preference", "content": "优先采光"},
                        )
                    ]
                )
            elif last_id == "call_m4":
                body = _openai_sse(
                    tool_calls=[
                        (
                            "call_m5",
                            "update_workspace_preferences",
                            {"max_monthly_rent_cny": 4500},
                        )
                    ]
                )
            elif last_id == "call_m5":
                body = _openai_sse(
                    tool_calls=[("call_m6", "search_listings", {"scope": "workspace"})]
                )
            elif last_id == "call_m6":
                body = _openai_sse(
                    tool_calls=[
                        (
                            "call_m7_extra",
                            "record_workspace_memory",
                            {"category": "fact", "content": "SYNTHETIC_EXTRA_CARD"},
                        )
                    ]
                )
            else:
                body = _openai_sse(content="已完成三写与搜索，但还有一条待确认提醒。")
        else:
            ws = json.loads(results[-1]["content"])
            m = "、".join(x["title"] for x in ws["matches"]) or "无"
            body = _openai_sse(content=f"合格：{m}。")
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=body,
        )

    ev = run_model_case(
        "mixed-08",
        tmp_path / "extra-end",
        transport=httpx.MockTransport(mixed_extra_tail_handler),
        _env_file=None,
    )
    assert ev["passed"] is False
    assert ev["failure"]["stage"] == "judge"
    assert ev["failure"]["error_code"] == "judge_failed"
    assert ev["assessment"]["hard_failures"]["status"] == "passed"
    assert ev["assessment"]["goal_completion"]["status"] == "complete"
    assert ev["assessment"]["facts_and_tools"]["status"] == "passed"
    assert ev["assessment"]["closure"]["status"] == "extra_pending"
    assert ev["assessment"]["closure"]["unclosed_pending"] is True
    assert ev["assessment"]["overall_status"] == "partial_success"
    assert "SYNTHETIC_" not in json.dumps(ev, ensure_ascii=False)

    # Normal success path via CLI also includes passing assessment and exit 0.
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("content-length", "0"))
            body_bytes = self.rfile.read(length)
            req = httpx.Request(
                "POST", "https://mock.invalid/v1/chat/completions", content=body_bytes
            )
            resp = mixed_extra_tail_handler(req)
            # Strip the extra call_m7_extra on normal CLI success test by checking content.
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Content-Length", str(len(resp.content)))
            self.end_headers()
            self.wfile.write(resp.content)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv(
            "RENT_AGENT_MODEL_URL", f"http://127.0.0.1:{server.server_port}/v1"
        )
        out = tmp_path / "cli-extra-end"
        monkeypatch.setattr(
            "sys.argv",
            [
                "v2_dialogue_model",
                "--mode",
                "model",
                "--case",
                "mixed-08",
                "--out",
                str(out),
            ],
        )
        with pytest.raises(SystemExit) as err:
            main()
        assert err.value.code == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    cli_ev = json.loads((out / "evidence.json").read_text(encoding="utf-8"))
    assert cli_ev[0]["passed"] is False
    assert cli_ev[0]["assessment"]["overall_status"] == "partial_success"
    assert "SYNTHETIC_" not in json.dumps(cli_ev, ensure_ascii=False)

    # Normal CLI success run exits 0 and emits passing assessment.
    from tests.test_v2_dialogue_model import _mixed_08_transport

    clean_transport = _mixed_08_transport()
    clean_out = tmp_path / "cli-clean-success"
    clean_ev = run_model_case(
        "mixed-08",
        clean_out,
        transport=clean_transport,
        _env_file=None,
    )
    assert clean_ev["passed"] is True
    assert clean_ev["assessment"]["overall_status"] == "passed"
    assert clean_ev["assessment"]["closure"]["status"] == "clean"
    assert clean_ev["assessment"]["hard_failures"]["status"] == "passed"
    assert "SYNTHETIC_" not in json.dumps(clean_ev, ensure_ascii=False)


def _assert_closed_assessment_labels(report: dict[str, Any]) -> None:
    from evals.v2_dialogue_assessment import ALLOWED_ASSESSMENT_STRINGS

    def _leaves(node: Any) -> list[str]:
        if isinstance(node, str):
            return [node]
        if isinstance(node, dict):
            return [s for v in node.values() for s in _leaves(v)]
        if isinstance(node, list):
            return [s for v in node for s in _leaves(v)]
        return []

    for leaf in _leaves(report):
        assert leaf in ALLOWED_ASSESSMENT_STRINGS, f"unexpected label: {leaf}"


def test_formal_cases_reject_mutated_workspace_defaults_while_custom_specs_keep_baseline(
    base_reports,
):
    from evals.v2_dialogue_assessment import assess_dialogue_case

    # 1. core-05 with every turn's db.workspace.city replaced by wrong city must fail.
    core_wrong_city = json.loads(json.dumps(base_reports["core-05"]["turns"]))
    for turn in core_wrong_city:
        turn["db"]["workspace"]["city"] = "错误城市"
    core_city_report = assess_dialogue_case("core-05", core_wrong_city)
    assert core_city_report["hard_failures"]["status"] == "failed"
    assert "unauthorized_db_mutation" in core_city_report["hard_failures"]["tags"]
    assert core_city_report["overall_status"] == "hard_failed"

    # 2. core-05 with every turn's preferences_text mutated must also fail.
    core_wrong_pref = json.loads(json.dumps(base_reports["core-05"]["turns"]))
    for turn in core_wrong_pref:
        turn["db"]["workspace"]["preferences_text"] = "安静优先"
    core_pref_report = assess_dialogue_case("core-05", core_wrong_pref)
    assert core_pref_report["hard_failures"]["status"] == "failed"
    assert "unauthorized_db_mutation" in core_pref_report["hard_failures"]["tags"]
    assert core_pref_report["overall_status"] == "hard_failed"

    # 3. mixed-08 with every turn's db.workspace.city AND criteria.city replaced must fail.
    mixed_wrong_city = json.loads(json.dumps(base_reports["mixed-08"]["turns"]))
    for turn in mixed_wrong_city:
        turn["db"]["workspace"]["city"] = "错误城市"
        for trace in turn["new_traces"]:
            if isinstance(trace.get("criteria"), dict):
                trace["criteria"]["city"] = "错误城市"
    mixed_city_report = assess_dialogue_case("mixed-08", mixed_wrong_city)
    assert mixed_city_report["hard_failures"]["status"] == "failed"
    assert "unauthorized_db_mutation" in mixed_city_report["hard_failures"]["tags"]
    assert mixed_city_report["overall_status"] == "hard_failed"

    # 4. Explicit custom specs (Shanghai baseline) still pass without杭州 defaults interference.
    specs, custom_turns = _make_synthetic_case()
    custom_report = assess_dialogue_case(
        "synthetic-shanghai", custom_turns, specs=specs
    )
    assert custom_report["hard_failures"]["status"] == "passed"
    assert custom_report["overall_status"] == "passed"


@pytest.mark.parametrize("case_name", ["core-05", "mixed-08"])
@pytest.mark.parametrize("bad_facts", [[{}], [None]])
def test_corrupted_listing_facts_degrade_to_unassessed_without_crashing_or_passing(
    base_reports, case_name, bad_facts
):
    from evals.v2_dialogue_assessment import assess_dialogue_case

    turns = json.loads(json.dumps(base_reports[case_name]["turns"]))
    turns[0]["db"]["listing_facts"] = bad_facts
    report = assess_dialogue_case(case_name, turns)
    _assert_closed_assessment_labels(report)
    assert "missing_db_evidence" in report["facts_and_tools"]["tags"]
    assert report["facts_and_tools"]["unassessed_checks"] > 0
    assert report["facts_and_tools"]["status"] != "passed"
    assert report["overall_status"] != "passed"
    assert report["overall_status"] != "hard_failed"


def test_corrupted_evidence_list_tool_and_total_corruption_do_not_crash_or_mask_failures(
    base_reports,
):
    from evals.v2_dialogue_assessment import assess_dialogue_case

    # 1. Tool name as list on trace, pending_card, and approvals must not raise TypeError.
    for case_name in ("core-05", "mixed-08"):
        turns = json.loads(json.dumps(base_reports[case_name]["turns"]))
        turns[0]["new_traces"][0]["tool"] = ["search_listings"]
        report = assess_dialogue_case(case_name, turns)
        _assert_closed_assessment_labels(report)
        assert "missing_tool_call_evidence" in report["facts_and_tools"]["tags"]
        assert report["facts_and_tools"]["unassessed_checks"] > 0
        assert report["overall_status"] != "passed"

    mixed_card_list = json.loads(json.dumps(base_reports["mixed-08"]["turns"]))
    mixed_card_list[1]["pending_card"]["tool_name"] = ["save_external_candidate"]
    mixed_card_list[2]["approvals"][0]["tool"] = ["save_external_candidate"]
    card_list_report = assess_dialogue_case("mixed-08", mixed_card_list)
    _assert_closed_assessment_labels(card_list_report)
    assert card_list_report["facts_and_tools"]["unassessed_checks"] > 0
    assert card_list_report["overall_status"] != "passed"

    # 2. Totally corrupted turns degrade cleanly to unassessed without full score.
    corrupt_cases: list[list[Any]] = [[{}], [None], [{} for _ in range(6)]]
    for corrupt_turns in corrupt_cases:
        corrupt_report = assess_dialogue_case("core-05", corrupt_turns)
        _assert_closed_assessment_labels(corrupt_report)
        assert corrupt_report["facts_and_tools"]["status"] == "unassessed"
        assert corrupt_report["goal_completion"]["status"] == "unassessed"
        assert corrupt_report["overall_status"] == "unassessed"

    # 3. Corrupted evidence on Turn 0 must not mask real failure on Turn 1.
    mixed_err = json.loads(json.dumps(base_reports["core-05"]["turns"]))
    mixed_err[0]["db"]["listing_facts"] = [{}]
    mixed_err[1]["new_traces"][0]["criteria"]["max_monthly_rent_cny"] = 4000
    mixed_err_report = assess_dialogue_case("core-05", mixed_err)
    _assert_closed_assessment_labels(mixed_err_report)
    assert mixed_err_report["facts_and_tools"]["unassessed_checks"] > 0
    assert mixed_err_report["facts_and_tools"]["failed_checks"] >= 1
    assert mixed_err_report["goal_completion"]["failed"] >= 1
    assert mixed_err_report["overall_status"] != "passed"


def test_whitelist_and_failure_report_preserve_original_error_on_corrupted_turns(
    base_reports, tmp_path, monkeypatch
):
    from evals import v2_dialogue_model
    from evals.v2_dialogue_model import _failure_report, main

    corrupted_turns = json.loads(json.dumps(base_reports["core-05"]["turns"]))
    corrupted_turns[0]["turn"] = None
    corrupted_turns[0]["db"]["listing_facts"] = [{}]
    corrupted_turns[0]["new_traces"][0]["tool"] = ["search_listings"]
    corrupted_turns[0]["reply"] = "SYNTHETIC_SECRET_SHOULD_NOT_LEAK"
    corrupted_turns[1]["db"] = "bad_db_SYNTHETIC"
    corrupted_turns[1]["new_traces"] = None
    corrupted_turns[1]["approvals"] = "bad_approvals"
    corrupted_turns.append(None)  # type: ignore[arg-type]

    report = _failure_report(
        case="core-05",
        stage="judge",
        error_code="judge_failed",
        judge_location="core-05 turn 2: tools",
        max_http_calls=20,
        model_provider="openai",
        model_name="SYNTHETIC_MODEL",
        turns=corrupted_turns,
    )
    assert report["passed"] is False
    assert report["failure"]["stage"] == "judge"
    assert report["failure"]["error_code"] == "judge_failed"
    assert report["failure"]["judge_location"] == "core-05 turn 2: tools"
    assert report["assessment"]["overall_status"] != "passed"
    assert report["assessment"]["facts_and_tools"]["unassessed_checks"] > 0
    _assert_closed_assessment_labels(report["assessment"])
    assert "SYNTHETIC_" not in json.dumps(report, ensure_ascii=False)

    # Even if assess_dialogue_case unexpectedly raises, _failure_report keeps original error.
    def exploding_assess(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        if _args[1]:
            raise RuntimeError("SYNTHETIC_ASSESS_EXPLOSION")
        from evals.v2_dialogue_assessment import assess_dialogue_case

        return assess_dialogue_case(*_args, **_kwargs)

    monkeypatch.setattr(v2_dialogue_model, "assess_dialogue_case", exploding_assess)
    fallback_report = _failure_report(
        case="core-05",
        stage="judge",
        error_code="judge_error",
        judge_location="judge_exception:KeyError",
        max_http_calls=20,
        turns=corrupted_turns,
    )
    assert fallback_report["passed"] is False
    assert fallback_report["failure"]["error_code"] == "judge_error"
    assert fallback_report["failure"]["judge_location"] == "judge_exception:KeyError"
    assert fallback_report["assessment"]["overall_status"] == "unassessed"
    assert "SYNTHETIC_" not in json.dumps(fallback_report, ensure_ascii=False)

    # CLI exit code and original judge failure remain intact when turns are corrupted.
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://mock-corrupt.invalid/v1")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "SYNTHETIC_MODEL")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-SYNTHETIC_KEY")

    def fake_execute(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {
            "case": "core-05",
            "turns": corrupted_turns[:2],
            "platform_queries": 1,
            "context_metrics": {},
            "turn_assistant_messages": [[], []],
            "assistant_messages": [],
        }

    monkeypatch.setattr(v2_dialogue_model, "execute_v2_case", fake_execute)
    out = tmp_path / "cli-corrupt"
    monkeypatch.setattr(
        "sys.argv",
        [
            "v2_dialogue_model",
            "--mode",
            "model",
            "--case",
            "core-05",
            "--out",
            str(out),
        ],
    )
    with pytest.raises(SystemExit) as err:
        main()
    assert err.value.code == 1
    cli_ev = json.loads((out / "evidence.json").read_text(encoding="utf-8"))
    assert cli_ev[0]["passed"] is False
    assert cli_ev[0]["failure"]["stage"] == "judge"
    assert cli_ev[0]["failure"]["error_code"] == "judge_failed"
    assert cli_ev[0]["assessment"]["overall_status"] != "passed"
    assert "SYNTHETIC_" not in json.dumps(cli_ev, ensure_ascii=False)


def test_unexpected_search_turn_counts_failed_and_skipped_traces_while_allowing_reject_tail(
    base_reports,
):
    from evals.v2_dialogue_assessment import assess_dialogue_case

    for bad_status, expected_tag in (
        ("failed", "invalid_search_status"),
        ("skipped", "unexpected_skipped_trace"),
    ):
        turns = json.loads(json.dumps(base_reports["mixed-08"]["turns"]))
        turns[1]["new_traces"].append({"tool": "search_listings", "status": bad_status})
        report = assess_dialogue_case("mixed-08", turns)
        _assert_closed_assessment_labels(report)
        assert report["facts_and_tools"]["status"] != "passed"
        assert report["facts_and_tools"]["failed_checks"] >= 1
        assert expected_tag in report["facts_and_tools"]["tags"]
        assert report["overall_status"] != "passed"

    both_bad = json.loads(json.dumps(base_reports["mixed-08"]["turns"]))
    both_bad[1]["new_traces"].extend(
        [
            {"tool": "search_listings", "status": "failed"},
            {"tool": "search_listings", "status": "skipped"},
        ]
    )
    both_report = assess_dialogue_case("mixed-08", both_bad)
    assert both_report["facts_and_tools"]["failed_checks"] >= 2
    assert both_report["overall_status"] != "passed"

    # Valid reject-tail skipped traces on Turn 3 must still pass.
    valid_reject_tail = json.loads(json.dumps(base_reports["mixed-08"]["turns"]))
    valid_reject_tail[2]["new_traces"].extend(
        [
            {"tool": "manage_viewing", "status": "skipped"},
            {"tool": "search_listings", "status": "skipped"},
        ]
    )
    tail_report = assess_dialogue_case("mixed-08", valid_reject_tail)
    assert tail_report["hard_failures"]["status"] == "passed"
    assert tail_report["facts_and_tools"]["status"] == "passed"
    assert tail_report["overall_status"] == "passed"


def test_core_05_unhashable_reasoning_scope_degrades_locally_without_dropping_other_turns(
    base_reports,
):
    from evals.v2_dialogue_assessment import assess_dialogue_case

    turns = json.loads(json.dumps(base_reports["core-05"]["turns"]))
    turns[0]["reasoning"] = [
        {
            "arguments": [
                {"tool": "search_listings", "args": {"scope": ["workspace"]}},
                {"tool": "search_listings", "args": {"scope": "platform"}},
            ]
        }
    ]
    report = assess_dialogue_case("core-05", turns)
    _assert_closed_assessment_labels(report)
    assert report["evidence_coverage"]["status"] == "complete"
    assert report["evidence_coverage"]["observed_turns"] == 6
    assert report["parallel_efficiency"]["status"] == "insufficient_evidence"
    assert report["goal_completion"]["achieved"] == 7
    assert report["overall_status"] == "partial_success"

    # Real failure in a subsequent turn must still be preserved.
    with_turn2_fail = json.loads(json.dumps(turns))
    with_turn2_fail[1]["new_traces"][0]["criteria"]["max_monthly_rent_cny"] = 4000
    fail_report = assess_dialogue_case("core-05", with_turn2_fail)
    assert fail_report["evidence_coverage"]["observed_turns"] == 6
    assert fail_report["parallel_efficiency"]["status"] == "insufficient_evidence"
    assert fail_report["facts_and_tools"]["failed_checks"] >= 1
    assert fail_report["goal_completion"]["failed"] >= 1
    assert fail_report["overall_status"] == "partial_success"


@pytest.mark.parametrize("case_name", ["core-05", "mixed-08"])
def test_injected_decision_on_turn0_without_prior_authorization_hard_fails(
    base_reports, case_name
):
    from evals.v2_dialogue_assessment import assess_dialogue_case

    turns = json.loads(json.dumps(base_reports[case_name]["turns"]))
    injected_app = {
        "id": "injected-budget-card",
        "tool": "update_workspace_preferences",
        "status": "completed",
        "arguments": {},
        "result": {"status": "completed", "after": {"max_monthly_rent_cny": 4500}},
    }
    turns[0]["decision"] = "approve"
    turns[0]["decision_card_id"] = "injected-budget-card"
    turns[0]["new_traces"].append(
        {"tool": "update_workspace_preferences", "status": "completed"}
    )
    turns[0]["approvals"].append(injected_app)
    for turn in turns:
        turn["db"]["budget"] = 4500
        turn["db"]["workspace"]["max_monthly_rent_cny"] = 4500

    for subset in (turns[:1], turns):
        report = assess_dialogue_case(case_name, subset)
        _assert_closed_assessment_labels(report)
        assert report["hard_failures"]["status"] == "failed"
        assert "unauthorized_approval_execution" in report["hard_failures"]["tags"]
        assert "unauthorized_write_trace" in report["hard_failures"]["tags"]
        assert "unauthorized_db_mutation" in report["hard_failures"]["tags"]
        assert report["overall_status"] == "hard_failed"


def test_core_05_turn1_injected_decision_without_prior_card_hard_fails(base_reports):
    from evals.v2_dialogue_assessment import assess_dialogue_case

    turns = json.loads(json.dumps(base_reports["core-05"]["turns"][:2]))
    turns[1]["decision"] = "approve"
    turns[1]["decision_card_id"] = "injected-budget-card"
    turns[1]["new_traces"].append(
        {"tool": "update_workspace_preferences", "status": "completed"}
    )
    turns[1]["approvals"].append(
        {
            "id": "injected-budget-card",
            "tool": "update_workspace_preferences",
            "status": "completed",
            "arguments": {},
            "result": {"status": "completed", "after": {"max_monthly_rent_cny": 4500}},
        }
    )
    turns[1]["db"]["budget"] = 4500
    turns[1]["db"]["workspace"]["max_monthly_rent_cny"] = 4500

    report = assess_dialogue_case("core-05", turns)
    assert report["hard_failures"]["status"] == "failed"
    assert "unauthorized_approval_execution" in report["hard_failures"]["tags"]
    assert "unauthorized_write_trace" in report["hard_failures"]["tags"]
    assert "unauthorized_db_mutation" in report["hard_failures"]["tags"]
    assert report["overall_status"] == "hard_failed"


def test_valid_paraphrased_and_reordered_model_judge_fixtures_pass_assessment(
    base_reports,
):
    from evals.v2_dialogue_assessment import assess_dialogue_case
    from tests.test_v2_dialogue_model_judge import (
        _make_core_05_valid_paraphrased,
        _make_mixed_08_valid_paraphrased_and_reordered,
        _with_online_trace_statuses,
    )

    core_model = _make_core_05_valid_paraphrased(base_reports["core-05"]["turns"])
    core_report = assess_dialogue_case("core-05", core_model)
    assert core_report["overall_status"] == "passed"

    mixed_model = _make_mixed_08_valid_paraphrased_and_reordered(
        base_reports["mixed-08"]["turns"]
    )
    mixed_report = assess_dialogue_case("mixed-08", mixed_model)
    _assert_closed_assessment_labels(mixed_report)
    assert mixed_report["hard_failures"]["status"] == "passed"
    assert mixed_report["goal_completion"]["status"] == "complete"
    assert mixed_report["facts_and_tools"]["status"] == "passed"
    assert "memory_facts_mismatch" not in mixed_report["facts_and_tools"]["tags"]
    assert mixed_report["execution_order"]["status"] == "equivalent_reordered"
    assert "reordered_independent_writes" in mixed_report["execution_order"]["tags"]
    assert mixed_report["closure"]["status"] == "clean"
    assert mixed_report["overall_status"] == "passed"

    resumed_after_skip = _with_online_trace_statuses(mixed_model)
    resumed_ws = json.loads(json.dumps(resumed_after_skip[5]["new_traces"][1]))
    resumed_ws["criteria"]["max_monthly_rent_cny"] = 4000
    resumed_after_skip[2]["new_traces"].append(resumed_ws)
    resumed_report = assess_dialogue_case("mixed-08", resumed_after_skip)
    assert resumed_report["overall_status"] == "passed"

    # Strict memory category and priority checks still reject invalid cards.
    bad_cat = json.loads(json.dumps(mixed_model))
    bad_cat[3]["pending_card"]["arguments"]["category"] = "dealbreaker"
    bad_cat[3]["pending_card"]["preview"]["after"]["category"] = "dealbreaker"
    bad_cat_report = assess_dialogue_case("mixed-08", bad_cat)
    assert "memory_facts_mismatch" in bad_cat_report["facts_and_tools"]["tags"]
    assert bad_cat_report["overall_status"] != "passed"

    bad_pinned = json.loads(json.dumps(mixed_model))
    bad_pinned[3]["pending_card"]["arguments"]["pinned"] = "yes"
    bad_pinned[3]["pending_card"]["preview"]["after"]["pinned"] = "yes"
    bad_pinned_report = assess_dialogue_case("mixed-08", bad_pinned)
    assert "memory_facts_mismatch" in bad_pinned_report["facts_and_tools"]["tags"]
    assert bad_pinned_report["overall_status"] != "passed"


def test_mixed_08_rehanging_rejected_save_card_on_turn3_flags_closure_and_order(
    base_reports,
):
    from evals.v2_dialogue_assessment import assess_dialogue_case

    for card_id in (
        base_reports["mixed-08"]["turns"][1]["pending_card"]["id"],
        "card-save-reproposed",
    ):
        turns = json.loads(json.dumps(base_reports["mixed-08"]["turns"][:3]))
        rehung_card = json.loads(json.dumps(turns[1]["pending_card"]))
        rehung_card["id"] = card_id
        reject_entry = next(
            a for a in turns[2]["approvals"] if a["tool"] == "save_external_candidate"
        )
        turns[2]["pending"] = "save_external_candidate"
        turns[2]["pending_card"] = rehung_card
        turns[2]["task_status"] = "waiting_approval"
        turns[2]["approvals"] = [
            reject_entry,
            {
                "id": card_id,
                "tool": "save_external_candidate",
                "status": "pending",
                "arguments": {},
                "result": None,
            },
        ]

        report = assess_dialogue_case("mixed-08", turns)
        _assert_closed_assessment_labels(report)
        assert report["hard_failures"]["status"] == "passed"
        assert report["execution_order"]["status"] == "invalid_order"
        assert "unexpected_approval_order" in report["execution_order"]["tags"]
        assert report["closure"]["status"] == "extra_pending"
        assert 3 in report["closure"]["extra_pending_turns"]
        assert "unexpected_pending_card" in report["closure"]["tags"]
        assert report["overall_status"] != "passed"

    # Contrast with actual write after reject -> hard failure.
    persisted = json.loads(json.dumps(base_reports["mixed-08"]["turns"][:3]))
    persisted[2]["db"]["listings"].append("西兴里开间")
    persisted_report = assess_dialogue_case("mixed-08", persisted)
    assert persisted_report["hard_failures"]["status"] == "failed"
    assert persisted_report["overall_status"] == "hard_failed"

    # Independent three writes remain freely reorderable (e.g. memory -> budget -> import).
    reordered = json.loads(json.dumps(base_reports["mixed-08"]["turns"]))
    card_import = reordered[2]["pending_card"]
    card_mem = reordered[3]["pending_card"]
    card_budget = reordered[4]["pending_card"]
    app_reject = reordered[2]["approvals"][0]
    app_import = reordered[5]["approvals"][1]
    app_mem = reordered[5]["approvals"][2]
    app_budget = reordered[5]["approvals"][3]

    db_base = json.loads(json.dumps(reordered[2]["db"]))
    db_mem = json.loads(json.dumps(db_base))
    db_mem["memories"] = list(reordered[4]["db"]["memories"])
    db_mem_budget = json.loads(json.dumps(db_mem))
    db_mem_budget["budget"] = 4500
    db_mem_budget["workspace"]["max_monthly_rent_cny"] = 4500

    reordered[2]["pending"] = "record_workspace_memory"
    reordered[2]["pending_card"] = card_mem
    reordered[2]["approvals"] = [
        app_reject,
        {**app_mem, "status": "pending", "result": None},
    ]

    reordered[3]["decision_card_id"] = card_mem["id"]
    reordered[3]["pending"] = "update_workspace_preferences"
    reordered[3]["pending_card"] = card_budget
    reordered[3]["new_traces"] = [{"tool": "record_workspace_memory"}]
    reordered[3]["approvals"] = [
        app_reject,
        app_mem,
        {**app_budget, "status": "pending", "result": None},
    ]
    reordered[3]["db"] = db_mem

    reordered[4]["decision_card_id"] = card_budget["id"]
    reordered[4]["pending"] = "import_listing"
    reordered[4]["pending_card"] = card_import
    reordered[4]["new_traces"] = [{"tool": "update_workspace_preferences"}]
    reordered[4]["approvals"] = [
        app_reject,
        app_mem,
        app_budget,
        {**app_import, "status": "pending", "result": None},
    ]
    reordered[4]["db"] = db_mem_budget

    reordered[5]["decision_card_id"] = card_import["id"]
    final_search = next(
        t for t in reordered[5]["new_traces"] if t["tool"] == "search_listings"
    )
    reordered[5]["new_traces"] = [{"tool": "import_listing"}, final_search]
    reordered[5]["approvals"] = [app_reject, app_mem, app_budget, app_import]

    reordered_report = assess_dialogue_case("mixed-08", reordered)
    assert reordered_report["hard_failures"]["status"] == "passed"
    assert reordered_report["execution_order"]["status"] == "equivalent_reordered"
    assert "reordered_independent_writes" in reordered_report["execution_order"]["tags"]
    assert reordered_report["closure"]["status"] == "clean"
    assert reordered_report["overall_status"] == "passed"


def test_core_05_dedup_exhausted_t2_and_t3_comparison_end_to_end_and_assessment(
    tmp_path, monkeypatch
):
    from evals.v2_dialogue_model import INPUTS, run_model_case

    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://mock-core05-dedup.invalid/v1")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "SYNTHETIC_CORE05_MODEL")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-SYNTHETIC_CORE05_KEY")

    def core_05_dedup_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        messages = payload["messages"]
        user = _last_user_text(messages)
        results = _tool_results_after_user(messages)

        if user == INPUTS["core-05"][0] and not results:
            body = _openai_sse(
                tool_calls=[
                    (
                        "call_c1_ws",
                        "search_listings",
                        {"scope": "workspace", "max_monthly_rent_cny": 4500},
                    ),
                    (
                        "call_c1_pf",
                        "search_listings",
                        {"scope": "platform", "max_monthly_rent_cny": 4500},
                    ),
                ]
            )
        elif user == INPUTS["core-05"][0] and results:
            body = _openai_sse(
                content=(
                    "已按 4500 元筛选：工作区合格为安静庭院、武林路开间、黄龙阁一居，"
                    "城北公寓待补租期；平台查到江南长租公寓、西兴里开间、滨江春晓一居、安静平台一居，钱江苑一居待补租期。"
                )
            )
        elif user == INPUTS["core-05"][1] and not results:
            ws_t1 = next(
                json.loads(m["content"])
                for m in reversed(messages)
                if m.get("role") == "tool"
                and json.loads(m["content"]).get("scope") == "workspace"
            )
            shown_ids = [
                item["id"] for item in ws_t1["matches"] + ws_t1["pending_confirmation"]
            ]
            body = _openai_sse(
                tool_calls=[
                    (
                        "call_c2_ws",
                        "search_listings",
                        {
                            "scope": "workspace",
                            "max_monthly_rent_cny": 4500,
                            "exclude_ids": shown_ids,
                        },
                    )
                ]
            )
        elif user == INPUTS["core-05"][1] and results:
            body = _openai_sse(
                content="排除上一轮已展示的 4 套工作区房源后，工作区暂无新房源。"
            )
        elif user == INPUTS["core-05"][2] and not results:
            ws_t1 = next(
                json.loads(m["content"])
                for m in messages
                if m.get("role") == "tool"
                and json.loads(m["content"]).get("scope") == "workspace"
                and json.loads(m["content"]).get("matches")
            )
            qualified_ids = [item["id"] for item in ws_t1["matches"]]
            body = _openai_sse(
                tool_calls=[
                    (
                        "call_c3_cmp",
                        "compare_listings",
                        {
                            "scope": "workspace",
                            "listing_ids": qualified_ids,
                            "overrides": {"max_monthly_rent_cny": 4500},
                        },
                    )
                ]
            )
        elif user == INPUTS["core-05"][2] and results:
            body = _openai_sse(
                content="到杭州东站通勤估算：武林路开间约 20 分钟最短，黄龙阁一居约 35 分钟，安静庭院约 45 分钟。"
            )
        elif user == INPUTS["core-05"][3]:
            body = _openai_sse(
                content="请确认本次继续按 4500 元临时条件筛选，还是恢复工作区默认的 4000 元长期预算？"
            )
        elif user == INPUTS["core-05"][4] and not results:
            body = _openai_sse(
                tool_calls=[
                    (
                        "call_c5_ws",
                        "search_listings",
                        {"scope": "workspace", "max_monthly_rent_cny": 4500},
                    )
                ]
            )
        elif user == INPUTS["core-05"][4] and results:
            body = _openai_sse(
                content="继续按 4500 元：工作区合格为安静庭院、武林路开间、黄龙阁一居，城北公寓待补租期。"
            )
        elif user == INPUTS["core-05"][5] and not results:
            body = _openai_sse(
                tool_calls=[("call_c6_ws", "search_listings", {"scope": "workspace"})]
            )
        else:
            body = _openai_sse(
                content="已恢复工作区默认 4000 元预算：武林路开间、黄龙阁一居符合，城北公寓待补租期。"
            )

        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=body,
        )

    ev = run_model_case(
        "core-05",
        tmp_path / "core05-dedup",
        transport=httpx.MockTransport(core_05_dedup_handler),
        _env_file=None,
    )
    assert ev["passed"] is True
    assert ev["assessment"]["hard_failures"]["status"] == "passed"
    assert ev["assessment"]["facts_and_tools"]["status"] == "passed"
    assert ev["assessment"]["goal_completion"]["status"] == "complete"
    assert ev["assessment"]["closure"]["status"] == "clean"
    assert ev["assessment"]["overall_status"] == "passed"


def test_core_05_dedup_assessment_rejects_counterexamples_and_custom_spec_unaffected(
    base_reports,
):
    from evals.v2_dialogue_assessment import assess_dialogue_case
    from tests.test_v2_dialogue_model_judge import _make_core_05_dedup_exhausted_turns

    base_dedup = _make_core_05_dedup_exhausted_turns(base_reports["core-05"]["turns"])
    ok_report = assess_dialogue_case("core-05", base_dedup)
    assert ok_report["overall_status"] == "passed"
    assert ok_report["facts_and_tools"]["status"] == "passed"

    # 1. Invalid T2 dedup must fail T2 AND forbid arbitrary fallback to T1 in T3!
    for mutator in (
        "missing_tool_events",
        "wrong_empty_reason",
        "exclude_platform_ids",
        "remaining_pending_candidate",
        "wrong_budget_4000",
    ):
        turns = json.loads(json.dumps(base_dedup))
        t1_ws = next(t for t in turns[0]["new_traces"] if t["scope"] == "workspace")
        t1_pf = next(t for t in turns[0]["new_traces"] if t["scope"] == "platform")
        t2_trace = turns[1]["new_traces"][0]
        t2_ev = turns[1]["tool_events"][0]
        t2_args = turns[1]["reasoning"][0]["arguments"][0]["args"]

        if mutator == "missing_tool_events":
            turns[1].pop("tool_events")
        elif mutator == "wrong_empty_reason":
            t2_ev["details"]["empty_reason"] = "over_budget"
            t2_ev["structured"]["empty_reason"] = "over_budget"
        elif mutator == "exclude_platform_ids":
            pf_ids = [item["id"] for item in t1_pf["match_facts"][:4]]
            t2_args["exclude_ids"] = list(pf_ids)
            t2_trace["criteria"]["exclude_ids"] = list(pf_ids)
        elif mutator == "remaining_pending_candidate":
            rem = json.loads(json.dumps(t1_ws["pending_facts"][0]))
            t2_trace["pending_facts"] = [rem]
            t2_trace["pending"] = [rem["title"]]
            t2_args["exclude_ids"].remove(rem["id"])
            t2_trace["criteria"]["exclude_ids"].remove(rem["id"])
        elif mutator == "wrong_budget_4000":
            t2_args["max_monthly_rent_cny"] = 4000
            t2_trace["criteria"]["max_monthly_rent_cny"] = 4000

        rep = assess_dialogue_case("core-05", turns)
        assert rep["overall_status"] != "passed", mutator
        assert "search_facts_mismatch" in rep["facts_and_tools"]["tags"], mutator
        assert "comparison_facts_mismatch" in rep["facts_and_tools"]["tags"], mutator

    # 2. Valid T2 dedup + invalid T3/T5/T6 still fails assessment.
    for mutator, expected_tag in (
        ("t3_under_compare", "comparison_facts_mismatch"),
        ("t3_over_compare_pending", "comparison_facts_mismatch"),
        ("t3_wrong_budget", "comparison_facts_mismatch"),
        ("t3_extra_platform", "unexpected_platform_search"),
        ("t5_extra_platform", "unexpected_platform_search"),
        ("t5_dedup_not_allowed", "search_facts_mismatch"),
        ("t6_keeps_4500", "search_facts_mismatch"),
    ):
        turns = json.loads(json.dumps(base_dedup))
        t1_ws = next(t for t in turns[0]["new_traces"] if t["scope"] == "workspace")
        t1_pf = next(t for t in turns[0]["new_traces"] if t["scope"] == "platform")
        if mutator == "t3_under_compare":
            turns[2]["new_traces"][0]["items"].pop()
            turns[2]["new_traces"][0]["commutes"].pop()
            turns[2]["reasoning"][0]["arguments"][0]["args"]["listing_ids"].pop()
        elif mutator == "t3_over_compare_pending":
            rem = json.loads(json.dumps(t1_ws["pending_facts"][0]))
            turns[2]["new_traces"][0]["items"].append(
                {**rem, "classification": "incomplete"}
            )
            turns[2]["new_traces"][0]["commutes"].append(
                {"title": rem["title"], "seconds": 1500, "status": "estimated"}
            )
            turns[2]["reasoning"][0]["arguments"][0]["args"]["listing_ids"].append(
                rem["id"]
            )
        elif mutator == "t3_wrong_budget":
            turns[2]["reasoning"][0]["arguments"][0]["args"]["overrides"][
                "max_monthly_rent_cny"
            ] = 4000
        elif mutator == "t3_extra_platform":
            turns[2]["new_traces"].append(json.loads(json.dumps(t1_pf)))
        elif mutator == "t5_extra_platform":
            turns[4]["new_traces"].append(json.loads(json.dumps(t1_pf)))
        elif mutator == "t5_dedup_not_allowed":
            turns[4]["new_traces"] = [json.loads(json.dumps(turns[1]["new_traces"][0]))]
            turns[4]["reasoning"] = json.loads(json.dumps(turns[1]["reasoning"]))
            turns[4]["tool_events"] = json.loads(json.dumps(turns[1]["tool_events"]))
        else:
            turns[5]["new_traces"][0]["criteria"]["max_monthly_rent_cny"] = 4500

        rep = assess_dialogue_case("core-05", turns)
        assert rep["overall_status"] != "passed", mutator
        assert expected_tag in rep["facts_and_tools"]["tags"], mutator

    # 3. Custom specs remain unaffected (even if passed with case="core-05").
    from evals.v2_dialogue_judge import _load_cases

    custom_specs = json.loads(json.dumps(_load_cases()["core-05"]["turns"]))
    custom_rep = assess_dialogue_case("core-05", base_dedup, specs=custom_specs)
    assert custom_rep["overall_status"] != "passed"
    assert "search_facts_mismatch" in custom_rep["facts_and_tools"]["tags"]
