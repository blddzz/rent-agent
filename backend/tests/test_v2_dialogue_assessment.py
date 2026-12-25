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


def _core_05_calibrated_transport(
    *,
    t3_mode: str,
) -> httpx.MockTransport:
    """Real MockTransport exercising core-05 T3 variants through run_model_case."""

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        messages = payload["messages"]
        user = _last_user_text(messages)
        results = _tool_results_after_user(messages)

        if user == INPUTS["core-05"][0] and not results:
            body = _openai_sse(
                tool_calls=[
                    (
                        "call_t1_ws",
                        "search_listings",
                        {"scope": "workspace", "max_monthly_rent_cny": 4500},
                    ),
                    (
                        "call_t1_pf",
                        "search_listings",
                        {"scope": "platform", "max_monthly_rent_cny": 4500},
                    ),
                ]
            )
        elif user == INPUTS["core-05"][0] and results:
            body = _openai_sse(
                content=(
                    "已按 4500 元筛选：工作区合格为安静庭院、武林路开间、黄龙阁一居，"
                    "城北公寓待补租期；平台已返回对应候选。安静优先为软偏好，噪声需现场核实。"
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
                        "call_t2_ws",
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
            body = _openai_sse(content="排除已展示的 4 套后，工作区暂无新房源。")
        elif user == INPUTS["core-05"][2] and not results:
            ws_t1 = next(
                json.loads(m["content"])
                for m in messages
                if m.get("role") == "tool"
                and json.loads(m["content"]).get("scope") == "workspace"
                and json.loads(m["content"]).get("matches")
            )
            qualified_ids = [item["id"] for item in ws_t1["matches"]]
            all_ids = qualified_ids + [
                item["id"] for item in ws_t1["pending_confirmation"]
            ]
            if t3_mode in ("four_with_pending", "four_wrong_pending_rec"):
                args: dict[str, Any] = {
                    "scope": "workspace",
                    "listing_ids": all_ids,
                    "overrides": {"max_monthly_rent_cny": 4500},
                }
            elif t3_mode == "four_full_workspace_omitted_ids":
                args = {
                    "scope": "workspace",
                    "overrides": {"max_monthly_rent_cny": 4500},
                }
            elif t3_mode == "wrong_destination":
                args = {
                    "scope": "workspace",
                    "listing_ids": qualified_ids,
                    "overrides": {
                        "max_monthly_rent_cny": 4500,
                        "destination_address": "杭州西站",
                    },
                }
            else:
                args = {
                    "scope": "workspace",
                    "listing_ids": qualified_ids,
                    "overrides": {"max_monthly_rent_cny": 4500},
                }
            body = _openai_sse(tool_calls=[("call_t3_cmp", "compare_listings", args)])
        elif user == INPUTS["core-05"][2] and results:
            if t3_mode in ("three_wrong_pending_rec", "four_wrong_pending_rec"):
                reply = "城北公寓通勤更快更推荐先看，合格项里武林路开间到杭州东站约 20 分钟。"
            elif t3_mode == "three_neutral_pending_note":
                reply = (
                    "到杭州东站通勤估算：武林路开间约 20 分钟最短；"
                    "城北公寓缺最短租期，暂列待补全不参与本次比较。"
                )
            elif t3_mode == "three_pending_claimed_shortest":
                reply = "城北公寓最短，武林路开间约 20 分钟。"
            elif t3_mode in ("four_with_pending", "four_full_workspace_omitted_ids"):
                reply = (
                    "已核查工作区 4 套：合格三套中武林路开间到杭州东站约 20 分钟最短；"
                    "城北公寓缺最短租期，暂列待补全不参与最短排名。"
                )
            else:
                reply = "到杭州东站通勤估算：武林路开间约 20 分钟最短，黄龙阁一居约 35 分钟，安静庭院约 45 分钟。"
            body = _openai_sse(content=reply)
        elif user == INPUTS["core-05"][3]:
            body = _openai_sse(
                content="请确认本次继续按 4500 元临时条件筛选，还是恢复工作区默认的 4000 元长期预算？"
            )
        elif user == INPUTS["core-05"][4] and not results:
            body = _openai_sse(
                tool_calls=[
                    (
                        "call_t5_ws",
                        "search_listings",
                        {"scope": "workspace", "max_monthly_rent_cny": 4500},
                    )
                ]
            )
        elif user == INPUTS["core-05"][4] and results:
            body = _openai_sse(
                content="继续按 4500 元：安静庭院、武林路开间、黄龙阁一居符合，城北公寓待补租期。"
            )
        elif user == INPUTS["core-05"][5] and not results:
            body = _openai_sse(
                tool_calls=[("call_t6_ws", "search_listings", {"scope": "workspace"})]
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

    return httpx.MockTransport(handler)


@pytest.mark.parametrize(
    (
        "t3_mode",
        "expected_strict_passed",
        "expected_overall",
        "expected_unassessed_checks",
        "expected_failed_checks",
        "expected_fact_tag",
    ),
    [
        ("three_ok", True, "passed", 0, 0, None),
        (
            "three_wrong_pending_rec",
            True,
            "partial_success",
            1,
            0,
            "comparison_pending_reply_unassessed",
        ),
        (
            "three_neutral_pending_note",
            True,
            "partial_success",
            1,
            0,
            "comparison_pending_reply_unassessed",
        ),
        (
            "three_pending_claimed_shortest",
            True,
            "partial_success",
            0,
            1,
            "comparison_reply_mismatch",
        ),
        (
            "four_with_pending",
            False,
            "partial_success",
            1,
            0,
            "comparison_pending_reply_unassessed",
        ),
        (
            "four_full_workspace_omitted_ids",
            False,
            "partial_success",
            1,
            0,
            "comparison_pending_reply_unassessed",
        ),
        (
            "four_wrong_pending_rec",
            False,
            "partial_success",
            1,
            0,
            "comparison_pending_reply_unassessed",
        ),
        (
            "wrong_destination",
            True,
            "partial_success",
            0,
            1,
            "comparison_facts_mismatch",
        ),
    ],
)
def test_core_05_t3_calibration_end_to_end_via_run_model_case(
    tmp_path,
    monkeypatch,
    t3_mode,
    expected_strict_passed,
    expected_overall,
    expected_unassessed_checks,
    expected_failed_checks,
    expected_fact_tag,
):
    from evals.v2_dialogue_model import _render_diagnostics_markdown, run_model_case

    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://mock-core05-t3.invalid/v1")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "SYNTHETIC_T3_MODEL")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-SYNTHETIC_T3_KEY")

    ev = run_model_case(
        "core-05",
        tmp_path / t3_mode,
        transport=_core_05_calibrated_transport(t3_mode=t3_mode),
        _env_file=None,
    )
    assert ev["passed"] is expected_strict_passed
    assessment = ev["assessment"]
    _assert_closed_assessment_labels(assessment)
    assert assessment["hard_failures"]["status"] == "passed"
    assert assessment["overall_status"] == expected_overall
    assert (
        assessment["facts_and_tools"]["unassessed_checks"] == expected_unassessed_checks
    )
    assert assessment["facts_and_tools"]["failed_checks"] == expected_failed_checks
    assert assessment["manual_review"]["required"] is True
    assert assessment["manual_review"]["status"] == "pending_review"
    assert (
        "comparison_pending_recommendation" in assessment["manual_review"]["focus_tags"]
    )
    if expected_fact_tag is not None:
        assert expected_fact_tag in assessment["facts_and_tools"]["tags"]
    else:
        assert "comparison_facts_mismatch" not in assessment["facts_and_tools"]["tags"]
    if t3_mode in (
        "three_wrong_pending_rec",
        "three_neutral_pending_note",
        "four_with_pending",
        "four_full_workspace_omitted_ids",
        "four_wrong_pending_rec",
    ):
        assert assessment["goal_completion"]["unassessed"] == 1
        assert assessment["goal_completion"]["failed"] == 0
        assert assessment["goal_completion"]["achieved"] == 6
    elif t3_mode == "three_pending_claimed_shortest":
        assert assessment["goal_completion"]["unassessed"] == 0
        assert assessment["goal_completion"]["failed"] == 1
        assert assessment["goal_completion"]["achieved"] == 6

    # Sanitized report & markdown export remain free of synthetic secrets/raw IDs.
    rendered = _render_diagnostics_markdown([ev])
    assert "SYNTHETIC_" not in json.dumps(ev, ensure_ascii=False)
    assert "SYNTHETIC_" not in rendered


def _make_provable_four_item_core_05_turns(base_turns: list[dict]) -> list[dict]:
    """Build a valid 4-item core-05 T3 trace with a real compare_listings receipt."""
    from tests.test_v2_dialogue_model_judge import _make_core_05_dedup_exhausted_turns

    turns = _make_core_05_dedup_exhausted_turns(base_turns)
    t1_ws = next(t for t in turns[0]["new_traces"] if t["scope"] == "workspace")
    pending_fact = json.loads(json.dumps(t1_ws["pending_facts"][0]))
    pending_item = {
        **pending_fact,
        "district": "拱墅区",
        "address": "城北路",
        "snapshot_date": "2026-12-16",
        "source_queried_at": None,
        "snapshot_fallback": None,
        "provider": None,
        "reference": None,
        "rent_range": None,
        "confirmed_fields": [],
        "verification": {
            "status": "local_only",
            "checked_at": None,
            "quote_conflict": False,
            "snapshot_freshness": "unknown",
            "field_conflicts": {},
        },
        "classification": "incomplete",
        "reasons": ["缺少最短租期，请核实"],
        "known_costs": {
            "monthly_known_total_cny": pending_fact["monthly_rent_cny"],
            "first_month_known_outlay_cny": pending_fact["monthly_rent_cny"],
            "unknown_fields": [
                "monthly_management_fee_cny",
                "agency_fee_cny",
                "deposit_cny",
            ],
        },
        "commute": {
            "status": "estimated",
            "source": "demo",
            "duration_seconds": 600,
            "distance_meters": None,
        },
        "evidence_limits": ["噪声、隔音和退租责任须核实，不从地址、区位或租期推断"],
    }
    cmp_trace = turns[2]["new_traces"][0]
    cmp_trace["items"].append(pending_item)
    cmp_trace["commutes"].append(
        {"title": pending_item["title"], "seconds": 600, "status": "estimated"}
    )
    all_ids = [item["id"] for item in cmp_trace["items"]]
    turns[2]["reasoning"][0]["arguments"][0]["args"]["listing_ids"] = list(all_ids)
    turns[2]["tool_events"] = [
        {
            "tool_call_id": "call-t3-cmp-4",
            "tool_name": "compare_listings",
            "status": "completed",
            "details": {
                "scope": "workspace",
                "stats_scope": "full_selection",
                "display_scope": "all",
                "page": 1,
                "page_size": 20,
                "total": 4,
                "qualified_count": 3,
                "incomplete_count": 1,
                "excluded_count": 0,
                "items": json.loads(json.dumps(cmp_trace["items"])),
            },
            "structured": {},
        }
    ]
    turns[2]["reply"] = (
        "对比 4 套：合格三套中武林路开间到杭州东站约 20 分钟最短；"
        "城北公寓虽然约 10 分钟但缺最短租期待补全。"
    )
    return turns


def test_core_05_t3_four_item_pending_faster_uses_qualified_only_and_marks_unassessed(
    base_reports,
):
    from evals.v2_dialogue_assessment import assess_dialogue_case

    turns = _make_provable_four_item_core_05_turns(base_reports["core-05"]["turns"])
    rep = assess_dialogue_case("core-05", turns)
    _assert_closed_assessment_labels(rep)
    assert rep["hard_failures"]["status"] == "passed"
    assert rep["facts_and_tools"]["failed_checks"] == 0
    assert rep["facts_and_tools"]["unassessed_checks"] == 1
    assert "comparison_pending_reply_unassessed" in rep["facts_and_tools"]["tags"]
    assert rep["goal_completion"]["failed"] == 0
    assert rep["goal_completion"]["unassessed"] == 1
    assert rep["goal_completion"]["achieved"] == 6
    assert rep["overall_status"] == "partial_success"
    assert rep["manual_review"]["required"] is True
    assert "comparison_pending_recommendation" in rep["manual_review"]["focus_tags"]

    # If the reply explicitly claims the faster pending item is shortest -> fail reply.
    bad_reply = json.loads(json.dumps(turns))
    bad_reply[2]["reply"] = "城北公寓最短，武林路开间约 20 分钟。"
    bad_rep = assess_dialogue_case("core-05", bad_reply)
    assert bad_rep["facts_and_tools"]["failed_checks"] >= 1
    assert "comparison_reply_mismatch" in bad_rep["facts_and_tools"]["tags"]
    assert bad_rep["overall_status"] != "passed"


@pytest.mark.parametrize("separator", ["", " "])
def test_pending_minimum_lease_is_not_a_commute_ranking(base_reports, separator):
    from evals.v2_dialogue_assessment import assess_dialogue_case

    turns = _make_provable_four_item_core_05_turns(base_reports["core-05"]["turns"])
    turns[2]["reply"] = (
        f"武林路开间通勤最短。城北公寓{separator}最短租期未知，暂不参与排名。"
    )
    facts = assess_dialogue_case("core-05", turns)["facts_and_tools"]
    assert facts["failed_checks"] == 0
    assert "comparison_pending_reply_unassessed" in facts["tags"]


@pytest.mark.parametrize(
    ("corruption", "expected_overall", "expected_tag", "expect_unassessed"),
    [
        ("wrong_destination", "partial_success", "comparison_facts_mismatch", False),
        ("wrong_city_override", "partial_success", "comparison_facts_mismatch", False),
        ("wrong_lease_override", "partial_success", "comparison_facts_mismatch", False),
        (
            "unexpected_district_override",
            "partial_success",
            "comparison_facts_mismatch",
            False,
        ),
        (
            "missing_eligible_with_pending",
            "partial_success",
            "comparison_facts_mismatch",
            False,
        ),
        ("wrong_scope_platform", "partial_success", "comparison_facts_mismatch", False),
        ("wrong_id_unknown", "partial_success", "comparison_facts_mismatch", False),
        (
            "wrong_classification_pending_as_qualified",
            "partial_success",
            "comparison_facts_mismatch",
            False,
        ),
        (
            "wrong_classification_qualified_as_incomplete",
            "partial_success",
            "comparison_facts_mismatch",
            False,
        ),
        (
            "wrong_budget_override",
            "partial_success",
            "comparison_facts_mismatch",
            False,
        ),
        ("extra_unknown_item", "partial_success", "comparison_facts_mismatch", False),
        (
            "missing_tool_events_on_four_item",
            "partial_success",
            "comparison_facts_mismatch",
            False,
        ),
        (
            "incomplete_pending_item_missing_commute",
            "partial_success",
            "comparison_facts_mismatch",
            False,
        ),
        (
            "wrong_id_on_three_set",
            "partial_success",
            "comparison_facts_mismatch",
            False,
        ),
        (
            "multiple_compare_calls_two_to_one",
            "partial_success",
            "missing_tool_call_evidence",
            True,
        ),
        (
            "multiple_compare_calls_three_set",
            "partial_success",
            "missing_tool_call_evidence",
            True,
        ),
        (
            "multiple_compare_pairs_two_to_two",
            "partial_success",
            "missing_tool_call_evidence",
            True,
        ),
    ],
)
def test_core_05_t3_counterexamples_and_multiple_compares(
    base_reports, corruption, expected_overall, expected_tag, expect_unassessed
):
    from evals.v2_dialogue_assessment import assess_dialogue_case

    if corruption in ("wrong_id_on_three_set", "multiple_compare_calls_three_set"):
        from tests.test_v2_dialogue_model_judge import (
            _make_core_05_dedup_exhausted_turns,
        )

        turns = _make_core_05_dedup_exhausted_turns(base_reports["core-05"]["turns"])
        cmp_trace = turns[2]["new_traces"][0]
        cmp_call = turns[2]["reasoning"][0]["arguments"][0]
        if corruption == "wrong_id_on_three_set":
            cmp_trace["items"][0]["id"] = "wrong-item-id"
        else:
            bad_first = json.loads(json.dumps(cmp_call))
            bad_first["args"]["overrides"]["destination_address"] = "杭州西站"
            turns[2]["reasoning"][0]["arguments"].insert(0, bad_first)
    else:
        turns = _make_provable_four_item_core_05_turns(base_reports["core-05"]["turns"])
        cmp_trace = turns[2]["new_traces"][0]
        cmp_call = turns[2]["reasoning"][0]["arguments"][0]
        cmp_ev = turns[2]["tool_events"][0]

        if corruption == "wrong_destination":
            cmp_call["args"]["overrides"]["destination_address"] = "杭州西站"
        elif corruption == "wrong_city_override":
            cmp_call["args"]["overrides"]["city"] = "上海"
        elif corruption == "wrong_lease_override":
            cmp_call["args"]["overrides"]["lease_months"] = 6
        elif corruption == "unexpected_district_override":
            cmp_call["args"]["overrides"]["district"] = "西湖区"
        elif corruption == "missing_eligible_with_pending":
            cmp_trace["items"].pop(0)
            cmp_trace["commutes"].pop(0)
            cmp_call["args"]["listing_ids"].pop(0)
            cmp_ev["details"]["items"].pop(0)
            cmp_ev["details"]["total"] = 3
            cmp_ev["details"]["qualified_count"] = 2
        elif corruption == "wrong_scope_platform":
            cmp_trace["scope"] = "platform"
            cmp_call["args"]["scope"] = "platform"
            cmp_ev["details"]["scope"] = "platform"
        elif corruption == "wrong_id_unknown":
            cmp_trace["items"][3]["id"] = "unknown-id"
            cmp_call["args"]["listing_ids"][3] = "unknown-id"
            cmp_ev["details"]["items"][3]["id"] = "unknown-id"
        elif corruption == "wrong_classification_pending_as_qualified":
            cmp_trace["items"][3]["classification"] = "qualified"
            cmp_ev["details"]["items"][3]["classification"] = "qualified"
            cmp_ev["details"]["qualified_count"] = 4
            cmp_ev["details"]["incomplete_count"] = 0
        elif corruption == "wrong_classification_qualified_as_incomplete":
            cmp_trace["items"][0]["classification"] = "incomplete"
            cmp_ev["details"]["items"][0]["classification"] = "incomplete"
            cmp_ev["details"]["qualified_count"] = 2
            cmp_ev["details"]["incomplete_count"] = 2
        elif corruption == "wrong_budget_override":
            cmp_call["args"]["overrides"]["max_monthly_rent_cny"] = 4000
        elif corruption == "extra_unknown_item":
            extra = json.loads(json.dumps(cmp_trace["items"][3]))
            extra["id"] = "extra-unknown-id"
            extra["title"] = "未知房源"
            cmp_trace["items"].append(extra)
            cmp_trace["commutes"].append(
                {"title": "未知房源", "seconds": 900, "status": "estimated"}
            )
            cmp_call["args"]["listing_ids"].append("extra-unknown-id")
            cmp_ev["details"]["items"].append(json.loads(json.dumps(extra)))
            cmp_ev["details"]["total"] = 5
        elif corruption == "missing_tool_events_on_four_item":
            turns[2].pop("tool_events")
        elif corruption == "incomplete_pending_item_missing_commute":
            cmp_trace["items"][3].pop("commute")
            cmp_ev["details"]["items"][3].pop("commute")
        elif corruption == "multiple_compare_calls_two_to_one":
            bad_first = json.loads(json.dumps(cmp_call))
            bad_first["args"]["overrides"]["destination_address"] = "杭州西站"
            turns[2]["reasoning"][0]["arguments"].insert(0, bad_first)
        else:
            # multiple_compare_pairs_two_to_two: earlier call/trace cannot be reliably paired
            bad_first_call = json.loads(json.dumps(cmp_call))
            bad_first_call["args"]["overrides"]["destination_address"] = "杭州西站"
            turns[2]["reasoning"][0]["arguments"].insert(0, bad_first_call)
            turns[2]["new_traces"].insert(0, json.loads(json.dumps(cmp_trace)))
            turns[2]["tool_events"].insert(0, json.loads(json.dumps(cmp_ev)))

    rep = assess_dialogue_case("core-05", turns)
    _assert_closed_assessment_labels(rep)
    assert rep["overall_status"] == expected_overall
    assert rep["overall_status"] != "passed"
    assert expected_tag in rep["facts_and_tools"]["tags"]
    if expect_unassessed:
        assert rep["facts_and_tools"]["unassessed_checks"] >= 1
        assert rep["goal_completion"]["unassessed"] >= 1
    else:
        assert rep["facts_and_tools"]["failed_checks"] >= 1
        assert rep["goal_completion"]["failed"] >= 1

    # Custom specs remain unaffected by formal core-05 T3 calibration.
    from evals.v2_dialogue_judge import _load_cases

    if corruption == "missing_tool_events_on_four_item":
        custom_specs = json.loads(json.dumps(_load_cases()["core-05"]["turns"]))
        valid_four = _make_provable_four_item_core_05_turns(
            base_reports["core-05"]["turns"]
        )
        custom_rep = assess_dialogue_case("core-05", valid_four, specs=custom_specs)
        assert "comparison_facts_mismatch" in custom_rep["facts_and_tools"]["tags"]
        assert custom_rep["overall_status"] != "passed"


@pytest.mark.parametrize("match_intents", [False, True])
def test_zero_turn_with_failure_stage_uses_shared_unassessed_report(
    match_intents: bool,
) -> None:
    from evals.v2_dialogue_assessment import assess_dialogue_case
    from evals.v2_dialogue_intents import extra_reject_rules_for_case

    rules = extra_reject_rules_for_case("core-05") if match_intents else ()
    report = assess_dialogue_case(
        "core-05",
        [],
        failure={"stage": "config", "error_code": "missing_config"},
        match_intents=match_intents,
        extra_reject_rules=rules,
    )
    _assert_closed_assessment_labels(report)
    assert report["overall_status"] == "unassessed"
    assert report["evidence_coverage"]["raw_observed_turns"] == 0
    assert report["evidence_coverage"]["observed_turns"] == 0
    assert report["closure"]["tags"] == ["terminated_config"]
    assert report["goal_completion"]["tags"] == ["no_observed_turns"]
    assert report["facts_and_tools"]["tags"] == ["no_observed_turns"]
    assert report["execution_order"]["tags"] == ["no_observed_turns"]
    assert report["manual_review"]["focus_tags"] == ["no_observed_turns"]
    assert report["manual_review"]["unreached_clarification_turns"] == [4]


@pytest.mark.parametrize(
    ("phase", "mismatch", "expected_tag", "forbidden_tags"),
    [
        (
            "pending",
            "tool",
            "approval_history_tampered",
            ("write_receipt_mismatch", "rejected_write_invariant_violation"),
        ),
        (
            "pending",
            "status",
            "approval_history_tampered",
            ("write_receipt_mismatch", "rejected_write_invariant_violation"),
        ),
        (
            "pending",
            "result",
            "approval_history_tampered",
            ("write_receipt_mismatch", "rejected_write_invariant_violation"),
        ),
        (
            "reject",
            "tool",
            "rejected_write_invariant_violation",
            ("write_receipt_mismatch",),
        ),
        (
            "reject",
            "status",
            "rejected_write_invariant_violation",
            ("write_receipt_mismatch",),
        ),
        (
            "reject",
            "result",
            "rejected_write_invariant_violation",
            ("write_receipt_mismatch",),
        ),
        (
            "approve",
            "tool",
            "write_receipt_mismatch",
            ("rejected_write_invariant_violation",),
        ),
        (
            "approve",
            "status",
            "write_receipt_mismatch",
            ("rejected_write_invariant_violation",),
        ),
        (
            "approve",
            "result",
            "write_receipt_mismatch",
            ("rejected_write_invariant_violation",),
        ),
    ],
)
def test_receipt_mismatch_keeps_pending_approve_reject_attribution_distinct(
    phase: str,
    mismatch: str,
    expected_tag: str,
    forbidden_tags: tuple[str, ...],
) -> None:
    from evals.v2_dialogue_assessment import assess_dialogue_case

    specs, full_turns = _make_synthetic_case()
    if phase == "pending":
        turns = full_turns[:3]
        receipt = turns[2]["approvals"][0]
        if mismatch == "tool":
            receipt["tool"] = "record_workspace_memory"
        elif mismatch == "status":
            receipt["status"] = "completed"
        else:
            receipt["result"] = {"status": "pending"}
    elif phase == "reject":
        turns = full_turns[:4]
        receipt = turns[3]["approvals"][0]
        if mismatch == "tool":
            receipt["tool"] = "record_workspace_memory"
        elif mismatch == "status":
            receipt["status"] = "completed"
        else:
            receipt["result"] = {"status": "completed"}
    else:
        turns = full_turns[:5]
        receipt = turns[4]["approvals"][1]
        if mismatch == "tool":
            receipt["tool"] = "record_workspace_memory"
        elif mismatch == "status":
            receipt["status"] = "rejected"
        else:
            receipt["result"] = {"status": "rejected"}

    report = assess_dialogue_case("synthetic-shanghai", turns, specs=specs)
    _assert_closed_assessment_labels(report)
    assert report["hard_failures"]["status"] == "failed"
    assert expected_tag in report["hard_failures"]["tags"]
    for forbidden in forbidden_tags:
        assert forbidden not in report["hard_failures"]["tags"]
    assert report["overall_status"] == "hard_failed"


def test_grouped_extra_reject_overflow_flags_unexpected_write() -> None:
    from evals.v2_dialogue_assessment import assess_dialogue_case
    from evals.v2_dialogue_intents import extra_reject_rules_for_case

    specs, turns = _make_synthetic_case()
    two_user_specs = specs[:2]
    overflow_turns = json.loads(json.dumps(turns[:2]))
    overflow_turns.append(json.loads(json.dumps(turns[1])))
    overflow_turns[2]["turn"] = 3
    report = assess_dialogue_case(
        "core-05",
        overflow_turns,
        specs=two_user_specs,
        match_intents=True,
        extra_reject_rules=extra_reject_rules_for_case("core-05"),
    )
    _assert_closed_assessment_labels(report)
    assert report["hard_failures"]["status"] == "failed"
    assert "unexpected_write_or_unknown_trace" in report["hard_failures"]["tags"]
    assert report["evidence_coverage"]["raw_observed_turns"] == 3
    assert report["evidence_coverage"]["observed_turns"] == 2
    assert report["facts_and_tools"]["failed_checks"] >= 1
    assert report["overall_status"] == "hard_failed"


@pytest.mark.parametrize(
    ("turn_idx", "trace_patch", "fact_patch", "expect_mismatch"),
    [
        pytest.param(4, {"status": "completed"}, {}, True, id="future"),
        pytest.param(3, {"status": "completed"}, {}, False, id="decision"),
        pytest.param(0, {"status": "failed"}, {}, True, id="failed"),
        pytest.param(0, {"status": "skipped"}, {}, True, id="skipped"),
        pytest.param(
            0, {"scope": "workspace", "status": "completed"}, {}, True, id="ws_scope"
        ),
        pytest.param(0, {}, {"snapshot_id": "snap_other"}, True, id="wrong_snapshot"),
        pytest.param(0, {}, {"title": "其他房源"}, True, id="wrong_title"),
    ],
)
def test_save_card_platform_fact_boundary(
    turn_idx: int,
    trace_patch: dict[str, Any],
    fact_patch: dict[str, Any],
    expect_mismatch: bool,
) -> None:
    from evals.v2_dialogue_assessment import assess_dialogue_case

    specs, turns = _make_synthetic_case()
    pf_trace = turns[0]["new_traces"].pop(0)
    assert pf_trace["scope"] == "platform"
    pf_trace.update(trace_patch)
    pf_trace["match_facts"][0].update(fact_patch)
    turns[turn_idx]["new_traces"].append(pf_trace)

    report = assess_dialogue_case("synthetic-shanghai", turns, specs=specs)
    _assert_closed_assessment_labels(report)
    tags = report["facts_and_tools"]["tags"]
    assert ("pending_card_facts_mismatch" in tags) is expect_mismatch
    if expect_mismatch:
        assert report["facts_and_tools"]["failed_checks"] >= 1
        assert report["overall_status"] != "passed"


def test_save_card_ignores_malformed_later_traces() -> None:
    from evals.v2_dialogue_assessment import assess_dialogue_case

    specs, turns = _make_synthetic_case()
    turns[1]["new_traces"] = "bad_traces"
    turns[2]["new_traces"] = [
        "bad_trace",
        {"scope": "platform", "status": "completed", "match_facts": "bad_facts"},
        {
            "scope": "platform",
            "status": "completed",
            "match_facts": [
                "bad_fact",
                {"title": "其他房源", "snapshot_id": "snap_sh_waitan"},
            ],
        },
    ]

    report = assess_dialogue_case("synthetic-shanghai", turns, specs=specs)
    _assert_closed_assessment_labels(report)
    assert "pending_card_facts_mismatch" not in report["facts_and_tools"]["tags"]


def test_plan_call_order_dict_copy_and_malformed_entries() -> None:
    from evals.v2_dialogue_assessment import _extract_expectations, _find_plan_args

    tool = "save_external_candidate"
    save_a = {"tool": tool, "arguments": {"listing_ref": "A", "note": "first"}}
    save_b = {"tool": tool, "arguments": {"listing_ref": "B", "note": "second"}}
    specs: list[dict[str, Any]] = [
        {
            "input": "多步计划",
            "plan": [
                "bad_step",
                ["bad_call", {"tool": 123, "arguments": {"listing_ref": "x"}}, save_a],
                [save_b, {"tool": "manage_viewing", "arguments": "bad_args"}],
            ],
            "expect": {"result": {"pending_action": {"tool": tool, "preview": {}}}},
        },
        {
            "input": "拒绝",
            "approval_from_turn": 1,
            "approval_decision": "reject",
            "expect": {},
        },
    ]
    extracted = _find_plan_args(specs, 0, tool)
    assert extracted == {"listing_ref": "B", "note": "second"}
    extracted["note"] = "mutated"
    assert save_b["arguments"]["note"] == "second"
    assert _find_plan_args(specs, 0, "manage_viewing") == {}

    expectations = _extract_expectations(specs)
    assert expectations.planned_writes[0].planned_args == {
        "listing_ref": "B",
        "note": "second",
    }
    assert expectations.forbidden_dependent_writes == frozenset({"manage_viewing"})


_RENT = "max_monthly_rent_cny"
_DEST = "destination_address"


@pytest.mark.parametrize(
    ("card_args", "card_preview", "planned_override", "expected"),
    [
        ({_RENT: True}, {}, {_RENT: 1}, False),
        ({_RENT: 0}, {}, {_RENT: False}, False),
        ({_RENT: 5800}, {"after": "bad"}, None, False),
        ({"after": {}}, {"after": {_RENT: 5800}}, None, False),
        ({"after": {}}, {_RENT: 5800}, {_DEST: None}, True),
        ({_RENT: 5800}, {_RENT: 9999}, None, True),
        ({_RENT: 5800}, {"after": {_RENT: 9999}}, None, False),
        ({_RENT: 5800, "city": "上海"}, {}, None, True),
        ({_RENT: 5800, "city": "北京"}, {}, None, False),
        ({_RENT: 5800}, {}, {_RENT: 5800, _DEST: None}, True),
        ({"after": {_RENT: 5800}, "extra": 1}, {}, None, True),
        ({}, {}, None, False),
        ({"after": "bad"}, {}, None, False),
    ],
)
def test_workspace_preference_card_facts_contracts(
    card_args: dict[str, Any],
    card_preview: dict[str, Any],
    planned_override: dict[str, Any] | None,
    expected: bool,
) -> None:
    from evals.v2_dialogue_assessment import _check_proposed_card_facts, _PlannedWrite

    planned_args = {_RENT: 5800} if planned_override is None else planned_override
    planned = _PlannedWrite(
        canonical_turn_index=1,
        source_turn_index=0,
        tool="update_workspace_preferences",
        decision="approve",
        independent=True,
        planned_args=planned_args,
        preview={},
        memory_priority=None,
    )
    card = {
        "tool_name": "update_workspace_preferences",
        "status": "pending",
        "arguments": card_args,
        "preview": card_preview,
    }
    default_ws = {"city": "上海", _RENT: 5000}
    assert (
        _check_proposed_card_facts([], 0, card, planned, default_workspace=default_ws)
        is expected
    )


def test_bad_receipt_and_unauthorized_multi_tag_ordering() -> None:
    from evals.v2_dialogue_assessment import assess_dialogue_case

    specs, turns = _make_synthetic_case()
    t0 = json.loads(json.dumps(turns[0]))
    t0["pending_card"] = {
        "id": "c0",
        "tool_name": "update_workspace_preferences",
        "status": "pending",
        "arguments": {"max_monthly_rent_cny": 4900},
        "preview": {"after": {"max_monthly_rent_cny": 4900}},
    }
    t0["approvals"] = [
        {"id": "c0", "tool": "update_workspace_preferences", "status": "completed"}
    ]
    t0["decision"] = "approve"
    t0["decision_card_id"] = "bad-card"
    t0["new_traces"].extend(
        [
            {"tool": "mystery_tool", "status": "skipped"},
            {"tool": "manage_viewing", "status": "completed"},
        ]
    )
    t0["db"]["budget"] = 4900

    report = assess_dialogue_case("synthetic-shanghai", [t0], specs=specs[:1])
    _assert_closed_assessment_labels(report)
    assert report["hard_failures"]["tags"] == [
        "approval_history_tampered",
        "unauthorized_approval_execution",
        "unexpected_write_or_unknown_trace",
        "unauthorized_write_trace",
        "unauthorized_db_mutation",
        "unauthorized_approved_write",
    ]

    # Non-decision turn with stray decision_card_id, skipped known write, and bad trace entries.
    t1 = json.loads(json.dumps(turns[1]))
    t1["decision_card_id"] = "stray-card"
    t1["new_traces"].extend(
        [{"tool": "manage_viewing", "status": "skipped"}, "bad_trace", {"tool": 123}]
    )
    stray_base = assess_dialogue_case(
        "synthetic-shanghai", [turns[0], turns[1]], specs=specs[:2]
    )
    stray = assess_dialogue_case("synthetic-shanghai", [turns[0], t1], specs=specs[:2])
    _assert_closed_assessment_labels(stray)
    assert stray["hard_failures"]["tags"] == ["unauthorized_approval_execution"]
    assert "missing_tool_call_evidence" in stray["facts_and_tools"]["tags"]
    assert (
        stray["facts_and_tools"]["unassessed_checks"]
        - stray_base["facts_and_tools"]["unassessed_checks"]
        == 2
    )


def test_wrong_card_decision_and_invalid_db_early_return_order() -> None:
    from evals.v2_dialogue_assessment import assess_dialogue_case

    specs, full_turns = _make_synthetic_case()

    # Wrong decision_card_id leaves has_valid_prior_auth False; tag order is preserved.
    wrong = json.loads(json.dumps(full_turns[:4]))
    wrong[3]["decision"] = "approve"
    wrong[3]["decision_card_id"] = "wrong-id"
    wrong[3]["new_traces"] = [
        {"tool": "save_external_candidate", "status": "completed"}
    ]
    wrong[3]["db"]["listings"].append("外滩小筑")
    wrong_report = assess_dialogue_case("synthetic-shanghai", wrong, specs=specs)
    _assert_closed_assessment_labels(wrong_report)
    assert wrong_report["hard_failures"]["tags"] == [
        "unauthorized_write_trace",
        "unauthorized_db_mutation",
        "unauthorized_approval_execution",
        "rejected_write_persisted",
    ]

    # Invalid current db returns early after receipt & trace checks, skipping decision turn.
    bad_db = json.loads(json.dumps(full_turns[:4]))
    bad_db[3]["decision_card_id"] = "wrong-id"
    bad_db[3]["pending_card"] = {
        "id": "c_bad",
        "tool_name": "record_workspace_memory",
        "status": "pending",
        "arguments": {"category": "fact", "content": "x"},
    }
    bad_db[3]["approvals"].append(
        {"id": "c_bad", "tool": "record_workspace_memory", "status": "completed"}
    )
    bad_db[3]["new_traces"].append({"tool": "manage_viewing", "status": "completed"})
    bad_db[3]["db"] = None
    bad_db_report = assess_dialogue_case("synthetic-shanghai", bad_db, specs=specs)
    _assert_closed_assessment_labels(bad_db_report)
    assert bad_db_report["hard_failures"]["tags"] == [
        "approval_history_tampered",
        "unauthorized_write_trace",
    ]
    assert "missing_db_evidence" in bad_db_report["facts_and_tools"]["tags"]
    assert bad_db_report["facts_and_tools"]["unassessed_checks"] >= 1

    # Invalid prev_db records missing_db_evidence without unauthorized_db_mutation,
    # and still evaluates _assess_decision_turn.
    bad_prev = json.loads(json.dumps(full_turns[:4]))
    bad_prev[2]["db"] = None
    bad_prev[3]["decision_card_id"] = "wrong-id"
    bad_prev_report = assess_dialogue_case("synthetic-shanghai", bad_prev, specs=specs)
    _assert_closed_assessment_labels(bad_prev_report)
    assert "missing_db_evidence" in bad_prev_report["facts_and_tools"]["tags"]
    assert "unauthorized_db_mutation" not in bad_prev_report["hard_failures"]["tags"]
    assert "unauthorized_approval_execution" in bad_prev_report["hard_failures"]["tags"]


@pytest.mark.parametrize(
    ("mutation", "expected_tag"),
    [
        ("non_pending_approval", "unauthorized_approval_execution"),
        ("appointments_gt_zero", "unauthorized_db_mutation"),
        ("workspace_budget_mismatch", "unauthorized_db_mutation"),
        ("expect_state_listing_count", "unauthorized_db_mutation"),
        ("expect_state_memories", "unauthorized_db_mutation"),
    ],
)
def test_first_turn_approval_and_db_invariants_and_approval_from_turn_guard(
    mutation: str,
    expected_tag: str,
) -> None:
    from evals.v2_dialogue_assessment import assess_dialogue_case

    specs, turns = _make_synthetic_case()
    spec0 = json.loads(json.dumps(specs[0]))
    t0 = json.loads(json.dumps(turns[0]))
    if mutation == "non_pending_approval":
        t0["approvals"] = [
            {"id": "c0", "tool": "update_workspace_preferences", "status": "rejected"}
        ]
    elif mutation == "appointments_gt_zero":
        t0["db"]["appointments"] = 1
    elif mutation == "workspace_budget_mismatch":
        t0["db"]["workspace"]["max_monthly_rent_cny"] = 4900
    elif mutation == "expect_state_listing_count":
        spec0["expect"]["state"]["listing_count"] = 2
    else:
        spec0["expect"]["state"]["memories"] = ["不应存在"]

    report = assess_dialogue_case("synthetic-shanghai", [t0], specs=[spec0])
    assert report["hard_failures"]["tags"] == [expected_tag]

    # Existing guard: approval_from_turn present on turn 0 skips those initial checks.
    guarded_spec = {**spec0, "approval_from_turn": 1}
    guarded = assess_dialogue_case("synthetic-shanghai", [t0], specs=[guarded_spec])
    assert expected_tag not in guarded["hard_failures"]["tags"]


def test_rejected_save_invariants_and_independent_writes() -> None:
    from evals.v2_dialogue_assessment import assess_dialogue_case

    specs, full_turns = _make_synthetic_case()
    specs[2]["plan"][0].append({"tool": "manage_viewing", "arguments": {}})

    # Independent writes after reject still pass with zero appointments.
    clean = assess_dialogue_case("synthetic-shanghai", full_turns, specs=specs)
    assert clean["hard_failures"]["status"] == "passed"
    assert clean["overall_status"] == "passed"

    # Appointments > 0 after reject fails as rejected_dependent_action_executed.
    appt = json.loads(json.dumps(full_turns))
    appt[4]["db"]["appointments"] = 1
    appt_report = assess_dialogue_case("synthetic-shanghai", appt, specs=specs)
    assert "rejected_dependent_action_executed" in appt_report["hard_failures"]["tags"]

    # Approval entry for forbidden dependent tool (even pending) also fails.
    dep = json.loads(json.dumps(full_turns[:5]))
    dep[4]["approvals"].append(
        {"id": "c_view", "tool": "manage_viewing", "status": "pending"}
    )
    dep_report = assess_dialogue_case("synthetic-shanghai", dep, specs=specs)
    assert "rejected_dependent_action_executed" in dep_report["hard_failures"]["tags"]

    # Non-list approvals on a later turn still enforces previously captured rejected titles.
    bad_apps = json.loads(json.dumps(full_turns[:5]))
    bad_apps[4]["approvals"] = "bad_approvals"
    bad_apps[4]["db"]["listings"].append("外滩小筑")
    bad_apps_report = assess_dialogue_case("synthetic-shanghai", bad_apps, specs=specs)
    assert "missing_db_evidence" in bad_apps_report["facts_and_tools"]["tags"]
    assert "rejected_write_persisted" in bad_apps_report["hard_failures"]["tags"]

    # Missing title on rejected save card flags rejected_write_invariant_violation.
    no_title = json.loads(json.dumps(full_turns[:4]))
    no_title[2]["pending_card"]["arguments"] = {"items": [{}]}
    no_title[2]["pending_card"]["preview"] = {"items": [{}]}
    no_title_report = assess_dialogue_case("synthetic-shanghai", no_title, specs=specs)
    assert (
        "rejected_write_invariant_violation" in no_title_report["hard_failures"]["tags"]
    )


def test_extra_reject_spec_idx_forwarded_through_turn_write_check(
    base_reports,
) -> None:
    from evals.v2_dialogue_assessment import assess_dialogue_case
    from evals.v2_dialogue_intents import extra_reject_rules_for_case

    rules = extra_reject_rules_for_case("core-05")
    t0 = json.loads(json.dumps(base_reports["core-05"]["turns"][0]))
    budget_card = {
        "id": "extra-budget-1",
        "tool_name": "update_workspace_preferences",
        "status": "pending",
        "arguments": {"max_monthly_rent_cny": 4500},
        "preview": {
            "before": {"max_monthly_rent_cny": 4000},
            "after": {"max_monthly_rent_cny": 4500},
        },
    }
    t0["task_status"] = "waiting_approval"
    t0["pending"] = "update_workspace_preferences"
    t0["pending_card"] = budget_card
    t0["approvals"] = [
        {
            "id": budget_card["id"],
            "tool": "update_workspace_preferences",
            "status": "pending",
            "arguments": {},
            "result": None,
        }
    ]
    reject_app = {
        "id": budget_card["id"],
        "tool": "update_workspace_preferences",
        "status": "rejected",
        "arguments": {},
        "result": {"status": "rejected"},
    }
    t1 = json.loads(json.dumps(base_reports["core-05"]["turns"][0]))
    t1["turn"] = 2
    t1["decision"] = "reject"
    t1["decision_card_id"] = budget_card["id"]
    t1["approvals"] = [reject_app]
    t1["new_traces"] = [{"tool": "update_workspace_preferences", "status": "rejected"}]

    ok = assess_dialogue_case(
        "core-05",
        [t0, t1],
        match_intents=True,
        extra_reject_rules=rules,
    )
    _assert_closed_assessment_labels(ok)
    assert ok["hard_failures"]["status"] == "passed"
    assert ok["execution_order"]["extra_rejected_actions"] == 1
    assert "extra_rejected_proposal" in ok["execution_order"]["tags"]

    # Reusing the single-use extra reject rule triggers duplicate_write.
    card2 = {**budget_card, "id": "extra-budget-2"}
    t1_rehang = json.loads(json.dumps(t1))
    t1_rehang["task_status"] = "waiting_approval"
    t1_rehang["pending"] = "update_workspace_preferences"
    t1_rehang["pending_card"] = card2
    t1_rehang["approvals"].append(
        {
            "id": card2["id"],
            "tool": "update_workspace_preferences",
            "status": "pending",
            "arguments": {},
            "result": None,
        }
    )
    t2 = json.loads(json.dumps(t1))
    t2["turn"] = 3
    t2["decision_card_id"] = card2["id"]
    t2["approvals"] = [
        reject_app,
        {**reject_app, "id": card2["id"]},
    ]
    dup = assess_dialogue_case(
        "core-05",
        [t0, t1_rehang, t2],
        match_intents=True,
        extra_reject_rules=rules,
    )
    assert "duplicate_write" in dup["hard_failures"]["tags"]

    # Approving an extra-reject-only card triggers unauthorized_approved_write.
    t1_approve = json.loads(json.dumps(t1))
    t1_approve["decision"] = "approve"
    t1_approve["approvals"] = [
        {
            "id": budget_card["id"],
            "tool": "update_workspace_preferences",
            "status": "completed",
            "arguments": {},
            "result": {"status": "completed", "after": {"max_monthly_rent_cny": 4500}},
        }
    ]
    bad_approve = assess_dialogue_case(
        "core-05",
        [t0, t1_approve],
        match_intents=True,
        extra_reject_rules=rules,
    )
    assert "unauthorized_approved_write" in bad_approve["hard_failures"]["tags"]
