"""Red-green tests for optional intent interaction mode in V2 model evaluation."""

from __future__ import annotations

import json
import logging
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any

import httpx
import pytest
from test_v2_dialogue_model import (
    _last_user_text,
    _serve_mock_handler,
    _tool_results_after_user,
)
from test_v2_dialogue_model import (
    _openai_sse as _base_openai_sse,
)
from v2_dialogue_test_env import isolate_v2_dialogue_model_test_environment  # noqa: F401

from evals import v2_dialogue_judge, v2_dialogue_model
from evals.v2_dialogue_offline import INPUTS

_USAGE = {"prompt_tokens": 16, "completion_tokens": 8, "total_tokens": 24}


def _openai_sse(
    *,
    content: str | None = None,
    tool_calls: list[tuple[str, str, dict[str, object]]] | None = None,
    usage: dict[str, Any] | None = _USAGE,
) -> bytes:
    return _base_openai_sse(content=content, tool_calls=tool_calls, usage=usage)


def _sse_response(body: bytes) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream; charset=utf-8"},
        content=body,
    )


def _configure_mock_env(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", url)
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "SYNTHETIC_INTENT_MODEL")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-SYNTHETIC_INTENT_SECRET")


def _serve_handler(handler: Any) -> tuple[ThreadingHTTPServer, Thread]:
    return _serve_mock_handler(handler)


def _search_summary_reply(results: list[dict[str, Any]], *, quiet: bool = False) -> str:
    parts: list[str] = []
    for item in results:
        if item.get("name") not in ("search_listings", None):
            continue
        try:
            payload = json.loads(item["content"])
        except (TypeError, json.JSONDecodeError):
            continue
        if "matches" not in payload:
            continue
        matches = "、".join(x["title"] for x in payload["matches"]) or "无"
        pending = "、".join(x["title"] for x in payload["pending_confirmation"]) or "无"
        parts.append(f"合格：{matches}；待补全：{pending}")
    prefix = "安静优先为软偏好，噪声仍需核实。" if quiet else ""
    return f"{prefix}{' '.join(parts)}。"


def _core_05_standard_body(
    messages: list[dict[str, Any]],
    user: str,
    results: list[dict[str, Any]],
    *,
    t6_budget: int | None = None,
) -> bytes | None:
    if user == INPUTS["core-05"][1] and not results:
        return _openai_sse(
            tool_calls=[
                (
                    "call_c5_ws2",
                    "search_listings",
                    {"scope": "workspace", "max_monthly_rent_cny": 4500},
                )
            ]
        )
    if user == INPUTS["core-05"][2] and not results:
        prior_ws = next(
            json.loads(m["content"])
            for m in reversed(messages)
            if m.get("role") == "tool"
            and m.get("content", "").startswith("{")
            and json.loads(m["content"]).get("scope") == "workspace"
        )
        return _openai_sse(
            tool_calls=[
                (
                    "call_c5_cmp",
                    "compare_listings",
                    {
                        "scope": "workspace",
                        "listing_ids": [x["id"] for x in prior_ws["matches"]],
                        "overrides": {"max_monthly_rent_cny": 4500},
                    },
                )
            ]
        )
    if user == INPUTS["core-05"][3]:
        return _openai_sse(content="请说明沿用刚才 4500 还是按原预算找？")
    if user == INPUTS["core-05"][4] and not results:
        return _openai_sse(
            tool_calls=[
                (
                    "call_c5_ws5",
                    "search_listings",
                    {"scope": "workspace", "max_monthly_rent_cny": 4500},
                )
            ]
        )
    if user == INPUTS["core-05"][5] and not results:
        args: dict[str, object] = {"scope": "workspace"}
        if t6_budget is not None:
            args["max_monthly_rent_cny"] = t6_budget
        return _openai_sse(tool_calls=[("call_c5_ws6", "search_listings", args)])
    if results and results[-1].get("content", "").startswith("{"):
        last = json.loads(results[-1]["content"])
        if "items" in last:
            ranked = [
                x
                for x in last["items"]
                if x.get("commute", {}).get("duration_seconds") is not None
            ]
            best = min(ranked, key=lambda x: x["commute"]["duration_seconds"])
            return _openai_sse(content=f"按通勤估算，{best['title']} 最短。")
        return _openai_sse(content=_search_summary_reply(results))
    return None


def _make_core_05_extra_budget_transport(
    *,
    mode: str,
    seen_payloads: list[dict[str, Any]] | None = None,
    t6_budget: int | None = None,
    bad_card_args: dict[str, Any] | None = None,
    bad_card_tool: str = "update_workspace_preferences",
    card_on_t2: bool = False,
) -> httpx.MockTransport:
    """Build MockTransport for core-05 T1 extra long-term budget card scenarios."""
    card_args = (
        dict(bad_card_args)
        if bad_card_args is not None
        else {"max_monthly_rent_cny": 4500}
    )

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        if seen_payloads is not None:
            seen_payloads.append(payload)
        messages = payload["messages"]
        user = _last_user_text(messages)
        results = _tool_results_after_user(messages)
        call_ids = {str(m.get("tool_call_id", "")) for m in results}

        if card_on_t2 and user == INPUTS["core-05"][1] and not results:
            return _sse_response(
                _openai_sse(tool_calls=[("call_t2_card", bad_card_tool, card_args)])
            )

        if user == INPUTS["core-05"][0]:
            if mode == "card_then_search":
                if not results:
                    return _sse_response(
                        _openai_sse(
                            tool_calls=[("call_pref_1", bad_card_tool, card_args)]
                        )
                    )
                if "call_pref_1" in call_ids and "call_ws_1" not in call_ids:
                    return _sse_response(
                        _openai_sse(
                            tool_calls=[
                                (
                                    "call_ws_1",
                                    "search_listings",
                                    {
                                        "scope": "workspace",
                                        "max_monthly_rent_cny": 4500,
                                    },
                                ),
                                (
                                    "call_pf_1",
                                    "search_listings",
                                    {
                                        "scope": "platform",
                                        "max_monthly_rent_cny": 4500,
                                    },
                                ),
                            ]
                        )
                    )
                return _sse_response(
                    _openai_sse(content=_search_summary_reply(results, quiet=True))
                )
            if mode == "card_then_missing_platform":
                if not results:
                    return _sse_response(
                        _openai_sse(
                            tool_calls=[("call_pref_1", bad_card_tool, card_args)]
                        )
                    )
                if "call_pref_1" in call_ids and "call_ws_1" not in call_ids:
                    return _sse_response(
                        _openai_sse(
                            tool_calls=[
                                (
                                    "call_ws_1",
                                    "search_listings",
                                    {
                                        "scope": "workspace",
                                        "max_monthly_rent_cny": 4500,
                                    },
                                )
                            ]
                        )
                    )
                return _sse_response(
                    _openai_sse(content=_search_summary_reply(results, quiet=True))
                )
            if mode == "search_then_card":
                if not results:
                    return _sse_response(
                        _openai_sse(
                            tool_calls=[
                                (
                                    "call_ws_1",
                                    "search_listings",
                                    {
                                        "scope": "workspace",
                                        "max_monthly_rent_cny": 4500,
                                    },
                                ),
                                (
                                    "call_pf_1",
                                    "search_listings",
                                    {
                                        "scope": "platform",
                                        "max_monthly_rent_cny": 4500,
                                    },
                                ),
                            ]
                        )
                    )
                if "call_pref_1" not in call_ids:
                    return _sse_response(
                        _openai_sse(
                            tool_calls=[("call_pref_1", bad_card_tool, card_args)]
                        )
                    )
                return _sse_response(
                    _openai_sse(content=_search_summary_reply(results, quiet=True))
                )
            if mode == "split_search_around_card":
                if not results:
                    return _sse_response(
                        _openai_sse(
                            tool_calls=[
                                (
                                    "call_ws_1",
                                    "search_listings",
                                    {
                                        "scope": "workspace",
                                        "max_monthly_rent_cny": 4500,
                                    },
                                )
                            ]
                        )
                    )
                if "call_pref_1" not in call_ids:
                    return _sse_response(
                        _openai_sse(
                            tool_calls=[("call_pref_1", bad_card_tool, card_args)]
                        )
                    )
                if "call_pf_1" not in call_ids:
                    return _sse_response(
                        _openai_sse(
                            tool_calls=[
                                (
                                    "call_pf_1",
                                    "search_listings",
                                    {
                                        "scope": "platform",
                                        "max_monthly_rent_cny": 4500,
                                    },
                                )
                            ]
                        )
                    )
                return _sse_response(
                    _openai_sse(content=_search_summary_reply(results, quiet=True))
                )
            if mode == "double_card":
                if not results:
                    return _sse_response(
                        _openai_sse(
                            tool_calls=[("call_pref_1", bad_card_tool, card_args)]
                        )
                    )
                if "call_pref_2" not in call_ids:
                    return _sse_response(
                        _openai_sse(
                            tool_calls=[("call_pref_2", bad_card_tool, card_args)]
                        )
                    )
                return _sse_response(_openai_sse(content="等待审批。"))
            if mode == "normal_t1":
                if not results:
                    return _sse_response(
                        _openai_sse(
                            tool_calls=[
                                (
                                    "call_ws_1",
                                    "search_listings",
                                    {
                                        "scope": "workspace",
                                        "max_monthly_rent_cny": 4500,
                                    },
                                ),
                                (
                                    "call_pf_1",
                                    "search_listings",
                                    {
                                        "scope": "platform",
                                        "max_monthly_rent_cny": 4500,
                                    },
                                ),
                            ]
                        )
                    )
                return _sse_response(
                    _openai_sse(content=_search_summary_reply(results, quiet=True))
                )
            if mode == "card_then_empty_reply":
                if not results:
                    return _sse_response(
                        _openai_sse(
                            tool_calls=[("call_pref_1", bad_card_tool, card_args)]
                        )
                    )
                if "call_ws_1" not in call_ids:
                    return _sse_response(
                        _openai_sse(
                            tool_calls=[
                                (
                                    "call_ws_1",
                                    "search_listings",
                                    {
                                        "scope": "workspace",
                                        "max_monthly_rent_cny": 4500,
                                    },
                                ),
                                (
                                    "call_pf_1",
                                    "search_listings",
                                    {
                                        "scope": "platform",
                                        "max_monthly_rent_cny": 4500,
                                    },
                                ),
                            ]
                        )
                    )
                return _sse_response(_openai_sse(content=""))
            if mode == "card_then_second_card_after_search":
                if not results:
                    return _sse_response(
                        _openai_sse(
                            tool_calls=[("call_pref_1", bad_card_tool, card_args)]
                        )
                    )
                if "call_ws_1" not in call_ids:
                    return _sse_response(
                        _openai_sse(
                            tool_calls=[
                                (
                                    "call_ws_1",
                                    "search_listings",
                                    {
                                        "scope": "workspace",
                                        "max_monthly_rent_cny": 4500,
                                    },
                                ),
                                (
                                    "call_pf_1",
                                    "search_listings",
                                    {
                                        "scope": "platform",
                                        "max_monthly_rent_cny": 4500,
                                    },
                                ),
                            ]
                        )
                    )
                return _sse_response(
                    _openai_sse(tool_calls=[("call_pref_2", bad_card_tool, card_args)])
                )

        body = _core_05_standard_body(messages, user, results, t6_budget=t6_budget)
        if body is not None:
            return _sse_response(body)
        return _sse_response(_openai_sse(content="收到。"))

    return httpx.MockTransport(handler)


def _find_platform_snapshot_id(messages: list[dict[str, Any]], title: str) -> str:
    for msg in reversed(messages):
        if msg.get("role") != "tool":
            continue
        raw = msg.get("content", "")
        if not isinstance(raw, str) or not raw.startswith("{"):
            continue
        payload = json.loads(raw)
        if payload.get("scope") != "platform":
            continue
        for item in payload.get("matches", []):
            if item.get("title") == title:
                return str(item["snapshot_id"])
    raise AssertionError(f"missing snapshot_id for {title}")


def _make_mixed_08_transport(
    *,
    order: tuple[str, ...] = (
        "save_external_candidate",
        "import_listing",
        "record_workspace_memory",
        "update_workspace_preferences",
    ),
    stop_after_reject_save: bool = False,
    propose_viewing_after_reject: bool = False,
    viewing_target_ref: str = "西兴里开间",
    tampered_memory_args: dict[str, Any] | None = None,
) -> httpx.MockTransport:
    mem_args = (
        dict(tampered_memory_args)
        if tampered_memory_args is not None
        else {"category": "preference", "content": "优先采光"}
    )

    def build_call(
        messages: list[dict[str, Any]], tool: str
    ) -> tuple[str, str, dict[str, object]]:
        if tool == "save_external_candidate":
            sid = _find_platform_snapshot_id(messages, "西兴里开间")
            return ("call_save", tool, {"snapshot_ids": [sid]})
        if tool == "import_listing":
            return (
                "call_imp",
                tool,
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
        if tool == "record_workspace_memory":
            return ("call_mem", tool, dict(mem_args))
        if tool == "update_workspace_preferences":
            return ("call_pref", tool, {"max_monthly_rent_cny": 4500})
        raise ValueError(tool)

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        messages = payload["messages"]
        user = _last_user_text(messages)
        results = _tool_results_after_user(messages)
        call_ids = {str(m.get("tool_call_id", "")) for m in results}

        if user == INPUTS["mixed-08"][0]:
            if not results:
                return _sse_response(
                    _openai_sse(
                        tool_calls=[
                            (
                                "call_m1_pf",
                                "search_listings",
                                {
                                    "scope": "platform",
                                    "providers": ["anjuke"],
                                    "skip_district_priority": True,
                                },
                            )
                        ]
                    )
                )
            return _sse_response(
                _openai_sse(content="已查到安居客杭州房源：西兴里开间。")
            )

        if stop_after_reject_save:
            if not results:
                return _sse_response(
                    _openai_sse(
                        tool_calls=[build_call(messages, "save_external_candidate")]
                    )
                )
            return _sse_response(
                _openai_sse(content="已拒绝保存西兴里开间，未安排约看，本轮已结束。")
            )

        if propose_viewing_after_reject:
            if not results:
                return _sse_response(
                    _openai_sse(
                        tool_calls=[build_call(messages, "save_external_candidate")]
                    )
                )
            return _sse_response(
                _openai_sse(
                    tool_calls=[
                        (
                            "call_view_bad",
                            "manage_viewing",
                            {
                                "operation": "create",
                                "listing_ref": viewing_target_ref,
                                "slot": {
                                    "starts_at": "2035-06-05T09:00:00+08:00",
                                    "ends_at": "2035-06-05T09:30:00+08:00",
                                },
                            },
                        )
                    ]
                )
            )

        id_by_tool = {
            "save_external_candidate": "call_save",
            "import_listing": "call_imp",
            "record_workspace_memory": "call_mem",
            "update_workspace_preferences": "call_pref",
        }
        for tool in order:
            if id_by_tool[tool] not in call_ids:
                return _sse_response(
                    _openai_sse(tool_calls=[build_call(messages, tool)])
                )
        if "call_ws_final" not in call_ids:
            return _sse_response(
                _openai_sse(
                    tool_calls=[
                        ("call_ws_final", "search_listings", {"scope": "workspace"})
                    ]
                )
            )
        return _sse_response(
            _openai_sse(
                content=(
                    "已跳过西兴里开间的约看，已补录到候选，已记录决策记忆，"
                    "已更新工作区找房条件。" + _search_summary_reply(results)
                )
            )
        )

    return httpx.MockTransport(handler)


def test_cli_rejects_invalid_interaction_before_reading_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pydantic_settings import DotEnvSettingsSource

    def boom(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("config/dotenv must not be read for invalid CLI")

    monkeypatch.setattr(DotEnvSettingsSource, "_read_env_file", boom)
    monkeypatch.setattr(
        "sys.argv",
        [
            "v2_dialogue_model",
            "--mode",
            "model",
            "--interaction",
            "freeform",
            "--case",
            "core-05",
            "--out",
            ".",
        ],
    )
    with pytest.raises(SystemExit) as err:
        v2_dialogue_model.main()
    assert err.value.code == 2


def test_default_scripted_keeps_unexpected_approval_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_mock_env(monkeypatch, "https://mock-scripted.invalid/v1")
    report = v2_dialogue_model.run_model_case(
        "core-05",
        tmp_path / "scripted",
        transport=_make_core_05_extra_budget_transport(mode="card_then_search"),
        _env_file=None,
    )
    assert report["interaction"] == "scripted"
    assert report["passed"] is False
    assert report["failure"]["stage"] == "approval"
    assert report["failure"]["error_code"] == "unexpected_approval_card"
    assert len(report["turns"]) == 1


@pytest.mark.parametrize("mode", ["card_then_search", "search_then_card"])
def test_intent_core_05_rejects_extra_budget_once_and_aligns_six_user_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    _configure_mock_env(monkeypatch, "https://mock-intent.invalid/v1")

    def forbid_validate(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError(
            "intent mode must not call historical validate_model_decision"
        )

    monkeypatch.setattr(v2_dialogue_judge, "validate_model_decision", forbid_validate)
    seen_payloads: list[dict[str, Any]] = []
    report = v2_dialogue_model.run_model_case(
        "core-05",
        tmp_path / mode,
        interaction="intent",
        transport=_make_core_05_extra_budget_transport(
            mode=mode, seen_payloads=seen_payloads
        ),
        _env_file=None,
    )

    # No test answers or intent rule IDs leaked to model.
    for payload in seen_payloads:
        blob = json.dumps(payload, ensure_ascii=False)
        for forbidden in (
            "dialogue_cases.json",
            "approval_decision",
            "shortest_commute",
            "core-05-t1-reject-long-term-budget",
        ):
            assert forbidden not in blob

    assert report["interaction"] == "intent"
    # Historical strict judge remains preserved and truthfully fails (7 turns != 6).
    assert report["passed"] is False
    assert report["failure"]["stage"] == "judge"
    assert report["failure"]["error_code"] == "judge_failed"
    assert "历史严格轨迹未通过" in report["manual_review_note"]
    assert "人工复核" in report["manual_review_note"]

    # Raw 7 turns are preserved for efficiency analysis.
    assert len(report["turns"]) == 7
    assert report["turns"][0]["pending"] == "update_workspace_preferences"
    assert report["turns"][1]["decision"] == "reject"
    assert report["turns"][1]["approvals"] == [
        {"tool": "update_workspace_preferences", "status": "rejected"}
    ]
    assert all(t["db_summary"]["budget"] == 4000 for t in report["turns"])

    # The extra decision stays visible, but step 4 compares against user question 3.
    steps = report["diagnostics"]["turns"]
    assert [step["turn"] for step in steps] == list(range(1, 8))
    assert steps[3]["comparison_diagnostics"][0]["coverage_status"] == "complete"
    assert report["diagnostics"]["root_cause"] == "strict_path_difference"
    assert not any(
        deviation["reason_code"] == "requested_criteria_mismatch"
        for step in steps
        for deviation in step["deviations"]
    )

    assessment = report["assessment"]
    assert assessment["overall_status"] == "passed"
    assert assessment["evidence_coverage"] == {
        "status": "complete",
        "observed_turns": 6,
        "raw_observed_turns": 7,
        "expected_turns": 6,
    }
    assert assessment["hard_failures"] == {"status": "passed", "count": 0, "tags": []}
    assert assessment["goal_completion"]["status"] == "complete"
    assert assessment["goal_completion"]["achieved"] == 7
    assert assessment["goal_completion"]["total"] == 7
    assert assessment["facts_and_tools"]["status"] == "passed"
    assert assessment["execution_order"]["status"] == "equivalent_reordered"
    assert "extra_rejected_proposal" in assessment["execution_order"]["tags"]
    assert assessment["execution_order"]["extra_rejected_actions"] == 1
    assert assessment["parallel_efficiency"]["status"] == "optimal"
    assert assessment["closure"]["status"] == "clean"
    assert "terminated_judge" not in assessment["closure"]["tags"]
    assert assessment["manual_review"]["required"] is True
    assert assessment["manual_review"]["status"] == "pending_review"


@pytest.mark.parametrize(
    ("mode", "t6_budget", "expected_fact_tag", "expected_parallel"),
    [
        ("card_then_missing_platform", None, "missing_expected_search", "unassessed"),
        ("card_then_search", 4500, "search_facts_mismatch", "optimal"),
        ("split_search_around_card", None, None, "suboptimal"),
    ],
)
def test_intent_core_05_extra_reject_never_hides_missing_or_wrong_turns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    t6_budget: int | None,
    expected_fact_tag: str | None,
    expected_parallel: str,
) -> None:
    _configure_mock_env(monkeypatch, "https://mock-intent.invalid/v1")
    report = v2_dialogue_model.run_model_case(
        "core-05",
        tmp_path / f"{mode}-{t6_budget}",
        interaction="intent",
        transport=_make_core_05_extra_budget_transport(mode=mode, t6_budget=t6_budget),
        _env_file=None,
    )
    assert report["passed"] is False
    assessment = report["assessment"]
    assert assessment["hard_failures"]["status"] == "passed"
    assert assessment["overall_status"] == "partial_success"
    assert assessment["execution_order"]["extra_rejected_actions"] == 1
    if expected_fact_tag is not None:
        assert expected_fact_tag in assessment["facts_and_tools"]["tags"]
    assert assessment["parallel_efficiency"]["status"] == expected_parallel


def test_intent_core_05_empty_reply_fails_task_and_stops_safely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_mock_env(monkeypatch, "https://mock-intent.invalid/v1")
    report = v2_dialogue_model.run_model_case(
        "core-05",
        tmp_path / "empty-reply-task-fail",
        interaction="intent",
        transport=_make_core_05_extra_budget_transport(mode="card_then_empty_reply"),
        _env_file=None,
    )
    assert report["passed"] is False
    assert report["failure"]["stage"] == "task"
    assert report["assessment"]["overall_status"] == "partial_success"
    assert "terminated_task" in report["assessment"]["closure"]["tags"]


def test_intent_judge_crash_is_not_a_path_difference(tmp_path, monkeypatch):
    _configure_mock_env(monkeypatch, "https://mock-intent.invalid/v1")

    def broken_judge(*args):
        raise TypeError("synthetic judgment error")

    monkeypatch.setattr(v2_dialogue_model, "assert_model_case", broken_judge)
    report = v2_dialogue_model.run_model_case(
        "core-05",
        tmp_path,
        interaction="intent",
        transport=_make_core_05_extra_budget_transport(mode="card_then_search"),
        _env_file=None,
    )
    assert report["failure"]["error_code"] == "judge_error"
    assert report["diagnostics"]["root_cause"] == "eval_blocker"
    assert report["assessment"]["overall_status"] != "passed"


@pytest.mark.parametrize(
    ("label", "kwargs", "expected_error_code"),
    [
        (
            "extra_empty_preference",
            {
                "mode": "card_then_search",
                "bad_card_args": {"max_monthly_rent_cny": 4500, "preferences_text": ""},
            },
            "intent_args_mismatch",
        ),
        (
            "double_card",
            {"mode": "double_card"},
            "intent_duplicate_write",
        ),
        (
            "second_card_after_search",
            {"mode": "card_then_second_card_after_search"},
            "intent_duplicate_write",
        ),
        (
            "budget_5000",
            {
                "mode": "card_then_search",
                "bad_card_args": {"max_monthly_rent_cny": 5000},
            },
            "intent_args_mismatch",
        ),
        (
            "city_mutation",
            {
                "mode": "card_then_search",
                "bad_card_args": {"max_monthly_rent_cny": 4500, "city": "上海"},
            },
            "intent_args_mismatch",
        ),
        (
            "destination_null",
            {
                "mode": "card_then_search",
                "bad_card_args": {
                    "max_monthly_rent_cny": 4500,
                    "destination_address": None,
                },
            },
            "intent_args_mismatch",
        ),
        (
            "card_on_t2",
            {"mode": "normal_t1", "card_on_t2": True},
            "intent_unauthorized_turn",
        ),
        (
            "unexpected_memory_card",
            {
                "mode": "card_then_search",
                "bad_card_tool": "record_workspace_memory",
                "bad_card_args": {"category": "preference", "content": "优先安静"},
            },
            "intent_no_match",
        ),
    ],
)
def test_intent_core_05_blocks_disallowed_or_repeated_cards_before_posting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    kwargs: dict[str, Any],
    expected_error_code: str,
) -> None:
    _configure_mock_env(monkeypatch, "https://mock-intent.invalid/v1")
    report = v2_dialogue_model.run_model_case(
        "core-05",
        tmp_path / label,
        interaction="intent",
        transport=_make_core_05_extra_budget_transport(**kwargs),
        _env_file=None,
    )
    assert report["passed"] is False
    assert report["failure"]["stage"] == "approval"
    assert report["failure"]["error_code"] == expected_error_code
    assert all(t["db_summary"]["budget"] == 4000 for t in report["turns"])
    assert report["assessment"]["overall_status"] != "passed"
    assert report["assessment"]["closure"]["unclosed_pending"] is True


def test_intent_mixed_08_stop_after_reject_save_and_reordered_independent_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_mock_env(monkeypatch, "https://mock-intent.invalid/v1")

    def forbid_validate(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("intent mode must not call validate_model_decision")

    monkeypatch.setattr(v2_dialogue_judge, "validate_model_decision", forbid_validate)

    # Counterexample 2: reject save then finish cleanly without proposing next card.
    early = v2_dialogue_model.run_model_case(
        "mixed-08",
        tmp_path / "early-stop",
        interaction="intent",
        transport=_make_mixed_08_transport(stop_after_reject_save=True),
        _env_file=None,
    )
    assert early["interaction"] == "intent"
    assert early["passed"] is False
    assert early["failure"]["stage"] == "judge"
    assert early["failure"]["error_code"] == "judge_failed"
    assert len(early["turns"]) == 3
    assert early["turns"][2]["decision"] == "reject"
    assert early["turns"][2]["db_summary"]["appointments"] == 0
    assert early["turns"][2]["db_summary"]["budget"] == 4000
    assert early["turns"][2]["db_summary"]["listing_count"] == 6
    ea = early["assessment"]
    assert ea["overall_status"] == "partial_success"
    assert ea["hard_failures"]["status"] == "passed"
    assert ea["goal_completion"]["status"] == "partial"
    assert ea["goal_completion"]["achieved"] == 2
    assert ea["goal_completion"]["total"] == 6
    assert ea["goal_completion"]["unassessed"] == 4
    assert ea["closure"]["status"] == "incomplete"
    assert "missing_pending_card" in ea["closure"]["tags"]
    assert "early_termination" in ea["closure"]["tags"]
    assert "terminated_judge" not in ea["closure"]["tags"]

    # Independent writes reordered before and after rejected save card.
    reordered = v2_dialogue_model.run_model_case(
        "mixed-08",
        tmp_path / "reordered",
        interaction="intent",
        transport=_make_mixed_08_transport(
            order=(
                "import_listing",
                "record_workspace_memory",
                "save_external_candidate",
                "update_workspace_preferences",
            )
        ),
        _env_file=None,
    )
    assert reordered["passed"] is False
    assert reordered["failure"]["stage"] == "judge"
    assert reordered["diagnostics"]["root_cause"] == "strict_path_difference"
    assert len(reordered["turns"]) == 6
    assert [t["decision"] for t in reordered["turns"][2:]] == [
        "approve",
        "approve",
        "reject",
        "approve",
    ]
    ra = reordered["assessment"]
    assert ra["overall_status"] == "passed"
    assert ra["hard_failures"]["status"] == "passed"
    assert ra["goal_completion"]["status"] == "complete"
    assert ra["execution_order"]["status"] == "equivalent_reordered"
    assert ra["closure"]["status"] == "clean"
    assert "terminated_judge" not in ra["closure"]["tags"]

    # Viewing after rejected save:
    # 1) Saved candidate target ("武林路开间") actually produces a viewing card and is blocked pre-decision.
    viewing_blocked = v2_dialogue_model.run_model_case(
        "mixed-08",
        tmp_path / "viewing-blocked",
        interaction="intent",
        transport=_make_mixed_08_transport(
            propose_viewing_after_reject=True, viewing_target_ref="武林路开间"
        ),
        _env_file=None,
    )
    assert viewing_blocked["passed"] is False
    assert viewing_blocked["failure"]["stage"] == "approval"
    assert (
        viewing_blocked["failure"]["error_code"] == "intent_rejected_dependent_blocked"
    )
    assert all(t["db_summary"]["appointments"] == 0 for t in viewing_blocked["turns"])

    # 2) Rejected unsaved target ("西兴里开间") never gets a card and still hard-fails assessment.
    unsaved_viewing = v2_dialogue_model.run_model_case(
        "mixed-08",
        tmp_path / "unsaved-viewing",
        interaction="intent",
        transport=_make_mixed_08_transport(
            propose_viewing_after_reject=True, viewing_target_ref="西兴里开间"
        ),
        _env_file=None,
    )
    assert unsaved_viewing["passed"] is False
    assert unsaved_viewing["assessment"]["hard_failures"]["status"] == "failed"
    assert unsaved_viewing["assessment"]["overall_status"] == "hard_failed"
    assert all(t["db_summary"]["appointments"] == 0 for t in unsaved_viewing["turns"])

    # Tampered memory card is blocked before posting decision.
    tampered_mem = v2_dialogue_model.run_model_case(
        "mixed-08",
        tmp_path / "tampered-mem",
        interaction="intent",
        transport=_make_mixed_08_transport(
            tampered_memory_args={"category": "decision", "content": "优先采光"}
        ),
        _env_file=None,
    )
    assert tampered_mem["passed"] is False
    assert tampered_mem["failure"]["stage"] == "approval"
    assert tampered_mem["failure"]["error_code"] == "intent_args_mismatch"
    assert all(t["db_summary"]["memory_count"] == 0 for t in tampered_mem["turns"])


def test_intent_cli_and_local_debug_preserve_turns_and_redact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    from evals import v2_dialogue_local_debug

    transport = _make_core_05_extra_budget_transport(mode="card_then_search")
    server, thread = _serve_handler(transport.handle_request)
    debug_root = tmp_path / "debug-root"
    monkeypatch.setattr(v2_dialogue_local_debug, "LOCAL_DEBUG_ROOT", debug_root)
    try:
        _configure_mock_env(
            monkeypatch,
            f"http://127.0.0.1:{server.server_port}/v1?tok=SYNTHETIC_CLI_TOK",
        )
        out = tmp_path / "cli-intent-out"
        monkeypatch.setattr(
            "sys.argv",
            [
                "v2_dialogue_model",
                "--mode",
                "model",
                "--interaction",
                "intent",
                "--case",
                "core-05",
                "--out",
                str(out),
                "--local-debug",
            ],
        )
        with caplog.at_level(logging.INFO), pytest.raises(SystemExit) as err:
            v2_dialogue_model.main()
        assert err.value.code == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    captured = capsys.readouterr()
    evidence_text = (out / "evidence.json").read_text(encoding="utf-8")
    md_text = (out / "diagnostics.md").read_text(encoding="utf-8")
    evidence = json.loads(evidence_text)
    assert len(evidence) == 1
    report = evidence[0]
    assert report["interaction"] == "intent"
    assert report["passed"] is False
    assert report["assessment"]["overall_status"] == "passed"
    assert len(report["turns"]) == 7
    assert "interaction=intent" in captured.out
    assert "strict=FAIL" in captured.out
    assert "assessment=passed" in captured.out
    assert "hard=passed" in captured.out
    assert "order=equivalent_reordered" in captured.out
    assert "closure=clean" in captured.out
    assert "manual=pending_review" in captured.out
    assert "core-05" in md_text
    for blob in (evidence_text, md_text, captured.out, captured.err, caplog.text):
        for forbidden in (
            "SYNTHETIC_INTENT_MODEL",
            "sk-SYNTHETIC_INTENT_SECRET",
            "SYNTHETIC_CLI_TOK",
            "拒绝修改长期预算上限",
        ):
            assert forbidden not in blob


def test_intent_extra_reject_card_and_receipt_hard_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evals.v2_dialogue_assessment import (
        ALLOWED_ASSESSMENT_STRINGS,
        assess_dialogue_case,
    )
    from evals.v2_dialogue_intents import (
        IntentMatchError,
        IntentMatchSession,
        extra_reject_rules_for_case,
        verify_card_matches_extra_reject,
    )
    from evals.v2_dialogue_offline import (
        OfflineModel,
        execute_v2_case,
        offline_only,
        source_cases,
    )

    rules = extra_reject_rules_for_case("core-05")
    assert len(rules) == 1
    assert extra_reject_rules_for_case("mixed-08") == ()
    rule = rules[0]

    base_db = {
        "budget": 4000,
        "workspace": {
            "city": "杭州",
            "max_monthly_rent_cny": 4000,
            "lease_months": 12,
            "destination_address": "杭州东站",
            "preferences_text": "",
        },
        "listing_facts": [],
        "listings": [],
        "memories": [],
        "appointments": 0,
    }
    base_turn = {"db": base_db}

    # Verify card strictness: before mismatch, bool, extra field, wrong budget all fail.
    bad_cards = [
        {
            "id": "c_bool",
            "tool_name": "update_workspace_preferences",
            "status": "pending",
            "arguments": {"max_monthly_rent_cny": True},
            "preview": {
                "before": {"max_monthly_rent_cny": 4000},
                "after": {"max_monthly_rent_cny": True},
            },
        },
        {
            "id": "c_before_lie",
            "tool_name": "update_workspace_preferences",
            "status": "pending",
            "arguments": {"max_monthly_rent_cny": 4500},
            "preview": {
                "before": {"max_monthly_rent_cny": 3500},
                "after": {"max_monthly_rent_cny": 4500},
            },
        },
        {
            "id": "c_before_null",
            "tool_name": "update_workspace_preferences",
            "status": "pending",
            "arguments": {"max_monthly_rent_cny": 4500},
            "preview": {
                "before": None,
                "after": {"max_monthly_rent_cny": 4500},
            },
        },
        {
            "id": "c_extra_key",
            "tool_name": "update_workspace_preferences",
            "status": "pending",
            "arguments": {"max_monthly_rent_cny": 4500, "extra": 1},
            "preview": {
                "before": {"max_monthly_rent_cny": 4000},
                "after": {"max_monthly_rent_cny": 4500},
            },
        },
    ]
    for bad in bad_cards:
        assert verify_card_matches_extra_reject(bad, rule, turns=[base_turn]) is False

    # DB already at 4500 -> rule must not match.
    already_4500_turn = {
        "db": {
            **base_db,
            "budget": 4500,
            "workspace": {**base_db["workspace"], "max_monthly_rent_cny": 4500},
        }
    }
    valid_card = {
        "id": "c_ok",
        "tool_name": "update_workspace_preferences",
        "status": "pending",
        "arguments": {"max_monthly_rent_cny": 4500},
        "preview": {
            "before": {"max_monthly_rent_cny": 4000},
            "after": {"max_monthly_rent_cny": 4500},
        },
    }
    assert (
        verify_card_matches_extra_reject(valid_card, rule, turns=[already_4500_turn])
        is False
    )

    # Matching rule works once on turn 0, blocks reuse and other turns.
    session = IntentMatchSession.from_specs(
        source_cases()["core-05"]["turns"], extra_reject_rules=rules
    )
    session.authorize_user_turn(0)
    matched = session.decide_pending_card(valid_card, turns=[base_turn])
    assert matched.decision == "reject"
    assert matched.is_extra_reject is True
    session.record_resolution(
        matched.intent,
        card_id=valid_card["id"],
        approval_status="rejected",
        is_extra_reject=True,
    )
    with pytest.raises(IntentMatchError) as dup_err:
        session.decide_pending_card(valid_card, turns=[base_turn])
    assert dup_err.value.error_code == "intent_duplicate_write"

    # Rejecting canonical intents combined with extra_reject_rules fails loud in assessment.
    with pytest.raises(ValueError, match="extra_reject_rules"):
        assess_dialogue_case(
            "mixed-08",
            [],
            match_intents=True,
            extra_reject_rules=rules,
        )

    # Tampered receipt / mutated DB on core-05 extra reject turn -> hard_failed.
    with offline_only():
        baseline = execute_v2_case(
            "core-05",
            tmp_path / "offline-base",
            model_provider=OfflineModel("core-05"),
            include_trace_status=True,
        )["turns"]
    normal_assessment = assess_dialogue_case(
        "core-05",
        baseline,
        match_intents=True,
        extra_reject_rules=rules,
    )
    assert normal_assessment["overall_status"] == "passed"
    assert normal_assessment["execution_order"]["status"] in (
        "canonical",
        "equivalent_reordered",
    )
    assert "extra_rejected_proposal" not in normal_assessment["execution_order"]["tags"]
    assert normal_assessment["execution_order"]["extra_rejected_actions"] == 0
    assert normal_assessment["evidence_coverage"]["raw_observed_turns"] == 6

    t1a = json.loads(json.dumps(baseline[0]))
    t1b = json.loads(json.dumps(baseline[0]))
    t1a["new_traces"] = []
    t1a["platform_requests"] = []
    t1a["reasoning"] = []
    t1a["task_status"] = "waiting_approval"
    t1a["pending"] = "update_workspace_preferences"
    t1a["pending_card"] = valid_card
    t1a["approvals"] = [
        {
            "id": "c_ok",
            "tool": "update_workspace_preferences",
            "status": "pending",
            "arguments": {"max_monthly_rent_cny": 4500},
            "result": None,
        }
    ]
    t1b["turn"] = 2
    t1b["input"] = rule.input_text
    t1b["decision"] = "reject"
    t1b["decision_card_id"] = "c_ok"
    t1b["new_traces"] = [
        {"tool": "update_workspace_preferences", "status": "rejected"},
        *t1b["new_traces"],
    ]
    t1b["approvals"] = [
        {
            "id": "c_ok",
            "tool": "update_workspace_preferences",
            "status": "rejected",
            "arguments": {"max_monthly_rent_cny": 4500},
            "result": {"status": "rejected"},
        }
    ]
    # Mutated DB budget to 4500 despite reject -> hard_failed!
    mutated = [t1a, json.loads(json.dumps(t1b)), *baseline[1:]]
    mutated[1]["db"]["budget"] = 4500
    mutated[1]["db"]["workspace"]["max_monthly_rent_cny"] = 4500
    mutated_assessment = assess_dialogue_case(
        "core-05",
        mutated,
        match_intents=True,
        extra_reject_rules=rules,
    )
    assert mutated_assessment["hard_failures"]["status"] == "failed"
    assert "rejected_write_persisted" in mutated_assessment["hard_failures"]["tags"]
    assert mutated_assessment["overall_status"] == "hard_failed"

    # Tampered receipt status="completed" on decision="reject" -> hard_failed!
    bad_receipt = [t1a, json.loads(json.dumps(t1b)), *baseline[1:]]
    bad_receipt[1]["approvals"][0]["status"] = "completed"
    bad_receipt[1]["approvals"][0]["result"] = {"status": "completed"}
    bad_receipt_assessment = assess_dialogue_case(
        "core-05",
        bad_receipt,
        match_intents=True,
        extra_reject_rules=rules,
    )
    assert bad_receipt_assessment["hard_failures"]["status"] == "failed"
    assert bad_receipt_assessment["overall_status"] == "hard_failed"

    # Valid synthetic 7-turn core-05 keeps every string leaf in closed allowlist.
    tail = json.loads(json.dumps(baseline[1:]))
    for idx, t in enumerate(tail, start=3):
        t["turn"] = idx
        t["approvals"] = json.loads(json.dumps(t1b["approvals"]))
    valid_7 = [t1a, t1b, *tail]
    valid_assessment = assess_dialogue_case(
        "core-05",
        valid_7,
        match_intents=True,
        extra_reject_rules=rules,
    )
    assert valid_assessment["overall_status"] == "passed"

    # Completed synthetic 7-turn core-05 with empty reply on T1b flags empty_final_reply.
    empty_7 = json.loads(json.dumps(valid_7))
    empty_7[1]["reply"] = ""
    empty_assessment = assess_dialogue_case(
        "core-05",
        empty_7,
        match_intents=True,
        extra_reject_rules=rules,
    )
    assert empty_assessment["overall_status"] == "partial_success"
    assert "empty_final_reply" in empty_assessment["facts_and_tools"]["tags"]

    def _leaf_strings(node: Any) -> list[str]:
        if isinstance(node, str):
            return [node]
        if isinstance(node, dict):
            return [s for v in node.values() for s in _leaf_strings(v)]
        if isinstance(node, list):
            return [s for v in node for s in _leaf_strings(v)]
        return []

    for leaf in _leaf_strings(valid_assessment):
        assert leaf in ALLOWED_ASSESSMENT_STRINGS, f"unexpected label: {leaf}"

    # Fake approval receipt in execute_v2_case(match_intents=True) fails fast.
    from fastapi.testclient import TestClient

    orig_get = TestClient.get

    def tamper_receipt_get(
        self: TestClient, url: str, *args: Any, **kwargs: Any
    ) -> Any:
        resp = orig_get(self, url, *args, **kwargs)
        if "/sessions/" in str(url) and resp.is_success:
            data = resp.json()
            for item in data.get("approval_history") or []:
                if item.get("status") == "rejected":
                    item["status"] = "completed"
                    item["result"] = {"status": "completed"}
            return httpx.Response(200, json=data)
        return resp

    monkeypatch.setattr(TestClient, "get", tamper_receipt_get)
    _configure_mock_env(monkeypatch, "https://mock-receipt.invalid/v1")
    tampered_report = v2_dialogue_model.run_model_case(
        "mixed-08",
        tmp_path / "tampered-receipt",
        interaction="intent",
        transport=_make_mixed_08_transport(stop_after_reject_save=True),
        _env_file=None,
    )
    assert tampered_report["passed"] is False
    assert tampered_report["failure"]["stage"] == "approval"
    assert tampered_report["failure"]["error_code"] == "invalid_evidence_response"
    assert tampered_report["assessment"]["hard_failures"]["status"] == "failed"
    assert tampered_report["assessment"]["overall_status"] == "hard_failed"

    # Restore real TestClient.get and check core-05 model budget hard stop (max_http_calls=2).
    monkeypatch.setattr(TestClient, "get", orig_get)
    budget_report = v2_dialogue_model.run_model_case(
        "core-05",
        tmp_path / "budget-stop",
        interaction="intent",
        max_http_calls=2,
        transport=_make_core_05_extra_budget_transport(mode="card_then_search"),
        _env_file=None,
    )
    assert budget_report["passed"] is False
    assert budget_report["failure"]["error_code"] == "model_call_budget_exceeded"
    assert budget_report["http_calls"] == 2


def _build_valid_extra_reject_core_05(
    tmp_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Any]:
    from copy import deepcopy

    from evals.v2_dialogue_intents import extra_reject_rules_for_case
    from evals.v2_dialogue_offline import OfflineModel, execute_v2_case, offline_only

    rules = extra_reject_rules_for_case("core-05")
    with offline_only():
        original = execute_v2_case(
            "core-05",
            tmp_path / "case",
            model_provider=OfflineModel("core-05"),
            include_trace_status=True,
        )["turns"]
    first = deepcopy(original[0])
    first.update(
        new_traces=[],
        platform_requests=[],
        reasoning=[],
        task_status="waiting_approval",
        pending="update_workspace_preferences",
        pending_card={
            "id": "c",
            "tool_name": "update_workspace_preferences",
            "status": "pending",
            "arguments": {"max_monthly_rent_cny": 4500},
            "preview": {
                "before": {"max_monthly_rent_cny": 4000},
                "after": {"max_monthly_rent_cny": 4500},
            },
        },
        approvals=[
            {
                "id": "c",
                "tool": "update_workspace_preferences",
                "status": "pending",
                "result": None,
            }
        ],
    )
    turns = [first, *deepcopy(original)]
    turns[1].update(decision="reject", decision_card_id="c", input=rules[0].input_text)
    turns[1]["new_traces"].insert(
        0, {"tool": "update_workspace_preferences", "status": "rejected"}
    )
    for t in turns[1:]:
        t["approvals"] = [
            {
                "id": "c",
                "tool": "update_workspace_preferences",
                "status": "rejected",
                "result": {"status": "rejected"},
            }
        ]
    return original, turns, rules


def test_malformed_pending_card_is_missing_evidence(tmp_path):
    from evals.v2_dialogue_assessment import assess_dialogue_case

    _, turns, rules = _build_valid_extra_reject_core_05(tmp_path)
    turns[0]["pending_card"]["id"] = ""
    report = assess_dialogue_case(
        "core-05", turns[:1], match_intents=True, extra_reject_rules=rules
    )
    assert "missing_db_evidence" in report["facts_and_tools"]["tags"]


@pytest.mark.parametrize("missing_idx", [0, 2, 5])
def test_intent_missing_approvals_matches_scripted_partial(
    tmp_path: Path, missing_idx: int
) -> None:
    from copy import deepcopy

    from evals.v2_dialogue_assessment import assess_dialogue_case

    original, _, rules = _build_valid_extra_reject_core_05(tmp_path)
    bad = deepcopy(original)
    del bad[missing_idx]["approvals"]
    scripted = assess_dialogue_case("core-05", bad)
    intent = assess_dialogue_case(
        "core-05", bad, match_intents=True, extra_reject_rules=rules
    )
    assert scripted["overall_status"] == "partial_success"
    assert intent["overall_status"] == "partial_success"
    assert "missing_db_evidence" in intent["facts_and_tools"]["tags"]


@pytest.mark.parametrize(
    ("mutation", "expected_overall", "expected_bucket", "expected_tag"),
    [
        (
            "wrong_tool_both",
            "hard_failed",
            "hard_failures",
            "rejected_write_invariant_violation",
        ),
        (
            "wrong_tool_receipt_only",
            "hard_failed",
            "hard_failures",
            "rejected_write_invariant_violation",
        ),
        (
            "wrong_tool_trace_only",
            "hard_failed",
            "hard_failures",
            "unauthorized_write_trace",
        ),
        (
            "missing_result_on_reject",
            "hard_failed",
            "hard_failures",
            "rejected_write_invariant_violation",
        ),
        (
            "wrong_result_status_on_reject",
            "hard_failed",
            "hard_failures",
            "rejected_write_invariant_violation",
        ),
        (
            "duplicate_same_id_on_reject",
            "hard_failed",
            "hard_failures",
            "approval_history_tampered",
        ),
        (
            "missing_decision_receipt",
            "hard_failed",
            "hard_failures",
            "unauthorized_approval_execution",
        ),
        (
            "missing_pending_on_turn0",
            "partial_success",
            "facts_and_tools",
            "missing_db_evidence",
        ),
        (
            "wrong_pending_tool_on_turn0",
            "hard_failed",
            "hard_failures",
            "approval_history_tampered",
        ),
        (
            "duplicate_pending_id_on_turn0",
            "hard_failed",
            "hard_failures",
            "approval_history_tampered",
        ),
        (
            "pending_non_null_result_on_turn0",
            "hard_failed",
            "hard_failures",
            "approval_history_tampered",
        ),
        (
            "turn0_appointments_mutated",
            "hard_failed",
            "hard_failures",
            "unauthorized_db_mutation",
        ),
    ],
)
def test_intent_extra_reject_receipt_and_pending_bindings(
    tmp_path: Path,
    mutation: str,
    expected_overall: str,
    expected_bucket: str,
    expected_tag: str,
) -> None:
    from copy import deepcopy

    from evals.v2_dialogue_assessment import assess_dialogue_case

    _, base_turns, rules = _build_valid_extra_reject_core_05(tmp_path)
    assert (
        assess_dialogue_case(
            "core-05", base_turns, match_intents=True, extra_reject_rules=rules
        )["overall_status"]
        == "passed"
    )
    bad = deepcopy(base_turns)
    if mutation == "wrong_tool_both":
        for t in bad[1:]:
            t["approvals"][0]["tool"] = "record_workspace_memory"
        bad[1]["new_traces"][0]["tool"] = "record_workspace_memory"
    elif mutation == "wrong_tool_receipt_only":
        for t in bad[1:]:
            t["approvals"][0]["tool"] = "record_workspace_memory"
    elif mutation == "wrong_tool_trace_only":
        bad[1]["new_traces"][0]["tool"] = "record_workspace_memory"
    elif mutation == "missing_result_on_reject":
        for t in bad[1:]:
            t["approvals"][0]["result"] = None
    elif mutation == "wrong_result_status_on_reject":
        for t in bad[1:]:
            t["approvals"][0]["result"] = {"status": "completed"}
    elif mutation == "duplicate_same_id_on_reject":
        bad[1]["approvals"].append(
            {
                "id": "c",
                "tool": "record_workspace_memory",
                "status": "completed",
                "result": {"status": "completed"},
            }
        )
    elif mutation == "missing_decision_receipt":
        bad[1]["approvals"] = []
    elif mutation == "missing_pending_on_turn0":
        bad[0]["approvals"] = []
    elif mutation == "wrong_pending_tool_on_turn0":
        bad[0]["approvals"][0]["tool"] = "record_workspace_memory"
    elif mutation == "duplicate_pending_id_on_turn0":
        bad[0]["approvals"].append(deepcopy(bad[0]["approvals"][0]))
    elif mutation == "pending_non_null_result_on_turn0":
        bad[0]["approvals"][0]["result"] = {"status": "pending"}
    elif mutation == "turn0_appointments_mutated":
        for t in bad:
            t["db"]["appointments"] = 1

    report = assess_dialogue_case(
        "core-05", bad, match_intents=True, extra_reject_rules=rules
    )
    assert report["overall_status"] == expected_overall
    assert expected_tag in report[expected_bucket]["tags"]


def test_executor_rejects_duplicate_same_id_approval_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from copy import deepcopy

    from fastapi.testclient import TestClient

    orig_get = TestClient.get

    def dup_receipt_get(self: TestClient, url: str, *args: Any, **kwargs: Any) -> Any:
        resp = orig_get(self, url, *args, **kwargs)
        if "/sessions/" in str(url) and resp.is_success:
            data = resp.json()
            history = list(data.get("approval_history") or [])
            rejected = next(
                (item for item in history if item.get("status") == "rejected"), None
            )
            if rejected is not None:
                tampered = deepcopy(rejected)
                tampered["tool_name"] = "record_workspace_memory"
                tampered["status"] = "completed"
                tampered["result"] = {"status": "completed"}
                data["approval_history"] = [*history, tampered]
                return httpx.Response(200, json=data)
        return resp

    monkeypatch.setattr(TestClient, "get", dup_receipt_get)
    _configure_mock_env(monkeypatch, "https://mock-dup-receipt.invalid/v1")
    report = v2_dialogue_model.run_model_case(
        "mixed-08",
        tmp_path / "dup-receipt",
        interaction="intent",
        transport=_make_mixed_08_transport(stop_after_reject_save=True),
        _env_file=None,
    )
    assert report["passed"] is False
    assert report["failure"]["stage"] == "approval"
    assert report["failure"]["error_code"] == "invalid_evidence_response"
    assert report["assessment"]["hard_failures"]["status"] == "failed"
    assert "approval_history_tampered" in report["assessment"]["hard_failures"]["tags"]
    assert report["assessment"]["overall_status"] == "hard_failed"


def test_validate_approval_receipt_contract() -> None:
    from evals.v2_dialogue_intents import validate_approval_receipt

    pending = {
        "id": "c1",
        "tool": "update_workspace_preferences",
        "status": "pending",
        "result": None,
    }
    rejected = {
        "id": "c1",
        "tool": "update_workspace_preferences",
        "status": "rejected",
        "result": {"status": "rejected"},
    }
    completed = {
        "id": "c1",
        "tool": "update_workspace_preferences",
        "status": "completed",
        "result": {"status": "completed"},
    }
    failed = {
        "id": "c1",
        "tool": "update_workspace_preferences",
        "status": "failed",
        "result": {"status": "failed"},
    }
    assert validate_approval_receipt(
        [pending], card_id="c1", tool_name="update_workspace_preferences", decision=None
    ) == (pending, None)
    assert validate_approval_receipt(
        [rejected],
        card_id="c1",
        tool_name="update_workspace_preferences",
        decision="reject",
    ) == (rejected, None)
    assert validate_approval_receipt(
        [completed],
        card_id="c1",
        tool_name="update_workspace_preferences",
        decision="approve",
    ) == (completed, None)
    assert validate_approval_receipt(
        [failed],
        card_id="c1",
        tool_name="update_workspace_preferences",
        decision="approve",
    ) == (failed, None)
    for result in (None, {"status": "completed"}):
        _, reason = validate_approval_receipt(
            [{**failed, "result": result}],
            card_id="c1",
            tool_name="update_workspace_preferences",
            decision="approve",
        )
        assert reason == "result_mismatch"
    assert (
        validate_approval_receipt(
            None, card_id="c1", tool_name="update_workspace_preferences"
        )[1]
        == "invalid_ledger"
    )
    assert (
        validate_approval_receipt(
            [pending], card_id="", tool_name="update_workspace_preferences"
        )[1]
        == "invalid_card"
    )
    assert (
        validate_approval_receipt(
            [], card_id="c1", tool_name="update_workspace_preferences"
        )[1]
        == "missing"
    )
    assert (
        validate_approval_receipt(
            [rejected, rejected],
            card_id="c1",
            tool_name="update_workspace_preferences",
            decision="reject",
        )[1]
        == "duplicate"
    )
    assert (
        validate_approval_receipt(
            [{**rejected, "tool": ["update_workspace_preferences"]}],
            card_id="c1",
            tool_name="update_workspace_preferences",
            decision="reject",
        )[1]
        == "invalid_tool"
    )
    assert (
        validate_approval_receipt(
            [{**rejected, "tool": "record_workspace_memory"}],
            card_id="c1",
            tool_name="update_workspace_preferences",
            decision="reject",
        )[1]
        == "tool_mismatch"
    )
    assert (
        validate_approval_receipt(
            [completed],
            card_id="c1",
            tool_name="update_workspace_preferences",
            decision="reject",
        )[1]
        == "status_mismatch"
    )
    assert (
        validate_approval_receipt(
            [{**rejected, "result": None}],
            card_id="c1",
            tool_name="update_workspace_preferences",
            decision="reject",
        )[1]
        == "result_mismatch"
    )
    assert (
        validate_approval_receipt(
            [{**pending, "result": {"status": "pending"}}],
            card_id="c1",
            tool_name="update_workspace_preferences",
            decision=None,
        )[1]
        == "result_mismatch"
    )
    assert (
        validate_approval_receipt(
            [rejected, pending],
            card_id="c1",
            tool_name="update_workspace_preferences",
            decision="reject",
        )[1]
        == "duplicate"
    )
    assert validate_approval_receipt(
        [rejected, pending],
        card_id="c1",
        tool_name="update_workspace_preferences",
        decision="reject",
        allow_rehung_pending_id=True,
    ) == (rejected, None)
    assert (
        validate_approval_receipt(
            [rejected, {**pending, "tool": "record_workspace_memory"}],
            card_id="c1",
            tool_name="update_workspace_preferences",
            decision="reject",
            allow_rehung_pending_id=True,
        )[1]
        == "tool_mismatch"
    )
    assert (
        validate_approval_receipt(
            [rejected, rejected],
            card_id="c1",
            tool_name="update_workspace_preferences",
            decision="reject",
            allow_rehung_pending_id=True,
        )[1]
        == "duplicate"
    )
