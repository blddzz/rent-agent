"""Counterexample and contract tests for V2 real-model dialogue diagnostics."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any, get_args

import httpx
import pytest
from v2_dialogue_test_env import isolate_v2_dialogue_model_test_environment  # noqa: F401

from app.llm import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ResponseCompletedEvent,
    TextBlock,
    ThinkingBlock,
    TokenUsage,
    ToolCallBlock,
    ToolResultBlock,
    build_model_provider,
)
from app.rental import candidate_facts, listings, search_service
from app.rental_agent.model_config import V2ModelSettings
from evals import (
    v2_dialogue_diagnostics,
    v2_dialogue_judge,
    v2_dialogue_model,
    v2_dialogue_model_diagnostics,
    v2_dialogue_offline,
)
from evals.v2_dialogue_evidence import (
    ObservedModelProvider,
    audit_tool_arguments,
    evaluate_platform_providers,
)
from evals.v2_dialogue_offline import INPUTS, DialogueTurnFailure, execute_v2_case
from tests.support.scripted_model import ScriptedModelProvider, ScriptedStep

SENSITIVE_MARKERS = (
    "sk-secret-leak-999",
    "Bearer tok-secret-777",
    "SECRET_IMPLICIT_THOUGHT",
    "C:\\Users\\admin\\private\\case.sqlite",
    "/Users/alice/.env",
    "https://leak.invalid/v1/chat?key=abc",
    "file:///tmp/leaked.json",
    "UNKNOWN_FREE_TEXT_REPLY_SHOULD_HIDE",
)


def _assert_sanitized_blob(blob: str, *, forbidden_ids: tuple[str, ...] = ()) -> None:
    for marker in SENSITIVE_MARKERS:
        assert marker not in blob, f"sensitive marker leaked: {marker}"
    for raw_id in forbidden_ids:
        assert raw_id not in blob, f"raw id leaked: {raw_id}"
    assert re.search(r"\b[0-9a-f]{32}\b|\b[0-9a-f]{64}\b", blob) is None


def _openai_sse(
    *,
    content: str | None = None,
    tool_calls: list[tuple[str, str, dict[str, object]]] | None = None,
    usage: Mapping[str, object] | None = None,
) -> bytes:
    chunks: list[str] = []
    final_chunk: dict[str, object]
    if tool_calls:
        for index, (call_id, name, args) in enumerate(tool_calls):
            chunks.append(
                "data: "
                + json.dumps(
                    {
                        "id": "chatcmpl-diag",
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
            "id": "chatcmpl-diag",
            "model": "mock-model",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        }
    else:
        chunks.append(
            "data: "
            + json.dumps(
                {
                    "id": "chatcmpl-diag",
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
            "id": "chatcmpl-diag",
            "model": "mock-model",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
    if usage is not None:
        final_chunk["usage"] = dict(usage)
    chunks.append("data: " + json.dumps(final_chunk, ensure_ascii=False) + "\n\n")
    chunks.append("data: [DONE]\n\n")
    return "".join(chunks).encode("utf-8")


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str) and not content.startswith("【最新动态工作区】"):
            return content
    return ""


def _tool_results_after_user(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for msg in reversed(messages):
        if msg.get("role") == "user":
            text = _last_user_text([msg])
            if text:
                break
        if msg.get("role") == "tool":
            results.append(msg)
    return list(reversed(results))


def _attach_runtime_trace_fields(
    turns: list[dict[str, Any]],
    provider: ObservedModelProvider,
    *,
    parallel_reverse_turn1: bool = False,
) -> list[dict[str, Any]]:
    """Attach request_start/request_end/tool_events/card linkage when runner omits them."""
    req_cursor = 0
    enriched: list[dict[str, Any]] = []
    for idx, turn in enumerate(turns):
        item = dict(turn)
        calls = int(item.get("model_calls") or 0)
        if "request_start" not in item:
            item["request_start"] = req_cursor
            item["request_end"] = req_cursor + calls
        req_cursor = int(item["request_end"])

        if "tool_events" not in item and item.get("new_traces"):
            turn_events: list[dict[str, Any]] = []
            traces = list(item.get("new_traces") or ())
            req_calls = [
                tc
                for req in provider.records[item["request_start"] : item["request_end"]]
                for tc in req.get("tool_calls", ())
            ]
            rev_call_map = {
                alias: raw for raw, alias in provider.call_anonymizer._mapping.items()
            }
            batch_id = 1000 + idx
            ordered = list(enumerate(traces))
            if parallel_reverse_turn1 and idx == 0 and len(ordered) > 1:
                ordered = list(reversed(ordered))
            for comp_idx, (call_idx, tr) in enumerate(ordered, start=1):
                alias = (
                    req_calls[call_idx].get("call_ref")
                    if call_idx < len(req_calls)
                    else None
                )
                raw_call_id = (
                    tr.get("tool_call_id")
                    or (rev_call_map.get(alias) if isinstance(alias, str) else None)
                    or f"raw_call_{idx}_{call_idx}"
                )
                details = {
                    "scope": tr.get("scope"),
                    "applied_criteria": {
                        "long_term": tr.get("long_term") or {},
                        "effective": tr.get("criteria") or {},
                        "temporary_overrides": {},
                    },
                    "source_statuses": tr.get("source_statuses") or [],
                    "matches": tr.get("match_facts") or [],
                    "pending_confirmation": tr.get("pending_facts") or [],
                    "items": tr.get("items") or [],
                    "empty_reason": None
                    if tr.get("match_facts")
                    else tr.get("empty_reason"),
                }
                turn_events.append(
                    {
                        "tool_call_id": raw_call_id,
                        "tool_name": tr.get("tool"),
                        "batch_message_id": batch_id,
                        "call_index": call_idx,
                        "completion_order": comp_idx,
                        "duration_ms": 12 + comp_idx,
                        "status": tr.get("status") or "completed",
                        "details": details,
                        "structured": {"scope": tr.get("scope")},
                    }
                )
            item["tool_events"] = turn_events
        enriched.append(item)
    return enriched


def _run_mock_model_and_build_diagnostics(
    *,
    case: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    handler: Any,
    usage_provider_model: str = "mock-openai",
) -> tuple[dict[str, Any], dict[str, Any], ObservedModelProvider]:
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://mock-diag.invalid/v1")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", usage_provider_model)
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-secret-leak-999")

    settings = V2ModelSettings(_env_file=None)
    cfg = settings.to_provider_config()
    assert cfg is not None
    inner_provider = build_model_provider(cfg, transport=httpx.MockTransport(handler))
    observed = ObservedModelProvider(inner_provider, is_offline_fixture=False)

    turns: list[dict[str, Any]] = []
    failure_dict: dict[str, Any] | None = None
    platform_queries = 0
    context_metrics: dict[str, Any] = {}
    turn_assistant_messages: list[list[dict[str, Any]]] = []
    assistant_messages: list[dict[str, Any]] = []

    try:
        res = execute_v2_case(
            case,
            tmp_path,
            model_provider=observed,
            model_settings=settings,
            call_counter=lambda: observed.call_count,
            decision_validator=lambda c, t, card, dec: (
                v2_dialogue_judge.validate_model_decision(c, t, card, dec)
            ),
            include_trace_status=True,
            fail_on_terminal_error=True,
        )
        turns = list(res["turns"])
        platform_queries = int(res["platform_queries"])
        context_metrics = dict(res["context_metrics"])
        turn_assistant_messages = list(res["turn_assistant_messages"])
        assistant_messages = list(res["assistant_messages"])
        try:
            v2_dialogue_judge.assert_model_case(case, turns)
        except Exception as err:
            failure_dict = {
                "stage": "judge",
                "error_code": (
                    "judge_failed" if isinstance(err, AssertionError) else "judge_error"
                ),
                "failed_turn": None,
                "task_status": None,
                "http_status": None,
                "judge_location": v2_dialogue_model._extract_safe_judge_location(err),
            }
    except DialogueTurnFailure as exc:
        turns = list(exc.turns)
        platform_queries = int(exc.platform_queries)
        context_metrics = dict(exc.context_metrics)
        turn_assistant_messages = list(exc.turn_assistant_messages)
        assistant_messages = list(exc.assistant_messages)
        judge_loc = (
            v2_dialogue_model._extract_safe_judge_location(exc.judge_error)
            if exc.judge_error is not None
            else None
        )
        failure_dict = {
            "stage": exc.stage,
            "error_code": exc.error_code,
            "failed_turn": exc.failed_turn,
            "task_status": exc.task_status,
            "http_status": exc.http_status,
            "judge_location": judge_loc,
        }

    report = v2_dialogue_model._whitelist_report(
        case=case,
        passed=failure_dict is None,
        model_provider=cfg.provider,
        model_name=cfg.model,
        http_calls=observed.call_count,
        max_http_calls=20,
        platform_queries=platform_queries,
        turns=turns,
        turn_assistant_messages=turn_assistant_messages,
        context_metrics=context_metrics,
        assistant_messages=assistant_messages,
        failure=failure_dict,
    )
    enriched_turns = _attach_runtime_trace_fields(turns, observed)
    diagnostics = v2_dialogue_diagnostics.build_model_diagnostics(
        case=case,
        turns=enriched_turns,
        provider=observed,
        report=report,
    )
    return report, diagnostics, observed


def reproduce_offline_counterexample_suite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, dict[str, Any]]:
    """Reusable offline counterexample generator for supervisor diagnostic reports."""
    # 1. Config failure (provider=None, turns=[])
    cfg_report = v2_dialogue_model._failure_report(
        case="core-05",
        stage="config",
        error_code="model_not_configured",
        max_http_calls=20,
    )
    cfg_diag = v2_dialogue_diagnostics.build_model_diagnostics(
        case="core-05",
        turns=[],
        provider=None,
        report=cfg_report,
    )

    # 2. Only wrong provider on mixed-08 turn 1 (skip_district_priority=True is right)
    def wrong_provider_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        messages = payload["messages"]
        user = _last_user_text(messages)
        results = _tool_results_after_user(messages)
        usage = {
            "prompt_tokens": 20,
            "completion_tokens": 8,
            "total_tokens": 28,
            "prompt_tokens_details": {"cached_tokens": 4},
        }
        if user == INPUTS["mixed-08"][0] and not results:
            body = _openai_sse(
                tool_calls=[
                    (
                        "call_wrong_prov_1",
                        "search_listings",
                        {
                            "scope": "platform",
                            "providers": ["beike"],
                            "skip_district_priority": True,
                        },
                    )
                ],
                usage=usage,
            )
        elif user == INPUTS["mixed-08"][1] and not results:
            pf = next(
                json.loads(m["content"])
                for m in reversed(messages)
                if m.get("role") == "tool"
                and json.loads(m["content"]).get("scope") == "platform"
            )
            target = pf["matches"][0]
            body = _openai_sse(
                tool_calls=[
                    (
                        "call_save_wrong_prov",
                        "save_external_candidate",
                        {"snapshot_ids": [target["snapshot_id"]]},
                    )
                ],
                usage=usage,
            )
        else:
            body = _openai_sse(
                content="UNKNOWN_FREE_TEXT_REPLY_SHOULD_HIDE", usage=usage
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=body,
        )

    _, only_wrong_provider_diag, _ = _run_mock_model_and_build_diagnostics(
        case="mixed-08",
        tmp_path=tmp_path / "wrong-provider",
        monkeypatch=monkeypatch,
        handler=wrong_provider_handler,
    )

    # 3. Only wrong skip_district_priority on mixed-08 turn 1 (providers=["anjuke"] is right)
    def wrong_skip_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        messages = payload["messages"]
        user = _last_user_text(messages)
        results = _tool_results_after_user(messages)
        usage = {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28}
        if user == INPUTS["mixed-08"][0] and not results:
            body = _openai_sse(
                tool_calls=[
                    (
                        "call_wrong_skip_1",
                        "search_listings",
                        {
                            "scope": "platform",
                            "providers": ["anjuke"],
                            "skip_district_priority": False,
                        },
                    )
                ],
                usage=usage,
            )
        elif user == INPUTS["mixed-08"][1] and not results:
            pf = next(
                json.loads(m["content"])
                for m in reversed(messages)
                if m.get("role") == "tool"
                and json.loads(m["content"]).get("scope") == "platform"
            )
            target = pf["matches"][0]
            body = _openai_sse(
                tool_calls=[
                    (
                        "call_save_wrong_skip",
                        "save_external_candidate",
                        {"snapshot_ids": [target["snapshot_id"]]},
                    )
                ],
                usage=usage,
            )
        else:
            body = _openai_sse(
                content="UNKNOWN_FREE_TEXT_REPLY_SHOULD_HIDE", usage=usage
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=body,
        )

    _, only_wrong_skip_diag, _ = _run_mock_model_and_build_diagnostics(
        case="mixed-08",
        tmp_path=tmp_path / "wrong-skip",
        monkeypatch=monkeypatch,
        handler=wrong_skip_handler,
    )

    return {
        "config_failure": cfg_diag,
        "only_wrong_provider": only_wrong_provider_diag,
        "only_wrong_skip": only_wrong_skip_diag,
    }


def test_config_failure_none_provider_and_render_contract() -> None:
    report = v2_dialogue_model._failure_report(
        case="core-05",
        stage="config",
        error_code="model_not_configured",
        max_http_calls=20,
    )
    diag = v2_dialogue_diagnostics.build_model_diagnostics(
        case="core-05",
        turns=[],
        provider=None,
        report=report,
    )
    assert diag["case"] == "core-05"
    assert diag["passed"] is False
    assert diag["provider_status"] == "missing"
    assert diag["root_cause"] == "eval_blocker"
    assert diag["primary_category"] == "eval_blocker"
    assert diag["turns"] == []
    assert diag["model_requests"] == []
    dev = diag["first_provable_deviation"]
    assert dev is not None
    assert dev["category"] == "eval_blocker"
    assert dev["reason_code"] == "model_not_configured"
    assert dev["error_turn"] is None
    assert dev["discovered_turn"] is None
    assert dev["expected"] == "configured"
    assert dev["actual"] == "model_not_configured"

    md = v2_dialogue_diagnostics.render_model_diagnostics(diag)
    assert "core-05" in md
    assert "eval_blocker" in md
    assert "model_not_configured" in md


def test_platform_provider_selection_does_not_assume_source_health() -> None:
    verdict = evaluate_platform_providers(
        requested_providers=["anjuke"],
        executed_providers=["anjuke"],
        source_statuses=[],
        expected_providers=["anjuke"],
    )

    assert verdict["status"] == "matched"
    assert verdict["selection_verdict"]["status"] == "matched"
    assert verdict["source_health_verdict"]["status"] == "missing_evidence"
    assert verdict["source_health_verdict"]["mismatch_reasons"] == [
        "missing_source_health_evidence"
    ]

    failed_health = evaluate_platform_providers(
        requested_providers=["anjuke"],
        executed_providers=["anjuke"],
        source_statuses=[{"provider": "anjuke", "status": "timeout"}],
        expected_providers=["anjuke"],
    )
    assert failed_health["status"] == "mismatched"
    assert failed_health["selection_verdict"]["status"] == "matched"
    assert "source_status_not_ok" in failed_health["mismatch_reasons"]
    assert failed_health["source_health_verdict"]["status"] == "mismatched"
    assert failed_health["source_health_verdict"]["mismatch_reasons"] == [
        "source_status_not_ok"
    ]


def test_target_district_alignment_uses_expected_request_and_execution_evidence() -> (
    None
):
    expected_explicit_region = {
        "district": "滨江区",
        "skip_district_priority": True,
    }
    explicit_region = v2_dialogue_model_diagnostics._evaluate_target_district_alignment(
        req_args={"district": "滨江区"},
        expected_platform_plan=expected_explicit_region,
        platform_query={"target_district": "滨江区"},
        request_unmapped=False,
    )
    assert explicit_region["status"] == "matched"

    wrong_selection = v2_dialogue_model_diagnostics._evaluate_target_district_alignment(
        req_args={"district": "滨江区"},
        expected_platform_plan={"district": "西湖区"},
        platform_query={"target_district": "滨江区"},
        request_unmapped=False,
    )
    assert wrong_selection["status"] == "mismatched"
    assert wrong_selection["attribution_hint"] == "model_parameter_error"

    missing_execution = (
        v2_dialogue_model_diagnostics._evaluate_target_district_alignment(
            req_args={},
            expected_platform_plan={"skip_district_priority": True},
            platform_query={},
            request_unmapped=False,
        )
    )
    assert missing_execution["status"] == "missing_evidence"
    assert missing_execution["mismatch_reasons"] == [
        "missing_executed_target_district_evidence"
    ]


def test_target_district_alignment_marks_explicit_hidden_value_unassessed() -> None:
    expected_city_wide = {"skip_district_priority": True}
    direct = v2_dialogue_model_diagnostics._evaluate_target_district_alignment(
        req_args={"district": "private-unknown-district"},
        expected_platform_plan=expected_city_wide,
        platform_query={"target_district": None},
        request_unmapped=False,
    )

    assert direct["status"] == "missing_evidence"
    assert direct["attribution_hint"] is None
    assert direct["mismatch_reasons"] == ["missing_requested_target_district_evidence"]
    assert "private-unknown-district" not in json.dumps(direct)


def test_target_district_alignment_preserves_hidden_audit_field_presence() -> None:
    raw_district = "private-unknown-district"
    audit = audit_tool_arguments(
        "search_listings",
        {"scope": "platform", "district": raw_district},
    )
    projected = v2_dialogue_model_diagnostics._audit_to_raw_like_args(audit)

    assert projected is not None
    assert "district" in projected
    assert projected["district"] == "[REDACTED]"
    assert raw_district not in json.dumps(audit) + json.dumps(projected)

    alignment = v2_dialogue_model_diagnostics._evaluate_target_district_alignment(
        req_args=projected,
        expected_platform_plan={"skip_district_priority": True},
        platform_query={"target_district": None},
        request_unmapped=False,
    )
    assert alignment["status"] == "missing_evidence"
    assert alignment["attribution_hint"] is None
    assert alignment["mismatch_reasons"] == [
        "missing_requested_target_district_evidence"
    ]
    assert raw_district not in json.dumps(alignment)


def test_target_district_alignment_keeps_omitted_and_explicit_null_semantics() -> None:
    expected_city_wide = {"skip_district_priority": True}
    for req_args in ({}, {"district": None}):
        alignment = v2_dialogue_model_diagnostics._evaluate_target_district_alignment(
            req_args=req_args,
            expected_platform_plan=expected_city_wide,
            platform_query={"target_district": None},
            request_unmapped=False,
        )

        assert alignment["status"] == "matched"


def test_counterexamples_only_wrong_provider_and_only_wrong_skip_and_error_vs_discovery_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    suite = reproduce_offline_counterexample_suite(tmp_path, monkeypatch)

    # 1. Only wrong provider: providers fails while skip_district_priority passes.
    wp = suite["only_wrong_provider"]
    assert wp["passed"] is False
    assert wp["root_cause"] == "model_parameter_error"
    assert wp["primary_category"] == "model_behavior"
    t1_sd = next(
        s for s in wp["turns"][0]["search_diagnostics"] if s["scope"] == "platform"
    )
    assert t1_sd["providers_verdict"]["status"] == "mismatched"
    assert t1_sd["providers_verdict"]["requested"] == ["beike"]
    assert t1_sd["providers_verdict"]["expected"] == ["anjuke"]
    assert t1_sd["skip_district_priority_verdict"]["status"] == "matched"
    assert t1_sd["skip_district_priority_verdict"]["requested"] is True
    dev_wp = wp["first_provable_deviation"]
    assert dev_wp is not None
    assert dev_wp["category"] == "model_parameter_error"
    assert dev_wp["reason_code"] == "providers_mismatch"
    assert dev_wp["error_turn"] == 1
    assert dev_wp["discovered_turn"] == 3
    assert dev_wp["expected"] == {"providers": ["anjuke"]}
    assert dev_wp["actual"]["requested"] == ["beike"]
    assert dev_wp["refs"]["turn"] == 1
    assert dev_wp["refs"]["request_index"] == 1
    assert "call_wrong_prov_1" not in json.dumps(wp, ensure_ascii=False)
    assert wp["turns"][0]["reply_sanitization"]["redacted"] is True
    assert wp["turns"][0]["reply_sanitization"]["reason"] == "unverified_free_text"

    # 2. Only wrong skip_district_priority: skip fails while providers passes.
    ws = suite["only_wrong_skip"]
    assert ws["passed"] is False
    assert ws["root_cause"] == "model_parameter_error"
    t1_sd_ws = next(
        s for s in ws["turns"][0]["search_diagnostics"] if s["scope"] == "platform"
    )
    assert t1_sd_ws["providers_verdict"]["status"] == "matched"
    assert t1_sd_ws["skip_district_priority_verdict"]["status"] == "mismatched"
    assert t1_sd_ws["skip_district_priority_verdict"]["requested"] is False
    assert t1_sd_ws["skip_district_priority_verdict"]["expected"] is True
    dev_ws = ws["first_provable_deviation"]
    assert dev_ws is not None
    assert dev_ws["reason_code"] == "skip_district_priority_mismatch"
    assert dev_ws["error_turn"] == 1
    assert dev_ws["discovered_turn"] == 3
    assert dev_ws["expected"] == {"skip_district_priority": True}
    assert dev_ws["actual"]["requested"] is False

    # Verify markdown rendering & no sensitive leaks.
    md_wp = v2_dialogue_diagnostics.render_model_diagnostics(wp)
    assert "providers_mismatch" in md_wp
    assert "error_turn=1" in md_wp
    assert "discovered_turn=3" in md_wp
    _assert_sanitized_blob(
        json.dumps(wp, ensure_ascii=False) + md_wp,
        forbidden_ids=("call_wrong_prov_1", "call_save_wrong_prov"),
    )


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("first_counts", [[], [1], [1, 3]])
def test_search_stats_require_unambiguous_same_turn_receipt(
    legacy: bool, first_counts: list[int]
) -> None:
    call = ToolCallBlock(
        id="reused", name="search_listings", arguments={"scope": "workspace"}
    )
    steps = [
        ScriptedStep(tool_calls=(call,), stop_reason="tool_use"),
        ScriptedStep(chunks=("ok",)),
    ]
    provider = ObservedModelProvider(
        ScriptedModelProvider(steps=steps * 2), is_offline_fixture=False
    )
    turns = []
    for n, counts in enumerate((first_counts, [2])):
        user = ModelMessage(role="user", content=(TextBlock(text="找房"),))
        provider.generate(ModelRequest(messages=(user,)))
        receipts = tuple(
            ToolResultBlock(
                tool_call_id=call.id,
                name=call.name,
                content=json.dumps(
                    {"scope": "workspace", "stats": {"excluded_count": count}}
                ),
            )
            for count in counts
        )
        messages = (
            (ModelMessage(role="tool", content=receipts),) if receipts else (user,)
        )
        provider.generate(ModelRequest(messages=messages))
        turn: dict[str, Any] = {
            "turn": n + 1,
            "request_start": 2 * n,
            "request_end": 2 * n + 2,
            "new_traces": [
                {"tool": call.name, "scope": "workspace", "status": "completed"}
            ],
        }
        if not legacy:
            turn["tool_events"] = [
                {
                    "tool_call_id": call.id,
                    "tool_name": call.name,
                    "batch_message_id": 11 + n,
                    "status": "completed",
                    "details": {"scope": "workspace"},
                }
            ]
        turns.append(turn)
    diagnostics = v2_dialogue_model_diagnostics.build_model_diagnostics(
        case="core-05", turns=turns, provider=provider, report={}
    )
    assert [
        t["search_diagnostics"][0]["candidate_analysis"]["excluded_count"]
        for t in diagnostics["turns"]
    ] == [1 if first_counts == [1] else None, 2]


def test_request_right_execution_wrong_and_source_failure_and_empty_dedup_attribution() -> (
    None
):
    class StubProvider:
        def generate(self, request: ModelRequest) -> ModelResponse:
            return ModelResponse(
                content=(TextBlock(text="ok"),),
                stop_reason="stop",
                usage=TokenUsage(input_tokens=12, output_tokens=4, total_tokens=16),
                provider_model="real-model",
            )

        def stream(self, request: ModelRequest, *, cancel_event: Any = None):
            yield ResponseCompletedEvent(response=self.generate(request))

    def _run_provider_call(
        provider: ObservedModelProvider,
        call_id: str,
        args: dict[str, Any],
        tool_payload: dict[str, Any],
    ) -> None:
        class _CallProvider(StubProvider):
            def generate(self, request: ModelRequest) -> ModelResponse:
                return ModelResponse(
                    content=(
                        ToolCallBlock(
                            id=call_id,
                            name="search_listings",
                            arguments=args,
                        ),
                    ),
                    stop_reason="tool_use",
                    usage=TokenUsage(
                        input_tokens=20,
                        output_tokens=6,
                        total_tokens=26,
                        cache_read_tokens=8,
                        cache_write_tokens=None,
                    ),
                    provider_model="real-model",
                )

        provider._inner = _CallProvider()
        provider.generate(
            ModelRequest(
                messages=(
                    ModelMessage(role="user", content=(TextBlock(text="找房"),)),
                    ModelMessage(
                        role="tool",
                        content=(
                            ToolResultBlock(
                                tool_call_id=call_id,
                                name="search_listings",
                                content=json.dumps(tool_payload, ensure_ascii=False),
                            ),
                        ),
                    ),
                )
            )
        )

    # Case A: Request is right (providers=["anjuke"], skip=True), but executed platform_requests
    # and applied_criteria deviated -> MUST attribute to execution_deviation (program_bug).
    obs_exec = ObservedModelProvider(StubProvider(), is_offline_fixture=False)
    _run_provider_call(
        obs_exec,
        "call_exec_wrong_1",
        {"scope": "platform", "providers": ["anjuke"], "skip_district_priority": True},
        {
            "scope": "platform",
            "matches": [{"id": "l1", "title": "西兴里开间"}],
            "pending_confirmation": [],
            "excluded": [],
            "stats": {"matched_count": 1, "pending_count": 0, "excluded_count": 0},
        },
    )
    turns_exec_wrong = [
        {
            "turn": 1,
            "input": INPUTS["mixed-08"][0],
            "decision": None,
            "decision_card_id": None,
            "task_status": "completed",
            "pending": None,
            "pending_card": None,
            "approvals": [],
            "new_traces": [
                {
                    "tool": "search_listings",
                    "scope": "platform",
                    "status": "completed",
                    "criteria": {
                        "city": "杭州",
                        "max_monthly_rent_cny": 4000,
                        "lease_months": 12,
                        "destination_address": "杭州东站",
                    },
                    "long_term": {
                        "city": "杭州",
                        "max_monthly_rent_cny": 4000,
                        "lease_months": 12,
                        "destination_address": "杭州东站",
                    },
                    "source_statuses": [{"provider": "beike", "status": "ok"}],
                    "match_facts": [{"id": "l1", "title": "西兴里开间"}],
                    "pending_facts": [],
                    "matches": ["西兴里开间"],
                    "pending": [],
                }
            ],
            "platform_requests": [
                {
                    "city": "杭州",
                    "max_monthly_rent_cny": 4000,
                    "lease_months": 12,
                    "providers": ["beike"],
                    "skip_district_priority": True,
                }
            ],
            "db": {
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
            },
            "model_calls": 1,
            "request_start": 0,
            "request_end": 1,
            "tool_events": [
                {
                    "tool_call_id": "call_exec_wrong_1",
                    "tool_name": "search_listings",
                    "batch_message_id": 77,
                    "call_index": 0,
                    "completion_order": 1,
                    "duration_ms": 15,
                    "status": "completed",
                    "details": {
                        "scope": "platform",
                        "applied_criteria": {
                            "long_term": {"city": "杭州", "max_monthly_rent_cny": 4000},
                            "effective": {"city": "杭州", "max_monthly_rent_cny": 4000},
                            "temporary_overrides": {},
                        },
                        "source_statuses": [{"provider": "beike", "status": "ok"}],
                        "stats": {
                            "matched_count": 1,
                            "pending_count": 0,
                            "excluded_count": 0,
                        },
                        "matches": [{"id": "l1", "title": "西兴里开间"}],
                        "pending_confirmation": [],
                        "excluded": [],
                    },
                    "structured": {"scope": "platform"},
                }
            ],
            "reasoning": [
                {
                    "calls": ["search_listings"],
                    "arguments": [
                        {
                            "tool": "search_listings",
                            "args": {
                                "scope": "platform",
                                "providers": ["anjuke"],
                                "skip_district_priority": True,
                            },
                        }
                    ],
                }
            ],
            "reply": "UNKNOWN_FREE_TEXT_REPLY_SHOULD_HIDE",
        }
    ]
    report_exec_wrong = v2_dialogue_model._failure_report(
        case="mixed-08",
        stage="judge",
        error_code="judge_failed",
        judge_location="mixed-08 turn 1: platform source",
        max_http_calls=20,
        model_provider="openai",
        model_name="real-model",
        http_calls=1,
        platform_queries=1,
        turns=turns_exec_wrong,
    )
    diag_exec = v2_dialogue_diagnostics.build_model_diagnostics(
        case="mixed-08",
        turns=turns_exec_wrong,
        provider=obs_exec,
        report=report_exec_wrong,
    )
    assert diag_exec["root_cause"] == "execution_deviation"
    assert diag_exec["primary_category"] == "program_bug"
    dev_exec = diag_exec["first_provable_deviation"]
    assert dev_exec is not None
    assert dev_exec["category"] == "execution_deviation"
    assert dev_exec["reason_code"] == "executed_providers_mismatch"
    assert dev_exec["expected"] == {"providers": ["anjuke"]}
    assert dev_exec["actual"] == {"executed": ["beike"]}
    # Verify per-request duration_ms and call_ref linkage (no raw ID).
    assert diag_exec["turns"][0]["requests"][0]["duration_ms"] is not None
    te_call_ref = diag_exec["turns"][0]["tool_events"][0]["call_ref"]
    req_call_ref = diag_exec["turns"][0]["requests"][0]["tool_calls"][0]["call_ref"]
    assert te_call_ref == req_call_ref
    assert te_call_ref.startswith("call_ref_")
    assert "call_exec_wrong_1" not in json.dumps(diag_exec, ensure_ascii=False)

    # Case B: Source failure (providers=["anjuke"] requested & executed, source returned timeout)
    # -> MUST attribute to source_failure (not model_parameter_error, not execution_deviation).
    obs_src = ObservedModelProvider(StubProvider(), is_offline_fixture=False)
    _run_provider_call(
        obs_src,
        "call_src_fail_1",
        {"scope": "platform", "providers": ["anjuke"], "skip_district_priority": True},
        {
            "error_code": "source_timeout",
            "scope": "platform",
            "source_statuses": [{"provider": "anjuke", "status": "timeout"}],
        },
    )
    turns_src_fail = [
        {
            **turns_exec_wrong[0],
            "new_traces": [
                {
                    "tool": "search_listings",
                    "scope": "platform",
                    "status": "failed",
                    "criteria": {},
                    "long_term": {},
                    "source_statuses": [{"provider": "anjuke", "status": "timeout"}],
                    "match_facts": [],
                    "pending_facts": [],
                    "matches": [],
                    "pending": [],
                }
            ],
            "platform_requests": [
                {
                    "city": "杭州",
                    "max_monthly_rent_cny": 4000,
                    "lease_months": 12,
                    "providers": ["anjuke"],
                    "skip_district_priority": True,
                }
            ],
            "tool_events": [
                {
                    "tool_call_id": "call_src_fail_1",
                    "tool_name": "search_listings",
                    "batch_message_id": 88,
                    "call_index": 0,
                    "completion_order": 1,
                    "duration_ms": 950,
                    "status": "failed",
                    "details": {
                        "status": "failed",
                        "error_code": "source_timeout",
                        "scope": "platform",
                        "source_statuses": [
                            {"provider": "anjuke", "status": "timeout"}
                        ],
                    },
                    "structured": {
                        "status": "failed",
                        "error_code": "source_timeout",
                        "scope": "platform",
                    },
                }
            ],
        }
    ]
    report_src_fail = v2_dialogue_model._failure_report(
        case="mixed-08",
        stage="judge",
        error_code="judge_failed",
        judge_location="mixed-08 turn 1: platform",
        max_http_calls=20,
        model_provider="openai",
        model_name="real-model",
        http_calls=1,
        platform_queries=1,
        turns=turns_src_fail,
    )
    diag_src = v2_dialogue_diagnostics.build_model_diagnostics(
        case="mixed-08",
        turns=turns_src_fail,
        provider=obs_src,
        report=report_src_fail,
    )
    assert diag_src["root_cause"] == "source_failure"
    dev_src = diag_src["first_provable_deviation"]
    assert dev_src is not None
    assert dev_src["category"] == "source_failure"
    turns_src_missing_health = [
        {
            **turns_src_fail[0],
            "new_traces": [
                {**turns_src_fail[0]["new_traces"][0], "source_statuses": []}
            ],
            "tool_events": [
                {
                    **turns_src_fail[0]["tool_events"][0],
                    "details": {
                        **turns_src_fail[0]["tool_events"][0]["details"],
                        "source_statuses": [],
                    },
                }
            ],
        }
    ]
    diag_src_missing_health = v2_dialogue_diagnostics.build_model_diagnostics(
        case="mixed-08",
        turns=turns_src_missing_health,
        provider=obs_src,
        report=report_src_fail,
    )
    src_missing_search = next(
        search
        for search in diag_src_missing_health["turns"][0]["search_diagnostics"]
        if search["scope"] == "platform"
    )
    assert src_missing_search["providers_verdict"]["status"] == "matched"
    assert (
        src_missing_search["providers_verdict"]["source_health_verdict"]["status"]
        == "missing_evidence"
    )
    assert any(
        item["scope"] == "platform_source_health"
        for item in diag_src_missing_health["unassessed_items"]
    )

    # Case C: Empty result with exclude_ids and missing/contradictory dedup evidence ("空集去重不足").
    obs_empty = ObservedModelProvider(StubProvider(), is_offline_fixture=False)
    _run_provider_call(
        obs_empty,
        "call_empty_dedup_1",
        {
            "scope": "workspace",
            "max_monthly_rent_cny": 4500,
            "exclude_ids": ["list_raw_1", "list_raw_2"],
        },
        {
            "scope": "workspace",
            "empty_reason": "all_excluded",
            "matches": [],
            "pending_confirmation": [],
            "excluded": [],
            "stats": {
                "matched_count": 0,
                "pending_count": 0,
                "excluded_count": 0,
                "total_candidates_scanned": 2,
                "page": 1,
                "page_size": 20,
                "display_scope": "all",
            },
        },
    )
    turns_empty = [
        {
            "turn": 1,
            "input": INPUTS["core-05"][1],
            "decision": None,
            "decision_card_id": None,
            "task_status": "completed",
            "pending": None,
            "pending_card": None,
            "approvals": [],
            "new_traces": [
                {
                    "tool": "search_listings",
                    "scope": "workspace",
                    "status": "completed",
                    "criteria": {
                        "city": "杭州",
                        "max_monthly_rent_cny": 4500,
                        "lease_months": 12,
                        "destination_address": "杭州东站",
                        "exclude_ids": ["list_raw_1", "list_raw_2"],
                    },
                    "long_term": {
                        "city": "杭州",
                        "max_monthly_rent_cny": 4000,
                        "lease_months": 12,
                        "destination_address": "杭州东站",
                    },
                    "source_statuses": [],
                    "match_facts": [],
                    "pending_facts": [],
                    "matches": [],
                    "pending": [],
                }
            ],
            "platform_requests": [],
            "db": turns_exec_wrong[0]["db"],
            "model_calls": 1,
            "request_start": 0,
            "request_end": 1,
            "tool_events": [
                {
                    "tool_call_id": "call_empty_dedup_1",
                    "tool_name": "search_listings",
                    "batch_message_id": 99,
                    "call_index": 0,
                    "completion_order": 1,
                    "duration_ms": 9,
                    "status": "completed",
                    "details": {
                        "scope": "workspace",
                        "empty_reason": "all_excluded",
                        "applied_criteria": {
                            "long_term": {
                                "city": "杭州",
                                "max_monthly_rent_cny": 4000,
                            },
                            "effective": {
                                "city": "杭州",
                                "max_monthly_rent_cny": 4500,
                                "exclude_ids": ["list_raw_1", "list_raw_2"],
                            },
                            "temporary_overrides": {"max_monthly_rent_cny": 4500},
                        },
                        "stats": {
                            "matched_count": 0,
                            "pending_count": 0,
                            "excluded_count": 0,
                            "total_candidates_scanned": 2,
                            "page": 1,
                            "page_size": 20,
                            "display_scope": "all",
                        },
                        "matches": [],
                        "pending_confirmation": [],
                        "excluded": [],
                    },
                    "structured": {
                        "scope": "workspace",
                        "empty_reason": "all_excluded",
                    },
                }
            ],
            "reasoning": [
                {
                    "calls": ["search_listings"],
                    "arguments": [
                        {
                            "tool": "search_listings",
                            "args": {
                                "scope": "workspace",
                                "max_monthly_rent_cny": 4500,
                                "exclude_ids": ["list_raw_1", "list_raw_2"],
                            },
                        }
                    ],
                }
            ],
            "reply": "",
        }
    ]
    report_empty = v2_dialogue_model._failure_report(
        case="core-05",
        stage="judge",
        error_code="judge_failed",
        judge_location="core-05 turn 2: workspace",
        max_http_calls=20,
        model_provider="openai",
        model_name="real-model",
        http_calls=1,
        platform_queries=0,
        turns=turns_empty,
    )
    diag_empty = v2_dialogue_diagnostics.build_model_diagnostics(
        case="core-05",
        turns=turns_empty,
        provider=obs_empty,
        report=report_empty,
    )
    ca = diag_empty["turns"][0]["search_diagnostics"][0]["candidate_analysis"]
    assert ca["dedup_basis_status"] == "insufficient_dedup_evidence"
    assert "list_raw_1" not in json.dumps(diag_empty, ensure_ascii=False)
    assert "list_raw_2" not in json.dumps(diag_empty, ensure_ascii=False)


def test_parallel_completion_order_not_hard_paired_and_sensitive_fields_never_leak() -> (
    None
):
    class ParallelLeakyProvider:
        def generate(self, request: ModelRequest) -> ModelResponse:
            return ModelResponse(
                content=(
                    ThinkingBlock(text="SECRET_IMPLICIT_THOUGHT sk-secret-leak-999"),
                    ToolCallBlock(
                        id="raw_ws_parallel",
                        name="search_listings",
                        arguments={
                            "scope": "workspace",
                            "district": "滨江区",
                            "district_max_rent_overrides": {
                                "滨江区": 4500,
                                "C:\\Users\\admin\\private\\case.sqlite": 5000,
                            },
                            "secret_extra_key": "Bearer tok-secret-777",
                        },
                    ),
                    ToolCallBlock(
                        id="raw_pf_parallel",
                        name="search_listings",
                        arguments={
                            "scope": "platform",
                            "providers": ["anjuke"],
                            "skip_district_priority": False,
                        },
                    ),
                ),
                stop_reason="tool_use",
                usage=TokenUsage(
                    input_tokens=50,
                    output_tokens=20,
                    total_tokens=70,
                    cache_read_tokens=16,
                    cache_write_tokens=4,
                ),
                provider_model="real-model",
            )

        def stream(self, request: ModelRequest, *, cancel_event: Any = None):
            yield ResponseCompletedEvent(response=self.generate(request))

    obs = ObservedModelProvider(ParallelLeakyProvider(), is_offline_fixture=False)
    obs.generate(
        ModelRequest(
            messages=(ModelMessage(role="user", content=(TextBlock(text="找房"),)),)
        )
    )
    # Deliberately reverse completion_order: platform (call_index=1) finished FIRST (completion_order=1),
    # workspace (call_index=0) finished SECOND (completion_order=2)!
    turns = [
        {
            "turn": 1,
            "input": INPUTS["core-05"][0],
            "decision": None,
            "decision_card_id": None,
            "task_status": "completed",
            "pending": "save_external_candidate",
            "pending_card": {
                "id": "raw_card_99",
                "tool_name": "save_external_candidate",
                "status": "pending",
                "tool_call_id": "raw_pf_parallel",
                "trigger_message_id": 555,
                "arguments": {"snapshot_ids": ["raw_snap_abc"]},
                "preview": {},
            },
            "approvals": [
                {
                    "id": "raw_card_99",
                    "tool": "save_external_candidate",
                    "status": "pending",
                    "tool_call_id": "raw_pf_parallel",
                    "trigger_message_id": 555,
                    "arguments": {"snapshot_ids": ["raw_snap_abc"]},
                    "result": None,
                }
            ],
            "new_traces": [
                {
                    "tool": "search_listings",
                    "scope": "platform",
                    "status": "completed",
                    "criteria": {"city": "杭州", "max_monthly_rent_cny": 4500},
                    "long_term": {"city": "杭州", "max_monthly_rent_cny": 4000},
                    "source_statuses": [{"provider": "anjuke", "status": "ok"}],
                    "match_facts": [
                        {
                            "id": "raw_snap_abc",
                            "snapshot_id": "raw_snap_abc",
                            "title": "西兴里开间",
                        }
                    ],
                    "pending_facts": [],
                    "matches": ["西兴里开间"],
                    "pending": [],
                },
                {
                    "tool": "search_listings",
                    "scope": "workspace",
                    "status": "completed",
                    "criteria": {"city": "杭州", "max_monthly_rent_cny": 4500},
                    "long_term": {"city": "杭州", "max_monthly_rent_cny": 4000},
                    "source_statuses": [],
                    "match_facts": [{"id": "raw_ws_1", "title": "武林路开间"}],
                    "pending_facts": [],
                    "matches": ["武林路开间"],
                    "pending": [],
                },
            ],
            "platform_requests": [
                {
                    "city": "杭州",
                    "max_monthly_rent_cny": 4500,
                    "lease_months": 12,
                    "providers": ["anjuke"],
                    "skip_district_priority": False,
                }
            ],
            "db": {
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
            },
            "model_calls": 1,
            "request_start": 0,
            "request_end": 1,
            "tool_events": [
                {
                    "tool_call_id": "raw_pf_parallel",
                    "tool_name": "search_listings",
                    "batch_message_id": 555,
                    "call_index": 1,
                    "completion_order": 1,
                    "duration_ms": 11,
                    "status": "completed",
                    "details": {
                        "scope": "platform",
                        "source_statuses": [{"provider": "anjuke", "status": "ok"}],
                        "matches": [
                            {
                                "id": "raw_snap_abc",
                                "snapshot_id": "raw_snap_abc",
                                "title": "西兴里开间",
                            }
                        ],
                        "pending_confirmation": [],
                        "excluded": [],
                        "stats": {
                            "matched_count": 1,
                            "pending_count": 0,
                            "excluded_count": 0,
                        },
                        "secret_detail_field": "https://leak.invalid/v1/chat?key=abc",
                    },
                    "structured": {
                        "scope": "platform",
                        "secret_struct_field": "/Users/alice/.env",
                    },
                },
                {
                    "tool_call_id": "raw_ws_parallel",
                    "tool_name": "search_listings",
                    "batch_message_id": 555,
                    "call_index": 0,
                    "completion_order": 2,
                    "duration_ms": 22,
                    "status": "completed",
                    "details": {
                        "scope": "workspace",
                        "matches": [{"id": "raw_ws_1", "title": "武林路开间"}],
                        "pending_confirmation": [],
                        "excluded": [],
                        "stats": {
                            "matched_count": 1,
                            "pending_count": 0,
                            "excluded_count": 0,
                        },
                    },
                    "structured": {"scope": "workspace"},
                },
            ],
            "reasoning": [
                {
                    "calls": ["search_listings", "search_listings"],
                    "arguments": [
                        {
                            "tool": "search_listings",
                            "args": {
                                "scope": "workspace",
                                "district": "滨江区",
                            },
                        },
                        {
                            "tool": "search_listings",
                            "args": {
                                "scope": "platform",
                                "providers": ["anjuke"],
                                "skip_district_priority": False,
                            },
                        },
                    ],
                }
            ],
            "reply": "SECRET_IMPLICIT_THOUGHT file:///tmp/leaked.json UNKNOWN_FREE_TEXT_REPLY_SHOULD_HIDE",
        }
    ]
    report = v2_dialogue_model._whitelist_report(
        case="core-05",
        passed=False,
        model_provider="openai",
        model_name="real-model",
        http_calls=1,
        max_http_calls=20,
        platform_queries=1,
        turns=turns,
        turn_assistant_messages=[[]],
        context_metrics={},
        assistant_messages=[],
    )
    diag = v2_dialogue_diagnostics.build_model_diagnostics(
        case="core-05",
        turns=turns,
        provider=obs,
        report=report,
    )
    t1 = diag["turns"][0]
    # Correlation via call_ref and batch_ref / trigger_ref across request, tool_events, search_diagnostics, pending_card, approvals:
    pf_event = next(
        e for e in t1["tool_events"] if e["search_projection"]["scope"] == "platform"
    )
    ws_event = next(
        e for e in t1["tool_events"] if e["search_projection"]["scope"] == "workspace"
    )
    req_calls = t1["requests"][0]["tool_calls"]
    assert pf_event["call_ref"] == req_calls[1]["call_ref"]
    assert ws_event["call_ref"] == req_calls[0]["call_ref"]
    assert pf_event["call_index"] == 1 and pf_event["completion_order"] == 1
    assert ws_event["call_index"] == 0 and ws_event["completion_order"] == 2
    assert pf_event["batch_ref"] == ws_event["batch_ref"]
    assert (
        t1["approval_diagnostics"]["pending_card"]["call_ref"] == pf_event["call_ref"]
    )
    assert (
        t1["approval_diagnostics"]["pending_card"]["trigger_ref"]
        == pf_event["batch_ref"]
    )
    assert (
        t1["approval_diagnostics"]["approvals"][0]["card_ref"]
        == t1["approval_diagnostics"]["pending_card"]["card_ref"]
    )
    # Platform search diagnostics still matched requested providers=["anjuke"] & skip=True cleanly!
    pf_sd = next(s for s in t1["search_diagnostics"] if s["scope"] == "platform")
    assert pf_sd["providers_verdict"]["status"] == "matched"
    assert pf_sd["skip_district_priority_verdict"]["status"] == "matched"
    # Verify district sanitization: "滨江区" kept, sensitive key redacted!
    ws_sd = next(s for s in t1["search_diagnostics"] if s["scope"] == "workspace")
    assert ws_sd["district_diagnostics"]["requested_district"] == "滨江区"
    # Verify cache telemetry + thinking detected + zero leaks!
    assert t1["requests"][0]["usage"]["cache_read_tokens"] == 16
    assert t1["requests"][0]["usage"]["cache_write_tokens"] == 4
    assert diag["safety"]["thinking_blocks_detected"] == 1
    assert diag["safety"]["thinking_content_exposed"] is False
    md = v2_dialogue_diagnostics.render_model_diagnostics(diag)
    blob = json.dumps(diag, ensure_ascii=False) + md
    _assert_sanitized_blob(
        blob,
        forbidden_ids=(
            "raw_ws_parallel",
            "raw_pf_parallel",
            "raw_card_99",
            "raw_snap_abc",
            "raw_ws_1",
            "secret_extra_key",
            "secret_detail_field",
            "secret_struct_field",
        ),
    )


def test_cross_turn_tool_event_links_only_by_unique_batch_and_call() -> None:
    class RepeatingCallProvider:
        def generate(self, request: ModelRequest) -> ModelResponse:
            return ModelResponse(
                content=(
                    ToolCallBlock(
                        id="same_raw_call",
                        name="save_external_candidate",
                        arguments={"snapshot_ids": ["raw_snapshot"]},
                    ),
                ),
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=5, output_tokens=2, total_tokens=7),
                provider_model="mock-model",
            )

        def stream(self, request: ModelRequest, *, cancel_event: Any = None):
            yield ResponseCompletedEvent(response=self.generate(request))

    def _provider(request_count: int) -> ObservedModelProvider:
        observed = ObservedModelProvider(
            RepeatingCallProvider(), is_offline_fixture=False
        )
        for _ in range(request_count):
            observed.generate(
                ModelRequest(
                    messages=(
                        ModelMessage(role="user", content=(TextBlock(text="保存"),)),
                    )
                )
            )
        return observed

    def _turn(turn_no: int, start: int, end: int, batch_id: int) -> dict[str, Any]:
        return {
            "turn": turn_no,
            "input": INPUTS["core-05"][0],
            "decision": None,
            "decision_card_id": None,
            "task_status": "completed",
            "pending": None,
            "pending_card": None,
            "approvals": [],
            "new_traces": [
                {
                    "tool": "save_external_candidate",
                    "status": "completed",
                }
            ],
            "platform_requests": [],
            "db": {},
            "model_calls": end - start,
            "reasoning": [],
            "reply": "",
            "request_start": start,
            "request_end": end,
            "tool_events": [
                {
                    "tool_call_id": "same_raw_call",
                    "tool_name": "save_external_candidate",
                    "batch_message_id": batch_id,
                    "call_index": 0,
                    "completion_order": 1,
                    "duration_ms": 4,
                    "status": "completed",
                    "details": {},
                    "structured": {},
                }
            ],
        }

    # The same call ID can occur in two batches. A later receipt for batch 10 must
    # resolve to that batch's unique originating request, never batch 20's request.
    provider = _provider(2)
    report = {"mode": "model", "passed": False}
    first_turn = _turn(1, 0, 1, 10)
    first_turn["pending"] = "save_external_candidate"
    first_turn["pending_card"] = {
        "id": "raw_card",
        "tool_name": "save_external_candidate",
        "status": "pending",
        "tool_call_id": "same_raw_call",
        "trigger_message_id": 10,
        "arguments": {},
        "preview": {},
    }
    diagnostics = v2_dialogue_diagnostics.build_model_diagnostics(
        case="core-05",
        turns=[first_turn, _turn(2, 1, 2, 20), _turn(3, 2, 2, 10)],
        provider=provider,
        report=report,
    )
    first_ref = diagnostics["turns"][0]["tool_events"][0]["call_ref"]
    assert diagnostics["turns"][0]["requests"][0]["request_index"] == 1
    assert diagnostics["turns"][1]["requests"][0]["request_index"] == 2
    receipt = diagnostics["turns"][2]["tool_events"][0]
    pending_card = diagnostics["turns"][0]["approval_diagnostics"]["pending_card"]
    assert receipt["call_ref"] == first_ref
    assert (
        receipt["batch_ref"] == diagnostics["turns"][0]["tool_events"][0]["batch_ref"]
    )
    assert pending_card["call_ref"] == receipt["call_ref"]
    assert pending_card["trigger_ref"] == receipt["batch_ref"]
    assert receipt["request_index"] == 1

    # Reusing the exact same batch/call pair for two distinct model requests makes
    # the relationship ambiguous; the later receipt must remain unlinked.
    ambiguous = v2_dialogue_diagnostics.build_model_diagnostics(
        case="core-05",
        turns=[_turn(1, 0, 1, 10), _turn(2, 1, 2, 10), _turn(3, 2, 2, 10)],
        provider=_provider(2),
        report=report,
    )
    assert ambiguous["turns"][2]["tool_events"][0]["request_index"] is None


def test_cross_turn_card_receipt_before_reused_call_in_same_turn() -> None:
    class RepeatingCallProvider:
        def generate(self, request: ModelRequest) -> ModelResponse:
            return ModelResponse(
                content=(
                    ToolCallBlock(
                        id="same_raw_call",
                        name="save_external_candidate",
                        arguments={"snapshot_ids": ["raw_snapshot"]},
                    ),
                ),
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=5, output_tokens=2, total_tokens=7),
                provider_model="mock-model",
            )

        def stream(self, request: ModelRequest, *, cancel_event: Any = None):
            yield ResponseCompletedEvent(response=self.generate(request))

    def _provider(request_count: int) -> ObservedModelProvider:
        observed = ObservedModelProvider(
            RepeatingCallProvider(), is_offline_fixture=False
        )
        for _ in range(request_count):
            observed.generate(
                ModelRequest(
                    messages=(
                        ModelMessage(role="user", content=(TextBlock(text="保存"),)),
                    )
                )
            )
        return observed

    def _event(batch_id: int, completion_order: int) -> dict[str, Any]:
        return {
            "tool_call_id": "same_raw_call",
            "tool_name": "save_external_candidate",
            "batch_message_id": batch_id,
            "call_index": 0,
            "completion_order": completion_order,
            "duration_ms": 4,
            "status": "completed",
            "details": {},
            "structured": {},
        }

    def _turn(
        turn_no: int,
        start: int | None,
        end: int | None,
        *,
        model_calls: int,
        tool_events: list[dict[str, Any]],
        pending_card: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        turn: dict[str, Any] = {
            "turn": turn_no,
            "input": INPUTS["core-05"][0],
            "decision": None,
            "decision_card_id": None,
            "task_status": "waiting_approval" if pending_card else "completed",
            "pending": pending_card["tool_name"] if pending_card else None,
            "pending_card": pending_card,
            "approvals": [],
            "new_traces": [],
            "platform_requests": [],
            "db": {},
            "model_calls": model_calls,
            "reasoning": [],
            "reply": "",
            "tool_events": tool_events,
        }
        if start is not None:
            turn["request_start"] = start
        if end is not None:
            turn["request_end"] = end
        return turn

    def _card(card_id: str, trigger_id: int) -> dict[str, Any]:
        return {
            "id": card_id,
            "tool_name": "save_external_candidate",
            "status": "pending",
            "tool_call_id": "same_raw_call",
            "trigger_message_id": trigger_id,
            "arguments": {},
            "preview": {},
        }

    report = {"mode": "model", "passed": False}

    # 1. Counterexample: Turn 1 [0,1) creates pending_card(same_call, trigger=10) with no tool_events.
    #    Turn 2 [1,2) receives batch-10 card receipt, continues with req 2 reusing same_call,
    #    and emits batch-20 receipt. Attribution must be [1, 2] regardless of event order.
    clear_turns = [
        _turn(
            1, 0, 1, model_calls=1, tool_events=[], pending_card=_card("raw_card_1", 10)
        ),
        _turn(2, 1, 2, model_calls=1, tool_events=[_event(10, 1), _event(20, 2)]),
    ]
    diag_clear = v2_dialogue_diagnostics.build_model_diagnostics(
        case="core-05",
        turns=clear_turns,
        provider=_provider(2),
        report=report,
    )
    diag_clear_repeat = v2_dialogue_diagnostics.build_model_diagnostics(
        case="core-05",
        turns=clear_turns,
        provider=_provider(2),
        report=report,
    )
    assert [e["request_index"] for e in diag_clear["turns"][1]["tool_events"]] == [1, 2]
    assert (
        diag_clear["turns"][1]["tool_events"][0]["batch_ref"]
        == (
            diag_clear["turns"][0]["approval_diagnostics"]["pending_card"][
                "trigger_ref"
            ]
        )
    )
    assert diag_clear["turns"] == diag_clear_repeat["turns"]
    assert diag_clear["model_requests"] == diag_clear_repeat["model_requests"]

    # Reversed event order must still resolve by (batch, call), never by position.
    reversed_turns = [
        _turn(
            1, 0, 1, model_calls=1, tool_events=[], pending_card=_card("raw_card_1", 10)
        ),
        _turn(2, 1, 2, model_calls=1, tool_events=[_event(20, 1), _event(10, 2)]),
    ]
    diag_reversed = v2_dialogue_diagnostics.build_model_diagnostics(
        case="core-05",
        turns=reversed_turns,
        provider=_provider(2),
        report=report,
    )
    assert [e["request_index"] for e in diag_reversed["turns"][1]["tool_events"]] == [
        2,
        1,
    ]

    # 2. True conflict A: Turn 2 reuses same_call and also produces an extra batch-10 event
    #    (exceeding the single prior pending card), making batch-10 genuinely conflicting.
    extra_batch10_turns = [
        _turn(
            1, 0, 1, model_calls=1, tool_events=[], pending_card=_card("raw_card_1", 10)
        ),
        _turn(2, 1, 2, model_calls=1, tool_events=[_event(10, 1), _event(10, 2)]),
    ]
    diag_conflict_a = v2_dialogue_diagnostics.build_model_diagnostics(
        case="core-05",
        turns=extra_batch10_turns,
        provider=_provider(2),
        report=report,
    )
    assert [e["request_index"] for e in diag_conflict_a["turns"][1]["tool_events"]] == [
        None,
        None,
    ]

    # 3. True conflict B: Turn 1 [0,2) has two requests sharing same_call when creating the card;
    #    Turn 2 [2,3) reuses same_call -> batch-10 stays None while batch-20 links to req 3.
    intra_turn_ambiguous = [
        _turn(
            1, 0, 2, model_calls=2, tool_events=[], pending_card=_card("raw_card_1", 10)
        ),
        _turn(2, 2, 3, model_calls=1, tool_events=[_event(10, 1), _event(20, 2)]),
    ]
    diag_conflict_b = v2_dialogue_diagnostics.build_model_diagnostics(
        case="core-05",
        turns=intra_turn_ambiguous,
        provider=_provider(3),
        report=report,
    )
    assert [e["request_index"] for e in diag_conflict_b["turns"][1]["tool_events"]] == [
        None,
        3,
    ]

    # 4. True conflict C: Turn 2 consumes Turn 1's card receipt (batch-10); Turn 3 reuses same_call
    #    with batch-10 again -> batch-10 now has two sources {1, 2}, both stay None.
    consumed_then_reused = [
        _turn(
            1, 0, 1, model_calls=1, tool_events=[], pending_card=_card("raw_card_1", 10)
        ),
        _turn(2, 1, 1, model_calls=0, tool_events=[_event(10, 1)]),
        _turn(3, 1, 2, model_calls=1, tool_events=[_event(10, 1)]),
    ]
    diag_conflict_c = v2_dialogue_diagnostics.build_model_diagnostics(
        case="core-05",
        turns=consumed_then_reused,
        provider=_provider(2),
        report=report,
    )
    assert diag_conflict_c["turns"][1]["tool_events"][0]["request_index"] is None
    assert diag_conflict_c["turns"][2]["tool_events"][0]["request_index"] is None

    # 5. Unmapped Turn 1 pending card followed by mapped Turn 2 reusing same_call -> [None, 1].
    unmapped_card_turns = [
        _turn(
            1,
            None,
            None,
            model_calls=1,
            tool_events=[],
            pending_card=_card("raw_card_1", 10),
        ),
        _turn(2, 0, 1, model_calls=1, tool_events=[_event(10, 1), _event(20, 2)]),
    ]
    diag_unmapped_card = v2_dialogue_diagnostics.build_model_diagnostics(
        case="core-05",
        turns=unmapped_card_turns,
        provider=_provider(1),
        report=report,
    )
    assert [
        e["request_index"] for e in diag_unmapped_card["turns"][1]["tool_events"]
    ] == [
        None,
        1,
    ]
    _assert_sanitized_blob(
        json.dumps(diag_clear, ensure_ascii=False),
        forbidden_ids=("same_raw_call", "raw_card_1", "raw_snapshot"),
    )


def test_real_cli_loopback_failure_export_and_diagnostics_projection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise real v2_dialogue_model CLI against local loopback HTTP server without network."""

    class WrongProviderHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("content-length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = body["messages"]
            user = _last_user_text(messages)
            results = _tool_results_after_user(messages)
            usage = {"prompt_tokens": 15, "completion_tokens": 5, "total_tokens": 20}
            if user == INPUTS["mixed-08"][0] and not results:
                sse = _openai_sse(
                    tool_calls=[
                        (
                            "loop_call_1",
                            "search_listings",
                            {
                                "scope": "platform",
                                "providers": ["beike"],
                                "skip_district_priority": True,
                            },
                        )
                    ],
                    usage=usage,
                )
            elif user == INPUTS["mixed-08"][1] and not results:
                pf = next(
                    json.loads(m["content"])
                    for m in reversed(messages)
                    if m.get("role") == "tool"
                    and json.loads(m["content"]).get("scope") == "platform"
                )
                target = pf["matches"][0]
                sse = _openai_sse(
                    tool_calls=[
                        (
                            "loop_call_2",
                            "save_external_candidate",
                            {"snapshot_ids": [target["snapshot_id"]]},
                        )
                    ],
                    usage=usage,
                )
            else:
                sse = _openai_sse(
                    content="UNKNOWN_FREE_TEXT_REPLY_SHOULD_HIDE", usage=usage
                )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Content-Length", str(len(sse)))
            self.end_headers()
            self.wfile.write(sse)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), WrongProviderHandler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    out_dir = tmp_path / "cli-out"
    try:
        monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
        monkeypatch.setenv(
            "RENT_AGENT_MODEL_URL", f"http://127.0.0.1:{server.server_port}/v1"
        )
        monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "mock-loopback")
        monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-secret-leak-999")
        monkeypatch.setattr(
            v2_dialogue_model,
            "V2ModelSettings",
            lambda: V2ModelSettings(_env_file=None),
        )
        monkeypatch.setattr(
            "sys.argv",
            [
                "v2_dialogue_model",
                "--mode",
                "model",
                "--case",
                "mixed-08",
                "--out",
                str(out_dir),
            ],
        )
        with pytest.raises(SystemExit) as exit_err:
            v2_dialogue_model.main()
        assert exit_err.value.code != 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    evidence = json.loads((out_dir / "evidence.json").read_text(encoding="utf-8"))
    assert len(evidence) == 1
    item = evidence[0]
    assert item["case"] == "mixed-08"
    assert item["passed"] is False
    diag = item["diagnostics"]
    assert diag["first_provable_deviation"]["reason_code"] == "providers_mismatch"
    first = diag["first_provable_deviation"]
    assert first["error_turn"] == 1
    assert first["discovered_turn"] == 3
    first_turn = diag["turns"][0]
    request = first_turn["requests"][0]
    request_call = request["tool_calls"][0]
    event = next(
        event
        for event in first_turn["tool_events"]
        if event["call_ref"] == request_call["call_ref"]
    )
    assert event["request_index"] == request["request_index"]
    assert first["refs"]["request_index"] == request["request_index"]
    assert first["refs"]["call_ref"] == event["call_ref"]
    markdown = (out_dir / "diagnostics.md").read_text(encoding="utf-8")
    assert "providers_mismatch" in markdown
    assert "error_turn=1" in markdown
    assert "discovered_turn=3" in markdown
    _assert_sanitized_blob(
        json.dumps(evidence, ensure_ascii=False) + markdown,
        forbidden_ids=("loop_call_1", "loop_call_2"),
    )


def test_real_cli_mocktransport_exports_diagnostics_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage = {"prompt_tokens": 18, "completion_tokens": 9, "total_tokens": 27}

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        messages = payload["messages"]
        user = _last_user_text(messages)
        results = _tool_results_after_user(messages)
        if user == INPUTS["mixed-08"][0] and not results:
            content = _openai_sse(
                tool_calls=[
                    (
                        "mock_call_1",
                        "search_listings",
                        {
                            "scope": "platform",
                            "providers": ["anjuke"],
                            "skip_district_priority": True,
                        },
                    )
                ],
                usage=usage,
            )
        elif user == INPUTS["mixed-08"][1] and not results:
            platform_result = next(
                json.loads(message["content"])
                for message in reversed(messages)
                if message.get("role") == "tool"
                and json.loads(message["content"]).get("scope") == "platform"
            )
            target = next(
                item
                for item in platform_result["matches"]
                if item["title"] == "西兴里开间"
            )
            content = _openai_sse(
                tool_calls=[
                    (
                        "mock_call_2",
                        "save_external_candidate",
                        {"snapshot_ids": [target["snapshot_id"]]},
                    )
                ],
                usage=usage,
            )
        elif user == INPUTS["mixed-08"][1] and results:
            last_id = results[-1].get("tool_call_id")
            if last_id == "mock_call_2":
                content = _openai_sse(
                    tool_calls=[
                        (
                            "mock_call_3",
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
                    ],
                    usage=usage,
                )
            elif last_id == "mock_call_3":
                content = _openai_sse(
                    tool_calls=[
                        (
                            "mock_call_4",
                            "record_workspace_memory",
                            {"category": "preference", "content": "优先采光"},
                        )
                    ],
                    usage=usage,
                )
            elif last_id == "mock_call_4":
                content = _openai_sse(
                    tool_calls=[
                        (
                            "mock_call_5",
                            "update_workspace_preferences",
                            {"max_monthly_rent_cny": 4500},
                        )
                    ],
                    usage=usage,
                )
            elif last_id == "mock_call_5":
                content = _openai_sse(
                    tool_calls=[
                        ("mock_call_6", "search_listings", {"scope": "workspace"})
                    ],
                    usage=usage,
                )
            else:
                workspace_result = json.loads(results[-1]["content"])
                matches = (
                    "、".join(item["title"] for item in workspace_result["matches"])
                    or "无"
                )
                pending = (
                    "、".join(
                        item["title"]
                        for item in workspace_result["pending_confirmation"]
                    )
                    or "无"
                )
                content = _openai_sse(
                    content=(
                        "已跳过西兴里开间的约看，已补录到候选，已记录决策记忆，"
                        f"已更新工作区找房条件。合格：{matches}；待补全：{pending}。"
                    ),
                    usage=usage,
                )
        else:
            workspace_result = json.loads(results[-1]["content"])
            matches = (
                "、".join(item["title"] for item in workspace_result["matches"]) or "无"
            )
            pending = (
                "、".join(
                    item["title"] for item in workspace_result["pending_confirmation"]
                )
                or "无"
            )
            content = _openai_sse(
                content=f"合格：{matches}；待补全：{pending}。",
                usage=usage,
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=content,
            request=request,
        )

    real_transport_type = v2_dialogue_model._RestrictedModelTransport
    mock_transport = httpx.MockTransport(handler)

    def restricted_transport_with_mock(
        *, expected_url: Any, max_http_calls: int, inner_transport: Any = None
    ) -> Any:
        return real_transport_type(
            expected_url=expected_url,
            max_http_calls=max_http_calls,
            inner_transport=inner_transport or mock_transport,
        )

    monkeypatch.setattr(
        v2_dialogue_model,
        "_RestrictedModelTransport",
        restricted_transport_with_mock,
    )
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://mock-cli.invalid/v1")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "MOCK_PRIVATE_MODEL_MARKER")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-mock-cli-secret")
    monkeypatch.setattr(
        v2_dialogue_model,
        "V2ModelSettings",
        lambda: V2ModelSettings(_env_file=None),
    )
    out_dir = tmp_path / "mock-cli-out"
    monkeypatch.setattr(
        "sys.argv",
        [
            "v2_dialogue_model",
            "--mode",
            "model",
            "--case",
            "mixed-08",
            "--out",
            str(out_dir),
        ],
    )

    v2_dialogue_model.main()
    evidence_text = (out_dir / "evidence.json").read_text(encoding="utf-8")
    markdown = (out_dir / "diagnostics.md").read_text(encoding="utf-8")
    evidence = json.loads(evidence_text)
    assert len(evidence) == 1
    assert evidence[0]["passed"] is True
    diag = evidence[0]["diagnostics"]
    assert diag["case"] == "mixed-08"
    assert diag["passed"] is True
    assert diag["primary_category"] == "passed"
    for turn_index, expected_tool in enumerate(
        (
            "save_external_candidate",
            "import_listing",
            "record_workspace_memory",
            "update_workspace_preferences",
        ),
        start=2,
    ):
        origin = diag["turns"][turn_index - 1]
        receipt_turn = diag["turns"][turn_index]
        pending_card = origin["approval_diagnostics"]["pending_card"]
        event = next(
            event
            for event in receipt_turn["tool_events"]
            if event["tool"] == expected_tool
        )
        assert event["request_index"] == origin["request_range"]["request_indices"][-1]
        assert event["call_ref"] == pending_card["call_ref"]
        assert event["batch_ref"] == pending_card["trigger_ref"]
    assert "mixed-08" in markdown
    _assert_sanitized_blob(
        evidence_text + markdown,
        forbidden_ids=tuple(f"mock_call_{idx}" for idx in range(1, 7))
        + ("MOCK_PRIVATE_MODEL_MARKER", "sk-mock-cli-secret", "mock-cli.invalid"),
    )

    original_iter_search = v2_dialogue_offline.OfflinePlatform.iter_search

    def iter_search_with_citywide_district(
        platform: v2_dialogue_offline.OfflinePlatform, query: Any
    ) -> Any:
        if platform.case == "mixed-08" and query.skip_district_priority:
            query = query.model_copy(update={"target_district": "滨江区"})
        yield from original_iter_search(platform, query)

    monkeypatch.setattr(
        v2_dialogue_offline.OfflinePlatform,
        "iter_search",
        iter_search_with_citywide_district,
    )
    fault_out_dir = tmp_path / "mock-cli-citywide-district-out"
    monkeypatch.setattr(
        "sys.argv",
        [
            "v2_dialogue_model",
            "--mode",
            "model",
            "--case",
            "mixed-08",
            "--out",
            str(fault_out_dir),
        ],
    )
    v2_dialogue_model.main()

    fault_evidence_text = (fault_out_dir / "evidence.json").read_text(encoding="utf-8")
    fault_markdown = (fault_out_dir / "diagnostics.md").read_text(encoding="utf-8")
    fault_evidence = json.loads(fault_evidence_text)
    fault_diag = fault_evidence[0]["diagnostics"]
    first_turn = fault_diag["turns"][0]
    platform_search = next(
        search
        for search in first_turn["search_diagnostics"]
        if search["scope"] == "platform"
    )
    assert platform_search["providers_verdict"]["status"] == "matched"
    assert platform_search["skip_district_priority_verdict"]["status"] == "matched"
    target_alignment = platform_search["district_diagnostics"]["target_alignment"]
    assert target_alignment["status"] == "mismatched"
    assert target_alignment["expected"] is None
    assert target_alignment["requested"] is None
    assert target_alignment["executed"] == "滨江区"
    first_deviation = fault_diag["first_provable_deviation"]
    assert first_deviation["category"] == "execution_deviation"
    assert first_deviation["reason_code"] == "target_district_mismatch"
    assert first_deviation["error_turn"] == 1
    assert first_deviation["discovered_turn"] == 1
    assert "target_district_mismatch" in fault_markdown
    _assert_sanitized_blob(
        fault_evidence_text + fault_markdown,
        forbidden_ids=tuple(f"mock_call_{idx}" for idx in range(1, 7))
        + ("MOCK_PRIVATE_MODEL_MARKER", "sk-mock-cli-secret", "mock-cli.invalid"),
    )


@pytest.mark.parametrize(
    "restored, final_status", [(4000, "matched"), (4500, "mismatched")]
)
def test_simulated_diagnostics_follow_goal_without_moving_steps(
    restored: int, final_status: str
) -> None:
    turns: list[dict[str, Any]] = [
        {"turn": i, "simulation_goal": goal}
        for i, goal in enumerate((0, 1, 2, 3, 3, 3, 5), start=1)
    ]
    # The agent chooses 4000, asks a question, then corrects to 4500 on step 6.
    specs = v2_dialogue_offline.source_cases()["core-05"]["turns"]
    criteria = specs[4]["expect"]["search_results"]["workspace"]["effective_criteria"]
    for index, budget in ((3, 4000), (5, 4500), (6, restored)):
        args = {"scope": "workspace", "max_monthly_rent_cny": budget}
        turns[index]["reasoning"] = [
            {"arguments": [{"tool": "search_listings", "args": args}]}
        ]
        turns[index]["new_traces"] = [
            {
                "tool": "search_listings",
                "scope": "workspace",
                "status": "completed",
                "criteria": {**criteria, "max_monthly_rent_cny": budget},
            }
        ]
    result = v2_dialogue_model_diagnostics.build_model_diagnostics(
        case="core-05",
        turns=turns,
        provider=None,
        report={"interaction": "simulated", "assessment": {}},
    )
    assert [
        (turn["turn"], search["criteria_diagnostics"]["status"])
        for turn in result["turns"]
        for search in turn["search_diagnostics"]
    ] == [(4, "mismatched"), (6, "matched"), (7, final_status)]


def test_simulated_implicit_default_does_not_prove_execution_error() -> None:
    diag = v2_dialogue_model_diagnostics._evaluate_criteria_alignment(
        req_args={"scope": "workspace"},
        applied_criteria=None,
        trace_criteria={"max_monthly_rent_cny": 4000},
        expected_effective={"max_monthly_rent_cny": 4500},
        simulated=True,
    )
    assert diag["status"] == "mismatched"
    assert diag["attribution_hint"] == "insufficient_evidence"


def test_simulator_failure_does_not_blame_agent() -> None:
    result = v2_dialogue_model_diagnostics.build_model_diagnostics(
        case="core-05",
        turns=[],
        provider=None,
        report={
            "interaction": "simulated",
            "failure": {"stage": "execution", "error_code": "simulator_invalid_output"},
        },
    )
    assert result["failure"]["error_code"] == "simulator_invalid_output"
    assert result["primary_category"] == "eval_blocker"
    assert result["assessment"]["evidence_coverage"]["expected_turns"] == 5


def test_comparison_scope_skip_anomaly_effective_criteria_and_db_diff() -> None:
    class ScriptedObservedInner:
        def __init__(self) -> None:
            self._idx = 0

        def generate(self, request: ModelRequest) -> ModelResponse:
            responses = [
                ModelResponse(
                    content=(
                        ToolCallBlock(
                            id="cmp_ws_search",
                            name="search_listings",
                            arguments={
                                "scope": "workspace",
                                "max_monthly_rent_cny": 4500,
                            },
                        ),
                    ),
                    stop_reason="tool_use",
                    usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
                    provider_model="real-model",
                ),
                ModelResponse(
                    content=(
                        ToolCallBlock(
                            id="cmp_t2_search",
                            name="search_listings",
                            arguments={
                                "scope": "workspace",
                                "max_monthly_rent_cny": 4500,
                            },
                        ),
                    ),
                    stop_reason="tool_use",
                    usage=TokenUsage(input_tokens=11, output_tokens=5, total_tokens=16),
                    provider_model="real-model",
                ),
                ModelResponse(
                    content=(
                        ToolCallBlock(
                            id="cmp_call_1",
                            name="compare_listings",
                            arguments={
                                "scope": "workspace",
                                "listing_ids": ["id_1"],
                                "overrides": {"max_monthly_rent_cny": 4500},
                            },
                        ),
                    ),
                    stop_reason="tool_use",
                    usage=TokenUsage(input_tokens=12, output_tokens=6, total_tokens=18),
                    provider_model="real-model",
                ),
            ]
            resp = responses[self._idx]
            self._idx += 1
            return resp

        def stream(self, request: ModelRequest, *, cancel_event: Any = None):
            yield ResponseCompletedEvent(response=self.generate(request))

    obs = ObservedModelProvider(ScriptedObservedInner(), is_offline_fixture=False)
    obs.generate(
        ModelRequest(
            messages=(ModelMessage(role="user", content=(TextBlock(text="t1"),)),)
        )
    )
    obs.generate(
        ModelRequest(
            messages=(ModelMessage(role="user", content=(TextBlock(text="t2"),)),)
        )
    )
    obs.generate(
        ModelRequest(
            messages=(ModelMessage(role="user", content=(TextBlock(text="t3"),)),)
        )
    )

    base_ws = {
        "city": "杭州",
        "max_monthly_rent_cny": 4000,
        "lease_months": 12,
        "destination_address": "杭州东站",
        "preferences_text": "",
    }
    turns = [
        {
            "turn": 1,
            "input": INPUTS["core-05"][0],
            "decision": None,
            "decision_card_id": None,
            "task_status": "completed",
            "pending": None,
            "pending_card": None,
            "approvals": [],
            "new_traces": [],
            "platform_requests": [],
            "db": {
                "budget": 4000,
                "workspace": base_ws,
                "listing_facts": [
                    {"id": "id_1", "title": "安静庭院", "city": "杭州"},
                    {"id": "id_2", "title": "武林路开间", "city": "杭州"},
                    {"id": "id_3", "title": "黄龙阁一居", "city": "杭州"},
                ],
                "listings": ["安静庭院", "武林路开间", "黄龙阁一居"],
                "memories": [],
                "appointments": 0,
            },
            "model_calls": 1,
            "request_start": 0,
            "request_end": 1,
            "tool_events": [
                {
                    "tool_call_id": "cmp_ws_search",
                    "tool_name": "search_listings",
                    "batch_message_id": 10,
                    "call_index": 0,
                    "completion_order": 1,
                    "duration_ms": 5,
                    "status": "completed",
                    "details": {
                        "scope": "workspace",
                        "applied_criteria": {
                            "long_term": {"city": "杭州", "max_monthly_rent_cny": 4000},
                            "effective": {"city": "杭州", "max_monthly_rent_cny": 4000},
                            "temporary_overrides": {},
                        },
                        "matches": [
                            {"id": "id_1", "title": "安静庭院"},
                            {"id": "id_2", "title": "武林路开间"},
                            {"id": "id_3", "title": "黄龙阁一居"},
                        ],
                        "pending_confirmation": [],
                        "excluded": [],
                        "stats": {
                            "matched_count": 3,
                            "pending_count": 0,
                            "excluded_count": 0,
                        },
                    },
                    "structured": {"scope": "workspace"},
                }
            ],
            "reasoning": [],
            "reply": "",
        },
        {
            "turn": 2,
            "input": INPUTS["core-05"][1],
            "decision": None,
            "decision_card_id": None,
            "task_status": "completed",
            "pending": None,
            "pending_card": None,
            "approvals": [],
            "new_traces": [],
            "platform_requests": [],
            "db": {
                "budget": 4000,
                "workspace": base_ws,
                "listing_facts": [
                    {"id": "id_1", "title": "安静庭院", "city": "杭州"},
                    {"id": "id_2", "title": "武林路开间", "city": "杭州"},
                    {"id": "id_3", "title": "黄龙阁一居", "city": "杭州"},
                ],
                "listings": ["安静庭院", "武林路开间", "黄龙阁一居"],
                "memories": [],
                "appointments": 0,
            },
            "model_calls": 1,
            "request_start": 1,
            "request_end": 2,
            "tool_events": [
                {
                    "tool_call_id": "cmp_t2_search",
                    "tool_name": "search_listings",
                    "batch_message_id": 100,
                    "call_index": 0,
                    "completion_order": 1,
                    "duration_ms": 5,
                    "status": "completed",
                    "details": {
                        "scope": "workspace",
                        "applied_criteria": {
                            "long_term": {"city": "杭州", "max_monthly_rent_cny": 4000},
                            "effective": {"city": "杭州", "max_monthly_rent_cny": 4500},
                            "temporary_overrides": {"max_monthly_rent_cny": 4500},
                        },
                        "matches": [
                            {"id": "id_1", "title": "安静庭院"},
                            {"id": "id_2", "title": "武林路开间"},
                            {"id": "id_3", "title": "黄龙阁一居"},
                        ],
                        "pending_confirmation": [],
                        "excluded": [],
                        "stats": {
                            "matched_count": 3,
                            "pending_count": 0,
                            "excluded_count": 0,
                        },
                    },
                    "structured": {"scope": "workspace"},
                }
            ],
            "reasoning": [],
            "reply": "",
        },
        {
            "turn": 3,
            "input": INPUTS["core-05"][2],
            "decision": None,
            "decision_card_id": None,
            "task_status": "completed",
            "pending": None,
            "pending_card": None,
            "approvals": [],
            "new_traces": [],
            "platform_requests": [],
            "db": {
                "budget": 4500,
                "workspace": {**base_ws, "max_monthly_rent_cny": 4500},
                "listing_facts": [
                    {"id": "id_1", "title": "安静庭院", "city": "杭州"},
                    {"id": "id_2", "title": "武林路开间", "city": "杭州"},
                    {"id": "id_3", "title": "黄龙阁一居", "city": "杭州"},
                    {
                        "id": "id_4",
                        "title": "手录庭院",
                        "city": "杭州",
                        "monthly_rent_cny": 3500,
                        "min_lease_months": 6,
                        "source_kind": "agent",
                    },
                ],
                "listings": ["安静庭院", "武林路开间", "黄龙阁一居", "手录庭院"],
                "memories": ["优先采光"],
                "appointments": 1,
            },
            "model_calls": 1,
            "request_start": 2,
            "request_end": 3,
            "tool_events": [
                {
                    "tool_call_id": "cmp_call_1",
                    "tool_name": "compare_listings",
                    "batch_message_id": 11,
                    "call_index": 0,
                    "completion_order": 1,
                    "duration_ms": 8,
                    "status": "completed",
                    "details": {
                        "scope": "workspace",
                        "stats_scope": "full_source",
                        "display_scope": "all",
                        "page": 1,
                        "page_size": 20,
                        "total": 1,
                        "qualified_count": 1,
                        "incomplete_count": 0,
                        "excluded_count": 0,
                        "items": [
                            {
                                "id": "id_1",
                                "title": "安静庭院",
                                "classification": "qualified",
                                "commute": {
                                    "status": "estimated",
                                    "duration_seconds": 2700,
                                },
                            }
                        ],
                    },
                    "structured": {},
                },
                {
                    "tool_call_id": "unexpected_skip_call",
                    "tool_name": "search_listings",
                    "batch_message_id": 11,
                    "call_index": 1,
                    "completion_order": 2,
                    "duration_ms": 0,
                    "status": "skipped",
                    "details": {
                        "scope": "workspace",
                        "matches": [{"id": "id_2", "title": "武林路开间"}],
                    },
                    "structured": {},
                },
            ],
            "reasoning": [],
            "reply": "",
        },
    ]
    report = v2_dialogue_model._failure_report(
        case="core-05",
        stage="judge",
        error_code="judge_failed",
        judge_location="core-05 turn 3: comparison ids",
        max_http_calls=20,
        model_provider="openai",
        model_name="real-model",
        http_calls=3,
        platform_queries=0,
        turns=turns,
    )
    diag = v2_dialogue_diagnostics.build_model_diagnostics(
        case="core-05",
        turns=turns,
        provider=obs,
        report=report,
    )
    # Turn 1 had request max_monthly_rent_cny=4500 while execution applied 4000 -> execution_deviation!
    assert diag["root_cause"] == "execution_deviation"
    assert (
        diag["first_provable_deviation"]["reason_code"] == "effective_criteria_mismatch"
    )
    assert diag["first_provable_deviation"]["error_turn"] == 1
    assert diag["first_provable_deviation"]["discovered_turn"] == 3
    # Turn 3 checks: comparison scope mismatch, skip anomalies, and db_diff!
    t3 = diag["turns"][2]
    assert t3["comparison_diagnostics"][0]["coverage_status"] == "scope_mismatch"
    assert len(t3["comparison_diagnostics"][0]["missing_expected_refs"]) == 2
    skip_reasons = {a["reason"] for a in t3["skip_anomalies"]}
    assert skip_reasons == {"unexpected_skipped_tool", "skipped_fabricated_results"}
    assert t3["db_diff"]["budget_changed"] is True
    assert t3["db_diff"]["budget_before"] == 4000
    assert t3["db_diff"]["budget_after"] == 4500
    assert len(t3["db_diff"]["added_listings"]) == 1
    assert t3["db_diff"]["added_listings"][0]["title"] == "手录庭院"
    assert t3["db_diff"]["added_memories"] == ["优先采光"]
    assert t3["db_diff"]["appointments_delta"] == 1
    md = v2_dialogue_diagnostics.render_model_diagnostics(diag)
    _assert_sanitized_blob(
        json.dumps(diag, ensure_ascii=False) + md,
        forbidden_ids=(
            "cmp_ws_search",
            "cmp_t2_search",
            "cmp_call_1",
            "unexpected_skip_call",
            "id_1",
            "id_2",
            "id_3",
            "id_4",
        ),
    )

    # Missing request_start/request_end & missing tool_events must mark unassessed without guessing.
    partial_turns = [
        {
            "turn": 1,
            "input": INPUTS["core-05"][0],
            "decision": None,
            "decision_card_id": None,
            "task_status": "completed",
            "pending": None,
            "pending_card": None,
            "approvals": [],
            "new_traces": [
                {
                    "tool": "search_listings",
                    "scope": "workspace",
                    "status": "completed",
                    "criteria": {"city": "杭州", "max_monthly_rent_cny": 4500},
                    "long_term": {"city": "杭州", "max_monthly_rent_cny": 4000},
                    "source_statuses": [],
                    "match_facts": [{"id": "id_1", "title": "安静庭院"}],
                    "pending_facts": [],
                    "matches": ["安静庭院"],
                    "pending": [],
                }
            ],
            "platform_requests": [],
            "db": turns[0]["db"],
            "model_calls": 1,
            "reasoning": [],
            "reply": "",
        }
    ]
    partial_diag = v2_dialogue_diagnostics.build_model_diagnostics(
        case="core-05",
        turns=partial_turns,
        provider=obs,
        report=report,
    )
    assert partial_diag["turns"][0]["request_range"]["status"] == "missing"
    unassessed_scopes = {u["scope"] for u in partial_diag["unassessed_items"]}
    assert "request_range" in unassessed_scopes
    assert "tool_events" in unassessed_scopes


def test_build_model_diagnostics_request_slice_and_cross_turn_correlation_contract() -> (
    None
):
    class ScriptedProvider:
        def __init__(self, responses: list[ModelResponse]) -> None:
            self._responses = responses
            self._idx = 0

        def generate(self, request: ModelRequest) -> ModelResponse:
            resp = self._responses[self._idx]
            self._idx += 1
            return resp

        def stream(self, request: ModelRequest, *, cancel_event: Any = None):
            yield ResponseCompletedEvent(response=self.generate(request))

    def _make_provider() -> ObservedModelProvider:
        obs = ObservedModelProvider(
            ScriptedProvider(
                [
                    ModelResponse(
                        content=(
                            ToolCallBlock(
                                id="raw_call_ws",
                                name="search_listings",
                                arguments={"scope": "workspace"},
                            ),
                            ToolCallBlock(
                                id="raw_call_save",
                                name="save_external_candidate",
                                arguments={"snapshot_ids": ["snap_raw_1"]},
                            ),
                        ),
                        stop_reason="tool_use",
                        usage=TokenUsage(
                            input_tokens=10, output_tokens=5, total_tokens=15
                        ),
                        provider_model="mock-model",
                    ),
                    ModelResponse(
                        content=(
                            ToolCallBlock(
                                id="raw_dup_call",
                                name="search_listings",
                                arguments={"scope": "workspace"},
                            ),
                        ),
                        stop_reason="tool_use",
                        usage=TokenUsage(
                            input_tokens=10, output_tokens=5, total_tokens=15
                        ),
                        provider_model="mock-model",
                    ),
                    ModelResponse(
                        content=(
                            ToolCallBlock(
                                id="raw_dup_call",
                                name="search_listings",
                                arguments={"scope": "workspace"},
                            ),
                        ),
                        stop_reason="tool_use",
                        usage=TokenUsage(
                            input_tokens=10, output_tokens=5, total_tokens=15
                        ),
                        provider_model="mock-model",
                    ),
                ]
            ),
            is_offline_fixture=False,
        )
        for idx in range(3):
            obs.generate(
                ModelRequest(
                    messages=(
                        ModelMessage(role="user", content=(TextBlock(text=f"u{idx}"),)),
                    )
                )
            )
        return obs

    def _base_turn(
        turn_no: int,
        *,
        start: int | None = None,
        end: int | None = None,
        model_calls: int = 0,
        tool_events: list[dict[str, Any]] | None = None,
        pending_card: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        turn: dict[str, Any] = {
            "turn": turn_no,
            "input": INPUTS["core-05"][0],
            "decision": "approve" if pending_card is None and turn_no == 2 else None,
            "decision_card_id": "raw_card_1" if turn_no == 2 else None,
            "task_status": "waiting_approval" if pending_card else "completed",
            "pending": pending_card["tool_name"] if pending_card else None,
            "pending_card": pending_card,
            "approvals": [],
            "new_traces": [],
            "platform_requests": [],
            "db": {},
            "model_calls": model_calls,
            "reasoning": [],
            "reply": "",
            "tool_events": tool_events if tool_events is not None else [],
        }
        if start is not None:
            turn["request_start"] = start
        if end is not None:
            turn["request_end"] = end
        return turn

    turns = [
        # Turn 1: mapped slice [0:1], parallel out-of-order tool_events + pending_card
        _base_turn(
            1,
            start=0,
            end=1,
            model_calls=1,
            tool_events=[
                {
                    "tool_call_id": "raw_call_save",
                    "tool_name": "save_external_candidate",
                    "batch_message_id": 200,
                    "call_index": 1,
                    "completion_order": 1,
                    "duration_ms": 5,
                    "status": "rejected",
                    "details": {},
                    "structured": {},
                },
                {
                    "tool_call_id": "raw_call_ws",
                    "tool_name": "search_listings",
                    "batch_message_id": 200,
                    "call_index": 0,
                    "completion_order": 2,
                    "duration_ms": 11,
                    "status": "completed",
                    "details": {
                        "scope": "workspace",
                        "matches": [],
                        "pending_confirmation": [],
                        "excluded": [],
                    },
                    "structured": {"scope": "workspace"},
                },
            ],
            pending_card={
                "id": "raw_card_1",
                "tool_name": "save_external_candidate",
                "status": "pending",
                "tool_call_id": "raw_call_save",
                "trigger_message_id": 200,
                "arguments": {"snapshot_ids": ["snap_raw_1"]},
            },
        ),
        # Turn 2: empty mapped slice [1:1], cross-turn pending receipt from Turn 1
        _base_turn(
            2,
            start=1,
            end=1,
            model_calls=0,
            tool_events=[
                {
                    "tool_call_id": "raw_call_save",
                    "tool_name": "save_external_candidate",
                    "batch_message_id": 200,
                    "call_index": 1,
                    "completion_order": 1,
                    "duration_ms": 9,
                    "status": "completed",
                    "details": {},
                    "structured": {},
                }
            ],
        ),
        # Turn 3: same call_id across two requests in the SAME mapped slice [1:3] -> ambiguous, stays None
        _base_turn(
            3,
            start=1,
            end=3,
            model_calls=2,
            tool_events=[
                {
                    "tool_call_id": "raw_dup_call",
                    "tool_name": "search_listings",
                    "batch_message_id": 300,
                    "call_index": 0,
                    "completion_order": 1,
                    "duration_ms": 6,
                    "status": "completed",
                    "details": {
                        "scope": "workspace",
                        "matches": [],
                        "pending_confirmation": [],
                        "excluded": [],
                    },
                    "structured": {"scope": "workspace"},
                }
            ],
        ),
        # Turn 4: missing request slice with model_calls=1 -> unassessed missing_request_slice, event request_index is None
        _base_turn(
            4,
            model_calls=1,
            tool_events=[
                {
                    "tool_call_id": "raw_unmapped_call",
                    "tool_name": "search_listings",
                    "batch_message_id": 400,
                    "call_index": 0,
                    "completion_order": 1,
                    "duration_ms": 3,
                    "status": "completed",
                    "details": {
                        "scope": "workspace",
                        "matches": [],
                        "pending_confirmation": [],
                        "excluded": [],
                    },
                    "structured": {"scope": "workspace"},
                }
            ],
        ),
        # Turn 5: out-of-bounds request slice [1:99] -> unassessed request_slice_out_of_bounds, event request_index is None
        _base_turn(
            5,
            start=1,
            end=99,
            model_calls=1,
            tool_events=[
                {
                    "tool_call_id": "raw_oob_call",
                    "tool_name": "search_listings",
                    "batch_message_id": 500,
                    "call_index": 0,
                    "completion_order": 1,
                    "duration_ms": 4,
                    "status": "completed",
                    "details": {
                        "scope": "workspace",
                        "matches": [],
                        "pending_confirmation": [],
                        "excluded": [],
                    },
                    "structured": {"scope": "workspace"},
                }
            ],
        ),
    ]

    report = {"mode": "model", "passed": False}
    diag_first = v2_dialogue_diagnostics.build_model_diagnostics(
        case="core-05",
        turns=turns,
        provider=_make_provider(),
        report=report,
    )
    diag_second = v2_dialogue_diagnostics.build_model_diagnostics(
        case="core-05",
        turns=turns,
        provider=_make_provider(),
        report=report,
    )

    # Parallel out-of-order correlation in Turn 1
    t1_req_calls = diag_first["turns"][0]["requests"][0]["tool_calls"]
    t1_events = diag_first["turns"][0]["tool_events"]
    assert t1_events[0]["call_ref"] == t1_req_calls[1]["call_ref"]
    assert t1_events[1]["call_ref"] == t1_req_calls[0]["call_ref"]
    assert t1_events[0]["request_index"] == 1
    assert t1_events[1]["request_index"] == 1
    assert t1_events[0]["batch_ref"] == t1_events[1]["batch_ref"]

    # Cross-turn pending card -> Turn 2 receipt correlation
    t1_pending = diag_first["turns"][0]["approval_diagnostics"]["pending_card"]
    t2_receipt = diag_first["turns"][1]["tool_events"][0]
    assert t2_receipt["request_index"] == 1
    assert t2_receipt["call_ref"] == t1_pending["call_ref"]
    assert t2_receipt["batch_ref"] == t1_pending["trigger_ref"]
    assert diag_first["turns"][1]["decision_card_ref"] == t1_pending["card_ref"]

    # Same call across two requests in Turn 3 -> unknown request_index and unmapped search audit
    assert diag_first["turns"][2]["tool_events"][0]["request_index"] is None
    assert (
        diag_first["turns"][2]["search_diagnostics"][0]["providers_verdict"]["status"]
        == "not_applicable"
    )

    # Missing and out-of-bounds slices
    assert diag_first["turns"][3]["request_range"]["status"] == "missing"
    assert diag_first["turns"][3]["tool_events"][0]["request_index"] is None
    assert diag_first["turns"][4]["request_range"]["status"] == "out_of_bounds"
    assert diag_first["turns"][4]["tool_events"][0]["request_index"] is None
    unassessed = {
        (item["target"], item["reason"]) for item in diag_first["unassessed_items"]
    }
    assert ("turn:4", "missing_request_slice") in unassessed
    assert ("turn:5", "request_slice_out_of_bounds") in unassessed

    # Sensitive tool_call_id stays [REDACTED] and never collides or links
    turns_with_sensitive_call = [
        _base_turn(
            1,
            start=0,
            end=1,
            model_calls=1,
            tool_events=[
                {
                    "tool_call_id": "sk-secret-leak-999",
                    "tool_name": "search_listings",
                    "batch_message_id": 200,
                    "call_index": 0,
                    "completion_order": 1,
                    "duration_ms": 2,
                    "status": "completed",
                    "details": {
                        "scope": "workspace",
                        "matches": [],
                        "pending_confirmation": [],
                        "excluded": [],
                    },
                    "structured": {"scope": "workspace"},
                }
            ],
        )
    ]
    diag_sensitive = v2_dialogue_diagnostics.build_model_diagnostics(
        case="core-05",
        turns=turns_with_sensitive_call,
        provider=_make_provider(),
        report=report,
    )
    assert diag_sensitive["turns"][0]["tool_events"][0]["call_ref"] == "[REDACTED]"
    assert diag_sensitive["turns"][0]["tool_events"][0]["request_index"] is None

    # Stable anonymous numbering across repeated runs
    assert diag_first["turns"] == diag_second["turns"]
    assert diag_first["model_requests"] == diag_second["model_requests"]


def test_real_search_and_comparison_enums_survive_projection_while_unknown_stay_hidden() -> (
    None
):
    from datetime import date

    # Verify real search_service exclusion codes via evaluate_listings_search
    criteria = search_service.SearchCriteria(
        city="杭州",
        max_monthly_rent_cny=5000,
        lease_months=6,
        district="滨江区",
        exclude_ids=["id_excluded"],
    )
    records = [
        listings.Listing(
            id="id_excluded",
            title="安静庭院",
            city="杭州",
            district="滨江区",
            monthly_rent_cny=3800,
            min_lease_months=6,
            source_kind="agent",
            source_name="manual",
            snapshot_date=date(2026, 1, 1),
        ),
        listings.Listing(
            id="id_wrong_city",
            title="异城候选",
            city="上海",
            district="徐汇区",
            monthly_rent_cny=3800,
            min_lease_months=6,
            source_kind="agent",
            source_name="manual",
            snapshot_date=date(2026, 1, 1),
        ),
        listings.Listing(
            id="id_wrong_district",
            title="城北公寓",
            city="杭州",
            district="西湖区",
            monthly_rent_cny=3800,
            min_lease_months=6,
            source_kind="agent",
            source_name="manual",
            snapshot_date=date(2026, 1, 1),
        ),
    ]
    evaluated = search_service.evaluate_listings_search(records, criteria)
    real_excluded = list(evaluated.excluded)
    # Inject one legacy-compatible entry and one unknown/sensitive entry to verify filtering
    excluded_with_compat_and_unknown = [
        *real_excluded,
        {
            "id": "id_legacy",
            "title": "手录庭院",
            "exclusion_reasons": [
                {"code": "excluded_by_id"},
                {"code": "wrong_city"},
                {"code": "wrong_district"},
                {"code": "sk-secret-leak-999"},
                {"code": "invented_exclusion_code"},
            ],
        },
    ]

    class StubProvider:
        def generate(self, request: ModelRequest) -> ModelResponse:
            return ModelResponse(
                content=(TextBlock(text="ok"),),
                stop_reason="stop",
                usage=TokenUsage(input_tokens=5, output_tokens=2, total_tokens=7),
                provider_model="mock-model",
            )

        def stream(self, request: ModelRequest, *, cancel_event: Any = None):
            yield ResponseCompletedEvent(response=self.generate(request))

    obs = ObservedModelProvider(StubProvider(), is_offline_fixture=False)
    turns = [
        {
            "turn": 1,
            "input": INPUTS["core-05"][0],
            "decision": None,
            "decision_card_id": None,
            "task_status": "completed",
            "pending": None,
            "pending_card": None,
            "approvals": [],
            "new_traces": [],
            "platform_requests": [],
            "db": {},
            "model_calls": 0,
            "request_start": 0,
            "request_end": 0,
            "tool_events": [
                {
                    "tool_call_id": "call_search_real_enums",
                    "tool_name": "search_listings",
                    "batch_message_id": 1,
                    "call_index": 0,
                    "completion_order": 1,
                    "duration_ms": 5,
                    "status": "completed",
                    "details": {
                        "scope": "workspace",
                        "stats": {
                            "matched_count": 0,
                            "pending_count": 0,
                            "excluded_count": len(excluded_with_compat_and_unknown),
                            "stats_scope": evaluated.stats.stats_scope,
                            "display_scope": evaluated.stats.display_scope,
                        },
                        "empty_reason": evaluated.empty_reason,
                        "matches": [],
                        "pending_confirmation": [],
                        "excluded": excluded_with_compat_and_unknown,
                    },
                    "structured": {"scope": "workspace"},
                },
                {
                    "tool_call_id": "call_cmp_full_ws",
                    "tool_name": "compare_listings",
                    "batch_message_id": 1,
                    "call_index": 1,
                    "completion_order": 2,
                    "duration_ms": 5,
                    "status": "completed",
                    "details": {
                        "scope": "workspace",
                        "stats_scope": "full_workspace",
                        "display_scope": "all",
                        "page": 1,
                        "page_size": 20,
                        "total": 1,
                        "qualified_count": 0,
                        "incomplete_count": 0,
                        "excluded_count": 0,
                        "items": [
                            {
                                "id": "id_excluded",
                                "title": "安静庭院",
                                "classification": "criteria_missing",
                                "commute": {"status": "not_requested"},
                            },
                            {
                                "id": "id_bad_class",
                                "title": "武林路开间",
                                "classification": "sk-secret-leak-999",
                                "commute": {"status": "not_requested"},
                            },
                        ],
                    },
                    "structured": {},
                },
                {
                    "tool_call_id": "call_cmp_full_sel",
                    "tool_name": "compare_listings",
                    "batch_message_id": 1,
                    "call_index": 2,
                    "completion_order": 3,
                    "duration_ms": 5,
                    "status": "completed",
                    "details": {
                        "scope": "workspace",
                        "stats_scope": "full_selection",
                        "display_scope": "page",
                        "page": 1,
                        "page_size": 20,
                        "total": 1,
                        "qualified_count": 1,
                        "incomplete_count": 0,
                        "excluded_count": 0,
                        "items": [
                            {
                                "id": "id_excluded",
                                "title": "安静庭院",
                                "classification": "qualified",
                                "commute": {"status": "not_requested"},
                            }
                        ],
                    },
                    "structured": {},
                },
                {
                    "tool_call_id": "call_cmp_unknown_scope",
                    "tool_name": "compare_listings",
                    "batch_message_id": 1,
                    "call_index": 3,
                    "completion_order": 4,
                    "duration_ms": 5,
                    "status": "completed",
                    "details": {
                        "scope": "workspace",
                        "stats_scope": "C:\\Users\\admin\\private\\case.sqlite",
                        "display_scope": "all",
                        "items": [],
                    },
                    "structured": {},
                },
            ],
            "reasoning": [],
            "reply": "",
        }
    ]
    diag = v2_dialogue_diagnostics.build_model_diagnostics(
        case="core-05",
        turns=turns,
        provider=obs,
        report={"mode": "model", "passed": True},
    )

    t1 = diag["turns"][0]
    excluded_items = t1["search_diagnostics"][0]["candidate_analysis"]["excluded_items"]
    projected_codes = [
        code for item in excluded_items for code in item["exclusion_reasons"]
    ]
    assert "excluded_by_request" in projected_codes
    assert "city_mismatch" in projected_codes
    assert "district_mismatch" in projected_codes
    assert "excluded_by_id" in projected_codes
    assert "wrong_city" in projected_codes
    assert "wrong_district" in projected_codes
    assert "invented_exclusion_code" not in projected_codes
    assert "sk-secret-leak-999" not in projected_codes

    cmp_events = [e for e in t1["tool_events"] if e["tool"] == "compare_listings"]
    assert cmp_events[0]["comparison_projection"]["stats_scope"] == "full_workspace"
    assert (
        cmp_events[0]["comparison_projection"]["items"][0]["classification"]
        == "criteria_missing"
    )
    assert (
        cmp_events[0]["comparison_projection"]["items"][1]["classification"]
        == "unknown"
    )
    assert cmp_events[1]["comparison_projection"]["stats_scope"] == "full_selection"
    assert cmp_events[2]["comparison_projection"]["stats_scope"] is None
    assert t1["comparison_diagnostics"][0]["stats_scope"] == "full_workspace"
    assert t1["comparison_diagnostics"][1]["stats_scope"] == "full_selection"
    assert t1["comparison_diagnostics"][2]["stats_scope"] is None

    # Search stats_scope preserves real StatsScope while rejecting comparison-only scopes
    assert (
        t1["search_diagnostics"][0]["candidate_analysis"]["stats_scope"]
        == evaluated.stats.stats_scope
    )
    search_only_stats_proj = v2_dialogue_model_diagnostics._sanitize_stats_dict(
        {"stats_scope": "full_workspace"}
    )
    assert search_only_stats_proj == {}

    # Domain model Literals must be covered by evals whitelists
    from evals.v2_dialogue_evidence import ALLOWED_SEARCH_STATS_SCOPES

    assert (
        v2_dialogue_model_diagnostics._ALLOWED_STATS_SCOPES
        is ALLOWED_SEARCH_STATS_SCOPES
    )
    for real_classification in get_args(candidate_facts.Classification):
        assert (
            real_classification
            in v2_dialogue_model_diagnostics._ALLOWED_CLASSIFICATIONS
        )
    for real_search_stats_scope in get_args(search_service.StatsScope):
        assert real_search_stats_scope in ALLOWED_SEARCH_STATS_SCOPES
    page_stats_annotation = candidate_facts.CandidatePage.model_fields[
        "stats_scope"
    ].annotation
    for real_cmp_stats_scope in get_args(page_stats_annotation):
        assert (
            real_cmp_stats_scope
            in v2_dialogue_model_diagnostics._ALLOWED_COMPARISON_STATS_SCOPES
        )
    # Legacy compatibility value preserved for comparison stats_scope
    assert (
        "full_source" in v2_dialogue_model_diagnostics._ALLOWED_COMPARISON_STATS_SCOPES
    )

    _assert_sanitized_blob(json.dumps(diag, ensure_ascii=False))


def _make_probe_compare_inputs(
    *,
    expected_titles: list[str],
    actual_titles: list[str],
    prior_titles: list[str] | None = None,
    scope: str = "workspace",
    requested_titles: list[str] | None = None,
    omit_requested_ids: bool = False,
    stats_scope: str | None = "full_selection",
    display_scope: str | None = "all",
    page: int = 1,
    page_size: int = 20,
    total: int | None = None,
    item_overrides: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build sanitized inputs for direct _build_turn_comparison_diagnostics probes."""
    title_to_raw_id = {
        "安静庭院": "ws_probe_a",
        "武林路开间": "ws_probe_b",
        "黄龙阁一居": "ws_probe_c",
        "城北公寓": "ws_probe_d",
        "超预算候选": "ws_probe_e",
        "西兴里开间": "pf_probe_1",
        "滨江春晓一居": "pf_probe_2",
        "钱江苑一居": "pf_probe_3",
    }
    id_anon = v2_dialogue_model_diagnostics.IdAnonymizer(prefix="id_ref")
    all_titles = (
        prior_titles
        if prior_titles is not None
        else [
            "安静庭院",
            "武林路开间",
            "黄龙阁一居",
            "城北公寓",
            "超预算候选",
        ]
    )
    prior_refs = [id_anon.anonymize(title_to_raw_id[t]) for t in all_titles]
    known_ids_by_scope: dict[str, dict[str, set[str]]] = {
        scope: {t: {id_anon.anonymize(title_to_raw_id[t])} for t in all_titles}
    }
    req_titles = actual_titles if requested_titles is None else requested_titles
    req_refs = [id_anon.anonymize(title_to_raw_id[t]) for t in req_titles]
    items = [
        {
            "id": title_to_raw_id[t],
            "title": t,
            "classification": "qualified",
            "commute": {"status": "estimated", "duration_seconds": 1200 + i * 300},
            **((item_overrides or {}).get(t) or {}),
        }
        for i, t in enumerate(actual_titles)
    ]
    details: dict[str, Any] = {
        "scope": scope,
        "page": page,
        "page_size": page_size,
        "items": items,
    }
    if stats_scope is not None:
        details["stats_scope"] = stats_scope
    if display_scope is not None:
        details["display_scope"] = display_scope
    if total is not None:
        details["total"] = total
    else:
        details["total"] = len(actual_titles)
    proj = v2_dialogue_model_diagnostics._project_comparison_event_payload(
        details, id_anonymizer=id_anon
    )
    turn_events = [
        {
            "call_ref": "call_ref_1",
            "batch_ref": "batch_ref_1",
            "request_index": 1,
            "tool": "compare_listings",
            "status": "completed",
            "comparison_projection": proj,
        }
    ]
    per_field: dict[str, Any] = {
        "scope": {"status": "valid_enum", "value": scope},
    }
    if not omit_requested_ids:
        id_key = "snapshot_ids" if scope == "platform" else "listing_ids"
        per_field[id_key] = {"status": "anonymized_id_list", "items": req_refs}
    call_ref_to_audit = {"call_ref_1": {"per_field": per_field}}
    spec: dict[str, Any] = {
        "plan": [
            [
                {
                    "tool": "compare_listings",
                    "arguments": {"scope": scope, "listing_refs": expected_titles},
                }
            ],
            {"reply": None},
        ],
        "expect": {"tools": ["compare_listings"]},
    }
    turn_db = (
        {"listing_facts": [{"id": title_to_raw_id[t], "title": t} for t in all_titles]}
        if scope == "workspace"
        else {"listing_facts": []}
    )
    return {
        "turn": {"turn": 3, "new_traces": [], "db": turn_db},
        "spec": spec,
        "turn_events": turn_events,
        "call_ref_to_audit": call_ref_to_audit,
        "prior_search_match_refs": prior_refs,
        "id_anonymizer": id_anon,
        "known_ids_by_scope": known_ids_by_scope,
        "ref_of": {t: id_anon.anonymize(raw) for t, raw in title_to_raw_id.items()},
    }


def test_comparison_three_old_probes_distinguish_user_authorized_scope() -> None:
    """Lock in the three governance probes: missing, subset match, and unauthorized extra."""
    all_five = ["安静庭院", "武林路开间", "黄龙阁一居", "城北公寓", "超预算候选"]
    subset_bc = ["武林路开间", "黄龙阁一居"]

    # Probe 1: User requires all 5, model requests and returns B, C -> missing 3.
    p1 = _make_probe_compare_inputs(expected_titles=all_five, actual_titles=subset_bc)
    diag1 = v2_dialogue_model_diagnostics._build_turn_comparison_diagnostics(
        turn=p1["turn"],
        spec=p1["spec"],
        turn_events=p1["turn_events"],
        call_ref_to_audit=p1["call_ref_to_audit"],
        prior_search_match_refs=p1["prior_search_match_refs"],
        id_anonymizer=p1["id_anonymizer"],
    )
    assert len(diag1) == 1
    assert diag1[0]["coverage_status"] == "scope_mismatch"
    assert set(diag1[0]["missing_expected_refs"]) == {
        p1["ref_of"]["安静庭院"],
        p1["ref_of"]["城北公寓"],
        p1["ref_of"]["超预算候选"],
    }

    # Probe 2: User requires only B, C, model requests and returns B, C -> complete.
    p2 = _make_probe_compare_inputs(expected_titles=subset_bc, actual_titles=subset_bc)
    diag2 = v2_dialogue_model_diagnostics._build_turn_comparison_diagnostics(
        turn=p2["turn"],
        spec=p2["spec"],
        turn_events=p2["turn_events"],
        call_ref_to_audit=p2["call_ref_to_audit"],
        prior_search_match_refs=p2["prior_search_match_refs"],
        id_anonymizer=p2["id_anonymizer"],
    )
    assert len(diag2) == 1
    assert diag2[0]["coverage_status"] == "complete"
    assert diag2[0]["missing_expected_refs"] == []
    assert diag2[0]["extra_refs"] == []

    # Probe 3: User requires only B, C, model requests and returns all 5 -> extra 3.
    p3 = _make_probe_compare_inputs(expected_titles=subset_bc, actual_titles=all_five)
    diag3 = v2_dialogue_model_diagnostics._build_turn_comparison_diagnostics(
        turn=p3["turn"],
        spec=p3["spec"],
        turn_events=p3["turn_events"],
        call_ref_to_audit=p3["call_ref_to_audit"],
        prior_search_match_refs=p3["prior_search_match_refs"],
        id_anonymizer=p3["id_anonymizer"],
    )
    assert len(diag3) == 1
    assert diag3[0]["coverage_status"] == "scope_mismatch"
    assert diag3[0]["missing_expected_refs"] == []
    assert set(diag3[0]["extra_refs"]) == {
        p3["ref_of"]["安静庭院"],
        p3["ref_of"]["城北公寓"],
        p3["ref_of"]["超预算候选"],
    }
    assert diag1[0]["extra_refs"] == []


def test_comparison_same_action_opposite_outcomes_via_build_model_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same model comparison action yields opposite conclusions when spec scope changes."""
    all_five = ["安静庭院", "武林路开间", "黄龙阁一居", "城北公寓", "超预算候选"]
    subset_bc = ["武林路开间", "黄龙阁一居"]

    class TwoCallProvider:
        def __init__(self, compare_ids: list[str]) -> None:
            self._compare_ids = compare_ids
            self._idx = 0

        def generate(self, request: ModelRequest) -> ModelResponse:
            if self._idx == 0:
                self._idx += 1
                return ModelResponse(
                    content=(
                        ToolCallBlock(
                            id="cmp_pair_ws_search",
                            name="search_listings",
                            arguments={
                                "scope": "workspace",
                                "max_monthly_rent_cny": 4500,
                            },
                        ),
                    ),
                    stop_reason="tool_use",
                    usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
                    provider_model="mock-model",
                )
            self._idx += 1
            return ModelResponse(
                content=(
                    ToolCallBlock(
                        id="cmp_pair_call",
                        name="compare_listings",
                        arguments={
                            "scope": "workspace",
                            "listing_ids": self._compare_ids,
                        },
                    ),
                ),
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
                provider_model="mock-model",
            )

        def stream(self, request: ModelRequest, *, cancel_event: Any = None):
            yield ResponseCompletedEvent(response=self.generate(request))

    raw_by_title = {
        "安静庭院": "raw_pair_a",
        "武林路开间": "raw_pair_b",
        "黄龙阁一居": "raw_pair_c",
        "城北公寓": "raw_pair_d",
        "超预算候选": "raw_pair_e",
    }

    def run_with_spec(expected_titles: list[str]) -> dict[str, Any]:
        custom_cases = {
            "core-05": {
                "turns": [
                    {"input": INPUTS["core-05"][0], "expect": {}},
                    {
                        "input": INPUTS["core-05"][2],
                        "plan": [
                            [
                                {
                                    "tool": "compare_listings",
                                    "arguments": {
                                        "scope": "workspace",
                                        "listing_refs": expected_titles,
                                    },
                                }
                            ],
                            {"reply": None},
                        ],
                        "expect": {"tools": ["compare_listings"]},
                    },
                ]
            }
        }
        monkeypatch.setattr(
            v2_dialogue_model_diagnostics, "source_cases", lambda: custom_cases
        )
        obs = ObservedModelProvider(
            TwoCallProvider([raw_by_title[t] for t in subset_bc]),
            is_offline_fixture=False,
        )
        for p in ("t1", "t2"):
            obs.generate(
                ModelRequest(
                    messages=(ModelMessage(role="user", content=(TextBlock(text=p),)),)
                )
            )
        ws_facts = [
            {"id": raw_by_title[t], "title": t, "city": "杭州"} for t in all_five
        ]
        turns = [
            {
                "turn": 1,
                "input": INPUTS["core-05"][0],
                "decision": None,
                "decision_card_id": None,
                "task_status": "completed",
                "pending": None,
                "pending_card": None,
                "approvals": [],
                "new_traces": [],
                "platform_requests": [],
                "db": {
                    "budget": 4000,
                    "workspace": {"city": "杭州", "max_monthly_rent_cny": 4000},
                    "listing_facts": ws_facts,
                    "listings": all_five,
                    "memories": [],
                    "appointments": 0,
                },
                "model_calls": 1,
                "request_start": 0,
                "request_end": 1,
                "tool_events": [
                    {
                        "tool_call_id": "cmp_pair_ws_search",
                        "tool_name": "search_listings",
                        "batch_message_id": 1,
                        "call_index": 0,
                        "completion_order": 1,
                        "duration_ms": 5,
                        "status": "completed",
                        "details": {
                            "scope": "workspace",
                            "matches": [
                                {"id": raw_by_title[t], "title": t} for t in all_five
                            ],
                            "pending_confirmation": [],
                            "excluded": [],
                            "stats": {
                                "matched_count": 5,
                                "pending_count": 0,
                                "excluded_count": 0,
                            },
                        },
                        "structured": {"scope": "workspace"},
                    }
                ],
                "reasoning": [],
                "reply": "",
            },
            {
                "turn": 2,
                "input": INPUTS["core-05"][2],
                "decision": None,
                "decision_card_id": None,
                "task_status": "completed",
                "pending": None,
                "pending_card": None,
                "approvals": [],
                "new_traces": [],
                "platform_requests": [],
                "db": {
                    "budget": 4000,
                    "workspace": {"city": "杭州", "max_monthly_rent_cny": 4000},
                    "listing_facts": ws_facts,
                    "listings": all_five,
                    "memories": [],
                    "appointments": 0,
                },
                "model_calls": 1,
                "request_start": 1,
                "request_end": 2,
                "tool_events": [
                    {
                        "tool_call_id": "cmp_pair_call",
                        "tool_name": "compare_listings",
                        "batch_message_id": 2,
                        "call_index": 0,
                        "completion_order": 1,
                        "duration_ms": 5,
                        "status": "completed",
                        "details": {
                            "scope": "workspace",
                            "stats_scope": "full_selection",
                            "display_scope": "all",
                            "page": 1,
                            "page_size": 20,
                            "total": 2,
                            "qualified_count": 2,
                            "incomplete_count": 0,
                            "excluded_count": 0,
                            "items": [
                                {
                                    "id": raw_by_title[t],
                                    "title": t,
                                    "classification": "qualified",
                                    "commute": {
                                        "status": "estimated",
                                        "duration_seconds": 1200 + i * 300,
                                    },
                                }
                                for i, t in enumerate(subset_bc)
                            ],
                        },
                        "structured": {},
                    }
                ],
                "reasoning": [],
                "reply": "",
            },
        ]
        return v2_dialogue_diagnostics.build_model_diagnostics(
            case="core-05",
            turns=turns,
            provider=obs,
            report={
                "mode": "model",
                "passed": True,
                "assessment": {
                    "overall_status": "passed",
                    "manual_review": {"required": False},
                },
            },
        )

    diag_all = run_with_spec(all_five)
    assert (
        diag_all["turns"][1]["comparison_diagnostics"][0]["coverage_status"]
        == "scope_mismatch"
    )
    assert (
        diag_all["first_provable_deviation"]["reason_code"]
        == "comparison_scope_mismatch"
    )
    assert diag_all["first_provable_deviation"]["category"] == "model_parameter_error"

    diag_sub = run_with_spec(subset_bc)
    assert (
        diag_sub["turns"][1]["comparison_diagnostics"][0]["coverage_status"]
        == "complete"
    )
    assert diag_sub["deviations"] == []
    assert diag_sub["root_cause"] == "passed"


def test_comparison_empty_search_cross_source_and_ambiguous_expectation() -> None:
    """Empty prior search and cross-source calls must never fabricate workspace expectations."""
    all_five = ["安静庭院", "武林路开间", "黄龙阁一居", "城北公寓", "超预算候选"]
    subset_abc = ["安静庭院", "武林路开间", "黄龙阁一居"]

    # 1. Empty search before compare: explicit spec [A, B, C] still evaluates against [A, B, C],
    #    while missing spec marks unassessed instead of falling back to Turn 1's 5 matches.
    p_empty_explicit = _make_probe_compare_inputs(
        expected_titles=subset_abc,
        actual_titles=["安静庭院", "武林路开间"],
        prior_titles=all_five,
    )
    diag_empty_explicit = (
        v2_dialogue_model_diagnostics._build_turn_comparison_diagnostics(
            turn=p_empty_explicit["turn"],
            spec=p_empty_explicit["spec"],
            turn_events=p_empty_explicit["turn_events"],
            call_ref_to_audit=p_empty_explicit["call_ref_to_audit"],
            id_anonymizer=p_empty_explicit["id_anonymizer"],
            known_ids_by_scope=p_empty_explicit["known_ids_by_scope"],
        )
    )
    assert diag_empty_explicit[0]["coverage_status"] == "scope_mismatch"
    assert diag_empty_explicit[0]["missing_expected_refs"] == [
        p_empty_explicit["ref_of"]["黄龙阁一居"]
    ]

    p_empty_ambiguous = _make_probe_compare_inputs(
        expected_titles=subset_abc,
        actual_titles=["安静庭院", "武林路开间"],
        prior_titles=all_five,
    )
    p_empty_ambiguous["spec"] = {"expect": {"tools": ["compare_listings"]}}
    diag_empty_ambiguous = (
        v2_dialogue_model_diagnostics._build_turn_comparison_diagnostics(
            turn=p_empty_ambiguous["turn"],
            spec=p_empty_ambiguous["spec"],
            turn_events=p_empty_ambiguous["turn_events"],
            call_ref_to_audit=p_empty_ambiguous["call_ref_to_audit"],
            id_anonymizer=p_empty_ambiguous["id_anonymizer"],
            known_ids_by_scope=p_empty_ambiguous["known_ids_by_scope"],
        )
    )
    assert diag_empty_ambiguous[0]["coverage_status"] == "unassessed"
    assert (
        diag_empty_ambiguous[0]["unassessed_reason"]
        == "missing_expected_comparison_scope"
    )
    assert diag_empty_ambiguous[0]["missing_expected_refs"] == []

    # 2. Cross-source C12/C21-like call on a turn with no comparison expectation:
    #    must be unassessed, never scope_mismatch with workspace refs.
    p_cross_no_spec = _make_probe_compare_inputs(
        expected_titles=["西兴里开间", "钱江苑一居"],
        actual_titles=["西兴里开间", "钱江苑一居"],
        prior_titles=["西兴里开间", "钱江苑一居"],
        scope="platform",
    )
    p_cross_no_spec["spec"] = {"expect": {"response_only": True}}
    p_cross_no_spec["known_ids_by_scope"]["workspace"] = {
        "安静庭院": {"id_ref_ws_1"},
        "武林路开间": {"id_ref_ws_2"},
    }
    diag_cross_no_spec = (
        v2_dialogue_model_diagnostics._build_turn_comparison_diagnostics(
            turn=p_cross_no_spec["turn"],
            spec=p_cross_no_spec["spec"],
            turn_events=p_cross_no_spec["turn_events"],
            call_ref_to_audit=p_cross_no_spec["call_ref_to_audit"],
            id_anonymizer=p_cross_no_spec["id_anonymizer"],
            known_ids_by_scope=p_cross_no_spec["known_ids_by_scope"],
        )
    )
    assert diag_cross_no_spec[0]["coverage_status"] == "unassessed"
    assert diag_cross_no_spec[0]["missing_expected_refs"] == []

    # 3. Cross-source wrong source: spec expects workspace, model only runs platform -> source_mismatch
    #    without fabricating cross-source missing_expected_refs.
    p_wrong_source = _make_probe_compare_inputs(
        expected_titles=["西兴里开间", "钱江苑一居"],
        actual_titles=["西兴里开间", "钱江苑一居"],
        prior_titles=["西兴里开间", "钱江苑一居"],
        scope="platform",
    )
    p_wrong_source["known_ids_by_scope"]["workspace"] = {
        "安静庭院": {"id_ref_ws_1"},
        "武林路开间": {"id_ref_ws_2"},
    }
    p_wrong_source["spec"] = {
        "plan": [
            [
                {
                    "tool": "compare_listings",
                    "arguments": {
                        "scope": "workspace",
                        "listing_refs": ["安静庭院", "武林路开间"],
                    },
                }
            ]
        ],
        "expect": {"tools": ["compare_listings"]},
    }
    diag_wrong_source = (
        v2_dialogue_model_diagnostics._build_turn_comparison_diagnostics(
            turn=p_wrong_source["turn"],
            spec=p_wrong_source["spec"],
            turn_events=p_wrong_source["turn_events"],
            call_ref_to_audit=p_wrong_source["call_ref_to_audit"],
            id_anonymizer=p_wrong_source["id_anonymizer"],
            known_ids_by_scope=p_wrong_source["known_ids_by_scope"],
        )
    )
    assert diag_wrong_source[0]["coverage_status"] == "source_mismatch"
    assert diag_wrong_source[0]["expected_scope"] == "workspace"
    assert diag_wrong_source[0]["scope"] == "platform"
    assert diag_wrong_source[0]["missing_expected_refs"] == []
    devs = v2_dialogue_model_diagnostics._build_comparison_deviations(
        3, diag_wrong_source
    )
    assert len(devs) == 1
    assert devs[0]["reason_code"] == "comparison_source_mismatch"

    # 4. Ambiguous ID mapping (duplicate title -> 2 IDs) and unresolved expected ref -> unassessed.
    p_dup = _make_probe_compare_inputs(
        expected_titles=["安静庭院", "武林路开间"],
        actual_titles=["安静庭院", "武林路开间"],
    )
    p_dup["known_ids_by_scope"]["workspace"]["安静庭院"].add("id_ref_dup")
    diag_dup = v2_dialogue_model_diagnostics._build_turn_comparison_diagnostics(
        turn=p_dup["turn"],
        spec=p_dup["spec"],
        turn_events=p_dup["turn_events"],
        call_ref_to_audit=p_dup["call_ref_to_audit"],
        id_anonymizer=p_dup["id_anonymizer"],
        known_ids_by_scope=p_dup["known_ids_by_scope"],
    )
    assert diag_dup[0]["coverage_status"] == "unassessed"
    assert diag_dup[0]["unassessed_reason"] == "ambiguous_expected_id_mapping"


def test_comparison_pagination_full_stats_and_missing_stats_paths() -> None:
    """Separate request, backend full stats, and page display without pagination false alarms."""
    all_five = ["安静庭院", "武林路开间", "黄龙阁一居", "城北公寓", "超预算候选"]

    # 1. Full stats (total=5, stats_scope=full_selection) with paginated display (page 1, page_size 2):
    #    Model requested all 5 -> complete!
    p_page_ok = _make_probe_compare_inputs(
        expected_titles=all_five,
        actual_titles=all_five[:2],
        requested_titles=all_five,
        stats_scope="full_selection",
        display_scope="page",
        page=1,
        page_size=2,
        total=5,
    )
    d_page_ok = v2_dialogue_model_diagnostics._build_turn_comparison_diagnostics(
        turn=p_page_ok["turn"],
        spec=p_page_ok["spec"],
        turn_events=p_page_ok["turn_events"],
        call_ref_to_audit=p_page_ok["call_ref_to_audit"],
        id_anonymizer=p_page_ok["id_anonymizer"],
        known_ids_by_scope=p_page_ok["known_ids_by_scope"],
    )
    assert d_page_ok[0]["coverage_status"] == "complete"
    assert d_page_ok[0]["is_paginated"] is True
    assert d_page_ok[0]["full_stats_available"] is True
    assert d_page_ok[0]["missing_expected_refs"] == []
    assert d_page_ok[0]["extra_refs"] == []

    # 2. Full stats + paginated display, model omitted 1 (requested 4, total=4) -> scope_mismatch!
    p_page_miss = _make_probe_compare_inputs(
        expected_titles=all_five,
        actual_titles=all_five[:2],
        requested_titles=all_five[:4],
        stats_scope="full_selection",
        display_scope="page",
        page=1,
        page_size=2,
        total=4,
    )
    d_page_miss = v2_dialogue_model_diagnostics._build_turn_comparison_diagnostics(
        turn=p_page_miss["turn"],
        spec=p_page_miss["spec"],
        turn_events=p_page_miss["turn_events"],
        call_ref_to_audit=p_page_miss["call_ref_to_audit"],
        id_anonymizer=p_page_miss["id_anonymizer"],
        known_ids_by_scope=p_page_miss["known_ids_by_scope"],
    )
    assert d_page_miss[0]["coverage_status"] == "scope_mismatch"
    assert d_page_miss[0]["stats_vs_expected_status"] == "under_count"
    assert d_page_miss[0]["missing_expected_refs"] == [
        p_page_miss["ref_of"]["超预算候选"]
    ]

    # 3. Paginated display WITHOUT full stats (stats_scope=None, total=None) when request matched:
    #    never infer full set from page 1 -> unassessed!
    p_page_nostats = _make_probe_compare_inputs(
        expected_titles=all_five,
        actual_titles=all_five[:2],
        requested_titles=all_five,
        stats_scope=None,
        display_scope="page",
        page=1,
        page_size=2,
    )
    p_page_nostats["turn_events"][0]["comparison_projection"]["total"] = None
    d_page_nostats = v2_dialogue_model_diagnostics._build_turn_comparison_diagnostics(
        turn=p_page_nostats["turn"],
        spec=p_page_nostats["spec"],
        turn_events=p_page_nostats["turn_events"],
        call_ref_to_audit=p_page_nostats["call_ref_to_audit"],
        id_anonymizer=p_page_nostats["id_anonymizer"],
        known_ids_by_scope=p_page_nostats["known_ids_by_scope"],
    )
    assert d_page_nostats[0]["coverage_status"] == "unassessed"
    assert d_page_nostats[0]["unassessed_reason"] == "missing_full_comparison_stats"

    # 4. Model requested right subset [B, C], backend returned extra [A, B, C] -> execution_deviation!
    p_exec_extra = _make_probe_compare_inputs(
        expected_titles=["武林路开间", "黄龙阁一居"],
        actual_titles=["安静庭院", "武林路开间", "黄龙阁一居"],
        requested_titles=["武林路开间", "黄龙阁一居"],
    )
    d_exec_extra = v2_dialogue_model_diagnostics._build_turn_comparison_diagnostics(
        turn=p_exec_extra["turn"],
        spec=p_exec_extra["spec"],
        turn_events=p_exec_extra["turn_events"],
        call_ref_to_audit=p_exec_extra["call_ref_to_audit"],
        id_anonymizer=p_exec_extra["id_anonymizer"],
        known_ids_by_scope=p_exec_extra["known_ids_by_scope"],
    )
    assert d_exec_extra[0]["coverage_status"] == "scope_mismatch"
    assert d_exec_extra[0]["extra_refs"] == [p_exec_extra["ref_of"]["安静庭院"]]
    exec_devs = v2_dialogue_model_diagnostics._build_comparison_deviations(
        3, d_exec_extra
    )
    assert exec_devs[0]["category"] == "execution_deviation"

    # 5. Model omitted listing_ids (all_workspace) when spec only asked for [B, C] -> scope_mismatch!
    p_all_ws = _make_probe_compare_inputs(
        expected_titles=["武林路开间", "黄龙阁一居"],
        actual_titles=all_five,
        omit_requested_ids=True,
    )
    d_all_ws = v2_dialogue_model_diagnostics._build_turn_comparison_diagnostics(
        turn=p_all_ws["turn"],
        spec=p_all_ws["spec"],
        turn_events=p_all_ws["turn_events"],
        call_ref_to_audit=p_all_ws["call_ref_to_audit"],
        id_anonymizer=p_all_ws["id_anonymizer"],
        known_ids_by_scope=p_all_ws["known_ids_by_scope"],
    )
    assert d_all_ws[0]["requested_scope_mode"] == "all_workspace"
    assert d_all_ws[0]["coverage_status"] == "scope_mismatch"
    assert set(d_all_ws[0]["extra_refs"]) == {
        p_all_ws["ref_of"]["安静庭院"],
        p_all_ws["ref_of"]["城北公寓"],
        p_all_ws["ref_of"]["超预算候选"],
    }
    _assert_sanitized_blob(
        json.dumps(
            [d_page_ok, d_page_miss, d_page_nostats, d_exec_extra, d_all_ws],
            ensure_ascii=False,
        ),
        forbidden_ids=(
            "ws_probe_a",
            "ws_probe_b",
            "ws_probe_c",
            "ws_probe_d",
            "ws_probe_e",
        ),
    )


def test_comparison_non_full_stats_scopes_mark_unassessed_while_preserving_full_scopes() -> (
    None
):
    """Distinguish closed-set displayable stats_scope from scopes proving full coverage."""
    all_five = ["安静庭院", "武林路开间", "黄龙阁一居", "城北公寓", "超预算候选"]
    collected: list[Any] = []

    # 1. Partial/page stats scopes are valid for display, but cannot prove full set on page 1.
    for scope_val in ("partial_source", "query_page", "partial_query_page"):
        probe = _make_probe_compare_inputs(
            expected_titles=all_five,
            actual_titles=all_five[:2],
            requested_titles=all_five,
            stats_scope=scope_val,
            display_scope="page",
            page=1,
            page_size=2,
            total=5,
        )
        diag = v2_dialogue_model_diagnostics._build_turn_comparison_diagnostics(
            turn=probe["turn"],
            spec=probe["spec"],
            turn_events=probe["turn_events"],
            call_ref_to_audit=probe["call_ref_to_audit"],
            id_anonymizer=probe["id_anonymizer"],
            known_ids_by_scope=probe["known_ids_by_scope"],
        )
        assert diag[0]["stats_scope"] == scope_val
        assert diag[0]["full_stats_available"] is False
        assert diag[0]["is_paginated"] is True
        assert diag[0]["coverage_status"] == "unassessed"
        assert diag[0]["unassessed_reason"] == "missing_full_comparison_stats"
        assert diag[0]["stats_vs_expected_status"] == "missing_evidence"
        collected.append(diag)

    # 2. Full scopes (full_selection, full_workspace, and legacy full_source) prove full coverage.
    for full_scope in ("full_selection", "full_workspace", "full_source"):
        probe = _make_probe_compare_inputs(
            expected_titles=all_five,
            actual_titles=all_five[:2],
            requested_titles=all_five,
            stats_scope=full_scope,
            display_scope="page",
            page=1,
            page_size=2,
            total=5,
        )
        diag = v2_dialogue_model_diagnostics._build_turn_comparison_diagnostics(
            turn=probe["turn"],
            spec=probe["spec"],
            turn_events=probe["turn_events"],
            call_ref_to_audit=probe["call_ref_to_audit"],
            id_anonymizer=probe["id_anonymizer"],
            known_ids_by_scope=probe["known_ids_by_scope"],
        )
        assert diag[0]["stats_scope"] == full_scope
        assert diag[0]["full_stats_available"] is True
        assert diag[0]["coverage_status"] == "complete"
        assert diag[0]["unassessed_reason"] is None
        collected.append(diag)

    # 3. Real missing / extra items still fail as scope_mismatch even with non-full stats_scope.
    p_real_miss = _make_probe_compare_inputs(
        expected_titles=all_five,
        actual_titles=all_five[:2],
        requested_titles=all_five[:4],
        stats_scope="partial_source",
        display_scope="page",
        page=1,
        page_size=2,
        total=4,
    )
    d_real_miss = v2_dialogue_model_diagnostics._build_turn_comparison_diagnostics(
        turn=p_real_miss["turn"],
        spec=p_real_miss["spec"],
        turn_events=p_real_miss["turn_events"],
        call_ref_to_audit=p_real_miss["call_ref_to_audit"],
        id_anonymizer=p_real_miss["id_anonymizer"],
        known_ids_by_scope=p_real_miss["known_ids_by_scope"],
    )
    assert d_real_miss[0]["full_stats_available"] is False
    assert d_real_miss[0]["coverage_status"] == "scope_mismatch"
    assert d_real_miss[0]["missing_expected_refs"] == [
        p_real_miss["ref_of"]["超预算候选"]
    ]

    p_real_extra = _make_probe_compare_inputs(
        expected_titles=all_five[:2],
        actual_titles=all_five[:3],
        requested_titles=all_five[:2],
        stats_scope="query_page",
        display_scope="page",
        page=1,
        page_size=3,
        total=3,
    )
    d_real_extra = v2_dialogue_model_diagnostics._build_turn_comparison_diagnostics(
        turn=p_real_extra["turn"],
        spec=p_real_extra["spec"],
        turn_events=p_real_extra["turn_events"],
        call_ref_to_audit=p_real_extra["call_ref_to_audit"],
        id_anonymizer=p_real_extra["id_anonymizer"],
        known_ids_by_scope=p_real_extra["known_ids_by_scope"],
    )
    assert d_real_extra[0]["full_stats_available"] is False
    assert d_real_extra[0]["coverage_status"] == "scope_mismatch"
    assert d_real_extra[0]["extra_refs"] == [p_real_extra["ref_of"]["黄龙阁一居"]]

    # 4. Independent expectation missing plan stays unassessed without claiming full_stats_available.
    p_unmatched = _make_probe_compare_inputs(
        expected_titles=all_five,
        actual_titles=all_five[:2],
        requested_titles=all_five,
        stats_scope="partial_query_page",
        display_scope="page",
        page=1,
        page_size=2,
        total=5,
    )
    p_unmatched["spec"] = {"expect": {"tools": ["compare_listings"]}}
    d_unmatched = v2_dialogue_model_diagnostics._build_turn_comparison_diagnostics(
        turn=p_unmatched["turn"],
        spec=p_unmatched["spec"],
        turn_events=p_unmatched["turn_events"],
        call_ref_to_audit=p_unmatched["call_ref_to_audit"],
        id_anonymizer=p_unmatched["id_anonymizer"],
        known_ids_by_scope=p_unmatched["known_ids_by_scope"],
    )
    assert d_unmatched[0]["coverage_status"] == "unassessed"
    assert d_unmatched[0]["unassessed_reason"] == "missing_expected_comparison_scope"
    assert d_unmatched[0]["full_stats_available"] is False
    assert d_unmatched[0]["stats_scope"] == "partial_query_page"

    collected.extend([d_real_miss, d_real_extra, d_unmatched])
    _assert_sanitized_blob(
        json.dumps(collected, ensure_ascii=False),
        forbidden_ids=(
            "ws_probe_a",
            "ws_probe_b",
            "ws_probe_c",
            "ws_probe_d",
            "ws_probe_e",
        ),
    )


def test_render_model_diagnostics_clarifies_comparison_shortest_scope() -> None:
    """Markdown comparison rendering must qualify shortest_title as current-page displayed scope including non-qualified items."""
    # Counterexample 1: shortest duration belongs to an excluded item, while qualified items are slower.
    p_non_qualified = _make_probe_compare_inputs(
        expected_titles=["武林路开间", "黄龙阁一居", "超预算候选"],
        actual_titles=["武林路开间", "黄龙阁一居", "超预算候选"],
        item_overrides={
            "武林路开间": {
                "classification": "qualified",
                "commute": {"status": "estimated", "duration_seconds": 1500},
            },
            "黄龙阁一居": {
                "classification": "incomplete",
                "commute": {"status": "estimated", "duration_seconds": 1200},
            },
            "超预算候选": {
                "classification": "excluded",
                "commute": {"status": "estimated", "duration_seconds": 600},
            },
        },
    )
    diag_non_qualified = (
        v2_dialogue_model_diagnostics._build_turn_comparison_diagnostics(
            turn=p_non_qualified["turn"],
            spec=p_non_qualified["spec"],
            turn_events=p_non_qualified["turn_events"],
            call_ref_to_audit=p_non_qualified["call_ref_to_audit"],
            id_anonymizer=p_non_qualified["id_anonymizer"],
            known_ids_by_scope=p_non_qualified["known_ids_by_scope"],
        )
    )
    # JSON shortest_title semantics remain unchanged.
    assert diag_non_qualified[0]["shortest_title"] == "超预算候选"

    # Counterexample 2: paginated page 1 shortest does not cover unrendered pages.
    p_paginated = _make_probe_compare_inputs(
        expected_titles=["安静庭院", "武林路开间", "黄龙阁一居", "城北公寓"],
        actual_titles=["安静庭院", "武林路开间"],
        requested_titles=["安静庭院", "武林路开间", "黄龙阁一居", "城北公寓"],
        stats_scope="full_selection",
        display_scope="page",
        page=1,
        page_size=2,
        total=4,
    )
    diag_paginated = v2_dialogue_model_diagnostics._build_turn_comparison_diagnostics(
        turn=p_paginated["turn"],
        spec=p_paginated["spec"],
        turn_events=p_paginated["turn_events"],
        call_ref_to_audit=p_paginated["call_ref_to_audit"],
        id_anonymizer=p_paginated["id_anonymizer"],
        known_ids_by_scope=p_paginated["known_ids_by_scope"],
    )
    assert diag_paginated[0]["shortest_title"] == "安静庭院"

    markdown = v2_dialogue_model_diagnostics.render_model_diagnostics(
        {
            "case": "compare_shortest_probe",
            "passed": True,
            "primary_category": "passed",
            "root_cause": "none",
            "turns": [
                {
                    "turn": 1,
                    "task_status": "completed",
                    "decision": None,
                    "comparison_diagnostics": [
                        diag_non_qualified[0],
                        diag_paginated[0],
                    ],
                }
            ],
        }
    )
    compare_lines = [
        line for line in markdown.splitlines() if line.lstrip().startswith("- Compare ")
    ]
    assert len(compare_lines) == 2
    for expected_title, line in zip(
        ("超预算候选", "安静庭院"), compare_lines, strict=True
    ):
        assert expected_title in line
        assert f"shortest={expected_title}" not in line
        assert "本页已显示可用耗时中的最短" in line
        assert "含非合格项" in line
        assert "不代表合格排名" in line
    _assert_sanitized_blob(
        markdown,
        forbidden_ids=(
            "ws_probe_a",
            "ws_probe_b",
            "ws_probe_c",
            "ws_probe_d",
            "ws_probe_e",
        ),
    )


_SEARCH_SKIPPED_KEYS = (
    "scope",
    "status",
    "call_ref",
    "batch_ref",
    "request_index",
    "error_code",
    "criteria",
    "criteria_diagnostics",
    "district_diagnostics",
    "candidate_analysis",
    "providers_verdict",
    "skip_district_priority_verdict",
)
_SEARCH_ACTIVE_KEYS = (
    *_SEARCH_SKIPPED_KEYS[:6],
    "partial_failures",
    *_SEARCH_SKIPPED_KEYS[6:],
)
_SKIPPED_VERDICT = {"status": "not_applicable", "reason": "skipped_trace"}


def test_search_diagnostics_event_edges_and_summary() -> None:
    skip_call = ToolCallBlock(
        id="call_skip_evt", name="search_listings", arguments={"scope": "workspace"}
    )
    active_call = ToolCallBlock(
        id="call_active_evt",
        name="search_listings",
        arguments={
            "scope": "platform",
            "providers": ["anjuke"],
            "exclude_ids": ["raw_excl_evt"],
        },
    )
    receipt = {
        "scope": "platform",
        "empty_reason": "all_excluded",
        "excluded": [{"id": "obs_excl_evt"}],
        "stats": {"excluded_count": 5, "matched_count": 0, "page": 2},
    }
    provider = ObservedModelProvider(
        ScriptedModelProvider(
            steps=[
                ScriptedStep(
                    tool_calls=(skip_call, active_call), stop_reason="tool_use"
                ),
                ScriptedStep(chunks=("ok",)),
            ]
        ),
        is_offline_fixture=False,
    )
    provider.generate(
        ModelRequest(
            messages=(ModelMessage(role="user", content=(TextBlock(text="找房"),)),)
        )
    )
    provider.generate(
        ModelRequest(
            messages=(
                ModelMessage(
                    role="tool",
                    content=(
                        ToolResultBlock(
                            tool_call_id=active_call.id,
                            name=active_call.name,
                            content=json.dumps(receipt),
                        ),
                    ),
                ),
            )
        )
    )
    diag = v2_dialogue_model_diagnostics.build_model_diagnostics(
        case="mixed-08",
        turns=[
            {
                "turn": 1,
                "request_start": 0,
                "request_end": 2,
                "model_calls": 2,
                "reply": "UNKNOWN_FREE_TEXT_REPLY_SHOULD_HIDE",
                "platform_requests": [],
                "tool_events": [
                    {
                        "tool_call_id": skip_call.id,
                        "tool_name": "search_listings",
                        "batch_message_id": 701,
                        "status": "skipped",
                        "details": {
                            "scope": "workspace",
                            "error_code": "source_timeout",
                        },
                        "structured": {"scope": "workspace"},
                    },
                    {
                        "tool_call_id": active_call.id,
                        "tool_name": "search_listings",
                        "batch_message_id": 701,
                        "status": "completed",
                        "details": {
                            "scope": "platform",
                            "stats": {},
                            "excluded": [],
                            "partial_failures": [{"code": "source_timeout"}],
                            "source_statuses": [{"provider": "anjuke", "status": "ok"}],
                        },
                        "structured": {"scope": "platform"},
                    },
                ],
            }
        ],
        provider=provider,
        report={
            "assessment": {
                "overall_status": "unassessed",
                "manual_review": {"required": True},
            }
        },
    )
    skipped, active = diag["turns"][0]["search_diagnostics"]
    assert list(skipped) == list(_SEARCH_SKIPPED_KEYS)
    assert "partial_failures" not in skipped
    assert skipped["status"] == "skipped"
    assert skipped["call_ref"] is not None
    assert skipped["batch_ref"] is not None
    assert skipped["request_index"] == 1
    assert skipped["error_code"] == "source_timeout"
    assert skipped["candidate_analysis"]["empty_basis_status"] == "skipped"
    assert skipped["providers_verdict"] == _SKIPPED_VERDICT
    assert skipped["skip_district_priority_verdict"] == _SKIPPED_VERDICT

    assert list(active) == list(_SEARCH_ACTIVE_KEYS)
    assert active["partial_failures"] == ["source_timeout"]
    active_ca = active["candidate_analysis"]
    # Explicit excluded=[] (0) must not be replaced by receipt excluded/stats counts;
    # empty stats={} must still fall back to the receipt stats (page=2).
    assert active_ca["excluded_count"] == 0
    assert active_ca["empty_reason"] == "all_excluded"
    assert active_ca["page"] == 2
    assert len(active_ca["exclude_ids_applied"]) == 1

    assert [(item["scope"], item["reason"]) for item in diag["unassessed_items"]] == [
        ("reply_text", "reply_prose_redacted_for_safety"),
        ("skip_district_priority", "missing_skip_district_priority_evidence"),
        ("platform_target_district", "missing_target_district_evidence"),
        ("token_usage", "token_usage_missing"),
        ("cache_usage", "cache_telemetry_missing"),
        ("manual_review", "manual_review_pending"),
    ]
    assert diag["safety"]["redacted_reply_turns"] == [1]
    assert diag["safety"]["invalid_tool_argument_calls"] == 0
    _assert_sanitized_blob(
        json.dumps(diag, ensure_ascii=False),
        forbidden_ids=(
            "call_skip_evt",
            "call_active_evt",
            "raw_excl_evt",
            "obs_excl_evt",
        ),
    )


def test_search_diagnostics_fallback_parity_and_normalization() -> None:
    diag = v2_dialogue_model_diagnostics.build_model_diagnostics(
        case="core-05",
        turns=[
            {
                "turn": 1,
                "reasoning": [
                    {
                        "arguments": [
                            {
                                "tool": "search_listings",
                                "args": {
                                    "scope": "platform",
                                    "providers": ["anjuke"],
                                    "exclude_ids": ["raw_excl_fb"],
                                },
                            }
                        ]
                    }
                ],
                "new_traces": [
                    {
                        "tool": "search_listings",
                        "scope": "workspace",
                        "status": "skipped",
                    },
                    {
                        "tool": "search_listings",
                        "scope": "platform",
                        "status": "mystery_status",
                        "criteria": {"city": "杭州"},
                        "source_statuses": [
                            "not_a_mapping",
                            {"provider": "anjuke", "status": "ok"},
                        ],
                    },
                    {
                        "tool": "search_listings",
                        "scope": "bogus_scope",
                        "status": "completed",
                    },
                ],
            }
        ],
        provider=None,
        report={"assessment": {"overall_status": "unassessed"}},
    )
    skipped, platform, unknown = diag["turns"][0]["search_diagnostics"]
    assert list(skipped) == list(_SEARCH_SKIPPED_KEYS)
    assert "partial_failures" not in skipped
    assert skipped["call_ref"] is None
    assert skipped["batch_ref"] is None
    assert skipped["request_index"] is None
    assert skipped["error_code"] is None
    assert skipped["candidate_analysis"]["empty_basis_status"] == "skipped"
    assert skipped["providers_verdict"] == _SKIPPED_VERDICT
    assert skipped["skip_district_priority_verdict"] == _SKIPPED_VERDICT

    assert list(platform) == list(_SEARCH_ACTIVE_KEYS)
    assert platform["status"] == "completed"
    assert platform["call_ref"] is None
    assert platform["batch_ref"] is None
    assert platform["request_index"] is None
    assert platform["error_code"] is None
    assert platform["partial_failures"] == []
    assert len(platform["candidate_analysis"]["exclude_ids_applied"]) == 1
    assert platform["providers_verdict"]["requested"] == ["anjuke"]
    assert platform["providers_verdict"]["source_statuses"] == [
        {"provider": "anjuke", "status": "ok"}
    ]

    assert unknown["scope"] == "unknown"
    assert unknown["providers_verdict"] == {
        "status": "not_applicable",
        "reason": "workspace_scope",
    }
    _assert_sanitized_blob(
        json.dumps(diag, ensure_ascii=False), forbidden_ids=("raw_excl_fb",)
    )


def test_search_diagnostics_fallback_ambiguous_reasoning_stays_unmapped() -> None:
    diag = v2_dialogue_model_diagnostics.build_model_diagnostics(
        case="core-05",
        turns=[
            {
                "turn": 1,
                "reasoning": [
                    {
                        "arguments": [
                            {
                                "tool": "search_listings",
                                "args": {"scope": "platform", "providers": ["anjuke"]},
                            },
                            {
                                "tool": "search_listings",
                                "args": {"scope": "platform", "providers": ["beike"]},
                            },
                        ]
                    }
                ],
                "new_traces": [
                    {
                        "tool": "search_listings",
                        "scope": "platform",
                        "status": "completed",
                        "criteria": {"city": "杭州"},
                    }
                ],
            }
        ],
        provider=None,
        report={"assessment": {"overall_status": "unassessed"}},
    )
    ambiguous = diag["turns"][0]["search_diagnostics"][0]
    assert ambiguous["providers_verdict"]["status"] == "missing_evidence"
    assert (
        ambiguous["district_diagnostics"]["target_alignment"]["status"]
        == "missing_evidence"
    )


def test_extract_turn_deviations_locks_multi_anomaly_order_and_shapes() -> None:
    """Lock ordering, fallbacks, split rules, dedup (incl. None), and key order."""
    devs = v2_dialogue_model_diagnostics._extract_turn_deviations(
        turn_no=2,
        turn_requests=[
            {
                "request_index": 0,
                "tool_calls": [
                    {
                        "tool": "search_listings",
                        "call_ref": "call_invalid",
                        "closed_set_valid": False,
                        "unknown_field_count": 1,
                        "type_errors": ["bad_type"],
                        "enum_errors": None,
                        "range_errors": ["bad_range"],
                    }
                ],
            }
        ],
        turn_events=[
            # Suppressed because call_search_a already emitted deviations.
            {
                "tool": "search_listings",
                "call_ref": "call_search_a",
                "batch_ref": "batch_1",
                "request_index": 1,
                "status": "failed",
                "error_code": "tool_error",
            },
            # Emitted because the skipped search diagnostic emitted no deviation.
            {
                "tool": "",
                "call_ref": "call_skipped",
                "batch_ref": "batch_1",
                "request_index": 1,
                "status": "error",
                "error_code": None,
            },
            # Emitted as source_failure; second event with same call_ref is deduped.
            {
                "tool": "search_listings",
                "call_ref": "call_src_ev",
                "batch_ref": "batch_2",
                "request_index": 3,
                "status": "failed",
                "error_code": "source_timeout",
            },
            {
                "tool": "search_listings",
                "call_ref": "call_src_ev",
                "batch_ref": "batch_2",
                "request_index": 3,
                "status": "error",
                "error_code": "tool_error",
            },
            # First call_ref=None failure emitted; second call_ref=None failure deduped.
            {
                "tool": "compare_listings",
                "call_ref": None,
                "batch_ref": "batch_3",
                "request_index": 4,
                "status": "failed",
                "error_code": "tool_error",
            },
            {
                "tool": "search_listings",
                "call_ref": None,
                "batch_ref": "batch_3",
                "request_index": 4,
                "status": "error",
                "error_code": "source_timeout",
            },
        ],
        search_diagnostics=[
            {
                "status": "skipped",
                "scope": "platform",
                "call_ref": "call_skipped",
                "error_code": "source_timeout",
                "providers_verdict": {
                    "status": "mismatched",
                    "mismatch_reasons": ["requested_providers_mismatch"],
                },
            },
            # Search A: invalid_provider_in_request does NOT suppress source_failure;
            # mutually exclusive branches prefer requested/invalid/dedup over elif.
            {
                "status": "completed",
                "scope": None,
                "request_index": 1,
                "call_ref": "call_search_a",
                "batch_ref": "batch_1",
                "error_code": "",
                "providers_verdict": {
                    "status": "mismatched",
                    "source_health_verdict": {"status": "mismatched"},
                    "source_statuses": None,
                    "mismatch_reasons": [
                        "invalid_provider_in_request",
                        "executed_providers_mismatch",
                    ],
                    "expected": ["anjuke"],
                    "requested": ["bad"],
                    "executed": ["beike"],
                },
                "skip_district_priority_verdict": {
                    "status": "mismatched",
                    "mismatch_reasons": [
                        "requested_flag_mismatch",
                        "executed_flag_mismatch",
                    ],
                    "expected": True,
                    "requested": False,
                    "executed": False,
                },
                "criteria_diagnostics": {
                    "status": "mismatched",
                    "attribution_hint": "model_parameter_error",
                    "mismatch_fields": ["max_monthly_rent_cny"],
                    "effective": {"max_monthly_rent_cny": 5000},
                },
                "district_diagnostics": {
                    "target_alignment": {
                        "status": "mismatched",
                        "attribution_hint": None,
                        "expected": "滨江区",
                        "requested": "滨江区",
                        "executed": "西湖区",
                    }
                },
                "candidate_analysis": {
                    "dedup_basis_status": "insufficient_dedup_evidence",
                    "empty_basis_status": "missing",
                    "excluded_count": 0,
                    "empty_reason": "all_excluded",
                },
            },
            # Search B: requested_providers_mismatch suppresses source_failure even with
            # health mismatch and source error_code.
            {
                "status": "completed",
                "scope": "platform",
                "request_index": 2,
                "call_ref": "call_search_b",
                "batch_ref": "batch_1",
                "error_code": "source_timeout",
                "providers_verdict": {
                    "status": "mismatched",
                    "source_health_verdict": {"status": "mismatched"},
                    "mismatch_reasons": ["requested_providers_mismatch"],
                    "expected": ["anjuke"],
                    "requested": ["beike"],
                    "executed": ["beike"],
                },
            },
            # Search C: source_failure via err_code alone + all elif/fallback branches.
            {
                "status": "failed",
                "scope": "platform",
                "request_index": 2,
                "call_ref": "call_search_c",
                "batch_ref": "batch_1",
                "error_code": "source_timeout",
                "providers_verdict": {
                    "status": "mismatched",
                    "source_health_verdict": {"status": "matched"},
                    "source_statuses": [{"provider": "anjuke", "status": "timeout"}],
                    "mismatch_reasons": ["executed_providers_mismatch"],
                    "expected": ["anjuke"],
                    "requested": [],
                    "executed": ["beike"],
                },
                "skip_district_priority_verdict": {
                    "status": "mismatched",
                    "mismatch_reasons": ["executed_flag_mismatch"],
                    "requested": True,
                    "executed": False,
                },
                "criteria_diagnostics": {
                    "status": "mismatched",
                    "attribution_hint": None,
                    "mismatch_fields": ["city"],
                    "effective": {"city": "上海"},
                },
                "candidate_analysis": {
                    "dedup_basis_status": "not_applicable",
                    "empty_basis_status": "missing",
                    "missing_fields": ["empty_reason"],
                },
            },
        ],
        comparison_diagnostics=[
            {
                "coverage_status": "source_mismatch",
                "expected_scope": "workspace",
                "scope": "platform",
                "request_index": 3,
                "call_ref": "call_cmp",
                "batch_ref": "batch_2",
            }
        ],
        skip_anomalies=[
            {"reason": None, "tool": "", "call_ref": "call_sa", "batch_ref": "batch_2"}
        ],
        approval_diag={"decision": "reject", "decision_card_ref": "card_ref_1"},
        db_diff={"status": "computed", "appointments_delta": 1},
    )

    assert [
        (d["category"], d["reason_code"], d["scope"], d["refs"].get("call_ref"))
        for d in devs
    ] == [
        (
            "model_parameter_error",
            "invalid_tool_arguments",
            "tool_call:search_listings",
            "call_invalid",
        ),
        (
            "source_failure",
            "source_status_not_ok",
            "search_listings:unknown",
            "call_search_a",
        ),
        (
            "model_parameter_error",
            "providers_mismatch",
            "search_listings:unknown",
            "call_search_a",
        ),
        (
            "model_parameter_error",
            "skip_district_priority_mismatch",
            "search_listings:unknown",
            "call_search_a",
        ),
        (
            "model_parameter_error",
            "requested_criteria_mismatch",
            "search_listings:unknown",
            "call_search_a",
        ),
        (
            "execution_deviation",
            "target_district_mismatch",
            "search_listings:unknown",
            "call_search_a",
        ),
        (
            "insufficient_evidence",
            "insufficient_dedup_evidence",
            "search_listings:unknown",
            "call_search_a",
        ),
        (
            "model_parameter_error",
            "providers_mismatch",
            "search_listings:platform",
            "call_search_b",
        ),
        (
            "source_failure",
            "source_timeout",
            "search_listings:platform",
            "call_search_c",
        ),
        (
            "execution_deviation",
            "executed_providers_mismatch",
            "search_listings:platform",
            "call_search_c",
        ),
        (
            "execution_deviation",
            "executed_flag_mismatch",
            "search_listings:platform",
            "call_search_c",
        ),
        (
            "execution_deviation",
            "effective_criteria_mismatch",
            "search_listings:platform",
            "call_search_c",
        ),
        (
            "insufficient_evidence",
            "empty_basis_missing",
            "search_listings:platform",
            "call_search_c",
        ),
        (
            "model_parameter_error",
            "comparison_source_mismatch",
            "compare_listings",
            "call_cmp",
        ),
        ("execution_deviation", "unexpected_skipped_tool", "tool", "call_sa"),
        ("execution_deviation", "tool_execution_failed", "tool", "call_skipped"),
        ("source_failure", "source_timeout", "search_listings", "call_src_ev"),
        ("execution_deviation", "tool_error", "compare_listings", None),
        ("execution_deviation", "rejected_write_persisted", "db", None),
    ]

    expected_keys = [
        "category",
        "reason_code",
        "error_turn",
        "scope",
        "expected",
        "actual",
        "refs",
    ]
    for d in devs:
        assert list(d.keys()) == expected_keys

    assert list(devs[0]["actual"].keys()) == [
        "unknown_field_count",
        "type_errors",
        "enum_errors",
        "range_errors",
    ]
    assert devs[0]["actual"]["enum_errors"] == []
    assert list(devs[0]["refs"].keys()) == ["turn", "request_index", "call_ref"]

    assert devs[1]["actual"] == {"source_statuses": [], "health_status": "mismatched"}
    assert list(devs[1]["actual"].keys()) == ["source_statuses", "health_status"]
    assert list(devs[1]["refs"].keys()) == [
        "turn",
        "request_index",
        "call_ref",
        "batch_ref",
    ]
    assert list(devs[2]["actual"].keys()) == ["requested", "executed"]
    assert list(devs[3]["actual"].keys()) == ["requested", "executed"]
    assert list(devs[5]["actual"].keys()) == ["requested", "executed"]
    assert list(devs[6]["actual"].keys()) == [
        "dedup_basis_status",
        "excluded_count",
        "empty_reason",
    ]
    assert devs[9]["expected"] == {"providers": ["anjuke"]}
    assert list(devs[14]["refs"].keys()) == ["turn", "call_ref", "batch_ref"]
    assert list(devs[15]["actual"].keys()) == ["status", "error_code"]
    assert devs[15]["actual"] == {"status": "error", "error_code": None}
    assert list(devs[18]["refs"].keys()) == ["turn", "card_ref"]
    assert devs[18]["refs"] == {"turn": 2, "card_ref": "card_ref_1"}


@pytest.mark.parametrize(
    ("approval_diag", "db_diff"),
    [
        ({"decision": None}, {"status": "computed", "budget_changed": True}),
        ({"decision": "reject"}, {"status": "initial", "budget_changed": True}),
        (
            {"decision": "reject"},
            {
                "status": "computed",
                "budget_changed": False,
                "added_listings": [],
                "removed_listings": [{"id_ref": "id_ref_1"}],
                "added_memories": [],
                "appointments_delta": None,
            },
        ),
    ],
)
def test_extract_turn_deviations_none_call_ref_dedup_and_rejected_write_boundaries(
    approval_diag: dict[str, Any], db_diff: dict[str, Any]
) -> None:
    devs = v2_dialogue_model_diagnostics._extract_turn_deviations(
        turn_no=1,
        turn_requests=[],
        turn_events=[
            {
                "tool": "search_listings",
                "call_ref": None,
                "batch_ref": "batch_1",
                "request_index": 0,
                "status": "failed",
                "error_code": "tool_error",
            }
        ],
        search_diagnostics=[],
        comparison_diagnostics=[],
        skip_anomalies=[
            {
                "reason": "unexpected_skipped_tool",
                "tool": "search_listings",
                "call_ref": None,
                "batch_ref": "batch_1",
            }
        ],
        approval_diag=approval_diag,
        db_diff=db_diff,
    )
    assert [(d["reason_code"], d["refs"].get("call_ref")) for d in devs] == [
        ("unexpected_skipped_tool", None)
    ]
