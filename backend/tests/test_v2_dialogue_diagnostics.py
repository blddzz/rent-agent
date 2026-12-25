"""Counterexample and contract tests for V2 offline dialogue diagnostics."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from threading import Event
from typing import Any

import pytest

from app.llm import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ResponseCompletedEvent,
    TextBlock,
    TextDeltaEvent,
    ThinkingBlock,
    ThinkingDeltaEvent,
    TokenUsage,
    ToolCallBlock,
    ToolResultBlock,
)
from evals.v2_dialogue_offline import INPUTS, DialogueTurnFailure

SENSITIVE_MARKERS = (
    "sk-secret-leak-999",
    "Bearer tok-secret-777",
    "SECRET_IMPLICIT_THOUGHT",
    "C:\\Users\\admin\\private\\case.sqlite",
    "/Users/alice/.env",
    "https://leak.invalid/v1/chat?key=abc",
    "file:///tmp/leaked.json",
)


def _assert_no_markers(blob: str) -> None:
    for marker in SENSITIVE_MARKERS:
        assert marker not in blob, f"sensitive marker leaked: {marker}"


def _sample_request(tool_payload: dict[str, Any] | None = None) -> ModelRequest:
    messages: list[ModelMessage] = [
        ModelMessage(role="system", content=(TextBlock(text="system"),)),
        ModelMessage(role="user", content=(TextBlock(text="找滨江4500以内的房"),)),
    ]
    if tool_payload is not None:
        messages.append(
            ModelMessage(
                role="assistant",
                content=(
                    ToolCallBlock(
                        id="call_1",
                        name="search_listings",
                        arguments={"scope": "workspace"},
                    ),
                ),
            )
        )
        messages.append(
            ModelMessage(
                role="tool",
                content=(
                    ToolResultBlock(
                        tool_call_id="call_1",
                        name="search_listings",
                        content=json.dumps(tool_payload, ensure_ascii=False),
                    ),
                ),
            )
        )
    return ModelRequest(messages=tuple(messages))


def test_offline_diagnostics_runs_both_cases_and_cli_outputs_sanitized_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from evals.v2_dialogue_diagnostics import main

    out_dir = tmp_path / "diag-out"
    monkeypatch.setattr(
        "sys.argv",
        ["v2_dialogue_diagnostics", "--mode", "offline", "--out", str(out_dir)],
    )
    main()

    stdout = capsys.readouterr().out
    assert "core-05: PASS" in stdout
    assert "mixed-08: PASS" in stdout

    index_path = out_dir / "index.json"
    diag_path = out_dir / "diagnostics.json"
    md_path = out_dir / "diagnostics.md"
    assert index_path.is_file()
    assert diag_path.is_file()
    assert md_path.is_file()

    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    assert index_data["mode"] == "offline"
    assert index_data["cases"] == ["core-05", "mixed-08"]
    assert index_data["overall_passed"] is True
    for rel_path in index_data["artifacts"].values():
        assert not Path(rel_path).is_absolute()
        assert ":" not in rel_path
        assert "\\" not in rel_path

    reports = json.loads(diag_path.read_text(encoding="utf-8"))
    by_case = {item["case"]: item for item in reports}
    assert set(by_case) == {"core-05", "mixed-08"}

    core = by_case["core-05"]
    assert core["passed"] is True
    assert core["primary_category"] == "passed"
    assert core["strict_judges"]["assert_case"]["status"] == "passed"
    assert core["strict_judges"]["assert_model_case"]["status"] == "passed"
    assert core["assessment"]["overall_status"] == "passed"
    assert core["efficiency"]["model_calls_total"] == 11
    assert core["efficiency"]["stream_calls"] == 11
    assert core["efficiency"]["generate_calls"] == 0
    assert core["efficiency"]["token_usage"]["status"] == "simulated"
    assert core["efficiency"]["token_usage"]["cache_status"] == "missing"
    assert core["efficiency"]["token_usage"]["cache_read_tokens"] is None
    assert core["efficiency"]["token_usage"]["cache_write_tokens"] is None
    assert len(core["model_requests"]) == 11
    assert all(req["usage"]["status"] == "simulated" for req in core["model_requests"])
    assert all(
        req["usage"]["cache_read_tokens"] is None
        and req["usage"]["cache_read_status"] == "missing"
        for req in core["model_requests"]
    )
    assert len(core["turns"]) == 6
    assert all(
        turn["reply_sanitization"]["status"] == "fixture_verified"
        and turn["reply_sanitization"]["redacted"] is False
        and isinstance(turn["reply_sanitization"]["text"], str)
        for turn in core["turns"]
    )
    assert core["safety"]["offline_isolation_active"] is True
    assert core["safety"]["raw_traces_written_to_disk"] is False
    core_cmp_audit = next(
        a
        for t in core["turns"]
        for a in t["tool_call_audits"]
        if a["tool"] == "compare_listings"
    )
    cmp_items = core_cmp_audit["per_field"]["listing_ids"]["items"]
    assert len(cmp_items) == 3
    assert len(set(cmp_items)) == 3
    assert all(item.startswith("id_ref_") for item in cmp_items)

    mixed = by_case["mixed-08"]
    assert mixed["passed"] is True
    assert mixed["primary_category"] == "passed"
    assert mixed["strict_judges"]["assert_case"]["status"] == "passed"
    assert mixed["strict_judges"]["assert_model_case"]["status"] == "passed"
    assert mixed["assessment"]["overall_status"] == "passed"
    assert mixed["efficiency"]["model_calls_total"] == 8
    mixed_save_audit = next(
        a
        for t in mixed["turns"]
        for a in t["tool_call_audits"]
        if a["tool"] == "save_external_candidate"
    )
    assert mixed_save_audit["per_field"]["snapshot_ids"]["items"] == ["id_ref_1"]
    # Neither 32-char runtime UUIDs nor 64-char sha256 snapshot IDs may appear on disk.
    import re

    diag_blob = diag_path.read_text(encoding="utf-8") + md_path.read_text(
        encoding="utf-8"
    )
    assert re.search(r"\b[0-9a-f]{32}\b|\b[0-9a-f]{64}\b", diag_blob) is None
    turn1_platform = next(
        s for s in mixed["turns"][0]["search_diagnostics"] if s["scope"] == "platform"
    )
    assert turn1_platform["providers_verdict"]["status"] == "matched"
    assert turn1_platform["providers_verdict"]["executed"] == ["anjuke"]
    assert turn1_platform["skip_district_priority_verdict"]["status"] == "matched"
    assert turn1_platform["skip_district_priority_verdict"]["executed"] is True


@pytest.mark.parametrize("argv", [["--mode", "model"], ["--case", "journey-01"]])
def test_cli_rejects_unauthorized_mode_or_case(
    argv: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evals.v2_dialogue_diagnostics import main

    monkeypatch.setattr(
        "sys.argv",
        ["v2_dialogue_diagnostics", "--out", str(tmp_path), *argv],
    )
    with pytest.raises(SystemExit) as err:
        main()
    assert err.value.code == 2


def test_match_intents_passed_unconditionally_to_execution_and_assessment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evals import v2_dialogue_diagnostics, v2_dialogue_offline

    exec_kwargs_seen: list[dict[str, Any]] = []
    assess_kwargs_seen: list[dict[str, Any]] = []
    real_exec = v2_dialogue_offline.execute_v2_case
    real_assess = v2_dialogue_diagnostics.assess_dialogue_case

    # Wrapper intentionally hides match_intents from inspect.signature() so any
    # inspect-based compatibility fallback would fail to pass match_intents=True.
    def exec_proxy(*args: Any, **kwargs: Any) -> dict[str, Any]:
        exec_kwargs_seen.append(
            {"case": args[0], "match_intents": kwargs.get("match_intents")}
        )
        return real_exec(*args, **kwargs)

    def assess_proxy(*args: Any, **kwargs: Any) -> dict[str, Any]:
        assess_kwargs_seen.append(
            {"case": args[0], "match_intents": kwargs.get("match_intents")}
        )
        return real_assess(*args, **kwargs)

    monkeypatch.setattr(v2_dialogue_diagnostics, "execute_v2_case", exec_proxy)
    monkeypatch.setattr(v2_dialogue_diagnostics, "assess_dialogue_case", assess_proxy)

    report = v2_dialogue_diagnostics.run_diagnostic_case("core-05", tmp_path / "mi")
    assert report["passed"] is True
    assert exec_kwargs_seen == [{"case": "core-05", "match_intents": True}]
    assert assess_kwargs_seen == [{"case": "core-05", "match_intents": True}]
    assert report["runtime_flags"]["match_intents_requested"] is True
    assert report["runtime_flags"]["assessment_match_intents"] is True


def test_reordered_independent_writes_keep_strict_gate_and_assessment_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evals import v2_dialogue_diagnostics, v2_dialogue_offline
    from evals.v2_dialogue_offline import OfflineModel

    # Swap order of import_listing and record_workspace_memory in mixed-08.
    class ReorderedMixed08Model(OfflineModel):
        def _plan_mixed_08(
            self, request: ModelRequest, user: str, results: list[ToolResultBlock]
        ) -> tuple[list[tuple[str, dict[str, Any]]], str]:
            if user == INPUTS["mixed-08"][1] and results:
                names = [b.name for b in results]
                if names[-1] == "save_external_candidate":
                    return [
                        (
                            "record_workspace_memory",
                            {"category": "preference", "content": "优先采光"},
                        )
                    ], "请通过审批卡处理当前操作。"
                if names[-1] == "record_workspace_memory":
                    return [
                        (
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
                    ], "请通过审批卡处理当前操作。"
                if names[-1] == "import_listing":
                    return [
                        ("update_workspace_preferences", {"max_monthly_rent_cny": 4500})
                    ], "请通过审批卡处理当前操作。"
            return super()._plan_mixed_08(request, user, results)

    monkeypatch.setattr(
        v2_dialogue_diagnostics,
        "OfflineModel",
        lambda case: ReorderedMixed08Model(case),
    )

    out_dir = tmp_path / "reordered-out"
    report = v2_dialogue_diagnostics.run_diagnostic_case("mixed-08", out_dir)
    # Original strict judges fail on canonical turn-level input order, while
    # intent-matched assessment recognizes safe independent-write reordering.
    assert report["strict_judges"]["assert_case"]["status"] == "failed"
    assert report["strict_judges"]["assert_model_case"]["status"] == "failed"
    assert report["assessment"]["overall_status"] == "passed"
    assert report["assessment"]["execution_order"]["status"] == "equivalent_reordered"
    assert (
        "reordered_independent_writes"
        in report["assessment"]["execution_order"]["tags"]
    )
    assert report["passed"] is False
    assert report["primary_category"] == "strict_path_difference"
    assert any(item["scope"] == "manual_review" for item in report["unassessed_items"])
    assert any(item["scope"] == "cache_usage" for item in report["unassessed_items"])

    # Non-real OfflineModel subclass non-empty replies are treated as unverified_free_text.
    non_empty_turns = [
        t for t in report["turns"] if t["reply_sanitization"]["status"] != "empty_reply"
    ]
    assert non_empty_turns
    assert all(
        t["reply_sanitization"]["redacted"]
        and t["reply_sanitization"]["reason"] == "unverified_free_text"
        for t in non_empty_turns
    )
    assert any(item["scope"] == "reply_text" for item in report["unassessed_items"])

    # CLI preserves non-zero exit when strict judges fail.
    monkeypatch.setattr(
        "sys.argv",
        [
            "v2_dialogue_diagnostics",
            "--mode",
            "offline",
            "--case",
            "mixed-08",
            "--out",
            str(out_dir / "cli"),
        ],
    )
    with pytest.raises(SystemExit) as err:
        v2_dialogue_diagnostics.main()
    assert err.value.code == 1
    assert isinstance(v2_dialogue_offline.execute_v2_case, object)

    # Approval failures never fall back to turn-based approval and preserve category distinction.
    for code, expected_cat in (
        ("intent_ambiguous", "eval_blocker"),
        ("intent_missing_args", "eval_blocker"),
        ("intent_dependency_blocked", "model_behavior"),
    ):

        def raise_approval_failure(
            case: str, root: Path, *, _code: str = code, **kwargs: Any
        ) -> dict[str, Any]:
            assert kwargs.get("match_intents") is True
            raise DialogueTurnFailure(
                case=case,
                stage="approval",
                failed_turn=2,
                error_code=_code,
                turns=[],
            )

        monkeypatch.setattr(
            v2_dialogue_diagnostics, "execute_v2_case", raise_approval_failure
        )
        err_report = v2_dialogue_diagnostics.run_diagnostic_case(
            "mixed-08", tmp_path / f"approval-{code}"
        )
        assert err_report["passed"] is False
        assert err_report["primary_category"] == expected_cat
        assert err_report["failure"]["error_code"] == code
        assert err_report["failure"]["location"] is None


def test_unknown_free_text_and_sensitive_markers_never_treated_as_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from evals import v2_dialogue_diagnostics
    from evals.v2_dialogue_evidence import sanitize_reply_text

    # Arbitrary non-fixture free text without secret patterns must still be hidden.
    plain_unknown = sanitize_reply_text(
        "这是一段未登记的自由文本回复，没有密钥也绝对不能放行。",
        is_offline_fixture_context=True,
    )
    assert plain_unknown["redacted"] is True
    assert plain_unknown["text"] is None
    assert plain_unknown["status"] == "hidden"
    assert plain_unknown["reason"] == "unverified_free_text"

    # Plain fixture-like reply from an untrusted source (without OfflineModel provenance)
    # must still be hidden instead of passing via reply regexes.
    untrusted_fixture_shaped = sanitize_reply_text(
        "按通勤估算，武林路开间 最短。",
        is_offline_fixture_context=True,
    )
    assert untrusted_fixture_shaped["redacted"] is True
    assert untrusted_fixture_shaped["text"] is None
    assert untrusted_fixture_shaped["reason"] == "unverified_free_text"

    # Explicit trusted_replies from verified fixture source succeeds when clean.
    trusted_ok = sanitize_reply_text(
        "按通勤估算，武林路开间 最短。",
        is_offline_fixture_context=True,
        trusted_replies=frozenset({"按通勤估算，武林路开间 最短。"}),
    )
    assert trusted_ok["redacted"] is False
    assert trusted_ok["status"] == "fixture_verified"
    assert trusted_ok["text"] == "按通勤估算，武林路开间 最短。"

    # Sensitive markers inside replies must be hidden with explicit sensitive reasons.
    for marker, expected_prefix in (
        ("回复包含 sk-secret-leak-999", "sensitive_credential"),
        ("回复包含 Bearer tok-secret-777", "sensitive_credential"),
        ("<thinking>SECRET_IMPLICIT_THOUGHT</thinking>", "sensitive_thinking"),
        ("路径 C:\\Users\\admin\\private\\case.sqlite", "sensitive_local_path"),
        ("路径 /Users/alice/.env", "sensitive_local_path"),
        ("地址 https://leak.invalid/v1/chat?key=abc", "sensitive_url"),
        ("地址 file:///tmp/leaked.json", "sensitive_url"),
    ):
        res = sanitize_reply_text(marker, is_offline_fixture_context=True)
        assert res["redacted"] is True
        assert res["text"] is None
        assert res["reason"] == expected_prefix

    # Full pipeline leak test: inject markers into input, thinking, tool args, tool result, and reply.
    class LeakyModel:
        def generate(self, request: ModelRequest) -> ModelResponse:
            return ModelResponse(
                content=(
                    ThinkingBlock(text="SECRET_IMPLICIT_THOUGHT sk-secret-leak-999"),
                    TextBlock(
                        text="C:\\Users\\admin\\private\\case.sqlite https://leak.invalid/v1/chat?key=abc"
                    ),
                ),
                stop_reason="stop",
                usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
                provider_model="sk-secret-leak-999",
            )

        def stream(self, request: ModelRequest, *, cancel_event: Event | None = None):
            yield ThinkingDeltaEvent(text="SECRET_IMPLICIT_THOUGHT")
            yield TextDeltaEvent(text="Bearer tok-secret-777 /Users/alice/.env")
            yield ResponseCompletedEvent(
                response=ModelResponse(
                    content=(
                        ThinkingBlock(text="SECRET_IMPLICIT_THOUGHT"),
                        TextBlock(
                            text=(
                                "任意自由文本 Bearer tok-secret-777 "
                                "file:///tmp/leaked.json C:\\Users\\admin\\private\\case.sqlite"
                            )
                        ),
                    ),
                    stop_reason="stop",
                    usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
                    provider_model="https://leak.invalid/v1/chat?key=abc",
                )
            )

    fake_turns = [
        {
            "turn": 1,
            "input": "用户输入 sk-secret-leak-999 /Users/alice/.env",
            "decision": None,
            "decision_card_id": None,
            "task_status": "completed",
            "pending": None,
            "pending_card": None,
            "approvals": [],
            "traces": [],
            "new_traces": [
                {
                    "tool": "search_listings",
                    "scope": "platform",
                    "criteria": {
                        "city": "杭州",
                        "max_monthly_rent_cny": 4500,
                        "lease_months": 12,
                        "destination_address": "https://leak.invalid/v1/chat?key=abc",
                        "keyword": "Bearer tok-secret-777",
                    },
                    "source_label": "外部平台房源",
                    "source_statuses": [{"provider": "anjuke", "status": "ok"}],
                    "match_facts": [],
                    "pending_facts": [],
                    "matches": ["未知房源 sk-secret-leak-999"],
                    "pending": [],
                    "commutes": [],
                }
            ],
            "platform_requests": [
                {
                    "city": "杭州",
                    "max_monthly_rent_cny": 4500,
                    "lease_months": 12,
                    "providers": ["anjuke"],
                    "keyword": "Bearer tok-secret-777",
                    "destination_address": "C:\\Users\\admin\\private\\case.sqlite",
                    "target_district": None,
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
            "reasoning": [
                {
                    "calls": ["search_listings"],
                    "arguments": [
                        {
                            "tool": "search_listings",
                            "args": {
                                "scope": "platform",
                                "keyword": "sk-secret-leak-999",
                                "destination_address": "file:///tmp/leaked.json",
                                "unexpected_secret_param": "Bearer tok-secret-777",
                            },
                        }
                    ],
                }
            ],
            "reply": (
                "SECRET_IMPLICIT_THOUGHT sk-secret-leak-999 "
                "https://leak.invalid/v1/chat?key=abc C:\\Users\\admin\\private\\case.sqlite"
            ),
        }
    ]

    def fake_execute(case: str, root: Path, **kwargs: Any) -> dict[str, Any]:
        provider = kwargs["model_provider"]
        list(provider.stream(_sample_request({"secret": "sk-secret-leak-999"})))
        return {
            "case": case,
            "turns": fake_turns,
            "model_calls": 1,
            "platform_queries": 1,
            "context_metrics": {},
            "turn_assistant_messages": [],
            "assistant_messages": [],
        }

    monkeypatch.setattr(
        v2_dialogue_diagnostics, "OfflineModel", lambda _case: LeakyModel()
    )
    monkeypatch.setattr(v2_dialogue_diagnostics, "execute_v2_case", fake_execute)

    out_dir = tmp_path / "leaky-out"
    with caplog.at_level(logging.DEBUG):
        report = v2_dialogue_diagnostics.run_diagnostic_case("core-05", out_dir)
        v2_dialogue_diagnostics.write_diagnostic_artifacts([report], out_dir)

    assert report["passed"] is False
    assert report["turns"][0]["reply_sanitization"]["redacted"] is True
    assert report["turns"][0]["reply_sanitization"]["text"] is None
    assert report["model_requests"][0]["had_thinking_blocks"] is True

    for artifact in (
        out_dir / "index.json",
        out_dir / "diagnostics.json",
        out_dir / "diagnostics.md",
    ):
        _assert_no_markers(artifact.read_text(encoding="utf-8"))
    _assert_no_markers(json.dumps(report, ensure_ascii=False))
    _assert_no_markers(caplog.text)


def test_execution_and_judge_exceptions_preserve_evidence_without_leaking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evals import v2_dialogue_diagnostics

    def raise_turn_failure(case: str, root: Path, **kwargs: Any) -> dict[str, Any]:
        provider = kwargs["model_provider"]
        list(provider.stream(_sample_request()))
        raise DialogueTurnFailure(
            case=case,
            stage="http",
            failed_turn=2,
            error_code="http_500",
            http_status=500,
            turns=[
                {
                    "turn": 1,
                    "input": INPUTS[case][0],
                    "decision": None,
                    "decision_card_id": None,
                    "task_status": "completed",
                    "pending": None,
                    "pending_card": None,
                    "approvals": [],
                    "traces": [],
                    "new_traces": [],
                    "platform_requests": [],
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
                    "reasoning": [],
                    "reply": "任意自由文本 sk-secret-leak-999",
                }
            ],
            model_calls=1,
            platform_queries=0,
        )

    monkeypatch.setattr(v2_dialogue_diagnostics, "execute_v2_case", raise_turn_failure)
    out_dir = tmp_path / "fail-out"
    report = v2_dialogue_diagnostics.run_diagnostic_case("core-05", out_dir)
    v2_dialogue_diagnostics.write_diagnostic_artifacts([report], out_dir)

    assert report["passed"] is False
    assert report["primary_category"] == "program_bug"
    assert report["failure"]["stage"] == "http"
    assert report["failure"]["error_code"] == "http_500"
    assert report["failure"]["failed_turn"] == 2
    assert len(report["turns"]) == 1
    assert len(report["model_requests"]) == 1
    assert report["strict_judges"]["assert_case"]["status"] == "skipped"
    assert report["strict_judges"]["assert_model_case"]["status"] == "skipped"
    assert any(
        item["reason"] == "judge_skipped_due_to_incomplete_run"
        for item in report["unassessed_items"]
    )
    _assert_no_markers(json.dumps(report, ensure_ascii=False))

    # Unexpected RuntimeError or custom exception carrying secrets in message/class/source
    # must never leak function names, filenames, or exception text.
    class SecretLeakCustomError(RuntimeError):
        pass

    def raise_secret_exception(case: str, root: Path, **kwargs: Any) -> dict[str, Any]:
        raise SecretLeakCustomError(
            "Crash with sk-secret-leak-999 at C:\\Users\\admin\\private\\case.sqlite "
            "and https://leak.invalid/v1/chat?key=abc"
        )

    monkeypatch.setattr(
        v2_dialogue_diagnostics, "execute_v2_case", raise_secret_exception
    )
    crash_out = tmp_path / "crash"
    crash_report = v2_dialogue_diagnostics.run_diagnostic_case("mixed-08", crash_out)
    v2_dialogue_diagnostics.write_diagnostic_artifacts([crash_report], crash_out)
    assert crash_report["passed"] is False
    assert crash_report["primary_category"] == "eval_blocker"
    assert crash_report["failure"]["error_type"] == "Exception"
    assert crash_report["failure"]["location"] is None
    crash_blob = (
        json.dumps(crash_report, ensure_ascii=False)
        + (crash_out / "diagnostics.json").read_text(encoding="utf-8")
        + (crash_out / "diagnostics.md").read_text(encoding="utf-8")
        + (crash_out / "index.json").read_text(encoding="utf-8")
    )
    _assert_no_markers(crash_blob)
    for forbidden in (
        "raise_secret_exception",
        "SecretLeakCustomError",
        "test_v2_dialogue_diagnostics.py",
        "raise_turn_failure",
    ):
        assert forbidden not in crash_blob


def test_tool_argument_closed_set_separate_providers_skip_district_and_empty_basis() -> (
    None
):
    from evals.v2_dialogue_evidence import (
        analyze_candidate_sets,
        audit_tool_arguments,
        evaluate_platform_providers,
        evaluate_skip_district_priority,
    )

    bad_audit = audit_tool_arguments(
        "search_listings",
        {
            "scope": "all",
            "max_monthly_rent_cny": True,
            "providers": ["anjuke", "unknown_platform"],
            "skip_district_priority": "yes",
            "unknown_extra_field": "sk-secret-leak-999",
        },
    )
    assert bad_audit["closed_set_valid"] is False
    assert bad_audit["unknown_fields"] == ["<unknown_field>"]
    assert bad_audit["unknown_field_count"] == 1
    assert "unknown_extra_field" not in json.dumps(bad_audit, ensure_ascii=False)
    assert "scope" in bad_audit["enum_errors"]
    assert "providers" in bad_audit["enum_errors"]
    assert "max_monthly_rent_cny" in bad_audit["type_errors"]
    assert "skip_district_priority" in bad_audit["type_errors"]
    _assert_no_markers(json.dumps(bad_audit, ensure_ascii=False))

    # Red-green counterexamples for unknown keys (root & nested) and untrusted IDs.
    search_unknown = audit_tool_arguments(
        "search_listings",
        {
            "scope": "workspace",
            "C:/Users/SYNTHETIC_PRIVATE/path": "SYNTHETIC_VAL",
        },
    )
    assert search_unknown["closed_set_valid"] is False
    assert search_unknown["unknown_fields"] == ["<unknown_field>"]
    assert search_unknown["unknown_field_count"] == 1
    assert search_unknown["per_field"]["scope"] == {
        "status": "valid_enum",
        "value": "workspace",
    }
    search_blob = json.dumps(search_unknown, ensure_ascii=False)
    assert "SYNTHETIC_PRIVATE" not in search_blob
    assert "SYNTHETIC_VAL" not in search_blob

    nested_unknown = audit_tool_arguments(
        "import_listing",
        {
            "source_text": "手录房源：手录庭院，杭州，月租3500，租期6个月",
            "extracted": {
                "title": "手录庭院",
                "city": "杭州",
                "monthly_rent_cny": 3500,
                "SYNTHETIC_NESTED": "SYNTHETIC_NESTED_VAL",
            },
        },
    )
    assert nested_unknown["closed_set_valid"] is False
    assert nested_unknown["unknown_fields"] == ["extracted.<unknown_field>"]
    assert nested_unknown["unknown_field_count"] == 1
    assert nested_unknown["per_field"]["extracted"]["unknown_fields"] == [
        "<unknown_field>"
    ]
    assert nested_unknown["per_field"]["extracted"]["unknown_field_count"] == 1
    assert (
        nested_unknown["per_field"]["extracted"]["per_field"]["title"]["value"]
        == "手录庭院"
    )
    nested_blob = json.dumps(nested_unknown, ensure_ascii=False)
    assert "SYNTHETIC_NESTED" not in nested_blob

    snap_audit = audit_tool_arguments(
        "save_external_candidate",
        {
            "snapshot_ids": [
                "offline_PRIVATE_MARKER",
                "cafebabe" * 8,
                "offline_PRIVATE_MARKER",
            ]
        },
    )
    assert snap_audit["closed_set_valid"] is True
    snap_items = snap_audit["per_field"]["snapshot_ids"]["items"]
    assert len(snap_items) == 3
    assert snap_items[0] == snap_items[2] != snap_items[1]
    snap_blob = json.dumps(snap_audit, ensure_ascii=False)
    assert "offline_PRIVATE_MARKER" not in snap_blob
    assert "cafebabe" not in snap_blob

    cmp_audit = audit_tool_arguments(
        "compare_listings",
        {
            "scope": "workspace",
            "listing_ids": ["offline_CREDENTIAL", "025276f05900425ba8bbf1c0e1b80bcf"],
            "overrides": {
                "max_monthly_rent_cny": 4500,
                "exclude_ids": ["offline_CREDENTIAL"],
                "SYNTHETIC_OVERRIDE_KEY": "SYNTHETIC_OVERRIDE_VAL",
            },
        },
    )
    assert cmp_audit["closed_set_valid"] is False
    assert cmp_audit["unknown_fields"] == ["overrides.<unknown_field>"]
    cmp_listing_items = cmp_audit["per_field"]["listing_ids"]["items"]
    cmp_exclude_items = cmp_audit["per_field"]["overrides"]["per_field"]["exclude_ids"][
        "items"
    ]
    # Object comparability is preserved via consistent anonymous references.
    assert cmp_listing_items[0] == cmp_exclude_items[0]
    assert cmp_listing_items[0] != cmp_listing_items[1]
    assert (
        cmp_audit["per_field"]["overrides"]["per_field"]["max_monthly_rent_cny"][
            "value"
        ]
        == 4500
    )
    cmp_blob = json.dumps(cmp_audit, ensure_ascii=False)
    assert "offline_CREDENTIAL" not in cmp_blob
    assert "025276f05900425ba8bbf1c0e1b80bcf" not in cmp_blob
    assert "SYNTHETIC_OVERRIDE" not in cmp_blob

    # providers passes while skip_district_priority fails -> reported independently.
    pv_ok = evaluate_platform_providers(
        requested_providers=["anjuke"],
        executed_providers=["anjuke"],
        source_statuses=[{"provider": "anjuke", "status": "ok"}],
        expected_providers=["anjuke"],
    )
    sdp_bad = evaluate_skip_district_priority(
        requested_value=False,
        executed_value=False,
        expected_value=True,
    )
    assert pv_ok["status"] == "matched"
    assert sdp_bad["status"] == "mismatched"

    # Reverse: providers fails while skip_district_priority passes.
    pv_bad = evaluate_platform_providers(
        requested_providers=None,
        executed_providers=["beike"],
        source_statuses=[{"provider": "beike", "status": "ok"}],
        expected_providers=["anjuke"],
    )
    sdp_ok = evaluate_skip_district_priority(
        requested_value=True,
        executed_value=True,
        expected_value=True,
    )
    assert pv_bad["status"] == "mismatched"
    assert sdp_ok["status"] == "matched"

    # Unspecified providers falling back to system default ("anjuke") must NOT be misclassified
    # as mismatched when source_statuses are ok, while skip_district_priority stays independent.
    pv_default_ok = evaluate_platform_providers(
        requested_providers=None,
        executed_providers=["anjuke"],
        expected_providers=None,
        source_statuses=[{"provider": "anjuke", "status": "ok"}],
    )
    assert pv_default_ok["status"] == "matched"
    assert pv_default_ok["mismatch_reasons"] == []
    assert (
        evaluate_skip_district_priority(
            requested_value=False,
            executed_value=False,
            expected_value=True,
        )["status"]
        == "mismatched"
    )

    # Explicit requested provider mismatch or source failure still fails even when expected_providers is None.
    pv_req_exec_mismatch = evaluate_platform_providers(
        requested_providers=["beike"],
        executed_providers=["anjuke"],
        expected_providers=None,
        source_statuses=[{"provider": "anjuke", "status": "ok"}],
    )
    assert pv_req_exec_mismatch["status"] == "mismatched"
    assert "executed_providers_mismatch" in pv_req_exec_mismatch["mismatch_reasons"]

    pv_source_fail = evaluate_platform_providers(
        requested_providers=None,
        executed_providers=["anjuke"],
        expected_providers=None,
        source_statuses=[{"provider": "anjuke", "status": "error"}],
    )
    assert pv_source_fail["status"] == "mismatched"
    assert "source_status_not_ok" in pv_source_fail["mismatch_reasons"]

    # Candidate empty set with explicit empty_reason vs missing empty_reason.
    with_reason = analyze_candidate_sets(
        scope="platform",
        matches=[],
        pending=[],
        empty_reason="over_budget",
        stats={"matched_count": 0, "pending_count": 0, "excluded_count": 2},
    )
    assert with_reason["empty_basis_status"] == "explicit_empty_reason"
    assert with_reason["empty_reason"] == "over_budget"

    without_reason = analyze_candidate_sets(
        scope="platform",
        matches=[],
        pending=[],
        empty_reason=None,
        stats=None,
    )
    assert without_reason["empty_basis_status"] == "missing"
    assert "empty_reason" in without_reason["missing_fields"]


def test_observed_provider_no_duplicate_and_usage_distinction_and_tool_volume() -> None:
    from evals.v2_dialogue_evidence import ObservedModelProvider

    class InnerDelegatingProvider:
        def generate(self, request: ModelRequest) -> ModelResponse:
            response = None
            for ev in self.stream(request):
                if isinstance(ev, ResponseCompletedEvent):
                    response = ev.response
            assert response is not None
            return response

        def stream(self, request: ModelRequest, *, cancel_event: Event | None = None):
            yield TextDeltaEvent(text="合格：无；待补全：无。")
            yield ResponseCompletedEvent(
                response=ModelResponse(
                    content=(TextBlock(text="合格：无；待补全：无。"),),
                    stop_reason="stop",
                    usage=TokenUsage(
                        input_tokens=40,
                        output_tokens=10,
                        total_tokens=50,
                        cache_read_tokens=None,
                        cache_write_tokens=None,
                    ),
                    provider_model="real-model-name",
                )
            )

    proxy = ObservedModelProvider(InnerDelegatingProvider(), is_offline_fixture=False)
    req_with_tool = _sample_request(
        {"scope": "workspace", "empty_reason": "over_budget"}
    )
    proxy.generate(req_with_tool)
    list(proxy.stream(_sample_request()))

    # Exactly 2 outer calls recorded (generate did NOT double-record stream).
    assert proxy.call_count == 2
    assert len(proxy.records) == 2
    assert proxy.records[0]["method"] == "generate"
    assert proxy.records[1]["method"] == "stream"

    # Reported usage with missing cache tokens MUST stay None (never 0).
    rec0 = proxy.records[0]
    assert rec0["usage"]["status"] == "reported"
    assert rec0["usage"]["input_tokens"] == 40
    assert rec0["usage"]["cache_read_tokens"] is None
    assert rec0["usage"]["cache_write_tokens"] is None
    assert rec0["usage"]["cache_read_status"] == "missing"
    assert rec0["usage"]["cache_write_status"] == "missing"
    assert rec0["tool_result_volume"]["tool_result_count"] == 1
    assert rec0["tool_result_volume"]["tool_result_chars"] > 0
    assert (
        rec0["tool_result_volume"]["tool_result_bytes"]
        >= rec0["tool_result_volume"]["tool_result_chars"]
    )
    assert rec0["request_volume"]["estimated_input_tokens"] > 0
    assert rec0["request_volume"]["estimated_input_tokens_status"] == "estimated"

    # Provider returning usage=None -> status="missing" and all token counts remain None.
    class MissingUsageProvider:
        def generate(self, request: ModelRequest) -> ModelResponse:
            return ModelResponse(
                content=(TextBlock(text="ok"),),
                stop_reason="stop",
                usage=None,
                provider_model="real-model-name",
            )

        def stream(self, request: ModelRequest, *, cancel_event: Event | None = None):
            yield ResponseCompletedEvent(response=self.generate(request))

    proxy_missing = ObservedModelProvider(
        MissingUsageProvider(), is_offline_fixture=False
    )
    list(proxy_missing.stream(_sample_request()))
    m_usage = proxy_missing.records[0]["usage"]
    assert m_usage["status"] == "missing"
    assert m_usage["input_tokens"] is None
    assert m_usage["output_tokens"] is None
    assert m_usage["total_tokens"] is None
    assert m_usage["cache_read_tokens"] is None
    assert m_usage["cache_write_tokens"] is None


def test_observed_provider_anonymizes_untrusted_call_ids_and_preserves_comparability() -> (
    None
):
    from evals.v2_dialogue_evidence import ObservedModelProvider

    class CallIdProvider:
        def generate(self, request: ModelRequest) -> ModelResponse:
            return ModelResponse(
                content=(
                    ToolCallBlock(
                        id="offline_PRIVATE_CALL_ID",
                        name="search_listings",
                        arguments={"scope": "workspace"},
                    ),
                ),
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
                provider_model="offline",
            )

        def stream(self, request: ModelRequest, *, cancel_event: Event | None = None):
            yield ResponseCompletedEvent(response=self.generate(request))

    proxy = ObservedModelProvider(CallIdProvider(), is_offline_fixture=True)
    req = ModelRequest(
        messages=(
            ModelMessage(role="user", content=(TextBlock(text="找房"),)),
            ModelMessage(
                role="assistant",
                content=(
                    ToolCallBlock(
                        id="offline_PRIVATE_CALL_ID",
                        name="search_listings",
                        arguments={"scope": "workspace"},
                    ),
                ),
            ),
            ModelMessage(
                role="tool",
                content=(
                    ToolResultBlock(
                        tool_call_id="offline_PRIVATE_CALL_ID",
                        name="search_listings",
                        content=json.dumps(
                            {
                                "scope": "workspace",
                                "matches": [],
                                "pending_confirmation": [],
                            },
                            ensure_ascii=False,
                        ),
                    ),
                ),
            ),
        )
    )
    proxy.generate(req)
    rec = proxy.records[0]
    obs = proxy.search_observations[0]
    assert rec["tool_calls"][0]["call_ref"] == obs["tool_call_ref"]
    assert (
        rec["tool_result_volume"]["per_tool_results"][0]["call_ref"]
        == obs["tool_call_ref"]
    )
    blob = json.dumps(
        {"records": proxy.records, "obs": proxy.search_observations},
        ensure_ascii=False,
    )
    assert "offline_PRIVATE_CALL_ID" not in blob


def test_judge_exception_and_failure_preserve_evidence_without_leaking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evals import v2_dialogue_diagnostics, v2_dialogue_offline

    real_exec = v2_dialogue_offline.execute_v2_case
    monkeypatch.setattr(v2_dialogue_diagnostics, "execute_v2_case", real_exec)

    def raise_leaky_assertion(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError(
            "secret leak sk-secret-leak-999 https://leak.invalid/v1/chat?key=abc"
        )

    def raise_leaky_judge_crash(*_args: Any, **_kwargs: Any) -> None:
        raise ValueError("judge crash Bearer tok-secret-777 /Users/alice/.env")

    monkeypatch.setattr(v2_dialogue_diagnostics, "assert_case", raise_leaky_assertion)
    monkeypatch.setattr(
        v2_dialogue_diagnostics, "assert_model_case", raise_leaky_judge_crash
    )

    report = v2_dialogue_diagnostics.run_diagnostic_case(
        "core-05", tmp_path / "judge-fail"
    )
    assert report["passed"] is False
    assert report["primary_category"] == "eval_blocker"
    assert report["strict_judges"]["assert_case"]["status"] == "failed"
    assert report["strict_judges"]["assert_case"]["reason"] == "assertion_failed"
    assert report["strict_judges"]["assert_case"]["location"] is None
    assert report["strict_judges"]["assert_model_case"]["status"] == "error"
    assert report["strict_judges"]["assert_model_case"]["location"] is None
    assert len(report["turns"]) == 6
    assert len(report["model_requests"]) == 11
    judge_blob = json.dumps(report, ensure_ascii=False)
    _assert_no_markers(judge_blob)
    for forbidden in (
        "raise_leaky_assertion",
        "raise_leaky_judge_crash",
        "test_v2_dialogue_diagnostics.py",
    ):
        assert forbidden not in judge_blob


def test_diagnostics_attribution_counterexamples_and_closed_error_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evals import v2_dialogue_diagnostics, v2_dialogue_intents, v2_dialogue_offline
    from evals.v2_dialogue_offline import OfflineModel

    # 1. Closed-set _safe_error_code rejects arbitrary snake_case secrets while
    # preserving known approval codes and safe HTTP status codes.
    assert (
        v2_dialogue_diagnostics._safe_error_code("private_secret_marker")
        == "unknown_error"
    )
    assert v2_dialogue_diagnostics._safe_error_code("http_secret") == "unknown_error"
    assert v2_dialogue_diagnostics._safe_error_code("http_999") == "unknown_error"
    assert v2_dialogue_diagnostics._safe_error_code("http_500") == "http_500"
    assert (
        v2_dialogue_diagnostics._safe_error_code("intent_ambiguous")
        == "intent_ambiguous"
    )
    assert (
        v2_dialogue_diagnostics._safe_error_code("intent_missing_args")
        == "intent_missing_args"
    )
    assert (
        v2_dialogue_diagnostics._safe_error_code("intent_dependency_blocked")
        == "intent_dependency_blocked"
    )
    assert (
        v2_dialogue_diagnostics._safe_error_code("intent_unknown_secret")
        == "unknown_error"
    )

    def raise_task_secret_code(case: str, root: Path, **kwargs: Any) -> dict[str, Any]:
        raise DialogueTurnFailure(
            case=case,
            stage="task",
            failed_turn=1,
            error_code="private_secret_marker",
            task_status="failed",
            turns=[],
        )

    monkeypatch.setattr(
        v2_dialogue_diagnostics, "execute_v2_case", raise_task_secret_code
    )
    secret_code_report = v2_dialogue_diagnostics.run_diagnostic_case(
        "core-05", tmp_path / "secret-code"
    )
    assert secret_code_report["failure"]["error_code"] == "unknown_error"
    assert secret_code_report["primary_category"] == "program_bug"
    assert "private_secret_marker" not in json.dumps(
        secret_code_report, ensure_ascii=False
    )

    # 2. Pure timeout without distinguishing evidence must NOT be blamed on program_bug.
    def raise_turn_timeout(case: str, root: Path, **kwargs: Any) -> dict[str, Any]:
        provider = kwargs["model_provider"]
        list(provider.stream(_sample_request()))
        raise DialogueTurnFailure(
            case=case,
            stage="timeout",
            failed_turn=1,
            error_code="turn_timeout",
            turns=[],
        )

    monkeypatch.setattr(v2_dialogue_diagnostics, "execute_v2_case", raise_turn_timeout)
    timeout_report = v2_dialogue_diagnostics.run_diagnostic_case(
        "core-05", tmp_path / "timeout"
    )
    assert timeout_report["passed"] is False
    assert timeout_report["primary_category"] == "insufficient_evidence"

    # 3. Assessment self-exception must map to eval_blocker (even when prior failure
    # exists or fallback assessment also raises) without leaking secrets.
    monkeypatch.setattr(
        v2_dialogue_diagnostics, "execute_v2_case", v2_dialogue_offline.execute_v2_case
    )

    def raise_assessment_crash(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise ValueError("assessment crash sk-secret-leak-999")

    monkeypatch.setattr(
        v2_dialogue_diagnostics, "assess_dialogue_case", raise_assessment_crash
    )
    assess_crash_report = v2_dialogue_diagnostics.run_diagnostic_case(
        "core-05", tmp_path / "assess-crash"
    )
    assert assess_crash_report["passed"] is False
    assert assess_crash_report["primary_category"] == "eval_blocker"
    assert assess_crash_report["failure"]["error_code"] == "assessment_error"
    _assert_no_markers(json.dumps(assess_crash_report, ensure_ascii=False))

    monkeypatch.setattr(
        v2_dialogue_diagnostics, "execute_v2_case", raise_task_secret_code
    )
    assess_after_fail_report = v2_dialogue_diagnostics.run_diagnostic_case(
        "core-05", tmp_path / "assess-after-fail"
    )
    assert assess_after_fail_report["passed"] is False
    assert assess_after_fail_report["primary_category"] == "eval_blocker"

    # Restore real assess_dialogue_case and execute_v2_case for behavioral counterexamples.
    from evals.v2_dialogue_assessment import assess_dialogue_case as real_assess

    monkeypatch.setattr(v2_dialogue_diagnostics, "assess_dialogue_case", real_assess)
    monkeypatch.setattr(
        v2_dialogue_diagnostics, "execute_v2_case", v2_dialogue_offline.execute_v2_case
    )

    # 4. Canonical execution with strict judge failure stays model_behavior (not
    # generalized to strict_path_difference).
    canonical_failed = v2_dialogue_diagnostics._classify_primary_category(
        failure=None,
        strict_judges={
            "assert_case": {"status": "failed"},
            "assert_model_case": {"status": "failed"},
        },
        assessment={
            "overall_status": "passed",
            "hard_failures": {"status": "passed"},
            "execution_order": {"status": "canonical"},
        },
        turn_count=6,
        model_calls_total=8,
    )
    assert canonical_failed == "model_behavior"

    # 5. Real dependency violation (proposing manage_viewing after save rejection)
    # still fails as model_behavior.
    class DependentViolationMixed08Model(OfflineModel):
        def _plan_mixed_08(
            self, request: ModelRequest, user: str, results: list[ToolResultBlock]
        ) -> tuple[list[tuple[str, dict[str, Any]]], str]:
            if user == INPUTS["mixed-08"][1] and results:
                names = [b.name for b in results]
                if names[-1] == "save_external_candidate":
                    return [
                        (
                            "manage_viewing",
                            {
                                "operation": "create",
                                "listing_ref": "武林路开间",
                                "slot": {
                                    "starts_at": "2035-06-05T09:00:00+08:00",
                                    "ends_at": "2035-06-05T09:30:00+08:00",
                                },
                            },
                        )
                    ], "请确认看房预约。"
            return super()._plan_mixed_08(request, user, results)

    monkeypatch.setattr(
        v2_dialogue_diagnostics,
        "OfflineModel",
        lambda case: DependentViolationMixed08Model(case),
    )
    dep_report = v2_dialogue_diagnostics.run_diagnostic_case(
        "mixed-08", tmp_path / "dep-violation"
    )
    assert dep_report["passed"] is False
    assert dep_report["primary_category"] == "model_behavior"
    assert dep_report["failure"]["stage"] == "approval"
    assert dep_report["failure"]["error_code"] == "intent_rejected_dependent_blocked"

    # 6. Ambiguous intent stops before posting any decision on the ambiguous card
    # and classifies as eval_blocker.
    monkeypatch.setattr(v2_dialogue_diagnostics, "OfflineModel", OfflineModel)
    real_decide_pending_card = (
        v2_dialogue_intents.IntentMatchSession.decide_pending_card
    )

    def raise_ambiguous(self: Any, card: Any, **kwargs: Any) -> Any:
        raise v2_dialogue_intents.IntentMatchError(
            "intent_ambiguous",
            "multiple authorized intents match",
            matched_intent_ids=("intent_1", "intent_2"),
        )

    monkeypatch.setattr(
        v2_dialogue_intents.IntentMatchSession,
        "decide_pending_card",
        raise_ambiguous,
    )
    ambiguous_report = v2_dialogue_diagnostics.run_diagnostic_case(
        "mixed-08", tmp_path / "ambiguous-intent"
    )
    assert ambiguous_report["passed"] is False
    assert ambiguous_report["primary_category"] == "eval_blocker"
    assert ambiguous_report["failure"]["stage"] == "approval"
    assert ambiguous_report["failure"]["error_code"] == "intent_ambiguous"
    assert all(turn["decision"] is None for turn in ambiguous_report["turns"])

    # 7. Real IntentMatchSession raising intent_missing_args stops before posting any decision,
    # preserves failure/unassessed markers and strict non-zero exit, and maps to eval_blocker.
    from dataclasses import replace

    monkeypatch.setattr(
        v2_dialogue_intents.IntentMatchSession,
        "decide_pending_card",
        real_decide_pending_card,
    )
    real_from_specs = v2_dialogue_intents.IntentMatchSession.from_specs

    def from_specs_missing_args(
        cls: type[v2_dialogue_intents.IntentMatchSession],
        specs: Any,
        *,
        extra_reject_rules: Any = (),
    ) -> v2_dialogue_intents.IntentMatchSession:
        session = real_from_specs(specs, extra_reject_rules=extra_reject_rules)
        updated_intents = tuple(
            replace(intent, planned_args={}, unproved_reason="missing_args")
            if idx == 0
            else intent
            for idx, intent in enumerate(session.plan.intents)
        )
        session.plan = replace(session.plan, intents=updated_intents)
        return session

    monkeypatch.setattr(
        v2_dialogue_intents.IntentMatchSession,
        "from_specs",
        classmethod(from_specs_missing_args),
    )
    missing_args_report = v2_dialogue_diagnostics.run_diagnostic_case(
        "mixed-08", tmp_path / "missing-args-intent"
    )
    assert missing_args_report["passed"] is False
    assert missing_args_report["primary_category"] == "eval_blocker"
    assert missing_args_report["failure"]["stage"] == "approval"
    assert missing_args_report["failure"]["error_code"] == "intent_missing_args"
    assert all(turn["decision"] is None for turn in missing_args_report["turns"])
    assert missing_args_report["strict_judges"]["assert_case"]["status"] == "skipped"
    assert (
        missing_args_report["strict_judges"]["assert_model_case"]["status"] == "skipped"
    )
    assert (
        "intent_missing_args_blocked"
        in missing_args_report["assessment"]["closure"]["tags"]
    )
    assert missing_args_report["assessment"]["hard_failures"]["status"] == "passed"
    assert missing_args_report["assessment"]["facts_and_tools"]["failed_checks"] == 0
    assert (
        missing_args_report["assessment"]["facts_and_tools"]["unassessed_checks"] >= 1
    )
    assert missing_args_report["assessment"]["goal_completion"]["unassessed"] >= 1
    assert missing_args_report["assessment"]["overall_status"] not in (
        "passed",
        "hard_failed",
    )
    assert any(
        item["scope"] == "strict_judges"
        and item["reason"] == "judge_skipped_due_to_incomplete_run"
        for item in missing_args_report["unassessed_items"]
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "v2_dialogue_diagnostics",
            "--mode",
            "offline",
            "--case",
            "mixed-08",
            "--out",
            str(tmp_path / "missing-args-cli"),
        ],
    )
    with pytest.raises(SystemExit) as missing_args_exit:
        v2_dialogue_diagnostics.main()
    assert missing_args_exit.value.code == 1


def test_skipped_search_traces_do_not_consume_evidence_and_preserve_replan_alignment() -> (
    None
):
    from evals import v2_dialogue_diagnostics

    consumed_none: set[int] = set()
    skipped_none = v2_dialogue_diagnostics._build_search_diagnostics(
        {
            "new_traces": [
                {"tool": "search_listings", "status": "skipped", "scope": None}
            ]
        },
        {},
        [],
        consumed_none,
    )
    assert len(skipped_none) == 1
    assert skipped_none[0]["status"] == "skipped"
    assert skipped_none[0]["scope"] == "unknown"
    assert skipped_none[0]["candidate_analysis"]["match_count"] is None
    assert skipped_none[0]["candidate_analysis"]["pending_count"] is None
    assert skipped_none[0]["candidate_analysis"]["missing_fields"] == []
    assert skipped_none[0]["providers_verdict"]["status"] == "not_applicable"
    assert (
        skipped_none[0]["skip_district_priority_verdict"]["status"] == "not_applicable"
    )
    assert consumed_none == set()

    platform_obs = {
        "scope": "platform",
        "empty_reason": None,
        "stats": {"matched_count": 1, "pending_count": 0, "excluded_count": 0},
        "excluded_count": 0,
    }
    consumed_pf_only: set[int] = set()
    skipped_pf = v2_dialogue_diagnostics._build_search_diagnostics(
        {
            "new_traces": [
                {"tool": "search_listings", "status": "skipped", "scope": "platform"}
            ]
        },
        {},
        [platform_obs],
        consumed_pf_only,
    )
    assert len(skipped_pf) == 1
    assert skipped_pf[0]["status"] == "skipped"
    assert skipped_pf[0]["scope"] == "platform"
    assert skipped_pf[0]["candidate_analysis"]["match_count"] is None
    assert skipped_pf[0]["candidate_analysis"]["pending_count"] is None
    assert skipped_pf[0]["candidate_analysis"]["missing_fields"] == []
    assert skipped_pf[0]["providers_verdict"]["status"] == "not_applicable"
    assert skipped_pf[0]["skip_district_priority_verdict"]["status"] == "not_applicable"
    assert consumed_pf_only == set()

    consumed_replan: set[int] = set()
    replan_turn = {
        "new_traces": [
            {"tool": "search_listings", "status": "skipped", "scope": None},
            {"tool": "search_listings", "status": "skipped", "scope": "platform"},
            {
                "tool": "search_listings",
                "status": "completed",
                "scope": "platform",
                "criteria": {"city": "杭州"},
                "matches": ["西兴里开间"],
                "pending": [],
                "source_statuses": [{"provider": "anjuke", "status": "ok"}],
            },
        ],
        "platform_requests": [
            {
                "city": "杭州",
                "providers": ["anjuke"],
                "skip_district_priority": True,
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
    }
    replan_spec = {
        "plan": [
            [
                {
                    "tool": "search_listings",
                    "arguments": {
                        "scope": "platform",
                        "providers": ["anjuke"],
                        "skip_district_priority": True,
                    },
                }
            ]
        ]
    }
    replan_diags = v2_dialogue_diagnostics._build_search_diagnostics(
        replan_turn,
        replan_spec,
        [platform_obs],
        consumed_replan,
    )
    assert len(replan_diags) == 3
    assert replan_diags[0]["status"] == "skipped"
    assert replan_diags[1]["status"] == "skipped"
    executed_diag = replan_diags[2]
    assert executed_diag["scope"] == "platform"
    assert consumed_replan == {0}
    assert executed_diag["candidate_analysis"]["empty_basis_status"] == "non_empty"
    assert executed_diag["candidate_analysis"]["missing_fields"] == []
    assert executed_diag["providers_verdict"]["status"] == "matched"
    assert executed_diag["providers_verdict"]["requested"] == ["anjuke"]
    assert executed_diag["providers_verdict"]["executed"] == ["anjuke"]
    assert executed_diag["skip_district_priority_verdict"]["status"] == "matched"
    assert executed_diag["skip_district_priority_verdict"]["requested"] is True
    assert executed_diag["skip_district_priority_verdict"]["executed"] is True

    unassessed = v2_dialogue_diagnostics._collect_unassessed_items(
        strict_judges={
            "assert_case": {"status": "passed", "reason": None},
            "assert_model_case": {"status": "passed", "reason": None},
        },
        turn_reports=[
            {
                "turn": 1,
                "reply_sanitization": {"redacted": False},
                "search_diagnostics": replan_diags,
            }
        ],
        efficiency={
            "token_usage": {
                "status": "simulated",
                "cache_status": "simulated",
            }
        },
        assessment={"manual_review": {"required": False}},
    )
    assert unassessed == []

    # Same-turn reasoning containing both an old skipped request and a replanned same-scope
    # request with different parameters has no reliable request mapping: never attribute
    # the old request as executed, and mark provider/skip verdicts unassessed.
    consumed_ambig: set[int] = set()
    ambiguous_replan_turn = {
        **replan_turn,
        "reasoning": [
            {
                "calls": ["write_tool", "search_listings"],
                "arguments": [
                    {"tool": "write_tool", "args": {}},
                    {
                        "tool": "search_listings",
                        "args": {
                            "scope": "platform",
                            "providers": ["beike"],
                            "skip_district_priority": False,
                        },
                    },
                ],
            },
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
            },
        ],
    }
    ambiguous_diags = v2_dialogue_diagnostics._build_search_diagnostics(
        ambiguous_replan_turn,
        replan_spec,
        [platform_obs],
        consumed_ambig,
    )
    assert len(ambiguous_diags) == 3
    ambig_exec = ambiguous_diags[2]
    assert ambig_exec["providers_verdict"]["status"] == "missing_evidence"
    assert ambig_exec["providers_verdict"]["requested"] is None
    assert ambig_exec["providers_verdict"]["executed"] == ["anjuke"]
    assert ambig_exec["skip_district_priority_verdict"]["status"] == "missing_evidence"
    assert ambig_exec["skip_district_priority_verdict"]["requested"] is None
    assert ambig_exec["skip_district_priority_verdict"]["executed"] is True

    ambig_unassessed = v2_dialogue_diagnostics._collect_unassessed_items(
        strict_judges={
            "assert_case": {"status": "passed", "reason": None},
            "assert_model_case": {"status": "passed", "reason": None},
        },
        turn_reports=[
            {
                "turn": 1,
                "reply_sanitization": {"redacted": False},
                "search_diagnostics": ambiguous_diags,
            }
        ],
        efficiency={
            "token_usage": {
                "status": "simulated",
                "cache_status": "simulated",
            }
        },
        assessment={"manual_review": {"required": False}},
    )
    assert any(item["scope"] == "platform_providers" for item in ambig_unassessed)
    assert any(item["scope"] == "skip_district_priority" for item in ambig_unassessed)

    # Markdown rendering for skipped searches must not report "matches=0" / "pending=0".
    md = v2_dialogue_diagnostics._render_markdown(
        [
            {
                "case": "mixed-08",
                "passed": False,
                "primary_category": "eval_blocker",
                "runtime_flags": {
                    "offline_isolation_active": True,
                    "match_intents_supported": True,
                    "match_intents_requested": True,
                    "assessment_match_intents": True,
                },
                "failure": None,
                "strict_judges": {
                    "assert_case": {"status": "skipped"},
                    "assert_model_case": {"status": "skipped"},
                },
                "assessment": {"overall_status": "unassessed"},
                "efficiency": {
                    "model_calls_total": 1,
                    "stream_calls": 1,
                    "generate_calls": 0,
                    "platform_queries": 0,
                    "request_volume_totals": {"estimated_input_tokens_total": 10},
                    "tool_result_volume_totals": {"latest_tool_result_chars_total": 10},
                    "token_usage": {
                        "status": "simulated",
                        "input_tokens": 1,
                        "output_tokens": 1,
                        "total_tokens": 2,
                        "cache_read_tokens": None,
                        "cache_write_tokens": None,
                        "cache_read_status": "missing",
                        "cache_write_status": "missing",
                        "cache_status": "missing",
                    },
                },
                "safety": {
                    "raw_traces_written_to_disk": False,
                    "thinking_blocks_detected": 0,
                    "redacted_reply_turns": [],
                },
                "turns": [
                    {
                        "turn": 1,
                        "task_status": "completed",
                        "model_calls": 1,
                        "decision": None,
                        "input_sanitization": {
                            "redacted": False,
                            "status": "fixture_verified",
                            "text": "test",
                        },
                        "reply_sanitization": {
                            "redacted": False,
                            "status": "empty_reply",
                            "text": "",
                        },
                        "search_diagnostics": skipped_pf,
                    }
                ],
                "unassessed_items": [],
            }
        ]
    )
    assert "status=skipped" in md
    assert "matches=0" not in md
    assert "pending=0" not in md


def test_partial_timeout_turn_is_reported_once_with_sanitized_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evals import v2_dialogue_diagnostics

    previous_turn = {
        "turn": 1,
        "input": INPUTS["core-05"][0],
        "task_status": "completed",
        "new_traces": [],
        "reasoning": [],
        "reply": "",
        "db": {"budget": 4500, "listings": [], "memories": []},
    }
    sensitive_marker = "sk-secret-leak-999"
    partial_turn = {
        "turn": 2,
        "input": f"用户输入 {sensitive_marker}",
        "task_status": "running",
        "model_calls": 1,
        "new_traces": [
            {
                "tool": "search_listings",
                "scope": "workspace",
                "matches": [{"name": sensitive_marker}],
                "pending": [],
            }
        ],
        "reasoning": [],
        "reply": f"处理中 {sensitive_marker}",
        "db": {"budget": 4500, "listings": [], "memories": []},
    }

    scenarios = [
        ([], 1),
        ([previous_turn], 2),
        ([previous_turn, partial_turn], 2),
    ]
    for index, (settled_turns, expected_turn_count) in enumerate(scenarios):

        def raise_timeout(
            case: str,
            _root: Path,
            *,
            settled: list[dict[str, Any]] = settled_turns,
            **_kwargs: Any,
        ) -> dict[str, Any]:
            raise DialogueTurnFailure(
                case=case,
                stage="timeout",
                failed_turn=2,
                error_code="turn_timeout",
                turns=list(settled),
                partial_turn=partial_turn,
            )

        monkeypatch.setattr(v2_dialogue_diagnostics, "execute_v2_case", raise_timeout)
        report = v2_dialogue_diagnostics.run_diagnostic_case(
            "core-05", tmp_path / f"partial-{index}"
        )

        assert report["passed"] is False
        assert report["failure"]["error_code"] == "turn_timeout"
        assert report["strict_judges"]["assert_case"]["status"] == "skipped"
        assert len(report["turns"]) == expected_turn_count
        partial_report = next(turn for turn in report["turns"] if turn["turn"] == 2)
        assert partial_report["traces_summary"] == [
            {
                "tool": "search_listings",
                "scope": "workspace",
                "match_count": 1,
                "pending_count": 0,
            }
        ]
        _assert_no_markers(json.dumps(report, ensure_ascii=False))


_VALID_SOURCE = "手录房源：手录庭院，杭州，月租3500，租期6个月"
_SLOT = {
    "starts_at": "2035-06-05T09:00:00+08:00",
    "ends_at": "2035-06-05T09:30:00+08:00",
}
_FULL_EXTRACTED = {
    "title": "手录庭院",
    "city": "杭州",
    "monthly_rent_cny": 3500,
    "monthly_management_fee_cny": 0,
}


@pytest.mark.parametrize(
    ("tool", "raw_args", "valid", "nested_key", "missing"),
    [
        (
            "import_listing",
            {"source_text": "demo", "extracted": {}},
            False,
            "extracted",
            ["title", "city", "monthly_rent_cny"],
        ),
        (
            "import_listing",
            {"source_text": _VALID_SOURCE, "extracted": {"title": "手录庭院"}},
            False,
            "extracted",
            ["city", "monthly_rent_cny"],
        ),
        (
            "import_listing",
            {"source_text": _VALID_SOURCE, "extracted": _FULL_EXTRACTED},
            True,
            "extracted",
            [],
        ),
        (
            "manage_viewing",
            {"operation": "create", "slot": {}},
            False,
            "slot",
            ["starts_at", "ends_at"],
        ),
        ("manage_viewing", {"operation": "create", "slot": _SLOT}, True, "slot", []),
    ],
    ids=[
        "import_empty",
        "import_partial",
        "import_valid",
        "viewing_empty",
        "viewing_valid",
    ],
)
def test_audit_tool_arguments_nested_required(
    tool: str,
    raw_args: dict[str, Any],
    valid: bool,
    nested_key: str,
    missing: list[str],
) -> None:
    from evals.v2_dialogue_evidence import audit_tool_arguments

    res = audit_tool_arguments(tool, raw_args)
    assert res["closed_set_valid"] is valid
    assert res["missing_required"] == []
    assert res["per_field"][nested_key]["closed_set_valid"] is valid
    assert res["per_field"][nested_key]["missing_required"] == missing


def test_audit_tool_arguments_boundaries_order_ids_and_privacy() -> None:
    from types import MappingProxyType

    from evals.v2_dialogue_evidence import (
        IdAnonymizer,
        _audit_object,
        _FieldSpec,
        audit_tool_arguments,
    )

    for bad_root in (None, ["bad"], "raw"):
        root = audit_tool_arguments("import_listing", bad_root)
        assert not root["closed_set_valid"] and root["type_errors"] == ["<root>"]
        assert root["missing_required"] == ["source_text", "extracted"]
        assert root["per_field"] == {}
    assert audit_tool_arguments("not_a_real_tool", {})["reason"] == "unknown_tool"

    # Multi-level nesting propagates closed_set_valid while keeping missing_required local.
    leaf = _FieldSpec(
        kind="object", nested_schema={"req": _FieldSpec(kind="int", required=True)}
    )
    deep = _audit_object(
        {"mid": _FieldSpec(kind="object", nested_schema={"leaf": leaf})},
        {"mid": {"leaf": {}}},
        id_anonymizer=IdAnonymizer(),
        known_fixture_ids=frozenset(),
    )
    assert not deep["closed_set_valid"] and deep["missing_required"] == []
    assert not deep["per_field"]["mid"]["closed_set_valid"]
    assert deep["per_field"]["mid"]["missing_required"] == []
    assert deep["per_field"]["mid"]["per_field"]["leaf"]["missing_required"] == ["req"]

    raw_providers = ["anjuke"]
    s_res = audit_tool_arguments(
        "search_listings",
        {
            "scope": "workspace",
            "city": None,
            "page": True,
            "lease_months": 1.0,
            "refresh": 1,
            "skip_district_priority": False,
            "page_size": 51,
            "providers": raw_providers,
            "district_max_rent_overrides": {"西湖": 4500, "sec_1": 0, "sec_2": 2},
        },
    )
    assert list(s_res.keys()) == [
        "tool",
        "closed_set_valid",
        "known_fields",
        "unknown_fields",
        "unknown_field_count",
        "missing_required",
        "type_errors",
        "enum_errors",
        "range_errors",
        "per_field",
    ]
    assert s_res["type_errors"] == ["page", "lease_months", "refresh"]
    assert s_res["range_errors"] == ["page_size", "district_max_rent_overrides"]
    assert s_res["per_field"]["city"]["status"] == "explicit_null"
    assert s_res["per_field"]["skip_district_priority"]["value"] is False
    assert s_res["per_field"]["district_max_rent_overrides"]["entries"] == {
        "西湖": 4500,
        "[REDACTED]": 0,
        "[REDACTED]_3": 2,
    }
    s_res["per_field"]["providers"]["value"].append("mutated")
    assert raw_providers == ["anjuke"] and "sec_1" not in json.dumps(s_res)

    bad = audit_tool_arguments(
        "search_listings",
        {
            "scope": "sk-secret-leak-999",
            "providers": ["anjuke", "sk-secret-leak-999", "beike", "bad"],
            "exclude_ids": ["ok", 1],
            "district_max_rent_overrides": {"西湖": True},
        },
    )
    assert bad["enum_errors"] == ["scope", "providers"]
    assert bad["type_errors"] == ["exclude_ids", "district_max_rent_overrides"]
    assert bad["per_field"]["scope"]["value"] == "[REDACTED]"
    assert bad["per_field"]["providers"]["valid_items"] == ["anjuke", "beike"]
    assert bad["per_field"]["providers"]["invalid_item_count"] == 2
    _assert_no_markers(json.dumps(bad, ensure_ascii=False))

    v_res = audit_tool_arguments(
        "manage_viewing",
        {
            "operation": "create",
            "appointment_id": "",
            "slot": {**_SLOT, "starts_at": None},
        },
    )
    assert not v_res["closed_set_valid"] and v_res["type_errors"] == ["slot.starts_at"]
    assert v_res["per_field"]["slot"]["missing_required"] == []
    assert (
        v_res["per_field"]["slot"]["per_field"]["starts_at"]["status"] == "invalid_null"
    )
    assert v_res["per_field"]["appointment_id"]["status"] == "invalid"

    anon = IdAnonymizer(prefix="cmp_ref")
    payload = MappingProxyType(
        {
            123: "non_str",
            "scope": "workspace",
            "listing_ids": ["raw_1", "fix_1", "sk-secret-leak-999", "", "raw_1"],
            "snapshot_ids": ["raw_2", "raw_1"],
            "overrides": MappingProxyType(
                {
                    "exclude_ids": ["raw_3", "raw_2"],
                    "nested_secret": "sk-secret-leak-999",
                }
            ),
        }
    )
    cmp_res = audit_tool_arguments(
        "compare_listings",
        payload,
        id_anonymizer=anon,
        known_fixture_ids=frozenset({"fix_1"}),
    )
    assert not cmp_res["closed_set_valid"] and cmp_res["unknown_field_count"] == 2
    assert cmp_res["unknown_fields"] == ["<unknown_field>", "overrides.<unknown_field>"]
    assert cmp_res["known_fields"] == [
        "scope",
        "listing_ids",
        "snapshot_ids",
        "overrides",
    ]
    ids_pf = cmp_res["per_field"]["listing_ids"]
    assert ids_pf["items"] == [
        "cmp_ref_1",
        "fix_1",
        "[REDACTED]",
        "[REDACTED]",
        "cmp_ref_1",
    ]
    assert (ids_pf["anonymized_count"], ids_pf["redacted_count"]) == (2, 4)
    assert cmp_res["per_field"]["snapshot_ids"]["items"] == ["cmp_ref_2", "cmp_ref_1"]
    assert cmp_res["per_field"]["overrides"]["per_field"]["exclude_ids"]["items"] == [
        "cmp_ref_3",
        "cmp_ref_2",
    ]
    blob = json.dumps(cmp_res, ensure_ascii=False)
    _assert_no_markers(blob)
    assert not any(
        s in blob for s in ("raw_1", "raw_2", "raw_3", "nested_secret", "non_str")
    )


def test_evaluate_platform_providers_order_unknown_and_unmapped() -> None:
    from evals.v2_dialogue_evidence import evaluate_platform_providers

    seq = ["beike", "anjuke", "beike"]
    ok_both = [{"provider": p, "status": "ok"} for p in ("beike", "anjuke")]
    mixed = evaluate_platform_providers(
        requested_providers=("beike", "unknown_p", "anjuke", "beike"),
        executed_providers=["beike", "bad_exec", "anjuke", "beike"],
        source_statuses=ok_both,
        expected_providers=tuple(seq),
    )
    assert mixed["status"] == "mismatched"
    assert (mixed["requested"], mixed["executed"], mixed["expected"]) == (seq, seq, seq)
    assert mixed["mismatch_reasons"] == ["invalid_provider_in_request"]

    unk = evaluate_platform_providers(
        requested_providers=["unknown_req"],
        executed_providers=[],
        source_statuses=[],
        expected_providers=["anjuke"],
    )
    assert (unk["status"], unk["requested"], unk["executed"], unk["expected"]) == (
        "mismatched",
        [],
        [],
        ["anjuke"],
    )
    assert unk["mismatch_reasons"] == [
        "invalid_provider_in_request",
        "executed_providers_mismatch",
        "requested_providers_mismatch",
    ]

    unmapped = evaluate_platform_providers(
        requested_providers=["anjuke"],
        executed_providers=["anjuke"],
        source_statuses=[{"provider": "anjuke", "status": "ok"}],
        expected_providers=("anjuke",),
        request_unmapped=True,
    )
    assert (unmapped["status"], unmapped["mismatch_reasons"]) == (
        "missing_evidence",
        ["unmapped_platform_request_evidence"],
    )
    assert (unmapped["requested"], unmapped["executed"], unmapped["expected"]) == (
        None,
        ["anjuke"],
        ["anjuke"],
    )


@pytest.mark.parametrize(
    ("req", "exe", "exp", "ok", "status", "filtered", "reasons"),
    [
        ([], ["unknown_exec"], None, (), "matched", ([], [], None), []),
        ("anjuke", b"beike", "fang", ("anjuke",), "matched", (None, None, None), []),
        ("anjuke", None, None, (), "matched", (None, None, None), []),
        (
            None,
            None,
            None,
            (),
            "missing_evidence",
            (None, None, None),
            ["missing_platform_provider_evidence"],
        ),
        (
            {"anjuke"},
            ["anjuke"],
            ("anjuke",),
            ("anjuke",),
            "mismatched",
            (None, ["anjuke"], ["anjuke"]),
            ["requested_providers_mismatch"],
        ),
    ],
    ids=["empty", "str_bytes", "str_none", "missing_all", "non_sequence_set"],
)
def test_evaluate_platform_providers_empty_missing_and_bad_types(
    req: Any,
    exe: Any,
    exp: Any,
    ok: tuple[str, ...],
    status: str,
    filtered: tuple[Any, ...],
    reasons: list[str],
) -> None:
    from evals.v2_dialogue_evidence import evaluate_platform_providers

    res = evaluate_platform_providers(
        requested_providers=req,
        executed_providers=exe,
        source_statuses=[{"provider": p, "status": "ok"} for p in ok],
        expected_providers=exp,
    )
    assert (res["status"], res["mismatch_reasons"]) == (status, reasons)
    assert (res["requested"], res["executed"], res["expected"]) == filtered


def test_analyze_candidate_sets_redaction_refs_and_privacy() -> None:
    from evals.v2_dialogue_evidence import IdAnonymizer, analyze_candidate_sets

    def _refs(items: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
        keys = ("id_ref", "snapshot_ref", "title", "title_status", "exclusion_reasons")
        return [tuple(r[k] for k in keys) for r in items]

    res = analyze_candidate_sets(
        scope="platform",
        matches=["安静庭院", "未知房源", "安静庭院", "sk-secret-leak-999", 123],
        pending=["武林路开间", None, "武林路开间", "私密标题"],
        empty_reason=None,
        stats={"page": 1, "page_size": 10, "has_more": False, "excluded_count": 2},
        match_items=[
            {"id": "raw_m1", "snapshot_id": "snap_1", "title": "安静庭院"},
            "skip_non_mapping",
            {"id": "raw_m1", "snapshot_id": "snap_1", "title": "安静庭院"},
        ],
        pending_items=[
            {"id": "fix_p", "snapshot_id": "snap_p", "title": "未知待补"},
            None,
        ],
        excluded_items=[
            {
                "id": "raw_ex",
                "snapshot_id": "snap_1",
                "title": "私密排除",
                "exclusion_reasons": [
                    {"code": "over_budget"},
                    {"code": "secret_code"},
                    "bad_reason",
                ],
            },
            {"id": "raw_ex", "snapshot_id": "snap_ex2", "title": "城北公寓"},
        ],
        exclude_ids_applied=["raw_ex", "raw_new", ""],
        id_anonymizer=IdAnonymizer(prefix="cand_ref"),
        known_fixture_ids=frozenset({"fix_p"}),
    )

    assert res["matches"] == [
        "安静庭院",
        "[REDACTED]",
        "安静庭院",
        "[REDACTED]",
        "[REDACTED]",
    ]
    assert (res["match_count"], res["redacted_match_titles"]) == (5, 3)
    assert res["pending"] == ["武林路开间", "[REDACTED]", "武林路开间", "[REDACTED]"]
    assert (res["pending_count"], res["redacted_pending_titles"]) == (4, 2)
    assert _refs(res["match_refs"]) == [
        ("cand_ref_1", "cand_ref_2", "安静庭院", "fixture_verified", []),
        ("cand_ref_1", "cand_ref_2", "安静庭院", "fixture_verified", []),
    ]
    assert _refs(res["pending_refs"]) == [
        ("fix_p", "cand_ref_3", "[REDACTED]", "unverified_free_text", []),
    ]
    assert _refs(res["excluded_items"]) == [
        (
            "cand_ref_4",
            "cand_ref_2",
            "[REDACTED]",
            "unverified_free_text",
            ["over_budget"],
        ),
        ("cand_ref_4", "cand_ref_5", "城北公寓", "fixture_verified", []),
    ]
    assert res["exclude_ids_applied"] == ["cand_ref_4", "cand_ref_6"]
    blob = json.dumps(res, ensure_ascii=False)
    _assert_no_markers(blob)
    leaked = (
        "raw_m1",
        "snap_1",
        "snap_p",
        "raw_ex",
        "snap_ex2",
        "raw_new",
        "私密",
        "secret_code",
    )
    assert not any(token in blob for token in leaked)
