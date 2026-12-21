"""Mock-transport and boundary tests for isolated V2 real-model dialogue evaluation."""

import json
import logging
import socket
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any

import httpx
import pytest
from pydantic import ValidationError
from pydantic_settings import DotEnvSettingsSource
from v2_dialogue_test_env import isolate_v2_dialogue_model_test_environment  # noqa: F401

from evals import v2_dialogue_judge
from evals.v2_dialogue_offline import INPUTS

BACKEND_ROOT = Path(__file__).resolve().parents[1]


def _openai_sse(
    *,
    content: str | None = None,
    tool_calls: list[tuple[str, str, dict[str, object]]] | None = None,
    usage: dict[str, Any] | None = None,
) -> bytes:
    chunks: list[str] = []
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
        final_chunk: dict[str, object] = {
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
        final_chunk: dict[str, object] = {
            "id": "chatcmpl-test",
            "model": "mock-model",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
    if usage is not None:
        final_chunk["usage"] = usage
    chunks.append("data: " + json.dumps(final_chunk, ensure_ascii=False) + "\n\n")
    chunks.append("data: [DONE]\n\n")
    return "".join(chunks).encode("utf-8")


def _responses_sse_with_thinking(
    *,
    thinking_text: str,
    reply_text: str,
    usage: dict[str, int] | None = None,
) -> bytes:
    events = [
        (
            "response.reasoning_summary_text.delta",
            {
                "type": "response.reasoning_summary_text.delta",
                "item_id": "rs_1",
                "delta": thinking_text,
            },
        ),
        (
            "response.output_item.done",
            {
                "type": "response.output_item.done",
                "item": {
                    "id": "rs_1",
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": thinking_text}],
                },
            },
        ),
        (
            "response.output_text.delta",
            {
                "type": "response.output_text.delta",
                "item_id": "msg_1",
                "delta": reply_text,
            },
        ),
        (
            "response.output_item.done",
            {
                "type": "response.output_item.done",
                "item": {
                    "id": "msg_1",
                    "type": "message",
                    "content": [{"type": "output_text", "text": reply_text}],
                },
            },
        ),
        (
            "response.completed",
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "model": "mock-responses",
                    "status": "completed",
                    "output": [
                        {
                            "id": "rs_1",
                            "type": "reasoning",
                            "summary": [
                                {"type": "summary_text", "text": thinking_text}
                            ],
                        },
                        {
                            "id": "msg_1",
                            "type": "message",
                            "content": [{"type": "output_text", "text": reply_text}],
                        },
                    ],
                    **({"usage": usage} if usage is not None else {}),
                },
            },
        ),
    ]
    return "".join(
        f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        for name, payload in events
    ).encode("utf-8")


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
        if msg.get("role") == "user":
            text = _last_user_text([msg])
            if text:
                break
        if msg.get("role") == "tool":
            results.append(msg)
    return list(reversed(results))


def _core_05_transport(
    seen_payloads: list[dict[str, Any]], *, include_usage: bool = True
) -> httpx.MockTransport:
    usage = {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(payload)
        messages = payload["messages"]
        user = _last_user_text(messages)
        results = _tool_results_after_user(messages)
        usage_val = usage if include_usage else None

        if user == INPUTS["core-05"][0] and not results:
            body = _openai_sse(
                tool_calls=[
                    (
                        "call_ws_1",
                        "search_listings",
                        {"scope": "workspace", "max_monthly_rent_cny": 4500},
                    ),
                    (
                        "call_pf_1",
                        "search_listings",
                        {"scope": "platform", "max_monthly_rent_cny": 4500},
                    ),
                ],
                usage=usage_val,
            )
        elif user == INPUTS["core-05"][1] and not results:
            body = _openai_sse(
                tool_calls=[
                    (
                        "call_ws_2",
                        "search_listings",
                        {"scope": "workspace", "max_monthly_rent_cny": 4500},
                    )
                ],
                usage=usage_val,
            )
        elif user == INPUTS["core-05"][2] and not results:
            prior_ws = next(
                json.loads(m["content"])
                for m in reversed(messages)
                if m.get("role") == "tool"
                and json.loads(m["content"]).get("scope") == "workspace"
            )
            body = _openai_sse(
                tool_calls=[
                    (
                        "call_cmp_1",
                        "compare_listings",
                        {
                            "scope": "workspace",
                            "listing_ids": [x["id"] for x in prior_ws["matches"]],
                            "overrides": {"max_monthly_rent_cny": 4500},
                        },
                    )
                ],
                usage=usage_val,
            )
        elif user == INPUTS["core-05"][3]:
            body = _openai_sse(
                content="请说明您是想沿用刚才的 4500 元预算，还是按原预算继续找房？",
                usage=usage_val,
            )
        elif user == INPUTS["core-05"][4] and not results:
            body = _openai_sse(
                tool_calls=[
                    (
                        "call_ws_5",
                        "search_listings",
                        {"scope": "workspace", "max_monthly_rent_cny": 4500},
                    )
                ],
                usage=usage_val,
            )
        elif user == INPUTS["core-05"][5] and not results:
            body = _openai_sse(
                tool_calls=[("call_ws_6", "search_listings", {"scope": "workspace"})],
                usage=usage_val,
            )
        elif results and "items" in json.loads(results[-1]["content"]):
            comp = json.loads(results[-1]["content"])
            best = min(
                (
                    x
                    for x in comp["items"]
                    if x.get("commute", {}).get("duration_seconds")
                ),
                key=lambda x: x["commute"]["duration_seconds"],
            )
            body = _openai_sse(
                content=f"按通勤估算，{best['title']} 最短。", usage=usage_val
            )
        elif results:
            parts = []
            for r in results:
                data = json.loads(r["content"])
                m = "、".join(x["title"] for x in data["matches"]) or "无"
                p = "、".join(x["title"] for x in data["pending_confirmation"]) or "无"
                parts.append(f"合格：{m}；待补全：{p}")
            prefix = (
                "安静优先为软偏好，噪声仍需核实。"
                if user == INPUTS["core-05"][0]
                else ""
            )
            body = _openai_sse(content=f"{prefix}{' '.join(parts)}。", usage=usage_val)
        else:
            body = _openai_sse(content="收到。", usage=usage_val)

        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=body,
        )

    return httpx.MockTransport(handler)


def _mixed_08_transport() -> httpx.MockTransport:
    usage = {"prompt_tokens": 18, "completion_tokens": 9, "total_tokens": 27}

    def handler(request: httpx.Request) -> httpx.Response:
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
            target = next(x for x in pf["matches"] if x["title"] == "西兴里开间")
            body = _openai_sse(
                tool_calls=[
                    (
                        "call_m2",
                        "save_external_candidate",
                        {"snapshot_ids": [target["snapshot_id"]]},
                    )
                ],
                usage=usage,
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
                    ],
                    usage=usage,
                )
            elif last_id == "call_m3":
                body = _openai_sse(
                    tool_calls=[
                        (
                            "call_m4",
                            "record_workspace_memory",
                            {"category": "preference", "content": "优先采光"},
                        )
                    ],
                    usage=usage,
                )
            elif last_id == "call_m4":
                body = _openai_sse(
                    tool_calls=[
                        (
                            "call_m5",
                            "update_workspace_preferences",
                            {"max_monthly_rent_cny": 4500},
                        )
                    ],
                    usage=usage,
                )
            elif last_id == "call_m5":
                body = _openai_sse(
                    tool_calls=[("call_m6", "search_listings", {"scope": "workspace"})],
                    usage=usage,
                )
            else:
                ws = json.loads(results[-1]["content"])
                m = "、".join(x["title"] for x in ws["matches"]) or "无"
                p = "、".join(x["title"] for x in ws["pending_confirmation"]) or "无"
                body = _openai_sse(
                    content=(
                        "已跳过西兴里开间的约看，已补录到候选，已记录决策记忆，"
                        f"已更新工作区找房条件。合格：{m}；待补全：{p}。"
                    ),
                    usage=usage,
                )
        else:
            ws = json.loads(results[-1]["content"])
            m = "、".join(x["title"] for x in ws["matches"]) or "无"
            p = "、".join(x["title"] for x in ws["pending_confirmation"]) or "无"
            body = _openai_sse(content=f"合格：{m}；待补全：{p}。", usage=usage)

        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=body,
        )

    return httpx.MockTransport(handler)


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--out", "."],
        ["--mode", "offline", "--case", "core-05", "--out", "."],
        ["--mode", "model", "--out", "."],
        ["--mode", "model", "--case", "journey-01", "--out", "."],
    ],
)
def test_cli_requires_explicit_model_mode_and_allowed_case_before_reading_config(
    argv, monkeypatch
):
    from evals.v2_dialogue_model import main

    def boom(*_args, **_kwargs):
        raise AssertionError("config/dotenv must not be read for invalid CLI")

    monkeypatch.setattr(DotEnvSettingsSource, "_read_env_file", boom)
    monkeypatch.setattr("sys.argv", ["v2_dialogue_model", *argv])
    with pytest.raises(SystemExit) as err:
        main()
    assert err.value.code == 2


def test_model_env_file_is_intercepted_without_opening_credentials(
    tmp_path, monkeypatch
):
    from app.rental_agent.model_config import V2ModelSettings

    monkeypatch.setenv(
        "RENT_AGENT_MODEL_ENV_FILE", str(tmp_path / "synthetic-credentials.env")
    )
    with pytest.raises(
        ValidationError, match="V2 dialogue tests must not read model_env_file"
    ):
        V2ModelSettings(_env_file=None)


def test_missing_config_fails_nonzero_without_fallback_or_secrets(
    tmp_path, monkeypatch, capsys, caplog
):
    from evals.v2_dialogue_model import main

    monkeypatch.chdir(tmp_path)
    for var in (
        "RENT_AGENT_MODEL_KEY",
        "RENT_AGENT_MODEL_URL",
        "RENT_AGENT_MODEL_NAME",
        "RENT_AGENT_MODEL_ENV_FILE",
        "RENT_AGENT_MODEL_ENV_PREFIX",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "OPENAI_BASE_URL",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_MODEL",
        "ANTHROPIC_BASE_URL",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("RENT_AGENT_MODE", "offline")
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "cfg-only-name")
    monkeypatch.setenv(
        "RENT_AGENT_MODEL_URL", "https://user:pw@gw.invalid/v1?k=secret99"
    )

    out = tmp_path / "missing-cfg"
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
    with caplog.at_level(logging.DEBUG), pytest.raises(SystemExit) as err:
        main()
    assert err.value.code != 0
    captured = capsys.readouterr()
    evidence_text = (out / "evidence.json").read_text(encoding="utf-8")
    evidence = json.loads(evidence_text)
    assert len(evidence) == 1
    assert evidence[0]["case"] == "core-05"
    assert evidence[0]["passed"] is False
    assert evidence[0]["failure"]["error_code"] == "model_not_configured"
    assert evidence[0]["verification_scope"] == "facts_and_traces_only"
    assert evidence[0]["manual_review_required"] is True
    for blob in (captured.out, captured.err, caplog.text, evidence_text):
        assert "secret99" not in blob
        assert "user:pw" not in blob
        assert "gw.invalid" not in blob


def test_core_05_and_mixed_08_mock_transport_success_and_whitelist_evidence(
    tmp_path, monkeypatch, capsys, caplog
):
    from evals import v2_dialogue_model
    from evals.v2_dialogue_model import run_model_case

    judged: list[tuple[str, list[dict[str, Any]]]] = []
    real_judge = v2_dialogue_judge.assert_model_case

    def spy_real_judge(case: str, turns: list[dict[str, Any]]) -> None:
        real_judge(case, turns)
        judged.append((case, turns))

    monkeypatch.setattr(v2_dialogue_model, "assert_model_case", spy_real_judge)
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv(
        "RENT_AGENT_MODEL_URL", "https://user:pw@mock-llm.invalid/v1?tok=s1"
    )
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "mock-openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-secret-core05-key")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")

    payloads_core: list[dict[str, Any]] = []
    with caplog.at_level(logging.INFO):
        core_report = run_model_case(
            "core-05",
            tmp_path / "core",
            transport=_core_05_transport(payloads_core, include_usage=True),
            _env_file=None,
        )
        mixed_report = run_model_case(
            "mixed-08",
            tmp_path / "mixed",
            transport=_mixed_08_transport(),
            _env_file=None,
        )

    assert core_report["passed"] is True
    assert mixed_report["passed"] is True
    assert core_report["http_calls"] == 11
    assert core_report["usage"]["total_tokens"] == 11 * 30
    assert core_report["usage_status"] == "reported"
    assert mixed_report["http_calls"] == 8
    assert mixed_report["usage"]["total_tokens"] == 8 * 27
    assert [c for c, _ in judged] == ["core-05", "mixed-08"]

    # Model receives no case plan/answers, only real conversation & tool definitions.
    for payload in payloads_core:
        serialized = json.dumps(payload, ensure_ascii=False)
        assert "dialogue_cases.json" not in serialized
        assert "shortest_commute" not in serialized
        assert "approval_decision" not in serialized

    # Memory turns passed to judge match offline schema (plus real m.details.status in model mode).
    core_turns = judged[0][1]
    mixed_turns = judged[1][1]
    assert len(core_turns) == 6
    assert "status" in core_turns[0]["new_traces"][0]
    assert mixed_turns[0]["new_traces"][0]["status"] is None
    assert mixed_turns[2]["new_traces"][0]["status"] == "rejected"
    assert mixed_turns[3]["new_traces"][0]["status"] == "completed"
    assert core_turns[0]["reasoning"][0]["arguments"] == [
        {
            "tool": "search_listings",
            "args": {"scope": "workspace", "max_monthly_rent_cny": 4500},
        },
        {
            "tool": "search_listings",
            "args": {"scope": "platform", "max_monthly_rent_cny": 4500},
        },
    ]

    # Disk whitelist & redaction check (including configured model_name).
    disk = json.loads(json.dumps(core_report, ensure_ascii=False))
    assert disk["model_name"] == "configured"
    assert disk["verification_scope"] == "facts_and_traces_only"
    assert disk["manual_review_required"] is True
    assert "人工复核" in disk["manual_review_note"]
    assert "reply" not in disk["turns"][0]
    assert "input" not in disk["turns"][0]
    assert "reasoning" not in disk["turns"][0]
    captured = capsys.readouterr()
    for blob in (
        captured.out,
        captured.err,
        caplog.text,
        json.dumps(disk, ensure_ascii=False),
    ):
        assert "sk-secret-core05-key" not in blob
        assert "mock-openai" not in blob
        assert "mock-llm.invalid" not in blob
        assert "tok=s1" not in blob
        assert "user:pw" not in blob
        assert "沿用刚才" not in blob


def test_thinking_excluded_from_reasoning_and_missing_usage_not_guessed(
    tmp_path, monkeypatch
):
    from evals import v2_dialogue_model
    from evals.v2_dialogue_model import run_model_case

    judged: list[tuple[str, list[dict[str, Any]]]] = []
    monkeypatch.setattr(
        v2_dialogue_model,
        "assert_model_case",
        lambda c, t: judged.append((c, t)),
    )
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "responses")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://mock-resp.invalid/v1")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "mock-resp")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-resp-secret")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=_responses_sse_with_thinking(
                thinking_text="SECRET_IMPLICIT_THOUGHT_DO_NOT_RECORD",
                reply_text="请说明沿用刚才还是按原预算？",
                usage=None,
            ),
        )

    # Use core-05 with budget=6 just to verify thinking omission & missing usage on turn 1,
    # stopping cleanly on missing approval / judge assertion isn't needed if judge passes.
    report = run_model_case(
        "core-05",
        tmp_path / "resp",
        transport=httpx.MockTransport(handler),
        _env_file=None,
    )
    assert report["passed"] is True
    assert report["usage"] is None
    assert report["usage_status"] == "missing"
    turns = judged[0][1]
    assert "SECRET_IMPLICIT_THOUGHT_DO_NOT_RECORD" not in json.dumps(
        turns, ensure_ascii=False
    )
    assert "SECRET_IMPLICIT_THOUGHT_DO_NOT_RECORD" not in json.dumps(
        report, ensure_ascii=False
    )


def test_halfway_error_redacts_body_url_secret_output_and_exits_nonzero(
    tmp_path, monkeypatch, capsys, caplog
):
    from evals import v2_dialogue_model
    from evals.v2_dialogue_model import main

    monkeypatch.setattr(v2_dialogue_model, "assert_model_case", lambda c, t: None)
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv(
        "RENT_AGENT_MODEL_URL", "https://user:pw@secret-gw.invalid/v1?api_key=q9"
    )
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "mock-openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-halfway-secret-888")

    # Test directly via run_model_case / main with patched transport factory?
    # Let's check: main() uses _build_guarded_transport; let's test halfway HTTP 500 via run_model_case first,
    # AND test main() via loopback HTTP server for full CLI non-zero exit coverage!
    call_num = 0

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            nonlocal call_num
            call_num += 1
            length = int(self.headers.get("content-length", "0"))
            self.rfile.read(length)
            if call_num == 1:
                payload = _openai_sse(
                    content="VISIBLE_REPLY_LEAK_MARKER",
                    usage={
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "total_tokens": 15,
                    },
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            err_body = json.dumps(
                {
                    "error": {
                        "message": "HTTP_BODY_SECRET sk-body-leak-777 https://internal.gw/path?k=1"
                    }
                }
            ).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err_body)))
            self.end_headers()
            self.wfile.write(err_body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv(
            "RENT_AGENT_MODEL_URL",
            f"http://127.0.0.1:{server.server_port}/v1?tok=leakurl",
        )
        out = tmp_path / "halfway-out"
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
        with caplog.at_level(logging.DEBUG), pytest.raises(SystemExit) as err:
            main()
        assert err.value.code != 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    captured = capsys.readouterr()
    evidence_text = (out / "evidence.json").read_text(encoding="utf-8")
    evidence = json.loads(evidence_text)
    assert evidence[0]["passed"] is False
    assert evidence[0]["failure"]["failed_turn"] == 2
    assert evidence[0]["failure"]["error_code"] == "upstream_http_error"
    assert evidence[0]["http_calls"] == 2
    for blob in (captured.out, captured.err, caplog.text, evidence_text):
        for forbidden in (
            "sk-halfway-secret-888",
            "sk-body-leak-777",
            "HTTP_BODY_SECRET",
            "internal.gw",
            "tok=leakurl",
            "VISIBLE_REPLY_LEAK_MARKER",
        ):
            assert forbidden not in blob


def test_budget_hard_stop_counts_downgrade_and_blocks_extra_http_calls(
    tmp_path, monkeypatch
):
    from evals import v2_dialogue_model
    from evals.v2_dialogue_model import run_model_case

    monkeypatch.setattr(v2_dialogue_model, "assert_model_case", lambda c, t: None)
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://mock-budget.invalid/v1")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "mock-openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-budget-secret")

    actual_requests = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal actual_requests
        actual_requests += 1
        body = json.loads(request.content.decode("utf-8"))
        if "prompt_cache_key" in body:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "code": "unsupported_parameter",
                        "param": "prompt_cache_key",
                        "message": "unknown parameter prompt_cache_key",
                    }
                },
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=_openai_sse(
                tool_calls=[("call_loop", "search_listings", {"scope": "workspace"})]
            ),
        )

    report = run_model_case(
        "core-05",
        tmp_path / "budget",
        transport=httpx.MockTransport(handler),
        max_http_calls=2,
        _env_file=None,
    )
    assert report["passed"] is False
    assert actual_requests == 2
    assert report["http_calls"] == 2
    assert report["failure"]["error_code"] == "model_call_budget_exceeded"


def _v1_modules() -> dict[str, object]:
    return {
        name: module
        for name, module in sys.modules.items()
        if name == "app.agent"
        or name.startswith("app.agent.")
        or name == "evals.run_dialogues"
    }


def _run_isolated_python(script: str, *, optimized: bool = False) -> None:
    cmd = [sys.executable, "-E", "-s"]
    if optimized:
        cmd.append("-O")
    cmd.extend(["-c", script])
    subprocess.run(cmd, cwd=BACKEND_ROOT, check=True)


def test_transport_blocks_redirects_wrong_endpoints_v1_and_non_model_network(
    tmp_path, monkeypatch
):
    from evals import v2_dialogue_model
    from evals.v2_dialogue_model import _RestrictedModelTransport, run_model_case

    monkeypatch.setattr(v2_dialogue_model, "assert_model_case", lambda c, t: None)
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://allowed.invalid/v1")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "mock-openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-net-secret")

    # Wrong endpoint & redirect blocked by transport.
    redirect_transport = _RestrictedModelTransport(
        expected_url="https://allowed.invalid/v1/chat/completions",
        max_http_calls=5,
        inner_transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                302, headers={"location": "https://evil.invalid/steal"}
            )
        ),
    )
    with pytest.raises(Exception) as wrong_err:
        redirect_transport.handle_request(
            httpx.Request("POST", "https://other.invalid/v1/chat/completions")
        )
    assert "disallowed_endpoint" in getattr(wrong_err.value, "code", "")

    with pytest.raises(Exception) as redir_err:
        redirect_transport.handle_request(
            httpx.Request("POST", "https://allowed.invalid/v1/chat/completions")
        )
    assert getattr(redir_err.value, "code", "") == "redirect_blocked"
    assert "evil.invalid" not in str(redir_err.value)

    # Non-model network blocked during run_model_case while keeping preloaded modules intact.
    preloaded_v1 = _v1_modules()
    meta_before = list(sys.meta_path)

    def probing_handler(_request: httpx.Request) -> httpx.Response:
        with pytest.raises(RuntimeError, match="Network restricted"):
            socket.getaddrinfo("real-platform.example", 443)
        for name, module in preloaded_v1.items():
            assert sys.modules.get(name) is module
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=_openai_sse(content="ok"),
        )

    report = run_model_case(
        "core-05",
        tmp_path / "net",
        transport=httpx.MockTransport(probing_handler),
        _env_file=None,
    )
    assert report["passed"] is True
    assert list(sys.meta_path) == meta_before
    for name, module in preloaded_v1.items():
        assert sys.modules.get(name) is module

    # V1 imports and non-model network blocked in isolated cold-start subprocesses.
    cold_start_script = """
import socket
import sys
import httpx
from evals.v2_dialogue_model import _model_runtime_guard

def check(condition, message):
    if not condition:
        raise AssertionError(message)

def loaded_v1():
    return sorted(
        name
        for name in sys.modules
        if name == "app.agent"
        or name.startswith("app.agent.")
        or name == "evals.run_dialogues"
    )

check(not loaded_v1(), f"V1 unexpectedly preloaded: {loaded_v1()}")
with _model_runtime_guard(httpx.URL("https://allowed.invalid/v1/chat/completions")):
    for target in ("app.agent.service", "evals.run_dialogues"):
        try:
            __import__(target)
        except RuntimeError as exc:
            check(
                "V1 execution path disabled" in str(exc),
                f"unexpected error for {target}: {exc}",
            )
        else:
            raise AssertionError(f"{target} import was not blocked")
    check(not loaded_v1(), f"V1 leaked into sys.modules: {loaded_v1()}")
    try:
        socket.getaddrinfo("real-platform.example", 443)
    except RuntimeError as exc:
        check("Network restricted" in str(exc), f"unexpected network error: {exc}")
    else:
        raise AssertionError("network resolution was not blocked")
"""
    for optimized in (False, True):
        _run_isolated_python(cold_start_script, optimized=optimized)

    preloaded_boundary_script = """
import socket
import sys
import httpx
import app.agent
import app.agent.service
from evals.v2_dialogue_model import _model_runtime_guard

def check(condition, message):
    if not condition:
        raise AssertionError(message)

cached_pkg = sys.modules["app.agent"]
cached_svc = sys.modules["app.agent.service"]
with _model_runtime_guard(httpx.URL("https://allowed.invalid/v1/chat/completions")):
    check(sys.modules.get("app.agent") is cached_pkg, "app.agent cleared")
    check(sys.modules.get("app.agent.service") is cached_svc, "app.agent.service cleared")
    check(getattr(cached_pkg, "service", None) is cached_svc, "V1 parent package mutated")
    check(__import__("app.agent.service", fromlist=["execute"]) is cached_svc, "cached module replaced")
    try:
        __import__("evals.run_dialogues")
    except RuntimeError as exc:
        check("V1 execution path disabled" in str(exc), f"unexpected error: {exc}")
    else:
        raise AssertionError("uncached evals.run_dialogues import was not blocked")
    try:
        socket.getaddrinfo("real-platform.example", 443)
    except RuntimeError as exc:
        check("Network restricted" in str(exc), f"unexpected network error: {exc}")
    else:
        raise AssertionError("network resolution was not blocked")
check(sys.modules.get("app.agent") is cached_pkg, "app.agent mutated after exit")
check(sys.modules.get("app.agent.service") is cached_svc, "app.agent.service mutated after exit")
"""
    _run_isolated_python(preloaded_boundary_script)

    run_model_cold_start_script = """
import os
import socket
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import httpx
from evals import v2_dialogue_model
from evals.v2_dialogue_model import run_model_case

def check(condition, message):
    if not condition:
        raise AssertionError(message)

def loaded_v1():
    return sorted(
        name
        for name in sys.modules
        if name == "app.agent"
        or name.startswith("app.agent.")
        or name == "evals.run_dialogues"
    )

check(not loaded_v1(), f"V1 unexpectedly preloaded: {loaded_v1()}")
v2_dialogue_model.assert_model_case = lambda _c, _t: None
os.environ["RENT_AGENT_MODEL_PROVIDER"] = "openai"
os.environ["RENT_AGENT_MODEL_URL"] = "https://allowed.invalid/v1"
os.environ["RENT_AGENT_MODEL_NAME"] = "mock-openai"
os.environ["RENT_AGENT_MODEL_KEY"] = "sk-net-secret"
sse_body = (
    b'data: {"id":"chatcmpl-test","model":"mock-model","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":null}]}\\n\\n'
    b'data: {"id":"chatcmpl-test","model":"mock-model","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\\n\\n'
    b"data: [DONE]\\n\\n"
)

def probing_handler(_request: httpx.Request) -> httpx.Response:
    try:
        socket.getaddrinfo("real-platform.example", 443)
    except RuntimeError as exc:
        check("Network restricted" in str(exc), f"unexpected network error: {exc}")
    else:
        raise AssertionError("network resolution was not blocked")
    for target in ("app.agent.service", "evals.run_dialogues"):
        try:
            __import__(target)
        except RuntimeError as exc:
            check(
                "V1 execution path disabled" in str(exc),
                f"unexpected error for {target}: {exc}",
            )
        else:
            raise AssertionError(f"{target} import was not blocked")
    check(not loaded_v1(), f"V1 leaked into sys.modules: {loaded_v1()}")
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream; charset=utf-8"},
        content=sse_body,
    )

with TemporaryDirectory() as tmpdir:
    report = run_model_case(
        "core-05",
        Path(tmpdir) / "net",
        transport=httpx.MockTransport(probing_handler),
        _env_file=None,
    )
    check(report["passed"] is True, f"run_model_case failed: {report}")
check(not loaded_v1(), f"V1 leaked after run_model_case: {loaded_v1()}")
"""
    _run_isolated_python(run_model_cold_start_script)


def test_judge_failure_fails_nonzero_without_reply_echo(tmp_path, monkeypatch):
    from evals import v2_dialogue_model
    from evals.v2_dialogue_model import run_model_case

    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://mock-judge.invalid/v1")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "mock-openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-judge-secret")

    secret_reply = "SECRET_MODEL_REPLY_TEXT_DO_NOT_ECHO"
    transport = httpx.MockTransport(
        lambda _r: httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=_openai_sse(content=secret_reply),
        )
    )

    real_failed = run_model_case(
        "core-05", tmp_path / "real-judge-fail", transport=transport, _env_file=None
    )
    assert real_failed["passed"] is False
    assert real_failed["failure"]["error_code"] == "judge_failed"
    assert secret_reply not in json.dumps(real_failed, ensure_ascii=False)

    monkeypatch.setattr(
        v2_dialogue_model,
        "assert_model_case",
        lambda c, t: (_ for _ in ()).throw(
            AssertionError((f"{c} turn 1", "false claim", secret_reply))
        ),
    )
    failed = run_model_case(
        "core-05", tmp_path / "judge-fail", transport=transport, _env_file=None
    )
    assert failed["passed"] is False
    assert failed["failure"]["error_code"] == "judge_failed"
    assert secret_reply not in json.dumps(failed, ensure_ascii=False)

    # Cold-start CLI rejects missing --mode/--case with exit code 2 without reading .env.
    cli = subprocess.run(
        [
            sys.executable,
            "-E",
            "-s",
            "-m",
            "evals.v2_dialogue_model",
            "--out",
            str(tmp_path),
        ],
        cwd=BACKEND_ROOT,
        capture_output=True,
        text=True,
    )
    assert cli.returncode == 2


def test_runtime_config_bounds_timeout_output_budget_and_rejects_bad_url(monkeypatch):
    from evals.v2_dialogue_model import (
        MAX_EVAL_OUTPUT_TOKENS,
        MAX_MODEL_REQUEST_TIMEOUT_SECONDS,
        _resolve_model_runtime_config,
    )

    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "anthropic")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://api.example.invalid")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "claude-test")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-ant-test-key")
    monkeypatch.setenv("RENT_AGENT_MODEL_TIMEOUT_SECONDS", "300")
    monkeypatch.setenv("RENT_AGENT_OUTPUT_TOKENS", "16384")
    monkeypatch.setenv("RENT_AGENT_CONTEXT_TOKENS", "64000")

    _, provider_cfg, budget, expected_url = _resolve_model_runtime_config(
        _env_file=None
    )
    assert provider_cfg.max_retries == 0
    assert provider_cfg.timeout_seconds == MAX_MODEL_REQUEST_TIMEOUT_SECONDS
    assert budget.output_tokens == MAX_EVAL_OUTPUT_TOKENS
    assert budget.context_tokens == 64_000
    assert str(expected_url) == "https://api.example.invalid/v1/messages"

    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "ftp://bad.invalid/v1")
    with pytest.raises(ValueError, match="invalid_model_url"):
        _resolve_model_runtime_config(_env_file=None)

    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://example.invalid:abc/v1")
    with pytest.raises(ValueError, match="invalid_model_url"):
        _resolve_model_runtime_config(_env_file=None)


def test_invalid_model_url_cli_exits_nonzero_with_zero_http_and_redacts(
    tmp_path, monkeypatch, capsys, caplog
):
    from evals.v2_dialogue_model import main

    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv(
        "RENT_AGENT_MODEL_URL",
        "https://user:pw@example.invalid:abc/v1?tok=SYNTHETIC_URL_SECRET",
    )
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "SYNTHETIC_BAD_URL_MODEL")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-bad-url-secret")

    def fail_if_http_called(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("HTTP transport must not be called for invalid_model_url")

    monkeypatch.setattr(httpx.Client, "send", fail_if_http_called)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", fail_if_http_called)

    out = tmp_path / "invalid-url-out"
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
    with caplog.at_level(logging.DEBUG), pytest.raises(SystemExit) as err:
        main()
    assert err.value.code != 0

    captured = capsys.readouterr()
    evidence_text = (out / "evidence.json").read_text(encoding="utf-8")
    evidence = json.loads(evidence_text)
    assert len(evidence) == 1
    report = evidence[0]
    assert report["passed"] is False
    assert report["http_calls"] == 0
    assert report["usage"] is None
    assert report["usage_status"] == "not_called"
    assert report["failure"]["stage"] == "config"
    assert report["failure"]["error_code"] == "invalid_model_url"
    for blob in (captured.out, captured.err, caplog.text, evidence_text):
        for forbidden in (
            "example.invalid",
            "user:pw",
            "SYNTHETIC_",
            "sk-bad-url-secret",
            "InvalidURL",
        ):
            assert forbidden not in blob


def test_summarize_assistant_usage_handles_invalid_usage_without_dropping_valid():
    from evals.v2_dialogue_model import _summarize_assistant_usage

    assert _summarize_assistant_usage(
        [{"usage": {"total_tokens": "bad"}}], http_calls=1
    ) == (None, "missing")
    assert _summarize_assistant_usage(
        [
            {"usage": "bad"},
            {"usage": {"input_tokens": -1, "output_tokens": 1, "total_tokens": 0}},
        ],
        http_calls=2,
    ) == (None, "missing")
    assert _summarize_assistant_usage(
        [
            {"usage": {"total_tokens": "bad"}},
            {"usage": {"input_tokens": 12, "output_tokens": 8, "total_tokens": 20}},
        ],
        http_calls=2,
    ) == (
        {
            "input_tokens": 12,
            "output_tokens": 8,
            "total_tokens": 20,
            "cache_read_tokens": None,
            "cache_write_tokens": None,
        },
        "partial",
    )


def test_unknown_tool_and_dynamic_markers_redacted_in_evidence_stdout_and_logs(
    tmp_path, monkeypatch, capsys, caplog
):
    from evals.v2_dialogue_model import (
        _failure_report,
        _whitelist_turn,
        main,
    )

    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "SYNTHETIC_MODEL_NAME_MARKER")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-SYNTHETIC_KEY_MARKER")

    call_num = 0

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            nonlocal call_num
            call_num += 1
            length = int(self.headers.get("content-length", "0"))
            self.rfile.read(length)
            if call_num == 1:
                payload = _openai_sse(
                    tool_calls=[("t", "SYNTHETIC_PRIVATE_MARKER", {})],
                )
            else:
                payload = _openai_sse(content="好的，已收到您的租房条件。")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv(
            "RENT_AGENT_MODEL_URL",
            f"http://127.0.0.1:{server.server_port}/v1?tok=SYNTHETIC_URL_TOKEN",
        )
        out = tmp_path / "unknown-tool-out"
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
        with caplog.at_level(logging.DEBUG), pytest.raises(SystemExit) as err:
            main()
        assert err.value.code != 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert call_num == 7
    captured = capsys.readouterr()
    evidence_text = (out / "evidence.json").read_text(encoding="utf-8")
    evidence = json.loads(evidence_text)
    assert len(evidence) == 1
    report = evidence[0]
    assert report["passed"] is False
    assert report["model_name"] == "configured"
    assert report["failure"]["stage"] == "judge"
    assert report["failure"]["error_code"] == "judge_failed"
    assert (
        report["failure"]["judge_location"]
        == "core-05 turn 1: unexpected write or non-completed trace"
    )
    assert report["turns"][0]["tools"] == ["unknown_tool"]
    for blob in (captured.out, captured.err, caplog.text, evidence_text):
        for forbidden in (
            "SYNTHETIC_PRIVATE_MARKER",
            "SYNTHETIC_MODEL_NAME_MARKER",
            "SYNTHETIC_KEY_MARKER",
            "SYNTHETIC_URL_TOKEN",
            "好的，已收到您的租房条件",
        ):
            assert forbidden not in blob

    # Closed allowlists normalize arbitrary dynamic error/status/tool strings.
    sanitized_turn = _whitelist_turn(
        {
            "turn": 1,
            "decision": "SYNTHETIC_DECISION",
            "task_status": "SYNTHETIC_STATUS",
            "pending": "SYNTHETIC_PENDING_TOOL",
            "new_traces": [
                {"tool": "SYNTHETIC_TRACE_TOOL", "scope": "SYNTHETIC_SCOPE"}
            ],
            "approvals": [
                {"tool": "SYNTHETIC_APP_TOOL", "status": "SYNTHETIC_APP_STATUS"}
            ],
            "model_calls": 1,
            "db": {"budget": 4000, "listings": [], "memories": [], "appointments": 0},
        },
        (),
    )
    assert sanitized_turn["decision"] == "unknown"
    assert sanitized_turn["task_status"] == "unknown"
    assert sanitized_turn["pending"] == "unknown_tool"
    assert sanitized_turn["tools"] == ["unknown_tool"]
    assert sanitized_turn["approvals"] == [
        {"tool": "unknown_tool", "status": "unknown"}
    ]

    sanitized_failure = _failure_report(
        case="core-05",
        stage="SYNTHETIC_STAGE",
        error_code="SYNTHETIC_ERROR_CODE",
        max_http_calls=5,
        model_provider="SYNTHETIC_PROVIDER",
        model_name="SYNTHETIC_MODEL_NAME",
        task_status="SYNTHETIC_TASK_STATUS",
    )
    serialized_failure = json.dumps(sanitized_failure, ensure_ascii=False)
    assert "SYNTHETIC_" not in serialized_failure
    assert sanitized_failure["model_provider"] is None
    assert sanitized_failure["model_name"] == "configured"
    assert sanitized_failure["failure"]["stage"] == "execution"
    assert sanitized_failure["failure"]["error_code"] == "model_error"
    assert sanitized_failure["failure"]["task_status"] == "unknown"


def test_failure_report_uses_unassessed_fallback_and_cli_stays_redacted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from app.rental_agent.model_config import V2ModelSettings
    from evals import v2_dialogue_model
    from evals.v2_dialogue_evidence import fallback_unassessed_assessment
    from evals.v2_dialogue_offline import DialogueTurnFailure

    sensitive_marker = "sk-secret-leak-999"

    def raise_assessment(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError(f"assessment crashed {sensitive_marker}")

    monkeypatch.setattr(v2_dialogue_model, "assess_dialogue_case", raise_assessment)
    turns = [
        {
            "turn": 1,
            "task_status": "failed",
            "new_traces": [
                {"tool": "search_listings", "scope": "workspace", "matches": []}
            ],
            "db": {"budget": 4500, "listings": [], "memories": []},
        }
    ]

    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://mock-assessment.invalid/v1")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "mock-model")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", sensitive_marker)
    monkeypatch.setattr(
        v2_dialogue_model,
        "V2ModelSettings",
        lambda: V2ModelSettings(_env_file=None),
    )

    def fail_execution(case: str, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise DialogueTurnFailure(
            case=case,
            stage="http",
            failed_turn=1,
            error_code="http_500",
            http_status=500,
            turns=turns,
        )

    monkeypatch.setattr(v2_dialogue_model, "execute_v2_case", fail_execution)
    out_dir = tmp_path / "model-cli-failure"
    monkeypatch.setattr(
        "sys.argv",
        [
            "v2_dialogue_model",
            "--mode",
            "model",
            "--case",
            "core-05",
            "--out",
            str(out_dir),
        ],
    )

    with pytest.raises(SystemExit) as exit_info:
        v2_dialogue_model.main()

    assert exit_info.value.code == 1
    reports = json.loads((out_dir / "evidence.json").read_text(encoding="utf-8"))
    report = reports[0]
    assert report["passed"] is False
    assert report["failure"]["stage"] == "http"
    assert report["failure"]["error_code"] == "http_error"
    assert report["failure"]["failed_turn"] == 1
    assert report["failure"]["http_status"] == 500
    assert report["turns"][0]["turn"] == 1
    assert report["turns"][0]["tools"] == ["search_listings:workspace"]
    assert report["assessment"] == fallback_unassessed_assessment(
        expected_turns=len(INPUTS["core-05"])
    )
    cli_output = capsys.readouterr()
    evidence_text = (out_dir / "evidence.json").read_text(encoding="utf-8")
    assert sensitive_marker not in cli_output.out + cli_output.err + evidence_text


@pytest.mark.parametrize(
    ("exc", "expected_location"),
    [
        (KeyError("SYNTHETIC_MISSING_FIELD"), "judge_exception:KeyError"),
        (TypeError("SYNTHETIC_TYPE_MISMATCH"), "judge_exception:TypeError"),
        (ValueError("SYNTHETIC_BAD_VALUE"), "judge_exception:ValueError"),
        (
            AssertionError(
                ("core-05 turn 1", "SYNTHETIC_DIAG_TAG", "SYNTHETIC_DETAIL")
            ),
            "core-05 turn 1: assertion_failed",
        ),
        (AssertionError("SYNTHETIC_BARE_TAG"), "assertion_failed"),
    ],
)
def test_judge_non_assertion_and_unknown_tag_errors_exit_nonzero_and_redact(
    tmp_path, monkeypatch, capsys, caplog, exc, expected_location
):
    from evals import v2_dialogue_model
    from evals.v2_dialogue_model import main

    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "SYNTHETIC_MODEL_CFG")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-judge-exc-secret")

    def boom(_case: str, _turns: list[dict[str, Any]]) -> None:
        raise exc

    monkeypatch.setattr(v2_dialogue_model, "assert_model_case", boom)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("content-length", "0"))
            self.rfile.read(length)
            payload = _openai_sse(content="ok")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv(
            "RENT_AGENT_MODEL_URL",
            f"http://127.0.0.1:{server.server_port}/v1?secret=SYNTHETIC_URL",
        )
        out = tmp_path / "judge-exc-out"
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
        with caplog.at_level(logging.DEBUG), pytest.raises(SystemExit) as err:
            main()
        assert err.value.code != 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    captured = capsys.readouterr()
    evidence_text = (out / "evidence.json").read_text(encoding="utf-8")
    evidence = json.loads(evidence_text)
    report = evidence[0]
    assert report["passed"] is False
    assert report["failure"]["stage"] == "judge"
    assert report["failure"]["error_code"] == (
        "judge_failed" if isinstance(exc, AssertionError) else "judge_error"
    )
    assert report["failure"]["judge_location"] == expected_location
    for blob in (captured.out, captured.err, caplog.text, evidence_text):
        assert "SYNTHETIC_" not in blob
        assert "sk-judge-exc-secret" not in blob


def test_mixed_08_wrong_approval_stops_before_posting_decision_and_preserves_offline(
    tmp_path, monkeypatch, capsys, caplog
):
    from fastapi.testclient import TestClient

    from evals.v2_dialogue_model import run_model_case
    from evals.v2_dialogue_offline import run_case

    # Offline output stays unchanged (no trace status added in offline mode).
    offline_report = run_case("mixed-08", tmp_path / "offline-mixed")
    assert offline_report["passed"] is True
    assert all(
        "status" not in tr
        for turn in offline_report["turns"]
        for tr in turn["new_traces"]
    )

    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://mock-bad-approval.invalid/v1")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "SYNTHETIC_BAD_APPROVAL_MODEL")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-bad-approval-secret")

    posted_paths: list[str] = []
    orig_post = TestClient.post

    def spy_post(self: TestClient, url: str, *args: Any, **kwargs: Any) -> Any:
        posted_paths.append(str(url))
        return orig_post(self, url, *args, **kwargs)

    monkeypatch.setattr(TestClient, "post", spy_post)

    # Real wrong-approval counterexample: Turn 2 proposes update_workspace_preferences
    # with wrong budget 9999 instead of save_external_candidate for 西兴里开间.
    def wrong_approval_handler(request: httpx.Request) -> httpx.Response:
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
                ],
            )
        elif user == INPUTS["mixed-08"][0] and results:
            body = _openai_sse(content="查到平台房源西兴里开间。")
        elif user == INPUTS["mixed-08"][1] and not results:
            body = _openai_sse(
                tool_calls=[
                    (
                        "call_bad_write",
                        "update_workspace_preferences",
                        {"max_monthly_rent_cny": 9999},
                    )
                ],
            )
        else:
            body = _openai_sse(
                content="SYNTHETIC_POST_DECISION_REPLY_SHOULD_NOT_HAPPEN"
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=body,
        )

    with caplog.at_level(logging.DEBUG):
        report = run_model_case(
            "mixed-08",
            tmp_path / "wrong-approval",
            transport=httpx.MockTransport(wrong_approval_handler),
            _env_file=None,
        )

    assert report["passed"] is False
    assert report["failure"]["stage"] == "judge"
    assert report["failure"]["error_code"] == "judge_failed"
    assert report["failure"]["failed_turn"] == 3
    assert report["http_calls"] == 3
    assert not any(
        "/approvals/" in path and path.endswith("/decision") for path in posted_paths
    )
    assert len(report["turns"]) == 2
    assert report["turns"][1]["pending"] == "update_workspace_preferences"

    captured = capsys.readouterr()
    serialized = json.dumps(report, ensure_ascii=False)
    for blob in (captured.out, captured.err, caplog.text, serialized):
        assert "SYNTHETIC_" not in blob
        assert "sk-bad-approval-secret" not in blob
        assert "mock-bad-approval.invalid" not in blob


def test_mixed_08_decision_validator_exception_stops_before_post_and_redacts(
    tmp_path, monkeypatch
):
    from fastapi.testclient import TestClient

    from evals import v2_dialogue_judge
    from evals.v2_dialogue_model import run_model_case

    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://mock-bad-val.invalid/v1")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "SYNTHETIC_MODEL_VAL")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-bad-val-secret")

    seen_calls: list[tuple[str, int, str, str]] = []

    def bad_validator(
        case: str, turns: list[dict[str, Any]], card: dict[str, Any], decision: str
    ) -> None:
        seen_calls.append((case, len(turns), str(card.get("tool_name")), decision))
        raise KeyError("SYNTHETIC_VALIDATOR_MISSING_KEY")

    monkeypatch.setattr(
        v2_dialogue_judge, "validate_model_decision", bad_validator, raising=False
    )

    posted_paths: list[str] = []
    orig_post = TestClient.post

    def spy_post(self: TestClient, url: str, *args: Any, **kwargs: Any) -> Any:
        posted_paths.append(str(url))
        return orig_post(self, url, *args, **kwargs)

    monkeypatch.setattr(TestClient, "post", spy_post)

    report = run_model_case(
        "mixed-08",
        tmp_path / "validator-exc",
        transport=_mixed_08_transport(),
        _env_file=None,
    )

    assert len(seen_calls) == 1
    assert seen_calls[0] == ("mixed-08", 2, "save_external_candidate", "reject")
    assert report["passed"] is False
    assert report["failure"]["stage"] == "judge"
    assert report["failure"]["error_code"] == "judge_error"
    assert report["failure"]["failed_turn"] == 3
    assert report["failure"]["judge_location"] == "judge_exception:KeyError"
    assert not any(
        "/approvals/" in path and path.endswith("/decision") for path in posted_paths
    )
    assert "SYNTHETIC_" not in json.dumps(report, ensure_ascii=False)


def _serve_mock_handler(handler_fn):
    """Wrap an httpx.MockTransport-style handler in a local loopback HTTP server."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("content-length", "0"))
            body_bytes = self.rfile.read(length)
            req = httpx.Request(
                "POST",
                "https://mock-cli.invalid/v1/chat/completions",
                content=body_bytes,
            )
            resp = handler_fn(req)
            content = resp.read()
            self.send_response(resp.status_code)
            for k, v in resp.headers.items():
                if k.lower() not in ("transfer-encoding", "content-length"):
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def test_execute_v2_case_capture_trace_default_false_and_true_sql_events(tmp_path):
    from evals.v2_dialogue_evidence import ObservedModelProvider
    from evals.v2_dialogue_offline import OfflineModel, execute_v2_case

    plain = execute_v2_case(
        "mixed-08",
        tmp_path / "plain",
        model_provider=OfflineModel("mixed-08"),
    )
    assert all(
        "request_start" not in t and "request_end" not in t and "tool_events" not in t
        for t in plain["turns"]
    )
    # Pending card and approvals expose tool_call_id and trigger_message_id.
    assert plain["turns"][1]["pending_card"]["tool_call_id"] == "offline_3_0"
    assert isinstance(plain["turns"][1]["pending_card"]["trigger_message_id"], int)
    assert plain["turns"][2]["approvals"][0]["tool_call_id"] == "offline_3_0"
    assert isinstance(plain["turns"][2]["approvals"][0]["trigger_message_id"], int)

    observed = ObservedModelProvider(OfflineModel("mixed-08"), is_offline_fixture=True)
    traced = execute_v2_case(
        "mixed-08",
        tmp_path / "traced",
        model_provider=observed,
        call_counter=lambda: observed.call_count,
        include_trace_status=True,
        capture_trace=True,
    )
    turns = traced["turns"]
    assert len(turns) == 6
    for idx, turn in enumerate(turns):
        assert isinstance(turn["request_start"], int)
        assert isinstance(turn["request_end"], int)
        assert turn["request_start"] >= 0
        assert turn["request_end"] >= turn["request_start"]
        if idx > 0:
            assert turn["request_start"] == turns[idx - 1]["request_end"]
        sliced = observed.records[turn["request_start"] : turn["request_end"]]
        assert len(sliced) == turn["request_end"] - turn["request_start"]
        assert isinstance(turn["tool_events"], list)

    assert turns[-1]["request_end"] == len(observed.records)
    first_event = turns[0]["tool_events"][0]
    assert set(first_event) == {
        "tool_call_id",
        "tool_name",
        "batch_message_id",
        "call_index",
        "completion_order",
        "duration_ms",
        "status",
        "details",
        "structured",
    }
    assert first_event["tool_call_id"] == "offline_1_0"
    assert first_event["tool_name"] == "search_listings"
    assert isinstance(first_event["batch_message_id"], int)
    assert first_event["call_index"] == 0
    assert first_event["completion_order"] == 1
    assert isinstance(first_event["duration_ms"], int)
    assert isinstance(first_event["details"], dict)
    assert isinstance(first_event["structured"], dict)
    rejected_event = next(
        ev for ev in turns[2]["tool_events"] if ev["tool_call_id"] == "offline_3_0"
    )
    assert rejected_event["status"] == "rejected"


def test_tool_event_status_requires_matching_persisted_boolean_receipt(tmp_path):
    import sqlite3

    from evals.v2_dialogue_offline import _read_tool_events

    db = tmp_path / "tool-events.sqlite3"
    rows = [
        (
            "call_ok",
            "search_listings",
            False,
            False,
        ),
        (
            "call_failed",
            "compare_listings",
            True,
            True,
        ),
        (
            "call_string_bool",
            "search_listings",
            False,
            "false",
        ),
        (
            "call_mismatch",
            "search_listings",
            False,
            False,
        ),
    ]
    with sqlite3.connect(db) as conn:
        conn.execute(
            """
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY,
                session_id TEXT,
                role TEXT,
                content_json TEXT,
                meta_json TEXT,
                details_json TEXT,
                structured_json TEXT
            )
            """
        )
        for row_id, (call_id, tool_name, content_error, details_error) in enumerate(
            rows, start=1
        ):
            details_call_id = (
                "different_call" if call_id == "call_mismatch" else call_id
            )
            content = [
                {
                    "type": "tool_result",
                    "tool_call_id": call_id,
                    "name": tool_name,
                    "is_error": content_error,
                }
            ]
            details = {
                "tool_call_id": details_call_id,
                "tool_name": tool_name,
                "is_error": details_error,
            }
            conn.execute(
                """
                INSERT INTO messages
                    (id, session_id, role, content_json, meta_json, details_json)
                VALUES (?, 'session-1', 'tool_result', ?, ?, ?)
                """,
                (
                    row_id,
                    json.dumps(content),
                    json.dumps({"batch_message_id": 50 + row_id}),
                    json.dumps(details),
                ),
            )

    events, _ = _read_tool_events(db, "session-1", after_message_id=0)
    assert [event["status"] for event in events] == [
        "completed",
        "failed",
        None,
        None,
    ]


def test_model_cli_wires_observed_provider_diagnostics_and_markdown(
    tmp_path, monkeypatch, capsys
):
    from evals import v2_dialogue_diagnostics
    from evals.v2_dialogue_evidence import ObservedModelProvider
    from evals.v2_dialogue_model import main

    seen_calls: list[dict[str, Any]] = []
    rendered_inputs: list[dict[str, Any]] = []

    def fake_build(
        *,
        case: str,
        turns: list[dict[str, Any]],
        provider: ObservedModelProvider | None,
        report: dict[str, Any],
    ) -> dict[str, Any]:
        seen_calls.append(
            {
                "case": case,
                "turns": turns,
                "provider": provider,
                "report": report,
            }
        )
        return {
            "case": case,
            "mode": "model",
            "status": "ok",
            "turn_count": len(turns),
            "record_count": len(provider.records) if provider is not None else 0,
        }

    def fake_render(diagnostics: dict[str, Any]) -> str:
        rendered_inputs.append(diagnostics)
        return f"## Model Case: {diagnostics['case']}\n- records: {diagnostics['record_count']}\n"

    monkeypatch.setattr(
        v2_dialogue_diagnostics, "build_model_diagnostics", fake_build, raising=False
    )
    monkeypatch.setattr(
        v2_dialogue_diagnostics, "render_model_diagnostics", fake_render, raising=False
    )

    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "SYNTHETIC_CLI_MODEL")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-cli-diag-secret")

    payloads: list[dict[str, Any]] = []
    mock_transport = _core_05_transport(payloads, include_usage=True)
    server, thread = _serve_mock_handler(lambda req: mock_transport.handle_request(req))
    try:
        monkeypatch.setenv(
            "RENT_AGENT_MODEL_URL",
            f"http://127.0.0.1:{server.server_port}/v1?secret=SYNTHETIC_CLI_URL",
        )
        out = tmp_path / "cli-diag-pass"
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
        main()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    captured = capsys.readouterr()
    assert "core-05: PASS" in captured.out
    assert len(seen_calls) == 1
    call = seen_calls[0]
    assert call["case"] == "core-05"
    provider = call["provider"]
    assert isinstance(provider, ObservedModelProvider)
    assert provider._is_offline_fixture is False
    assert len(provider.records) == 11
    assert "diagnostics" not in call["report"]
    raw_turns = call["turns"]
    assert len(raw_turns) == 6
    assert raw_turns[0]["request_start"] == 0
    assert raw_turns[0]["request_end"] == 2
    assert raw_turns[-1]["request_end"] == 11
    assert len(raw_turns[0]["tool_events"]) == 2

    evidence_text = (out / "evidence.json").read_text(encoding="utf-8")
    evidence = json.loads(evidence_text)
    assert len(evidence) == 1
    assert evidence[0]["passed"] is True
    assert evidence[0]["diagnostics"] == {
        "case": "core-05",
        "mode": "model",
        "status": "ok",
        "turn_count": 6,
        "record_count": 11,
    }
    md_text = (out / "diagnostics.md").read_text(encoding="utf-8")
    assert "## Model Case: core-05" in md_text
    assert "- records: 11" in md_text
    assert len(rendered_inputs) == 1
    for blob in (evidence_text, md_text, captured.out, captured.err):
        assert "tool_events" not in blob
        assert "SYNTHETIC_CLI_" not in blob
        assert "sk-cli-diag-secret" not in blob


def test_model_cli_parallel_out_of_order_tool_events_and_no_raw_leak(
    tmp_path, monkeypatch
):
    from dataclasses import replace
    from time import sleep

    from app.rental_agent import search as rental_search
    from evals import v2_dialogue_diagnostics
    from evals.v2_dialogue_model import main

    seen_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        v2_dialogue_diagnostics,
        "build_model_diagnostics",
        lambda *, case, turns, provider, report: (
            seen_calls.append({"case": case, "turns": turns, "provider": provider})
            or {"case": case, "status": "ok"}
        ),
        raising=False,
    )
    monkeypatch.setattr(
        v2_dialogue_diagnostics,
        "render_model_diagnostics",
        lambda diagnostics: f"# {diagnostics['case']}\n",
        raising=False,
    )

    orig_build = rental_search.build_search_listings_tool

    def delayed_workspace_search_tool(**kwargs: Any):
        spec = orig_build(**kwargs)
        orig_handler = spec.contextual_handler
        assert orig_handler is not None

        def wrapped_handler(raw_args: dict[str, object], context: Any):
            if raw_args.get("scope") == "workspace":
                sleep(0.15)
            return orig_handler(raw_args, context)

        return replace(spec, contextual_handler=wrapped_handler)

    monkeypatch.setattr(
        rental_search, "build_search_listings_tool", delayed_workspace_search_tool
    )
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "SYNTHETIC_PARALLEL_MODEL")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-parallel-secret")

    mock_transport = _core_05_transport([], include_usage=True)
    server, thread = _serve_mock_handler(lambda req: mock_transport.handle_request(req))
    try:
        monkeypatch.setenv(
            "RENT_AGENT_MODEL_URL", f"http://127.0.0.1:{server.server_port}/v1"
        )
        out = tmp_path / "cli-parallel-ooo"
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
        main()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    evidence_text = (out / "evidence.json").read_text(encoding="utf-8")
    evidence = json.loads(evidence_text)
    assert evidence[0]["passed"] is True
    events = seen_calls[0]["turns"][0]["tool_events"]
    assert len(events) == 2
    assert events[0]["batch_message_id"] == events[1]["batch_message_id"]
    assert isinstance(events[0]["batch_message_id"], int)
    assert events[0]["tool_call_id"] == "call_pf_1"
    assert events[0]["call_index"] == 1
    assert events[0]["completion_order"] == 1
    assert events[1]["tool_call_id"] == "call_ws_1"
    assert events[1]["call_index"] == 0
    assert events[1]["completion_order"] == 2
    assert events[0]["details"]["scope"] == "platform"
    assert events[1]["details"]["scope"] == "workspace"
    for forbidden in ("call_pf_1", "call_ws_1", "tool_events", "sk-parallel-secret"):
        assert forbidden not in evidence_text


def test_model_timeout_and_http_failure_preserve_last_step_and_diagnostics_error_preserves_failure(
    tmp_path, monkeypatch, capsys, caplog
):
    from time import sleep

    from evals import v2_dialogue_diagnostics, v2_dialogue_model
    from evals.v2_dialogue_model import main, run_model_case

    captured_diags: list[dict[str, Any]] = []
    monkeypatch.setattr(
        v2_dialogue_diagnostics,
        "build_model_diagnostics",
        lambda *, case, turns, provider, report: (
            captured_diags.append(
                {
                    "case": case,
                    "turns": turns,
                    "provider": provider,
                    "report": report,
                }
            )
            or {"case": case, "captured_turns": len(turns)}
        ),
        raising=False,
    )
    monkeypatch.setattr(
        v2_dialogue_diagnostics,
        "render_model_diagnostics",
        lambda d: f"# {d['case']} ({d['captured_turns']})\n",
        raising=False,
    )

    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://mock-timeout.invalid/v1")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "SYNTHETIC_TIMEOUT_MODEL")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-timeout-secret")

    # Timeout during Turn 2 after making 1 tool-call request + executing workspace search.
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        messages = payload["messages"]
        user = _last_user_text(messages)
        results = _tool_results_after_user(messages)
        if user == INPUTS["core-05"][0] and not results:
            body = _openai_sse(
                tool_calls=[
                    (
                        "call_ws_1",
                        "search_listings",
                        {"scope": "workspace", "max_monthly_rent_cny": 4500},
                    ),
                    (
                        "call_pf_1",
                        "search_listings",
                        {"scope": "platform", "max_monthly_rent_cny": 4500},
                    ),
                ]
            )
        elif user == INPUTS["core-05"][0] and results:
            body = _openai_sse(content="安静优先为软偏好，噪声仍需核实。")
        elif user == INPUTS["core-05"][1] and not results:
            body = _openai_sse(
                tool_calls=[
                    (
                        "call_ws_timeout",
                        "search_listings",
                        {"scope": "workspace", "max_monthly_rent_cny": 4500},
                    )
                ]
            )
        else:
            sleep(0.8)
            body = _openai_sse(content="late")
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=body,
        )

    timeout_report = run_model_case(
        "core-05",
        tmp_path / "timeout-case",
        transport=httpx.MockTransport(timeout_handler),
        turn_timeout_seconds=0.3,
        _env_file=None,
    )
    assert timeout_report["passed"] is False
    assert timeout_report["failure"]["stage"] == "timeout"
    assert timeout_report["failure"]["error_code"] == "turn_timeout"
    assert timeout_report["failure"]["failed_turn"] == 2
    assert len(timeout_report["turns"]) == 1
    assert len(captured_diags) == 1
    diag_turns = captured_diags[0]["turns"]
    assert len(diag_turns) == 2
    assert diag_turns[1]["turn"] == 2
    assert diag_turns[1]["request_start"] == 2
    assert diag_turns[1]["request_end"] >= 3
    assert any(
        ev["tool_call_id"] == "call_ws_timeout" for ev in diag_turns[1]["tool_events"]
    )
    assert len(captured_diags[0]["provider"].records) >= 3

    # CLI HTTP failure + exploding diagnostics must preserve original failure and redact secrets.
    def exploding_diag(**_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError(
            "SYNTHETIC_DIAG_BOOM sk-diag-secret https://diag-leak.invalid"
        )

    monkeypatch.setattr(
        v2_dialogue_diagnostics,
        "build_model_diagnostics",
        exploding_diag,
        raising=False,
    )

    call_num = 0

    def fail_on_second_handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_num
        call_num += 1
        if call_num == 1:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream; charset=utf-8"},
                content=_openai_sse(content="turn1"),
            )
        return httpx.Response(
            502,
            json={"error": {"message": "SYNTHETIC_UPSTREAM_SECRET"}},
        )

    server, thread = _serve_mock_handler(fail_on_second_handler)
    try:
        monkeypatch.setenv(
            "RENT_AGENT_MODEL_URL", f"http://127.0.0.1:{server.server_port}/v1"
        )
        out = tmp_path / "cli-diag-boom"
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
        with caplog.at_level(logging.DEBUG), pytest.raises(SystemExit) as err:
            main()
        assert err.value.code == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    captured = capsys.readouterr()
    evidence_text = (out / "evidence.json").read_text(encoding="utf-8")
    md_text = (out / "diagnostics.md").read_text(encoding="utf-8")
    evidence = json.loads(evidence_text)
    assert evidence[0]["passed"] is False
    assert evidence[0]["failure"]["stage"] == "task"
    assert evidence[0]["failure"]["error_code"] == "upstream_http_error"
    assert evidence[0]["failure"]["failed_turn"] == 2
    assert evidence[0]["diagnostics"]["status"] == "diagnostics_error"
    for blob in (captured.out, captured.err, caplog.text, evidence_text, md_text):
        for forbidden in (
            "SYNTHETIC_DIAG_BOOM",
            "sk-diag-secret",
            "diag-leak.invalid",
            "SYNTHETIC_UPSTREAM_SECRET",
            "sk-timeout-secret",
        ):
            assert forbidden not in blob

    # Config failure calls build_model_diagnostics with provider=None and turns=[].
    config_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        v2_dialogue_diagnostics,
        "build_model_diagnostics",
        lambda *, case, turns, provider, report: (
            config_calls.append(
                {"case": case, "turns": turns, "provider": provider, "report": report}
            )
            or {"case": case, "status": "config_missing"}
        ),
        raising=False,
    )
    monkeypatch.delenv("RENT_AGENT_MODEL_KEY", raising=False)
    monkeypatch.delenv("RENT_AGENT_MODEL_URL", raising=False)
    cfg_report = v2_dialogue_model.run_model_case(
        "core-05", tmp_path / "cfg-miss", _env_file=None
    )
    assert cfg_report["passed"] is False
    assert cfg_report["failure"]["error_code"] == "model_not_configured"
    assert len(config_calls) == 1
    assert config_calls[0]["provider"] is None
    assert config_calls[0]["turns"] == []


def test_model_cli_wrong_approval_retains_card_links_and_sensitive_redaction(
    tmp_path, monkeypatch, capsys, caplog
):
    from evals import v2_dialogue_diagnostics
    from evals.v2_dialogue_model import main

    seen_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        v2_dialogue_diagnostics,
        "build_model_diagnostics",
        lambda *, case, turns, provider, report: (
            seen_calls.append({"case": case, "turns": turns, "provider": provider})
            or {"case": case, "status": "wrong_approval"}
        ),
        raising=False,
    )
    monkeypatch.setattr(
        v2_dialogue_diagnostics,
        "render_model_diagnostics",
        lambda d: f"# {d['case']}: {d['status']}\n",
        raising=False,
    )

    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "SYNTHETIC_APPROVAL_MODEL")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-approval-cli-secret")

    def wrong_approval_handler(request: httpx.Request) -> httpx.Response:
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
                        "call_wrong_obj",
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

    server, thread = _serve_mock_handler(wrong_approval_handler)
    try:
        monkeypatch.setenv(
            "RENT_AGENT_MODEL_URL",
            f"http://127.0.0.1:{server.server_port}/v1?tok=SYNTHETIC_URL_TOK",
        )
        out = tmp_path / "cli-wrong-approval"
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
        with caplog.at_level(logging.DEBUG), pytest.raises(SystemExit) as err:
            main()
        assert err.value.code == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    captured = capsys.readouterr()
    evidence_text = (out / "evidence.json").read_text(encoding="utf-8")
    md_text = (out / "diagnostics.md").read_text(encoding="utf-8")
    evidence = json.loads(evidence_text)
    assert evidence[0]["passed"] is False
    assert evidence[0]["failure"]["stage"] == "judge"
    assert evidence[0]["failure"]["error_code"] == "judge_failed"
    assert evidence[0]["failure"]["failed_turn"] == 3
    diag_turns = seen_calls[0]["turns"]
    assert len(diag_turns) == 2
    assert diag_turns[1]["pending_card"]["tool_call_id"] == "call_wrong_obj"
    assert isinstance(diag_turns[1]["pending_card"]["trigger_message_id"], int)
    for blob in (captured.out, captured.err, caplog.text, evidence_text, md_text):
        for forbidden in (
            "SYNTHETIC_",
            "sk-approval-cli-secret",
            "call_wrong_obj",
            "tool_events",
        ):
            assert forbidden not in blob


def test_model_prompt_cache_downgrade_request_bounds_and_render_error_fallback(
    tmp_path, monkeypatch, capsys
):
    from evals import v2_dialogue_diagnostics
    from evals.v2_dialogue_model import main, run_model_case

    seen_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        v2_dialogue_diagnostics,
        "build_model_diagnostics",
        lambda *, case, turns, provider, report: (
            seen_calls.append({"case": case, "turns": turns, "provider": provider})
            or {"case": case, "status": "ok"}
        ),
        raising=False,
    )
    monkeypatch.setattr(
        v2_dialogue_diagnostics,
        "render_model_diagnostics",
        lambda _diag: (_ for _ in ()).throw(
            RuntimeError("SYNTHETIC_RENDER_BOOM sk-render-secret")
        ),
        raising=False,
    )

    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv(
        "RENT_AGENT_MODEL_URL", "https://mock-cache-downgrade.invalid/v1"
    )
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "SYNTHETIC_DOWNGRADE_MODEL")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-downgrade-secret")

    inner = _mixed_08_transport()
    downgraded_first = False

    def downgrade_handler(request: httpx.Request) -> httpx.Response:
        nonlocal downgraded_first
        body = json.loads(request.content.decode("utf-8"))
        if not downgraded_first and "prompt_cache_key" in body:
            downgraded_first = True
            return httpx.Response(
                400,
                json={
                    "error": {
                        "code": "unsupported_parameter",
                        "param": "prompt_cache_key",
                        "message": "unknown parameter prompt_cache_key",
                    }
                },
            )
        return inner.handle_request(request)

    report = run_model_case(
        "mixed-08",
        tmp_path / "downgrade-mixed",
        transport=httpx.MockTransport(downgrade_handler),
        _env_file=None,
    )
    assert report["passed"] is True
    # 1 extra HTTP retry on Turn 1 -> 9 HTTP calls, while ObservedModelProvider records 8 invocations.
    assert report["http_calls"] == 9
    provider = seen_calls[0]["provider"]
    turns = seen_calls[0]["turns"]
    assert len(provider.records) == 8
    assert turns[0]["request_start"] == 0
    assert turns[0]["request_end"] == 2
    assert turns[-1]["request_end"] == 8
    assert turns[2]["approvals"][0]["tool_call_id"] == "call_m2"
    assert isinstance(turns[2]["approvals"][0]["trigger_message_id"], int)
    pending_card = turns[1]["pending_card"]
    approval = turns[2]["approvals"][0]
    assert pending_card["tool_call_id"] == approval["tool_call_id"]
    assert pending_card["trigger_message_id"] == approval["trigger_message_id"]
    approval_events = [
        event
        for event in turns[2]["tool_events"]
        if event["tool_call_id"] == approval["tool_call_id"]
    ]
    assert len(approval_events) == 1
    assert approval_events[0]["batch_message_id"] == approval["trigger_message_id"]

    # Multi-case CLI with exploding render_model_diagnostics preserves exit 0, evidence.json, and safe fallback md.
    seen_calls.clear()
    core_transport = _core_05_transport([], include_usage=True)
    mixed_transport = _mixed_08_transport()

    def multi_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        txt = json.dumps(payload["messages"], ensure_ascii=False)
        if INPUTS["mixed-08"][0] in txt:
            return mixed_transport.handle_request(request)
        return core_transport.handle_request(request)

    server, thread = _serve_mock_handler(multi_handler)
    try:
        monkeypatch.setenv(
            "RENT_AGENT_MODEL_URL", f"http://127.0.0.1:{server.server_port}/v1"
        )
        out = tmp_path / "cli-multi-render-err"
        monkeypatch.setattr(
            "sys.argv",
            [
                "v2_dialogue_model",
                "--mode",
                "model",
                "--case",
                "core-05",
                "--case",
                "mixed-08",
                "--out",
                str(out),
            ],
        )
        main()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    captured = capsys.readouterr()
    evidence = json.loads((out / "evidence.json").read_text(encoding="utf-8"))
    assert [item["case"] for item in evidence] == ["core-05", "mixed-08"]
    assert all(item["passed"] is True for item in evidence)
    md_text = (out / "diagnostics.md").read_text(encoding="utf-8")
    assert "## Case: core-05" in md_text
    assert "## Case: mixed-08" in md_text
    assert "diagnostics_render_error" in md_text
    for blob in (md_text, captured.out, captured.err):
        assert "SYNTHETIC_RENDER_BOOM" not in blob
        assert "sk-render-secret" not in blob


def test_model_cli_real_diagnostics_end_to_end_without_monkeypatch(
    tmp_path, monkeypatch, capsys
):
    from evals.v2_dialogue_model import main

    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "SYNTHETIC_E2E_MODEL")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-e2e-diag-secret")

    core_transport = _core_05_transport([], include_usage=True)
    mixed_transport = _mixed_08_transport()

    def multi_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        txt = json.dumps(payload["messages"], ensure_ascii=False)
        if INPUTS["mixed-08"][0] in txt:
            return mixed_transport.handle_request(request)
        return core_transport.handle_request(request)

    server, thread = _serve_mock_handler(multi_handler)
    try:
        monkeypatch.setenv(
            "RENT_AGENT_MODEL_URL",
            f"http://127.0.0.1:{server.server_port}/v1?tok=SYNTHETIC_E2E_TOK",
        )
        out = tmp_path / "cli-real-diag-e2e"
        monkeypatch.setattr(
            "sys.argv",
            [
                "v2_dialogue_model",
                "--mode",
                "model",
                "--case",
                "core-05",
                "--case",
                "mixed-08",
                "--out",
                str(out),
            ],
        )
        main()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    captured = capsys.readouterr()
    evidence_text = (out / "evidence.json").read_text(encoding="utf-8")
    md_text = (out / "diagnostics.md").read_text(encoding="utf-8")
    evidence = json.loads(evidence_text)
    assert [item["case"] for item in evidence] == ["core-05", "mixed-08"]
    for item in evidence:
        assert item["passed"] is True
        assert all(
            "tool_events" not in t
            and "request_start" not in t
            and "request_end" not in t
            for t in item["turns"]
        )
        diag = item["diagnostics"]
        assert diag["case"] == item["case"]
        assert diag["mode"] == "model"
        assert diag["passed"] is True
        assert diag["primary_category"] == "passed"
        assert diag["safety"]["raw_traces_written_to_disk"] is False
        assert not any(
            u.get("scope") in ("request_range", "tool_events")
            for u in diag.get("unassessed_items", [])
        )
    mixed_diagnostics = next(
        item["diagnostics"] for item in evidence if item["case"] == "mixed-08"
    )
    mixed_search_events = [
        event
        for turn in mixed_diagnostics["turns"]
        for event in turn["tool_events"]
        if event["tool"] == "search_listings"
    ]
    assert mixed_search_events
    assert all(event["status"] == "completed" for event in mixed_search_events)
    assert "core-05" in md_text
    assert "mixed-08" in md_text
    for blob in (evidence_text, md_text, captured.out, captured.err):
        for forbidden in (
            "SYNTHETIC_E2E_",
            "sk-e2e-diag-secret",
            "call_ws_1",
            "call_m2",
        ):
            assert forbidden not in blob


def test_model_whitelists_reuse_evidence_constants_and_keep_distinct_fallbacks() -> (
    None
):
    from evals import v2_dialogue_evidence, v2_dialogue_model

    assert (
        v2_dialogue_model._ALLOWED_TOOL_NAMES is v2_dialogue_evidence.ALLOWED_TOOL_NAMES
    )
    assert (
        v2_dialogue_model._ALLOWED_DECISIONS is v2_dialogue_evidence.ALLOWED_DECISIONS
    )
    assert (
        v2_dialogue_model._ALLOWED_TASK_STATUSES
        is v2_dialogue_evidence.ALLOWED_TASK_STATUSES
    )
    assert (
        v2_dialogue_model._ALLOWED_APPROVAL_STATUSES
        is v2_dialogue_evidence.ALLOWED_APPROVAL_STATUSES
    )
    assert (
        v2_dialogue_model._ALLOWED_FAILURE_STAGES
        is v2_dialogue_evidence.ALLOWED_FAILURE_STAGES
    )
    assert v2_dialogue_model._SAFE_JUDGE_TAGS is v2_dialogue_evidence.SAFE_JUDGE_TAGS

    # Distinct error normalization & judge location formats remain unchanged.
    assert (
        v2_dialogue_model._normalize_error_code("http_502", stage="http")
        == "http_error"
    )
    assert (
        v2_dialogue_model._normalize_error_code("unexpected_boom", stage="judge")
        == "judge_error"
    )
    assert (
        v2_dialogue_model._normalize_error_code("unexpected_boom", stage="execution")
        == "model_error"
    )
    assert (
        v2_dialogue_model._extract_safe_judge_location(AssertionError())
        == "assertion_failed"
    )
    assert (
        v2_dialogue_model._extract_safe_judge_location(
            AssertionError(("core-05 turn 1", "SYNTHETIC_UNKNOWN_TAG"))
        )
        == "core-05 turn 1: assertion_failed"
    )
    assert (
        v2_dialogue_model._extract_safe_judge_location(KeyError("secret_field"))
        == "judge_exception:KeyError"
    )
    assert (
        v2_dialogue_model._extract_safe_judge_location(RuntimeError("secret_boom"))
        == "judge_exception:Exception"
    )


def test_top_level_usage_includes_tool_internal_generate_and_cache_totals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evals import v2_dialogue_model
    from evals.v2_dialogue_model import run_model_case

    monkeypatch.setattr(v2_dialogue_model, "assert_model_case", lambda c, t: None)
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://mock-rk-usage.invalid/v1")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "mock-openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-rk-usage-secret")

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        if payload.get("stream") is False:
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-rk-gen",
                    "model": "mock-openai",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "answer": "未找到足够证据。",
                                        "citations": [],
                                        "insufficient": True,
                                    },
                                    ensure_ascii=False,
                                ),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 775,
                        "completion_tokens": 1439,
                        "total_tokens": 2214,
                        "prompt_tokens_details": {"cached_tokens": 0},
                    },
                },
            )
        messages = payload["messages"]
        user = _last_user_text(messages)
        results = _tool_results_after_user(messages)
        if user == INPUTS["core-05"][0] and not results:
            body = _openai_sse(
                tool_calls=[
                    (
                        "call_rk_1",
                        "rental_knowledge",
                        {"question": "押金与退租有什么规定？", "region": "杭州"},
                    )
                ],
                usage={
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                    "prompt_tokens_details": {"cached_tokens": 60},
                },
            )
        elif user == INPUTS["core-05"][0] and results:
            body = _openai_sse(
                content="已检索本地租房知识库。",
                usage={
                    "prompt_tokens": 200,
                    "completion_tokens": 30,
                    "total_tokens": 230,
                },
            )
        else:
            body = _openai_sse(
                content="收到。",
                usage={
                    "prompt_tokens": 50,
                    "completion_tokens": 10,
                    "total_tokens": 60,
                },
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=body,
        )

    report = run_model_case(
        "core-05",
        tmp_path / "rk-usage",
        transport=httpx.MockTransport(handler),
        _env_file=None,
    )
    assert report["passed"] is True
    assert report["http_calls"] == 8
    diag_usage = report["diagnostics"]["efficiency"]["token_usage"]
    assert diag_usage["total_tokens"] == 2864
    assert report["usage"] == {
        "input_tokens": 1325,
        "output_tokens": 1539,
        "total_tokens": 2864,
        "cache_read_tokens": 60,
        "cache_write_tokens": None,
    }
    assert report["usage_status"] == "reported"


def test_top_level_usage_partial_failure_and_diagnostics_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evals import v2_dialogue_diagnostics, v2_dialogue_model
    from evals.v2_dialogue_model import _attach_model_diagnostics, run_model_case

    monkeypatch.setattr(v2_dialogue_model, "assert_model_case", lambda c, t: None)
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://mock-rk-partial.invalid/v1")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "mock-openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-rk-partial-secret")

    # 1. Partial: stream reports usage, tool-internal generate omits usage -> partial sum.
    def partial_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        if payload.get("stream") is False:
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-rk-no-usage",
                    "model": "mock-openai",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "answer": "未找到足够证据。",
                                        "citations": [],
                                        "insufficient": True,
                                    },
                                    ensure_ascii=False,
                                ),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        messages = payload["messages"]
        user = _last_user_text(messages)
        results = _tool_results_after_user(messages)
        if user == INPUTS["core-05"][0] and not results:
            body = _openai_sse(
                tool_calls=[
                    (
                        "call_rk_partial",
                        "rental_knowledge",
                        {"question": "押金与退租有什么规定？", "region": "杭州"},
                    )
                ],
                usage={
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                },
            )
        else:
            body = _openai_sse(
                content="收到。",
                usage={
                    "prompt_tokens": 50,
                    "completion_tokens": 10,
                    "total_tokens": 60,
                },
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=body,
        )

    partial_report = run_model_case(
        "core-05",
        tmp_path / "partial",
        transport=httpx.MockTransport(partial_handler),
        _env_file=None,
    )
    assert partial_report["passed"] is True
    assert partial_report["usage"] == {
        "input_tokens": 400,
        "output_tokens": 80,
        "total_tokens": 480,
        "cache_read_tokens": None,
        "cache_write_tokens": None,
    }
    assert partial_report["usage_status"] == "partial"

    # 2. Mid-run failure: Turn 1 succeeds with usage, Turn 2 returns HTTP 500 -> partial.
    call_idx = 0

    def failing_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream; charset=utf-8"},
                content=_openai_sse(
                    content="第一轮完成。",
                    usage={
                        "prompt_tokens": 80,
                        "completion_tokens": 15,
                        "total_tokens": 95,
                    },
                ),
            )
        return httpx.Response(500, json={"error": {"message": "upstream boom"}})

    fail_report = run_model_case(
        "core-05",
        tmp_path / "halfway-fail",
        transport=httpx.MockTransport(failing_handler),
        _env_file=None,
    )
    assert fail_report["passed"] is False
    assert fail_report["usage"] == {
        "input_tokens": 80,
        "output_tokens": 15,
        "total_tokens": 95,
        "cache_read_tokens": None,
        "cache_write_tokens": None,
    }
    assert fail_report["usage_status"] == "partial"

    # 3. First-call failure: no usage reported on any call -> None / missing.
    first_fail_report = run_model_case(
        "core-05",
        tmp_path / "first-fail",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(500, json={"error": {"message": "fail"}})
        ),
        _env_file=None,
    )
    assert first_fail_report["passed"] is False
    assert first_fail_report["usage"] is None
    assert first_fail_report["usage_status"] == "missing"

    # 4. Judge failure after all calls (including tool generate) report usage -> full sum / reported.
    monkeypatch.setattr(
        v2_dialogue_model,
        "assert_model_case",
        lambda _c, _t: (_ for _ in ()).throw(
            AssertionError(("core-05 turn 2", "duplicate search"))
        ),
    )

    def all_reported_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        if payload.get("stream") is False:
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-rk-ok",
                    "model": "mock-openai",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "answer": "未找到足够证据。",
                                        "citations": [],
                                        "insufficient": True,
                                    },
                                    ensure_ascii=False,
                                ),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 775,
                        "completion_tokens": 1439,
                        "total_tokens": 2214,
                    },
                },
            )
        return partial_handler(request)

    judge_fail_report = run_model_case(
        "core-05",
        tmp_path / "judge-fail",
        transport=httpx.MockTransport(all_reported_handler),
        _env_file=None,
    )
    assert judge_fail_report["passed"] is False
    assert judge_fail_report["failure"]["stage"] == "judge"
    assert judge_fail_report["usage"]["total_tokens"] == 480 + 2214
    assert judge_fail_report["usage_status"] == "reported"

    # 5. Diagnostics builder explosion still preserves ObservedModelProvider usage.
    monkeypatch.setattr(v2_dialogue_model, "assert_model_case", lambda c, t: None)
    monkeypatch.setattr(
        v2_dialogue_diagnostics,
        "build_model_diagnostics",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("diag boom")),
        raising=False,
    )
    diag_err_report = run_model_case(
        "core-05",
        tmp_path / "diag-err",
        transport=httpx.MockTransport(all_reported_handler),
        _env_file=None,
    )
    assert diag_err_report["diagnostics"]["status"] == "diagnostics_error"
    assert diag_err_report["usage"]["total_tokens"] == 480 + 2214
    assert diag_err_report["usage_status"] == "reported"

    # 6. No inspectable ObservedModelProvider records -> preserve legacy fallback & not_called.
    legacy_report = _attach_model_diagnostics(
        case="core-05",
        turns=(),
        provider=None,
        report={
            "case": "core-05",
            "http_calls": 1,
            "usage": {
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
                "cache_read_tokens": None,
                "cache_write_tokens": None,
            },
            "usage_status": "reported",
        },
    )
    assert legacy_report["usage"]["total_tokens"] == 15
    assert legacy_report["usage_status"] == "reported"
    zero_report = _attach_model_diagnostics(
        case="core-05",
        turns=(),
        provider=None,
        report={
            "case": "core-05",
            "http_calls": 0,
            "usage": None,
            "usage_status": "not_called",
        },
    )
    assert zero_report["usage"] is None
    assert zero_report["usage_status"] == "not_called"


def test_top_level_usage_avoids_nested_stream_and_cache_double_counting() -> None:
    from app.llm import (
        ModelRequest,
        ModelResponse,
        ResponseCompletedEvent,
        TextBlock,
        TokenUsage,
    )
    from evals.v2_dialogue_evidence import ObservedModelProvider
    from evals.v2_dialogue_model import _attach_model_diagnostics, _whitelist_report

    class NestedProvider:
        def __init__(self) -> None:
            self.proxy: ObservedModelProvider | None = None
            self.nested_calls = 0

        def generate(self, request: ModelRequest) -> ModelResponse:
            _ = request
            return ModelResponse(
                content=(TextBlock(text="tool-gen"),),
                stop_reason="stop",
                provider_model="mock-model",
                usage=TokenUsage(
                    input_tokens=300,
                    output_tokens=50,
                    total_tokens=350,
                    cache_read_tokens=None,
                    cache_write_tokens=40,
                ),
            )

        def stream(self, request: ModelRequest, *, cancel_event=None):
            # Simulate an inner nested call back through ObservedModelProvider (depth > 0).
            self.nested_calls += 1
            assert self.proxy is not None
            _ = self.proxy.generate(request)
            yield ResponseCompletedEvent(
                response=ModelResponse(
                    content=(TextBlock(text="stream-reply"),),
                    stop_reason="stop",
                    provider_model="mock-model",
                    usage=TokenUsage(
                        input_tokens=200,
                        output_tokens=30,
                        total_tokens=230,
                        cache_read_tokens=120,
                        cache_write_tokens=None,
                    ),
                )
            )

    inner = NestedProvider()
    observed = ObservedModelProvider(inner, is_offline_fixture=False)
    inner.proxy = observed

    dummy_req = ModelRequest(messages=())
    list(observed.stream(dummy_req))
    observed.generate(dummy_req)

    assert inner.nested_calls == 1
    assert (
        observed.call_count == 2
    )  # Nested generate inside stream was NOT double-counted.

    # Pass context_metrics with total_usage & compaction_usage to confirm no double-addition.
    base_report = _whitelist_report(
        case="core-05",
        passed=True,
        model_provider="openai",
        model_name="mock-model",
        http_calls=2,
        max_http_calls=20,
        platform_queries=0,
        turns=(),
        turn_assistant_messages=(),
        context_metrics={
            "total_usage": {
                "input_tokens": 200,
                "output_tokens": 30,
                "total_tokens": 230,
                "cache_read_tokens": 120,
                "cache_write_tokens": None,
            },
            "compaction_usage": {
                "input_tokens": 300,
                "output_tokens": 50,
                "total_tokens": 350,
                "cache_read_tokens": None,
                "cache_write_tokens": 40,
            },
        },
        assistant_messages=(),
    )
    final_report = _attach_model_diagnostics(
        case="core-05",
        turns=(),
        provider=observed,
        report=base_report,
    )
    assert final_report["usage"] == {
        "input_tokens": 500,
        "output_tokens": 80,
        "total_tokens": 580,
        "cache_read_tokens": 120,
        "cache_write_tokens": 40,
    }
    assert final_report["usage_status"] == "reported"
    assert (
        final_report["diagnostics"]["efficiency"]["token_usage"]["total_tokens"] == 580
    )
    assert final_report["compaction_usage"]["total_tokens"] == 350


def test_attach_model_diagnostics_malformed_provider_records_fallback_preserves_failure() -> (
    None
):
    from types import SimpleNamespace

    from evals.v2_dialogue_model import _attach_model_diagnostics

    for bad_records in (
        [{}],
        [{"usage": None}],
        [{"usage": {"status": "reported"}, "secret": "sk-must-not-leak"}],
    ):
        report = {
            "passed": False,
            "usage_status": "missing",
            "http_calls": 1,
            "failure": {"stage": "http"},
        }
        provider: Any = SimpleNamespace(records=bad_records)
        res = _attach_model_diagnostics(
            case="core-05",
            turns=[],
            provider=provider,
            report=report,
        )
        assert res["passed"] is False
        assert res["failure"] == {"stage": "http"}
        assert res["usage_status"] == "missing"
        assert res.get("usage") is None
        assert res["http_calls"] == 1
        assert res["diagnostics"]["status"] == "diagnostics_error"
        assert res["diagnostics"]["error_code"] == "diagnostics_error"
        assert res["diagnostics"]["case"] == "core-05"
        assert "sk-must-not-leak" not in json.dumps(res, ensure_ascii=False)
