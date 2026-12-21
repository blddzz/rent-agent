"""Tests for local-only V2 dialogue debug output, provenance gates, and redaction."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from time import sleep
from typing import Any

import httpx
import pytest
from v2_dialogue_test_env import isolate_v2_dialogue_model_test_environment  # noqa: F401

from app.integrations.embeddings import EmbeddingClient, RagEmbeddingSettings
from evals import (
    v2_dialogue_local_debug,
    v2_dialogue_model,
    v2_dialogue_offline,
)
from evals.v2_dialogue_offline import (
    INPUTS,
    ExecutionProvenance,
    verify_execution_provenance,
)


def _openai_sse(
    *,
    content: str | None = None,
    tool_calls: list[tuple[str, str, dict[str, object]]] | None = None,
    usage: dict[str, int] | None = None,
) -> bytes:
    chunks: list[str] = []
    if tool_calls:
        for index, (call_id, name, args) in enumerate(tool_calls):
            chunks.append(
                "data: "
                + json.dumps(
                    {
                        "id": "chatcmpl-localdbg",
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
            "id": "chatcmpl-localdbg",
            "model": "mock-model",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        }
    else:
        chunks.append(
            "data: "
            + json.dumps(
                {
                    "id": "chatcmpl-localdbg",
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
            "id": "chatcmpl-localdbg",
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


def _serve_mock_handler(handler_fn: Any) -> tuple[ThreadingHTTPServer, Thread]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("content-length", "0"))
            raw_body = self.rfile.read(length)
            req = httpx.Request(
                "POST",
                f"http://127.0.0.1:{server.server_port}{self.path}",
                headers=dict(self.headers),
                content=raw_body,
            )
            resp = handler_fn(req)
            body = resp.content
            self.send_response(resp.status_code)
            for k, v in resp.headers.items():
                if k.lower() in ("content-length", "transfer-encoding", "connection"):
                    continue
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _core_05_free_prose_transport(
    *,
    turn4_reply: str = "这是全新的自然语言追问：您想沿用 4500 元还是回到原预算 4000 元？",
) -> httpx.MockTransport:
    usage = {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}

    def handler(request: httpx.Request) -> httpx.Response:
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
                ],
                usage=usage,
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
                usage=usage,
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
                usage=usage,
            )
        elif user == INPUTS["core-05"][3]:
            body = _openai_sse(content=turn4_reply, usage=usage)
        elif user == INPUTS["core-05"][4] and not results:
            body = _openai_sse(
                tool_calls=[
                    (
                        "call_ws_5",
                        "search_listings",
                        {"scope": "workspace", "max_monthly_rent_cny": 4500},
                    )
                ],
                usage=usage,
            )
        elif user == INPUTS["core-05"][5] and not results:
            body = _openai_sse(
                tool_calls=[("call_ws_6", "search_listings", {"scope": "workspace"})],
                usage=usage,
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
                content=f"已为您比较完毕，按通勤估算 {best['title']} 最短。",
                usage=usage,
            )
        elif results:
            parts = []
            for r in results:
                data = json.loads(r["content"])
                m = "、".join(x["title"] for x in data["matches"]) or "无"
                p = "、".join(x["title"] for x in data["pending_confirmation"]) or "无"
                parts.append(f"合格：{m}；待补全：{p}")
            prefix = (
                "安静优先属于软偏好，实地仍需核实噪声。"
                if user == INPUTS["core-05"][0]
                else ""
            )
            body = _openai_sse(
                content=f"{prefix}{' '.join(parts)}（本次新自由回复可读）。",
                usage=usage,
            )
        else:
            body = _openai_sse(content="收到。", usage=usage)

        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=body,
        )

    return httpx.MockTransport(handler)


def _mixed_08_free_prose_transport() -> httpx.MockTransport:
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
                        f"已更新工作区找房条件。合格：{m}；待补全：{p}。（混合自由回复）"
                    ),
                    usage=usage,
                )
        else:
            ws = json.loads(results[-1]["content"])
            m = "、".join(x["title"] for x in ws["matches"]) or "无"
            p = "、".join(x["title"] for x in ws["pending_confirmation"]) or "无"
            body = _openai_sse(
                content=f"平台搜索完成，合格：{m}；待补全：{p}（可继续操作）。",
                usage=usage,
            )

        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=body,
        )

    return httpx.MockTransport(handler)


def test_cli_default_local_debug_off_and_on_same_run_visibility_and_cross_turn_correlation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    debug_root = tmp_path / "isolated-scratch" / "v2-dialogue-debug"
    monkeypatch.setattr(v2_dialogue_local_debug, "LOCAL_DEBUG_ROOT", debug_root)
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "SYNTHETIC_LOCAL_DBG_MODEL")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "opaque-key-without-prefix-9911")

    core_t = _core_05_free_prose_transport()
    mixed_t = _mixed_08_free_prose_transport()

    def multi_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        txt = json.dumps(payload["messages"], ensure_ascii=False)
        if INPUTS["mixed-08"][0] in txt:
            return mixed_t.handle_request(request)
        return core_t.handle_request(request)

    server, thread = _serve_mock_handler(multi_handler)
    try:
        monkeypatch.setenv(
            "RENT_AGENT_MODEL_URL", f"http://127.0.0.1:{server.server_port}/v1"
        )

        # 1) Default CLI (no --local-debug): no local debug written, free prose hidden in shareable.
        out_default = tmp_path / "out-default"
        monkeypatch.setattr(
            "sys.argv",
            [
                "v2_dialogue_model",
                "--mode",
                "model",
                "--case",
                "core-05",
                "--out",
                str(out_default),
            ],
        )
        v2_dialogue_model.main()
        captured_default = capsys.readouterr()
        assert not debug_root.exists()
        assert "local_debug" not in captured_default.out
        ev_default = json.loads(
            (out_default / "evidence.json").read_text(encoding="utf-8")
        )
        assert ev_default[0]["passed"] is True
        assert (
            ev_default[0]["diagnostics"]["turns"][3]["reply_sanitization"]["redacted"]
            is True
        )
        assert (
            ev_default[0]["diagnostics"]["turns"][3]["reply_sanitization"]["reason"]
            == "unverified_free_text"
        )
        assert "全新的自然语言追问" not in (out_default / "evidence.json").read_text(
            encoding="utf-8"
        )

        # 2) CLI with --local-debug: same-run shareable keeps hiding, local debug shows harmless prose.
        out_dbg = tmp_path / "out-with-dbg"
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
                str(out_dbg),
                "--local-debug",
            ],
        )
        v2_dialogue_model.main()
        captured_dbg = capsys.readouterr()
        assert "local_debug: generated" in captured_dbg.out
        assert "opaque-key-without-prefix-9911" not in captured_dbg.out

        run_dirs = [p for p in debug_root.iterdir() if p.is_dir()]
        assert len(run_dirs) == 1
        run_dir = run_dirs[0]
        local_json_text = (run_dir / "local_debug.json").read_text(encoding="utf-8")
        local_md_text = (run_dir / "local_debug.md").read_text(encoding="utf-8")
        local_bundle = json.loads(local_json_text)
        assert local_bundle["schema_version"] == "v2_local_debug_1"
        assert [c["case"] for c in local_bundle["cases"]] == ["core-05", "mixed-08"]

        # Shareable evidence.json & diagnostics.md remain strictly hidden and untouched.
        share_json_text = (out_dbg / "evidence.json").read_text(encoding="utf-8")
        share_md_text = (out_dbg / "diagnostics.md").read_text(encoding="utf-8")
        share_evidence = json.loads(share_json_text)
        for rep in share_evidence:
            assert rep["passed"] is True
            assert "local_debug" not in rep
            assert "final_assistant_text" not in json.dumps(rep, ensure_ascii=False)
        assert "全新的自然语言追问" not in share_json_text
        assert "全新的自然语言追问" not in share_md_text
        assert "本次新自由回复可读" not in share_json_text
        assert "混合自由回复" not in share_json_text

        # Local debug exposes harmless new free text & trusted user inputs completely.
        core_local = local_bundle["cases"][0]
        assert core_local["provenance"]["verified"] is True
        assert core_local["turns"][0]["user_input"]["text"] == INPUTS["core-05"][0]
        assert core_local["turns"][3]["final_assistant_text"]["status"] == "visible"
        assert (
            "全新的自然语言追问"
            in core_local["turns"][3]["final_assistant_text"]["text"]
        )
        assert "全新的自然语言追问" in local_md_text
        assert "混合自由回复" in local_json_text

        # Cross-turn correlation reused from diagnostics in mixed-08:
        # Turn 2 proposes save_external_candidate (pending card), Turn 3 rejects that card_ref.
        mixed_local = local_bundle["cases"][1]
        turn2 = mixed_local["turns"][1]
        turn3 = mixed_local["turns"][2]
        assert (
            turn2["approval_diagnostics"]["pending_card"]["tool"]
            == "save_external_candidate"
        )
        pending_card_ref = turn2["approval_diagnostics"]["pending_card"]["card_ref"]
        assert pending_card_ref == "card_ref_1"
        assert turn3["decision"] == "reject"
        assert turn3["decision_card_ref"] == pending_card_ref
        rejected_events = [
            ev
            for ev in turn3["tool_events"]
            if ev["tool"] == "save_external_candidate" and ev["status"] == "rejected"
        ]
        assert len(rejected_events) == 1
        assert (
            rejected_events[0]["call_ref"]
            == turn2["approval_diagnostics"]["pending_card"]["call_ref"]
        )
        assert (
            rejected_events[0]["request_index"]
            in turn2["request_range"]["request_indices"]
        )
        assert turn3["db_diff"]["status"] == "computed"

        # Secret key never leaks in any output.
        for blob in (
            local_json_text,
            local_md_text,
            share_json_text,
            share_md_text,
            captured_dbg.out,
            captured_dbg.err,
        ):
            assert "opaque-key-without-prefix-9911" not in blob
            assert "SYNTHETIC_LOCAL_DBG_MODEL" not in blob
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_sensitive_markers_hide_whole_segment_on_both_sides_and_keep_harmless_turns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    debug_root = tmp_path / "dbg-sensitive"
    monkeypatch.setattr(v2_dialogue_local_debug, "LOCAL_DEBUG_ROOT", debug_root)
    monkeypatch.setattr(v2_dialogue_model, "assert_model_case", lambda _c, _t: None)

    prefixless_key = "prefixlessTopSecret98765"
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://mock-sens.invalid/v1")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "SYNTHETIC_SENS_MODEL")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", prefixless_key)

    sensitive_cases = [
        (
            "sensitive_credential",
            f"安全说明如下，配置密钥 {prefixless_key} 请妥善保存。",
        ),
        (
            "sensitive_auth_header",
            "请求失败，附带 Cookie: sessionid=abc123456 供排查。",
        ),
        ("sensitive_url", "请访问 https://internal-secret.invalid/api?tok=xyz 查看。"),
        (
            "sensitive_local_path",
            r"数据库保存在 C:\Users\alice\private\case.sqlite 中。",
        ),
        ("sensitive_pii", "请联系房东 13800138000 或邮箱 landlord@example.com。"),
        (
            "sensitive_thinking",
            "<think>内部隐藏推理过程</think>给您的最终建议是武林路开间。",
        ),
        ("sensitive_raw_id", "候选记录 ID 为 550e8400-e29b-41d4-a716-446655440000。"),
    ]

    for expected_reason, leaked_reply in sensitive_cases:
        collector: list[v2_dialogue_local_debug.LocalDebugCaseCapture] = []
        base_t = _core_05_free_prose_transport(turn4_reply=leaked_reply)

        def sens_handler(
            request: httpx.Request, _t: httpx.MockTransport = base_t
        ) -> httpx.Response:
            payload = json.loads(request.content.decode("utf-8"))
            user = _last_user_text(payload["messages"])
            results = _tool_results_after_user(payload["messages"])
            if user == INPUTS["core-05"][4] and not results:
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream; charset=utf-8"},
                    content=_openai_sse(
                        tool_calls=[
                            (
                                "call_ws_unknown_arg",
                                "search_listings",
                                {
                                    "scope": "workspace",
                                    "max_monthly_rent_cny": 4500,
                                    "unknown_secret_field": "UNKNOWN_ARG_LEAK_VAL",
                                },
                            )
                        ]
                    ),
                )
            if user == INPUTS["core-05"][4] and results:
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream; charset=utf-8"},
                    content=_openai_sse(content="参数校验未通过，请确认筛选字段。"),
                )
            return _t.handle_request(request)

        with caplog.at_level(logging.DEBUG):
            report = v2_dialogue_model.run_model_case(
                "core-05",
                tmp_path / f"run-{expected_reason}",
                transport=httpx.MockTransport(sens_handler),
                _env_file=None,
                local_debug_collector=collector,
            )
        write_res = v2_dialogue_local_debug.write_local_debug_run(
            collector, out_dir=tmp_path / f"out-{expected_reason}"
        )
        assert write_res.generated is True
        assert write_res.run_id is not None
        run_dir = debug_root / write_res.run_id
        local_json = (run_dir / "local_debug.json").read_text(encoding="utf-8")
        local_md = (run_dir / "local_debug.md").read_text(encoding="utf-8")
        local_data = json.loads(local_json)
        turn4 = local_data["cases"][0]["turns"][3]
        assert turn4["final_assistant_text"]["status"] == "hidden"
        assert turn4["final_assistant_text"]["redacted"] is True
        assert turn4["final_assistant_text"]["reason"] == expected_reason
        assert turn4["final_assistant_text"]["text"] is None
        # Harmless free text in Turn 3 remains readable in local debug!
        turn3 = local_data["cases"][0]["turns"][2]
        assert turn3["final_assistant_text"]["status"] == "visible"
        assert "已为您比较完毕" in turn3["final_assistant_text"]["text"]

        # Shareable report & local debug & logs never contain leaked markers or unknown field values.
        share_json = json.dumps(report, ensure_ascii=False)
        captured = capsys.readouterr()
        for blob in (
            local_json,
            local_md,
            share_json,
            captured.out,
            captured.err,
            caplog.text,
        ):
            assert prefixless_key not in blob
            assert "UNKNOWN_ARG_LEAK_VAL" not in blob
            assert "unknown_secret_field" not in blob
            assert "call_ws_unknown_arg" not in blob
            assert "安全说明如下" not in blob
            assert "给您的最终建议是武林路开间" not in blob
            assert "550e8400-e29b-41d4-a716-446655440000" not in blob
            assert "13800138000" not in blob
            assert "landlord@example.com" not in blob
            assert "sessionid=abc123456" not in blob
            assert "internal-secret.invalid" not in blob

    # Also verify responses ThinkingBlock is excluded from final_assistant_text while harmless reply stays visible.
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "responses")
    collector_resp: list[v2_dialogue_local_debug.LocalDebugCaseCapture] = []

    def resp_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=_responses_sse_with_thinking(
                thinking_text="SECRET_THINKING_BLOCK_INTERNAL",
                reply_text="请说明沿用刚才还是按原预算？",
            ),
        )

    resp_report = v2_dialogue_model.run_model_case(
        "core-05",
        tmp_path / "run-thinking-block",
        transport=httpx.MockTransport(resp_handler),
        _env_file=None,
        local_debug_collector=collector_resp,
    )
    resp_write = v2_dialogue_local_debug.write_local_debug_run(
        collector_resp, out_dir=tmp_path / "out-thinking-block"
    )
    assert resp_write.generated is True
    assert resp_write.run_id is not None
    resp_local_text = (debug_root / resp_write.run_id / "local_debug.json").read_text(
        encoding="utf-8"
    )
    assert "SECRET_THINKING_BLOCK_INTERNAL" not in resp_local_text
    assert "SECRET_THINKING_BLOCK_INTERNAL" not in json.dumps(
        resp_report, ensure_ascii=False
    )
    resp_local = json.loads(resp_local_text)
    assert (
        resp_local["cases"][0]["turns"][0]["final_assistant_text"]["status"]
        == "visible"
    )


def test_tampered_source_replaced_providers_and_forged_provenance_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    debug_root = tmp_path / "dbg-tamper"
    monkeypatch.setattr(v2_dialogue_local_debug, "LOCAL_DEBUG_ROOT", debug_root)
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "mock-openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-tamper-test-key")

    # 1) Mutated source_cases() lru_cache entry must be rejected.
    cached = v2_dialogue_offline.source_cases()
    original_input = cached["core-05"]["turns"][0]["input"]
    try:
        cached["core-05"]["turns"][0]["input"] = "被篡改的输入"
        collector_cache: list[v2_dialogue_local_debug.LocalDebugCaseCapture] = []
        v2_dialogue_model.run_model_case(
            "core-05",
            tmp_path / "tamper-cache",
            transport=_core_05_free_prose_transport(),
            _env_file=None,
            local_debug_collector=collector_cache,
        )
        res_cache = v2_dialogue_local_debug.write_local_debug_run(
            collector_cache, out_dir=tmp_path / "out-tamper-cache"
        )
        assert res_cache.generated is False
        assert res_cache.reason == "source_turns_tampered"
        assert not debug_root.exists()
    finally:
        cached["core-05"]["turns"][0]["input"] = original_input

    # 2) Replaced OfflinePlatform.iter_search must be rejected.
    orig_iter = v2_dialogue_offline.OfflinePlatform.iter_search
    monkeypatch.setattr(
        v2_dialogue_offline.OfflinePlatform,
        "iter_search",
        lambda self, q: orig_iter(self, q),
    )
    collector_pf: list[v2_dialogue_local_debug.LocalDebugCaseCapture] = []
    report_pf = v2_dialogue_model.run_model_case(
        "core-05",
        tmp_path / "tamper-pf",
        transport=_core_05_free_prose_transport(),
        _env_file=None,
        local_debug_collector=collector_pf,
    )
    assert report_pf["passed"] is True
    res_pf = v2_dialogue_local_debug.write_local_debug_run(
        collector_pf, out_dir=tmp_path / "out-tamper-pf"
    )
    assert res_pf.generated is False
    assert res_pf.reason == "untrusted_platform_source"
    monkeypatch.setattr(v2_dialogue_offline.OfflinePlatform, "iter_search", orig_iter)

    # 3) Replaced OfflineMap.transit must be rejected.
    orig_transit = v2_dialogue_offline.OfflineMap.transit
    monkeypatch.setattr(
        v2_dialogue_offline.OfflineMap,
        "transit",
        lambda self, origins, dest: orig_transit(self, origins, dest),
    )
    collector_map: list[v2_dialogue_local_debug.LocalDebugCaseCapture] = []
    v2_dialogue_model.run_model_case(
        "core-05",
        tmp_path / "tamper-map",
        transport=_core_05_free_prose_transport(),
        _env_file=None,
        local_debug_collector=collector_map,
    )
    res_map = v2_dialogue_local_debug.write_local_debug_run(
        collector_map, out_dir=tmp_path / "out-tamper-map"
    )
    assert res_map.generated is False
    assert res_map.reason == "untrusted_map_provider"
    monkeypatch.setattr(v2_dialogue_offline.OfflineMap, "transit", orig_transit)

    # 4) Replaced EmbeddingClient (e.g. non-local provider) must be rejected.
    class FakeOnlineEmbedding(EmbeddingClient):
        def __init__(self, settings: RagEmbeddingSettings) -> None:
            super().__init__(
                RagEmbeddingSettings(
                    _env_file=None,
                    embedding_provider="siliconflow",
                    embedding_api_key=None,
                    rerank_enabled=False,
                )
            )

    monkeypatch.setattr(v2_dialogue_offline, "EmbeddingClient", FakeOnlineEmbedding)
    collector_emb: list[v2_dialogue_local_debug.LocalDebugCaseCapture] = []
    v2_dialogue_model.run_model_case(
        "core-05",
        tmp_path / "tamper-emb",
        transport=_core_05_free_prose_transport(),
        _env_file=None,
        local_debug_collector=collector_emb,
    )
    res_emb = v2_dialogue_local_debug.write_local_debug_run(
        collector_emb, out_dir=tmp_path / "out-tamper-emb"
    )
    assert res_emb.generated is False
    assert res_emb.reason == "untrusted_embedding_provider"
    monkeypatch.setattr(v2_dialogue_offline, "EmbeddingClient", EmbeddingClient)

    # 5) Forged ExecutionProvenance fails HMAC verification.
    forged = ExecutionProvenance(
        case="core-05",
        run_nonce="00" * 16,
        turns_sha256="00" * 32,
        full_case_sha256="00" * 32,
        trusted_inputs=tuple(INPUTS["core-05"]),
        verified_root=tmp_path,
        verified_temp_dir=tmp_path / "fake",
        verified_sqlite=tmp_path / "fake" / "case.sqlite",
        verified_chroma=tmp_path / "fake" / "chroma",
        signature="forged",
    )
    assert verify_execution_provenance(forged, expected_case="core-05") is False

    # 6) Replaced execute_v2_case via CLI with --local-debug preserves passing exit code 0 and prints hint.
    monkeypatch.setattr(
        v2_dialogue_model,
        "execute_v2_case",
        lambda case, root, **_kw: {
            "case": case,
            "turns": [],
            "model_calls": 0,
            "platform_queries": 0,
            "context_metrics": {},
            "turn_assistant_messages": [],
            "assistant_messages": [],
        },
    )
    monkeypatch.setattr(v2_dialogue_model, "assert_model_case", lambda _c, _t: None)
    out_cli = tmp_path / "out-untrusted-exec"
    monkeypatch.setattr(
        "sys.argv",
        [
            "v2_dialogue_model",
            "--mode",
            "model",
            "--case",
            "core-05",
            "--out",
            str(out_cli),
            "--local-debug",
        ],
    )
    v2_dialogue_model.main()
    captured = capsys.readouterr()
    assert (
        "local_debug: not_generated (reason=unverified_execution_source)"
        in captured.out
    )
    assert not debug_root.exists()


def test_path_overlap_junction_and_arbitrary_dir_flag_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Arbitrary CLI directory flag rejected by argparse.
    monkeypatch.setattr(
        "sys.argv",
        [
            "v2_dialogue_model",
            "--mode",
            "model",
            "--case",
            "core-05",
            "--out",
            str(tmp_path / "out-arg"),
            "--local-debug",
            "--local-debug-dir",
            str(tmp_path / "arbitrary"),
        ],
    )
    with pytest.raises(SystemExit) as err:
        v2_dialogue_model.main()
    assert err.value.code == 2

    # Overlapping --out and debug_root rejected without altering passing run.
    debug_root = tmp_path / "overlap-root" / "v2-dialogue-debug"
    monkeypatch.setattr(v2_dialogue_local_debug, "LOCAL_DEBUG_ROOT", debug_root)
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "mock-openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-overlap-secret")

    server, thread = _serve_mock_handler(
        lambda req: _core_05_free_prose_transport().handle_request(req)
    )
    try:
        monkeypatch.setenv(
            "RENT_AGENT_MODEL_URL", f"http://127.0.0.1:{server.server_port}/v1"
        )
        # Nested --out inside debug_root
        nested_out = debug_root / "nested-out"
        monkeypatch.setattr(
            "sys.argv",
            [
                "v2_dialogue_model",
                "--mode",
                "model",
                "--case",
                "core-05",
                "--out",
                str(nested_out),
                "--local-debug",
            ],
        )
        v2_dialogue_model.main()
        captured = capsys.readouterr()
        assert (
            "local_debug: not_generated (reason=directory_overlap_blocked)"
            in captured.out
        )
        assert (nested_out / "evidence.json").is_file()
        assert not (nested_out / "local_debug.json").exists()
        assert [p for p in debug_root.iterdir() if p.name != "nested-out"] == []

        # Parent --out containing debug_root
        parent_out = tmp_path / "overlap-root"
        monkeypatch.setattr(
            "sys.argv",
            [
                "v2_dialogue_model",
                "--mode",
                "model",
                "--case",
                "core-05",
                "--out",
                str(parent_out),
                "--local-debug",
            ],
        )
        v2_dialogue_model.main()
        captured_parent = capsys.readouterr()
        assert (
            "local_debug: not_generated (reason=directory_overlap_blocked)"
            in captured_parent.out
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    # Junction / symlink rejection on debug_root.
    real_target = tmp_path / "real-junction-target"
    real_target.mkdir()
    junction_root = tmp_path / "junction-debug-root"
    if sys.platform == "win32":
        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(junction_root), str(real_target)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
    else:
        os.symlink(real_target, junction_root)

    monkeypatch.setattr(v2_dialogue_local_debug, "LOCAL_DEBUG_ROOT", junction_root)
    collector_j: list[v2_dialogue_local_debug.LocalDebugCaseCapture] = []
    v2_dialogue_model.run_model_case(
        "core-05",
        tmp_path / "run-j",
        transport=_core_05_free_prose_transport(),
        _env_file=None,
        local_debug_collector=collector_j,
    )
    res_j = v2_dialogue_local_debug.write_local_debug_run(
        collector_j, out_dir=tmp_path / "out-j"
    )
    assert res_j.generated is False
    assert res_j.reason == "symlink_or_junction_blocked"
    assert list(real_target.iterdir()) == []


def test_timeout_failure_preserves_evidence_without_misattributing_prior_reply_and_write_error_keeps_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    debug_root = tmp_path / "dbg-failures"
    monkeypatch.setattr(v2_dialogue_local_debug, "LOCAL_DEBUG_ROOT", debug_root)
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "mock-openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-fail-secret-111")

    # 1) Turn 2 times out after Turn 1 finishes with a unique reply.
    turn1_unique = "第一轮独立完成回复不应被第二轮借用"

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        user = _last_user_text(payload["messages"])
        results = _tool_results_after_user(payload["messages"])
        if user == INPUTS["core-05"][0] and not results:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream; charset=utf-8"},
                content=_openai_sse(
                    tool_calls=[
                        (
                            "call_ws_t1",
                            "search_listings",
                            {"scope": "workspace", "max_monthly_rent_cny": 4500},
                        ),
                        (
                            "call_pf_t1",
                            "search_listings",
                            {"scope": "platform", "max_monthly_rent_cny": 4500},
                        ),
                    ]
                ),
            )
        if user == INPUTS["core-05"][0] and results:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream; charset=utf-8"},
                content=_openai_sse(content=turn1_unique),
            )
        sleep(0.7)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=_openai_sse(content="late"),
        )

    # Only the deliberately delayed reply should race the short deadline.
    wait = v2_dialogue_offline._wait
    first_turn_done = False

    def wait_for_turn(*args: Any, timeout_seconds: float) -> dict:
        nonlocal first_turn_done
        if first_turn_done:
            return wait(*args, timeout_seconds=0.25)
        view = wait(*args, timeout_seconds=timeout_seconds)
        first_turn_done = True
        return view

    collector_timeout: list[v2_dialogue_local_debug.LocalDebugCaseCapture] = []
    with monkeypatch.context() as patch:
        patch.setattr(v2_dialogue_offline, "_wait", wait_for_turn)
        timeout_report = v2_dialogue_model.run_model_case(
            "core-05",
            tmp_path / "timeout-run",
            transport=httpx.MockTransport(timeout_handler),
            _env_file=None,
            local_debug_collector=collector_timeout,
        )
    assert timeout_report["passed"] is False
    assert timeout_report["failure"]["stage"] == "timeout"
    assert timeout_report["failure"]["failed_turn"] == 2
    res_timeout = v2_dialogue_local_debug.write_local_debug_run(
        collector_timeout, out_dir=tmp_path / "out-timeout"
    )
    assert res_timeout.generated is True
    assert res_timeout.run_id is not None
    timeout_local = json.loads(
        (debug_root / res_timeout.run_id / "local_debug.json").read_text(
            encoding="utf-8"
        )
    )
    turns = timeout_local["cases"][0]["turns"]
    assert [t["turn"] for t in turns] == [1, 2]
    assert turns[0]["final_assistant_text"]["text"] == turn1_unique
    assert turns[1]["final_assistant_text"]["text"] is None
    assert turns[1]["final_assistant_text"]["status"] == "absent"
    assert turn1_unique not in json.dumps(turns[1], ensure_ascii=False)

    # 2) Write failure on passing CLI run keeps exit 0 and shareable files intact.
    server, thread = _serve_mock_handler(
        lambda req: _core_05_free_prose_transport().handle_request(req)
    )
    try:
        monkeypatch.setenv(
            "RENT_AGENT_MODEL_URL", f"http://127.0.0.1:{server.server_port}/v1"
        )
        orig_open = Path.open

        def fail_local_debug_open(self: Path, *args: Any, **kwargs: Any) -> Any:
            if self.name == "local_debug.json":
                raise OSError("simulated disk full C:\\secret\\path")
            return orig_open(self, *args, **kwargs)

        monkeypatch.setattr(Path, "open", fail_local_debug_open)
        out_pass_werr = tmp_path / "out-pass-write-err"
        monkeypatch.setattr(
            "sys.argv",
            [
                "v2_dialogue_model",
                "--mode",
                "model",
                "--case",
                "core-05",
                "--out",
                str(out_pass_werr),
                "--local-debug",
            ],
        )
        v2_dialogue_model.main()
        cap_pass = capsys.readouterr()
        assert "local_debug: not_generated (reason=write_failed)" in cap_pass.out
        assert "simulated disk full" not in cap_pass.out
        assert (out_pass_werr / "evidence.json").is_file()
        assert (out_pass_werr / "diagnostics.md").is_file()

        # 3) Write failure on failing CLI run preserves original failure & exit code 1.
        monkeypatch.setattr(
            v2_dialogue_model,
            "assert_model_case",
            lambda _c, _t: (_ for _ in ()).throw(AssertionError("judge_failed")),
        )
        out_fail_werr = tmp_path / "out-fail-write-err"
        monkeypatch.setattr(
            "sys.argv",
            [
                "v2_dialogue_model",
                "--mode",
                "model",
                "--case",
                "core-05",
                "--out",
                str(out_fail_werr),
                "--local-debug",
            ],
        )
        with pytest.raises(SystemExit) as err:
            v2_dialogue_model.main()
        assert err.value.code == 1
        cap_fail = capsys.readouterr()
        assert "local_debug: not_generated (reason=write_failed)" in cap_fail.out
        ev_fail = json.loads(
            (out_fail_werr / "evidence.json").read_text(encoding="utf-8")
        )
        assert ev_fail[0]["passed"] is False
        assert ev_fail[0]["failure"]["stage"] == "judge"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        monkeypatch.undo()


def test_default_off_skips_provenance_and_collection_while_keeping_trace_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://mock-off.invalid/v1")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "mock-openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-off-secret")
    monkeypatch.setattr(v2_dialogue_model, "assert_model_case", lambda _c, _t: None)

    verify_calls = 0

    def exploding_verify(**_kwargs: Any) -> tuple[None, str]:
        nonlocal verify_calls
        verify_calls += 1
        raise RuntimeError("SYNTHETIC_SHOULD_NOT_VERIFY_WHEN_OFF")

    monkeypatch.setattr(
        v2_dialogue_offline,
        "_verify_local_execution_provenance",
        exploding_verify,
    )

    # 1) Direct execute_v2_case with trace_snapshot={} and default capture_local_debug=False
    snap: dict[str, Any] = {}
    res = v2_dialogue_offline.execute_v2_case(
        "core-05",
        tmp_path / "exec-off",
        model_provider=v2_dialogue_offline.OfflineModel("core-05"),
        trace_snapshot=snap,
    )
    assert verify_calls == 0
    assert len(res["turns"]) == len(INPUTS["core-05"])
    assert len(snap["turns"]) == len(INPUTS["core-05"])
    assert len(snap["settled_turns"]) == len(INPUTS["core-05"])
    assert not any(k.startswith("local_debug_") for k in snap)

    # 2) run_model_case without local_debug_collector does not verify or collect local debug,
    #    while preserving ordinary trace_snapshot & partial_turn on timeout.
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        user = _last_user_text(payload["messages"])
        results = _tool_results_after_user(payload["messages"])
        if user == INPUTS["core-05"][0] and not results:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream; charset=utf-8"},
                content=_openai_sse(content="turn1 ok"),
            )
        sleep(0.5)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=_openai_sse(content="late"),
        )

    report = v2_dialogue_model.run_model_case(
        "core-05",
        tmp_path / "model-off",
        transport=httpx.MockTransport(timeout_handler),
        turn_timeout_seconds=0.2,
        _env_file=None,
    )
    assert verify_calls == 0
    assert report["passed"] is False
    assert report["failure"]["stage"] == "timeout"
    assert report["failure"]["failed_turn"] == 2
    assert report["diagnostics"].get("status") != "diagnostics_error"
    assert len(report["diagnostics"]["turns"]) == 2
    assert report["diagnostics"]["turns"][1]["turn"] == 2
    assert report["diagnostics"]["turns"][1]["task_status"] in ("running", "timeout")


def test_local_debug_exceptions_and_unverified_provenance_isolated_and_non_leaking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    debug_root = tmp_path / "dbg-isolated"
    monkeypatch.setattr(v2_dialogue_local_debug, "LOCAL_DEBUG_ROOT", debug_root)
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "mock-openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-isolation-secret-123")

    # 1) Unverified provenance must not collect turn_replies or session_ids.
    orig_verify = v2_dialogue_offline._verify_local_execution_provenance
    monkeypatch.setattr(
        v2_dialogue_offline,
        "_verify_local_execution_provenance",
        lambda **_kw: (None, "source_turns_tampered"),
    )
    snap_unverified: dict[str, Any] = {}
    v2_dialogue_offline.execute_v2_case(
        "core-05",
        tmp_path / "exec-unverified",
        model_provider=v2_dialogue_offline.OfflineModel("core-05"),
        trace_snapshot=snap_unverified,
        capture_local_debug=True,
    )
    assert snap_unverified.get("local_debug_provenance") is None
    assert (
        snap_unverified.get("local_debug_provenance_error") == "source_turns_tampered"
    )
    assert snap_unverified.get("local_debug_turn_replies") == {}
    assert snap_unverified.get("local_debug_session_ids") == []

    # 2) Direct exception in _verify_local_execution_provenance when enabled must not break shareable output or exit.
    monkeypatch.setattr(
        v2_dialogue_offline,
        "_verify_local_execution_provenance",
        lambda **_kw: (_ for _ in ()).throw(
            RuntimeError("SYNTHETIC_VERIFY_BOOM sk-isolation-secret-123")
        ),
    )
    server, thread = _serve_mock_handler(
        lambda req: _core_05_free_prose_transport().handle_request(req)
    )
    try:
        monkeypatch.setenv(
            "RENT_AGENT_MODEL_URL", f"http://127.0.0.1:{server.server_port}/v1"
        )
        out_verify_boom = tmp_path / "out-verify-boom"
        monkeypatch.setattr(
            "sys.argv",
            [
                "v2_dialogue_model",
                "--mode",
                "model",
                "--case",
                "core-05",
                "--out",
                str(out_verify_boom),
                "--local-debug",
            ],
        )
        with caplog.at_level(logging.DEBUG):
            v2_dialogue_model.main()
        cap_vb = capsys.readouterr()
        assert (
            "local_debug: not_generated (reason=unverified_execution_source)"
            in cap_vb.out
        )
        ev_vb = json.loads(
            (out_verify_boom / "evidence.json").read_text(encoding="utf-8")
        )
        assert ev_vb[0]["passed"] is True
        assert not debug_root.exists()
        for blob in (
            cap_vb.out,
            cap_vb.err,
            caplog.text,
            (out_verify_boom / "evidence.json").read_text(encoding="utf-8"),
            (out_verify_boom / "diagnostics.md").read_text(encoding="utf-8"),
        ):
            assert "SYNTHETIC_VERIFY_BOOM" not in blob

        # 3) Direct exception in collect_runtime_secrets / collect_runtime_raw_ids must not alter report.
        monkeypatch.setattr(
            v2_dialogue_offline, "_verify_local_execution_provenance", orig_verify
        )
        monkeypatch.setattr(
            v2_dialogue_model,
            "collect_runtime_secrets",
            lambda *_a, **_kw: (_ for _ in ()).throw(
                RuntimeError("SYNTHETIC_SECRET_COLLECT_BOOM")
            ),
        )
        collector_sec_boom: list[v2_dialogue_local_debug.LocalDebugCaseCapture] = []
        rep_sec_boom = v2_dialogue_model.run_model_case(
            "core-05",
            tmp_path / "run-sec-boom",
            _env_file=None,
            local_debug_collector=collector_sec_boom,
        )
        assert rep_sec_boom["passed"] is True
        assert len(collector_sec_boom) == 1
        assert collector_sec_boom[0].provenance is None
        assert collector_sec_boom[0].turn_replies == {}
        assert "SYNTHETIC_SECRET_COLLECT_BOOM" not in caplog.text

        monkeypatch.undo()
        monkeypatch.setattr(v2_dialogue_local_debug, "LOCAL_DEBUG_ROOT", debug_root)
        monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
        monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "mock-openai")
        monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-isolation-secret-123")
        monkeypatch.setenv(
            "RENT_AGENT_MODEL_URL", f"http://127.0.0.1:{server.server_port}/v1"
        )
        monkeypatch.setattr(
            v2_dialogue_model,
            "collect_runtime_raw_ids",
            lambda *_a, **_kw: (_ for _ in ()).throw(
                RuntimeError("SYNTHETIC_RAWID_COLLECT_BOOM")
            ),
        )
        collector_raw_boom: list[v2_dialogue_local_debug.LocalDebugCaseCapture] = []
        rep_raw_boom = v2_dialogue_model.run_model_case(
            "core-05",
            tmp_path / "run-raw-boom",
            _env_file=None,
            local_debug_collector=collector_raw_boom,
        )
        assert rep_raw_boom["passed"] is True
        assert len(collector_raw_boom) == 1
        assert collector_raw_boom[0].provenance is None
        assert collector_raw_boom[0].turn_replies == {}

        # 4) Direct exception in write_local_debug_run must not change CLI exit code or shareable files.
        monkeypatch.setattr(
            v2_dialogue_model,
            "write_local_debug_run",
            lambda *_a, **_kw: (_ for _ in ()).throw(
                RuntimeError("SYNTHETIC_WRITE_BOOM")
            ),
        )
        out_w_boom = tmp_path / "out-w-boom"
        monkeypatch.setattr(
            "sys.argv",
            [
                "v2_dialogue_model",
                "--mode",
                "model",
                "--case",
                "core-05",
                "--out",
                str(out_w_boom),
                "--local-debug",
            ],
        )
        v2_dialogue_model.main()
        cap_wb = capsys.readouterr()
        assert "local_debug: not_generated (reason=local_debug_error)" in cap_wb.out
        assert "SYNTHETIC_WRITE_BOOM" not in cap_wb.out + cap_wb.err
        assert (
            json.loads((out_w_boom / "evidence.json").read_text(encoding="utf-8"))[0][
                "passed"
            ]
            is True
        )

        # Same on failing case -> exit code 1 preserved.
        monkeypatch.setattr(
            v2_dialogue_model,
            "assert_model_case",
            lambda _c, _t: (_ for _ in ()).throw(AssertionError("judge_failed")),
        )
        out_w_fail_boom = tmp_path / "out-w-fail-boom"
        monkeypatch.setattr(
            "sys.argv",
            [
                "v2_dialogue_model",
                "--mode",
                "model",
                "--case",
                "core-05",
                "--out",
                str(out_w_fail_boom),
                "--local-debug",
            ],
        )
        with pytest.raises(SystemExit) as err:
            v2_dialogue_model.main()
        assert err.value.code == 1
        cap_wfb = capsys.readouterr()
        assert "local_debug: not_generated (reason=local_debug_error)" in cap_wfb.out
        assert "SYNTHETIC_WRITE_BOOM" not in cap_wfb.out + cap_wfb.err
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        monkeypatch.undo()


def test_writer_mid_write_failure_cleans_up_created_files_and_short_key_and_unknown_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    debug_root = tmp_path / "dbg-hardening"
    monkeypatch.setattr(v2_dialogue_local_debug, "LOCAL_DEBUG_ROOT", debug_root)

    # 1) Configured key shorter than 4 chars must never leak in local_debug or shareable artifacts.
    short_key = "k9z"
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://mock-short.invalid/v1")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "SYNTHETIC_SHORT_MODEL")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", short_key)
    monkeypatch.setattr(v2_dialogue_model, "assert_model_case", lambda _c, _t: None)

    collector_short: list[v2_dialogue_local_debug.LocalDebugCaseCapture] = []
    report_short = v2_dialogue_model.run_model_case(
        "core-05",
        tmp_path / "run-short-key",
        transport=_core_05_free_prose_transport(
            turn4_reply=f"短密钥测试内容 {short_key} 不应透出。"
        ),
        _env_file=None,
        local_debug_collector=collector_short,
    )
    res_short = v2_dialogue_local_debug.write_local_debug_run(
        collector_short, out_dir=tmp_path / "out-short-key"
    )
    assert res_short.generated is True
    assert res_short.run_id is not None
    short_dir = debug_root / res_short.run_id
    short_json_text = (short_dir / "local_debug.json").read_text(encoding="utf-8")
    short_md_text = (short_dir / "local_debug.md").read_text(encoding="utf-8")
    short_data = json.loads(short_json_text)
    assert (
        short_data["cases"][0]["turns"][3]["final_assistant_text"]["status"] == "hidden"
    )
    assert (
        short_data["cases"][0]["turns"][3]["final_assistant_text"]["reason"]
        == "sensitive_credential"
    )
    for blob in (
        short_json_text,
        short_md_text,
        json.dumps(report_short, ensure_ascii=False),
    ):
        assert short_key not in blob

    # 2) Unknown provenance failure reason code must never be echoed.
    unknown_capture = v2_dialogue_local_debug.LocalDebugCaseCapture(
        case="core-05",
        report={},
        provenance=None,
        provenance_error="SYNTHETIC_UNKNOWN_REASON_SECRET_CODE",
        turn_replies={},
    )
    entry, entry_err = v2_dialogue_local_debug.build_local_debug_case_entry(
        unknown_capture
    )
    assert entry is None
    assert entry_err == "unverified_execution_source"
    res_unknown = v2_dialogue_local_debug.write_local_debug_run(
        [unknown_capture], out_dir=tmp_path / "out-unknown-reason"
    )
    assert res_unknown.generated is False
    assert res_unknown.reason == "unverified_execution_source"
    assert res_unknown.skipped_cases == (("core-05", "unverified_execution_source"),)

    # 3) Mid-write OSError during fh.write() must remove the opened file and run_dir.
    clean_debug_root = tmp_path / "dbg-mid-write-fail"
    monkeypatch.setattr(v2_dialogue_local_debug, "LOCAL_DEBUG_ROOT", clean_debug_root)
    orig_open = Path.open

    class _FailingWriteFile:
        def __init__(self, inner: Any, fail_write: bool) -> None:
            self._inner = inner
            self._fail_write = fail_write

        def __enter__(self) -> _FailingWriteFile:
            self._inner.__enter__()
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
            return self._inner.__exit__(exc_type, exc, tb)

        def write(self, data: str) -> int:
            if self._fail_write:
                raise OSError("simulated mid-write disk full")
            return self._inner.write(data)

    def fail_on_json_write(self: Path, *args: Any, **kwargs: Any) -> Any:
        fh = orig_open(self, *args, **kwargs)
        if self.name == "local_debug.json":
            return _FailingWriteFile(fh, fail_write=True)
        return fh

    monkeypatch.setattr(Path, "open", fail_on_json_write)
    res_mid = v2_dialogue_local_debug.write_local_debug_run(
        collector_short, out_dir=tmp_path / "out-mid-write"
    )
    assert res_mid.generated is False
    assert res_mid.reason == "write_failed"
    assert not clean_debug_root.exists() or list(clean_debug_root.iterdir()) == []
    _ = capsys.readouterr()


def test_id_anonymizer_snapshot_avoids_private_mapping_access() -> None:
    from evals.v2_dialogue_evidence import IdAnonymizer, ObservedModelProvider

    anon = IdAnonymizer(prefix="id_ref")
    alias = anon.anonymize("raw_secret_uuid_1")
    assert alias == "id_ref_1"
    snap = anon.snapshot()
    assert snap == {"raw_secret_uuid_1": "id_ref_1"}
    snap["mutated"] = "id_ref_99"
    assert "mutated" not in anon.snapshot()

    provider = ObservedModelProvider(
        v2_dialogue_offline.OfflineModel("core-05"), is_offline_fixture=False
    )
    provider.id_anonymizer.anonymize("secret_candidate_raw_99")
    provider.call_anonymizer.anonymize("secret_call_raw_88")
    collected = v2_dialogue_local_debug.collect_runtime_raw_ids(provider)
    assert "secret_candidate_raw_99" in collected
    assert "secret_call_raw_88" in collected
    source = Path(v2_dialogue_local_debug.__file__).read_text(encoding="utf-8")
    assert "._mapping" not in source
