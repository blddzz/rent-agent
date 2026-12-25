"""Targeted offline tests for local JSONL trace, HTTPX transport tracing, and status attribution."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any, Never
from unittest import mock

import httpcore
import httpx
import pytest
from fastapi.testclient import TestClient
from v2_dialogue_test_env import isolate_v2_dialogue_model_test_environment  # noqa: F401

from app.llm import (
    HttpModelProvider,
    ModelMessage,
    ModelProtocolError,
    ModelRequest,
    ProviderConfig,
    ResponseCompletedEvent,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    ToolDefinition,
    ToolResultBlock,
    build_model_provider,
)
from app.llm import local_trace as local_trace_mod
from app.llm.local_trace import (
    TracingModelProvider,
    TracingTransport,
    _scrub_text,
    build_local_trace_recorder,
)
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.model_config import (
    V2ModelSettings,
    _extract_url_secrets,
    build_v2_model_provider,
)
from app.rental_agent.vectors import V2VectorSettings
from app.v2_main import create_v2_app
from evals import v2_dialogue_local_debug, v2_dialogue_model
from evals.v2_dialogue_offline import INPUTS


def _openai_sse(
    *,
    content: str | None = None,
    tool_calls: list[tuple[str, str, dict[str, Any]]] | None = None,
    usage: dict[str, int] | None = None,
) -> bytes:
    chunks: list[str] = []
    end_chunk: dict[str, object]
    if tool_calls:
        for idx, (cid, name, args) in enumerate(tool_calls):
            chunks.append(
                "data: "
                + json.dumps(
                    {
                        "id": "chatcmpl-t",
                        "model": "mock-model",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": idx,
                                            "id": cid,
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
        end_chunk = {
            "id": "chatcmpl-t",
            "model": "mock-model",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        }
    else:
        chunks.append(
            "data: "
            + json.dumps(
                {
                    "id": "chatcmpl-t",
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
        end_chunk = {
            "id": "chatcmpl-t",
            "model": "mock-model",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
    if usage is not None:
        end_chunk["usage"] = usage
    chunks.append("data: " + json.dumps(end_chunk, ensure_ascii=False) + "\n\n")
    chunks.append("data: [DONE]\n\n")
    return "".join(chunks).encode("utf-8")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            val = msg.get("content", "")
            if isinstance(val, str) and not val.startswith("【最新动态工作区】"):
                return val
    return ""


def _tool_results_after_user(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in reversed(messages):
        if msg.get("role") == "user":
            val = msg.get("content", "")
            if isinstance(val, str) and not val.startswith("【最新动态工作区】"):
                break
        if msg.get("role") == "tool":
            out.append(msg)
    return list(reversed(out))


def _core_05_transport(*, extra_pref_empty: bool = False) -> httpx.MockTransport:
    usage = {"prompt_tokens": 18, "completion_tokens": 8, "total_tokens": 26}

    def handler(request: httpx.Request) -> httpx.Response:
        msgs = json.loads(request.content.decode("utf-8"))["messages"]
        user = _last_user_text(msgs)
        results = _tool_results_after_user(msgs)
        if user == INPUTS["core-05"][0] and not results:
            calls: list[tuple[str, str, dict[str, Any]]] = [
                (
                    "c1",
                    "search_listings",
                    {"scope": "workspace", "max_monthly_rent_cny": 4500},
                ),
                (
                    "c2",
                    "search_listings",
                    {"scope": "platform", "max_monthly_rent_cny": 4500},
                ),
            ]
            if extra_pref_empty:
                calls.append(
                    (
                        "c0",
                        "update_workspace_preferences",
                        {"max_monthly_rent_cny": 4500, "preferences_text": ""},
                    )
                )
            body = _openai_sse(tool_calls=calls, usage=usage)
        elif user == INPUTS["core-05"][1] and not results:
            body = _openai_sse(
                tool_calls=[
                    (
                        "c3",
                        "search_listings",
                        {"scope": "workspace", "max_monthly_rent_cny": 4500},
                    )
                ],
                usage=usage,
            )
        elif user == INPUTS["core-05"][2] and not results:
            ws = next(
                json.loads(m["content"])
                for m in reversed(msgs)
                if m.get("role") == "tool"
                and json.loads(m["content"]).get("scope") == "workspace"
            )
            body = _openai_sse(
                tool_calls=[
                    (
                        "c4",
                        "compare_listings",
                        {
                            "scope": "workspace",
                            "listing_ids": [x["id"] for x in ws["matches"]],
                            "overrides": {"max_monthly_rent_cny": 4500},
                        },
                    )
                ],
                usage=usage,
            )
        elif user == INPUTS["core-05"][3]:
            body = _openai_sse(content="请确认沿用4500元还是回到4000元？", usage=usage)
        elif user == INPUTS["core-05"][4] and not results:
            body = _openai_sse(
                tool_calls=[
                    (
                        "c5",
                        "search_listings",
                        {"scope": "workspace", "max_monthly_rent_cny": 4500},
                    )
                ],
                usage=usage,
            )
        elif user == INPUTS["core-05"][5] and not results:
            body = _openai_sse(
                tool_calls=[("c6", "search_listings", {"scope": "workspace"})],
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
                content=f"按通勤估算 {best['title']} 最短。", usage=usage
            )
        elif results:
            parts = []
            for r in results:
                data = json.loads(r["content"])
                if "matches" not in data:
                    continue
                m = "、".join(x["title"] for x in data["matches"]) or "无"
                p = "、".join(x["title"] for x in data["pending_confirmation"]) or "无"
                parts.append(f"合格：{m}；待补全：{p}")
            prefix = (
                "安静优先为软偏好，噪声仍需核实。"
                if user == INPUTS["core-05"][0]
                else ""
            )
            body = _openai_sse(content=f"{prefix}{' '.join(parts)}。", usage=usage)
        else:
            body = _openai_sse(content="收到。", usage=usage)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=body
        )

    return httpx.MockTransport(handler)


def _mixed_08_transport() -> httpx.MockTransport:
    usage = {"prompt_tokens": 18, "completion_tokens": 8, "total_tokens": 26}

    def handler(request: httpx.Request) -> httpx.Response:
        msgs = json.loads(request.content.decode("utf-8"))["messages"]
        user = _last_user_text(msgs)
        results = _tool_results_after_user(msgs)
        if user == INPUTS["mixed-08"][0] and not results:
            body = _openai_sse(
                tool_calls=[
                    (
                        "m1",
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
                for m in reversed(msgs)
                if m.get("role") == "tool"
                and json.loads(m["content"]).get("scope") == "platform"
            )
            target = next(x for x in pf["matches"] if x["title"] == "西兴里开间")
            body = _openai_sse(
                tool_calls=[
                    (
                        "m2",
                        "save_external_candidate",
                        {"snapshot_ids": [target["snapshot_id"]]},
                    )
                ],
                usage=usage,
            )
        elif user == INPUTS["mixed-08"][1] and results:
            last_id = results[-1].get("tool_call_id")
            if last_id == "m2":
                body = _openai_sse(
                    tool_calls=[
                        (
                            "m3",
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
            elif last_id == "m3":
                body = _openai_sse(
                    tool_calls=[
                        (
                            "m4",
                            "record_workspace_memory",
                            {"category": "preference", "content": "优先采光"},
                        )
                    ],
                    usage=usage,
                )
            elif last_id == "m4":
                body = _openai_sse(
                    tool_calls=[
                        (
                            "m5",
                            "update_workspace_preferences",
                            {"max_monthly_rent_cny": 4500},
                        )
                    ],
                    usage=usage,
                )
            elif last_id == "m5":
                body = _openai_sse(
                    tool_calls=[("m6", "search_listings", {"scope": "workspace"})],
                    usage=usage,
                )
            else:
                ws = json.loads(results[-1]["content"])
                m = "、".join(x["title"] for x in ws["matches"]) or "无"
                p = "、".join(x["title"] for x in ws["pending_confirmation"]) or "无"
                body = _openai_sse(
                    content=f"已跳过西兴里开间，已补录手录庭院，已记录优先采光，已更新预算。合格：{m}；待补全：{p}。",
                    usage=usage,
                )
        elif results:
            data = json.loads(results[-1]["content"])
            m = "、".join(x["title"] for x in data["matches"]) or "无"
            p = "、".join(x["title"] for x in data["pending_confirmation"]) or "无"
            body = _openai_sse(content=f"合格：{m}；待补全：{p}。", usage=usage)
        else:
            body = _openai_sse(content="收到。", usage=usage)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=body
        )

    return httpx.MockTransport(handler)


def test_default_off_zero_wrapping_and_env_does_not_leak_to_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace_root = tmp_path / "trace-root"
    monkeypatch.setattr(local_trace_mod, "LOCAL_TRACE_ROOT", trace_root)
    monkeypatch.delenv("RENT_AGENT_LOCAL_TRACE", raising=False)
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://mock.invalid/v1")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "mock-m")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-env-secret-123")

    default_settings = V2ModelSettings(
        _env_file=None,
        model_provider="openai",
        model_url="https://mock.invalid/v1",
        model_name="mock-m",
        model_key="sk-default-off",  # type: ignore[arg-type]
    )
    assert default_settings.local_trace is False
    provider = build_v2_model_provider(default_settings)
    assert type(provider) is HttpModelProvider
    assert provider._transport is None

    # Eval without --local-debug must ignore RENT_AGENT_LOCAL_TRACE=true in env.
    monkeypatch.setenv("RENT_AGENT_LOCAL_TRACE", "true")
    report = v2_dialogue_model.run_model_case(
        "core-05",
        tmp_path / "eval-no-debug",
        transport=_core_05_transport(),
        _env_file=None,
    )
    assert report["passed"] is True
    assert not trace_root.exists()


def test_real_v2_app_with_local_trace_httpcore_stages_and_write_failure_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    trace_root = tmp_path / "dev-trace"
    monkeypatch.setattr(local_trace_mod, "LOCAL_TRACE_ROOT", trace_root)
    seen_bodies: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            seen_bodies.append(json.loads(raw))
            payload = _openai_sse(
                content="本机开发调试回复。",
                usage={"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16},
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        secret = "sk-dev-secret-9988"
        settings = V2ModelSettings(
            _env_file=None,
            model_provider="openai",
            model_url=f"http://127.0.0.1:{server.server_port}/v1",
            model_name="dev-mock",
            model_key=secret,  # type: ignore[arg-type]
            local_trace=True,
        )
        app = create_v2_app(
            db_settings=V2DatabaseSettings(
                _env_file=None, sqlite_path=str(tmp_path / "v2.db")
            ),
            vector_settings=V2VectorSettings(
                _env_file=None, chroma_path=str(tmp_path / "chroma")
            ),
            model_settings=settings,
        )
        with TestClient(app) as client:
            sess = client.post("/api/workspaces/default/sessions", json={}).json()
            resp = client.post(
                f"/api/workspaces/default/sessions/{sess['id']}/messages",
                json={
                    "client_request_id": "dev_req_1",
                    "history_generation": 0,
                    "text": "想找杭州4500以内的房子",
                },
            )
            assert resp.status_code == 202
            for _ in range(200):
                view = client.get(
                    f"/api/workspaces/default/sessions/{sess['id']}"
                ).json()
                if not view["active_task"]:
                    break
                threading.Event().wait(0.01)
            assert len(seen_bodies) == 1

        files = list(trace_root.glob("dev-*.jsonl"))
        assert len(files) == 1
        events = _read_jsonl(files[0])
        http_ev = next(e for e in events if e["event"] == "http_attempt")
        model_ev = next(e for e in events if e["event"] == "model_call")
        assert (
            http_ev["logical_request_id"] == model_ev["logical_request_id"] == "mreq_1"
        )
        assert http_ev["attempt_seq"] == 1
        assert http_ev["status_code"] == 200
        assert http_ev["stage"] != "unknown"
        assert model_ev["request"]["tools"]
        assert model_ev["response"]["usage"]["total_tokens"] == 16
        assert secret not in files[0].read_text(encoding="utf-8")

        # Write failure warns without impacting business return.
        rec = build_local_trace_recorder(run_id="fail-write", trace_root=trace_root)
        assert rec is not None
        monkeypatch.setattr(
            Path,
            "open",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError("disk full")),
        )
        with caplog.at_level("WARNING"):
            rec.write_event("test_evt", {"k": "v"})
        assert "Local trace write failed (OSError)" in caplog.text
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_interleaved_200_then_connect_error_has_null_http_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    debug_root = tmp_path / "dbg" / "v2-dialogue-debug"
    trace_root = debug_root.parent / "v2-local-trace"
    monkeypatch.setattr(v2_dialogue_local_debug, "LOCAL_DEBUG_ROOT", debug_root)
    monkeypatch.setattr(local_trace_mod, "LOCAL_TRACE_ROOT", None)
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://mock-ce.invalid/v1")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "mock-ce")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-ce-secret")

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_openai_sse(content="请问沿用刚才条件还是按原预算找房？"),
            )
        raise httpx.ConnectError("connection dropped", request=request)

    collector: list[v2_dialogue_local_debug.LocalDebugCaseCapture] = []
    report = v2_dialogue_model.run_model_case(
        "core-05",
        tmp_path / "out-ce",
        transport=httpx.MockTransport(handler),
        _env_file=None,
        local_debug_collector=collector,
    )
    assert report["passed"] is False
    assert report["failure"]["error_code"] == "transport_error"
    assert report["failure"]["http_status"] is None

    jsonl_files = list(trace_root.glob("eval-core-05-*.jsonl"))
    assert len(jsonl_files) == 1
    events = _read_jsonl(jsonl_files[0])
    attempts = [e for e in events if e["event"] == "http_attempt"]
    assert [
        (a["logical_request_id"], a["status_code"], a["error_type"]) for a in attempts
    ] == [
        ("mreq_1", 200, None),
        ("mreq_2", None, "ConnectError"),
    ]
    assert attempts[0]["stage"] == "unknown"


def test_stream_interrupted_no_retry_and_pre_output_retry_with_interleaved_threads(
    tmp_path: Path,
) -> None:
    trace_root = tmp_path / "trace-retry"
    rec = build_local_trace_recorder(
        run_id="retry-test", trace_root=trace_root, extra_secrets=("sk-retry-secret",)
    )
    assert rec is not None

    class _Stream(httpx.SyncByteStream):
        def __init__(self, chunks: list[bytes], fail: bool) -> None:
            self._chunks = chunks
            self._fail = fail

        def __iter__(self) -> Iterator[bytes]:
            yield from self._chunks
            if self._fail:
                raise httpx.ReadError("boom")

        def close(self) -> None:
            return None

    cfg = ProviderConfig(
        provider="openai",
        base_url="https://mock.invalid/v1",
        model="mock-m",
        api_key="sk-retry-secret",
        max_retries=1,
        retry_backoff_seconds=0.0,
    )
    req = ModelRequest(
        messages=(ModelMessage(role="user", content=(TextBlock(text="hi"),)),)
    )

    # 1) Stream interrupted AFTER first delta -> NO retry (1 HTTP attempt).
    delta_chunk = (
        "data: "
        + json.dumps(
            {
                "id": "c1",
                "model": "m",
                "choices": [
                    {"index": 0, "delta": {"content": "先看"}, "finish_reason": None}
                ],
            },
            ensure_ascii=False,
        )
        + "\n\n"
    ).encode("utf-8")
    p1 = TracingModelProvider(
        build_model_provider(
            cfg,
            transport=TracingTransport(
                httpx.MockTransport(
                    lambda _r: httpx.Response(
                        200,
                        headers={"content-type": "text/event-stream"},
                        stream=_Stream([delta_chunk], fail=True),
                    )
                ),
                rec,
            ),
        ),
        rec,
    )
    with pytest.raises(ModelProtocolError) as err1:
        list(p1.stream(req))
    assert err1.value.code == "stream_interrupted"

    # 2) Failure BEFORE first output -> retries with attempt_seq=1,2 under same logical_request_id.
    attempt_n = 0

    def pre_output_handler(_r: httpx.Request) -> httpx.Response:
        nonlocal attempt_n
        attempt_n += 1
        if attempt_n == 1:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_Stream([], fail=True),
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_openai_sse(content="重试成功"),
        )

    p2 = TracingModelProvider(
        build_model_provider(
            cfg,
            transport=TracingTransport(httpx.MockTransport(pre_output_handler), rec),
        ),
        rec,
    )
    evs2 = list(p2.stream(req))
    assert any(
        isinstance(e, ResponseCompletedEvent) and e.response.stop_reason == "stop"
        for e in evs2
    )

    # 3) Concurrent interleaved requests: Thread A -> 200, Thread B -> ConnectError.
    entered_a = threading.Event()
    proceed_a = threading.Event()

    def interleaved_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        text = body["messages"][0]["content"]
        if text == "req-a":
            entered_a.set()
            proceed_a.wait(timeout=3.0)
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_openai_sse(content="ok-a"),
            )
        raise httpx.ConnectError("peer reset", request=request)

    p3 = TracingModelProvider(
        build_model_provider(
            ProviderConfig(
                provider="openai",
                base_url="https://mock.invalid/v1",
                model="mock-m",
                api_key="sk-retry-secret",
                max_retries=0,
            ),
            transport=TracingTransport(httpx.MockTransport(interleaved_handler), rec),
        ),
        rec,
    )
    req_a = ModelRequest(
        messages=(ModelMessage(role="user", content=(TextBlock(text="req-a"),)),)
    )
    req_b = ModelRequest(
        messages=(ModelMessage(role="user", content=(TextBlock(text="req-b"),)),)
    )
    res_a: list[Any] = []
    err_b: list[BaseException] = []

    def run_a() -> None:
        res_a.extend(p3.stream(req_a))

    def run_b() -> None:
        assert entered_a.wait(timeout=3.0)
        try:
            list(p3.stream(req_b))
        except BaseException as exc:
            err_b.append(exc)
        finally:
            proceed_a.set()

    ta = Thread(target=run_a)
    tb = Thread(target=run_b)
    ta.start()
    tb.start()
    ta.join(timeout=5.0)
    tb.join(timeout=5.0)
    assert any(isinstance(e, ResponseCompletedEvent) for e in res_a)
    assert len(err_b) == 1 and isinstance(err_b[0], ModelProtocolError)

    assert rec.path is not None
    events = _read_jsonl(rec.path)
    m1_attempts = [
        e
        for e in events
        if e["event"] == "http_attempt" and e["logical_request_id"] == "mreq_1"
    ]
    m1_stream_err = [
        e
        for e in events
        if e["event"] == "http_stream_error" and e["logical_request_id"] == "mreq_1"
    ]
    m1_call = next(
        e
        for e in events
        if e["event"] == "model_call" and e["logical_request_id"] == "mreq_1"
    )
    assert len(m1_attempts) == 1
    assert len(m1_stream_err) == 1 and m1_stream_err[0]["error_type"] == "ReadError"
    assert m1_call["stream"]["partial_text"] == "先看"
    assert m1_call["error"]["error_code"] == "stream_interrupted"

    m2_attempts = [
        e
        for e in events
        if e["event"] == "http_attempt" and e["logical_request_id"] == "mreq_2"
    ]
    m2_call = next(
        e
        for e in events
        if e["event"] == "model_call" and e["logical_request_id"] == "mreq_2"
    )
    assert [a["attempt_seq"] for a in m2_attempts] == [1, 2]
    assert m2_call["completed"] is True

    by_req = {
        e["logical_request_id"]: (e["status_code"], e["error_type"])
        for e in events
        if e["event"] == "http_attempt"
        and e["logical_request_id"] in ("mreq_3", "mreq_4")
    }
    assert set(by_req.values()) == {(200, None), (None, "ConnectError")}


def test_eval_both_cases_isolation_and_strict_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    debug_root = tmp_path / "iso" / "v2-dialogue-debug"
    trace_root = debug_root.parent / "v2-local-trace"
    monkeypatch.setattr(v2_dialogue_local_debug, "LOCAL_DEBUG_ROOT", debug_root)
    monkeypatch.setattr(local_trace_mod, "LOCAL_TRACE_ROOT", None)
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://mock-cases.invalid/v1")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "mock-cases")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-cases-secret")

    for case, transport in (
        ("core-05", _core_05_transport()),
        ("mixed-08", _mixed_08_transport()),
    ):
        collector: list[v2_dialogue_local_debug.LocalDebugCaseCapture] = []
        out_dir = tmp_path / f"out-{case}"
        report = v2_dialogue_model.run_model_case(
            case,
            out_dir,
            transport=transport,
            _env_file=None,
            local_debug_collector=collector,
        )
        assert report["passed"] is True
        share_text = json.dumps(report, ensure_ascii=False)
        assert "请确认沿用4500元" not in share_text
        assert "已跳过西兴里开间" not in share_text
        assert "v2_local_trace" not in share_text

    # Variant with extra unknown preference field & preferences_text="" in core-05.
    bad_pref_collector: list[v2_dialogue_local_debug.LocalDebugCaseCapture] = []
    bad_pref_report = v2_dialogue_model.run_model_case(
        "core-05",
        tmp_path / "out-core05-pref",
        transport=_core_05_transport(extra_pref_empty=True),
        _env_file=None,
        local_debug_collector=bad_pref_collector,
    )
    assert bad_pref_report["passed"] is False

    mixed_jsonl = next(trace_root.glob("eval-mixed-08-*.jsonl"))
    mixed_events = _read_jsonl(mixed_jsonl)
    snapshots = [e for e in mixed_events if e["event"] == "turn_snapshot"]
    turn3 = next(s for s in snapshots if s["turn"] == 3)
    turn_last = snapshots[-1]
    assert any(
        a["tool"] == "save_external_candidate" and a["status"] == "rejected"
        for a in turn3["approvals"]
    )
    assert "手录庭院" in turn_last["db"]["listings"]
    assert "西兴里开间" not in turn_last["db"]["listings"]
    assert snapshots[0]["db"]["workspace"]["preferences_text"] == ""
    assert turn_last["db"]["workspace"]["preferences_text"] == ""
    m5_call = next(
        e
        for e in mixed_events
        if e["event"] == "model_call"
        and e.get("response")
        and any(
            b.get("type") == "tool_call"
            and b.get("name") == "update_workspace_preferences"
            for b in e["response"]["content"]
        )
    )
    m5_tc = next(
        b
        for b in m5_call["response"]["content"]
        if b.get("type") == "tool_call"
        and b.get("name") == "update_workspace_preferences"
    )
    assert "preferences_text" not in m5_tc["arguments"]

    core_jsonls = sorted(trace_root.glob("eval-core-05-*.jsonl"))
    assert len(core_jsonls) == 2
    core_pass_events = _read_jsonl(core_jsonls[0])
    core_turn1 = next(
        e for e in core_pass_events if e["event"] == "turn_snapshot" and e["turn"] == 1
    )
    assert core_turn1["db"]["workspace"]["preferences_text"] == ""
    core_pref_events = _read_jsonl(core_jsonls[1])
    pref_http = next(e for e in core_pref_events if e["event"] == "http_attempt")
    assert pref_http["body"]["messages"]
    pref_call = next(e for e in core_pref_events if e["event"] == "model_call")
    assert any(
        b.get("name") == "update_workspace_preferences"
        and b.get("arguments", {}).get("preferences_text") == ""
        for b in pref_call["response"]["content"]
        if b.get("type") == "tool_call"
    )

    # Redaction check: auth, keys, cookies, URL-with-key, thinking, stringified args, raw error body.
    red_rec = build_local_trace_recorder(
        run_id="redact", trace_root=trace_root, extra_secrets=("sk-redact-999",)
    )
    assert red_rec is not None
    red_req = ModelRequest(
        messages=(
            ModelMessage(
                role="user",
                content=(
                    TextBlock(
                        text="Authorization: Bearer tok123 Cookie: sessionid=abc999 https://usr:pwd@gw.invalid/v1?api_key=k999 <thinking>secret cot</thinking>"
                    ),
                    ThinkingBlock(text="internal-cot-secret", signature="sig-123"),
                    ToolCallBlock(
                        id="tc1",
                        name="update_workspace_preferences",
                        arguments={
                            "preferences_text": "",
                            "nullable_pref": None,
                            "raw_json": json.dumps(
                                {
                                    "api_key": "sk-redact-999",
                                    "url": "https://u:p@h.invalid/p?token=tok123",
                                    "note": "<thought>cot2</thought>",
                                }
                            ),
                        },
                    ),
                    ToolResultBlock(
                        tool_call_id="tc1",
                        name="update_workspace_preferences",
                        content="x-api-key: sk-redact-999",
                    ),
                ),
            ),
        ),
        tools=(
            ToolDefinition(name="t", description="d", input_schema={"type": "object"}),
        ),
    )

    def err_handler(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="RAW_UPSTREAM_BODY_SECRET_PAYLOAD")

    p_err = TracingModelProvider(
        build_model_provider(
            ProviderConfig(
                provider="openai",
                base_url="https://mock.invalid/v1",
                model="m",
                api_key="sk-redact-999",
                max_retries=0,
            ),
            transport=TracingTransport(httpx.MockTransport(err_handler), red_rec),
        ),
        red_rec,
    )
    with pytest.raises(ModelProtocolError):
        p_err.generate(red_req)
    assert red_rec.path is not None
    blob = red_rec.path.read_text(encoding="utf-8")
    for forbidden in (
        "sk-redact-999",
        "tok123",
        "abc999",
        "usr:pwd",
        "k999",
        "internal-cot-secret",
        "sig-123",
        "secret cot",
        "cot2",
        "RAW_UPSTREAM_BODY_SECRET_PAYLOAD",
    ):
        assert forbidden not in blob
    assert '"preferences_text": ""' in blob
    assert '"nullable_pref": null' in blob


def test_tracing_transport_closes_inner_pool_and_provider_close(
    tmp_path: Path,
) -> None:
    rec = build_local_trace_recorder(run_id="close-pool", trace_root=tmp_path)
    assert rec is not None
    closed_calls = 0

    class _PoolSpyTransport(httpx.BaseTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"ok": True})

        def close(self) -> None:
            nonlocal closed_calls
            closed_calls += 1

    tr = TracingTransport(_PoolSpyTransport(), rec)
    tr.close()
    assert closed_calls == 1

    real_http = httpx.HTTPTransport(trust_env=False, proxy=None)
    provider = TracingModelProvider(
        build_model_provider(
            ProviderConfig(
                provider="openai",
                base_url="https://mock.invalid/v1",
                model="m",
                api_key="sk-close",
                max_retries=0,
            ),
            transport=TracingTransport(real_http, rec),
        ),
        rec,
    )
    provider.close()
    rec.write_event("after_close", {"ok": True})
    assert rec.path is not None and not rec.path.exists()
    assert isinstance(real_http._pool, httpcore.ConnectionPool)
    assert real_http._pool._connections == []

    # Caller-injected model_provider belongs to the caller; v2_main lifespan shutdown
    # must NOT close it (and built-in HttpModelProvider uses per-call httpx.Client).
    lifespan_closed = 0

    class _FakeClosableProvider:
        config = None

        def generate(self, request: ModelRequest) -> Never:
            raise AssertionError("Unexpected generation during lifespan test")

        def stream(
            self, request: ModelRequest, *, cancel_event: threading.Event | None = None
        ) -> Never:
            raise AssertionError("Unexpected stream during lifespan test")

        def close(self) -> None:
            nonlocal lifespan_closed
            lifespan_closed += 1

    app = create_v2_app(
        db_settings=V2DatabaseSettings(
            _env_file=None, sqlite_path=str(tmp_path / "v2.db")
        ),
        vector_settings=V2VectorSettings(
            _env_file=None, chroma_path=str(tmp_path / "chroma")
        ),
        model_provider=_FakeClosableProvider(),
    )
    with TestClient(app) as client:
        assert client.get("/api/workspaces/default/sessions").status_code == 200
    assert lifespan_closed == 0


def test_immediate_start_and_midstream_progress_no_cross_chunk_leak(
    tmp_path: Path,
) -> None:
    rec = build_local_trace_recorder(
        run_id="midstream",
        trace_root=tmp_path,
        extra_secrets=("tok-split-999",),
    )
    assert rec is not None

    trace_path = rec.path
    assert trace_path is not None

    def _sse_chunk(text: str) -> bytes:
        return (
            "data: "
            + json.dumps(
                {
                    "id": "c-mid",
                    "model": "m",
                    "choices": [
                        {"index": 0, "delta": {"content": text}, "finish_reason": None}
                    ],
                },
                ensure_ascii=False,
            )
            + "\n\n"
        ).encode("utf-8")

    saw_started_mid_request = False

    class _SplitStream(httpx.SyncByteStream):
        def __init__(self) -> None:
            self.yielded_all = False

        def __iter__(self) -> Iterator[bytes]:
            yield _sse_chunk("Bearer tok")
            yield _sse_chunk("-split-999 <thin")
            yield _sse_chunk("king>hidden-cot-mid")
            self.yielded_all = True
            raise httpx.ReadError("midstream cut")

        def close(self) -> None:
            return None

    class _InspectTransport(httpx.BaseTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            nonlocal saw_started_mid_request
            if trace_path.exists():
                events = _read_jsonl(trace_path)
                saw_started_mid_request = any(
                    e["event"] == "model_call_started"
                    and e["logical_request_id"] == "mreq_1"
                    for e in events
                )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_SplitStream(),
            )

    provider = TracingModelProvider(
        build_model_provider(
            ProviderConfig(
                provider="openai",
                base_url="https://mock.invalid/v1",
                model="mock-m",
                api_key="sk-mid-secret",
                max_retries=0,
            ),
            transport=TracingTransport(_InspectTransport(), rec),
        ),
        rec,
    )
    req = ModelRequest(
        messages=(ModelMessage(role="user", content=(TextBlock(text="hi"),)),)
    )
    it = iter(provider.stream(req))
    first_ev = next(it)
    assert first_ev.type == "text_delta"
    assert saw_started_mid_request is True
    mid_blob = trace_path.read_text(encoding="utf-8")
    mid_events = _read_jsonl(trace_path)
    assert any(e["event"] == "model_stream_progress" for e in mid_events)
    assert "tok-split-999" not in mid_blob
    assert "hidden-cot-mid" not in mid_blob

    with pytest.raises(ModelProtocolError) as exc_info:
        list(it)
    assert exc_info.value.code == "stream_interrupted"
    final_blob = trace_path.read_text(encoding="utf-8")
    assert "tok-split-999" not in final_blob
    assert "hidden-cot-mid" not in final_blob


def test_eval_budget_exceeded_not_counted_and_unverified_zero_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    debug_root = tmp_path / "bgt" / "v2-dialogue-debug"
    trace_root = debug_root.parent / "v2-local-trace"
    monkeypatch.setattr(v2_dialogue_local_debug, "LOCAL_DEBUG_ROOT", debug_root)
    monkeypatch.setattr(local_trace_mod, "LOCAL_TRACE_ROOT", None)
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://mock-bgt.invalid/v1")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "mock-bgt")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-bgt-secret")

    collector: list[v2_dialogue_local_debug.LocalDebugCaseCapture] = []
    report = v2_dialogue_model.run_model_case(
        "core-05",
        tmp_path / "out-bgt",
        transport=_core_05_transport(),
        max_http_calls=1,
        _env_file=None,
        local_debug_collector=collector,
    )
    assert report["passed"] is False
    assert report["failure"]["error_code"] == "model_call_budget_exceeded"
    jsonl_file = next(trace_root.glob("eval-core-05-*.jsonl"))
    events = _read_jsonl(jsonl_file)
    attempts = [e for e in events if e["event"] == "http_attempt"]
    assert len(attempts) == 1
    assert any(
        e["event"] == "model_call"
        and (e.get("error") or {}).get("error_code") == "model_call_budget_exceeded"
        for e in events
    )
    # Config error before provenance verification must leave zero trace files.
    monkeypatch.delenv("RENT_AGENT_MODEL_KEY", raising=False)
    bad_root = tmp_path / "unverified-trace"
    monkeypatch.setattr(local_trace_mod, "LOCAL_TRACE_ROOT", bad_root)
    err_report = v2_dialogue_model.run_model_case(
        "core-05",
        tmp_path / "out-unverified",
        transport=_core_05_transport(),
        _env_file=None,
        local_debug_collector=[],
    )
    assert err_report["passed"] is False
    assert not bad_root.exists()

    # Provenance verification failure after config resolution must leave zero trace files
    # and must not mutate observed_provider._inner / guarded_transport._inner.
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-bgt-secret")
    prov_root = tmp_path / "provenance-fail-trace"
    monkeypatch.setattr(local_trace_mod, "LOCAL_TRACE_ROOT", prov_root)
    monkeypatch.setattr(
        v2_dialogue_model,
        "verify_execution_provenance",
        lambda *_a, **_kw: False,
    )
    saw_inner_unchanged = False
    orig_exec = v2_dialogue_model.execute_v2_case

    def _spy_exec(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal saw_inner_unchanged
        mp = kwargs["model_provider"]
        saw_inner_unchanged = isinstance(
            mp._inner, local_trace_mod.TracingModelProvider
        ) and isinstance(
            mp._inner._inner._transport._inner, local_trace_mod.TracingTransport
        )
        return orig_exec(*args, **kwargs)

    monkeypatch.setattr(v2_dialogue_model, "execute_v2_case", _spy_exec)
    prov_report = v2_dialogue_model.run_model_case(
        "core-05",
        tmp_path / "out-prov-fail",
        transport=_core_05_transport(),
        _env_file=None,
        local_debug_collector=[],
    )
    assert saw_inner_unchanged is True
    assert prov_report["passed"] is True
    assert not prov_root.exists()


def test_short_extra_secrets_and_multivalue_cookie_redaction(tmp_path: Path) -> None:
    rec = build_local_trace_recorder(
        run_id="short-cookie",
        trace_root=tmp_path,
        extra_secrets=("xQ9", "", "   ", None),
    )
    assert rec is not None
    assert rec._secrets == ("xQ9",)
    rec.write_event(
        "note_event",
        {
            "note": "hidden xQ9",
            "message": "Cookie: first=cA123; second=cB456",
            "set_cookie": (
                "Set-Cookie: sid=s123; Expires=Wed, 21 Oct 2015 07:28:00 GMT; "
                "Path=/; HttpOnly, csrf=c999; Secure"
            ),
            "quoted_cookie": 'Cookie: "q1=v1; q2=v2"',
            "json_headers": json.dumps({"Cookie": "j1=a; j2=b"}),
            "preferences_text": "",
            "nullable_pref": None,
            "quiet_note": "靠里",
            "normal_message": "安静优先，预算4500",
        },
    )
    assert rec.path is not None
    blob = rec.path.read_text(encoding="utf-8")
    for secret in (
        "xQ9",
        "cA123",
        "cB456",
        "s123",
        "c999",
        "q1=v1",
        "q2=v2",
        "j1=a",
        "j2=b",
    ):
        assert secret not in blob
    [event] = _read_jsonl(rec.path)
    assert event["note"] == "hidden [REDACTED]"
    assert event["message"] == "Cookie:[REDACTED]"
    assert event["set_cookie"] == "Set-Cookie:[REDACTED]"
    assert event["quoted_cookie"] == "Cookie:[REDACTED]"
    assert json.loads(event["json_headers"]) == {"Cookie": "[REDACTED]"}
    assert event["preferences_text"] == ""
    assert event["nullable_pref"] is None
    assert event["quiet_note"] == "靠里"
    assert event["normal_message"] == "安静优先，预算4500"


def test_traced_provider_preserves_proxy_no_proxy_and_url_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace_root = tmp_path / "proxy-trace"
    monkeypatch.setattr(local_trace_mod, "LOCAL_TRACE_ROOT", trace_root)
    req = ModelRequest(
        messages=(ModelMessage(role="user", content=(TextBlock(text="hi"),)),)
    )

    # 1) Under HTTPS_PROXY, https://dummy.invalid selects HTTPProxy (not ConnectionPool);
    # with NO_PROXY=dummy.invalid, it falls back to ConnectionPool.
    with mock.patch.dict(os.environ, {"HTTPS_PROXY": "http://127.0.0.1:1"}, clear=True):
        settings = V2ModelSettings(
            _env_file=None,
            model_provider="openai",
            model_url="https://dummy.invalid/v1",
            model_name="mock-m",
            model_key="sk-proxy-secret",  # type: ignore[arg-type]
            local_trace=True,
        )
        provider = build_v2_model_provider(settings)
        assert isinstance(provider, TracingModelProvider)
        assert isinstance(provider._inner, HttpModelProvider)
        with provider._inner._build_client({}) as client:
            tr = client._transport_for_url(httpx.URL("https://dummy.invalid"))
            assert isinstance(tr, httpx.HTTPTransport)
            assert isinstance(tr._pool, httpcore.HTTPProxy)

    with (
        mock.patch.dict(
            os.environ,
            {"HTTPS_PROXY": "http://127.0.0.1:1", "NO_PROXY": "dummy.invalid"},
            clear=True,
        ),
        provider._inner._build_client({}) as client,
    ):
        tr = client._transport_for_url(httpx.URL("https://dummy.invalid"))
        assert isinstance(tr, httpx.HTTPTransport)
        assert isinstance(tr._pool, httpcore.ConnectionPool)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            payload = json.dumps(
                {
                    "id": "chatcmpl-proxy",
                    "model": "mock-m",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "直连成功 pwd99 qSecret99",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                },
                ensure_ascii=False,
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # 2) Even when localhost:{port} is live, HTTP_PROXY routes through 127.0.0.1:1 and fails,
        # recording the failure stage and sanitized base URL in http_attempt.
        with mock.patch.dict(
            os.environ, {"HTTP_PROXY": "http://127.0.0.1:1"}, clear=True
        ):
            proxied_provider = build_v2_model_provider(
                V2ModelSettings(
                    _env_file=None,
                    model_provider="openai",
                    model_url=f"http://localhost:{server.server_port}/v1",
                    model_name="mock-m",
                    model_key="sk-proxy-secret",  # type: ignore[arg-type]
                    local_trace=True,
                )
            )
            assert isinstance(proxied_provider, TracingModelProvider)
            with pytest.raises(ModelProtocolError) as err:
                proxied_provider.generate(req)
            assert err.value.code == "transport_error"

        events = _read_jsonl(next(trace_root.glob("dev-*.jsonl")))
        proxy_attempt = next(e for e in events if e["event"] == "http_attempt")
        assert (
            proxy_attempt["url"]
            == f"http://localhost:{server.server_port}/v1/chat/completions"
        )
        assert proxy_attempt["status_code"] is None
        assert proxy_attempt["error_type"] == "ConnectError"
        assert proxy_attempt["failed_stage"] == "connection.connect_tcp.failed"

        # 3) With NO_PROXY=localhost, the exact same server succeeds directly while
        # credential password/query secrets from model_url stay redacted.
        trace_root_noproxy = tmp_path / "noproxy-trace"
        monkeypatch.setattr(local_trace_mod, "LOCAL_TRACE_ROOT", trace_root_noproxy)
        with mock.patch.dict(
            os.environ,
            {"HTTP_PROXY": "http://127.0.0.1:1", "NO_PROXY": "localhost"},
            clear=True,
        ):
            noproxy_settings = V2ModelSettings(
                _env_file=None,
                model_provider="openai",
                model_url=f"http://usr:pwd99@localhost:{server.server_port}/v1?api_key=qSecret99",
                model_name="mock-m",
                model_key="sk-noproxy-secret",  # type: ignore[arg-type]
                local_trace=True,
            )
            noproxy_provider = build_v2_model_provider(noproxy_settings)
            assert isinstance(noproxy_provider, TracingModelProvider)
            resp = noproxy_provider.generate(req)
            assert resp.stop_reason == "stop"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    noproxy_file = next(trace_root_noproxy.glob("dev-*.jsonl"))
    noproxy_blob = noproxy_file.read_text(encoding="utf-8")
    assert "pwd99" not in noproxy_blob
    assert "qSecret99" not in noproxy_blob
    noproxy_attempt = next(
        e for e in _read_jsonl(noproxy_file) if e["event"] == "http_attempt"
    )
    assert noproxy_attempt["url"] == f"http://localhost:{server.server_port}/v1"
    assert noproxy_attempt["status_code"] == 200


def test_traced_provider_per_call_client_lifecycle_sequential_and_concurrent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace_root = tmp_path / "lifecycle-trace"
    monkeypatch.setattr(local_trace_mod, "LOCAL_TRACE_ROOT", trace_root)
    slow_entered = threading.Event()
    slow_release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            text = body["messages"][0]["content"]
            if text == "slow-stream":
                slow_entered.set()
                slow_release.wait(timeout=5.0)
            if body.get("stream"):
                payload = _openai_sse(content=f"ok:{text}")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            payload = json.dumps(
                {
                    "id": "chatcmpl-seq",
                    "model": "mock-m",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": f"ok:{text}"},
                            "finish_reason": "stop",
                        }
                    ],
                },
                ensure_ascii=False,
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = V2ModelSettings(
                _env_file=None,
                model_provider="openai",
                model_url=f"http://127.0.0.1:{server.server_port}/v1",
                model_name="mock-m",
                model_key="sk-lifecycle-secret",  # type: ignore[arg-type]
                local_trace=True,
            )
            provider = build_v2_model_provider(settings)
            assert isinstance(provider, TracingModelProvider)

            # Sequential calls reuse provider without closing future calls' clients.
            r1 = provider.generate(
                ModelRequest(
                    messages=(
                        ModelMessage(role="user", content=(TextBlock(text="s1"),)),
                    )
                )
            )
            s2 = list(
                provider.stream(
                    ModelRequest(
                        messages=(
                            ModelMessage(role="user", content=(TextBlock(text="s2"),)),
                        )
                    )
                )
            )
            assert isinstance(r1.content[0], TextBlock)
            assert r1.content[0].text == "ok:s1"
            assert any(
                isinstance(ev, ResponseCompletedEvent)
                and isinstance(ev.response.content[0], TextBlock)
                and ev.response.content[0].text == "ok:s2"
                for ev in s2
            )

            # Concurrent calls: fast Thread A finishes and closes its client while
            # Thread B is still in-flight; Thread B must complete cleanly.
            b_events: list[Any] = []
            b_errors: list[BaseException] = []

            def run_b() -> None:
                try:
                    b_events.extend(
                        provider.stream(
                            ModelRequest(
                                messages=(
                                    ModelMessage(
                                        role="user",
                                        content=(TextBlock(text="slow-stream"),),
                                    ),
                                )
                            )
                        )
                    )
                except BaseException as exc:
                    b_errors.append(exc)

            tb = Thread(target=run_b)
            tb.start()
            assert slow_entered.wait(timeout=5.0)
            r_fast = provider.generate(
                ModelRequest(
                    messages=(
                        ModelMessage(role="user", content=(TextBlock(text="fast"),)),
                    )
                )
            )
            assert isinstance(r_fast.content[0], TextBlock)
            assert r_fast.content[0].text == "ok:fast"
            slow_release.set()
            tb.join(timeout=5.0)
            assert not b_errors
            assert any(
                isinstance(ev, ResponseCompletedEvent)
                and ev.response.content[0].text == "ok:slow-stream"  # type: ignore[attr-defined]
                for ev in b_events
            )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    events = _read_jsonl(next(trace_root.glob("dev-*.jsonl")))
    attempts = [e for e in events if e["event"] == "http_attempt"]
    assert len(attempts) == 4
    assert all(a["status_code"] == 200 for a in attempts)
    assert len({a["logical_request_id"] for a in attempts}) == 4


def test_v2_app_lifespan_restart_and_relative_sqlite_protected_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.db as app_db

    # Relative sqlite_path must resolve via sqlite_database_path(BACKEND_DIR / ...)
    # so overlapping LOCAL_TRACE_ROOT is safely rejected without touching shutdown DB access.
    backend_dir = tmp_path / "backend-root"
    rel_db_dir = backend_dir / "rel_data"
    rel_db_dir.mkdir(parents=True)
    monkeypatch.setattr(app_db, "BACKEND_DIR", backend_dir)
    monkeypatch.setattr(local_trace_mod, "LOCAL_TRACE_ROOT", rel_db_dir)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            payload = _openai_sse(content="重入生命周期正常。")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = V2ModelSettings(
                _env_file=None,
                model_provider="openai",
                model_url=f"http://127.0.0.1:{server.server_port}/v1",
                model_name="dev-mock",
                model_key="sk-restart-secret",  # type: ignore[arg-type]
                local_trace=True,
            )
            overlap_app = create_v2_app(
                db_settings=V2DatabaseSettings(
                    _env_file=None, sqlite_path="rel_data/v2.db"
                ),
                vector_settings=V2VectorSettings(
                    _env_file=None, chroma_path=str(tmp_path / "chroma-overlap")
                ),
                model_settings=settings,
            )
            with TestClient(overlap_app) as client:
                assert client.get("/api/v2/status").json()["model_configured"] is True
            assert not list(rel_db_dir.glob("dev-*.jsonl"))

            # Repeated lifespan entry/exit on the same v2_app keeps tracing functional.
            good_trace = tmp_path / "restart-trace"
            monkeypatch.setattr(local_trace_mod, "LOCAL_TRACE_ROOT", good_trace)
            app = create_v2_app(
                db_settings=V2DatabaseSettings(
                    _env_file=None, sqlite_path=str(tmp_path / "restart-v2.db")
                ),
                vector_settings=V2VectorSettings(
                    _env_file=None, chroma_path=str(tmp_path / "restart-chroma")
                ),
                model_settings=settings,
            )
            for idx in range(2):
                previous_files = set(good_trace.glob("dev-*.jsonl"))
                with TestClient(app) as client:
                    sess = client.post(
                        "/api/workspaces/default/sessions", json={}
                    ).json()
                    resp = client.post(
                        f"/api/workspaces/default/sessions/{sess['id']}/messages",
                        json={
                            "client_request_id": f"restart_req_{idx}",
                            "history_generation": 0,
                            "text": "想找杭州4500以内的房子",
                        },
                    )
                    assert resp.status_code == 202
                    for _ in range(200):
                        view = client.get(
                            f"/api/workspaces/default/sessions/{sess['id']}"
                        ).json()
                        if not view["active_task"]:
                            break
                        threading.Event().wait(0.01)

                # Each lifespan rebuilds the model provider and its trace recorder.
                files = set(good_trace.glob("dev-*.jsonl"))
                assert previous_files < files
                (new_file,) = files - previous_files
                events = _read_jsonl(new_file)
                attempts = [e for e in events if e["event"] == "http_attempt"]
                assert [e["status_code"] for e in attempts] == [200]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_url_secret_extraction_skips_non_credential_params_and_keeps_mreq_correlation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _extract_url_secrets("https://dummy.invalid/v1?v=1") == ()
    assert (
        _scrub_text("mreq_1", _extract_url_secrets("https://dummy.invalid/v1?v=1"))
        == "mreq_1"
    )
    assert (
        _extract_url_secrets(
            "https://dummy.invalid/v1?api-version=2024-02-01&v=1&keyword=rent"
        )
        == ()
    )
    assert set(
        _extract_url_secrets(
            "https://usr:p%40ss@dummy.invalid/v1?api-version=2024-02-01&k=k1&key=k2&token=tok9&api_key=k999"
        )
    ) == {"p%40ss", "p@ss", "k1", "k2", "tok9", "k999"}

    trace_root = tmp_path / "url-param-trace"
    monkeypatch.setattr(local_trace_mod, "LOCAL_TRACE_ROOT", trace_root)
    settings = V2ModelSettings(
        _env_file=None,
        model_provider="openai",
        model_url="https://dummy.invalid/v1?v=1&api-version=2024-02-01",
        model_name="mock-m",
        model_key="sk-url-param-secret",  # type: ignore[arg-type]
        local_trace=True,
    )
    provider = build_v2_model_provider(settings)
    assert isinstance(provider, TracingModelProvider)
    assert isinstance(provider._inner, HttpModelProvider)
    provider._inner._transport = TracingTransport(
        httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                json={
                    "id": "chatcmpl-url",
                    "model": "mock-m",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "版本2024-02-01共1条",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        ),
        provider._recorder,
    )
    provider.generate(
        ModelRequest(
            messages=(ModelMessage(role="user", content=(TextBlock(text="hi"),)),)
        )
    )
    events = _read_jsonl(next(trace_root.glob("dev-*.jsonl")))
    http_ev = next(e for e in events if e["event"] == "http_attempt")
    model_ev = next(e for e in events if e["event"] == "model_call")
    assert http_ev["logical_request_id"] == model_ev["logical_request_id"] == "mreq_1"
    assert model_ev["response"]["content"][0]["text"] == "版本2024-02-01共1条"


def test_structural_before_literal_single_char_and_short_auth_cookie_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 1) Structural scrubbing runs before literal secrets, preserves markers, and never drops 1-char secrets.
    scrubbed_think = _scrub_text("<think>MARK</think>", ("t",))
    assert scrubbed_think == "[REDACTED_REASONING]"
    assert "MARK" not in scrubbed_think

    scrubbed_marker = _scrub_text("<think>MARK</think> val=E end E", ("E",))
    assert scrubbed_marker == "[REDACTED_REASONING] val=[REDACTED] end [REDACTED]"

    scrubbed_single = _scrub_text("plain t val", ("t",))
    assert scrubbed_single == "plain [REDACTED] val"

    # 2) Short Bearer/Basic tokens (including 3-char xQ9 and 1-char) must be redacted.
    for header in (
        "Authorization: Bearer xQ9",
        "Authorization: Basic xQ9",
        "Proxy-Authorization: Basic YQ==",
        'Authorization: Bearer "xQ9"',
        "Authorization: Basic a",
    ):
        cleaned = _scrub_text(header, ())
        assert "xQ9" not in cleaned
        assert "YQ==" not in cleaned
        assert cleaned.endswith("[REDACTED]")

    # 3) Empty cookie value in comma-separated Set-Cookie / Cookie must not leak trailing cookies.
    for cookie_line in (
        "Set-Cookie: a=1, deleted=; Path=/, sid=s999; HttpOnly",
        "Set-Cookie: deleted=; Path=/, sid=s999; HttpOnly",
        "Cookie: a=1; deleted=; sid=s999",
    ):
        cleaned = _scrub_text(cookie_line, ())
        assert "s999" not in cleaned
        assert cleaned in ("Set-Cookie:[REDACTED]", "Cookie:[REDACTED]")

    # 4) Single-character real secrets cannot be safely traced globally; disable recording with clear warning.
    trace_root = tmp_path / "single-char-disabled"
    monkeypatch.setattr(local_trace_mod, "LOCAL_TRACE_ROOT", trace_root)
    with caplog.at_level("WARNING"):
        rec = build_local_trace_recorder(
            run_id="single-char",
            trace_root=trace_root,
            extra_secrets=("t",),
        )
    assert rec is None
    assert "Local trace disabled:" in caplog.text
    assert not trace_root.exists()

    caplog.clear()
    with caplog.at_level("WARNING"):
        provider_from_key = build_v2_model_provider(
            V2ModelSettings(
                _env_file=None,
                model_provider="openai",
                model_url="https://dummy.invalid/v1",
                model_name="mock-m",
                model_key="t",  # type: ignore[arg-type]
                local_trace=True,
            )
        )
    assert type(provider_from_key) is HttpModelProvider
    assert "Local trace disabled:" in caplog.text
    assert not trace_root.exists()

    caplog.clear()
    with caplog.at_level("WARNING"):
        provider_from_url = build_v2_model_provider(
            V2ModelSettings(
                _env_file=None,
                model_provider="openai",
                model_url="https://dummy.invalid/v1?k=1",
                model_name="mock-m",
                model_key="sk-real-secret",  # type: ignore[arg-type]
                local_trace=True,
            )
        )
    assert type(provider_from_url) is HttpModelProvider
    assert "Local trace disabled:" in caplog.text
    assert not trace_root.exists()
