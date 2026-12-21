import json
from collections.abc import Iterator
from pathlib import Path
from threading import Event

import httpx
import pytest

from app.llm import (
    HttpModelProvider,
    ImageBlock,
    ModelCapabilities,
    ModelMessage,
    ModelProtocolError,
    ModelRequest,
    ProviderConfig,
    ProviderName,
    ResponseCompletedEvent,
    TextBlock,
    TextDeltaEvent,
    ThinkingBlock,
    ThinkingDeltaEvent,
    ToolCallBlock,
    ToolCallEvent,
    ToolDefinition,
    ToolResultBlock,
    build_model_provider,
)
from app.llm import errors as llm_errors

FIXTURES = json.loads(
    (
        Path(__file__).parent / "fixtures" / "llm_replay" / "protocol_streams.json"
    ).read_text(encoding="utf-8")
)

SAMPLE_TOOLS = (
    ToolDefinition(
        name="search_listings",
        description="查询房源",
        input_schema={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    ),
)
SAMPLE_PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="


class _ChunkedStream(httpx.SyncByteStream):
    def __init__(self, lines: list[str], *, fail_after: int | None = None) -> None:
        self._lines = lines
        self._fail_after = fail_after

    def __iter__(self) -> Iterator[bytes]:
        for idx, line in enumerate(self._lines):
            if self._fail_after is not None and idx >= self._fail_after:
                raise httpx.ReadError("simulated mid-stream disconnect")
            yield (line + "\n").encode("utf-8")


def _sse_response(
    lines: list[str], *, status: int = 200, fail_after: int | None = None
) -> httpx.Response:
    return httpx.Response(
        status,
        headers={"content-type": "text/event-stream; charset=utf-8"},
        stream=_ChunkedStream(lines, fail_after=fail_after),
    )


def _make_provider(
    provider: ProviderName,
    handler,
    *,
    base_url: str = "https://mock.local/v1",
    api_key: str = "test-secret-key-12345",
    max_retries: int = 1,
    supports_vision: bool = True,
    sleeps: list[float] | None = None,
) -> HttpModelProvider:
    if provider == "anthropic" and base_url == "https://mock.local/v1":
        base_url = "https://mock.local"
    config = ProviderConfig(
        provider=provider,
        base_url=base_url,
        model=f"{provider}-test-model",
        api_key=api_key,
        max_retries=max_retries,
        retry_backoff_seconds=0.01,
        capabilities=ModelCapabilities(supports_vision=supports_vision),
    )
    return build_model_provider(
        config,
        transport=httpx.MockTransport(handler),
        sleep_fn=(sleeps.append if sleeps is not None else lambda _s: None),
    )


def _collect(
    provider: HttpModelProvider, request: ModelRequest, cancel: Event | None = None
):
    return list(provider.stream(request, cancel_event=cancel))


# --- OpenAI Chat Completions ---


def test_openai_chat_text_stream_usage_and_cache_key():
    seen: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/v1/chat/completions"
        assert req.headers["authorization"] == "Bearer test-secret-key-12345"
        seen.append(json.loads(req.content))
        return _sse_response(FIXTURES["openai_chat"]["text_stream"])

    provider = _make_provider("openai", handler)
    request = ModelRequest(
        messages=(
            ModelMessage(role="system", content=(TextBlock(text="静态指令"),)),
            ModelMessage(role="user", content=(TextBlock(text="看看滨江一居"),)),
        ),
        tools=SAMPLE_TOOLS,
        max_output_tokens=2048,
        cache_key="sess_chat_001",
    )
    events = _collect(provider, request)
    assert [e.text for e in events if isinstance(e, TextDeltaEvent)] == [
        "你好，",
        "请告诉我预算范围。",
    ]
    completed = [e for e in events if isinstance(e, ResponseCompletedEvent)]
    assert len(completed) == 1
    resp = completed[0].response
    assert resp.stop_reason == "stop"
    assert resp.usage is not None
    assert (
        resp.usage.input_tokens,
        resp.usage.output_tokens,
        resp.usage.total_tokens,
    ) == (
        100,
        12,
        112,
    )
    assert resp.usage.cache_read_tokens == 60
    assert seen[0]["prompt_cache_key"] == "sess_chat_001"
    assert seen[0]["stream"] is True
    assert seen[0]["stream_options"] == {"include_usage": True}

    # Independent request without cache_key omits prompt_cache_key.
    _collect(
        provider,
        ModelRequest(
            messages=(ModelMessage(role="user", content=(TextBlock(text="摘要"),)),)
        ),
    )
    assert "prompt_cache_key" not in seen[1]


def test_openai_chat_tool_stream_and_no_partial_tool_on_truncation_or_break():
    def tool_handler(_req: httpx.Request) -> httpx.Response:
        return _sse_response(FIXTURES["openai_chat"]["tool_stream"])

    req = ModelRequest(
        messages=(ModelMessage(role="user", content=(TextBlock(text="找房"),)),),
        tools=SAMPLE_TOOLS,
    )
    events = _collect(_make_provider("openai", tool_handler), req)
    tool_events = [e for e in events if isinstance(e, ToolCallEvent)]
    assert len(tool_events) == 1
    assert tool_events[0].call == ToolCallBlock(
        id="call_abc_1", name="search_listings", arguments={"city": "杭州"}
    )
    assert events[-1].response.stop_reason == "tool_use"  # type: ignore[union-attr]

    # Truncated tool call -> stop_reason='length', NO ToolCallEvent, NO ToolCallBlock.
    trunc_events = _collect(
        _make_provider(
            "openai",
            lambda _r: _sse_response(FIXTURES["openai_chat"]["truncated_tool_stream"]),
        ),
        req,
    )
    assert not any(isinstance(e, ToolCallEvent) for e in trunc_events)
    final = trunc_events[-1]
    assert isinstance(final, ResponseCompletedEvent)
    assert final.response.stop_reason == "length"
    assert not any(isinstance(b, ToolCallBlock) for b in final.response.content)
    assert final.response.usage is not None
    assert final.response.usage.output_tokens == 120

    # Broken stream mid-arguments -> raises stream_interrupted, NO ToolCallEvent.
    emitted: list[object] = []
    with pytest.raises(ModelProtocolError) as exc_info:
        for ev in _make_provider(
            "openai",
            lambda _r: _sse_response(FIXTURES["openai_chat"]["broken_tool_stream"]),
        ).stream(req):
            emitted.append(ev)
    assert exc_info.value.code == "stream_interrupted"
    assert not any(isinstance(e, ToolCallEvent) for e in emitted)


def test_openai_chat_zero_output_length_and_context_window_error():
    req = ModelRequest(
        messages=(ModelMessage(role="user", content=(TextBlock(text="hi"),)),)
    )
    events = _collect(
        _make_provider(
            "openai",
            lambda _r: _sse_response(
                FIXTURES["openai_chat"]["zero_output_length_stream"]
            ),
        ),
        req,
    )
    final = events[-1]
    assert isinstance(final, ResponseCompletedEvent)
    assert final.response.stop_reason == "length"
    assert final.response.content == ()
    assert final.response.usage is not None
    assert final.response.usage.input_tokens == 15900
    assert final.response.usage.output_tokens == 0

    calls = 0

    def ctx_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            400, json=FIXTURES["openai_chat"]["context_window_error_body"]
        )

    provider = _make_provider("openai", ctx_handler)
    with pytest.raises(ModelProtocolError) as exc_info:
        _collect(provider, req.model_copy(update={"cache_key": "sess_ctx"}))
    assert exc_info.value.code == "context_window_exceeded"
    assert exc_info.value.retryable is False
    # Must NOT treat context overflow as a cache_key rejection retry.
    assert calls == 1


def test_openai_cache_key_downgrade_remembered_per_protocol_and_url():
    bodies: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        bodies.append(body)
        if "prompt_cache_key" in body:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Unknown parameter: 'prompt_cache_key'.",
                        "type": "invalid_request_error",
                    }
                },
            )
        return _sse_response(FIXTURES["openai_chat"]["text_stream"])

    provider = _make_provider("openai", handler, base_url="https://gw.local/v1")
    req = ModelRequest(
        messages=(ModelMessage(role="user", content=(TextBlock(text="q1"),)),),
        cache_key="sess_downgrade",
    )
    _collect(provider, req)
    assert len(bodies) == 2
    assert "prompt_cache_key" in bodies[0]
    assert "prompt_cache_key" not in bodies[1]

    # Subsequent request skips prompt_cache_key immediately (single HTTP call).
    _collect(provider, req)
    assert len(bodies) == 3
    assert "prompt_cache_key" not in bodies[2]


# --- OpenAI Responses ---


def test_openai_responses_text_tool_truncation_context_and_store_false():
    seen: list[dict] = []

    def text_handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/v1/responses"
        seen.append(json.loads(req.content))
        return _sse_response(FIXTURES["openai_responses"]["text_stream"])

    provider = _make_provider("responses", text_handler)
    req = ModelRequest(
        messages=(
            ModelMessage(role="system", content=(TextBlock(text="系统规则"),)),
            ModelMessage(role="user", content=(TextBlock(text="滨江对比"),)),
        ),
        cache_key="sess_resp_01",
    )
    events = _collect(provider, req)
    assert seen[0]["store"] is False
    assert seen[0]["instructions"] == "系统规则"
    assert seen[0]["prompt_cache_key"] == "sess_resp_01"
    assert all(item.get("role") != "system" for item in seen[0]["input"])
    completed = events[-1]
    assert isinstance(completed, ResponseCompletedEvent)
    assert completed.response.stop_reason == "stop"
    assert completed.response.usage is not None
    assert completed.response.usage.cache_read_tokens == 80
    thinking = [b for b in completed.response.content if isinstance(b, ThinkingBlock)]
    assert thinking and thinking[0].signature == "responses:enc_abc123"

    # Independent request has no cache key.
    _collect(provider, req.model_copy(update={"cache_key": None}))
    assert "prompt_cache_key" not in seen[1]

    # Normal tool call.
    tool_events = _collect(
        _make_provider(
            "responses",
            lambda _r: _sse_response(FIXTURES["openai_responses"]["tool_stream"]),
        ),
        req.model_copy(update={"tools": SAMPLE_TOOLS}),
    )
    assert [e.call for e in tool_events if isinstance(e, ToolCallEvent)] == [
        ToolCallBlock(
            id="call_resp_1",
            name="search_listings",
            arguments={"scope": "workspace", "city": "杭州"},
        )
    ]

    # Incomplete max_output_tokens -> stop_reason='length', drops partial tool call.
    inc_events = _collect(
        _make_provider(
            "responses",
            lambda _r: _sse_response(
                FIXTURES["openai_responses"]["incomplete_max_output_stream"]
            ),
        ),
        req,
    )
    assert not any(isinstance(e, ToolCallEvent) for e in inc_events)
    assert inc_events[-1].response.stop_reason == "length"  # type: ignore[union-attr]
    assert not any(
        isinstance(b, ToolCallBlock) for b in inc_events[-1].response.content
    )  # type: ignore[union-attr]

    # Failed context_length_exceeded -> ModelProtocolError(code='context_window_exceeded').
    with pytest.raises(ModelProtocolError) as exc_info:
        _collect(
            _make_provider(
                "responses",
                lambda _r: _sse_response(
                    FIXTURES["openai_responses"]["failed_context_stream"]
                ),
            ),
            req,
        )
    assert exc_info.value.code == "context_window_exceeded"

    # Broken tool stream -> stream_interrupted, no ToolCallEvent.
    emitted: list[object] = []
    with pytest.raises(ModelProtocolError) as exc_brk:
        for ev in _make_provider(
            "responses",
            lambda _r: _sse_response(
                FIXTURES["openai_responses"]["broken_tool_stream"]
            ),
        ).stream(req):
            emitted.append(ev)
    assert exc_brk.value.code == "stream_interrupted"
    assert not any(isinstance(e, ToolCallEvent) for e in emitted)


# --- Anthropic Messages ---


def test_anthropic_thinking_signature_usage_and_breakpoints():
    seen: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/v1/messages"
        assert req.headers["x-api-key"] == "test-secret-key-12345"
        assert req.headers["anthropic-version"] == "2023-06-01"
        seen.append(json.loads(req.content))
        return _sse_response(FIXTURES["anthropic_messages"]["thinking_and_text_stream"])

    provider = _make_provider("anthropic", handler)
    req = ModelRequest(
        messages=(
            ModelMessage(
                role="system",
                content=(TextBlock(text="静态指令"),),
                cache_breakpoint=True,
            ),
            ModelMessage(
                role="user",
                content=(TextBlock(text="旧消息"),),
                cache_breakpoint=True,
            ),
            ModelMessage(
                role="assistant",
                content=(
                    ThinkingBlock(text="原思考", signature="anth_sig_prev"),
                    TextBlock(text="回答"),
                ),
            ),
            ModelMessage(
                role="user",
                content=(TextBlock(text="新问题"),),
                cache_breakpoint=True,
            ),
        ),
        cache_key="sess_anth_01",
    )
    events = _collect(provider, req)
    assert any(
        isinstance(e, ThinkingDeltaEvent) and e.text == "先核对租期" for e in events
    )
    completed = events[-1]
    assert isinstance(completed, ResponseCompletedEvent)
    assert completed.response.stop_reason == "stop"
    assert completed.response.usage is not None
    # Anthropic total input = 100 + 40 (cache_read) + 20 (cache_creation) = 160.
    assert completed.response.usage.input_tokens == 160
    assert completed.response.usage.output_tokens == 25
    assert completed.response.usage.total_tokens == 185
    assert completed.response.usage.cache_read_tokens == 40
    assert completed.response.usage.cache_write_tokens == 20
    thinking_blocks = [
        b for b in completed.response.content if isinstance(b, ThinkingBlock)
    ]
    assert thinking_blocks[0].signature == "anth_sig_001"

    body = seen[0]
    assert "prompt_cache_key" not in body
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert body["messages"][0]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert body["messages"][1]["content"][0]["type"] == "thinking"
    assert body["messages"][1]["content"][0]["signature"] == "anth_sig_prev"
    assert body["messages"][2]["content"][-1]["cache_control"] == {"type": "ephemeral"}

    # Independent call (cache_key=None, no breakpoints) emits zero cache_control markers.
    _collect(
        provider,
        ModelRequest(
            messages=(ModelMessage(role="user", content=(TextBlock(text="独立摘要"),)),)
        ),
    )
    assert "cache_control" not in json.dumps(seen[1])


def test_anthropic_tool_truncation_broken_and_context_overflow():
    req = ModelRequest(
        messages=(ModelMessage(role="user", content=(TextBlock(text="比较两套"),)),),
        tools=SAMPLE_TOOLS,
    )
    events = _collect(
        _make_provider(
            "anthropic",
            lambda _r: _sse_response(FIXTURES["anthropic_messages"]["tool_stream"]),
        ),
        req,
    )
    assert [e.call for e in events if isinstance(e, ToolCallEvent)] == [
        ToolCallBlock(
            id="toolu_01",
            name="compare_listings",
            arguments={"listing_ids": ["h1", "h2"]},
        )
    ]
    assert events[-1].response.stop_reason == "tool_use"  # type: ignore[union-attr]

    # Truncated tool -> stop_reason='length', NO ToolCallEvent.
    trunc = _collect(
        _make_provider(
            "anthropic",
            lambda _r: _sse_response(
                FIXTURES["anthropic_messages"]["truncated_tool_stream"]
            ),
        ),
        req,
    )
    assert not any(isinstance(e, ToolCallEvent) for e in trunc)
    assert trunc[-1].response.stop_reason == "length"  # type: ignore[union-attr]
    assert not any(isinstance(b, ToolCallBlock) for b in trunc[-1].response.content)  # type: ignore[union-attr]

    # Broken stream -> stream_interrupted, NO ToolCallEvent.
    emitted: list[object] = []
    with pytest.raises(ModelProtocolError) as exc_brk:
        for ev in _make_provider(
            "anthropic",
            lambda _r: _sse_response(
                FIXTURES["anthropic_messages"]["broken_tool_stream"]
            ),
        ).stream(req):
            emitted.append(ev)
    assert exc_brk.value.code == "stream_interrupted"
    assert not any(isinstance(e, ToolCallEvent) for e in emitted)

    # Stream error event context overflow -> context_window_exceeded.
    with pytest.raises(ModelProtocolError) as exc_ctx:
        _collect(
            _make_provider(
                "anthropic",
                lambda _r: _sse_response(
                    FIXTURES["anthropic_messages"]["context_window_error_stream"]
                ),
            ),
            req,
        )
    assert exc_ctx.value.code == "context_window_exceeded"

    # HTTP 400 prompt_too_long -> context_window_exceeded.
    with pytest.raises(ModelProtocolError) as exc_http_ctx:
        _collect(
            _make_provider(
                "anthropic",
                lambda _r: httpx.Response(
                    400,
                    json=FIXTURES["anthropic_messages"]["context_window_error_body"],
                ),
            ),
            req,
        )
    assert exc_http_ctx.value.code == "context_window_exceeded"


# --- Cross-protocol normalization: IDs, pairing, signatures, images ---


def test_cross_protocol_conversion_ids_pairing_signatures_and_images():
    long_bad_id = "call:with.special/chars#" + ("x" * 70)
    history = (
        ModelMessage(role="system", content=(TextBlock(text="sys"),)),
        ModelMessage(
            role="user",
            content=(
                TextBlock(text="看看户型图"),
                ImageBlock(
                    mime_type="image/png",
                    data_base64=SAMPLE_PNG_B64,
                    placeholder="[附带 1 张图片：floorplan.png]",
                ),
            ),
        ),
        ModelMessage(
            role="assistant",
            content=(
                ThinkingBlock(text="foreign reasoning", signature="responses:enc_xyz"),
                ThinkingBlock(text="unsigned reasoning", signature=None),
                ToolCallBlock(id=long_bad_id, name="tool_a", arguments={"k": 1}),
                ToolCallBlock(id="ok_id_2", name="tool_b", arguments={"k": 2}),
            ),
        ),
        # Reverse-order results + an orphan result that should degrade safely.
        ModelMessage(
            role="tool",
            content=(
                ToolResultBlock(tool_call_id="ok_id_2", name="tool_b", content="res_b"),
            ),
        ),
        ModelMessage(
            role="tool",
            content=(
                ToolResultBlock(
                    tool_call_id=long_bad_id, name="tool_a", content="res_a"
                ),
            ),
        ),
        ModelMessage(
            role="tool",
            content=(
                ToolResultBlock(
                    tool_call_id="orphan_99", name="tool_x", content="stale_res"
                ),
            ),
        ),
        ModelMessage(
            role="assistant",
            content=(
                ToolCallBlock(id="missing_result_id", name="tool_c", arguments={}),
            ),
        ),
        ModelMessage(role="user", content=(TextBlock(text="继续"),)),
    )
    req = ModelRequest(messages=history, tools=SAMPLE_TOOLS)

    captured_anth: dict = {}

    def anth_handler(r: httpx.Request) -> httpx.Response:
        captured_anth.update(json.loads(r.content))
        return _sse_response(FIXTURES["anthropic_messages"]["thinking_and_text_stream"])

    _collect(_make_provider("anthropic", anth_handler, supports_vision=False), req)
    msgs = captured_anth["messages"]
    # Vision disabled -> image replaced with honest placeholder text, no base64 sent.
    assert SAMPLE_PNG_B64 not in json.dumps(captured_anth)
    assert "floorplan.png" in json.dumps(msgs[0], ensure_ascii=False)
    # Foreign/unsigned thinking blocks stripped from Anthropic payload.
    assert all(b["type"] != "thinking" for b in msgs[1]["content"])
    # Tool IDs sanitized to ^[a-zA-Z0-9_-]{1,64}$ and paired in call order.
    tu_ids = [b["id"] for b in msgs[1]["content"] if b["type"] == "tool_use"]
    assert len(tu_ids) == 2
    assert all(len(tid) <= 64 and ":" not in tid and "." not in tid for tid in tu_ids)
    tr_ids = [
        b["tool_use_id"] for b in msgs[2]["content"] if b["type"] == "tool_result"
    ]
    assert tr_ids == tu_ids
    # Orphan result degraded to text, orphan tool_call received synthetic error tool_result.
    assert any("stale_res" in b.get("text", "") for b in msgs[2]["content"])
    assert any(
        b.get("type") == "tool_result"
        and b.get("tool_use_id") == "missing_result_id"
        and b.get("is_error") is True
        for b in msgs[4]["content"]
    )
    # Adjacent user messages merged cleanly (strict alternation).
    roles = [m["role"] for m in msgs]
    assert all(a != b for a, b in zip(roles, roles[1:], strict=False))

    # OpenAI Chat strips signatures & supports vision when enabled.
    captured_chat: dict = {}

    def chat_handler(r: httpx.Request) -> httpx.Response:
        captured_chat.update(json.loads(r.content))
        return _sse_response(FIXTURES["openai_chat"]["text_stream"])

    _collect(_make_provider("openai", chat_handler, supports_vision=True), req)
    assert "responses:enc_xyz" not in json.dumps(captured_chat)
    assert "data:image/png;base64," in json.dumps(captured_chat)

    # OpenAI Responses restores only native responses:* signature and uses input_image.
    captured_resp: dict = {}

    def resp_handler(r: httpx.Request) -> httpx.Response:
        captured_resp.update(json.loads(r.content))
        return _sse_response(FIXTURES["openai_responses"]["text_stream"])

    _collect(_make_provider("responses", resp_handler, supports_vision=True), req)
    assert "input_image" in json.dumps(captured_resp)
    reasoning_items = [
        item for item in captured_resp["input"] if item.get("type") == "reasoning"
    ]
    assert len(reasoning_items) == 1
    assert reasoning_items[0]["encrypted_content"] == "enc_xyz"


# --- Retry, rate-limit, redaction, mid-stream error, cancellation, generate() ---


def test_transient_retry_rate_limit_no_retry_after_delta_and_secret_redaction():
    req = ModelRequest(
        messages=(ModelMessage(role="user", content=(TextBlock(text="hi"),)),)
    )
    secret = "sk-super-secret-value-999"

    # 429 retried once, then succeeds.
    attempts = 0
    sleeps: list[float] = []

    def retry_then_ok(_r: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                429,
                headers={"retry-after": "0.05"},
                json={"error": {"message": f"rate limit for {secret}"}},
            )
        return _sse_response(FIXTURES["openai_chat"]["text_stream"])

    events = _collect(
        _make_provider("openai", retry_then_ok, api_key=secret, sleeps=sleeps), req
    )
    assert attempts == 2
    assert sleeps == [0.05]
    assert isinstance(events[-1], ResponseCompletedEvent)

    # 429 exhausted -> rate_limited, secret redacted, original reason preserved.
    with pytest.raises(ModelProtocolError) as exc_rl:
        _collect(
            _make_provider(
                "openai",
                lambda _r: httpx.Response(
                    429, json={"error": {"message": f"Too many requests key={secret}"}}
                ),
                api_key=secret,
                max_retries=1,
            ),
            req,
        )
    assert exc_rl.value.code == "rate_limited"
    assert exc_rl.value.retryable is True
    assert exc_rl.value.status == 429
    assert secret not in str(exc_rl.value)
    assert secret not in (exc_rl.value.raw_reason or "")
    assert "Too many requests" in (exc_rl.value.raw_reason or "")

    # 401 auth error -> non-retryable, single attempt.
    auth_calls = 0

    def auth_fail(_r: httpx.Request) -> httpx.Response:
        nonlocal auth_calls
        auth_calls += 1
        return httpx.Response(401, json={"error": {"message": f"bad key {secret}"}})

    with pytest.raises(ModelProtocolError) as exc_auth:
        _collect(_make_provider("openai", auth_fail, api_key=secret), req)
    assert auth_calls == 1
    assert exc_auth.value.code == "auth_failed"
    assert exc_auth.value.retryable is False
    assert secret not in str(exc_auth.value)

    # Disconnect AFTER emitting delta -> must NOT retry and duplicate deltas!
    disc_calls = 0
    seen_events: list[object] = []

    def disc_handler(_r: httpx.Request) -> httpx.Response:
        nonlocal disc_calls
        disc_calls += 1
        return _sse_response(FIXTURES["openai_chat"]["text_stream"], fail_after=2)

    with pytest.raises(ModelProtocolError) as exc_disc:
        for ev in _make_provider("openai", disc_handler, max_retries=2).stream(req):
            seen_events.append(ev)
    assert disc_calls == 1
    assert exc_disc.value.code == "stream_interrupted"
    assert len([e for e in seen_events if isinstance(e, TextDeltaEvent)]) == 1

    # Cancel event returns stop_reason='cancelled' cleanly.
    cancel = Event()
    cancel.set()
    cancelled_events = _collect(
        _make_provider(
            "openai", lambda _r: _sse_response(FIXTURES["openai_chat"]["text_stream"])
        ),
        req,
        cancel=cancel,
    )
    assert len(cancelled_events) == 1
    assert isinstance(cancelled_events[0], ResponseCompletedEvent)
    assert cancelled_events[0].response.stop_reason == "cancelled"


def test_generate_non_streaming_across_three_protocols():
    req = ModelRequest(
        messages=(ModelMessage(role="user", content=(TextBlock(text="hello"),)),)
    )

    chat_resp = _make_provider(
        "openai",
        lambda _r: httpx.Response(
            200,
            json={
                "model": "gpt-test",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "chat回复"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            },
        ),
    ).generate(req)
    assert chat_resp.stop_reason == "stop"
    assert chat_resp.content == (TextBlock(text="chat回复"),)

    resp_resp = _make_provider(
        "responses",
        lambda _r: httpx.Response(
            200,
            json={
                "model": "gpt-resp",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "responses回复"}],
                    }
                ],
                "usage": {"input_tokens": 12, "output_tokens": 6, "total_tokens": 18},
            },
        ),
    ).generate(req)
    assert resp_resp.stop_reason == "stop"
    assert resp_resp.content == (TextBlock(text="responses回复"),)

    anth_resp = _make_provider(
        "anthropic",
        lambda _r: httpx.Response(
            200,
            json={
                "model": "claude-test",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "anthropic回复"}],
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 4,
                    "cache_read_input_tokens": 5,
                },
            },
        ),
    ).generate(req)
    assert anth_resp.stop_reason == "stop"
    assert anth_resp.content == (TextBlock(text="anthropic回复"),)
    assert anth_resp.usage is not None
    assert anth_resp.usage.input_tokens == 15
    assert anth_resp.usage.total_tokens == 19


def test_edge_cases_invalid_args_long_cache_key_breakpoints_and_image_redaction():
    # Long cache_key (>64 chars) is deterministically shortened to <=64 chars.
    seen_keys: list[str] = []

    def key_handler(r: httpx.Request) -> httpx.Response:
        seen_keys.append(json.loads(r.content)["prompt_cache_key"])
        return _sse_response(FIXTURES["openai_chat"]["text_stream"])

    long_key = "sess_" + ("a" * 100)
    _collect(
        _make_provider("openai", key_handler),
        ModelRequest(
            messages=(ModelMessage(role="user", content=(TextBlock(text="hi"),)),),
            cache_key=long_key,
        ),
    )
    assert len(seen_keys[0]) <= 64
    assert seen_keys[0].startswith("rent-")

    # Invalid JSON tool arguments on normal tool_calls stop -> invalid_tool_arguments, NO ToolCallEvent.
    bad_tool_stream = [
        'data: {"id":"c_bad","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"search_listings","arguments":"{broken"}}]},"finish_reason":null}]}',
        "",
        'data: {"id":"c_bad","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}',
        "",
        "data: [DONE]",
        "",
    ]
    emitted: list[object] = []
    with pytest.raises(ModelProtocolError) as exc_bad:
        for ev in _make_provider(
            "openai", lambda _r: _sse_response(bad_tool_stream)
        ).stream(
            ModelRequest(
                messages=(ModelMessage(role="user", content=(TextBlock(text="q"),)),),
                tools=SAMPLE_TOOLS,
            )
        ):
            emitted.append(ev)
    assert exc_bad.value.code == "invalid_tool_arguments"
    assert not any(isinstance(e, ToolCallEvent) for e in emitted)

    # Anthropic enforces max 4 cache_control breakpoints even when >4 messages are marked.
    captured_anth: dict = {}

    def anth_cap(r: httpx.Request) -> httpx.Response:
        captured_anth.update(json.loads(r.content))
        return _sse_response(FIXTURES["anthropic_messages"]["thinking_and_text_stream"])

    many_marked = tuple(
        [
            ModelMessage(
                role="system",
                content=(TextBlock(text="sys"),),
                cache_breakpoint=True,
            )
        ]
        + [
            ModelMessage(
                role="user" if i % 2 == 0 else "assistant",
                content=(TextBlock(text=f"m{i}"),),
                cache_breakpoint=True,
            )
            for i in range(6)
        ]
    )
    _collect(_make_provider("anthropic", anth_cap), ModelRequest(messages=many_marked))
    assert json.dumps(captured_anth).count('"cache_control"') == 4

    # Implicit breakpoints apply on Anthropic when cache_key is set and no explicit mark exists.
    captured_implicit: dict = {}

    def anth_imp(r: httpx.Request) -> httpx.Response:
        captured_implicit.update(json.loads(r.content))
        return _sse_response(FIXTURES["anthropic_messages"]["thinking_and_text_stream"])

    _collect(
        _make_provider("anthropic", anth_imp),
        ModelRequest(
            messages=(
                ModelMessage(role="system", content=(TextBlock(text="sys"),)),
                ModelMessage(role="user", content=(TextBlock(text="q"),)),
            ),
            cache_key="sess_implicit",
        ),
    )
    assert captured_implicit["system"][-1]["cache_control"] == {"type": "ephemeral"}
    assert captured_implicit["messages"][-1]["content"][-1]["cache_control"] == {
        "type": "ephemeral"
    }

    # Echoed image base64 split across multiple SSE deltas is redacted cleanly.
    mid = len(SAMPLE_PNG_B64) // 2
    echo_stream = [
        f'data: {{"id":"c_img","choices":[{{"index":0,"delta":{{"content":"prefix {SAMPLE_PNG_B64[:mid]}"}},"finish_reason":null}}]}}',
        "",
        f'data: {{"id":"c_img","choices":[{{"index":0,"delta":{{"content":"{SAMPLE_PNG_B64[mid:]} suffix"}},"finish_reason":"stop"}}]}}',
        "",
        "data: [DONE]",
        "",
    ]
    echo_events = _collect(
        _make_provider("openai", lambda _r: _sse_response(echo_stream)),
        ModelRequest(
            messages=(
                ModelMessage(
                    role="user",
                    content=(
                        ImageBlock(
                            mime_type="image/png",
                            data_base64=SAMPLE_PNG_B64,
                            placeholder="[附带 1 张图片：a.png]",
                        ),
                    ),
                ),
            )
        ),
    )
    streamed = "".join(e.text for e in echo_events if isinstance(e, TextDeltaEvent))
    assert SAMPLE_PNG_B64 not in streamed
    assert "[图片数据]" in streamed
    assert "prefix " in streamed and " suffix" in streamed
    final = echo_events[-1]
    assert isinstance(final, ResponseCompletedEvent)
    assert SAMPLE_PNG_B64 not in json.dumps(final.response.model_dump())

    # Mid-stream cancel yields stop_reason='cancelled' instead of stream_interrupted.
    cancel = Event()
    cancel_events: list[object] = []
    for ev in _make_provider(
        "openai", lambda _r: _sse_response(FIXTURES["openai_chat"]["text_stream"])
    ).stream(
        ModelRequest(
            messages=(ModelMessage(role="user", content=(TextBlock(text="hi"),)),)
        ),
        cancel_event=cancel,
    ):
        cancel_events.append(ev)
        if isinstance(ev, TextDeltaEvent):
            cancel.set()
    assert isinstance(cancel_events[-1], ResponseCompletedEvent)
    assert cancel_events[-1].response.stop_reason == "cancelled"


# --- Review regressions: strict cache-key downgrade & cross-test reset ---


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (
            400,
            {
                "error": {
                    "type": "invalid_request_error",
                    "message": "Unknown parameter: 'temperature'.",
                }
            },
        ),
        (
            400,
            {
                "error": {
                    "code": "unknown_parameter",
                    "param": "temperature",
                    "message": "Unknown parameter: 'prompt_cache_key'.",
                }
            },
        ),
        (
            400,
            {
                "error": {
                    "type": "invalid_request_error",
                    "message": "Unknown parameter: 'foo'. Did you mean 'prompt_cache_key'?",
                }
            },
        ),
        (
            400,
            {
                "error": {
                    "code": "invalid_value",
                    "param": "prompt_cache_key",
                    "message": "Invalid value for prompt_cache_key: must be <= 64 chars",
                }
            },
        ),
        (
            422,
            {
                "detail": [
                    {
                        "type": "string_type",
                        "loc": ["body", "prompt_cache_key"],
                        "msg": "Input should be a valid string",
                    }
                ]
            },
        ),
        (
            422,
            {
                "detail": [
                    {
                        "type": "extra_forbidden",
                        "loc": ["body", "prompt_cache_key"],
                        "msg": "Extra inputs are not permitted",
                    },
                    {
                        "type": "greater_than",
                        "loc": ["body", "temperature"],
                        "msg": "Input should be greater than 0",
                    },
                ]
            },
        ),
        (
            400,
            {
                "error": {
                    "code": "invalid_request_error",
                    "message": "",
                },
                "debug_echo": "prompt_cache_key",
            },
        ),
        (
            400,
            {
                "error": {
                    "type": "invalid_request_error",
                    "message": "Unknown parameter: 'my_prompt_cache_key'.",
                }
            },
        ),
        (
            401,
            {
                "error": {
                    "code": "unknown_parameter",
                    "param": "prompt_cache_key",
                    "message": "Unknown parameter: 'prompt_cache_key'.",
                }
            },
        ),
    ],
)
@pytest.mark.parametrize("mode", ["stream", "generate"])
def test_unrelated_400_422_and_cache_key_mentions_do_not_retry_or_downgrade(
    status, body, mode
):
    seen_bodies: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(req.content))
        if len(seen_bodies) == 1:
            return httpx.Response(status, json=body)
        if mode == "stream":
            return _sse_response(FIXTURES["openai_chat"]["text_stream"])
        return httpx.Response(
            200,
            json={
                "model": "gpt-test",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    provider = _make_provider(
        "openai",
        handler,
        base_url=f"https://no-downgrade-{abs(hash((status, json.dumps(body, sort_keys=True), mode)))}.local/v1",
    )
    req = ModelRequest(
        messages=(ModelMessage(role="user", content=(TextBlock(text="q"),)),),
        cache_key="sess_keep_key",
    )
    with pytest.raises(ModelProtocolError):
        if mode == "stream":
            _collect(provider, req)
        else:
            provider.generate(req)
    assert len(seen_bodies) == 1
    assert "prompt_cache_key" in seen_bodies[0]

    if mode == "stream":
        _collect(provider, req)
    else:
        provider.generate(req)
    assert len(seen_bodies) == 2
    assert "prompt_cache_key" in seen_bodies[1]


@pytest.mark.parametrize("provider_name", ["openai", "responses"])
@pytest.mark.parametrize("mode", ["stream", "generate"])
@pytest.mark.parametrize(
    ("status", "error_body"),
    [
        (
            400,
            {
                "error": {
                    "code": "unknown_parameter",
                    "param": "prompt_cache_key",
                    "message": "Parameter rejected",
                }
            },
        ),
        (
            422,
            {
                "detail": [
                    {
                        "type": "extra_forbidden",
                        "loc": ["body", "prompt_cache_key"],
                        "msg": "Extra inputs are not permitted",
                    }
                ]
            },
        ),
        (
            400,
            {
                "error": {
                    "type": "invalid_request_error",
                    "message": "Additional properties are not allowed ('prompt_cache_key' was unexpected)",
                }
            },
        ),
    ],
)
def test_explicit_cache_key_rejection_downgrades_stream_and_generate(
    provider_name, mode, status, error_body
):
    seen_bodies: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        payload = json.loads(req.content)
        seen_bodies.append(payload)
        if "prompt_cache_key" in payload:
            return httpx.Response(status, json=error_body)
        if mode == "stream":
            fixture_key = (
                "openai_chat" if provider_name == "openai" else "openai_responses"
            )
            return _sse_response(FIXTURES[fixture_key]["text_stream"])
        if provider_name == "openai":
            return httpx.Response(
                200,
                json={
                    "model": "gpt-test",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "gpt-resp",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "ok"}],
                    }
                ],
            },
        )

    url_key = f"{provider_name}-{mode}-{status}-{abs(hash(json.dumps(error_body, sort_keys=True)))}"
    provider = _make_provider(
        provider_name, handler, base_url=f"https://{url_key}.local/v1"
    )
    req = ModelRequest(
        messages=(ModelMessage(role="user", content=(TextBlock(text="q"),)),),
        cache_key="sess_dg",
    )
    if mode == "stream":
        _collect(provider, req)
    else:
        provider.generate(req)
    assert len(seen_bodies) == 2
    assert "prompt_cache_key" in seen_bodies[0]
    assert "prompt_cache_key" not in seen_bodies[1]

    if mode == "stream":
        _collect(provider, req)
    else:
        provider.generate(req)
    assert len(seen_bodies) == 3
    assert "prompt_cache_key" not in seen_bodies[2]


def test_is_cache_key_rejected_direct_contract():
    assert (
        llm_errors.is_cache_key_rejected(
            400, "invalid_request_error", "Unknown parameter: 'temperature'."
        )
        is False
    )
    assert (
        llm_errors.is_cache_key_rejected(
            400, "invalid_request_error", "Unknown parameter: 'prompt_cache_key'."
        )
        is True
    )
    assert (
        llm_errors.is_cache_key_rejected(
            400,
            "invalid_request_error",
            "Unrecognized request argument supplied: prompt_cache_key",
        )
        is True
    )
    assert (
        llm_errors.is_cache_key_rejected(
            400, "invalid_request_error", "prompt_cache_key must be a string"
        )
        is False
    )


def test_prompt_cache_downgrade_persists_within_test_before_cross_test_reset():
    seen_bodies: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen_bodies.append(body)
        if "prompt_cache_key" in body:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "code": "unknown_parameter",
                        "param": "prompt_cache_key",
                        "message": "Unknown parameter: 'prompt_cache_key'.",
                    }
                },
            )
        return _sse_response(FIXTURES["openai_chat"]["text_stream"])

    provider = _make_provider(
        "openai", handler, base_url="https://cross-test-cache.local/v1"
    )
    req = ModelRequest(
        messages=(ModelMessage(role="user", content=(TextBlock(text="q"),)),),
        cache_key="sess_cross_1",
    )
    _collect(provider, req)
    assert len(seen_bodies) == 2
    assert "prompt_cache_key" in seen_bodies[0]
    assert "prompt_cache_key" not in seen_bodies[1]


def test_prompt_cache_downgrade_is_reset_across_tests_by_conftest():
    seen_bodies: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(req.content))
        return _sse_response(FIXTURES["openai_chat"]["text_stream"])

    provider = _make_provider(
        "openai", handler, base_url="https://cross-test-cache.local/v1"
    )
    req = ModelRequest(
        messages=(ModelMessage(role="user", content=(TextBlock(text="q"),)),),
        cache_key="sess_cross_2",
    )
    _collect(provider, req)
    assert len(seen_bodies) == 1
    assert seen_bodies[0].get("prompt_cache_key") == "sess_cross_2"


# --- Review regressions: strict tool terminal state validation ---


def test_anthropic_context_window_exceeded_stop_reason_and_unclosed_tool_block():
    req = ModelRequest(
        messages=(ModelMessage(role="user", content=(TextBlock(text="查房"),)),),
        tools=SAMPLE_TOOLS,
    )

    # JSON: model_context_window_exceeded -> context_window_exceeded, no tool call.
    with pytest.raises(ModelProtocolError) as exc_json_ctx:
        _make_provider(
            "anthropic",
            lambda _r: httpx.Response(
                200,
                json={
                    "model": "claude-test",
                    "stop_reason": "model_context_window_exceeded",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_ctx",
                            "name": "search_listings",
                            "input": {"city": "杭州"},
                        }
                    ],
                },
            ),
        ).generate(req)
    assert exc_json_ctx.value.code == "context_window_exceeded"
    assert exc_json_ctx.value.retryable is False

    # SSE: model_context_window_exceeded -> context_window_exceeded, no ToolCallEvent.
    ctx_stream = [
        'event: message_start\ndata: {"type":"message_start","message":{"id":"m1","model":"claude-test","usage":{"input_tokens":190000,"output_tokens":0}}}',
        'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_ctx","name":"search_listings","input":{}}}',
        'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"city\\":\\"杭州\\"}"}}',
        'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}',
        'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"model_context_window_exceeded"},"usage":{"output_tokens":10}}',
        'event: message_stop\ndata: {"type":"message_stop"}',
    ]
    ctx_lines = [line for frame in ctx_stream for line in (*frame.split("\n"), "")]
    emitted: list[object] = []
    with pytest.raises(ModelProtocolError) as exc_sse_ctx:
        for ev in _make_provider(
            "anthropic", lambda _r: _sse_response(ctx_lines)
        ).stream(req):
            emitted.append(ev)
    assert exc_sse_ctx.value.code == "context_window_exceeded"
    assert exc_sse_ctx.value.retryable is False
    assert not any(isinstance(e, ToolCallEvent) for e in emitted)

    # SSE: tool_use missing content_block_stop -> stream_incomplete, no ToolCallEvent.
    unclosed_stream = [
        'event: message_start\ndata: {"type":"message_start","message":{"id":"m2","model":"claude-test","usage":{"input_tokens":50,"output_tokens":0}}}',
        'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_open","name":"search_listings","input":{}}}',
        'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"city\\":\\"杭州\\"}"}}',
        'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":10}}',
        'event: message_stop\ndata: {"type":"message_stop"}',
    ]
    unclosed_lines = [
        line for frame in unclosed_stream for line in (*frame.split("\n"), "")
    ]
    emitted_unclosed: list[object] = []
    with pytest.raises(ModelProtocolError) as exc_open:
        for ev in _make_provider(
            "anthropic", lambda _r: _sse_response(unclosed_lines)
        ).stream(req):
            emitted_unclosed.append(ev)
    assert exc_open.value.code == "stream_incomplete"
    assert not any(isinstance(e, ToolCallEvent) for e in emitted_unclosed)

    # JSON & SSE: tool_use with wrong stop_reason ('end_turn') -> rejected, no ToolCallEvent.
    with pytest.raises(ModelProtocolError) as exc_mismatch_json:
        _make_provider(
            "anthropic",
            lambda _r: httpx.Response(
                200,
                json={
                    "model": "claude-test",
                    "stop_reason": "end_turn",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_bad",
                            "name": "search_listings",
                            "input": {"city": "杭州"},
                        }
                    ],
                },
            ),
        ).generate(req)
    assert exc_mismatch_json.value.code == "stream_incomplete"

    mismatch_stream = [
        'event: message_start\ndata: {"type":"message_start","message":{"id":"m3","model":"claude-test","usage":{"input_tokens":50,"output_tokens":0}}}',
        'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_bad","name":"search_listings","input":{}}}',
        'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"city\\":\\"杭州\\"}"}}',
        'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}',
        'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":10}}',
        'event: message_stop\ndata: {"type":"message_stop"}',
    ]
    mismatch_lines = [
        line for frame in mismatch_stream for line in (*frame.split("\n"), "")
    ]
    emitted_mismatch: list[object] = []
    with pytest.raises(ModelProtocolError) as exc_mismatch_sse:
        for ev in _make_provider(
            "anthropic", lambda _r: _sse_response(mismatch_lines)
        ).stream(req):
            emitted_mismatch.append(ev)
    assert exc_mismatch_sse.value.code == "stream_incomplete"
    assert not any(isinstance(e, ToolCallEvent) for e in emitted_mismatch)

    # Normal JSON max_tokens still returns stop_reason='length' without tool calls.
    len_resp = _make_provider(
        "anthropic",
        lambda _r: httpx.Response(
            200,
            json={
                "model": "claude-test",
                "stop_reason": "max_tokens",
                "content": [
                    {"type": "text", "text": "部分回复"},
                    {
                        "type": "tool_use",
                        "id": "toolu_cut",
                        "name": "search_listings",
                        "input": {"city": "杭"},
                    },
                ],
            },
        ),
    ).generate(req)
    assert len_resp.stop_reason == "length"
    assert not any(isinstance(b, ToolCallBlock) for b in len_resp.content)


@pytest.mark.parametrize(
    "reason",
    [
        "context_length_exceeded",
        "context_window_exceeded",
        "model_context_window_exceeded",
    ],
)
def test_responses_incomplete_context_window_and_outer_incomplete_precedence(reason):
    req = ModelRequest(
        messages=(ModelMessage(role="user", content=(TextBlock(text="查房"),)),),
        tools=SAMPLE_TOOLS,
    )

    # JSON: incomplete with explicit context-window reason -> context_window_exceeded.
    with pytest.raises(ModelProtocolError) as exc_json:
        _make_provider(
            "responses",
            lambda _r: httpx.Response(
                200,
                json={
                    "model": "gpt-resp",
                    "status": "incomplete",
                    "incomplete_details": {"reason": reason},
                    "output": [
                        {
                            "type": "function_call",
                            "call_id": "call_ctx",
                            "name": "search_listings",
                            "arguments": '{"city":"杭州"}',
                        }
                    ],
                },
            ),
        ).generate(req)
    assert exc_json.value.code == "context_window_exceeded"
    assert exc_json.value.retryable is False

    # SSE: outer response.incomplete MUST override inner status='completed'.
    sse_ctx = [
        "event: response.incomplete",
        f'data: {{"type":"response.incomplete","response":{{"id":"r1","status":"completed","incomplete_details":{{"reason":"{reason}"}},"output":[{{"type":"function_call","call_id":"call_ctx","name":"search_listings","arguments":"{{\\"city\\":\\"杭州\\"}}"}}]}}}}',
        "",
    ]
    emitted_ctx: list[object] = []
    with pytest.raises(ModelProtocolError) as exc_sse:
        for ev in _make_provider("responses", lambda _r: _sse_response(sse_ctx)).stream(
            req
        ):
            emitted_ctx.append(ev)
    assert exc_sse.value.code == "context_window_exceeded"
    assert not any(isinstance(e, ToolCallEvent) for e in emitted_ctx)


def test_responses_outer_incomplete_length_and_unfinished_function_call():
    req = ModelRequest(
        messages=(ModelMessage(role="user", content=(TextBlock(text="查房"),)),),
        tools=SAMPLE_TOOLS,
    )

    # Outer response.incomplete with inner status='completed' and max_output_tokens -> length, no ToolCallEvent.
    sse_len = [
        "event: response.incomplete",
        'data: {"type":"response.incomplete","response":{"id":"r2","status":"completed","incomplete_details":{"reason":"max_output_tokens"},"output":[{"type":"message","content":[{"type":"output_text","text":"截断"}]},{"type":"function_call","call_id":"call_len","name":"search_listings","arguments":"{\\"city\\":\\"杭州\\"}"}]}}',
        "",
    ]
    len_events = _collect(
        _make_provider("responses", lambda _r: _sse_response(sse_len)), req
    )
    assert not any(isinstance(e, ToolCallEvent) for e in len_events)
    final_len = len_events[-1]
    assert isinstance(final_len, ResponseCompletedEvent)
    assert final_len.response.stop_reason == "length"
    assert not any(isinstance(b, ToolCallBlock) for b in final_len.response.content)

    # JSON & SSE: function_call with status='in_progress' or 'incomplete' inside completed response -> rejected.
    for item_status in ("in_progress", "incomplete"):
        with pytest.raises(ModelProtocolError) as exc_fc_json:
            _make_provider(
                "responses",
                lambda _r, s=item_status: httpx.Response(
                    200,
                    json={
                        "model": "gpt-resp",
                        "status": "completed",
                        "output": [
                            {
                                "type": "function_call",
                                "status": s,
                                "call_id": "call_uf",
                                "name": "search_listings",
                                "arguments": '{"city":"杭州"}',
                            }
                        ],
                    },
                ),
            ).generate(req)
        assert exc_fc_json.value.code == "stream_incomplete"

        sse_uf = [
            "event: response.completed",
            f'data: {{"type":"response.completed","response":{{"id":"r3","status":"completed","output":[{{"type":"function_call","status":"{item_status}","call_id":"call_uf","name":"search_listings","arguments":"{{\\"city\\":\\"杭州\\"}}"}}]}}}}',
            "",
        ]
        emitted_uf: list[object] = []
        with pytest.raises(ModelProtocolError) as exc_fc_sse:
            for ev in _make_provider(
                "responses", lambda _r, lines=sse_uf: _sse_response(lines)
            ).stream(req):
                emitted_uf.append(ev)
        assert exc_fc_sse.value.code == "stream_incomplete"
        assert not any(isinstance(e, ToolCallEvent) for e in emitted_uf)

    # SSE: response.output_item.done marks function_call incomplete before response.completed omits item status.
    sse_done_uf = [
        "event: response.output_item.done",
        'data: {"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","call_id":"call_done_uf","status":"incomplete","name":"search_listings","arguments":"{\\"city\\":\\"杭州\\"}"}}',
        "",
        "event: response.completed",
        'data: {"type":"response.completed","response":{"id":"r4","status":"completed","output":[{"type":"function_call","call_id":"call_done_uf","name":"search_listings","arguments":"{\\"city\\":\\"杭州\\"}"}]}}',
        "",
    ]
    emitted_done_uf: list[object] = []
    with pytest.raises(ModelProtocolError) as exc_done_uf:
        for ev in _make_provider(
            "responses", lambda _r: _sse_response(sse_done_uf)
        ).stream(req):
            emitted_done_uf.append(ev)
    assert exc_done_uf.value.code == "stream_incomplete"
    assert not any(isinstance(e, ToolCallEvent) for e in emitted_done_uf)

    # JSON: missing status carrying function_call -> rejected.
    with pytest.raises(ModelProtocolError) as exc_no_status:
        _make_provider(
            "responses",
            lambda _r: httpx.Response(
                200,
                json={
                    "model": "gpt-resp",
                    "output": [
                        {
                            "type": "function_call",
                            "call_id": "call_ns",
                            "name": "search_listings",
                            "arguments": '{"city":"杭州"}',
                        }
                    ],
                },
            ),
        ).generate(req)
    assert exc_no_status.value.code == "stream_incomplete"


@pytest.mark.parametrize("bad_finish_reason", [None, "", "stop", "unknown", 123])
def test_openai_chat_rejects_missing_or_invalid_finish_reason_with_tools(
    bad_finish_reason,
):
    req = ModelRequest(
        messages=(ModelMessage(role="user", content=(TextBlock(text="查房"),)),),
        tools=SAMPLE_TOOLS,
    )
    tool_call_msg = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_bad_fr",
                "type": "function",
                "function": {
                    "name": "search_listings",
                    "arguments": '{"city":"杭州"}',
                },
            }
        ],
    }

    # JSON response.
    with pytest.raises(ModelProtocolError):
        _make_provider(
            "openai",
            lambda _r: httpx.Response(
                200,
                json={
                    "model": "gpt-test",
                    "choices": [
                        {
                            "index": 0,
                            "message": tool_call_msg,
                            "finish_reason": bad_finish_reason,
                        }
                    ],
                },
            ),
        ).generate(req)

    # SSE stream.
    sse_lines = [
        'data: {"id":"c_bad_fr","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_bad_fr","type":"function","function":{"name":"search_listings","arguments":"{\\"city\\":\\"杭州\\"}"}}]},"finish_reason":null}]}',
        "",
        f'data: {{"id":"c_bad_fr","choices":[{{"index":0,"delta":{{}},"finish_reason":{json.dumps(bad_finish_reason)}}}]}}',
        "",
        "data: [DONE]",
        "",
    ]
    emitted: list[object] = []
    with pytest.raises(ModelProtocolError):
        for ev in _make_provider("openai", lambda _r: _sse_response(sse_lines)).stream(
            req
        ):
            emitted.append(ev)
    assert not any(isinstance(e, ToolCallEvent) for e in emitted)


def test_openai_chat_valid_function_call_reason_and_context_window_with_tools():
    req = ModelRequest(
        messages=(ModelMessage(role="user", content=(TextBlock(text="查房"),)),),
        tools=SAMPLE_TOOLS,
    )
    ok_resp = _make_provider(
        "openai",
        lambda _r: httpx.Response(
            200,
            json={
                "model": "gpt-test",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_fc",
                                    "type": "function",
                                    "function": {
                                        "name": "search_listings",
                                        "arguments": '{"city":"杭州"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "function_call",
                    }
                ],
            },
        ),
    ).generate(req)
    assert ok_resp.stop_reason == "tool_use"

    with pytest.raises(ModelProtocolError) as exc_ctx:
        _make_provider(
            "openai",
            lambda _r: httpx.Response(
                200,
                json={
                    "model": "gpt-test",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_ctx",
                                        "type": "function",
                                        "function": {
                                            "name": "search_listings",
                                            "arguments": '{"city":"杭州"}',
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "model_context_window_exceeded",
                        }
                    ],
                },
            ),
        ).generate(req)
    assert exc_ctx.value.code == "context_window_exceeded"
