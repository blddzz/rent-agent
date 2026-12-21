"""OpenAI Chat Completions protocol encoder and stream/JSON decoders."""

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from app.llm.capabilities import (
    ImageRedactingEmitter,
    ModelCapabilities,
    extract_request_image_secrets,
    normalize_conversation_messages,
    normalize_openai_usage,
    parse_tool_arguments,
    redact_image_data,
    resolve_cache_key,
)
from app.llm.errors import classify_stream_error, is_context_window_exceeded
from app.llm.types import (
    ContentBlock,
    ImageBlock,
    ModelMessage,
    ModelProtocolError,
    ModelRequest,
    ModelResponse,
    ModelStreamEvent,
    ResponseCompletedEvent,
    StopReason,
    TextBlock,
    TextDeltaEvent,
    ThinkingBlock,
    ThinkingDeltaEvent,
    TokenUsage,
    ToolCallBlock,
    ToolCallEvent,
    ToolResultBlock,
)


def endpoint_url(base_url: str) -> str:
    return base_url.rstrip("/") + "/chat/completions"


def auth_headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def _encode_message(message: ModelMessage) -> list[dict[str, object]]:
    if message.role == "tool":
        rows: list[dict[str, object]] = []
        for block in message.content:
            if isinstance(block, ToolResultBlock):
                rows.append(
                    {
                        "role": "tool",
                        "tool_call_id": block.tool_call_id,
                        "content": block.content,
                    }
                )
        return rows

    if message.role == "assistant":
        texts: list[str] = []
        tool_calls: list[dict[str, object]] = []
        for block in message.content:
            if isinstance(block, TextBlock):
                texts.append(block.text)
            elif isinstance(block, ToolCallBlock):
                tool_calls.append(
                    {
                        "id": block.id,
                        "type": "function",
                        "function": {
                            "name": block.name,
                            "arguments": json.dumps(
                                block.arguments,
                                ensure_ascii=False,
                                separators=(",", ":"),
                            ),
                        },
                    }
                )
            # ThinkingBlock (and foreign signatures) are intentionally omitted for Chat Completions.
        row: dict[str, object] = {
            "role": "assistant",
            "content": "".join(texts) if texts else (None if tool_calls else ""),
        }
        if tool_calls:
            row["tool_calls"] = tool_calls
        return [row]

    # system / user
    has_image = any(
        isinstance(block, ImageBlock) and block.data_base64 for block in message.content
    )
    if not has_image:
        joined = "".join(
            block.text for block in message.content if isinstance(block, TextBlock)
        )
        return [{"role": message.role, "content": joined}]

    parts: list[dict[str, object]] = []
    for block in message.content:
        if isinstance(block, TextBlock) and block.text:
            parts.append({"type": "text", "text": block.text})
        elif isinstance(block, ImageBlock) and block.data_base64:
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{block.mime_type};base64,{block.data_base64}"
                    },
                }
            )
    return [{"role": message.role, "content": parts}]


def build_body(
    request: ModelRequest,
    *,
    model: str,
    capabilities: ModelCapabilities,
    stream: bool,
    include_cache_key: bool,
) -> dict[str, object]:
    system_msgs, dialogue_msgs = normalize_conversation_messages(
        request.messages,
        strict_anthropic_ids=False,
        supports_vision=capabilities.supports_vision,
    )
    wire_messages: list[dict[str, object]] = []
    for msg in (*system_msgs, *dialogue_msgs):
        wire_messages.extend(_encode_message(msg))

    body: dict[str, object] = {
        "model": model,
        "messages": wire_messages,
        "max_tokens": request.max_output_tokens,
        "stream": stream,
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
    if request.temperature is not None:
        body["temperature"] = request.temperature
    if request.tools:
        body["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                },
            }
            for tool in request.tools
        ]
        tool_choice = request.tool_choice or "auto"
        body["tool_choice"] = tool_choice
        if request.parallel_tool_calls is not None and tool_choice != "none":
            body["parallel_tool_calls"] = (
                request.parallel_tool_calls
                and capabilities.supports_parallel_tool_calls
            )
    if include_cache_key and capabilities.supports_prompt_cache:
        cache_key = resolve_cache_key(request.cache_key)
        if cache_key is not None:
            body["prompt_cache_key"] = cache_key
    return body


def _normalize_usage(payload: object) -> TokenUsage | None:
    return normalize_openai_usage(
        payload,
        input_key="prompt_tokens",
        output_key="completion_tokens",
        details_key="prompt_tokens_details",
    )


def _optional_str(value: object) -> str:
    return value if isinstance(value, str) else ""


def _has_tool_call_hint(message: dict[str, object]) -> bool:
    tool_calls_field = message.get("tool_calls")
    if isinstance(tool_calls_field, list) and tool_calls_field:
        return True
    function_call = message.get("function_call")
    return isinstance(function_call, dict) and bool(function_call)


def _build_tool_blocks(
    raw_calls: list[tuple[str, str, str]], *, api_key: str
) -> list[ToolCallBlock]:
    blocks: list[ToolCallBlock] = []
    for idx, (call_id, name, raw_args) in enumerate(raw_calls):
        if not name.strip():
            raise ModelProtocolError(
                "invalid_tool_arguments",
                "模型返回了缺少名称的工具调用。",
                retryable=False,
                raw_reason="missing_tool_name",
            )
        parsed = parse_tool_arguments(raw_args, tool_name=name, api_key=api_key)
        blocks.append(
            ToolCallBlock(
                id=call_id.strip() or f"call_{idx}",
                name=name,
                arguments=parsed,
            )
        )
    return blocks


def decode_json_response(
    payload: object, request: ModelRequest, *, api_key: str = ""
) -> ModelResponse:
    if not isinstance(payload, dict):
        raise ModelProtocolError(
            "protocol_error", "模型响应不是有效 JSON 对象。", raw_reason="non_object"
        )
    if payload.get("error") is not None:
        raise classify_stream_error(payload, api_key=api_key)

    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ModelProtocolError(
            "protocol_error",
            "模型响应缺少 choices 字段。",
            raw_reason="missing_choices",
        )
    choice = choices[0]
    if not isinstance(choice, dict):
        raise ModelProtocolError(
            "protocol_error", "模型响应 choice 格式无效。", raw_reason="invalid_choice"
        )
    message = choice.get("message")
    if not isinstance(message, dict):
        raise ModelProtocolError(
            "protocol_error",
            "模型响应缺少 message 字段。",
            raw_reason="missing_message",
        )
    raw_reason = choice.get("finish_reason")
    if raw_reason is not None and not isinstance(raw_reason, str):
        raise ModelProtocolError(
            "protocol_error",
            "模型响应 finish_reason 无效。",
            raw_reason="invalid_finish_reason",
        )
    finish_reason = raw_reason if isinstance(raw_reason, str) else None
    if finish_reason == "model_context_window_exceeded" or is_context_window_exceeded(
        finish_reason or "", ""
    ):
        raise ModelProtocolError(
            "context_window_exceeded",
            "模型上下文窗口超限。",
            retryable=False,
            raw_reason=finish_reason,
        )
    if finish_reason == "content_filter":
        raise ModelProtocolError(
            "content_filtered",
            "模型回复触发内容过滤。",
            retryable=False,
            raw_reason="content_filter",
        )

    secrets = extract_request_image_secrets(request.messages)
    blocks: list[ContentBlock] = []
    reasoning_text = _optional_str(
        message.get("reasoning_content") or message.get("reasoning")
    )
    if reasoning_text:
        blocks.append(ThinkingBlock(text=reasoning_text, signature=None))
    text = redact_image_data(_optional_str(message.get("content")), secrets)
    if text:
        blocks.append(TextBlock(text=text))

    usage = _normalize_usage(payload.get("usage"))
    provider_model = (
        payload.get("model") if isinstance(payload.get("model"), str) else None
    )

    if finish_reason == "length":
        # Never pass partial/truncated tool calls to the executor.
        return ModelResponse(
            content=tuple(blocks),
            stop_reason="length",
            usage=usage,
            provider_model=provider_model,
            raw_stop_reason=finish_reason,
            tool_calls_truncated=_has_tool_call_hint(message),
        )

    raw_calls: list[tuple[str, str, str]] = []
    tool_calls_field = message.get("tool_calls")
    if tool_calls_field is not None:
        if not isinstance(tool_calls_field, list):
            raise ModelProtocolError(
                "protocol_error",
                "模型响应 tool_calls 格式无效。",
                raw_reason="invalid_tool_calls",
            )
        for item in tool_calls_field:
            if not isinstance(item, dict) or not isinstance(item.get("function"), dict):
                raise ModelProtocolError(
                    "invalid_tool_arguments",
                    "模型返回的工具调用结构无效。",
                    raw_reason="invalid_tool_call_item",
                )
            func = item["function"]
            name = func.get("name")
            args = func.get("arguments")
            if not isinstance(name, str) or not isinstance(args, str):
                raise ModelProtocolError(
                    "invalid_tool_arguments",
                    "模型返回的工具调用缺少名称或参数。",
                    raw_reason="invalid_tool_call_fields",
                )
            raw_calls.append((_optional_str(item.get("id")), name, args))

    if raw_calls:
        if finish_reason not in ("tool_calls", "function_call"):
            raise ModelProtocolError(
                "stream_incomplete",
                "模型返回工具调用但 finish_reason 无效或缺失。",
                retryable=False,
                raw_reason=f"invalid_tool_finish_reason:{finish_reason or 'missing'}",
            )
        call_blocks = _build_tool_blocks(raw_calls, api_key=api_key)
        blocks.extend(call_blocks)
        stop_reason: StopReason = "tool_use"
    elif finish_reason in ("tool_calls", "function_call"):
        raise ModelProtocolError(
            "invalid_tool_arguments",
            "模型声明调用工具但未返回有效调用。",
            raw_reason="empty_tool_calls",
        )
    elif message.get("refusal") and not text:
        raise ModelProtocolError(
            "content_filtered",
            "模型拒绝生成回复。",
            retryable=False,
            raw_reason="refusal",
        )
    else:
        stop_reason = "stop"

    return ModelResponse(
        content=tuple(blocks),
        stop_reason=stop_reason,
        usage=usage,
        provider_model=provider_model,
        raw_stop_reason=finish_reason,
    )


@dataclass
class _StreamedToolCall:
    call_id: str = ""
    name: str = ""
    arguments: str = ""


def decode_sse_stream(
    frames: Iterable[tuple[str | None, str]],
    request: ModelRequest,
    *,
    api_key: str = "",
) -> Iterator[ModelStreamEvent]:
    secrets = extract_request_image_secrets(request.messages)
    emitted_chunks: list[ModelStreamEvent] = []
    redactor = ImageRedactingEmitter(
        lambda chunk: emitted_chunks.append(TextDeltaEvent(text=chunk)),
        secrets,
    )
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    calls: dict[int, _StreamedToolCall] = {}
    saw_legacy_function_call = False
    finish_reason: str | None = None
    refused = False
    usage: TokenUsage | None = None
    provider_model: str | None = None

    for _event_name, data in frames:
        if data == "[DONE]":
            break
        try:
            event = json.loads(data)
        except ValueError:
            raise ModelProtocolError(
                "protocol_error",
                "模型流式帧不是有效 JSON。",
                raw_reason="invalid_sse_json",
            ) from None
        if not isinstance(event, dict):
            raise ModelProtocolError(
                "protocol_error",
                "模型流式帧不是 JSON 对象。",
                raw_reason="non_object_sse",
            )
        if event.get("error") is not None:
            raise classify_stream_error(event, api_key=api_key)
        if isinstance(event.get("model"), str):
            provider_model = event["model"]
        parsed_usage = _normalize_usage(event.get("usage"))
        if parsed_usage is not None:
            usage = parsed_usage
        choices = event.get("choices")
        if choices is None:
            continue
        if not isinstance(choices, list):
            raise ModelProtocolError(
                "protocol_error",
                "模型流式 choices 格式无效。",
                raw_reason="invalid_choices",
            )
        for choice in choices:
            if not isinstance(choice, dict):
                raise ModelProtocolError(
                    "protocol_error",
                    "模型流式 choice 格式无效。",
                    raw_reason="invalid_choice",
                )
            if choice.get("index", 0) != 0:
                continue
            reason = choice.get("finish_reason")
            if reason is not None:
                if not isinstance(reason, str):
                    raise ModelProtocolError(
                        "protocol_error",
                        "模型流式 finish_reason 无效。",
                        raw_reason="invalid_finish_reason",
                    )
                finish_reason = reason
            delta = choice.get("delta")
            if delta is None:
                continue
            if not isinstance(delta, dict):
                raise ModelProtocolError(
                    "protocol_error",
                    "模型流式 delta 格式无效。",
                    raw_reason="invalid_delta",
                )
            if _optional_str(delta.get("refusal")):
                refused = True
            reasoning_chunk = _optional_str(
                delta.get("reasoning_content") or delta.get("reasoning")
            )
            if reasoning_chunk:
                thinking_parts.append(reasoning_chunk)
                yield ThinkingDeltaEvent(text=reasoning_chunk)
            content_chunk = _optional_str(delta.get("content"))
            if content_chunk:
                text_parts.append(content_chunk)
                redactor.feed(content_chunk)
                if emitted_chunks:
                    yield from emitted_chunks
                    emitted_chunks.clear()
            raw_tool_calls = delta.get("tool_calls")
            legacy_fc = delta.get("function_call")
            if isinstance(legacy_fc, dict) and legacy_fc:
                saw_legacy_function_call = True
            if raw_tool_calls is not None:
                if not isinstance(raw_tool_calls, list):
                    raise ModelProtocolError(
                        "protocol_error",
                        "模型流式 tool_calls 格式无效。",
                        raw_reason="invalid_tool_calls",
                    )
                for call_delta in raw_tool_calls:
                    if not isinstance(call_delta, dict):
                        raise ModelProtocolError(
                            "protocol_error",
                            "模型流式工具片段无效。",
                            raw_reason="invalid_tool_delta",
                        )
                    idx = call_delta.get("index")
                    if type(idx) is not int or idx < 0:
                        raise ModelProtocolError(
                            "protocol_error",
                            "模型流式工具索引无效。",
                            raw_reason="invalid_tool_index",
                        )
                    acc = calls.setdefault(idx, _StreamedToolCall())
                    if isinstance(call_delta.get("id"), str):
                        acc.call_id += call_delta["id"]
                    func = call_delta.get("function")
                    if func is not None:
                        if not isinstance(func, dict):
                            raise ModelProtocolError(
                                "protocol_error",
                                "模型流式工具 function 字段无效。",
                                raw_reason="invalid_tool_function",
                            )
                        acc.name += _optional_str(func.get("name"))
                        acc.arguments += _optional_str(func.get("arguments"))

    if not finish_reason:
        raise ModelProtocolError(
            "stream_interrupted",
            "模型流式响应在结束前中断。",
            retryable=True,
            raw_reason="missing_finish_reason",
        )

    if finish_reason == "model_context_window_exceeded" or is_context_window_exceeded(
        finish_reason, ""
    ):
        raise ModelProtocolError(
            "context_window_exceeded",
            "模型上下文窗口超限。",
            retryable=False,
            raw_reason=finish_reason,
        )
    if finish_reason == "content_filter":
        raise ModelProtocolError(
            "content_filtered",
            "模型回复触发内容过滤。",
            retryable=False,
            raw_reason="content_filter",
        )

    redactor.flush()
    if emitted_chunks:
        yield from emitted_chunks
        emitted_chunks.clear()

    content_blocks: list[ContentBlock] = []
    if thinking_parts:
        content_blocks.append(ThinkingBlock(text="".join(thinking_parts)))
    full_text = redact_image_data("".join(text_parts), secrets)
    if full_text:
        content_blocks.append(TextBlock(text=full_text))

    if finish_reason == "length":
        # Truncated: discard ALL partial tool calls; never emit ToolCallEvent.
        yield ResponseCompletedEvent(
            response=ModelResponse(
                content=tuple(content_blocks),
                stop_reason="length",
                usage=usage,
                provider_model=provider_model,
                raw_stop_reason=finish_reason,
                tool_calls_truncated=bool(calls) or saw_legacy_function_call,
            )
        )
        return

    if calls:
        if finish_reason not in ("tool_calls", "function_call"):
            raise ModelProtocolError(
                "stream_incomplete",
                "模型返回工具调用但 finish_reason 无效或缺失。",
                retryable=False,
                raw_reason=f"invalid_tool_finish_reason:{finish_reason or 'missing'}",
            )
        ordered_raw = [
            (acc.call_id, acc.name, acc.arguments)
            for _idx, acc in sorted(calls.items())
        ]
        call_blocks = _build_tool_blocks(ordered_raw, api_key=api_key)
        for call_block in call_blocks:
            yield ToolCallEvent(call=call_block)
        content_blocks.extend(call_blocks)
        stop_reason: StopReason = "tool_use"
    elif finish_reason in ("tool_calls", "function_call"):
        raise ModelProtocolError(
            "invalid_tool_arguments",
            "模型声明调用工具但未返回完整参数。",
            raw_reason="empty_tool_calls",
        )
    elif refused and not full_text:
        raise ModelProtocolError(
            "content_filtered",
            "模型拒绝生成回复。",
            retryable=False,
            raw_reason="refusal",
        )
    else:
        stop_reason = "stop"

    yield ResponseCompletedEvent(
        response=ModelResponse(
            content=tuple(content_blocks),
            stop_reason=stop_reason,
            usage=usage,
            provider_model=provider_model,
            raw_stop_reason=finish_reason,
        )
    )
