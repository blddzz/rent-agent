"""OpenAI Responses protocol encoder and stream/JSON decoders."""

import json
from collections.abc import Iterable, Iterator

from app.llm.capabilities import (
    RESPONSES_SIGNATURE_PREFIX,
    ImageRedactingEmitter,
    ModelCapabilities,
    extract_request_image_secrets,
    extract_responses_encrypted_content,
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
    return base_url.rstrip("/") + "/responses"


def auth_headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def _encode_input_items(message: ModelMessage) -> list[dict[str, object]]:
    if message.role == "tool":
        return [
            {
                "type": "function_call_output",
                "call_id": block.tool_call_id,
                "output": block.content,
            }
            for block in message.content
            if isinstance(block, ToolResultBlock)
        ]

    if message.role == "assistant":
        items: list[dict[str, object]] = []
        text_parts: list[dict[str, object]] = []

        def _flush_text() -> None:
            if text_parts:
                items.append(
                    {
                        "role": "assistant",
                        "content": list(text_parts),
                    }
                )
                text_parts.clear()

        for block in message.content:
            if isinstance(block, ThinkingBlock):
                encrypted = extract_responses_encrypted_content(block.signature)
                if encrypted is not None:
                    _flush_text()
                    items.append(
                        {
                            "type": "reasoning",
                            "summary": (
                                [{"type": "summary_text", "text": block.text}]
                                if block.text
                                else []
                            ),
                            "encrypted_content": encrypted,
                        }
                    )
            elif isinstance(block, TextBlock):
                if block.text:
                    text_parts.append({"type": "output_text", "text": block.text})
            elif isinstance(block, ToolCallBlock):
                _flush_text()
                items.append(
                    {
                        "type": "function_call",
                        "call_id": block.id,
                        "name": block.name,
                        "arguments": json.dumps(
                            block.arguments,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                    }
                )
        _flush_text()
        return items

    # user
    parts: list[dict[str, object]] = []
    for block in message.content:
        if isinstance(block, TextBlock) and block.text:
            parts.append({"type": "input_text", "text": block.text})
        elif isinstance(block, ImageBlock) and block.data_base64:
            parts.append(
                {
                    "type": "input_image",
                    "image_url": f"data:{block.mime_type};base64,{block.data_base64}",
                }
            )
    return [{"role": "user", "content": parts}] if parts else []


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
    instructions = "\n".join(
        block.text
        for msg in system_msgs
        for block in msg.content
        if isinstance(block, TextBlock) and block.text
    )
    input_items: list[dict[str, object]] = []
    for msg in dialogue_msgs:
        input_items.extend(_encode_input_items(msg))

    body: dict[str, object] = {
        "model": model,
        "input": input_items,
        "max_output_tokens": request.max_output_tokens,
        "store": False,
        "stream": stream,
    }
    if instructions:
        body["instructions"] = instructions
    if request.temperature is not None:
        body["temperature"] = request.temperature
    if request.tools:
        body["tools"] = [
            {
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
                "strict": False,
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
        input_key="input_tokens",
        output_key="output_tokens",
        details_key="input_tokens_details",
    )


def _decode_response_object(
    terminal: object,
    request: ModelRequest,
    *,
    api_key: str,
    fallback_text: str = "",
    fallback_thinking: str = "",
    fallback_tool_call_seen: bool = False,
) -> tuple[ModelResponse, list[ToolCallBlock]]:
    if not isinstance(terminal, dict):
        raise ModelProtocolError(
            "protocol_error",
            "Responses 终态对象无效。",
            raw_reason="invalid_terminal_object",
        )
    if terminal.get("error") is not None:
        raise classify_stream_error(terminal, api_key=api_key)

    raw_status = terminal.get("status")
    if raw_status is not None and not isinstance(raw_status, str):
        raise ModelProtocolError(
            "protocol_error",
            "Responses status 字段无效。",
            raw_reason="invalid_status",
        )
    status_str = raw_status if isinstance(raw_status, str) else None
    usage = _normalize_usage(terminal.get("usage"))
    provider_model = (
        terminal.get("model") if isinstance(terminal.get("model"), str) else None
    )
    incomplete_reason: str | None = None
    details = terminal.get("incomplete_details")
    if isinstance(details, dict) and isinstance(details.get("reason"), str):
        incomplete_reason = details["reason"]
    if incomplete_reason and is_context_window_exceeded(
        incomplete_reason, incomplete_reason
    ):
        raise ModelProtocolError(
            "context_window_exceeded",
            f"模型上下文窗口超限：{incomplete_reason}",
            retryable=False,
            raw_reason=incomplete_reason,
        )
    if status_str == "incomplete":
        if incomplete_reason == "content_filter":
            raise ModelProtocolError(
                "content_filtered",
                "模型回复触发内容过滤。",
                retryable=False,
                raw_reason="content_filter",
            )
        if incomplete_reason not in (None, "max_output_tokens", "max_tokens"):
            raise ModelProtocolError(
                "stream_incomplete",
                f"模型回复未完整结束：{incomplete_reason}",
                retryable=False,
                raw_reason=incomplete_reason,
            )
    elif status_str == "failed":
        raise classify_stream_error(terminal, api_key=api_key)
    elif status_str not in (None, "completed"):
        raise ModelProtocolError(
            "stream_incomplete",
            f"模型回复状态异常：{status_str}",
            retryable=False,
            raw_reason=status_str,
        )

    output = terminal.get("output")
    if not isinstance(output, list):
        if status_str == "incomplete":
            output = []
        else:
            raise ModelProtocolError(
                "protocol_error",
                "Responses 响应缺少 output 列表。",
                raw_reason="missing_output",
            )

    secrets = extract_request_image_secrets(request.messages)
    blocks: list[ContentBlock] = []
    tool_calls: list[ToolCallBlock] = []
    saw_text = False
    saw_thinking = False
    saw_refusal = False
    saw_tool_call = fallback_tool_call_seen

    for idx, item in enumerate(output):
        if not isinstance(item, dict) or not isinstance(item.get("type"), str):
            raise ModelProtocolError(
                "protocol_error",
                "Responses output 条目格式无效。",
                raw_reason="invalid_output_item",
            )
        kind = item["type"]
        if kind == "reasoning":
            summary_items = item.get("summary")
            summary_text = ""
            if isinstance(summary_items, list):
                summary_text = "".join(
                    part.get("text", "")
                    for part in summary_items
                    if isinstance(part, dict)
                    and part.get("type") == "summary_text"
                    and isinstance(part.get("text"), str)
                )
            encrypted = item.get("encrypted_content")
            sig = (
                f"{RESPONSES_SIGNATURE_PREFIX}{encrypted}"
                if isinstance(encrypted, str) and encrypted
                else None
            )
            if summary_text or sig:
                saw_thinking = True
                blocks.append(ThinkingBlock(text=summary_text, signature=sig))
        elif kind == "message":
            content_items = item.get("content")
            if not isinstance(content_items, list):
                raise ModelProtocolError(
                    "protocol_error",
                    "Responses message content 格式无效。",
                    raw_reason="invalid_message_content",
                )
            text_chunks: list[str] = []
            for part in content_items:
                if not isinstance(part, dict) or not isinstance(part.get("type"), str):
                    raise ModelProtocolError(
                        "protocol_error",
                        "Responses message part 无效。",
                        raw_reason="invalid_message_part",
                    )
                if part["type"] == "refusal":
                    saw_refusal = True
                elif part["type"] == "output_text":
                    if not isinstance(part.get("text"), str):
                        raise ModelProtocolError(
                            "protocol_error",
                            "Responses output_text 缺少文本。",
                            raw_reason="invalid_output_text",
                        )
                    text_chunks.append(part["text"])
            merged = redact_image_data("".join(text_chunks), secrets)
            if merged:
                saw_text = True
                blocks.append(TextBlock(text=merged))
        elif kind == "function_call":
            saw_tool_call = True
            if status_str == "incomplete":
                # Drop incomplete/partial tool calls on length truncation.
                continue
            if status_str != "completed":
                raise ModelProtocolError(
                    "stream_incomplete",
                    "Responses 工具调用响应缺少 completed 状态。",
                    retryable=False,
                    raw_reason="missing_tool_response_status",
                )
            item_status = item.get("status")
            if item_status is not None and item_status != "completed":
                raise ModelProtocolError(
                    "stream_incomplete",
                    f"Responses function_call 未完成：{item_status}",
                    retryable=False,
                    raw_reason=f"incomplete_function_call:{item_status}",
                )
            name = item.get("name")
            raw_args = item.get("arguments")
            if (
                not isinstance(name, str)
                or not name.strip()
                or not isinstance(raw_args, str)
            ):
                raise ModelProtocolError(
                    "invalid_tool_arguments",
                    "Responses function_call 缺少名称或参数。",
                    raw_reason="invalid_function_call",
                )
            parsed = parse_tool_arguments(raw_args, tool_name=name, api_key=api_key)
            raw_call_id = item.get("call_id") or item.get("id")
            call_id = (
                raw_call_id.strip()
                if isinstance(raw_call_id, str) and raw_call_id.strip()
                else f"call_{idx}"
            )
            call_block = ToolCallBlock(id=call_id, name=name, arguments=parsed)
            tool_calls.append(call_block)
            blocks.append(call_block)

    if not saw_thinking and fallback_thinking:
        blocks.insert(0, ThinkingBlock(text=fallback_thinking, signature=None))
    if not saw_text and fallback_text and not saw_refusal:
        blocks.append(TextBlock(text=redact_image_data(fallback_text, secrets)))

    if status_str == "incomplete":
        return (
            ModelResponse(
                content=tuple(blocks),
                stop_reason="length",
                usage=usage,
                provider_model=provider_model,
                raw_stop_reason=incomplete_reason or "incomplete",
                tool_calls_truncated=saw_tool_call,
            ),
            [],
        )

    if tool_calls:
        stop_reason: StopReason = "tool_use"
    elif saw_refusal and not saw_text and not fallback_text:
        raise ModelProtocolError(
            "content_filtered",
            "模型拒绝生成回复。",
            retryable=False,
            raw_reason="refusal",
        )
    else:
        stop_reason = "stop"

    return (
        ModelResponse(
            content=tuple(blocks),
            stop_reason=stop_reason,
            usage=usage,
            provider_model=provider_model,
            raw_stop_reason=status_str or "completed",
        ),
        tool_calls,
    )


def decode_json_response(
    payload: object, request: ModelRequest, *, api_key: str = ""
) -> ModelResponse:
    response, _calls = _decode_response_object(payload, request, api_key=api_key)
    return response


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
    terminal_response: ModelResponse | None = None
    terminal_calls: list[ToolCallBlock] = []
    unfinished_call_ids: set[str] = set()
    saw_tool_call = False

    for event_name, data in frames:
        if data == "[DONE]":
            break
        try:
            event = json.loads(data)
        except ValueError:
            raise ModelProtocolError(
                "protocol_error",
                "Responses 流式帧不是有效 JSON。",
                raw_reason="invalid_sse_json",
            ) from None
        if not isinstance(event, dict):
            raise ModelProtocolError(
                "protocol_error",
                "Responses 流式帧不是 JSON 对象。",
                raw_reason="non_object_sse",
            )
        kind = event.get("type") if isinstance(event.get("type"), str) else event_name
        if not isinstance(kind, str):
            raise ModelProtocolError(
                "protocol_error",
                "Responses 流式帧缺少 type。",
                raw_reason="missing_event_type",
            )

        if kind == "response.output_text.delta":
            delta = event.get("delta")
            if isinstance(delta, str) and delta:
                text_parts.append(delta)
                redactor.feed(delta)
                if emitted_chunks:
                    yield from emitted_chunks
                    emitted_chunks.clear()
        elif kind == "response.reasoning_summary_text.delta":
            delta = event.get("delta")
            if isinstance(delta, str) and delta:
                thinking_parts.append(delta)
                yield ThinkingDeltaEvent(text=delta)
        elif kind == "response.output_item.added":
            item = event.get("item")
            if isinstance(item, dict) and item.get("type") == "function_call":
                saw_tool_call = True
        elif kind in (
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
        ):
            saw_tool_call = True
        elif kind == "response.output_item.done":
            item = event.get("item")
            if isinstance(item, dict) and item.get("type") == "function_call":
                saw_tool_call = True
                item_status = item.get("status")
                if item_status is not None and item_status != "completed":
                    raw_call_id = item.get("call_id") or item.get("id")
                    if isinstance(raw_call_id, str) and raw_call_id.strip():
                        unfinished_call_ids.add(raw_call_id.strip())
                    else:
                        unfinished_call_ids.add(f"call_{event.get('output_index', 0)}")
        elif kind in ("response.completed", "response.incomplete"):
            terminal = event.get("response")
            if kind == "response.incomplete" and isinstance(terminal, dict):
                terminal = {**terminal, "status": "incomplete"}
            terminal_response, terminal_calls = _decode_response_object(
                terminal,
                request,
                api_key=api_key,
                fallback_text="".join(text_parts),
                fallback_thinking="".join(thinking_parts),
                fallback_tool_call_seen=saw_tool_call,
            )
            if terminal_response.stop_reason != "length" and any(
                call.id in unfinished_call_ids for call in terminal_calls
            ):
                raise ModelProtocolError(
                    "stream_incomplete",
                    "Responses function_call 未完成。",
                    retryable=False,
                    raw_reason="incomplete_function_call",
                )
            break
        elif kind == "response.failed":
            failed_obj = event.get("response")
            raise classify_stream_error(
                failed_obj if isinstance(failed_obj, dict) else event,
                api_key=api_key,
                default_reason="response_failed",
            )
        elif kind == "error":
            raise classify_stream_error(
                event, api_key=api_key, default_reason="response_error"
            )
        # Note: function_call_arguments.delta is intentionally NOT emitted as ToolCallEvent
        # until response.completed validates the full arguments.

    if terminal_response is None:
        raise ModelProtocolError(
            "stream_interrupted",
            "Responses 流式响应在结束前中断。",
            retryable=True,
            raw_reason="missing_terminal_event",
        )

    redactor.flush()
    if emitted_chunks:
        yield from emitted_chunks
        emitted_chunks.clear()

    for call_block in terminal_calls:
        yield ToolCallEvent(call=call_block)
    yield ResponseCompletedEvent(response=terminal_response)
