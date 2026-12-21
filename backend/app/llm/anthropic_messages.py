"""Anthropic Messages protocol encoder and stream/JSON decoders."""

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from app.llm.capabilities import (
    ImageRedactingEmitter,
    ModelCapabilities,
    extract_request_image_secrets,
    is_native_anthropic_signature,
    normalize_anthropic_usage,
    normalize_conversation_messages,
    normalize_token_int,
    parse_tool_arguments,
    redact_image_data,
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

ANTHROPIC_VERSION = "2023-06-01"
_CACHE_CONTROL: dict[str, str] = {"type": "ephemeral"}
_MAX_CACHE_BREAKPOINTS = 4


def endpoint_url(base_url: str) -> str:
    trimmed = base_url.rstrip("/")
    return (
        f"{trimmed}/messages" if trimmed.endswith("/v1") else f"{trimmed}/v1/messages"
    )


def auth_headers(api_key: str) -> dict[str, str]:
    return (
        {
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
        }
        if api_key
        else {"anthropic-version": ANTHROPIC_VERSION}
    )


def _is_cacheable_block(block: dict[str, object]) -> bool:
    kind = block.get("type")
    if kind == "thinking":
        return False
    if kind == "text":
        return bool(block.get("text"))
    return kind in ("image", "tool_use", "tool_result")


def _mark_last_cacheable(blocks: list[dict[str, object]]) -> bool:
    for index in range(len(blocks) - 1, -1, -1):
        if _is_cacheable_block(blocks[index]):
            if "cache_control" in blocks[index]:
                return False
            blocks[index] = blocks[index] | {"cache_control": _CACHE_CONTROL}
            return True
    return False


def _encode_user_blocks(
    message: ModelMessage,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    tool_results: list[dict[str, object]] = []
    other_blocks: list[dict[str, object]] = []
    for block in message.content:
        if isinstance(block, ToolResultBlock):
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.tool_call_id,
                    "content": block.content,
                    "is_error": block.is_error,
                }
            )
        elif isinstance(block, TextBlock) and block.text:
            other_blocks.append({"type": "text", "text": block.text})
        elif isinstance(block, ImageBlock) and block.data_base64:
            other_blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": block.mime_type,
                        "data": block.data_base64,
                    },
                }
            )
    return tool_results, other_blocks


def _encode_assistant_blocks(message: ModelMessage) -> list[dict[str, object]]:
    blocks: list[dict[str, object]] = []
    for block in message.content:
        if isinstance(block, ThinkingBlock):
            # Anthropic strictly rejects unsigned or foreign thinking signatures.
            if is_native_anthropic_signature(block.signature):
                blocks.append(
                    {
                        "type": "thinking",
                        "thinking": block.text,
                        "signature": block.signature,
                    }
                )
        elif isinstance(block, TextBlock) and block.text:
            blocks.append({"type": "text", "text": block.text})
        elif isinstance(block, ToolCallBlock):
            blocks.append(
                {
                    "type": "tool_use",
                    "id": block.id,
                    "name": block.name,
                    "input": block.arguments,
                }
            )
    return blocks


def _apply_breakpoints(
    system_blocks: list[dict[str, object]],
    dialogue_entries: list[tuple[dict[str, object], bool]],
    *,
    implicit_enabled: bool,
) -> None:
    targets: list[tuple[str, int]] = []
    for idx, block in enumerate(system_blocks):
        if block.get("_bp"):
            targets.append(("sys", idx))
    for idx, (_msg, marked) in enumerate(dialogue_entries):
        if marked:
            targets.append(("msg", idx))

    if not targets and implicit_enabled:
        if system_blocks:
            targets.append(("sys", len(system_blocks) - 1))
        if dialogue_entries:
            targets.append(("msg", len(dialogue_entries) - 1))

    # Strip internal marker before mutating blocks.
    for block in system_blocks:
        block.pop("_bp", None)

    deduped = list(dict.fromkeys(targets))
    if len(deduped) > _MAX_CACHE_BREAKPOINTS:
        # Keep the earliest system prefix (if any) and the most recent dialogue points.
        sys_points = [item for item in deduped if item[0] == "sys"]
        msg_points = [item for item in deduped if item[0] == "msg"]
        keep: list[tuple[str, int]] = []
        if sys_points:
            keep.append(sys_points[-1])
        remaining = _MAX_CACHE_BREAKPOINTS - len(keep)
        keep.extend(msg_points[-remaining:] if remaining > 0 else [])
        deduped = keep

    for kind, idx in deduped:
        if kind == "sys":
            if _is_cacheable_block(system_blocks[idx]):
                system_blocks[idx]["cache_control"] = _CACHE_CONTROL
        else:
            content = dialogue_entries[idx][0].get("content")
            if isinstance(content, list):
                _mark_last_cacheable(content)


def build_body(
    request: ModelRequest,
    *,
    model: str,
    capabilities: ModelCapabilities,
    stream: bool,
) -> dict[str, object]:
    system_msgs, dialogue_msgs = normalize_conversation_messages(
        request.messages,
        strict_anthropic_ids=True,
        supports_vision=capabilities.supports_vision,
    )
    system_blocks: list[dict[str, object]] = []
    for msg in system_msgs:
        text = "".join(
            block.text for block in msg.content if isinstance(block, TextBlock)
        )
        if text:
            item: dict[str, object] = {"type": "text", "text": text}
            if msg.cache_breakpoint:
                item["_bp"] = True
            system_blocks.append(item)

    dialogue_entries: list[tuple[dict[str, object], bool]] = []
    pending_tool_results: list[dict[str, object]] = []
    pending_user_blocks: list[dict[str, object]] = []
    pending_user_bp = False

    def _flush_user() -> None:
        nonlocal pending_tool_results, pending_user_blocks, pending_user_bp
        if pending_tool_results or pending_user_blocks:
            # Anthropic requires tool_result blocks to precede text/image blocks.
            dialogue_entries.append(
                (
                    {
                        "role": "user",
                        "content": [*pending_tool_results, *pending_user_blocks],
                    },
                    pending_user_bp,
                )
            )
            pending_tool_results = []
            pending_user_blocks = []
            pending_user_bp = False

    for msg in dialogue_msgs:
        if msg.role in ("tool", "user"):
            t_res, others = _encode_user_blocks(msg)
            pending_tool_results.extend(t_res)
            pending_user_blocks.extend(others)
            pending_user_bp = pending_user_bp or msg.cache_breakpoint
        else:
            _flush_user()
            encoded = _encode_assistant_blocks(msg)
            if encoded:
                dialogue_entries.append(
                    ({"role": "assistant", "content": encoded}, msg.cache_breakpoint)
                )
    _flush_user()

    if capabilities.supports_prompt_cache:
        implicit_enabled = bool(request.cache_key and request.cache_key.strip())
        _apply_breakpoints(
            system_blocks, dialogue_entries, implicit_enabled=implicit_enabled
        )
    else:
        for block in system_blocks:
            block.pop("_bp", None)

    body: dict[str, object] = {
        "model": model,
        "messages": [entry[0] for entry in dialogue_entries],
        "max_tokens": request.max_output_tokens,
        "stream": stream,
    }
    if system_blocks:
        body["system"] = system_blocks
    if request.temperature is not None:
        body["temperature"] = request.temperature
    if request.tools:
        body["tools"] = [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema,
            }
            for tool in request.tools
        ]
        choice = request.tool_choice or "auto"
        if choice == "none":
            body["tool_choice"] = {"type": "none"}
        else:
            tool_choice_obj: dict[str, object] = {
                "type": "any" if choice == "required" else "auto"
            }
            if (
                request.parallel_tool_calls is False
                or not capabilities.supports_parallel_tool_calls
            ):
                tool_choice_obj["disable_parallel_tool_use"] = True
            body["tool_choice"] = tool_choice_obj
    return body


def decode_json_response(
    payload: object, request: ModelRequest, *, api_key: str = ""
) -> ModelResponse:
    if not isinstance(payload, dict):
        raise ModelProtocolError(
            "protocol_error",
            "Anthropic 响应不是有效 JSON 对象。",
            raw_reason="non_object",
        )
    if payload.get("type") == "error" or payload.get("error") is not None:
        raise classify_stream_error(payload, api_key=api_key)

    raw_stop = payload.get("stop_reason")
    if raw_stop is not None and not isinstance(raw_stop, str):
        raise ModelProtocolError(
            "protocol_error",
            "Anthropic stop_reason 字段无效。",
            raw_reason="invalid_stop_reason",
        )
    stop_str = raw_stop if isinstance(raw_stop, str) else None
    if stop_str == "model_context_window_exceeded" or (
        stop_str and is_context_window_exceeded(stop_str, "")
    ):
        raise ModelProtocolError(
            "context_window_exceeded",
            "模型上下文窗口超限。",
            retryable=False,
            raw_reason=stop_str,
        )
    if stop_str == "refusal":
        raise ModelProtocolError(
            "content_filtered",
            "模型拒绝生成回复。",
            retryable=False,
            raw_reason="refusal",
        )
    if stop_str == "pause_turn":
        raise ModelProtocolError(
            "stream_incomplete",
            "模型回复在 pause_turn 处暂停，未完整结束。",
            retryable=False,
            raw_reason="pause_turn",
        )

    raw_content = payload.get("content")
    if not isinstance(raw_content, list):
        raise ModelProtocolError(
            "protocol_error",
            "Anthropic 响应缺少 content 列表。",
            raw_reason="missing_content",
        )

    secrets = extract_request_image_secrets(request.messages)
    blocks: list[ContentBlock] = []
    tool_calls: list[ToolCallBlock] = []
    saw_tool_call = False
    for idx, part in enumerate(raw_content):
        if not isinstance(part, dict) or not isinstance(part.get("type"), str):
            raise ModelProtocolError(
                "protocol_error",
                "Anthropic content 块无效。",
                raw_reason="invalid_content_block",
            )
        kind = part["type"]
        if kind == "thinking":
            text = part.get("thinking")
            sig = part.get("signature")
            if isinstance(text, str):
                blocks.append(
                    ThinkingBlock(
                        text=text,
                        signature=sig if isinstance(sig, str) and sig else None,
                    )
                )
        elif kind == "text":
            text = part.get("text")
            if not isinstance(text, str):
                raise ModelProtocolError(
                    "protocol_error",
                    "Anthropic text 块缺少文本。",
                    raw_reason="invalid_text_block",
                )
            cleaned = redact_image_data(text, secrets)
            if cleaned:
                blocks.append(TextBlock(text=cleaned))
        elif kind == "tool_use":
            saw_tool_call = True
            if stop_str == "max_tokens":
                continue
            name = part.get("name")
            tool_input = part.get("input")
            if (
                not isinstance(name, str)
                or not name.strip()
                or not isinstance(tool_input, dict)
            ):
                raise ModelProtocolError(
                    "invalid_tool_arguments",
                    "Anthropic tool_use 块缺少名称或对象参数。",
                    raw_reason="invalid_tool_use",
                )
            raw_id = part.get("id")
            call_id = (
                raw_id.strip()
                if isinstance(raw_id, str) and raw_id.strip()
                else f"toolu_{idx}"
            )
            call_block = ToolCallBlock(id=call_id, name=name, arguments=tool_input)
            tool_calls.append(call_block)
            blocks.append(call_block)

    usage = normalize_anthropic_usage(payload.get("usage"))
    provider_model = (
        payload.get("model") if isinstance(payload.get("model"), str) else None
    )

    if stop_str == "max_tokens":
        return ModelResponse(
            content=tuple(blocks),
            stop_reason="length",
            usage=usage,
            provider_model=provider_model,
            raw_stop_reason=stop_str,
            tool_calls_truncated=saw_tool_call,
        )
    if tool_calls:
        if stop_str != "tool_use":
            raise ModelProtocolError(
                "stream_incomplete",
                "Anthropic 工具调用终态与 stop_reason 不一致。",
                retryable=False,
                raw_reason=f"invalid_tool_stop_reason:{stop_str or 'missing'}",
            )
        stop_reason: StopReason = "tool_use"
    elif stop_str == "tool_use":
        raise ModelProtocolError(
            "invalid_tool_arguments",
            "模型声明调用工具但未返回 tool_use 块。",
            raw_reason="empty_tool_use",
        )
    else:
        stop_reason = "stop"

    return ModelResponse(
        content=tuple(blocks),
        stop_reason=stop_reason,
        usage=usage,
        provider_model=provider_model,
        raw_stop_reason=stop_str,
    )


@dataclass
class _AnthropicBlock:
    kind: str
    text: str = ""
    signature: str = ""
    call_id: str = ""
    name: str = ""
    arguments: str = ""
    closed: bool = False


def _merge_usage(target: dict[str, int], raw: object) -> None:
    if not isinstance(raw, dict):
        return
    for key, value in raw.items():
        parsed = normalize_token_int(value)
        if parsed is not None:
            target[key] = parsed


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
    blocks: dict[int, _AnthropicBlock] = {}
    usage_counts: dict[str, int] = {}
    provider_model: str | None = None
    stop_reason_raw: str | None = None
    stopped = False

    for event_name, data in frames:
        try:
            event = json.loads(data)
        except ValueError:
            raise ModelProtocolError(
                "protocol_error",
                "Anthropic 流式帧不是有效 JSON。",
                raw_reason="invalid_sse_json",
            ) from None
        if not isinstance(event, dict):
            raise ModelProtocolError(
                "protocol_error",
                "Anthropic 流式帧不是 JSON 对象。",
                raw_reason="non_object_sse",
            )
        kind = event.get("type") if isinstance(event.get("type"), str) else event_name
        if not isinstance(kind, str):
            raise ModelProtocolError(
                "protocol_error",
                "Anthropic 流式帧缺少 type。",
                raw_reason="missing_event_type",
            )

        if kind == "error":
            raise classify_stream_error(
                event, api_key=api_key, default_reason="anthropic_error"
            )
        if kind == "message_start":
            message = event.get("message")
            if isinstance(message, dict):
                if isinstance(message.get("model"), str):
                    provider_model = message["model"]
                _merge_usage(usage_counts, message.get("usage"))
        elif kind == "content_block_start":
            index = event.get("index")
            block = event.get("content_block")
            if type(index) is not int or index < 0 or not isinstance(block, dict):
                raise ModelProtocolError(
                    "protocol_error",
                    "Anthropic content_block_start 格式无效。",
                    raw_reason="invalid_block_start",
                )
            btype = block.get("type")
            if not isinstance(btype, str):
                raise ModelProtocolError(
                    "protocol_error",
                    "Anthropic content_block 缺少 type。",
                    raw_reason="missing_block_type",
                )
            if btype == "text":
                initial_text = (
                    block.get("text") if isinstance(block.get("text"), str) else ""
                )
                blocks[index] = _AnthropicBlock(kind="text", text=initial_text)
                if initial_text:
                    redactor.feed(initial_text)
                    if emitted_chunks:
                        yield from emitted_chunks
                        emitted_chunks.clear()
            elif btype == "thinking":
                initial_thinking = (
                    block.get("thinking")
                    if isinstance(block.get("thinking"), str)
                    else ""
                )
                initial_sig = (
                    block.get("signature")
                    if isinstance(block.get("signature"), str)
                    else ""
                )
                blocks[index] = _AnthropicBlock(
                    kind="thinking", text=initial_thinking, signature=initial_sig
                )
                if initial_thinking:
                    yield ThinkingDeltaEvent(text=initial_thinking)
            elif btype == "tool_use":
                name = block.get("name")
                raw_input = block.get("input")
                if (
                    not isinstance(name, str)
                    or not name.strip()
                    or not isinstance(raw_input, dict)
                ):
                    raise ModelProtocolError(
                        "invalid_tool_arguments",
                        "Anthropic tool_use 块无效。",
                        raw_reason="invalid_tool_start",
                    )
                call_id = (
                    block.get("id")
                    if isinstance(block.get("id"), str) and block.get("id")
                    else f"toolu_{index}"
                )
                # Anthropic starts streamed tool_use blocks with an empty input dict.
                initial_args = json.dumps(raw_input) if raw_input else ""
                blocks[index] = _AnthropicBlock(
                    kind="tool_use",
                    call_id=call_id,
                    name=name,
                    arguments=initial_args,
                )
            else:
                blocks[index] = _AnthropicBlock(kind=btype)
        elif kind == "content_block_delta":
            index = event.get("index")
            delta = event.get("delta")
            if (
                type(index) is not int
                or index not in blocks
                or not isinstance(delta, dict)
            ):
                raise ModelProtocolError(
                    "protocol_error",
                    "Anthropic content_block_delta 格式无效。",
                    raw_reason="invalid_block_delta",
                )
            acc = blocks[index]
            dtype = delta.get("type")
            if dtype == "text_delta" and acc.kind == "text":
                chunk = delta.get("text")
                if isinstance(chunk, str) and chunk:
                    acc.text += chunk
                    redactor.feed(chunk)
                    if emitted_chunks:
                        yield from emitted_chunks
                        emitted_chunks.clear()
            elif dtype == "thinking_delta" and acc.kind == "thinking":
                chunk = delta.get("thinking")
                if isinstance(chunk, str) and chunk:
                    acc.text += chunk
                    yield ThinkingDeltaEvent(text=chunk)
            elif dtype == "signature_delta" and acc.kind == "thinking":
                sig = delta.get("signature")
                if isinstance(sig, str):
                    acc.signature += sig
            elif dtype == "input_json_delta" and acc.kind == "tool_use":
                partial = delta.get("partial_json")
                if isinstance(partial, str):
                    acc.arguments += partial
        elif kind == "content_block_stop":
            index = event.get("index")
            if type(index) is not int or index not in blocks:
                raise ModelProtocolError(
                    "protocol_error",
                    "Anthropic content_block_stop 格式无效。",
                    raw_reason="invalid_block_stop",
                )
            blocks[index].closed = True
        elif kind == "message_delta":
            delta = event.get("delta")
            if isinstance(delta, dict) and isinstance(delta.get("stop_reason"), str):
                stop_reason_raw = delta["stop_reason"]
            _merge_usage(usage_counts, event.get("usage"))
        elif kind == "message_stop":
            stopped = True
            break

    if not stopped or stop_reason_raw is None:
        raise ModelProtocolError(
            "stream_interrupted",
            "Anthropic 流式响应在结束前中断。",
            retryable=True,
            raw_reason="missing_message_stop" if not stopped else "missing_stop_reason",
        )

    if stop_reason_raw == "model_context_window_exceeded" or is_context_window_exceeded(
        stop_reason_raw, ""
    ):
        raise ModelProtocolError(
            "context_window_exceeded",
            "模型上下文窗口超限。",
            retryable=False,
            raw_reason=stop_reason_raw,
        )
    if stop_reason_raw == "refusal":
        raise ModelProtocolError(
            "content_filtered",
            "模型拒绝生成回复。",
            retryable=False,
            raw_reason="refusal",
        )
    if stop_reason_raw == "pause_turn":
        raise ModelProtocolError(
            "stream_incomplete",
            "模型回复在 pause_turn 处暂停，未完整结束。",
            retryable=False,
            raw_reason="pause_turn",
        )

    redactor.flush()
    if emitted_chunks:
        yield from emitted_chunks
        emitted_chunks.clear()

    content_blocks: list[ContentBlock] = []
    tool_calls: list[ToolCallBlock] = []
    saw_tool_call = False
    for _idx, acc in sorted(blocks.items()):
        if acc.kind == "thinking":
            if acc.text or acc.signature:
                content_blocks.append(
                    ThinkingBlock(text=acc.text, signature=acc.signature or None)
                )
        elif acc.kind == "text":
            cleaned = redact_image_data(acc.text, secrets)
            if cleaned:
                content_blocks.append(TextBlock(text=cleaned))
        elif acc.kind == "tool_use":
            saw_tool_call = True
            if stop_reason_raw != "max_tokens":
                if not acc.closed:
                    raise ModelProtocolError(
                        "stream_incomplete",
                        "Anthropic 工具调用块未收到 content_block_stop。",
                        retryable=False,
                        raw_reason="unclosed_tool_use_block",
                    )
                parsed = parse_tool_arguments(
                    acc.arguments, tool_name=acc.name, api_key=api_key
                )
                call_block = ToolCallBlock(
                    id=acc.call_id, name=acc.name, arguments=parsed
                )
                tool_calls.append(call_block)
                content_blocks.append(call_block)

    usage: TokenUsage | None = normalize_anthropic_usage(usage_counts)

    if stop_reason_raw == "max_tokens":
        # Truncated: discard ALL partial tool calls; never emit ToolCallEvent.
        yield ResponseCompletedEvent(
            response=ModelResponse(
                content=tuple(content_blocks),
                stop_reason="length",
                usage=usage,
                provider_model=provider_model,
                raw_stop_reason=stop_reason_raw,
                tool_calls_truncated=saw_tool_call,
            )
        )
        return

    if tool_calls:
        if stop_reason_raw != "tool_use":
            raise ModelProtocolError(
                "stream_incomplete",
                "Anthropic 工具调用终态与 stop_reason 不一致。",
                retryable=False,
                raw_reason=f"invalid_tool_stop_reason:{stop_reason_raw}",
            )
        for call_block in tool_calls:
            yield ToolCallEvent(call=call_block)
        stop_reason: StopReason = "tool_use"
    elif stop_reason_raw == "tool_use":
        raise ModelProtocolError(
            "invalid_tool_arguments",
            "模型声明调用工具但未返回完整调用。",
            raw_reason="empty_tool_use",
        )
    else:
        stop_reason = "stop"

    yield ResponseCompletedEvent(
        response=ModelResponse(
            content=tuple(content_blocks),
            stop_reason=stop_reason,
            usage=usage,
            provider_model=provider_model,
            raw_stop_reason=stop_reason_raw,
        )
    )
