"""Cross-protocol capabilities, message normalization, tool ID pairing, and image redaction."""

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from hashlib import sha256

from app.llm.types import (
    ContentBlock,
    ImageBlock,
    ModelMessage,
    ModelProtocolError,
    TextBlock,
    ThinkingBlock,
    TokenUsage,
    ToolCallBlock,
    ToolResultBlock,
)

RESPONSES_SIGNATURE_PREFIX = "responses:"
_ANTHROPIC_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_UNSUPPORTED_VISION_NOTE = "（当前模型未启用图片输入能力，无法查看图片内容）"


@dataclass(frozen=True)
class ModelCapabilities:
    supports_vision: bool = True
    supports_thinking: bool = True
    supports_prompt_cache: bool = True
    supports_parallel_tool_calls: bool = True


def normalize_token_int(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def normalize_openai_usage(
    payload: object, *, input_key: str, output_key: str, details_key: str
) -> TokenUsage | None:
    if not isinstance(payload, dict):
        return None
    input_tokens = normalize_token_int(payload.get(input_key))
    output_tokens = normalize_token_int(payload.get(output_key))
    if input_tokens is None or output_tokens is None:
        return None
    details = payload.get(details_key)
    cache_read = (
        normalize_token_int(details.get("cached_tokens"))
        if isinstance(details, dict)
        else None
    )
    total = normalize_token_int(payload.get("total_tokens"))
    if total is None:
        total = input_tokens + output_tokens
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total,
        cache_read_tokens=cache_read,
        cache_write_tokens=None,
    )


def normalize_anthropic_usage(payload: object) -> TokenUsage | None:
    if not isinstance(payload, dict):
        return None
    raw_input = normalize_token_int(payload.get("input_tokens"))
    output_tokens = normalize_token_int(payload.get("output_tokens"))
    if raw_input is None or output_tokens is None:
        return None
    cache_read = normalize_token_int(payload.get("cache_read_input_tokens"))
    cache_write = normalize_token_int(payload.get("cache_creation_input_tokens"))
    total_input = raw_input + (cache_read or 0) + (cache_write or 0)
    return TokenUsage(
        input_tokens=total_input,
        output_tokens=output_tokens,
        total_tokens=total_input + output_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
    )


def resolve_cache_key(raw_key: str | None) -> str | None:
    if raw_key is None:
        return None
    stripped = raw_key.strip()
    if not stripped:
        return None
    if len(stripped) <= 64:
        return stripped
    return "rent-" + sha256(stripped.encode("utf-8")).hexdigest()[:48]


def image_placeholder_text(
    block: ImageBlock, *, vision_unsupported: bool = False
) -> str:
    base = (block.placeholder or "").strip() or "[附带图片]"
    if vision_unsupported:
        return f"{base}{_UNSUPPORTED_VISION_NOTE}"
    return base


def extract_request_image_secrets(messages: Sequence[ModelMessage]) -> tuple[str, ...]:
    secrets: list[str] = []
    seen: set[str] = set()
    for message in messages:
        for block in message.content:
            if isinstance(block, ImageBlock) and block.data_base64:
                data_url = f"data:{block.mime_type};base64,{block.data_base64}"
                for candidate in (data_url, block.data_base64):
                    if candidate not in seen:
                        seen.add(candidate)
                        secrets.append(candidate)
    return tuple(secrets)


class ImageRedactingEmitter:
    """Redacts echoed image base64 payloads from streamed text deltas."""

    def __init__(self, emit: Callable[[str], None], secrets: Sequence[str]) -> None:
        self._emit = emit
        self._secrets = tuple(secrets)
        self._pending = ""

    def feed(self, chunk: str) -> None:
        if not self._secrets:
            if chunk:
                self._emit(chunk)
            return
        text = self._pending + chunk
        for secret in self._secrets:
            text = text.replace(secret, "[图片数据]")
        split = next(
            (
                index
                for index in range(len(text))
                if any(secret.startswith(text[index:]) for secret in self._secrets)
            ),
            len(text),
        )
        self._pending = text[split:]
        if split:
            self._emit(text[:split])

    def flush(self) -> None:
        if self._pending:
            self._emit(self._pending)
            self._pending = ""


def redact_image_data(text: str, secrets: Sequence[str]) -> str:
    cleaned = text
    for secret in secrets:
        cleaned = cleaned.replace(secret, "[图片数据]")
    return cleaned


class ToolCallIdMapper:
    """Maps arbitrary tool call IDs deterministically to protocol-safe unique IDs."""

    def __init__(self, *, strict_anthropic: bool) -> None:
        self._strict_anthropic = strict_anthropic
        self._mapping: dict[str, str] = {}
        self._used: set[str] = set()

    def map_id(self, raw_id: str) -> str:
        existing = self._mapping.get(raw_id)
        if existing is not None:
            return existing
        candidate = raw_id.strip()
        needs_hash = not candidate
        if (
            self._strict_anthropic
            and not _ANTHROPIC_ID_RE.fullmatch(candidate)
            or len(candidate) > 64
        ):
            needs_hash = True
        if needs_hash or candidate in self._used:
            digest = sha256(raw_id.encode("utf-8")).hexdigest()
            candidate = f"tc_{digest[:24]}"
            suffix = 1
            while candidate in self._used:
                candidate = f"tc_{digest[:20]}_{suffix}"
                suffix += 1
        self._mapping[raw_id] = candidate
        self._used.add(candidate)
        return candidate


def parse_tool_arguments(
    raw_arguments: str, *, tool_name: str, api_key: str = ""
) -> dict[str, object]:
    text = raw_arguments.strip() if raw_arguments else "{}"
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except ValueError:
        raise ModelProtocolError(
            "invalid_tool_arguments",
            f"工具 {tool_name or 'unknown'} 返回的参数不是有效 JSON。",
            retryable=False,
            raw_reason=f"invalid_json:{tool_name or 'unknown'}",
        ) from None
    if not isinstance(parsed, dict):
        raise ModelProtocolError(
            "invalid_tool_arguments",
            f"工具 {tool_name or 'unknown'} 返回的参数必须是 JSON 对象。",
            retryable=False,
            raw_reason=f"non_object_args:{tool_name or 'unknown'}",
        )
    return parsed


def is_native_anthropic_signature(signature: str | None) -> bool:
    return bool(signature) and not signature.startswith(RESPONSES_SIGNATURE_PREFIX)


def extract_responses_encrypted_content(signature: str | None) -> str | None:
    if not signature or not signature.startswith(RESPONSES_SIGNATURE_PREFIX):
        return None
    encrypted = signature[len(RESPONSES_SIGNATURE_PREFIX) :]
    return encrypted or None


def normalize_conversation_messages(
    messages: Sequence[ModelMessage],
    *,
    strict_anthropic_ids: bool,
    supports_vision: bool,
) -> tuple[list[ModelMessage], list[ModelMessage]]:
    """Separate system messages and repair cross-protocol tool pairing & images.

    Guarantees:
    - Every assistant ToolCallBlock receives a paired ToolResultBlock immediately
      afterward (reordering out-of-order completions, synthesizing error results
      for missing/orphan calls).
    - Orphan ToolResultBlocks without a matching preceding call degrade safely
      to user TextBlocks so providers do not reject the request with HTTP 400.
    - ImageBlocks without data_base64, inside non-user roles, or when
      supports_vision is False degrade to explicit placeholder TextBlocks.
    """
    id_mapper = ToolCallIdMapper(strict_anthropic=strict_anthropic_ids)
    system_messages: list[ModelMessage] = []
    dialogue: list[ModelMessage] = []

    def _normalize_image(block: ImageBlock, *, allow_image: bool) -> ContentBlock:
        if block.data_base64 and allow_image and supports_vision:
            return block
        return TextBlock(
            text=image_placeholder_text(
                block,
                vision_unsupported=bool(block.data_base64 and not supports_vision),
            )
        )

    pending_calls: list[ToolCallBlock] = []
    buffered_results: dict[str, ToolResultBlock] = {}
    extra_user_blocks: list[ContentBlock] = []
    pending_breakpoint = False

    def _flush_pending_calls() -> None:
        nonlocal pending_calls, buffered_results, extra_user_blocks, pending_breakpoint
        if pending_calls:
            ordered_results: list[ToolResultBlock] = []
            for call in pending_calls:
                matched = buffered_results.pop(call.id, None)
                if matched is None:
                    ordered_results.append(
                        ToolResultBlock(
                            tool_call_id=call.id,
                            name=call.name,
                            content="[工具结果缺失]",
                            is_error=True,
                        )
                    )
                else:
                    ordered_results.append(matched)
            dialogue.append(
                ModelMessage(
                    role="tool",
                    content=tuple(ordered_results),
                    cache_breakpoint=pending_breakpoint and not extra_user_blocks,
                )
            )
        for orphan in buffered_results.values():
            extra_user_blocks.append(
                TextBlock(
                    text=f"[历史工具结果 {orphan.name} ({orphan.tool_call_id})]: {orphan.content}"
                )
            )
        if extra_user_blocks:
            dialogue.append(
                ModelMessage(
                    role="user",
                    content=tuple(extra_user_blocks),
                    cache_breakpoint=pending_breakpoint,
                )
            )
        pending_calls = []
        buffered_results = {}
        extra_user_blocks = []
        pending_breakpoint = False

    for message in messages:
        if message.role == "system":
            sys_blocks: list[ContentBlock] = [
                _normalize_image(block, allow_image=False)
                if isinstance(block, ImageBlock)
                else block
                for block in message.content
                if not isinstance(block, ThinkingBlock)
            ]
            if sys_blocks:
                system_messages.append(
                    ModelMessage(
                        role="system",
                        content=tuple(sys_blocks),
                        cache_breakpoint=message.cache_breakpoint,
                    )
                )
            continue

        if message.role == "tool":
            pending_breakpoint = pending_breakpoint or message.cache_breakpoint
            pending_ids = {call.id for call in pending_calls}
            for block in message.content:
                if isinstance(block, ToolResultBlock):
                    mapped_id = id_mapper.map_id(block.tool_call_id)
                    mapped = ToolResultBlock(
                        tool_call_id=mapped_id,
                        name=block.name,
                        content=block.content,
                        is_error=block.is_error,
                    )
                    if mapped_id in pending_ids:
                        buffered_results.setdefault(mapped_id, mapped)
                    else:
                        extra_user_blocks.append(
                            TextBlock(
                                text=f"[历史工具结果 {mapped.name} ({mapped.tool_call_id})]: {mapped.content}"
                            )
                        )
                elif isinstance(block, ImageBlock):
                    extra_user_blocks.append(_normalize_image(block, allow_image=False))
                elif isinstance(block, TextBlock) and block.text:
                    extra_user_blocks.append(block)
            continue

        _flush_pending_calls()

        if message.role == "assistant":
            out_blocks: list[ContentBlock] = []
            new_calls: list[ToolCallBlock] = []
            for block in message.content:
                if isinstance(block, ToolCallBlock):
                    mapped_call = ToolCallBlock(
                        id=id_mapper.map_id(block.id),
                        name=block.name,
                        arguments=block.arguments,
                    )
                    out_blocks.append(mapped_call)
                    new_calls.append(mapped_call)
                elif isinstance(block, ImageBlock):
                    out_blocks.append(_normalize_image(block, allow_image=False))
                elif isinstance(block, ToolResultBlock):
                    out_blocks.append(
                        TextBlock(text=f"[工具结果 {block.name}]: {block.content}")
                    )
                else:
                    out_blocks.append(block)
            if out_blocks:
                dialogue.append(
                    ModelMessage(
                        role="assistant",
                        content=tuple(out_blocks),
                        cache_breakpoint=message.cache_breakpoint,
                    )
                )
            pending_calls = new_calls
            continue

        # user message
        user_blocks: list[ContentBlock] = []
        for block in message.content:
            if isinstance(block, ImageBlock):
                user_blocks.append(_normalize_image(block, allow_image=True))
            elif isinstance(block, ToolResultBlock):
                user_blocks.append(
                    TextBlock(text=f"[工具结果 {block.name}]: {block.content}")
                )
            elif isinstance(block, ThinkingBlock):
                continue
            else:
                user_blocks.append(block)
        if user_blocks:
            dialogue.append(
                ModelMessage(
                    role="user",
                    content=tuple(user_blocks),
                    cache_breakpoint=message.cache_breakpoint,
                )
            )

    _flush_pending_calls()
    return system_messages, dialogue
