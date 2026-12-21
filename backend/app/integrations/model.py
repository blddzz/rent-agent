import asyncio
import json
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import AsyncExitStack, ExitStack, suppress
from functools import lru_cache
from hashlib import sha256
from threading import Event, Lock
from time import sleep
from typing import Literal, NamedTuple

import httpx
from dotenv import dotenv_values
from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.agent.errors import AgentError, check_cancelled
from app.agent.models import (
    IMAGE_MESSAGE_MARKER,
    PROMPT_BOUNDARY_MARKER,
    TurnAttachment,
    strip_internal_message_markers,
    without_image_data,
)
from app.agent.policy import CHAINABLE_READ_ONLY_TOOLS, Decision, NativeReply, Tool
from app.integrations.model_budget import (
    ContextTokens,
    OutputTokens,
    validate_input_budget,
)
from app.integrations.model_stream import (
    MAX_REPLY_LENGTH,
    ImageRedactingDeltas,
    SSEDecoder,
    StreamOutput,
    sse_data,
)


class AgentSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RENT_AGENT_",
        env_file=".env",
        extra="ignore",
        hide_input_in_errors=True,
    )

    mode: Literal["demo", "model"] = "demo"
    model_provider: Literal["responses", "openai", "anthropic"] = "responses"
    model_url: str = ""
    model_name: str = ""
    model_key: SecretStr | None = None
    model_env_file: str | None = None
    model_env_prefix: Literal["", "OPENAI", "ANTHROPIC"] = ""
    context_tokens: ContextTokens = 32000
    output_tokens: OutputTokens = 1200
    chroma_path: str = "../.local/chroma"

    @model_validator(mode="after")
    def validate_budget(self):
        validate_input_budget(self.context_tokens, self.output_tokens)
        return self

    @model_validator(mode="after")
    def resolve_provider_settings(self):
        if self.mode != "model":
            return self
        values = dotenv_values(self.model_env_file) if self.model_env_file else {}
        prefix = self.model_env_prefix or (
            "ANTHROPIC" if self.model_provider == "anthropic" else "OPENAI"
        )
        self.model_name = self.model_name or values.get(f"{prefix}_MODEL") or ""
        default_url = (
            "https://api.anthropic.com"
            if self.model_provider == "anthropic"
            else "https://api.openai.com/v1"
        )
        self.model_url = (
            self.model_url or values.get(f"{prefix}_BASE_URL") or default_url
        )
        if self.model_key is None or not self.model_key.get_secret_value():
            value = values.get(f"{prefix}_API_KEY")
            self.model_key = SecretStr(value) if value else None
        return self


@lru_cache
def settings() -> AgentSettings:
    return AgentSettings()


class ModelError(Exception):
    pass


class ModelProtocolError(ModelError):
    def __init__(self):
        super().__init__("模型服务返回的响应格式无效或未完整结束。")


class ToolOutputError(ModelError):
    def __init__(self):
        super().__init__("模型服务没有返回单个可用的工具调用。")


class InterruptedModelStream(AgentError):
    def __init__(self):
        super().__init__("model_stream_interrupted", "模型回复中断，请重新发起。", 503)


class Usage(NamedTuple):
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    peak_input_tokens: int | None = None

    def plus(self, other: "Usage") -> "Usage":
        self_peak = self.peak_input_tokens
        other_peak = other.peak_input_tokens
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.total_tokens + other.total_tokens,
            _sum_reported_tokens(self.cache_read_tokens, other.cache_read_tokens),
            _sum_reported_tokens(self.cache_write_tokens, other.cache_write_tokens),
            peak_input_tokens=max(
                self.input_tokens if self_peak is None else self_peak,
                other.input_tokens if other_peak is None else other_peak,
            ),
        )


def _sum_reported_tokens(first: int | None, second: int | None) -> int | None:
    if first is None:
        return second
    return first + (second or 0)


def _token_count(value: object) -> int | None:
    return value if type(value) is int else None


TRANSIENT_TRANSPORT_ERRORS = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadError,
    httpx.ReadTimeout,
    httpx.RemoteProtocolError,
)
RETRYABLE_STATUS = (429, 500, 502, 503, 504)
STREAM_UNSUPPORTED_STATUS = (400, 405, 415, 422, 501)
_unsupported_cache_endpoints: set[tuple[str, str]] = set()
_cache_endpoints_lock = Lock()
Call = tuple[str, str | dict]
ANSWER_NAME = "answer_from_evidence"
ANSWER_DESCRIPTION = "给出带证据的回答"
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
        "insufficient": {"type": "boolean"},
    },
    "required": ["answer", "citations", "insufficient"],
    "additionalProperties": False,
}


def reset_prompt_cache_downgrades() -> None:
    with _cache_endpoints_lock:
        _unsupported_cache_endpoints.clear()


def _remove_rejected_cache_key(
    status: int, body: dict, cache_endpoint: tuple[str, str] | None
) -> bool:
    if (
        cache_endpoint is None
        or status not in (400, 422)
        or "prompt_cache_key" not in body
    ):
        return False
    del body["prompt_cache_key"]
    with _cache_endpoints_lock:
        _unsupported_cache_endpoints.add(cache_endpoint)
    return True


def request_model(
    client: httpx.Client,
    endpoint: str,
    body: dict,
    *,
    cache_endpoint: tuple[str, str] | None = None,
) -> httpx.Response:
    def post() -> httpx.Response:
        response = client.post(endpoint, json=body)
        if _remove_rejected_cache_key(response.status_code, body, cache_endpoint):
            return client.post(endpoint, json=body)
        return response

    try:
        response = post()
        retry = response.status_code in RETRYABLE_STATUS
    except TRANSIENT_TRANSPORT_ERRORS:
        retry = True
    if retry:
        sleep(0.5)
        response = post()
    if response.is_error:
        raise ModelError(f"模型服务返回 HTTP {response.status_code}。")
    return response


def estimate_input(fields: dict) -> int:
    # Tool schemas are mostly ASCII JSON. Count one token per three ASCII bytes
    # for their repeated keys and syntax, and reserve UTF-8 bytes for other text.
    tools = fields.get("tools")
    schema_tokens = 0
    if tools is not None:
        schema = json.dumps(tools, ensure_ascii=False, separators=(",", ":"))
        ascii_bytes = len(schema.encode("ascii", errors="ignore"))
        schema_tokens = len(schema.encode()) - ascii_bytes + (ascii_bytes + 2) // 3
        fields = fields | {"tools": []}
    key = "input" if "input" in fields else "messages"
    messages = fields.get(key, [])
    framing = len(messages) + bool(fields.get("system") or fields.get("instructions"))
    images = 0
    measured = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if part.get("type") in {"input_image", "image_url", "image"}:
                    images += 1
                    parts.append({"type": part["type"]})
                else:
                    parts.append(part)
            message = message | {"content": parts}
        measured.append(message)
    if images:
        fields = fields | {key: measured}
    return (
        len(json.dumps(fields, ensure_ascii=False, separators=(",", ":")).encode())
        + 24 * framing
        + schema_tokens
        + 1200 * images
    )


REPAIR_HINT = {
    "role": "user",
    "content": "上次工具调用无效或回复为空。遵守最新续跑提示，直接用中文回复，或在需要且允许时调用一个可用工具并严格遵守参数结构。",
}


def _image_message_index(messages: list[dict]) -> int:
    for index, message in enumerate(messages):
        if message.get(IMAGE_MESSAGE_MARKER):
            return index
    return next(
        index
        for index in reversed(range(len(messages)))
        if messages[index]["role"] == "user"
    )


def repair_messages(
    messages: list[dict], attachments: Sequence[TurnAttachment] = ()
) -> list[dict]:
    repaired = [*messages, REPAIR_HINT.copy()]
    if attachments:
        index = _image_message_index(messages)
        repaired[index] = messages[index] | {IMAGE_MESSAGE_MARKER: True}
    return repaired


def anthropic_tool_options(tools: list[dict]) -> dict:
    return {
        "tools": tools,
        "tool_choice": {"type": "any", "disable_parallel_tool_use": True},
    }


def _anthropic_prompt(messages: list[dict], wire_messages: list[dict]) -> dict:
    last_boundary = {
        message.get(PROMPT_BOUNDARY_MARKER): index
        for index, message in enumerate(messages)
    }
    history_tail = last_boundary.get("history_tail")
    step_tail = last_boundary.get("step_observation")
    static_prefix = last_boundary.get("static_prefix")
    cache_control = {"cache_control": {"type": "ephemeral"}}
    system = []
    dialogue = []
    for index, message in enumerate(wire_messages):
        content = message["content"]
        if message["role"] == "system":
            block = {"type": "text", "text": content}
            system.append(block | cache_control if index == static_prefix else block)
        else:
            if index in (history_tail, step_tail):
                blocks = (
                    [{"type": "text", "text": content}]
                    if isinstance(content, str)
                    else content
                )
                if blocks:
                    message = message | {
                        "content": [*blocks[:-1], blocks[-1] | cache_control]
                    }
            dialogue.append(message)
    return {"system": system, "messages": dialogue}


def responses_tool_options(tools: list[dict]) -> dict:
    return {"tools": tools, "tool_choice": "required", "parallel_tool_calls": False}


def cancellable_lines(
    response: httpx.Response, cancel_event: Event | None
) -> Iterator[str]:
    check_cancelled(cancel_event)
    for line in response.iter_lines():
        check_cancelled(cancel_event)
        yield line


def protocol_object(value: object) -> dict:
    if not isinstance(value, dict):
        raise ModelProtocolError()
    return value


def protocol_items(value: object) -> list[dict]:
    if not isinstance(value, list):
        raise ModelProtocolError()
    return [protocol_object(item) for item in value]


def response_payload(response: httpx.Response) -> dict:
    try:
        payload = protocol_object(response.json())
    except ValueError:
        raise ModelProtocolError() from None
    if payload.get("error") is not None:
        raise ModelProtocolError()
    return payload


def response_output(response: dict) -> list[dict]:
    if (
        response.get("status") not in (None, "completed")
        or response.get("error") is not None
    ):
        raise ModelProtocolError()
    output = protocol_items(response.get("output"))
    for item in output:
        kind = item.get("type")
        if not isinstance(kind, str):
            raise ModelProtocolError()
        if kind == "function_call" and (
            not isinstance(item.get("name"), str)
            or not isinstance(item.get("arguments"), str)
        ):
            raise ModelProtocolError()
        if kind == "message":
            for part in protocol_items(item.get("content")):
                if not isinstance(part.get("type"), str) or (
                    part["type"] == "output_text"
                    and not isinstance(part.get("text"), str)
                ):
                    raise ModelProtocolError()
    return output


def stream_event(data: str) -> dict:
    try:
        return protocol_object(json.loads(data))
    except ValueError:
        raise ModelProtocolError() from None


def stream_event_type(event: dict) -> str:
    kind = event.get("type")
    if not isinstance(kind, str):
        raise ModelProtocolError()
    return kind


def completed_response(
    lines: Iterable[str], on_usage: Callable[[dict | None], None] | None = None
) -> list[dict]:
    for data in sse_data(lines):
        if data == "[DONE]":
            break
        event = stream_event(data)
        match stream_event_type(event):
            case "response.completed":
                terminal = protocol_object(event.get("response"))
                if on_usage is not None:
                    on_usage(terminal.get("usage"))
                return response_output(terminal)
            case "response.failed" | "response.incomplete" | "error":
                break
    raise ModelProtocolError()


def response_calls(output: list[dict]) -> list[Call]:
    return [
        (item["name"], item["arguments"])
        for item in output
        if item.get("type") == "function_call"
    ]


def response_text(output: list[dict], *, streamed_text: str = "") -> str:
    parts = [
        part
        for item in output
        if item.get("type") == "message"
        for part in item.get("content", [])
    ]
    if any(part.get("type") == "refusal" for part in parts):
        return ""
    return (
        "".join(part["text"] for part in parts if part.get("type") == "output_text")
        or streamed_text
    )


def chat_calls(message: dict) -> list[Call]:
    calls = []
    raw = message.get("tool_calls")
    for call in protocol_items([] if raw is None else raw):
        function = protocol_object(call.get("function"))
        name, arguments = function.get("name"), function.get("arguments")
        if not isinstance(name, str) or not isinstance(arguments, str):
            raise ModelProtocolError()
        calls.append((name, arguments))
    return calls


def chat_choice(payload: dict) -> dict:
    choices = protocol_items(payload.get("choices"))
    if not choices:
        raise ModelProtocolError()
    return choices[0]


def chat_message(choice: dict) -> dict:
    message = protocol_object(choice.get("message"))
    for field in ("content", "refusal"):
        value = message.get(field)
        if value is not None and not isinstance(value, str):
            raise ModelProtocolError()
    return message


def anthropic_output(payload: dict) -> tuple[list[Call], str]:
    calls = []
    texts = []
    for part in protocol_items(payload.get("content")):
        match part.get("type"):
            case "tool_use":
                name, arguments = part.get("name"), part.get("input")
                if not isinstance(name, str) or not isinstance(arguments, dict):
                    raise ModelProtocolError()
                calls.append((name, arguments))
            case "text":
                if not isinstance(part.get("text"), str):
                    raise ModelProtocolError()
                texts.append(part["text"])
            case kind if not isinstance(kind, str):
                raise ModelProtocolError()
    return calls, "".join(texts)


def call_decision(call: Call) -> Decision:
    name, arguments = call
    return Decision(
        name, json.loads(arguments) if isinstance(arguments, str) else arguments
    )


def single_decision(calls: list[Call]) -> Decision:
    try:
        [call] = calls
        return call_decision(call)
    except (TypeError, ValueError):
        raise ToolOutputError() from None


class Model:
    def __init__(
        self,
        config: AgentSettings,
        *,
        prompt_cache_scope: tuple[str, str] | None = None,
    ):
        self.config = config
        self._cache_endpoint = (config.model_provider, config.model_url.rstrip("/"))
        self._prompt_cache_key = (
            "rent-" + sha256(json.dumps(prompt_cache_scope).encode()).hexdigest()[:48]
            if prompt_cache_scope is not None and config.model_provider != "anthropic"
            else None
        )
        self._usage: Usage | None = None
        self._usage_lock = Lock()

    def record_usage(self, payload: dict | None) -> None:
        if not isinstance(payload, dict):
            return
        provider = self.config.model_provider
        if provider == "openai":
            input_tokens = payload.get("prompt_tokens")
            output_tokens = payload.get("completion_tokens")
            details = payload.get("prompt_tokens_details")
        else:
            input_tokens = payload.get("input_tokens")
            output_tokens = payload.get("output_tokens")
            details = payload.get("input_tokens_details")
        if type(input_tokens) is not int or type(output_tokens) is not int:
            return
        cache_write = None
        if provider == "anthropic":
            cache_read = _token_count(payload.get("cache_read_input_tokens"))
            cache_write = _token_count(payload.get("cache_creation_input_tokens"))
            input_tokens += (cache_read or 0) + (cache_write or 0)
            total_tokens = input_tokens + output_tokens
        else:
            cache_read = (
                _token_count(details.get("cached_tokens"))
                if isinstance(details, dict)
                else None
            )
            total_tokens = _token_count(payload.get("total_tokens"))
            if total_tokens is None:
                total_tokens = input_tokens + output_tokens
        usage = Usage(
            input_tokens,
            output_tokens,
            total_tokens,
            cache_read,
            cache_write,
            peak_input_tokens=input_tokens,
        )
        with self._usage_lock:
            self._usage = usage if self._usage is None else self._usage.plus(usage)

    def pop_usage(self) -> Usage | None:
        with self._usage_lock:
            usage, self._usage = self._usage, None
        return usage

    def image_part(self, attachment: TurnAttachment) -> dict:
        if self.config.model_provider == "anthropic":
            return {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": attachment.mime_type,
                    "data": attachment.data_base64,
                },
            }
        url = f"data:{attachment.mime_type};base64,{attachment.data_base64}"
        if self.config.model_provider == "responses":
            return {"type": "input_image", "image_url": url}
        return {"type": "image_url", "image_url": {"url": url}}

    def input_fields(
        self,
        messages: list[dict],
        options: dict,
        attachments: Sequence[TurnAttachment] = (),
    ) -> dict:
        wire_messages = [
            strip_internal_message_markers(message) for message in messages
        ]
        if attachments:
            index = _image_message_index(messages)
            text_type = (
                "input_text" if self.config.model_provider == "responses" else "text"
            )
            text = wire_messages[index]["content"]
            wire_messages[index] = {
                "role": "user",
                "content": [
                    {"type": text_type, "text": text},
                    *(self.image_part(attachment) for attachment in attachments),
                ],
            }
        if self.config.model_provider == "openai":
            return {"messages": wire_messages, **options}
        if self.config.model_provider == "anthropic":
            return _anthropic_prompt(messages, wire_messages) | options
        instructions = "\n".join(
            item["content"] for item in wire_messages if item["role"] == "system"
        )
        dialogue = [item for item in wire_messages if item["role"] != "system"]
        return {"instructions": instructions, "input": dialogue, **options}

    def estimate_tool_input(
        self,
        messages: list[dict],
        options: dict,
        attachments: Sequence[TurnAttachment] = (),
    ) -> int:
        return max(
            estimate_input(self.input_fields(attempt, options, attachments))
            for attempt in (messages, repair_messages(messages, attachments))
        )

    def check_budget(self, fields: dict) -> None:
        if (
            estimate_input(fields) + self.config.output_tokens
            > self.config.context_tokens
        ):
            raise ModelError("模型输入超出上下文预算，请缩短问题。")

    def request_fields(
        self,
        messages: list[dict],
        options: dict,
        attachments: Sequence[TurnAttachment],
    ) -> tuple[str, dict, dict]:
        fields = self.input_fields(messages, options, attachments)
        self.check_budget(fields)
        provider = self.config.model_provider
        key = self.config.model_key.get_secret_value() if self.config.model_key else ""
        if provider != "openai" and (not self.config.model_name or not key):
            raise ModelError("请配置模型名称和密钥。")
        if not self.config.model_name:
            raise ModelError("请先配置模型名称。")
        endpoint = self.config.model_url.rstrip("/")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        body = {"model": self.config.model_name, **fields}
        # Evidence-only prompts have no stable turn prefix, even on the same Model.
        if self._prompt_cache_key is not None and any(
            message.get(PROMPT_BOUNDARY_MARKER) == "static_prefix"
            for message in messages
        ):
            with _cache_endpoints_lock:
                if self._cache_endpoint not in _unsupported_cache_endpoints:
                    body["prompt_cache_key"] = self._prompt_cache_key
        if provider == "responses":
            return (
                endpoint + "/responses",
                headers,
                body
                | {
                    "max_output_tokens": self.config.output_tokens,
                    "store": False,
                },
            )
        if provider == "anthropic":
            endpoint += "/messages" if endpoint.endswith("/v1") else "/v1/messages"
            headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
        else:
            endpoint += "/chat/completions"
        return (
            endpoint,
            headers,
            body
            | {
                "temperature": 0,
                "max_tokens": self.config.output_tokens,
            },
        )

    def responses(
        self,
        messages: list[dict],
        options: dict,
        attachments: Sequence[TurnAttachment] = (),
        *,
        cancel_event: Event | None = None,
        stream_response: bool = True,
    ) -> list[dict]:
        if not stream_response:
            check_cancelled(cancel_event)
            payload = self.request_json(
                messages, options | {"stream": False}, attachments
            )
            check_cancelled(cancel_event)
            return response_output(payload)
        endpoint, headers, body = self.request_fields(messages, options, attachments)
        body["stream"] = True
        with httpx.Client(timeout=65, headers=headers) as client:
            for attempt in range(2):
                check_cancelled(cancel_event)
                try:
                    with ExitStack() as stream:
                        response = stream.enter_context(
                            client.stream("POST", endpoint, json=body)
                        )
                        check_cancelled(cancel_event)
                        if _remove_rejected_cache_key(
                            response.status_code, body, self._cache_endpoint
                        ):
                            stream.close()
                            response = stream.enter_context(
                                client.stream("POST", endpoint, json=body)
                            )
                            check_cancelled(cancel_event)
                        if response.status_code in STREAM_UNSUPPORTED_STATUS:
                            break
                        if not response.is_success:
                            if attempt or response.status_code not in RETRYABLE_STATUS:
                                raise ModelError(
                                    f"模型服务返回 HTTP {response.status_code}。"
                                )
                        elif response.headers.get("content-type", "").startswith(
                            "text/event-stream"
                        ):
                            return completed_response(
                                cancellable_lines(response, cancel_event),
                                self.record_usage,
                            )
                        else:
                            response.read()
                            return self.response_json_output(response)
                except TRANSIENT_TRANSPORT_ERRORS:
                    if attempt:
                        raise ModelError("模型服务请求失败。") from None
                except httpx.HTTPError:
                    raise ModelError("模型服务请求失败。") from None
                sleep(0.5)
            else:
                raise ModelError("模型服务请求失败。")
            check_cancelled(cancel_event)
            try:
                response = request_model(
                    client,
                    endpoint,
                    body | {"stream": False},
                    cache_endpoint=self._cache_endpoint,
                )
                check_cancelled(cancel_event)
                return self.response_json_output(response)
            except httpx.HTTPError:
                raise ModelError("模型服务请求失败。") from None

    def response_json_output(self, response: httpx.Response) -> list[dict]:
        payload = response_payload(response)
        self.record_usage(payload.get("usage"))
        return response_output(payload)

    def request_json(
        self,
        messages: list[dict],
        options: dict,
        attachments: Sequence[TurnAttachment],
    ) -> dict:
        endpoint, headers, body = self.request_fields(messages, options, attachments)
        timeout = 65 if self.config.model_provider == "anthropic" else 45
        try:
            with httpx.Client(timeout=timeout, headers=headers) as client:
                response = request_model(
                    client, endpoint, body, cache_endpoint=self._cache_endpoint
                )
        except httpx.HTTPError:
            raise ModelError("模型服务请求失败。") from None
        payload = response_payload(response)
        self.record_usage(payload.get("usage"))
        return payload

    def complete(
        self,
        messages: list[dict],
        *,
        attachments: Sequence[TurnAttachment] = (),
        **options,
    ) -> dict:
        return chat_message(
            chat_choice(self.request_json(messages, options, attachments))
        )

    def anthropic_tool(
        self,
        messages: list[dict],
        options: dict,
        attachments: Sequence[TurnAttachment] = (),
    ) -> Decision:
        calls, _ = anthropic_output(self.request_json(messages, options, attachments))
        return single_decision(calls)

    def choose(
        self,
        messages: list[dict],
        tools: dict[str, Tool],
        attachments: Sequence[TurnAttachment] = (),
    ) -> Decision | NativeReply:
        outcome = self.choose_many(messages, tools, attachments)
        return outcome if isinstance(outcome, NativeReply) else outcome[0]

    def choose_many(
        self,
        messages: list[dict],
        tools: dict[str, Tool],
        attachments: Sequence[TurnAttachment] = (),
        *,
        on_delta: Callable[[str], None] | None = None,
        on_reply_reset: Callable[[], None] | None = None,
        cancel_event: Event | None = None,
        final_reply_only: bool = False,
    ) -> list[Decision] | NativeReply:
        """Read the model's text or validate a batch of business tool calls."""
        check_cancelled(cancel_event)
        parallel = self._allows_parallel_tools(tools)
        options = self.tool_options(tools, parallel=parallel)
        published = ""

        def publish(chunk: str) -> None:
            nonlocal published
            chunk = chunk[: MAX_REPLY_LENGTH - len(published)]
            if chunk and on_delta is not None:
                on_delta(chunk)
                published += chunk

        def reset_reply() -> None:
            nonlocal published
            if published and on_reply_reset is not None:
                on_reply_reset()
            published = ""

        stream_failed = False

        def select(
            raw: list[Call] | str, *, retry: bool = False
        ) -> list[Decision] | NativeReply:
            if isinstance(raw, str):
                reply = without_image_data(raw, attachments).strip()[:MAX_REPLY_LENGTH]
                if reply:
                    return NativeReply(reply)
                raise ToolOutputError()
            if final_reply_only:
                # Preserve the tool branch so the runner refuses even malformed calls.
                return []
            if retry and len(raw) != 1:
                raise ToolOutputError()
            decisions = self.select_calls(raw, tools, parallel=parallel and not retry)
            if retry:
                decisions = [
                    decision._replace(source="model_retry") for decision in decisions
                ]
            return decisions

        def sync_output() -> list[Call] | str:
            return self.turn_output(
                messages,
                options,
                attachments,
                cancel_event,
                stream_responses=not stream_failed,
            )

        try:
            if on_delta is not None:
                output = StreamOutput(
                    ImageRedactingDeltas(publish, attachments)
                    if attachments
                    else publish
                )
                try:
                    raw = asyncio.run(
                        self.stream_calls(
                            messages, options, attachments, output, cancel_event
                        )
                    )
                except (ModelProtocolError, httpx.HTTPError):
                    check_cancelled(cancel_event)
                    if published:
                        raise InterruptedModelStream() from None
                    stream_failed = True
                    raw = sync_output()
            else:
                raw = sync_output()
            outcome = select(raw)
        except ToolOutputError:
            check_cancelled(cancel_event)
            reset_reply()
            messages[:] = repair_messages(messages, attachments)
            raw = sync_output()
            outcome = select(raw, retry=True)

        check_cancelled(cancel_event)
        if isinstance(outcome, NativeReply):
            if not outcome.text.startswith(published):
                reset_reply()
            publish(outcome.text[len(published) :])
        return outcome

    @staticmethod
    def select_calls(
        calls: list[Call], tools: dict[str, Tool], *, parallel: bool
    ) -> list[Decision]:
        valid = []
        for call in calls:
            try:
                decision = call_decision(call)._replace(source="model")
                tools[decision.name].arguments.model_validate(decision.arguments)
                valid.append(decision)
            except (KeyError, TypeError, ValueError):
                continue
        if not valid:
            raise ToolOutputError()
        if (
            parallel
            and len(valid) == len(calls)
            and any(
                decision.name not in CHAINABLE_READ_ONLY_TOOLS for decision in valid
            )
        ):
            # The turn runner persists this ordered plan and pauses before each write.
            return valid
        if (
            parallel
            and len(valid) == len(calls)
            and all(decision.name in CHAINABLE_READ_ONLY_TOOLS for decision in valid)
        ):
            return valid[:3]
        return valid[:1]

    async def stream_calls(
        self,
        messages: list[dict],
        options: dict,
        attachments: Sequence[TurnAttachment],
        output: StreamOutput,
        cancel_event: Event | None,
    ) -> list[Call] | str:
        request = self.request_fields(messages, options, attachments)
        if cancel_event is None:
            return await self.read_stream(*request, output)
        check_cancelled(cancel_event)

        async def wait_for_cancel() -> None:
            while not cancel_event.is_set():
                await asyncio.sleep(0.05)

        # Cancelling the HTTP coroutine also closes an idle stream blocked on I/O.
        upstream = asyncio.create_task(self.read_stream(*request, output, cancel_event))
        watcher = asyncio.create_task(wait_for_cancel())
        try:
            await asyncio.wait((upstream, watcher), return_when=asyncio.FIRST_COMPLETED)
            check_cancelled(cancel_event)
            return await upstream
        finally:
            for task in (watcher, upstream):
                if not task.done():
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
            if upstream.done() and not upstream.cancelled():
                upstream.exception()

    async def read_stream(
        self,
        endpoint: str,
        headers: dict,
        body: dict,
        output: StreamOutput,
        cancel_event: Event | None = None,
    ) -> list[Call] | str:
        provider = self.config.model_provider
        body = body | {"stream": True}
        if provider == "openai":
            body["stream_options"] = {"include_usage": True}
        decoder = SSEDecoder()
        async with (
            httpx.AsyncClient(timeout=65, headers=headers) as client,
            AsyncExitStack() as stream,
        ):
            response = await stream.enter_async_context(
                client.stream("POST", endpoint, json=body)
            )
            check_cancelled(cancel_event)
            if _remove_rejected_cache_key(
                response.status_code, body, self._cache_endpoint
            ):
                await stream.aclose()
                response = await stream.enter_async_context(
                    client.stream("POST", endpoint, json=body)
                )
                check_cancelled(cancel_event)
            response.raise_for_status()
            if not response.headers.get("content-type", "").startswith(
                "text/event-stream"
            ):
                raise ModelProtocolError()
            anthropic_stopped = False
            async for line in response.aiter_lines():
                check_cancelled(cancel_event)
                data = decoder.feed(line)
                if data is None:
                    continue
                if data == "[DONE]" and provider == "openai":
                    break
                event = stream_event(data)
                try:
                    if provider == "openai":
                        output.chat_event(event)
                    elif provider == "anthropic":
                        if stream_event_type(event) == "message_stop":
                            anthropic_stopped = True
                            break
                        output.anthropic_event(event)
                    elif (kind := stream_event_type(event)) == "response.completed":
                        terminal = protocol_object(event.get("response"))
                        self.record_usage(terminal.get("usage"))
                        result = response_output(terminal)
                        calls = response_calls(result)
                        if calls:
                            return calls
                        if output.tool_requested:
                            raise ModelProtocolError()
                        return response_text(result, streamed_text=output.text)
                    elif kind in (
                        "response.incomplete",
                        "response.failed",
                        "error",
                    ):
                        raise ModelProtocolError()
                    else:
                        output.responses_event(event)
                except (AttributeError, KeyError, TypeError, ValueError):
                    raise ModelProtocolError() from None
            if (
                provider == "responses"
                or not output.finished
                or (provider == "anthropic" and not anthropic_stopped)
            ):
                raise ModelProtocolError()
        self.record_usage(output.usage)
        if output.tool_requested:
            calls: list[Call] = [*output.tool_calls()]
            if not calls or any(not name for name, _ in calls):
                raise ModelProtocolError()
            return calls
        return "" if output.refused else output.text

    def _allows_parallel_tools(self, tools: dict[str, Tool]) -> bool:
        return self.config.mode == "model" and (
            tools.keys() == {"manage_viewing"}
            or len(tools.keys() & CHAINABLE_READ_ONLY_TOOLS) > 1
        )

    def turn_tool_options(self, tools: dict[str, Tool]) -> dict:
        return self.tool_options(tools, parallel=self._allows_parallel_tools(tools))

    def tool_options(self, tools: dict[str, Tool], *, parallel: bool = False) -> dict:
        if self.config.model_provider == "anthropic":
            options = anthropic_tool_options(
                [
                    {
                        "name": name,
                        "description": tool.description,
                        "input_schema": tool.arguments.model_json_schema(),
                    }
                    for name, tool in tools.items()
                ],
            )
            return options | {
                "tool_choice": {
                    "type": "auto",
                    "disable_parallel_tool_use": not parallel,
                }
            }
        if self.config.model_provider == "responses":
            return responses_tool_options(
                [
                    {
                        "type": "function",
                        "name": name,
                        "description": tool.description,
                        "parameters": tool.arguments.model_json_schema(),
                        "strict": False,
                    }
                    for name, tool in tools.items()
                ]
            ) | {"tool_choice": "auto", "parallel_tool_calls": parallel}
        return {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": tool.description,
                        "parameters": tool.arguments.model_json_schema(),
                    },
                }
                for name, tool in tools.items()
            ],
            "tool_choice": "auto",
            "parallel_tool_calls": parallel,
        }

    def turn_output(
        self,
        messages: list[dict],
        options: dict,
        attachments: Sequence[TurnAttachment],
        cancel_event: Event | None = None,
        *,
        stream_responses: bool = True,
    ) -> list[Call] | str:
        if self.config.model_provider == "anthropic":
            payload = self.request_json(messages, options, attachments)
            calls, text = anthropic_output(payload)
            reason = payload.get("stop_reason")
            if reason is not None and (
                not isinstance(reason, str) or reason in ("max_tokens", "pause_turn")
            ):
                raise ModelProtocolError()
            if reason == "tool_use" and not calls:
                raise ModelProtocolError()
            if calls:
                return calls
            return text if reason in (None, "end_turn", "stop_sequence") else ""
        if self.config.model_provider == "responses":
            output = self.responses(
                messages,
                options,
                attachments,
                cancel_event=cancel_event,
                stream_response=stream_responses,
            )
            return response_calls(output) or response_text(output)
        choice = chat_choice(self.request_json(messages, options, attachments))
        message = chat_message(choice)
        calls = chat_calls(message)
        reason = choice.get("finish_reason")
        if reason is not None and (not isinstance(reason, str) or reason == "length"):
            raise ModelProtocolError()
        if reason == "tool_calls" and not calls:
            raise ModelProtocolError()
        if (
            calls
            or reason in ("tool_calls", "function_call")
            or message.get("function_call") is not None
        ):
            return calls
        if message.get("refusal") or reason not in (None, "stop"):
            return ""
        return message.get("content") or ""

    def responses_function(
        self,
        messages: list[dict],
        options: dict,
        attachments: Sequence[TurnAttachment] = (),
    ) -> Decision:
        return single_decision(
            response_calls(self.responses(messages, options, attachments))
        )

    def answer(self, messages: list[dict]) -> dict:
        if self.config.model_provider == "anthropic":
            decision = self.anthropic_tool(
                messages,
                anthropic_tool_options(
                    [
                        {
                            "name": ANSWER_NAME,
                            "description": ANSWER_DESCRIPTION,
                            "input_schema": ANSWER_SCHEMA,
                        }
                    ]
                ),
            )
            return decision.arguments
        if self.config.model_provider == "responses":
            decision = self.responses_function(
                messages,
                responses_tool_options(
                    [
                        {
                            "type": "function",
                            "name": ANSWER_NAME,
                            "description": ANSWER_DESCRIPTION,
                            "parameters": ANSWER_SCHEMA,
                            "strict": False,
                        }
                    ]
                ),
            )
            if decision.name != ANSWER_NAME:
                raise ModelError("模型未返回可核查的知识库回答。")
            return decision.arguments
        response = self.complete(messages, response_format={"type": "json_object"})
        try:
            return json.loads(response["content"])
        except (KeyError, TypeError, ValueError):
            raise ModelError("模型未返回可核查的知识库回答。") from None
