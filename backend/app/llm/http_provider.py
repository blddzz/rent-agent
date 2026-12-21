"""Unified HTTP ModelProvider supporting OpenAI Chat, Responses, and Anthropic Messages."""

import json
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass, field
from threading import Event, Lock

import httpx

from app.llm import anthropic_messages, openai_chat, openai_responses
from app.llm.capabilities import ModelCapabilities
from app.llm.errors import (
    classify_http_error,
    is_cache_key_rejected_payload,
    parse_retry_after,
    redact_secrets,
)
from app.llm.sse import SSEDecoder
from app.llm.types import (
    ModelProtocolError,
    ModelRequest,
    ModelResponse,
    ModelStreamEvent,
    ProviderName,
    ResponseCompletedEvent,
    TextDeltaEvent,
    ThinkingDeltaEvent,
    ToolCallEvent,
)

TRANSIENT_TRANSPORT_ERRORS = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadError,
    httpx.ReadTimeout,
    httpx.RemoteProtocolError,
)
_unsupported_cache_endpoints: set[tuple[str, str]] = set()
_cache_endpoints_lock = Lock()


def reset_prompt_cache_downgrades() -> None:
    with _cache_endpoints_lock:
        _unsupported_cache_endpoints.clear()


def _is_cache_downgraded(cache_endpoint: tuple[str, str]) -> bool:
    with _cache_endpoints_lock:
        return cache_endpoint in _unsupported_cache_endpoints


def _mark_cache_downgraded(cache_endpoint: tuple[str, str]) -> None:
    with _cache_endpoints_lock:
        _unsupported_cache_endpoints.add(cache_endpoint)


@dataclass(frozen=True)
class ProviderConfig:
    provider: ProviderName
    base_url: str
    model: str
    api_key: str = field(repr=False)
    timeout_seconds: float = 65.0
    max_retries: int = 1
    retry_backoff_seconds: float = 0.2
    max_retry_delay_seconds: float = 2.0
    capabilities: ModelCapabilities = field(default_factory=ModelCapabilities)


def _cancelled_response() -> ModelResponse:
    return ModelResponse(
        content=(), stop_reason="cancelled", raw_stop_reason="cancelled"
    )


def _events_from_json_response(response: ModelResponse) -> Iterator[ModelStreamEvent]:
    for block in response.content:
        if block.type == "thinking" and block.text:
            yield ThinkingDeltaEvent(text=block.text)
        elif block.type == "text" and block.text:
            yield TextDeltaEvent(text=block.text)
        elif block.type == "tool_call":
            yield ToolCallEvent(call=block)
    yield ResponseCompletedEvent(response=response)


def _iter_sse_frames(
    response: httpx.Response, cancel_event: Event | None
) -> Iterator[tuple[str | None, str]]:
    decoder = SSEDecoder()
    for line in response.iter_lines():
        if cancel_event is not None and cancel_event.is_set():
            return
        frame = decoder.feed(line)
        if frame is not None:
            yield frame


class HttpModelProvider:
    """Thread-safe ModelProvider backed by httpx for three wire protocols."""

    def __init__(
        self,
        config: ProviderConfig,
        *,
        transport: httpx.BaseTransport | None = None,
        client_factory: Callable[..., httpx.Client] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.config = config
        self._transport = transport
        self._client_factory = client_factory
        self._sleep_fn = sleep_fn
        self._cache_endpoint = (config.provider, config.base_url.rstrip("/"))

    def _build_client(self, headers: dict[str, str]) -> httpx.Client:
        factory = (
            self._client_factory if self._client_factory is not None else httpx.Client
        )
        return factory(
            timeout=self.config.timeout_seconds,
            headers=headers,
            transport=self._transport,
        )

    def _build_request(
        self, request: ModelRequest, *, stream: bool
    ) -> tuple[str, dict[str, str], dict[str, object]]:
        cfg = self.config
        if not cfg.model.strip() or not cfg.api_key.strip() or not cfg.base_url.strip():
            raise ModelProtocolError(
                "model_not_configured",
                "模型配置不完整：缺少提供商地址、模型名称或密钥。",
                retryable=False,
                raw_reason="missing_credentials",
            )
        include_cache_key = (
            cfg.provider != "anthropic"
            and bool(request.cache_key and request.cache_key.strip())
            and not _is_cache_downgraded(self._cache_endpoint)
        )
        if cfg.provider == "openai":
            return (
                openai_chat.endpoint_url(cfg.base_url),
                openai_chat.auth_headers(cfg.api_key),
                openai_chat.build_body(
                    request,
                    model=cfg.model,
                    capabilities=cfg.capabilities,
                    stream=stream,
                    include_cache_key=include_cache_key,
                ),
            )
        if cfg.provider == "responses":
            return (
                openai_responses.endpoint_url(cfg.base_url),
                openai_responses.auth_headers(cfg.api_key),
                openai_responses.build_body(
                    request,
                    model=cfg.model,
                    capabilities=cfg.capabilities,
                    stream=stream,
                    include_cache_key=include_cache_key,
                ),
            )
        return (
            anthropic_messages.endpoint_url(cfg.base_url),
            anthropic_messages.auth_headers(cfg.api_key),
            anthropic_messages.build_body(
                request,
                model=cfg.model,
                capabilities=cfg.capabilities,
                stream=stream,
            ),
        )

    def _decode_json(self, payload: object, request: ModelRequest) -> ModelResponse:
        provider = self.config.provider
        if provider == "openai":
            return openai_chat.decode_json_response(
                payload, request, api_key=self.config.api_key
            )
        if provider == "responses":
            return openai_responses.decode_json_response(
                payload, request, api_key=self.config.api_key
            )
        return anthropic_messages.decode_json_response(
            payload, request, api_key=self.config.api_key
        )

    def _decode_stream(
        self,
        response: httpx.Response,
        request: ModelRequest,
        cancel_event: Event | None,
    ) -> Iterator[ModelStreamEvent]:
        frames = _iter_sse_frames(response, cancel_event)
        provider = self.config.provider
        if provider == "openai":
            return openai_chat.decode_sse_stream(
                frames, request, api_key=self.config.api_key
            )
        if provider == "responses":
            return openai_responses.decode_sse_stream(
                frames, request, api_key=self.config.api_key
            )
        return anthropic_messages.decode_sse_stream(
            frames, request, api_key=self.config.api_key
        )

    def _wait_retry(
        self,
        attempt: int,
        retry_after: str | None,
        cancel_event: Event | None,
    ) -> bool:
        default_delay = self.config.retry_backoff_seconds * (2**attempt)
        delay = parse_retry_after(
            retry_after,
            default_delay=default_delay,
            max_delay=self.config.max_retry_delay_seconds,
        )
        if self._sleep_fn is not None:
            if cancel_event is not None and cancel_event.is_set():
                return False
            self._sleep_fn(delay)
            return not (cancel_event is not None and cancel_event.is_set())
        if cancel_event is not None:
            return not cancel_event.wait(delay)
        time.sleep(delay)
        return True

    def _maybe_strip_rejected_cache_key(
        self, status: int, raw_body: str, body: dict[str, object]
    ) -> bool:
        if (
            self.config.provider == "anthropic"
            or "prompt_cache_key" not in body
            or status not in (400, 422)
        ):
            return False
        payload: object = None
        if raw_body:
            try:
                payload = json.loads(raw_body)
            except ValueError:
                payload = None
        if is_cache_key_rejected_payload(status, payload, raw_body):
            del body["prompt_cache_key"]
            _mark_cache_downgraded(self._cache_endpoint)
            return True
        return False

    def _parse_json_body(self, raw_bytes: bytes) -> object:
        try:
            return json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise ModelProtocolError(
                "protocol_error",
                "模型服务返回的响应不是有效 JSON。",
                retryable=False,
                raw_reason="invalid_json_response",
            ) from None

    def generate(self, request: ModelRequest) -> ModelResponse:
        endpoint, headers, body = self._build_request(request, stream=False)
        max_attempts = max(1, self.config.max_retries + 1)
        cache_retried = False
        with self._build_client(headers) as client:
            attempt = 0
            while attempt < max_attempts:
                try:
                    response = client.post(endpoint, json=body)
                except TRANSIENT_TRANSPORT_ERRORS as error:
                    safe = redact_secrets(str(error), api_key=self.config.api_key)
                    if attempt + 1 < max_attempts:
                        self._wait_retry(attempt, None, None)
                        attempt += 1
                        continue
                    raise ModelProtocolError(
                        "transport_error",
                        f"模型服务连接失败：{safe}",
                        retryable=True,
                        raw_reason=safe or type(error).__name__,
                    ) from None
                except httpx.HTTPError as error:
                    safe = redact_secrets(str(error), api_key=self.config.api_key)
                    raise ModelProtocolError(
                        "transport_error",
                        f"模型服务请求异常：{safe}",
                        retryable=False,
                        raw_reason=safe or type(error).__name__,
                    ) from None

                if response.is_success:
                    return self._decode_json(
                        self._parse_json_body(response.content), request
                    )

                raw_text = response.text
                if not cache_retried and self._maybe_strip_rejected_cache_key(
                    response.status_code, raw_text, body
                ):
                    cache_retried = True
                    continue

                err = classify_http_error(
                    response.status_code, raw_text, api_key=self.config.api_key
                )
                if err.retryable and attempt + 1 < max_attempts:
                    self._wait_retry(attempt, response.headers.get("retry-after"), None)
                    attempt += 1
                    continue
                raise err

        raise ModelProtocolError(
            "upstream_http_error",
            "模型服务请求失败。",
            retryable=False,
            raw_reason="retry_exhausted",
        )

    def stream(
        self, request: ModelRequest, *, cancel_event: Event | None = None
    ) -> Iterator[ModelStreamEvent]:
        if cancel_event is not None and cancel_event.is_set():
            yield ResponseCompletedEvent(response=_cancelled_response())
            return

        endpoint, headers, body = self._build_request(request, stream=True)
        max_attempts = max(1, self.config.max_retries + 1)
        cache_retried = False
        emitted_any = False

        with self._build_client(headers) as client:
            attempt = 0
            while attempt < max_attempts:
                if cancel_event is not None and cancel_event.is_set():
                    yield ResponseCompletedEvent(response=_cancelled_response())
                    return
                try:
                    with ExitStack() as stack:
                        response = stack.enter_context(
                            client.stream("POST", endpoint, json=body)
                        )
                        if not response.is_success:
                            raw_bytes = response.read()
                            raw_text = raw_bytes.decode("utf-8", errors="replace")
                            if (
                                not cache_retried
                                and self._maybe_strip_rejected_cache_key(
                                    response.status_code, raw_text, body
                                )
                            ):
                                cache_retried = True
                                continue
                            err = classify_http_error(
                                response.status_code,
                                raw_text,
                                api_key=self.config.api_key,
                            )
                            if err.retryable and attempt + 1 < max_attempts:
                                if not self._wait_retry(
                                    attempt,
                                    response.headers.get("retry-after"),
                                    cancel_event,
                                ):
                                    yield ResponseCompletedEvent(
                                        response=_cancelled_response()
                                    )
                                    return
                                attempt += 1
                                continue
                            raise err

                        content_type = response.headers.get("content-type", "").lower()
                        if content_type.startswith("text/event-stream"):
                            for event in self._decode_stream(
                                response, request, cancel_event
                            ):
                                if cancel_event is not None and cancel_event.is_set():
                                    yield ResponseCompletedEvent(
                                        response=_cancelled_response()
                                    )
                                    return
                                if not isinstance(event, ResponseCompletedEvent):
                                    emitted_any = True
                                yield event
                            if cancel_event is not None and cancel_event.is_set():
                                yield ResponseCompletedEvent(
                                    response=_cancelled_response()
                                )
                            return

                        if "json" in content_type:
                            decoded = self._decode_json(
                                self._parse_json_body(response.read()), request
                            )
                            yield from _events_from_json_response(decoded)
                            return

                        raise ModelProtocolError(
                            "protocol_error",
                            f"模型流式响应返回了不支持的内容类型：{content_type or 'unknown'}",
                            retryable=False,
                            raw_reason=content_type or "unknown_content_type",
                        )
                except TRANSIENT_TRANSPORT_ERRORS as error:
                    safe = redact_secrets(str(error), api_key=self.config.api_key)
                    if emitted_any:
                        # Never retry after deltas were already delivered to caller.
                        raise ModelProtocolError(
                            "stream_interrupted",
                            f"模型流式输出中断：{safe}",
                            retryable=True,
                            raw_reason=safe or type(error).__name__,
                        ) from None
                    if attempt + 1 < max_attempts:
                        if not self._wait_retry(attempt, None, cancel_event):
                            yield ResponseCompletedEvent(response=_cancelled_response())
                            return
                        attempt += 1
                        continue
                    raise ModelProtocolError(
                        "transport_error",
                        f"模型服务连接失败：{safe}",
                        retryable=True,
                        raw_reason=safe or type(error).__name__,
                    ) from None
                except httpx.HTTPError as error:
                    safe = redact_secrets(str(error), api_key=self.config.api_key)
                    raise ModelProtocolError(
                        "stream_interrupted" if emitted_any else "transport_error",
                        f"模型流式请求失败：{safe}",
                        retryable=False,
                        raw_reason=safe or type(error).__name__,
                    ) from None
                except ModelProtocolError as error:
                    if cancel_event is not None and cancel_event.is_set():
                        yield ResponseCompletedEvent(response=_cancelled_response())
                        return
                    if (
                        not emitted_any
                        and error.retryable
                        and error.code in ("rate_limited", "upstream_error")
                        and attempt + 1 < max_attempts
                    ):
                        if not self._wait_retry(attempt, None, cancel_event):
                            yield ResponseCompletedEvent(response=_cancelled_response())
                            return
                        attempt += 1
                        continue
                    raise


def build_model_provider(
    config: ProviderConfig,
    *,
    transport: httpx.BaseTransport | None = None,
    client_factory: Callable[..., httpx.Client] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> HttpModelProvider:
    return HttpModelProvider(
        config,
        transport=transport,
        client_factory=client_factory,
        sleep_fn=sleep_fn,
    )
