"""Local-only JSONL trace recorder for V2 model calls and HTTPX transport attempts."""

from __future__ import annotations

import json
import logging
import re
import secrets
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import count
from pathlib import Path
from threading import Event, Lock
from time import perf_counter
from typing import Any

import httpx
from pydantic import BaseModel

from app.llm import types as _t
from app.llm.errors import sanitize_base_url

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]
LOCAL_TRACE_ROOT: Path | None = None


@dataclass
class _LogicalRequestState:
    recorder_id: int
    logical_request_id: str
    attempt_count: int = 0


_LOGICAL_REQUEST_CTX: ContextVar[_LogicalRequestState | None] = ContextVar(
    "llm_local_trace_request", default=None
)

_SENSITIVE_KEYS = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "x-auth-token",
        "auth_token",
        "cookie",
        "set-cookie",
        "encrypted_content",
        "thinking",
        "reasoning_content",
        "api_key",
        "apikey",
        "key",
        "token",
        "access_token",
        "refresh_token",
        "secret",
        "password",
        "passwd",
        "sig",
        "signature",
        "auth",
    }
)

_TOKEN_RE = re.compile(
    r"""(?i)\b(?:Bearer|Basic)\s+(?:"[A-Za-z0-9._~\-+=/:]+"|'[A-Za-z0-9._~\-+=/:]+'|[A-Za-z0-9._~\-+=/:]+)|"""
    r"\b(?:sk-[A-Za-z0-9._\-]{6,}|AIza[A-Za-z0-9._\-]{10,}|"
    r"gh[pousr]_[A-Za-z0-9]{10,}|github_pat_[A-Za-z0-9_]{10,}|AKIA[A-Za-z0-9]{12,})"
)
_COOKIE_PART = (
    r"""(?:[^\s,;="'}]+=(?:"[^"\r\n]*"|'[^'\r\n]*'|[^\s,;"'}]*)|[^\s,;"'}]+)"""
)
_COOKIE_RE = re.compile(
    rf"""(?i)['"`]?\b((?:set-)?cookie)['"`]?\s*([:=])\s*"""
    rf"""(?:"[^"\r\n]*"|'[^'\r\n]*'|`[^`\r\n]*`|"""
    rf"""{_COOKIE_PART}(?:\s*;\s*(?:expires=[^;\r\n"'}}]+|{_COOKIE_PART})|"""
    rf"""\s*,\s*[^\s,;=:"'{{}}]+=(?:"[^"\r\n]*"|'[^'\r\n]*'|[^\s,;"'{{}}]*))*)"""
)
_KV_RE = re.compile(
    r"(?i)['\"`]?\b(x-api-key|x-auth-token|(?:proxy-)?authorization|"
    r"api[_-]?key|apikey|passw(?:or)?d|secret|(?:access_|refresh_|auth_)?token|"
    r"(?:j|php)?sess(?:ion)?id|csrftoken)['\"`]?\s*([:=])\s*['\"`]?[^\s,;\"'\}]+",
)
_URL_RE = re.compile(r"(?i)https?://[^\s\"'<>\\]+")
_THINK_RE = re.compile(
    r"(?is)<\s*(think|thinking|thought|reasoning)\b[^>]*>.*?(?:<\s*/\s*\1\s*>|$)|"
    r"\[\s*(think|thinking|thought|reasoning)\s*\].*?(?:\[\s*/\s*\2\s*\]|$)|"
    r"</?\s*(?:think|thinking|thought|reasoning)\b[^>]*>|"
    r"\[/?\s*(?:think|thinking|thought|reasoning)\s*\]"
)
_DATA_IMG_RE = re.compile(r"(?i)data:(image/[A-Za-z0-9.+-]+);base64,[A-Za-z0-9+/=]+")
_REDACTION_MARKER_PATTERN = r"\[(?:REDACTED(?:_URL|_REASONING)?|IMAGE_DATA_OMITTED)\]"


def _normalize_extra_secrets(extra_secrets: Sequence[str | None]) -> tuple[str, ...]:
    return tuple(
        sorted(
            {item.strip() for item in extra_secrets if item and item.strip()},
            key=len,
            reverse=True,
        )
    )


def _elapsed_ms(start_time: float) -> int:
    return max(0, round((perf_counter() - start_time) * 1000))


def _has_symlink_or_junction(path: Path) -> bool:
    try:
        return any(
            candidate.is_symlink() or candidate.is_junction()
            for candidate in (path, *path.parents)
        )
    except OSError:
        return True


def _scrub_text(text: str, extra_secrets: tuple[str, ...]) -> str:
    if not text:
        return text
    sanitized = _THINK_RE.sub("[REDACTED_REASONING]", text)
    sanitized = _DATA_IMG_RE.sub(r"data:\1;base64,[IMAGE_DATA_OMITTED]", sanitized)
    sanitized = _URL_RE.sub(
        lambda match: sanitize_base_url(match.group(0)) or "[REDACTED_URL]",
        sanitized,
    )
    sanitized = _TOKEN_RE.sub("[REDACTED]", sanitized)
    sanitized = _COOKIE_RE.sub(r"\1\2[REDACTED]", sanitized)
    sanitized = _KV_RE.sub(r"\1\2[REDACTED]", sanitized)
    active_secrets = _normalize_extra_secrets(extra_secrets)
    if not active_secrets:
        return sanitized
    secret_pattern = re.compile(
        f"({_REDACTION_MARKER_PATTERN})|"
        + "|".join(re.escape(secret) for secret in active_secrets)
    )
    return secret_pattern.sub(
        lambda match: match.group(1) if match.group(1) is not None else "[REDACTED]",
        sanitized,
    )


def _scrub_exception(error: BaseException) -> dict[str, Any]:
    protocol_error = error if isinstance(error, _t.ModelProtocolError) else None
    return {
        "error_type": type(error).__name__,
        "error_code": protocol_error.code if protocol_error is not None else None,
        "http_status": protocol_error.status if protocol_error is not None else None,
        "retryable": protocol_error.retryable if protocol_error is not None else None,
    }


def _scrub_mapping(
    mapping: Mapping[Any, Any],
    extra_secrets: tuple[str, ...],
) -> dict[str, Any]:
    block_type = mapping.get("type")
    if block_type in ("thinking", "reasoning"):
        return {"type": block_type, "omitted": True}
    sanitized: dict[str, Any] = {}
    for raw_key, raw_value in mapping.items():
        key_str = str(raw_key)
        if key_str.lower() in _SENSITIVE_KEYS:
            sanitized[key_str] = "[REDACTED]"
        elif raw_value and (key_str, block_type) in {
            ("data", "base64"),
            ("data_base64", "image"),
        }:
            sanitized[key_str] = "[IMAGE_DATA_OMITTED]"
        else:
            sanitized[_scrub_text(key_str, extra_secrets)] = _scrub_value(
                raw_value, extra_secrets
            )
    return sanitized


def _scrub_value(value: Any, extra_secrets: tuple[str, ...]) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, BaseModel):
        return _scrub_value(value.model_dump(mode="json"), extra_secrets)
    if isinstance(value, BaseException):
        return _scrub_exception(value)
    if isinstance(value, str):
        if value.lstrip()[:1] in "{[":
            with suppress(ValueError):
                parsed = json.loads(value)
                if isinstance(parsed, (dict, list)):
                    return json.dumps(
                        _scrub_value(parsed, extra_secrets),
                        ensure_ascii=False,
                    )
        return _scrub_text(value, extra_secrets)
    if isinstance(value, Mapping):
        return _scrub_mapping(value, extra_secrets)
    if isinstance(value, (list, tuple)):
        return [_scrub_value(item, extra_secrets) for item in value]
    return _scrub_text(str(value), extra_secrets)


class LocalTraceRecorder:
    """Thread-safe immediate JSONL writer supporting deferred post-verification activation."""

    def __init__(self) -> None:
        self.path: Path | None = None
        self.run_id = ""
        self._secrets: tuple[str, ...] = ()
        self._lock = Lock()
        self._seq = 0
        self._request_ids = count(1)
        self._closed = False

    def activate(
        self,
        run_id: str = "run-",
        trace_root: Path | None = None,
        protected_paths: Sequence[Path] = (),
        extra_secrets: Sequence[str | None] = (),
    ) -> bool:
        target_root = (
            trace_root or LOCAL_TRACE_ROOT or (_REPO_ROOT / ".scratch/v2-local-trace")
        )
        forbidden_roots = (
            *(_REPO_ROOT / folder for folder in (".local", "backend", "frontend")),
            *protected_paths,
        )
        try:
            resolved_target = target_root.resolve()
            if _has_symlink_or_junction(target_root):
                raise ValueError("trace root contains symlink or junction")
            for protected in forbidden_roots:
                if _has_symlink_or_junction(protected):
                    raise ValueError("protected path contains symlink or junction")
                resolved_protected = protected.resolve()
                if (
                    resolved_target == resolved_protected
                    or resolved_target.is_relative_to(resolved_protected)
                    or resolved_protected.is_relative_to(resolved_target)
                ):
                    raise ValueError("trace root overlaps protected path")
        except (OSError, ValueError):
            logger.warning("Local trace disabled: invalid or overlapping trace path")
            return False

        raw_run_id = (
            f"{run_id}{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{secrets.token_hex(4)}"
            if run_id.endswith("-")
            else run_id
        )
        safe_run_id = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_run_id).strip("_") or "run"
        normalized_secrets = _normalize_extra_secrets(extra_secrets)
        if any(len(secret) < 2 for secret in normalized_secrets):
            logger.warning(
                "Local trace disabled: single-character secret cannot be safely redacted without corrupting trace fields"
            )
            return False
        with self._lock:
            self.run_id = safe_run_id
            self.path = resolved_target / f"{safe_run_id}.jsonl"
            self._secrets = normalized_secrets
        return True

    def write_event(
        self,
        event: str,
        payload: Mapping[str, Any] | None = None,
        **extra: Any,
    ) -> None:
        try:
            with self._lock:
                if (
                    self.path is None
                    or self._closed
                    or _has_symlink_or_junction(self.path)
                ):
                    return
                self._seq += 1
                raw_record = {**payload, **extra} if payload else dict(extra)
                scrubbed = _scrub_value(raw_record, self._secrets)
                scrubbed.update(
                    schema_version="v2_local_trace_1",
                    seq=self._seq,
                    ts=datetime.now(UTC).isoformat(),
                    run_id=self.run_id,
                    event=event,
                )
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(scrubbed, ensure_ascii=False) + "\n")
        except Exception as exc:
            logger.warning("Local trace write failed (%s)", type(exc).__name__)

    def close(self) -> None:
        with self._lock:
            self._closed = True


def build_local_trace_recorder(
    run_id: str = "run-",
    **kwargs: Any,
) -> LocalTraceRecorder | None:
    recorder = LocalTraceRecorder()
    return recorder if recorder.activate(run_id, **kwargs) else None


class _TracingSyncStream(httpx.SyncByteStream):
    def __init__(
        self,
        inner: Any,
        on_error: Callable[[Exception], None],
    ) -> None:
        self._inner = inner
        self._on_error = on_error

    def __iter__(self) -> Iterator[bytes]:
        try:
            yield from self._inner
        except Exception as exc:
            self._on_error(exc)
            raise

    def close(self) -> None:
        self._inner.close()


def _observe_http_attempt(
    recorder: LocalTraceRecorder,
    request: httpx.Request,
    sender: Callable[[httpx.Request], httpx.Response],
) -> httpx.Response:
    if recorder.path is None:
        return sender(request)

    request_ctx = _LOGICAL_REQUEST_CTX.get()
    logical_request_id: str | None = None
    attempt_seq: int | None = None
    if request_ctx is not None and request_ctx.recorder_id == id(recorder):
        request_ctx.attempt_count += 1
        logical_request_id = request_ctx.logical_request_id
        attempt_seq = request_ctx.attempt_count

    attempt_record: dict[str, Any] = {
        "logical_request_id": logical_request_id,
        "attempt_seq": attempt_seq,
        "stage": "unknown",
        "failed_stage": None,
        "method": request.method,
        "url": sanitize_base_url(str(request.url)),
    }
    previous_trace = request.extensions.get("trace")

    def _on_trace(event_name: str, info: dict[str, Any]) -> None:
        attempt_record["stage"] = event_name
        if event_name.endswith(".failed"):
            attempt_record["failed_stage"] = event_name
        if callable(previous_trace):
            previous_trace(event_name, info)

    request.extensions = {**request.extensions, "trace": _on_trace}
    start_time = perf_counter()
    response: httpx.Response | None = None
    error_type: str | None = None
    try:
        response = sender(request)
    except Exception as exc:
        error_type = type(exc).__name__
        raise
    finally:
        request_body: Any = None
        with suppress(httpx.RequestNotRead):
            if request.content:
                decoded = request.content.decode("utf-8", "replace")
                request_body = decoded
                with suppress(ValueError):
                    request_body = json.loads(decoded)
        attempt_record["status_code"] = (
            response.status_code if response is not None else None
        )
        recorder.write_event(
            "http_attempt",
            attempt_record,
            duration_ms=_elapsed_ms(start_time),
            body=request_body,
            error_type=error_type,
        )

    if isinstance(response.stream, httpx.SyncByteStream):
        response.stream = _TracingSyncStream(
            response.stream,
            lambda exc: recorder.write_event(
                "http_stream_error",
                attempt_record,
                error_type=type(exc).__name__,
                duration_ms=_elapsed_ms(start_time),
            ),
        )
    return response


def _wrap_client_send(
    client: httpx.Client,
    recorder: LocalTraceRecorder,
) -> httpx.Client:
    original_send = client.send

    def _traced_send(
        request: httpx.Request,
        *,
        stream: bool = False,
        auth: Any = httpx.USE_CLIENT_DEFAULT,
        follow_redirects: Any = httpx.USE_CLIENT_DEFAULT,
    ) -> httpx.Response:
        return _observe_http_attempt(
            recorder,
            request,
            lambda req: original_send(
                req,
                stream=stream,
                auth=auth,
                follow_redirects=follow_redirects,
            ),
        )

    client.send = _traced_send  # type: ignore[method-assign]
    return client


def build_tracing_client_factory(
    recorder: LocalTraceRecorder,
) -> Callable[..., httpx.Client]:
    """Return a default httpx.Client factory preserving env proxies while tracing send()."""

    def _factory(**kwargs: Any) -> httpx.Client:
        return _wrap_client_send(httpx.Client(**kwargs), recorder)

    return _factory


class TracingTransport(httpx.BaseTransport):
    """HTTPX transport decorator recording each actually-sent HTTP attempt."""

    def __init__(
        self,
        inner: httpx.BaseTransport | None,
        recorder: LocalTraceRecorder,
    ) -> None:
        self._inner = inner if inner is not None else httpx.HTTPTransport()
        self._recorder = recorder

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return _observe_http_attempt(
            self._recorder,
            request,
            self._inner.handle_request,
        )

    def close(self) -> None:
        self._inner.close()


class TracingModelProvider:
    """ModelProvider wrapper recording request start, stream progress, and outcome."""

    def __init__(
        self,
        inner: _t.ModelProvider,
        recorder: LocalTraceRecorder,
    ) -> None:
        self._inner = inner
        self._recorder = recorder

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def close(self) -> None:
        self._recorder.close()
        inner_close = getattr(self._inner, "close", None)
        if callable(inner_close):
            inner_close()
            return
        transport = getattr(self._inner, "_transport", None)
        transport_close = getattr(transport, "close", None)
        if callable(transport_close):
            transport_close()

    @contextmanager
    def _track_call(
        self,
        method: str,
        request: _t.ModelRequest,
    ) -> Generator[tuple[dict[str, Any], str] | None]:
        if self._recorder.path is None:
            yield None
            return

        logical_request_id = f"mreq_{next(self._recorder._request_ids)}"
        ctx_token = _LOGICAL_REQUEST_CTX.set(
            _LogicalRequestState(
                recorder_id=id(self._recorder),
                logical_request_id=logical_request_id,
            )
        )
        provider_config = getattr(self._inner, "config", None)
        start_time = perf_counter()
        call_event: dict[str, Any] = {
            "logical_request_id": logical_request_id,
            "method": method,
            "provider": getattr(provider_config, "provider", None),
            "model": getattr(provider_config, "model", None),
            "request": request,
        }
        self._recorder.write_event("model_call_started", call_event)
        call_event.update(response=None, completed=False, error=None)
        try:
            yield call_event, logical_request_id
        except BaseException as exc:
            call_event["error"] = exc
            raise
        finally:
            with suppress(ValueError):
                _LOGICAL_REQUEST_CTX.reset(ctx_token)
            self._recorder.write_event(
                "model_call",
                call_event,
                duration_ms=_elapsed_ms(start_time),
            )

    def generate(self, request: _t.ModelRequest) -> _t.ModelResponse:
        with self._track_call("generate", request) as call_ctx:
            response = self._inner.generate(request)
            if call_ctx is not None:
                call_state, _ = call_ctx
                call_state["response"] = response
                call_state["completed"] = True
            return response

    def stream(
        self,
        request: _t.ModelRequest,
        *,
        cancel_event: Event | None = None,
    ) -> Iterator[_t.ModelStreamEvent]:
        with self._track_call("stream", request) as call_ctx:
            if call_ctx is None:
                yield from self._inner.stream(request, cancel_event=cancel_event)
                return

            call_state, logical_request_id = call_ctx
            text_chunks: list[str] = []
            tool_calls: list[Any] = []
            text_chars = 0
            try:
                for stream_event in self._inner.stream(
                    request, cancel_event=cancel_event
                ):
                    should_emit_progress = True
                    if isinstance(stream_event, _t.ResponseCompletedEvent):
                        call_state["response"] = stream_event.response
                        call_state["completed"] = True
                        should_emit_progress = False
                    elif (
                        isinstance(stream_event, _t.TextDeltaEvent)
                        and stream_event.text
                    ):
                        text_chars += len(stream_event.text)
                        text_chunks.append(stream_event.text)
                    elif isinstance(stream_event, _t.ToolCallEvent):
                        tool_calls.append(stream_event.call)
                    elif not isinstance(stream_event, _t.ThinkingDeltaEvent):
                        should_emit_progress = False

                    if should_emit_progress:
                        self._recorder.write_event(
                            "model_stream_progress",
                            logical_request_id=logical_request_id,
                            event_kind=stream_event.type,
                            delta_count=len(text_chunks),
                            text_chars=text_chars,
                            tool_call_count=len(tool_calls),
                        )
                    yield stream_event
            finally:
                call_state["stream"] = {
                    "delta_count": len(text_chunks),
                    "emitted_any_delta": bool(text_chunks),
                    "partial_text": "".join(text_chunks) if text_chunks else None,
                    "stream_tool_calls": tool_calls,
                }
