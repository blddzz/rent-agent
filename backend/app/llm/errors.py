"""Structured error classification and secret redaction for LLM HTTP protocols."""

import json
import re
from collections.abc import Mapping
from urllib.parse import urlsplit, urlunsplit

from app.llm.types import ModelProtocolError

_CONTEXT_WINDOW_CODES = frozenset(
    {
        "context_length_exceeded",
        "context_window_exceeded",
        "model_context_window_exceeded",
        "prompt_too_long",
        "input_too_long",
        "max_context_length",
    }
)
_CONTEXT_WINDOW_PATTERNS = (
    "context_length_exceeded",
    "context_window_exceeded",
    "maximum context length",
    "prompt is too long",
    "input is too long",
    "exceeds the model's maximum context",
    "exceeds the context window",
    "reduce the length of the messages",
)
_CACHE_KEY_PARAM = "prompt_cache_key"
_CACHE_KEY_REJECT_CODES = frozenset(
    {
        "unknown_parameter",
        "unrecognized_parameter",
        "unrecognized_request_argument",
        "unsupported_parameter",
        "unsupported_field",
        "unknown_field",
        "extra_forbidden",
    }
)
_CACHE_KEY_PARAM_REJECT_PATTERNS = (
    "unknown parameter",
    "unrecognized parameter",
    "unrecognized request argument",
    "unsupported parameter",
    "unsupported field",
    "unsupported argument",
    "unsupported property",
    "unknown field",
    "unknown argument",
    "unknown property",
    "extra_forbidden",
    "extra fields not permitted",
    "extra inputs are not permitted",
    "additional properties are not allowed",
    "unexpected keyword argument",
    "unexpected parameter",
    "unexpected field",
    "unexpected property",
    "not supported",
    "does not support",
    "not allowed",
    "not permitted",
    "not recognized",
)
_CACHE_KEY_REF = r"(?<![a-z0-9_])(?:body\.)?prompt_cache_key(?![a-z0-9_])"
_CACHE_KEY_REJECT_RE = re.compile(
    rf"(?:"
    rf"(?:unknown|unrecognized|unsupported|unexpected)\s+"
    rf"(?:request\s+)?(?:parameter|param|field|argument|property|keyword\s+argument)"
    rf"(?:\s+supplied)?\s*[:=\-]?\s*['\"`]?{_CACHE_KEY_REF}['\"`]?"
    rf"|extra[_ ](?:forbidden|fields?\s+not\s+permitted|inputs?\s+are\s+not\s+permitted)"
    rf"(?:\s*[:=\-]|\s+for|\s*\()\s*['\"`]?{_CACHE_KEY_REF}['\"`]?"
    rf"|additional\s+properties\s+are\s+not\s+allowed\s*\(\s*['\"`]?{_CACHE_KEY_REF}['\"`]?\s+was\s+unexpected\s*\)"
    rf"|does\s+not\s+support\s+(?:the\s+)?(?:(?:parameter|param|field|argument)\s+)?['\"`]?{_CACHE_KEY_REF}['\"`]?"
    rf"|['\"`]?{_CACHE_KEY_REF}['\"`]?\s+(?:(?:parameter|param|field|argument)\s+)?"
    rf"(?:is\s+(?:not\s+supported|unsupported|unknown|unrecognized|not\s+recognized|not\s+allowed|not\s+permitted|forbidden|an?\s+(?:unknown|unrecognized|unsupported|unexpected)\s+(?:parameter|param|field|argument))|was\s+unexpected|not\s+allowed|not\s+permitted|not\s+supported|not\s+recognized)"
    rf")"
)
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-+=/:]+")
_SK_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9._\-]{6,}")
_API_KEY_HEADER_RE = re.compile(
    r"(?i)(x-api-key|api[_-]?key|authorization)\s*([:=])\s*[^\s,;\"'}]+"
)
_MAX_REASON_LENGTH = 280


def redact_secrets(text: str, *, api_key: str = "") -> str:
    cleaned = text
    if api_key:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    cleaned = _BEARER_RE.sub("Bearer [REDACTED]", cleaned)
    cleaned = _SK_KEY_RE.sub("[REDACTED]", cleaned)
    cleaned = _API_KEY_HEADER_RE.sub(r"\1\2[REDACTED]", cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > _MAX_REASON_LENGTH:
        return cleaned[: _MAX_REASON_LENGTH - 3] + "..."
    return cleaned


def sanitize_base_url(raw_url: str) -> str:
    stripped = raw_url.strip()
    if not stripped:
        return ""
    try:
        parsed = urlsplit(stripped)
        port = parsed.port
    except ValueError:
        return ""
    if not parsed.scheme or not parsed.netloc:
        return ""
    host = parsed.hostname or ""
    if not host:
        return ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{port}" if port is not None else host
    try:
        return urlunsplit((parsed.scheme, netloc, parsed.path.rstrip("/"), "", ""))
    except ValueError:
        return ""


def extract_error_details(payload: object) -> tuple[str, str]:
    """Return (error_code_or_type, message) from JSON error objects."""
    if not isinstance(payload, Mapping):
        return "", str(payload) if payload is not None else ""
    err = payload.get("error")
    source: Mapping[str, object] = err if isinstance(err, Mapping) else payload
    raw_code = source.get("code") or source.get("type") or ""
    raw_msg = source.get("message") or ""
    if not isinstance(raw_msg, str):
        try:
            raw_msg = json.dumps(raw_msg, ensure_ascii=False)
        except (TypeError, ValueError):
            raw_msg = str(raw_msg)
    return str(raw_code).strip(), raw_msg.strip()


def is_context_window_exceeded(code: str, message: str) -> bool:
    code_l = code.lower()
    msg_l = message.lower()
    if code_l in _CONTEXT_WINDOW_CODES:
        return True
    if any(pattern in msg_l for pattern in _CONTEXT_WINDOW_PATTERNS):
        return True
    if "context window" in msg_l and any(
        word in msg_l for word in ("exceed", "too large", "too long", "limit")
    ):
        return True
    return "token limit" in msg_l and any(
        word in msg_l for word in ("input", "prompt", "context", "exceed")
    )


def _is_cache_key_param(param: str) -> bool:
    return param.strip().lower() in (_CACHE_KEY_PARAM, f"body.{_CACHE_KEY_PARAM}")


def _extract_pydantic_loc_param(loc: object) -> str:
    if isinstance(loc, list):
        parts = [str(item).strip() for item in loc if str(item).strip()]
        if parts and parts[0].lower() == "body":
            parts = parts[1:]
        return ".".join(parts)
    if isinstance(loc, str):
        return loc.strip()
    return ""


def is_cache_key_rejected(
    status: int, code: str, message: str, *, param: str = ""
) -> bool:
    if status not in (400, 422):
        return False
    if is_context_window_exceeded(code, message):
        return False
    code_l = code.strip().lower()
    msg_l = message.lower()
    param_l = param.strip().lower()
    if param_l:
        if not _is_cache_key_param(param_l):
            return False
        if code_l in _CACHE_KEY_REJECT_CODES:
            return True
        return any(pattern in msg_l for pattern in _CACHE_KEY_PARAM_REJECT_PATTERNS)
    return bool(_CACHE_KEY_REJECT_RE.search(msg_l))


def is_cache_key_rejected_payload(
    status: int, payload: object, raw_body: str = ""
) -> bool:
    if status not in (400, 422):
        return False
    if isinstance(payload, Mapping):
        err = payload.get("error")
        if isinstance(err, Mapping):
            code = str(err.get("code") or err.get("type") or "").strip()
            msg = err.get("message") or ""
            msg_str = (
                msg if isinstance(msg, str) else json.dumps(msg, ensure_ascii=False)
            )
            if is_context_window_exceeded(code, msg_str):
                return False
            raw_param = err.get("param")
            param = raw_param.strip() if isinstance(raw_param, str) else ""
            alt_code = str(err.get("type") or "").strip()
            return is_cache_key_rejected(status, code, msg_str, param=param) or (
                bool(alt_code)
                and alt_code != code
                and is_cache_key_rejected(status, alt_code, msg_str, param=param)
            )
        detail = payload.get("detail")
        if isinstance(detail, list) and detail:
            if not all(isinstance(item, Mapping) for item in detail):
                return False
            return all(
                is_cache_key_rejected(
                    status,
                    str(item.get("type") or item.get("code") or "").strip(),
                    str(item.get("msg") or item.get("message") or "").strip(),
                    param=_extract_pydantic_loc_param(item.get("loc")),
                )
                for item in detail
            )
        if isinstance(detail, str):
            return is_cache_key_rejected(status, "", detail)
        code, msg = extract_error_details(payload)
        raw_param = payload.get("param")
        param = raw_param.strip() if isinstance(raw_param, str) else ""
        return is_cache_key_rejected(status, code, msg, param=param)
    return is_cache_key_rejected(status, "", raw_body)


def parse_retry_after(
    header_value: str | None, *, default_delay: float, max_delay: float
) -> float:
    if not header_value:
        return min(default_delay, max_delay)
    try:
        parsed = float(header_value.strip())
    except ValueError:
        return min(default_delay, max_delay)
    if parsed < 0:
        return min(default_delay, max_delay)
    return min(parsed, max_delay)


def _safe_error_reason(
    payload: object, fallback_text: str, api_key: str
) -> tuple[str, str]:
    code, msg = extract_error_details(payload)
    raw = msg or code or fallback_text
    return code, redact_secrets(raw, api_key=api_key)


def classify_http_error(
    status: int,
    raw_body: str,
    *,
    api_key: str = "",
) -> ModelProtocolError:
    payload: object = None
    if raw_body:
        try:
            payload = json.loads(raw_body)
        except ValueError:
            payload = None
    code, safe_reason = _safe_error_reason(payload, raw_body, api_key)
    reason_suffix = f"：{safe_reason}" if safe_reason else ""

    if is_context_window_exceeded(code, safe_reason):
        return ModelProtocolError(
            "context_window_exceeded",
            f"模型上下文窗口超限{reason_suffix}",
            retryable=False,
            status=status,
            raw_reason=safe_reason or code or f"http_{status}",
        )
    if status == 429 or "rate_limit" in code.lower():
        return ModelProtocolError(
            "rate_limited",
            f"模型服务限流（HTTP {status}）{reason_suffix}",
            retryable=True,
            status=status,
            raw_reason=safe_reason or code or f"http_{status}",
        )
    if status in (401, 403):
        return ModelProtocolError(
            "auth_failed",
            f"模型服务鉴权失败（HTTP {status}）{reason_suffix}",
            retryable=False,
            status=status,
            raw_reason=safe_reason or code or f"http_{status}",
        )
    retryable = status in (500, 502, 503, 504)
    return ModelProtocolError(
        "upstream_http_error",
        f"模型服务返回 HTTP {status}{reason_suffix}",
        retryable=retryable,
        status=status,
        raw_reason=safe_reason or code or f"http_{status}",
    )


def classify_stream_error(
    payload: object,
    *,
    api_key: str = "",
    default_reason: str = "stream_error",
) -> ModelProtocolError:
    code, safe_reason = _safe_error_reason(payload, default_reason, api_key)
    code_l = code.lower()
    msg_l = safe_reason.lower()
    reason_suffix = f"：{safe_reason}" if safe_reason else ""

    if is_context_window_exceeded(code, safe_reason):
        return ModelProtocolError(
            "context_window_exceeded",
            f"模型上下文窗口超限{reason_suffix}",
            retryable=False,
            raw_reason=safe_reason or code or default_reason,
        )
    if "rate_limit" in code_l or "rate limit" in msg_l or "too many requests" in msg_l:
        return ModelProtocolError(
            "rate_limited",
            f"模型服务限流{reason_suffix}",
            retryable=True,
            raw_reason=safe_reason or code or default_reason,
        )
    retryable = (
        "overloaded" in code_l or "server_error" in code_l or "overloaded" in msg_l
    )
    return ModelProtocolError(
        "upstream_error",
        f"模型流式响应返回错误{reason_suffix}",
        retryable=retryable,
        raw_reason=safe_reason or code or default_reason,
    )
