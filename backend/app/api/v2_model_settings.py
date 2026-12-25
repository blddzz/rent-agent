"""Local-only HTTP router for V2 model settings (secret-free status and writes)."""

from __future__ import annotations

import ipaddress
import json
from collections.abc import Callable
from typing import Any

import httpx
from fastapi import APIRouter, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from starlette import status as http_status
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.integrations.embeddings import EmbeddingClient
from app.rental_agent.model_preferences import (
    ModelPreferencesStore,
    ModelSettingsError,
    ModelSettingsStatus,
)

SETTINGS_CUSTOM_HEADER = "X-Rent-Settings"
SETTINGS_CUSTOM_HEADER_VALUE = "1"
MAX_SETTINGS_BODY_BYTES = 16 * 1024
ALLOWED_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
ALLOWED_VITE_DEV_ORIGINS = frozenset(
    {
        ("http", "127.0.0.1", 5173),
        ("http", "localhost", 5173),
        ("http", "::1", 5173),
    }
)
_ALLOWED_FETCH_SITES = frozenset({"same-origin", "none"})
_DEFAULT_PORTS = {"http": 80, "https": 443}
_SAFE_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
}


def _error_response(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        headers=_SAFE_HEADERS,
        content={"detail": {"code": code, "message": message}},
    )


class V2ModelSettingsNoStoreRoute(APIRoute):
    """Fallback no-store route class that strips validation error details/inputs."""

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def route(request: Request) -> Response:
            try:
                response = await handler(request)
            except RequestValidationError:
                return _error_response(
                    http_status.HTTP_422_UNPROCESSABLE_CONTENT,
                    "invalid_request",
                    "请求参数不合法。",
                )
            except StarletteHTTPException as error:
                error.headers = {**(error.headers or {}), **_SAFE_HEADERS}
                raise
            for key, value in _SAFE_HEADERS.items():
                response.headers.setdefault(key, value)
            return response

        return route


def _has_unsafe_header_chars(value: str) -> bool:
    return (
        not value
        or any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch.isspace() for ch in value)
        or any(ch in value for ch in ("\\", "@", "%"))
    )


def _is_loopback_peer(request: Request) -> bool:
    client = request.client
    if client is None or not client.host or "%" in client.host:
        return False
    try:
        return ipaddress.ip_address(client.host).is_loopback
    except ValueError:
        return False


def _parse_local_authority(authority: str) -> tuple[str, int | None] | None:
    if (
        _has_unsafe_header_chars(authority)
        or authority.endswith(":")
        or any(ch in authority for ch in ("/", "?", "#"))
    ):
        return None
    try:
        parsed = httpx.URL(f"http://{authority}")
    except httpx.InvalidURL:
        return None
    if parsed.userinfo or parsed.host not in ALLOWED_LOCAL_HOSTS:
        return None
    if parsed.host == "::1" and not authority.startswith("["):
        return None
    if parsed.port is not None and not 1 <= parsed.port <= 65535:
        return None
    port_text = (
        authority.rsplit("]:", 1)[1]
        if authority.startswith("[") and "]:" in authority
        else authority.rsplit(":", 1)[1]
        if not authority.startswith("[") and ":" in authority
        else None
    )
    if port_text is not None:
        if not port_text.isdigit():
            return None
        port = int(port_text)
        if not 1 <= port <= 65535:
            return None
        return parsed.host, port
    return parsed.host, None


def _single_header(request: Request, name: str) -> tuple[str | None, bool]:
    values = request.headers.getlist(name)
    if len(values) > 1:
        return None, False
    return (values[0], True) if values else (None, True)


def _is_allowed_origin(
    raw_url: str,
    *,
    expected_host: tuple[str, int],
    require_exact_origin: bool,
) -> bool:
    if (
        raw_url.lower() == "null"
        or _has_unsafe_header_chars(raw_url)
        or "://" not in raw_url
    ):
        return False
    scheme_part, rest = raw_url.split("://", 1)
    scheme = scheme_part.lower()
    if scheme not in _DEFAULT_PORTS:
        return False
    if require_exact_origin and any(ch in rest for ch in ("/", "?", "#")):
        return False
    authority = rest.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    parsed_authority = _parse_local_authority(authority)
    if parsed_authority is None:
        return False
    try:
        parsed = httpx.URL(raw_url)
    except httpx.InvalidURL:
        return False
    if parsed.userinfo or parsed.scheme != scheme or parsed.host != parsed_authority[0]:
        return False
    origin_host, explicit_port = parsed_authority
    effective_port = (
        explicit_port if explicit_port is not None else _DEFAULT_PORTS[scheme]
    )
    if (origin_host, effective_port) == expected_host:
        return True
    return (scheme, origin_host, effective_port) in ALLOWED_VITE_DEV_ORIGINS


def _validate_local_request(
    request: Request, *, require_custom_header: bool
) -> JSONResponse | None:
    if not _is_loopback_peer(request):
        return _error_response(
            http_status.HTTP_403_FORBIDDEN,
            "forbidden_client",
            "仅允许本机访问模型设置接口。",
        )

    host_header, ok = _single_header(request, "host")
    parsed_host = _parse_local_authority(host_header) if ok and host_header else None
    if parsed_host is None:
        return _error_response(
            http_status.HTTP_403_FORBIDDEN,
            "forbidden_host",
            "仅允许本机访问模型设置接口。",
        )
    host, explicit_port = parsed_host
    expected_host = (
        host,
        explicit_port
        if explicit_port is not None
        else _DEFAULT_PORTS.get(request.url.scheme.lower(), 80),
    )

    fetch_site, ok = _single_header(request, "sec-fetch-site")
    if not ok or (
        fetch_site is not None
        and fetch_site.strip().lower() not in _ALLOWED_FETCH_SITES
    ):
        return _error_response(
            http_status.HTTP_403_FORBIDDEN,
            "forbidden_origin",
            "已拒绝跨站请求。",
        )

    origin, ok = _single_header(request, "origin")
    if not ok:
        return _error_response(
            http_status.HTTP_403_FORBIDDEN,
            "forbidden_origin",
            "请求来源不合法。",
        )
    if origin is not None:
        if not _is_allowed_origin(
            origin, expected_host=expected_host, require_exact_origin=True
        ):
            return _error_response(
                http_status.HTTP_403_FORBIDDEN,
                "forbidden_origin",
                "已拒绝非本机或跨源请求。",
            )
    else:
        referer, ok = _single_header(request, "referer")
        if not ok or (
            referer is not None
            and not _is_allowed_origin(
                referer, expected_host=expected_host, require_exact_origin=False
            )
        ):
            return _error_response(
                http_status.HTTP_403_FORBIDDEN,
                "forbidden_origin",
                "已拒绝非本机或跨源请求。",
            )

    if require_custom_header:
        marker, ok = _single_header(request, SETTINGS_CUSTOM_HEADER.lower())
        if not ok or marker is None or marker.strip() != SETTINGS_CUSTOM_HEADER_VALUE:
            return _error_response(
                http_status.HTTP_403_FORBIDDEN,
                "missing_settings_header",
                "缺少必需的模型设置请求头。",
            )
    return None


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_key")
        result[key] = value
    return result


def _reject_nonstandard_constant(_token: str) -> Any:
    raise ValueError("invalid_constant")


async def _read_json_object(
    request: Request,
) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    content_type, ok = _single_header(request, "content-type")
    if (
        not ok
        or content_type is None
        or content_type.split(";", 1)[0].strip().lower() != "application/json"
    ):
        return None, _error_response(
            http_status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            "unsupported_media_type",
            "请求体必须为 application/json。",
        )

    content_length, ok = _single_header(request, "content-length")
    if not ok:
        return None, _error_response(
            http_status.HTTP_400_BAD_REQUEST,
            "invalid_content_length",
            "请求长度头不合法。",
        )
    if content_length is not None:
        raw_len = content_length.strip()
        if not raw_len.isdigit():
            return None, _error_response(
                http_status.HTTP_400_BAD_REQUEST,
                "invalid_content_length",
                "请求长度头不合法。",
            )
        if int(raw_len) > MAX_SETTINGS_BODY_BYTES:
            return None, _error_response(
                http_status.HTTP_413_CONTENT_TOO_LARGE,
                "payload_too_large",
                "请求体超出大小限制。",
            )

    buf = bytearray()
    async for chunk in request.stream():
        if len(buf) + len(chunk) > MAX_SETTINGS_BODY_BYTES:
            return None, _error_response(
                http_status.HTTP_413_CONTENT_TOO_LARGE,
                "payload_too_large",
                "请求体超出大小限制。",
            )
        buf.extend(chunk)

    try:
        parsed = json.loads(
            buf.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonstandard_constant,
        )
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None, _error_response(
            http_status.HTTP_400_BAD_REQUEST,
            "invalid_json",
            "请求体不是有效的严格 JSON。",
        )
    if not isinstance(parsed, dict):
        return None, _error_response(
            http_status.HTTP_422_UNPROCESSABLE_CONTENT,
            "invalid_payload",
            "请求体必须为 JSON 对象。",
        )
    return parsed, None


def create_v2_model_settings_router(
    store: ModelPreferencesStore,
    *,
    route_class: type[APIRoute] = V2ModelSettingsNoStoreRoute,
    on_vector_updated: Callable[[EmbeddingClient], None] | None = None,
) -> APIRouter:
    """Create local-only GET/PUT /api/v2/model-settings router."""
    router = APIRouter(prefix="/api/v2", route_class=route_class)

    @router.get("/model-settings", response_model=ModelSettingsStatus)
    def get_model_settings(request: Request) -> Response:
        denied = _validate_local_request(request, require_custom_header=False)
        if denied is not None:
            return denied
        try:
            current = store.status()
        except ModelSettingsError as error:
            return _error_response(error.status, error.code, str(error))
        return JSONResponse(
            status_code=http_status.HTTP_200_OK,
            headers=_SAFE_HEADERS,
            content=current.model_dump(),
        )

    @router.put("/model-settings/{kind}", response_model=ModelSettingsStatus)
    async def put_model_settings(kind: str, request: Request) -> Response:
        denied = _validate_local_request(request, require_custom_header=True)
        if denied is not None:
            return denied
        if kind not in ("chat", "vector"):
            return _error_response(
                http_status.HTTP_404_NOT_FOUND,
                "invalid_settings_kind",
                "不支持的模型设置类别。",
            )
        payload, body_error = await _read_json_object(request)
        if body_error is not None:
            return body_error
        assert payload is not None
        try:
            if kind == "chat":
                updated = await run_in_threadpool(store.save_chat, payload)
            else:
                updated, _ = await run_in_threadpool(
                    store.save_vector,
                    payload,
                    on_updated=on_vector_updated,
                )
        except ModelSettingsError as error:
            return _error_response(error.status, error.code, str(error))
        return JSONResponse(
            status_code=http_status.HTTP_200_OK,
            headers=_SAFE_HEADERS,
            content=updated.model_dump(),
        )

    return router
