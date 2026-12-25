"""Local V2 model preferences store backed by dedicated RENT_V2_* .env keys.

Only reads and writes the explicit .env path passed to ModelPreferencesStore.
Never reads global environment credentials or V1/eval settings.
"""

from __future__ import annotations

import io
import ipaddress
import logging
import os
import re
import stat
import tempfile
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Literal

import httpx
from dotenv import dotenv_values
from dotenv.parser import parse_stream
from pydantic import (
    BaseModel,
    ConfigDict,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)

from app.integrations.embeddings import EmbeddingClient, RagEmbeddingSettings
from app.llm import ProviderName
from app.rental_agent.model_config import V2ModelSettings

logger = logging.getLogger(__name__)

CHAT_ENABLED_KEY = "RENT_V2_CHAT_ENABLED"
CHAT_PROVIDER_KEY = "RENT_V2_CHAT_PROVIDER"
CHAT_URL_KEY = "RENT_V2_CHAT_URL"
CHAT_MODEL_KEY = "RENT_V2_CHAT_MODEL"
CHAT_API_KEY = "RENT_V2_CHAT_API_KEY"

VECTOR_ENABLED_KEY = "RENT_V2_VECTOR_ENABLED"
VECTOR_URL_KEY = "RENT_V2_VECTOR_URL"
VECTOR_MODEL_KEY = "RENT_V2_VECTOR_MODEL"
VECTOR_API_KEY = "RENT_V2_VECTOR_API_KEY"
VECTOR_CONSENT_KEY = "RENT_V2_VECTOR_CONSENT"
RERANK_URL_KEY = "RENT_V2_RERANK_URL"
RERANK_MODEL_KEY = "RENT_V2_RERANK_MODEL"

CHAT_ENV_FIELDS: dict[str, str] = {
    "provider": CHAT_PROVIDER_KEY,
    "url": CHAT_URL_KEY,
    "model": CHAT_MODEL_KEY,
    "api_key": CHAT_API_KEY,
}
VECTOR_ENV_FIELDS: dict[str, str] = {
    "url": VECTOR_URL_KEY,
    "model": VECTOR_MODEL_KEY,
    "api_key": VECTOR_API_KEY,
    "consent": VECTOR_CONSENT_KEY,
    "rerank_url": RERANK_URL_KEY,
    "rerank_model": RERANK_MODEL_KEY,
}
CHAT_PREF_KEYS: tuple[str, ...] = (CHAT_ENABLED_KEY, *CHAT_ENV_FIELDS.values())
VECTOR_PREF_KEYS: tuple[str, ...] = (VECTOR_ENABLED_KEY, *VECTOR_ENV_FIELDS.values())

MAX_SETTINGS_ENV_BYTES = 1024 * 1024
MAX_URL_LENGTH = 512
MAX_MODEL_LENGTH = 128
MAX_API_KEY_LENGTH = 512

_DEFAULT_PORTS = {"http": 80, "https": 443}
_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}$")
_SAFE_PATH_RE = re.compile(r"^[A-Za-z0-9._~:/-]*$")
_DNS_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")
_REPARSE_ATTR = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
_SECRET_CHECK_FIELDS = ("url", "model", "rerank_url", "rerank_model")


@dataclass
class _PathLockEntry:
    lock: Lock
    refs: int = 0


_PATH_LOCKS_GUARD = Lock()
_PATH_LOCKS: dict[str, _PathLockEntry] = {}


class ModelSettingsError(ValueError):
    """Base error with safe, non-echoing status/code/message."""

    def __init__(self, code: str, message: str, *, status: int) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


class ModelSettingsValidationError(ModelSettingsError):
    def __init__(self, message: str, *, code: str = "invalid_settings") -> None:
        super().__init__(code, message, status=422)


class ModelPreferencesIOError(ModelSettingsError):
    def __init__(self, message: str, *, code: str = "settings_io_error") -> None:
        super().__init__(code, message, status=500)


class ModelPreferencesLinkError(ModelSettingsError):
    def __init__(
        self,
        message: str = "拒绝读写链接或非常规模型设置文件。",
        *,
        code: str = "unsafe_settings_file",
    ) -> None:
        super().__init__(code, message, status=500)


class _StrictModel(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        hide_input_in_errors=True,
    )


class ModelSettingsStatus(_StrictModel):
    """Secret-free status summary for local chat/vector model preferences."""

    chat_enabled: bool | None
    vector_enabled: bool
    rerank_enabled: bool
    restart_required: bool


class _DisablePayload(_StrictModel):
    enabled: Literal[False]


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def _check_raw_url(raw: str) -> None:
    if (
        not raw
        or len(raw) > MAX_URL_LENGTH
        or not raw.isascii()
        or _has_control_chars(raw)
        or any(ch.isspace() or ch in ("\\", "?", "#", "@", "%") for ch in raw)
        or "://" not in raw
    ):
        raise ValueError("接口地址格式不合法。")
    scheme_part, rest = raw.split("://", 1)
    if scheme_part.lower() not in _DEFAULT_PORTS:
        raise ValueError("仅允许 HTTPS 或本机 HTTP 地址。")
    authority, sep, raw_path = rest.partition("/")
    if not authority or authority.endswith(":"):
        raise ValueError("接口地址主机或端口不合法。")
    if sep:
        checked_path = f"/{raw_path}"
        if (
            _SAFE_PATH_RE.fullmatch(checked_path) is None
            or "//" in checked_path
            or any(seg == ".." for seg in checked_path.split("/"))
        ):
            raise ValueError("接口地址路径不合法。")


def _validate_url_host(scheme: str, host: str) -> None:
    if not host:
        raise ValueError("接口地址缺少主机名。")
    if host == "localhost":
        return
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        if scheme == "http":
            raise ValueError("HTTP 仅允许本机 localhost 或回环地址。") from None
        labels = host.split(".")
        if not labels or any(
            _DNS_LABEL_RE.fullmatch(label) is None for label in labels
        ):
            raise ValueError("接口地址域名不合法。") from None
        return
    if ip.is_unspecified:
        raise ValueError("接口地址不允许使用未指定地址。")
    if scheme == "http" and not ip.is_loopback:
        raise ValueError("HTTP 仅允许本机 localhost 或回环地址。")


def _normalize_url(raw: str) -> str:
    _check_raw_url(raw)
    try:
        parsed = httpx.URL(raw)
    except httpx.InvalidURL as error:
        raise ValueError("接口地址格式不合法。") from error
    if (
        parsed.scheme not in _DEFAULT_PORTS
        or parsed.userinfo
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("仅允许不含认证、查询和片段的 HTTPS 或本机 HTTP 地址。")
    if parsed.port is not None and not 1 <= parsed.port <= 65535:
        raise ValueError("接口地址端口超出范围。")
    _validate_url_host(parsed.scheme, parsed.host)
    return str(parsed).rstrip("/")


def _url_origin(normalized_url: str) -> tuple[str, str, int]:
    parsed = httpx.URL(normalized_url)
    return parsed.scheme, parsed.host, parsed.port or _DEFAULT_PORTS[parsed.scheme]


def _normalize_model_name(raw: str) -> str:
    if _has_control_chars(raw) or len(raw) > MAX_MODEL_LENGTH:
        raise ValueError("模型名称包含非法字符或超出长度限制。")
    cleaned = raw.strip()
    if not cleaned or ".." in cleaned or _MODEL_RE.fullmatch(cleaned) is None:
        raise ValueError("模型名称格式不合法。")
    return cleaned


def _normalize_api_key(raw: str) -> str:
    if len(raw) > MAX_API_KEY_LENGTH or _has_control_chars(raw) or not raw.isascii():
        raise ValueError("API 密钥包含非法字符或超出长度限制。")
    cleaned = raw.strip(" ")
    if not cleaned:
        raise ValueError("启用时必须提供新的 API 密钥。")
    return cleaned


def _assert_no_secret_echo(secret: str, values: tuple[str | None, ...]) -> None:
    if not secret:
        return
    for value in values:
        if value and secret in value:
            raise ValueError("模型名称或接口地址不能包含 API 密钥。")


class _CredentialedPreference(_StrictModel):
    url: str
    model: str
    api_key: SecretStr

    @model_validator(mode="before")
    @classmethod
    def _reject_raw_secret_echo(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        raw_key = data.get("api_key")
        if isinstance(raw_key, SecretStr):
            secret = raw_key.get_secret_value().strip(" ")
        elif type(raw_key) is str:
            secret = raw_key.strip(" ")
        else:
            return data
        raw_values = tuple(
            val for name in _SECRET_CHECK_FIELDS if type(val := data.get(name)) is str
        )
        _assert_no_secret_echo(secret, raw_values)
        return data

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        return _normalize_url(value)

    @field_validator("model")
    @classmethod
    def _validate_model(cls, value: str) -> str:
        return _normalize_model_name(value)

    @field_validator("api_key")
    @classmethod
    def _validate_api_key(cls, value: SecretStr) -> SecretStr:
        return SecretStr(_normalize_api_key(value.get_secret_value()))

    @model_validator(mode="after")
    def _reject_normalized_secret_echo(self) -> _CredentialedPreference:
        _assert_no_secret_echo(
            self.api_key.get_secret_value(),
            (self.url, self.model),
        )
        return self


class ChatPreference(_CredentialedPreference):
    provider: ProviderName = "responses"


class VectorPreference(_CredentialedPreference):
    consent: Literal[True]
    rerank_url: str | None = None
    rerank_model: str | None = None

    @field_validator("rerank_url", "rerank_model", mode="before")
    @classmethod
    def _empty_to_none(cls, value: Any) -> Any:
        return None if value == "" else value

    @field_validator("rerank_url")
    @classmethod
    def _validate_rerank_url(cls, value: str | None) -> str | None:
        return None if value is None else _normalize_url(value)

    @field_validator("rerank_model")
    @classmethod
    def _validate_rerank_model(cls, value: str | None) -> str | None:
        return None if value is None else _normalize_model_name(value)

    @model_validator(mode="after")
    def _validate_rerank_and_secret(self) -> VectorPreference:
        if (self.rerank_url is None) != (self.rerank_model is None):
            raise ValueError("精排地址与精排模型必须同时填写或同时留空。")
        if self.rerank_url is not None and _url_origin(self.rerank_url) != _url_origin(
            self.url
        ):
            raise ValueError("精排地址必须与向量地址同源。")
        _assert_no_secret_echo(
            self.api_key.get_secret_value(),
            (self.url, self.model, self.rerank_url, self.rerank_model),
        )
        return self


def _validate_model[ModelT: BaseModel](
    model_cls: type[ModelT], raw: object, fallback_message: str
) -> ModelT:
    try:
        return model_cls.model_validate(raw)
    except ValidationError:
        raise ModelSettingsValidationError(fallback_message) from None


def _parse_preference[ModelT: BaseModel](
    raw: object,
    model_cls: type[ModelT],
    message: str,
) -> ModelT | None:
    if not isinstance(raw, Mapping):
        raise ModelSettingsValidationError("请求体必须为 JSON 对象。")
    enabled = raw.get("enabled")
    if type(enabled) is not bool:
        raise ModelSettingsValidationError("enabled 必须为布尔值。")
    if not enabled:
        _validate_model(_DisablePayload, raw, "停用时仅允许提交 enabled: false。")
        return None
    body = {key: value for key, value in raw.items() if key != "enabled"}
    return _validate_model(model_cls, body, message)


def parse_chat_payload(raw: object) -> ChatPreference | None:
    return _parse_preference(raw, ChatPreference, "对话模型配置不合法。")


def parse_vector_payload(raw: object) -> VectorPreference | None:
    return _parse_preference(raw, VectorPreference, "在线向量配置不合法。")


@contextmanager
def _path_lock(path: Path) -> Generator[None]:
    """Process-wide per-path lock for single-instance safety without lock files."""
    key = os.path.normcase(os.path.abspath(path))
    with _PATH_LOCKS_GUARD:
        entry = _PATH_LOCKS.get(key)
        if entry is None:
            entry = _PathLockEntry(lock=Lock())
            _PATH_LOCKS[key] = entry
        entry.refs += 1
        lock = entry.lock
    lock.acquire()
    try:
        yield
    finally:
        lock.release()
        with _PATH_LOCKS_GUARD:
            entry.refs -= 1
            if entry.refs == 0:
                _PATH_LOCKS.pop(key, None)


def _is_reparse_or_link(path: Path, st: os.stat_result) -> bool:
    return (
        stat.S_ISLNK(st.st_mode)
        or bool(getattr(st, "st_file_attributes", 0) & _REPARSE_ATTR)
        or path.is_symlink()
        or path.is_junction()
    )


def _check_existing_parents(path: Path) -> None:
    for ancestor in path.parents:
        try:
            st = os.lstat(ancestor)
        except FileNotFoundError:
            continue
        except OSError as error:
            raise ModelPreferencesIOError("模型设置目录不可访问。") from error
        if _is_reparse_or_link(ancestor, st):
            raise ModelPreferencesLinkError()
        if not stat.S_ISDIR(st.st_mode):
            raise ModelPreferencesIOError("模型设置父路径不是目录。")


def _inspect_target_file(path: Path) -> os.stat_result | None:
    _check_existing_parents(path)
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise ModelPreferencesIOError("无法检查模型设置文件。") from error
    if _is_reparse_or_link(path, st) or not stat.S_ISREG(st.st_mode) or st.st_nlink > 1:
        raise ModelPreferencesLinkError()
    return st


def _read_env_text_safely(path: Path) -> tuple[str | None, int | None]:
    st = _inspect_target_file(path)
    if st is None:
        return None, None
    if st.st_size > MAX_SETTINGS_ENV_BYTES:
        raise ModelPreferencesIOError("模型设置文件超出大小限制。")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(path, flags)
    except OSError as error:
        if getattr(error, "errno", None) == getattr(os, "ELOOP", None):
            raise ModelPreferencesLinkError() from error
        raise ModelPreferencesIOError("无法读取模型设置文件。") from error
    try:
        fst = os.fstat(fd)
        if (
            not stat.S_ISREG(fst.st_mode)
            or fst.st_nlink > 1
            or (fst.st_dev, fst.st_ino) != (st.st_dev, st.st_ino)
        ):
            raise ModelPreferencesLinkError()
        if fst.st_size > MAX_SETTINGS_ENV_BYTES:
            raise ModelPreferencesIOError("模型设置文件超出大小限制。")
        with os.fdopen(fd, "r", encoding="utf-8", newline="") as handle:
            fd = -1
            content = handle.read()
    except ModelSettingsError:
        raise
    except (OSError, UnicodeDecodeError) as error:
        raise ModelPreferencesIOError("无法解析模型设置文件。") from error
    finally:
        if fd >= 0:
            os.close(fd)
    mode = stat.S_IMODE(st.st_mode) if os.name != "nt" else None
    return content, mode


def _encode_single_quoted(value: str) -> str:
    # Matches python-dotenv parser._single_quote_escapes (`\\` and `\'`).
    return f"'{value.replace('\\', '\\\\').replace("'", "\\'")}'"


def _line_eol(raw_line: str, default_eol: str) -> str:
    if raw_line.endswith("\r\n"):
        return "\r\n"
    if raw_line.endswith("\n"):
        return "\n"
    return default_eol


def _rewrite_env_content(existing: str, updates: Mapping[str, str | None]) -> str:
    default_eol = "\r\n" if "\r\n" in existing else "\n"
    pieces: list[str] = []
    replaced: set[str] = set()
    for mapping in parse_stream(io.StringIO(existing)):
        if mapping.key is not None and mapping.key in updates:
            new_value = updates[mapping.key]
            if new_value is None or mapping.key in replaced:
                continue
            eol = _line_eol(mapping.original.string, default_eol)
            pieces.append(f"{mapping.key}={_encode_single_quoted(new_value)}{eol}")
            replaced.add(mapping.key)
        else:
            pieces.append(mapping.original.string)

    additions = [
        f"{key}={_encode_single_quoted(value)}{default_eol}"
        for key, value in updates.items()
        if value is not None and key not in replaced
    ]
    if additions:
        if pieces and not pieces[-1].endswith(("\n", "\r")):
            pieces.append(default_eol)
        pieces.extend(additions)
    return "".join(pieces)


def _atomic_write_bytes(path: Path, payload: bytes, original_mode: int | None) -> None:
    if len(payload) > MAX_SETTINGS_ENV_BYTES:
        raise ModelPreferencesIOError("模型设置文件超出大小限制。")
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            delete=False,
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if os.name != "nt":
            os.chmod(tmp_path, original_mode if original_mode is not None else 0o600)
        _inspect_target_file(path)
        os.replace(tmp_path, path)
        tmp_path = None
    except ModelSettingsError:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    except OSError as error:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise ModelPreferencesIOError("模型设置保存失败，原配置未修改。") from error


def _extract_env_fields(
    values: Mapping[str, str | None], field_map: Mapping[str, str]
) -> dict[str, str]:
    return {
        field: value
        for field, env_key in field_map.items()
        if (value := values.get(env_key)) is not None
    }


def _preference_updates(
    enabled_key: str,
    field_map: Mapping[str, str],
    pref: ChatPreference | VectorPreference | None,
) -> dict[str, str | None]:
    if pref is None:
        return {
            enabled_key: "false",
            **{env_key: None for env_key in field_map.values()},
        }
    updates: dict[str, str | None] = {enabled_key: "true"}
    for field, env_key in field_map.items():
        value = getattr(pref, field)
        if isinstance(value, SecretStr):
            updates[env_key] = value.get_secret_value()
        elif value is True:
            updates[env_key] = "true"
        else:
            updates[env_key] = value
    return updates


def _read_enabled_flag(values: Mapping[str, str | None], key: str) -> bool | None:
    raw = values.get(key)
    if raw is None:
        return None
    lowered = raw.strip().lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    logger.warning("Stored V2 model enabled flag is invalid; failing closed.")
    return False


def _decode_chat_from_values(
    values: Mapping[str, str | None],
) -> tuple[bool | None, ChatPreference | None]:
    flag = _read_enabled_flag(values, CHAT_ENABLED_KEY)
    if flag is not True:
        return flag, None
    data = _extract_env_fields(values, CHAT_ENV_FIELDS)
    try:
        return True, ChatPreference.model_validate(data)
    except ValidationError:
        logger.warning(
            "Stored V2 chat preferences are incomplete or invalid; disabling chat model."
        )
        return False, None


def _decode_vector_from_values(
    values: Mapping[str, str | None],
) -> VectorPreference | None:
    if _read_enabled_flag(values, VECTOR_ENABLED_KEY) is not True:
        return None
    if (values.get(VECTOR_CONSENT_KEY) or "").strip().lower() != "true":
        logger.warning(
            "Stored V2 vector preferences lack consent; falling back to local embeddings."
        )
        return None
    data: dict[str, Any] = _extract_env_fields(values, VECTOR_ENV_FIELDS)
    data["consent"] = True
    try:
        return VectorPreference.model_validate(data)
    except ValidationError:
        if data.get("rerank_url") or data.get("rerank_model"):
            data.pop("rerank_url", None)
            data.pop("rerank_model", None)
            try:
                pref = VectorPreference.model_validate(data)
            except ValidationError:
                pass
            else:
                logger.warning(
                    "Stored V2 rerank preferences are invalid; disabling rerank."
                )
                return pref
        logger.warning(
            "Stored V2 vector preferences are invalid; falling back to local embeddings."
        )
        return None


def _build_rag_settings_from_pref(
    pref: VectorPreference | None,
) -> RagEmbeddingSettings:
    rerank_ready = bool(pref and pref.rerank_url and pref.rerank_model)
    return RagEmbeddingSettings(
        _env_file=None,
        embedding_provider="siliconflow" if pref is not None else "local",
        embedding_url=pref.url if pref is not None else "",
        embedding_model=pref.model if pref is not None else "",
        embedding_api_key=pref.api_key if pref is not None else None,
        embedding_env_file=None,
        rerank_enabled=rerank_ready,
        rerank_url=(pref.rerank_url or "") if pref is not None else "",
        rerank_model=(pref.rerank_model or "") if pref is not None else "",
        rerank_skip_margin=0.025,
        timeout_seconds=12.0,
        cooldown_seconds=60.0,
    )


class ModelPreferencesStore:
    """Single-instance locked store for dedicated RENT_V2_* entries in one .env file."""

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._chat_dirty = False

    @property
    def path(self) -> Path:
        return self._path

    def _read_values_unlocked(self) -> dict[str, str | None]:
        content, _ = _read_env_text_safely(self._path)
        if not content:
            return {}
        return dict(dotenv_values(stream=io.StringIO(content), interpolate=False))

    def _status_from_values(
        self, values: Mapping[str, str | None]
    ) -> ModelSettingsStatus:
        chat_enabled, _ = _decode_chat_from_values(values)
        vec_pref = _decode_vector_from_values(values)
        return ModelSettingsStatus(
            chat_enabled=chat_enabled,
            vector_enabled=vec_pref is not None,
            rerank_enabled=bool(
                vec_pref and vec_pref.rerank_url and vec_pref.rerank_model
            ),
            restart_required=self._chat_dirty,
        )

    def _apply_updates_unlocked(
        self, updates: Mapping[str, str | None]
    ) -> dict[str, str | None]:
        _check_existing_parents(self._path)
        if not self._path.parent.is_dir():
            raise ModelPreferencesIOError("模型设置目录不存在。")
        existing, mode = _read_env_text_safely(self._path)
        updated_text = _rewrite_env_content(existing or "", updates)
        _atomic_write_bytes(self._path, updated_text.encode("utf-8"), mode)
        return dict(dotenv_values(stream=io.StringIO(updated_text), interpolate=False))

    def status(self) -> ModelSettingsStatus:
        with _path_lock(self._path):
            return self._status_from_values(self._read_values_unlocked())

    def save_chat(self, raw_payload: object) -> ModelSettingsStatus:
        pref = parse_chat_payload(raw_payload)
        updates = _preference_updates(CHAT_ENABLED_KEY, CHAT_ENV_FIELDS, pref)
        with _path_lock(self._path):
            values = self._apply_updates_unlocked(updates)
            self._chat_dirty = True
            return self._status_from_values(values)

    def save_vector(
        self,
        raw_payload: object,
        *,
        on_updated: Callable[[EmbeddingClient], None] | None = None,
    ) -> tuple[ModelSettingsStatus, EmbeddingClient]:
        pref = parse_vector_payload(raw_payload)
        updates = _preference_updates(VECTOR_ENABLED_KEY, VECTOR_ENV_FIELDS, pref)
        new_client = EmbeddingClient(_build_rag_settings_from_pref(pref))
        with _path_lock(self._path):
            values = self._apply_updates_unlocked(updates)
            status = self._status_from_values(values)
            if on_updated is not None:
                # Caller callback must be fast, non-blocking, and not re-enter this store.
                on_updated(new_client)
            return status, new_client

    def apply_chat_settings(self, base: V2ModelSettings) -> V2ModelSettings:
        """Apply persisted chat override onto base settings; unset inherits base."""
        with _path_lock(self._path):
            chat_enabled, pref = _decode_chat_from_values(self._read_values_unlocked())
        if chat_enabled is None:
            return base
        active = pref if chat_enabled else None
        return V2ModelSettings(
            _env_file=None,
            model_provider=active.provider
            if active is not None
            else base.model_provider,
            model_url=active.url if active is not None else "",
            model_name=active.model if active is not None else "",
            model_key=active.api_key if active is not None else None,
            model_env_file=None,
            model_env_prefix="",
            model_supports_vision=base.model_supports_vision,
            model_timeout_seconds=base.model_timeout_seconds,
            local_trace=base.local_trace,
            context_tokens=base.context_tokens,
            output_tokens=base.output_tokens,
        )

    def build_rag_settings(self) -> RagEmbeddingSettings:
        """Build isolated RagEmbeddingSettings without env/generic-key fallback."""
        with _path_lock(self._path):
            pref = _decode_vector_from_values(self._read_values_unlocked())
        return _build_rag_settings_from_pref(pref)

    def build_embedding_client(self) -> EmbeddingClient:
        """Build an independent EmbeddingClient without sending any network request."""
        return EmbeddingClient(self.build_rag_settings())
