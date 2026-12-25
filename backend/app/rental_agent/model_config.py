"""V2 model configuration and provider assembly (ignores legacy RENT_AGENT_MODE)."""

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Self
from urllib.parse import parse_qsl, unquote, urlsplit

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.agent_core.models import (
    DEFAULT_CONTEXT_TOKENS,
    DEFAULT_OUTPUT_TOKENS,
    MAX_CONTEXT_TOKENS,
    MAX_OUTPUT_TOKENS,
    MIN_CONTEXT_TOKENS,
    MIN_INPUT_BUDGET_TOKENS,
    MIN_OUTPUT_TOKENS,
    ModelBudgetConfig,
)
from app.llm import (
    ModelCapabilities,
    ModelProvider,
    ProviderConfig,
    ProviderName,
    build_model_provider,
    local_trace,
    sanitize_base_url,
)

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com"
RENTAL_MODEL_CONFIG_HINT = (
    "未配置对话模型，请在「模型配置与评测报告」中设置对话模型，保存后重启后端。"
    "工作区、房源、日程、记忆、技能与文档功能不受影响。"
)


class V2ModelSettings(BaseSettings):
    """Reads RENT_AGENT_* model config while intentionally ignoring RENT_AGENT_MODE."""

    model_config = SettingsConfigDict(
        env_prefix="RENT_AGENT_",
        env_file=".env",
        extra="ignore",
        hide_input_in_errors=True,
    )

    model_provider: ProviderName = "responses"
    model_url: str = ""
    model_name: str = ""
    model_key: SecretStr | None = None
    model_env_file: str | None = None
    model_env_prefix: Literal["", "OPENAI", "ANTHROPIC"] = ""
    model_supports_vision: bool = True
    model_timeout_seconds: float = Field(default=65.0, ge=1.0, le=300.0)
    local_trace: bool = False
    context_tokens: int = Field(
        default=DEFAULT_CONTEXT_TOKENS,
        ge=MIN_CONTEXT_TOKENS,
        le=MAX_CONTEXT_TOKENS,
    )
    output_tokens: int = Field(
        default=DEFAULT_OUTPUT_TOKENS,
        ge=MIN_OUTPUT_TOKENS,
        le=MAX_OUTPUT_TOKENS,
    )

    @model_validator(mode="after")
    def validate_budget_and_resolve(self) -> Self:
        if self.context_tokens - self.output_tokens < MIN_INPUT_BUDGET_TOKENS:
            raise ValueError(
                f"输入预算（context_tokens - output_tokens）至少需要 {MIN_INPUT_BUDGET_TOKENS} Token。"
            )
        values: dict[str, str | None] = {}
        if self.model_env_file and self.model_env_file.strip():
            values = dotenv_values(self.model_env_file.strip())
        prefix = self.model_env_prefix or (
            "ANTHROPIC" if self.model_provider == "anthropic" else "OPENAI"
        )
        if not self.model_name.strip():
            raw_name = values.get(f"{prefix}_MODEL") or ""
            self.model_name = raw_name.strip()
        if not self.model_url.strip():
            default_url = (
                DEFAULT_ANTHROPIC_BASE_URL
                if self.model_provider == "anthropic"
                else DEFAULT_OPENAI_BASE_URL
            )
            raw_url = values.get(f"{prefix}_BASE_URL") or default_url
            self.model_url = raw_url.strip()
        if self.model_key is None or not self.model_key.get_secret_value().strip():
            raw_key = values.get(f"{prefix}_API_KEY")
            if raw_key and raw_key.strip():
                self.model_key = SecretStr(raw_key.strip())
            else:
                self.model_key = None
        return self

    @property
    def resolved_base_url(self) -> str:
        raw = self.model_url.strip()
        if raw:
            return raw
        return (
            DEFAULT_ANTHROPIC_BASE_URL
            if self.model_provider == "anthropic"
            else DEFAULT_OPENAI_BASE_URL
        )

    @property
    def resolved_api_key(self) -> str:
        if self.model_key is None:
            return ""
        return self.model_key.get_secret_value().strip()

    @property
    def is_configured(self) -> bool:
        return bool(
            self.model_name.strip() and self.resolved_api_key and self.resolved_base_url
        )

    def to_budget_config(self) -> ModelBudgetConfig:
        return ModelBudgetConfig(
            context_tokens=self.context_tokens,
            output_tokens=self.output_tokens,
        )

    def to_provider_config(self) -> ProviderConfig | None:
        if not self.is_configured:
            return None
        return ProviderConfig(
            provider=self.model_provider,
            base_url=self.resolved_base_url,
            model=self.model_name.strip(),
            api_key=self.resolved_api_key,
            timeout_seconds=self.model_timeout_seconds,
            capabilities=ModelCapabilities(supports_vision=self.model_supports_vision),
        )


class V2ModelConfigView(BaseModel):
    """Secret-free public configuration snapshot for V2 model and budget settings."""

    model_config = ConfigDict(frozen=True)

    model_configured: bool
    model_config_hint: str | None = None
    model_provider: ProviderName | None = None
    model_name: str = ""
    model_url: str = ""
    supports_vision: bool = True
    context_tokens: int
    output_tokens: int
    input_budget_tokens: int
    min_context_tokens: int = MIN_CONTEXT_TOKENS
    max_context_tokens: int = MAX_CONTEXT_TOKENS
    min_output_tokens: int = MIN_OUTPUT_TOKENS
    max_output_tokens: int = MAX_OUTPUT_TOKENS
    min_input_budget_tokens: int = MIN_INPUT_BUDGET_TOKENS
    chroma_dir: str = ""


def build_v2_model_config_hint(settings: V2ModelSettings | None) -> str:
    if settings is None:
        return RENTAL_MODEL_CONFIG_HINT
    missing: list[str] = []
    if not settings.model_name.strip():
        missing.append("RENT_AGENT_MODEL_NAME")
    if not settings.resolved_api_key:
        missing.append("RENT_AGENT_MODEL_KEY")
    if not settings.resolved_base_url:
        missing.append("RENT_AGENT_MODEL_URL")
    if not missing:
        return RENTAL_MODEL_CONFIG_HINT
    joined = "、".join(missing)
    return (
        f"未配置对话模型（缺少 {joined}）：请在后端环境变量或 .env 中补全后重试。"
        "工作区、房源、日程、记忆、技能与文档功能不受影响。"
    )


_SENSITIVE_QUERY_EXACT = frozenset(
    {
        "k",
        "key",
        "apikey",
        "token",
        "secret",
        "password",
        "passwd",
        "pwd",
        "pass",
        "auth",
        "authorization",
        "proxy-authorization",
        "sig",
        "signature",
        "sign",
        "jwt",
        "sid",
        "session",
        "sessionid",
        "jsessionid",
        "phpsessid",
        "csrftoken",
        "bearer",
        "cookie",
        "set-cookie",
        "credential",
        "credentials",
    }
)
_SENSITIVE_QUERY_PARTS = frozenset(
    {
        "key",
        "apikey",
        "token",
        "secret",
        "password",
        "passwd",
        "pwd",
        "auth",
        "signature",
        "sig",
        "credential",
        "credentials",
        "session",
        "sessionid",
        "cookie",
    }
)


def _is_sensitive_query_param(name: str) -> bool:
    normalized = name.strip()
    if not normalized:
        return False
    lowered = normalized.lower()
    if lowered in _SENSITIVE_QUERY_EXACT:
        return True
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", normalized).lower()
    parts = [part for part in re.split(r"[-_]+", snake) if part]
    if any(part in _SENSITIVE_QUERY_PARTS for part in parts):
        return True
    return lowered.endswith(("apikey", "token", "secret", "password", "passwd"))


def _extract_url_secrets(raw_url: str) -> tuple[str, ...]:
    stripped = raw_url.strip()
    if not stripped:
        return ()
    try:
        parsed = urlsplit(stripped)
    except ValueError:
        return ()
    extracted: list[str] = []
    if parsed.password:
        extracted.append(parsed.password)
        decoded_password = unquote(parsed.password)
        if decoded_password != parsed.password:
            extracted.append(decoded_password)
    for name, value in parse_qsl(parsed.query, keep_blank_values=False):
        if _is_sensitive_query_param(name) and value.strip():
            extracted.append(value)
    return tuple(extracted)


def build_v2_model_provider(
    settings: V2ModelSettings | None = None,
    *,
    protected_paths: Sequence[Path] = (),
) -> ModelProvider | None:
    active = settings if settings is not None else V2ModelSettings()
    config = active.to_provider_config()
    if config is None:
        return None
    if not active.local_trace:
        return build_model_provider(config)
    recorder = local_trace.build_local_trace_recorder(
        "dev-",
        protected_paths=protected_paths,
        extra_secrets=(config.api_key, *_extract_url_secrets(active.model_url)),
    )
    if recorder is None:
        return build_model_provider(config)
    return local_trace.TracingModelProvider(
        build_model_provider(
            config,
            client_factory=local_trace.build_tracing_client_factory(recorder),
        ),
        recorder,
    )


def build_v2_model_config_view(
    *,
    settings: V2ModelSettings | None,
    model_configured: bool,
    model_config_hint: str | None,
    budget: ModelBudgetConfig,
    chroma_dir: str,
) -> V2ModelConfigView:
    if settings is None:
        return V2ModelConfigView(
            model_configured=model_configured,
            model_config_hint=None if model_configured else model_config_hint,
            context_tokens=budget.context_tokens,
            output_tokens=budget.output_tokens,
            input_budget_tokens=budget.input_budget_tokens,
            chroma_dir=chroma_dir,
        )
    return V2ModelConfigView(
        model_configured=model_configured,
        model_config_hint=None if model_configured else model_config_hint,
        model_provider=settings.model_provider,
        model_name=settings.model_name.strip(),
        model_url=sanitize_base_url(settings.resolved_base_url),
        supports_vision=settings.model_supports_vision,
        context_tokens=budget.context_tokens,
        output_tokens=budget.output_tokens,
        input_budget_tokens=budget.input_budget_tokens,
        chroma_dir=chroma_dir,
    )
