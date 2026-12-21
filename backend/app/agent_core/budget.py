"""Pure estimates for model input. Only main-loop calls supply a main identity."""

from collections.abc import Sequence
from hashlib import sha256

from pydantic import BaseModel, ConfigDict, Field

from app.agent_core.models import ModelBudgetConfig, StoredMessageRecord
from app.llm import (
    ImageBlock,
    ModelMessage,
    ModelProvider,
    ModelRequest,
    ProviderConfig,
    ProviderName,
    TokenUsage,
)


class MainRequestIdentity(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    protocol: ProviderName
    model: str = Field(min_length=1)
    history_generation: int = Field(ge=0)
    compaction_id: int | None = None


class InputCalibration(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    main: MainRequestIdentity
    message_count: int = Field(ge=0)
    prefix_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    input_tokens: int = Field(gt=0)


def _prefix_digest(request: ModelRequest, count: int) -> str:
    # Cache breakpoints can move on append without changing the model input.
    # Keep schema/argument order, image bytes and cache namespace in the hash.
    prefix = request.model_copy(update={"messages": request.messages[:count]})
    payload = prefix.model_dump_json(
        exclude={"messages": {"__all__": {"cache_breakpoint"}}}
    )
    return sha256(payload.encode()).hexdigest()


def capture_calibration(
    request: ModelRequest, usage: TokenUsage | None, *, main: MainRequestIdentity | None
) -> InputCalibration | None:
    """Replace the previous main measurement even when usage is missing.

    Pass None for independent summary/evidence calls. Never use their returned
    value to update the session's main measurement.
    """
    if main is None or usage is None or usage.input_tokens <= 0:
        return None
    count = len(request.messages)
    return InputCalibration(
        main=main,
        message_count=count,
        prefix_digest=_prefix_digest(request, count),
        input_tokens=usage.input_tokens,
    )


def _text_tokens(text: str) -> int:
    # Allow three ASCII letters/spaces per token, one per digit or delimiter,
    # and two per non-ASCII character. This is a heuristic, not a tokenizer.
    units = 0
    for char in text:
        if not char.isascii():
            units += 6
        elif char.isalpha() or char == " ":
            units += 1
        else:
            units += 3
    return (units + 2) // 3


def estimate_message_tokens(message: ModelMessage) -> int:
    """Include role framing and block structure, without charging base64 as text."""
    tokens = 8
    for block in message.content:
        if isinstance(block, ImageBlock):
            # No pixel dimensions in ImageBlock. Reserve a flat allowance per image.
            if block.data_base64:
                tokens += 2048
            tokens += _text_tokens(block.model_dump_json(exclude={"data_base64"}))
        else:
            tokens += _text_tokens(block.model_dump_json(exclude_none=True))
    return tokens


def estimate_input_tokens(
    request: ModelRequest,
    *,
    main: MainRequestIdentity | None = None,
    calibration: InputCalibration | None = None,
) -> int:
    """Use normalized input (already including cache reads/writes) plus the suffix."""
    if (
        calibration is not None
        and main == calibration.main
        and calibration.message_count <= len(request.messages)
        and calibration.prefix_digest
        == _prefix_digest(request, calibration.message_count)
    ):
        return calibration.input_tokens + sum(
            map(estimate_message_tokens, request.messages[calibration.message_count :])
        )
    overhead = 12 + sum(
        8 + _text_tokens(tool.model_dump_json()) for tool in request.tools
    )
    return overhead + sum(map(estimate_message_tokens, request.messages))


def should_compact(input_tokens: int, budget: ModelBudgetConfig) -> bool:
    return input_tokens * 100 > budget.input_budget_tokens * 85


def exceeds_budget(input_tokens: int, budget: ModelBudgetConfig) -> bool:
    return input_tokens > budget.input_budget_tokens


class MainMeasurement(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    estimate: int = Field(ge=0)
    calibration: InputCalibration | None


def session_cache_key(scope_id: str, session_id: str) -> str:
    return sha256(f"{len(scope_id)}:{scope_id}{session_id}".encode()).hexdigest()


def main_identity(
    provider: ModelProvider, generation: int, compaction_id: int | None
) -> MainRequestIdentity | None:
    config = getattr(provider, "config", None)
    if not isinstance(config, ProviderConfig) or not config.model.strip():
        return None
    return MainRequestIdentity(
        protocol=config.provider,
        model=sha256(config.model.encode()).hexdigest(),
        history_generation=generation,
        compaction_id=compaction_id,
    )


def read_measurement(meta: object) -> MainMeasurement | None:
    if isinstance(meta, dict) and "main_measurement" in meta:
        try:
            return MainMeasurement.model_validate(meta["main_measurement"])
        except ValueError:
            return None
    return None


def latest_calibration(
    history: Sequence[StoredMessageRecord],
) -> InputCalibration | None:
    for row in reversed(history):
        if row.role == "assistant":
            measurement = read_measurement(row.meta)
            return measurement.calibration if measurement else None
    return None
