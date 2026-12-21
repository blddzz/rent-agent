from functools import partial
from typing import Annotated

from pydantic import Field, ValidationError, ValidatorFunctionWrapHandler, WrapValidator
from pydantic_core import PydanticCustomError

MIN_CONTEXT_TOKENS = 6500
MAX_CONTEXT_TOKENS = 1_000_000
MIN_OUTPUT_TOKENS = 120
MAX_OUTPUT_TOKENS = 16_384
MIN_INPUT_BUDGET_TOKENS = 5300


def _validate_token_range(
    value: object,
    handler: ValidatorFunctionWrapHandler,
    *,
    label: str,
    minimum: int,
    maximum: int,
) -> int:
    try:
        return handler(value)
    except ValidationError:
        raise PydanticCustomError(
            "invalid_token_count",
            "{label}须为 {minimum} 至 {maximum} 之间的整数。",
            {"label": label, "minimum": minimum, "maximum": maximum},
        ) from None


ContextTokens = Annotated[
    int,
    Field(ge=MIN_CONTEXT_TOKENS, le=MAX_CONTEXT_TOKENS),
    WrapValidator(
        partial(
            _validate_token_range,
            label="上下文预算",
            minimum=MIN_CONTEXT_TOKENS,
            maximum=MAX_CONTEXT_TOKENS,
        )
    ),
]
OutputTokens = Annotated[
    int,
    Field(ge=MIN_OUTPUT_TOKENS, le=MAX_OUTPUT_TOKENS),
    WrapValidator(
        partial(
            _validate_token_range,
            label="回复输出预留",
            minimum=MIN_OUTPUT_TOKENS,
            maximum=MAX_OUTPUT_TOKENS,
        )
    ),
]


def validate_input_budget(context_tokens: int, output_tokens: int) -> None:
    if context_tokens - output_tokens < MIN_INPUT_BUDGET_TOKENS:
        raise PydanticCustomError(
            "input_budget_too_small",
            "输入预算（上下文预算减去回复输出预留）至少需要 {minimum} Token。",
            {"minimum": MIN_INPUT_BUDGET_TOKENS},
        )
