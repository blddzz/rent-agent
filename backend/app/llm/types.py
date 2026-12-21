from collections.abc import Iterable, Iterator
from threading import Event
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["system", "user", "assistant", "tool"]
StopReason = Literal["stop", "tool_use", "length", "error", "cancelled"]
ProviderName = Literal["openai", "responses", "anthropic"]


class TextBlock(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["text"] = "text"
    text: str


class ThinkingBlock(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["thinking"] = "thinking"
    text: str
    signature: str | None = None


class ImageBlock(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["image"] = "image"
    mime_type: str
    data_base64: str | None = None
    placeholder: str | None = None


class ToolCallBlock(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["tool_call"] = "tool_call"
    id: str
    name: str
    arguments: dict[str, object] = Field(default_factory=dict)


class ToolResultBlock(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["tool_result"] = "tool_result"
    tool_call_id: str
    name: str
    content: str
    is_error: bool = False


ContentBlock = TextBlock | ThinkingBlock | ImageBlock | ToolCallBlock | ToolResultBlock


class ModelMessage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Role
    content: tuple[ContentBlock, ...]
    cache_breakpoint: bool = False


class ToolDefinition(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    description: str
    input_schema: dict[str, object]


class TokenUsage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    cache_read_tokens: int | None = Field(default=None, ge=0)
    cache_write_tokens: int | None = Field(default=None, ge=0)


def sum_token_usage(usages: Iterable[TokenUsage]) -> TokenUsage | None:
    items = list(usages)
    if not items:
        return None
    cache_reads = [
        u.cache_read_tokens for u in items if u.cache_read_tokens is not None
    ]
    cache_writes = [
        u.cache_write_tokens for u in items if u.cache_write_tokens is not None
    ]
    return TokenUsage(
        input_tokens=sum(u.input_tokens for u in items),
        output_tokens=sum(u.output_tokens for u in items),
        total_tokens=sum(u.total_tokens for u in items),
        cache_read_tokens=sum(cache_reads) if cache_reads else None,
        cache_write_tokens=sum(cache_writes) if cache_writes else None,
    )


class ModelRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    messages: tuple[ModelMessage, ...]
    tools: tuple[ToolDefinition, ...] = ()
    max_output_tokens: int = Field(default=4096, ge=1)
    cache_key: str | None = None
    tool_choice: Literal["auto", "none", "required"] | None = None
    parallel_tool_calls: bool | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)


class ModelResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    content: tuple[ContentBlock, ...]
    stop_reason: StopReason
    usage: TokenUsage | None = None
    provider_model: str | None = None
    raw_stop_reason: str | None = None
    tool_calls_truncated: bool = False


class TextDeltaEvent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["text_delta"] = "text_delta"
    text: str


class ThinkingDeltaEvent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["thinking_delta"] = "thinking_delta"
    text: str
    signature: str | None = None


class ToolCallEvent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["tool_call"] = "tool_call"
    call: ToolCallBlock


class ResponseCompletedEvent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["completed"] = "completed"
    response: ModelResponse


ModelStreamEvent = (
    TextDeltaEvent | ThinkingDeltaEvent | ToolCallEvent | ResponseCompletedEvent
)


class ModelProtocolError(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        status: int | None = None,
        raw_reason: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.status = status
        self.raw_reason = raw_reason


class ModelProvider(Protocol):
    def generate(self, request: ModelRequest) -> ModelResponse: ...

    def stream(
        self, request: ModelRequest, *, cancel_event: Event | None = None
    ) -> Iterator[ModelStreamEvent]: ...
