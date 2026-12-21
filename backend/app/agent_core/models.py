"""Public DTOs, internal records, error types, and minimal kernel extension interfaces."""

import base64
import binascii
import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from threading import Event
from typing import Annotated, Literal, Protocol

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from app.llm import (
    ContentBlock,
    ImageBlock,
    ModelMessage,
    TextBlock,
    ThinkingBlock,
    TokenUsage,
    ToolCallBlock,
    ToolDefinition,
    ToolResultBlock,
)

MessageRole = Literal["user", "assistant", "tool_result"]
MessageKind = Literal["prompt", "steer", "revise", "assistant", "tool_result"]
TaskStatus = Literal[
    "running",
    "waiting_approval",
    "completed",
    "stopped",
    "failed",
    "interrupted",
]
ACTIVE_TASK_STATUSES = frozenset({"running", "waiting_approval"})
ApprovalStatus = Literal[
    "pending",
    "executing",
    "completed",
    "failed",
    "interrupted",
    "rejected",
    "cancelled",
]
InboxStatus = Literal["queued", "consumed", "cancelled"]
SessionEventType = Literal[
    "task.updated",
    "message.delta",
    "message.committed",
    "message.discarded",
    "sync_required",
    "approval.updated",
    "inbox.updated",
    "compaction.updated",
    "tool.progress",
]

DEFAULT_CONTEXT_TOKENS = 128_000
MIN_CONTEXT_TOKENS = 16_000
MAX_CONTEXT_TOKENS = 1_000_000
DEFAULT_OUTPUT_TOKENS = 4_096
MIN_OUTPUT_TOKENS = 120
MAX_OUTPUT_TOKENS = 16_384
MIN_INPUT_BUDGET_TOKENS = 12_000
MAX_ATTACHMENTS_PER_MESSAGE = 4
MAX_ATTACHMENT_BYTES = 5 * 1024 * 1024
MAX_MESSAGE_TEXT_LENGTH = 16_000
MAX_CLIENT_REQUEST_ID_LENGTH = 128
MAX_TOOL_STEPS = 12
MAX_READ_ONLY_CONCURRENCY = 4
MAX_TRUNCATION_RETRIES = 1
MAX_OVERFLOW_RECOVERIES = 1

_IMAGE_MIME_PATTERN = re.compile(r"^image/[a-zA-Z0-9.+-]+$")
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f\[\]]+")

SessionTitle = Annotated[str, StringConstraints(strip_whitespace=True, max_length=120)]
ClientRequestId = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=MAX_CLIENT_REQUEST_ID_LENGTH
    ),
]


class KernelCommandError(RuntimeError):
    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        extra: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.extra = dict(extra) if extra else {}


@dataclass(frozen=True)
class ModelBudgetConfig:
    context_tokens: int = DEFAULT_CONTEXT_TOKENS
    output_tokens: int = DEFAULT_OUTPUT_TOKENS

    def __post_init__(self) -> None:
        if not (MIN_CONTEXT_TOKENS <= self.context_tokens <= MAX_CONTEXT_TOKENS):
            raise ValueError(
                f"context_tokens must be between {MIN_CONTEXT_TOKENS} and {MAX_CONTEXT_TOKENS}"
            )
        if not (MIN_OUTPUT_TOKENS <= self.output_tokens <= MAX_OUTPUT_TOKENS):
            raise ValueError(
                f"output_tokens must be between {MIN_OUTPUT_TOKENS} and {MAX_OUTPUT_TOKENS}"
            )
        if self.input_budget_tokens < MIN_INPUT_BUDGET_TOKENS:
            raise ValueError(
                f"input_budget_tokens must be at least {MIN_INPUT_BUDGET_TOKENS}"
            )

    @property
    def input_budget_tokens(self) -> int:
        return self.context_tokens - self.output_tokens


def _sanitize_filename(name: str) -> str:
    base = Path(name.replace("\\", "/")).name.strip()
    cleaned = _CONTROL_CHARS.sub("", base)
    return cleaned[:120] or "image"


class MessageAttachmentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str = Field(min_length=1, max_length=200)
    mime_type: str = Field(min_length=6, max_length=64)
    data_base64: str = Field(min_length=1)

    @field_validator("mime_type")
    @classmethod
    def validate_image_mime(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not _IMAGE_MIME_PATTERN.fullmatch(normalized):
            raise ValueError("附件 mime_type 必须为有效的 image/* 类型。")
        return normalized

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, value: str) -> str:
        cleaned = _sanitize_filename(value)
        if not cleaned:
            raise ValueError("附件文件名无效。")
        return cleaned

    @field_validator("data_base64")
    @classmethod
    def validate_base64(cls, value: str) -> str:
        compact = "".join(value.split())
        try:
            raw = base64.b64decode(compact, validate=True)
        except (binascii.Error, ValueError) as error:
            raise ValueError("图片附件不是有效的 Base64 数据。") from error
        if not raw:
            raise ValueError("图片附件不能为空。")
        if len(raw) > MAX_ATTACHMENT_BYTES:
            raise ValueError("单张图片附件不能超过 5 MiB。")
        return compact


@dataclass(frozen=True)
class PreparedAttachment:
    """In-memory attachment carrier; never persisted with raw base64."""

    filename: str
    mime_type: str
    size_bytes: int
    sha256: str
    placeholder: str
    data_base64: str

    def to_meta_dict(self) -> dict[str, object]:
        return {
            "filename": self.filename,
            "mime_type": self.mime_type,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "placeholder": self.placeholder,
        }

    def to_persisted_block(self) -> dict[str, object]:
        return {
            "type": "image",
            "mime_type": self.mime_type,
            "placeholder": self.placeholder,
        }

    def to_ephemeral_image_block(self) -> ImageBlock:
        return ImageBlock(
            mime_type=self.mime_type,
            data_base64=self.data_base64,
            placeholder=self.placeholder,
        )


def format_attachment_placeholder(filenames: Sequence[str]) -> str:
    joined = "、".join(filenames)
    return f"[附带 {len(filenames)} 张图片：{joined}]"


def prepare_attachments(
    items: Sequence[MessageAttachmentInput | Mapping[str, object]],
) -> tuple[PreparedAttachment, ...]:
    if len(items) > MAX_ATTACHMENTS_PER_MESSAGE:
        raise KernelCommandError(
            422,
            "too_many_attachments",
            f"单条消息最多支持 {MAX_ATTACHMENTS_PER_MESSAGE} 张图片。",
        )
    validated = [
        item
        if isinstance(item, MessageAttachmentInput)
        else MessageAttachmentInput.model_validate(item)
        for item in items
    ]
    if not validated:
        return ()
    placeholder = format_attachment_placeholder([item.filename for item in validated])
    prepared: list[PreparedAttachment] = []
    for item in validated:
        raw = base64.b64decode(item.data_base64, validate=True)
        digest = hashlib.sha256(raw).hexdigest()
        prepared.append(
            PreparedAttachment(
                filename=item.filename,
                mime_type=item.mime_type,
                size_bytes=len(raw),
                sha256=digest,
                placeholder=placeholder,
                data_base64=item.data_base64,
            )
        )
    return tuple(prepared)


def compute_request_hash(text: str, attachments: Sequence[PreparedAttachment]) -> str:
    payload = {
        "text": text.strip(),
        "attachments": [
            {
                "filename": item.filename,
                "mime_type": item.mime_type,
                "size_bytes": item.size_bytes,
                "sha256": item.sha256,
            }
            for item in attachments
        ],
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class CreateSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: SessionTitle = ""


class RenameSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: SessionTitle


class SendMessageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    client_request_id: ClientRequestId
    history_generation: int = Field(strict=True, ge=0)
    text: str = Field(default="", max_length=MAX_MESSAGE_TEXT_LENGTH)
    attachments: list[MessageAttachmentInput] = Field(
        default_factory=list, max_length=MAX_ATTACHMENTS_PER_MESSAGE
    )

    @model_validator(mode="after")
    def require_text_or_attachment(self) -> "SendMessageRequest":
        if not self.text.strip() and not self.attachments:
            raise ValueError("消息文本和图片附件不能同时为空。")
        return self


class PublicThinkingBlock(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["thinking"] = "thinking"
    text: str


class PublicImageBlock(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["image"] = "image"
    mime_type: str
    placeholder: str


PublicContentBlock = (
    TextBlock | PublicThinkingBlock | PublicImageBlock | ToolCallBlock | ToolResultBlock
)


class MessageAttachmentView(BaseModel):
    model_config = ConfigDict(frozen=True)

    filename: str
    mime_type: str
    size_bytes: int
    placeholder: str


class EventCursorView(BaseModel):
    model_config = ConfigDict(frozen=True)

    buffer_instance_id: str
    seq: int = Field(ge=0)


class SessionSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    workspace_id: str
    title: str
    archived: bool
    history_generation: int
    compaction_count: int = 0
    created_at: datetime
    updated_at: datetime


class TaskView(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    session_id: str
    client_request_id: str
    history_generation: int
    status: TaskStatus
    step_count: int
    stop_requested: bool
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class InterruptedTaskView(BaseModel):
    """Safe public summary when a session's latest round was interrupted."""

    model_config = ConfigDict(frozen=True)

    id: str
    status: Literal["interrupted"] = "interrupted"
    error_code: str | None = None
    error_message: str | None = None
    updated_at: datetime


class MessageView(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int
    session_id: str
    task_id: str | None = None
    role: MessageRole
    kind: MessageKind
    content: list[PublicContentBlock]
    details: dict[str, object] | None = None
    attachments: list[MessageAttachmentView] = Field(default_factory=list)
    usage: TokenUsage | None = None
    stop_reason: str | None = None
    truncated: bool = False
    created_at: datetime


class ApprovalView(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    session_id: str
    workspace_id: str
    task_id: str
    tool_call_id: str
    tool_name: str
    title: str
    summary: str
    arguments: dict[str, object]
    preview: dict[str, object] | None = None
    status: ApprovalStatus
    result: dict[str, object] | None = None
    trigger_message_id: int | None = None
    created_at: datetime
    resolved_at: datetime | None = None


class InboxItemView(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int
    session_id: str
    task_id: str
    client_request_id: str
    text: str
    status: InboxStatus
    consumed_message_id: int | None = None
    created_at: datetime
    consumed_at: datetime | None = None


class CompactionSummaryView(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int
    first_kept_message_id: int
    summary_text: str
    usage: TokenUsage | None = None
    created_at: datetime


class ContextMetricsView(BaseModel):
    model_config = ConfigDict(frozen=True)

    context_tokens: int
    output_tokens: int
    input_budget_tokens: int
    estimated_input_tokens: int | None = None
    latest_input_tokens: int | None = None
    latest_output_tokens: int | None = None
    latest_total_tokens: int | None = None
    total_usage: TokenUsage | None = None
    compaction_usage: TokenUsage | None = None
    compaction_count: int = 0


class SessionView(BaseModel):
    model_config = ConfigDict(frozen=True)

    session: SessionSummary
    messages: list[MessageView]
    has_more: bool
    next_before_message_id: int | None = None
    active_task: TaskView | None = None
    last_interrupted_task: InterruptedTaskView | None = None
    pending_approval: ApprovalView | None = None
    approval_history: list[ApprovalView] = Field(default_factory=list)
    inbox_items: list[InboxItemView] = Field(default_factory=list)
    compaction_summary: CompactionSummaryView | None = None
    context_metrics: ContextMetricsView
    history_generation: int
    event_cursor: EventCursorView
    model_configured: bool
    model_config_hint: str | None = None


class SendMessageResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    accepted: Literal[True] = True
    deduplicated: bool
    history_generation: int
    task: TaskView
    user_message: MessageView
    event_cursor: EventCursorView


class SessionEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    event_id: str
    buffer_instance_id: str
    seq: int = Field(ge=0)
    session_id: str
    history_generation: int
    type: SessionEventType
    payload: dict[str, object]


@dataclass(frozen=True)
class StoredMessageRecord:
    """Internal message row containing fields never sent blindly to client or model."""

    id: int
    session_id: str
    task_id: str | None
    role: MessageRole
    kind: MessageKind
    content: list[dict[str, object]]
    details: dict[str, object] | None
    structured: dict[str, object] | None
    usage: TokenUsage | None
    meta: dict[str, object] | None
    created_at: datetime


def to_public_content_blocks(
    raw_blocks: Sequence[Mapping[str, object]],
) -> list[PublicContentBlock]:
    blocks: list[PublicContentBlock] = []
    for item in raw_blocks:
        kind = item.get("type")
        if kind == "text":
            blocks.append(TextBlock(text=str(item.get("text", ""))))
        elif kind == "thinking":
            blocks.append(PublicThinkingBlock(text=str(item.get("text", ""))))
        elif kind == "image":
            blocks.append(
                PublicImageBlock(
                    mime_type=str(item.get("mime_type", "image/octet-stream")),
                    placeholder=str(item.get("placeholder", "[附带图片]")),
                )
            )
        elif kind == "tool_call":
            raw_args = item.get("arguments")
            blocks.append(
                ToolCallBlock(
                    id=str(item.get("id", "")),
                    name=str(item.get("name", "")),
                    arguments=dict(raw_args) if isinstance(raw_args, Mapping) else {},
                )
            )
        elif kind == "tool_result":
            blocks.append(
                ToolResultBlock(
                    tool_call_id=str(item.get("tool_call_id", "")),
                    name=str(item.get("name", "")),
                    content=str(item.get("content", "")),
                    is_error=bool(item.get("is_error", False)),
                )
            )
    return blocks


def to_public_attachments(
    meta: Mapping[str, object] | None,
) -> list[MessageAttachmentView]:
    if not isinstance(meta, Mapping):
        return []
    raw_items = meta.get("attachments")
    if not isinstance(raw_items, list):
        return []
    result: list[MessageAttachmentView] = []
    for item in raw_items:
        if not isinstance(item, Mapping):
            continue
        result.append(
            MessageAttachmentView(
                filename=str(item.get("filename", "image")),
                mime_type=str(item.get("mime_type", "image/octet-stream")),
                size_bytes=int(str(item.get("size_bytes", 0))),
                placeholder=str(item.get("placeholder", "[附带图片]")),
            )
        )
    return result


def to_message_view(record: StoredMessageRecord) -> MessageView:
    stop_reason = None
    truncated = False
    if isinstance(record.meta, Mapping):
        raw_stop = record.meta.get("stop_reason")
        stop_reason = str(raw_stop) if raw_stop is not None else None
        truncated = bool(record.meta.get("truncated", False))
    return MessageView(
        id=record.id,
        session_id=record.session_id,
        task_id=record.task_id,
        role=record.role,
        kind=record.kind,
        content=to_public_content_blocks(record.content),
        details=dict(record.details) if record.details is not None else None,
        attachments=to_public_attachments(record.meta),
        usage=record.usage,
        stop_reason=stop_reason,
        truncated=truncated,
        created_at=record.created_at,
    )


def build_model_messages(
    history: Sequence[StoredMessageRecord],
    *,
    current_message_id: int | None = None,
    ephemeral_attachments: Sequence[PreparedAttachment] = (),
) -> tuple[ModelMessage, ...]:
    """Project internal rows to strict whitelist ModelMessage values.

    Only the active inference message receives ephemeral ImageBlock.data_base64;
    persisted historical image blocks always degrade to placeholder TextBlock.
    Consecutive tool_result records following an assistant tool_call message are
    reordered to match the original tool_call order while keeping DB rows in
    actual completion order.
    """
    messages: list[ModelMessage] = []
    expected_call_order: dict[str, int] | None = None
    pending_tool_results: list[tuple[int, str, ModelMessage]] = []

    def _flush_tool_results() -> None:
        nonlocal pending_tool_results, expected_call_order
        if not pending_tool_results:
            return
        if expected_call_order is not None:
            order = expected_call_order
            fallback = len(order)
            pending_tool_results.sort(
                key=lambda item: (order.get(item[1], fallback), item[0])
            )
        messages.extend(item[2] for item in pending_tool_results)
        pending_tool_results = []
        expected_call_order = None

    for record in history:
        blocks: list[ContentBlock] = []
        seen_placeholders: set[str] = set()
        for item in record.content:
            kind = item.get("type")
            if kind == "text":
                blocks.append(TextBlock(text=str(item.get("text", ""))))
            elif kind == "thinking":
                raw_sig = item.get("signature")
                blocks.append(
                    ThinkingBlock(
                        text=str(item.get("text", "")),
                        signature=str(raw_sig) if raw_sig is not None else None,
                    )
                )
            elif kind == "image":
                placeholder = str(item.get("placeholder", "[附带图片]"))
                if (
                    current_message_id is not None
                    and record.id == current_message_id
                    and ephemeral_attachments
                ):
                    continue
                if placeholder not in seen_placeholders:
                    seen_placeholders.add(placeholder)
                    blocks.append(TextBlock(text=placeholder))
            elif kind == "tool_call":
                raw_args = item.get("arguments")
                blocks.append(
                    ToolCallBlock(
                        id=str(item.get("id", "")),
                        name=str(item.get("name", "")),
                        arguments=dict(raw_args)
                        if isinstance(raw_args, Mapping)
                        else {},
                    )
                )
            elif kind == "tool_result":
                blocks.append(
                    ToolResultBlock(
                        tool_call_id=str(item.get("tool_call_id", "")),
                        name=str(item.get("name", "")),
                        content=str(item.get("content", "")),
                        is_error=bool(item.get("is_error", False)),
                    )
                )

        if (
            current_message_id is not None
            and record.id == current_message_id
            and ephemeral_attachments
        ):
            blocks.extend(
                attachment.to_ephemeral_image_block()
                for attachment in ephemeral_attachments
            )

        if not blocks:
            continue

        if record.role == "tool_result":
            first_call_id = next(
                (b.tool_call_id for b in blocks if isinstance(b, ToolResultBlock)),
                "",
            )
            if expected_call_order is not None and len(blocks) > 1:
                order = expected_call_order
                fallback = len(order)
                blocks.sort(
                    key=lambda b: (
                        order.get(b.tool_call_id, fallback)
                        if isinstance(b, ToolResultBlock)
                        else fallback
                    )
                )
            pending_tool_results.append(
                (
                    record.id,
                    first_call_id,
                    ModelMessage(role="tool", content=tuple(blocks)),
                )
            )
            continue

        _flush_tool_results()
        model_msg = ModelMessage(role=record.role, content=tuple(blocks))
        messages.append(model_msg)
        if record.role == "assistant":
            call_ids = [b.id for b in blocks if isinstance(b, ToolCallBlock)]
            if call_ids:
                expected_call_order = {
                    call_id: idx for idx, call_id in enumerate(call_ids)
                }

    _flush_tool_results()
    return tuple(messages)


# --- Minimal public tool & policy extension interfaces ---


@dataclass(frozen=True)
class ToolExecutionResult:
    """Three-channel tool result: model text, public UI details, host structured data."""

    model_content: str
    details: dict[str, object] | None = None
    structured: dict[str, object] | None = None
    is_error: bool = False
    # False after partial success, reduced authorization or changed execution premises.
    continue_batch: bool = True
    # True only when the adapter rolled back recoverable errors itself and returned a final failed receipt.
    commit_failure_receipt: bool = False


@dataclass(frozen=True)
class ToolExecutionContext:
    """Per-invocation runtime context passed to contextual tool handlers."""

    scope_id: str
    session_id: str
    task_id: str
    history_generation: int
    tool_call_id: str
    call_index: int
    step_number: int
    cancel_event: Event
    report_progress: Callable[[str, Mapping[str, object] | None], None]


def _context_required_handler(_args: dict[str, object]) -> ToolExecutionResult:
    raise RuntimeError("This tool requires a ToolExecutionContext to run.")


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, object]
    read_only: bool
    handler: Callable[[dict[str, object]], ToolExecutionResult]
    contextual_handler: (
        Callable[[dict[str, object], ToolExecutionContext], ToolExecutionResult] | None
    ) = None

    @classmethod
    def with_context(
        cls,
        *,
        name: str,
        description: str,
        input_schema: dict[str, object],
        read_only: bool,
        contextual_handler: Callable[
            [dict[str, object], ToolExecutionContext], ToolExecutionResult
        ],
    ) -> "ToolSpec":
        return cls(
            name=name,
            description=description,
            input_schema=input_schema,
            read_only=read_only,
            handler=_context_required_handler,
            contextual_handler=contextual_handler,
        )

    def invoke(
        self,
        arguments: dict[str, object],
        context: ToolExecutionContext | None = None,
    ) -> ToolExecutionResult:
        if self.contextual_handler is not None:
            if context is None:
                raise RuntimeError(
                    f"Tool {self.name!r} requires a ToolExecutionContext."
                )
            return self.contextual_handler(arguments, context)
        return self.handler(arguments)

    def to_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            input_schema=self.input_schema,
        )


@dataclass
class ToolRegistry:
    _tools: dict[str, ToolSpec] = field(default_factory=dict)

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Tool already registered: {spec.name}")
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def list_specs(self) -> tuple[ToolSpec, ...]:
        return tuple(self._tools.values())

    def definitions(self) -> tuple[ToolDefinition, ...]:
        return tuple(spec.to_definition() for spec in self._tools.values())


@dataclass(frozen=True)
class ContextRecoveryOutcome:
    recovered: bool
    reason: str | None = None
    message: str | None = None


class ContextPolicy(Protocol):
    def assemble_messages(
        self,
        scope_id: str,
        history: Sequence[StoredMessageRecord],
        *,
        current_message_id: int | None = None,
        ephemeral_attachments: Sequence[PreparedAttachment] = (),
    ) -> tuple[ModelMessage, ...]: ...


class ApprovalPolicy(Protocol):
    def requires_approval(
        self, tool: ToolSpec, arguments: Mapping[str, object]
    ) -> bool: ...


class CompactionPolicy(Protocol):
    def should_compact(
        self,
        history: Sequence[StoredMessageRecord],
        budget: ModelBudgetConfig,
        latest_input_tokens: int | None,
    ) -> bool: ...


class BudgetCompactor(Protocol):
    def compact_if_possible(
        self,
        *,
        scope_id: str,
        session_id: str,
        task_id: str,
        history_generation: int,
        history: Sequence[StoredMessageRecord],
        budget: ModelBudgetConfig,
        estimated_input_tokens: int,
    ) -> bool:
        """Return True only after committing a new summary and history anchor."""
        ...


class ContextRecoveryPolicy(Protocol):
    def recover_context_overflow(
        self,
        *,
        scope_id: str,
        session_id: str,
        task_id: str,
        history_generation: int,
        budget: ModelBudgetConfig,
        reason: Literal["context_window_exceeded", "suspected_context_overflow"],
        usage: TokenUsage | None,
        attempt: int,
    ) -> ContextRecoveryOutcome: ...
