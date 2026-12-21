"""Domain-agnostic step state, stream classification, and tool batch execution."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from queue import SimpleQueue
from threading import Event
from time import perf_counter
from typing import Literal

from app.agent_core import storage
from app.agent_core.events import SessionEventBus
from app.agent_core.models import (
    MAX_TRUNCATION_RETRIES,
    KernelCommandError,
    ModelBudgetConfig,
    PreparedAttachment,
    ToolExecutionContext,
    ToolExecutionResult,
    ToolRegistry,
    ToolSpec,
    to_message_view,
)
from app.llm import (
    ImageBlock,
    ModelMessage,
    ModelResponse,
    TextBlock,
    ThinkingBlock,
    TokenUsage,
    ToolCallBlock,
    ToolResultBlock,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL_CONFIG_HINT = "未配置对话模型：请在后端配置对话模型提供商与密钥后重试。"
DEFAULT_APPROVAL_REQUIRED_MESSAGE = (
    "该写入操作需要用户批准后才能执行，当前阶段未授予写入权限。"
)
TRUNCATION_RETRY_INSTRUCTION = (
    "上一次回复因输出长度上限被截断，该批工具调用未执行。"
    "请缩小本批工具调用数量或参数规模后重试，不要重复输出过长批次。"
)
STEP_LIMIT_INSTRUCTION = (
    "已达到单轮工具调用上限（12 批），工具已禁用。"
    "请直接基于以上结果汇总已完成与未完成事项，不要再调用工具。"
)
STEP_LIMIT_FALLBACK_REPLY = "已达到单轮最多 12 批工具调用上限，工具已禁用。请基于已返回的工具结果核对已完成与未完成事项。"
NEAR_WINDOW_RATIO = 0.9

_HOST_ONLY_DETAIL_KEYS = frozenset(
    {
        "structured",
        "structured_json",
        "meta",
        "meta_json",
        "details_json",
        "boot_id",
        "scope_id",
        "session_id",
        "history_generation",
        "client_request_id",
        "request_hash",
        "active_task_slot",
        "active_batch_message_id",
        "next_tool_index",
        "workspace_state_hash",
        "preconditions",
    }
)
_RESERVED_DETAIL_KEYS = _HOST_ONLY_DETAIL_KEYS | frozenset(
    {
        "task_id",
        "batch_message_id",
        "step_number",
        "stage",
    }
)
_RESERVED_PROGRESS_KEYS = frozenset(
    {
        "task_id",
        "batch_message_id",
        "step_number",
        "tool_call_id",
        "tool_name",
        "call_index",
        "completion_order",
        "status",
        "stage",
        "is_error",
        "duration_ms",
    }
)


@dataclass(frozen=True)
class StreamOutcome:
    final_response: ModelResponse | None
    streamed_text_parts: tuple[str, ...]
    streamed_tool_calls: tuple[ToolCallBlock, ...]
    emitted_any_delta: bool


@dataclass(frozen=True)
class NormalizedResponse:
    persisted_blocks: tuple[dict[str, object], ...]
    tool_calls: tuple[ToolCallBlock, ...]
    has_text: bool


StepActionKind = Literal[
    "stop",
    "fail",
    "retry_overflow",
    "retry_truncation",
    "commit_final_reply",
    "execute_tool_batch",
]


@dataclass(frozen=True)
class ClassifiedStep:
    kind: StepActionKind
    error_code: str | None = None
    error_message: str | None = None
    discard_emitted_delta: bool = False
    discard_reason: str | None = None
    overflow_reason: str | None = None
    content: tuple[dict[str, object], ...] = ()
    tool_calls: tuple[ToolCallBlock, ...] = ()
    stop_reason: str = "stop"
    truncated: bool = False
    task_status: str = "completed"
    replaces_temp_message_id: str | None = None


@dataclass
class TaskLoopState:
    task_id: str
    step_count: int
    attempt_seq: int
    active_message_id: int | None
    active_attachments: tuple[PreparedAttachment, ...]
    truncation_retries: int = 0
    overflow_recoveries: int = 0
    extra_instructions: list[ModelMessage] = field(default_factory=list)
    temp_message_id: str = ""
    emitted_any_delta: bool = False

    def __post_init__(self) -> None:
        if not self.temp_message_id:
            self.temp_message_id = f"tmp_{self.task_id}_0"

    def begin_attempt(
        self, max_tool_steps: int
    ) -> tuple[str, bool, list[ModelMessage]]:
        self.temp_message_id = f"tmp_{self.task_id}_{self.attempt_seq}"
        self.attempt_seq += 1
        self.emitted_any_delta = False
        tools_disabled = self.step_count >= max_tool_steps
        instructions = list(self.extra_instructions)
        if tools_disabled:
            instructions.append(
                ModelMessage(
                    role="system",
                    content=(TextBlock(text=STEP_LIMIT_INSTRUCTION),),
                )
            )
        return self.temp_message_id, tools_disabled, instructions

    def reset_for_steering(self, message_id: int) -> None:
        self.active_message_id = message_id
        self.active_attachments = ()
        self.step_count = 0
        self.attempt_seq = 0
        self.truncation_retries = 0
        self.overflow_recoveries = 0
        self.extra_instructions = []

    def record_tool_batch_committed(self, next_step: int) -> None:
        self.step_count = next_step
        self.truncation_retries = 0
        self.overflow_recoveries = 0
        self.extra_instructions = []

    def schedule_truncation_retry(self) -> None:
        self.truncation_retries += 1
        self.extra_instructions = [
            ModelMessage(
                role="system",
                content=(TextBlock(text=TRUNCATION_RETRY_INSTRUCTION),),
            )
        ]

    def record_overflow_recovery(self) -> None:
        self.overflow_recoveries += 1


def sanitize_progress_data(
    data: Mapping[str, object] | None,
) -> tuple[str | None, dict[str, object] | None]:
    if not data:
        return None, None
    raw_summary = data.get("summary")
    summary = str(raw_summary) if raw_summary is not None else None
    details = {
        key: value
        for key, value in data.items()
        if key not in _RESERVED_PROGRESS_KEYS
        and key not in _HOST_ONLY_DETAIL_KEYS
        and key != "summary"
    }
    return summary, details or None


def sanitize_result_details(
    data: Mapping[str, object] | None,
) -> dict[str, object]:
    if not data:
        return {}
    return {
        key: value for key, value in data.items() if key not in _RESERVED_DETAIL_KEYS
    }


def _canonical_tool_call_key(call: ToolCallBlock) -> str:
    return json.dumps(
        call.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def validate_tool_call_batch(
    tool_calls: Sequence[ToolCallBlock],
    streamed_tool_calls: Sequence[ToolCallBlock],
) -> tuple[str, str] | None:
    if streamed_tool_calls:
        if len(streamed_tool_calls) != len(tool_calls):
            return (
                "stream_tool_call_mismatch",
                "模型流式工具调用与完整响应不一致，已拒绝整批执行。",
            )
        for streamed, final in zip(streamed_tool_calls, tool_calls, strict=True):
            if _canonical_tool_call_key(streamed) != _canonical_tool_call_key(final):
                return (
                    "stream_tool_call_mismatch",
                    "模型流式工具调用与完整响应不一致，已拒绝整批执行。",
                )
    seen_ids: set[str] = set()
    for call in tool_calls:
        if not call.id or not call.id.strip():
            return (
                "empty_tool_call_id",
                "模型返回了空的工具调用 ID，已拒绝整批执行。",
            )
        if call.id != call.id.strip():
            return (
                "invalid_tool_call_id",
                "模型返回了无效的工具调用 ID，已拒绝整批执行。",
            )
        if not call.name or not call.name.strip():
            return (
                "invalid_tool_call",
                "模型返回了缺少名称的工具调用，已拒绝整批执行。",
            )
        if call.id in seen_ids:
            return (
                "duplicate_tool_call_id",
                "模型在同一批返回了重复的工具调用 ID，已拒绝整批执行。",
            )
        seen_ids.add(call.id)
    return None


def normalize_response_content(
    final_response: ModelResponse,
    streamed_text_parts: Sequence[str],
) -> NormalizedResponse:
    persisted_blocks: list[dict[str, object]] = []
    tool_calls: list[ToolCallBlock] = []
    has_text = False
    for block in final_response.content:
        if isinstance(block, ThinkingBlock):
            persisted_blocks.append(block.model_dump())
        elif isinstance(block, TextBlock):
            if block.text:
                has_text = True
                persisted_blocks.append(block.model_dump())
        elif isinstance(block, ImageBlock):
            placeholder = (block.placeholder or "").strip() or "[附带图片]"
            persisted_blocks.append(
                {
                    "type": "image",
                    "mime_type": block.mime_type,
                    "placeholder": placeholder,
                }
            )
        elif isinstance(block, ToolCallBlock):
            tool_calls.append(block)
            persisted_blocks.append(block.model_dump())
        elif isinstance(block, ToolResultBlock):
            persisted_blocks.append(block.model_dump())

    if not has_text and not tool_calls and streamed_text_parts:
        fallback_text = "".join(streamed_text_parts)
        persisted_blocks.append({"type": "text", "text": fallback_text})
        has_text = True

    return NormalizedResponse(
        persisted_blocks=tuple(persisted_blocks),
        tool_calls=tuple(tool_calls),
        has_text=has_text,
    )


def is_suspected_context_overflow(
    *,
    budget: ModelBudgetConfig,
    has_text: bool,
    has_tool_activity: bool,
    usage: TokenUsage | None,
) -> bool:
    if has_text or has_tool_activity or usage is None:
        return False
    threshold = int(budget.input_budget_tokens * NEAR_WINDOW_RATIO)
    return (
        usage.input_tokens >= threshold
        or usage.input_tokens + budget.output_tokens >= budget.context_tokens
    )


def _classify_length_response(
    *,
    outcome: StreamOutcome,
    response: ModelResponse,
    normalized: NormalizedResponse,
    tools_disabled: bool,
    truncation_retries: int,
    budget: ModelBudgetConfig,
) -> ClassifiedStep:
    has_truncated_tool_call = bool(
        response.tool_calls_truncated
        or normalized.tool_calls
        or outcome.streamed_tool_calls
    )
    if is_suspected_context_overflow(
        budget=budget,
        has_text=normalized.has_text,
        has_tool_activity=has_truncated_tool_call,
        usage=response.usage,
    ):
        return ClassifiedStep(
            kind="retry_overflow",
            overflow_reason="suspected_context_overflow",
            discard_emitted_delta=outcome.emitted_any_delta,
        )
    if has_truncated_tool_call:
        discard_reason = "output_truncated" if outcome.emitted_any_delta else None
        if not tools_disabled and truncation_retries < MAX_TRUNCATION_RETRIES:
            return ClassifiedStep(
                kind="retry_truncation",
                discard_reason=discard_reason,
            )
        return ClassifiedStep(
            kind="fail",
            error_code="output_truncated",
            error_message="模型输出被长度上限截断，未执行工具调用，请缩小范围后重试。",
            discard_reason=discard_reason,
            discard_emitted_delta=False,
        )
    if not normalized.has_text:
        return ClassifiedStep(
            kind="fail",
            error_code="output_truncated",
            error_message="模型输出被长度上限截断，请重试或缩小范围。",
            discard_emitted_delta=outcome.emitted_any_delta,
        )
    return ClassifiedStep(
        kind="commit_final_reply",
        content=normalized.persisted_blocks,
        stop_reason="length",
        truncated=True,
        task_status="failed",
        error_code="output_truncated",
        error_message="模型输出被长度上限截断，请重试或缩小范围。",
    )


def classify_model_response(
    *,
    outcome: StreamOutcome,
    response: ModelResponse,
    normalized: NormalizedResponse,
    tools_disabled: bool,
    truncation_retries: int,
    budget: ModelBudgetConfig,
    temp_message_id: str,
) -> ClassifiedStep:
    if response.stop_reason == "cancelled":
        return ClassifiedStep(
            kind="stop",
            error_code="cancelled",
            error_message="任务已停止。",
            discard_emitted_delta=outcome.emitted_any_delta,
        )

    if response.stop_reason == "error":
        return ClassifiedStep(
            kind="fail",
            error_code="model_error",
            error_message="模型服务返回错误，请稍后重试。",
            discard_emitted_delta=outcome.emitted_any_delta,
        )

    if response.stop_reason == "length":
        return _classify_length_response(
            outcome=outcome,
            response=response,
            normalized=normalized,
            tools_disabled=tools_disabled,
            truncation_retries=truncation_retries,
            budget=budget,
        )

    if tools_disabled and (normalized.tool_calls or outcome.streamed_tool_calls):
        reply_blocks = [
            block
            for block in normalized.persisted_blocks
            if block.get("type") != "tool_call"
        ]
        if not normalized.has_text:
            reply_blocks.append({"type": "text", "text": STEP_LIMIT_FALLBACK_REPLY})
        return ClassifiedStep(
            kind="commit_final_reply",
            content=tuple(reply_blocks),
            stop_reason="stop",
            truncated=False,
            task_status="completed",
        )

    if response.stop_reason == "tool_use":
        if not normalized.tool_calls:
            return ClassifiedStep(
                kind="fail",
                error_code="empty_tool_calls",
                error_message="模型未返回有效的工具调用参数，请重试。",
                discard_emitted_delta=outcome.emitted_any_delta,
            )
        validation_error = validate_tool_call_batch(
            normalized.tool_calls, outcome.streamed_tool_calls
        )
        if validation_error is not None:
            error_code, error_message = validation_error
            return ClassifiedStep(
                kind="fail",
                error_code=error_code,
                error_message=error_message,
                discard_emitted_delta=outcome.emitted_any_delta,
            )
        replaces_temp = (
            temp_message_id
            if outcome.emitted_any_delta and normalized.has_text
            else None
        )
        discard_reason = (
            "replaced_by_tool_calls"
            if outcome.emitted_any_delta and not normalized.has_text
            else None
        )
        return ClassifiedStep(
            kind="execute_tool_batch",
            content=normalized.persisted_blocks,
            tool_calls=normalized.tool_calls,
            stop_reason=response.stop_reason,
            replaces_temp_message_id=replaces_temp,
            discard_reason=discard_reason,
        )

    if normalized.tool_calls or outcome.streamed_tool_calls:
        error_code = (
            "invalid_tool_stop_reason"
            if normalized.tool_calls
            else "stream_tool_call_mismatch"
        )
        error_message = (
            "模型未以 tool_use 终态结束，已拒绝执行工具调用。"
            if normalized.tool_calls
            else "模型流式工具调用与完整响应不一致，已拒绝执行。"
        )
        return ClassifiedStep(
            kind="fail",
            error_code=error_code,
            error_message=error_message,
            discard_emitted_delta=outcome.emitted_any_delta,
        )

    if response.stop_reason != "stop":
        return ClassifiedStep(
            kind="fail",
            error_code="invalid_stop_reason",
            error_message="模型返回了不支持的终态，请重试。",
            discard_emitted_delta=outcome.emitted_any_delta,
        )

    if not normalized.persisted_blocks:
        return ClassifiedStep(
            kind="fail",
            error_code="empty_model_response",
            error_message="模型未返回有效内容，请重试。",
            discard_emitted_delta=outcome.emitted_any_delta,
        )

    return ClassifiedStep(
        kind="commit_final_reply",
        content=normalized.persisted_blocks,
        stop_reason=response.stop_reason,
        truncated=False,
        task_status="completed",
    )


def build_approval_blocked_result(
    call: ToolCallBlock, message: str
) -> ToolExecutionResult:
    payload: dict[str, object] = {
        "error_code": "approval_required",
        "executed": False,
        "tool_name": call.name,
        "message": message,
    }
    return ToolExecutionResult(
        model_content=json.dumps(payload, ensure_ascii=False),
        details={"status": "approval_required", **payload},
        structured={"status": "approval_required", "executed": False},
        is_error=True,
    )


def build_tool_skipped_result(message: str) -> ToolExecutionResult:
    return ToolExecutionResult(
        model_content=message,
        details={"status": "skipped", "executed": False},
        structured={"status": "skipped", "executed": False},
        is_error=True,
    )


def build_tool_error_result(
    error_code: str, tool_name: str, message: str
) -> ToolExecutionResult:
    payload: dict[str, object] = {
        "error_code": error_code,
        "tool_name": tool_name,
        "message": message,
    }
    return ToolExecutionResult(
        model_content=json.dumps(payload, ensure_ascii=False),
        details={"status": "failed", **payload},
        structured=payload,
        is_error=True,
    )


@dataclass(frozen=True)
class _BatchRunContext:
    scope_id: str
    session_id: str
    task_id: str
    history_generation: int
    batch_message_id: int
    step_number: int


class ToolBatchRunner:
    """Executes tool batches sequentially for approvals/resumes or in parallel for reads."""

    def __init__(
        self,
        *,
        db_settings: storage.KernelDatabaseConfig,
        event_bus: SessionEventBus,
        shutdown_event: Event,
        boot_id: str,
        publish_approval_change: Callable[[storage.ApprovalChange], None],
        approval_required_message: str = DEFAULT_APPROVAL_REQUIRED_MESSAGE,
    ) -> None:
        self._db_settings = db_settings
        self._event_bus = event_bus
        self._shutdown_event = shutdown_event
        self._boot_id = boot_id
        self._publish_approval_change = publish_approval_change
        self._approval_required_message = approval_required_message

    def _emit_progress(
        self,
        ctx: _BatchRunContext,
        *,
        tool_call_id: str,
        tool_name: str,
        call_index: int,
        status: str,
        stage: str,
        completion_order: int | None = None,
        summary: str | None = None,
        details: Mapping[str, object] | None = None,
        is_error: bool = False,
        duration_ms: int | None = None,
    ) -> None:
        payload: dict[str, object] = {
            "task_id": ctx.task_id,
            "batch_message_id": ctx.batch_message_id,
            "step_number": ctx.step_number,
            "tool_call_id": tool_call_id,
            "tool_name": tool_name,
            "call_index": call_index,
            "completion_order": completion_order,
            "status": status,
            "stage": stage,
            "summary": summary,
            "details": dict(details) if details is not None else None,
            "is_error": is_error,
            "duration_ms": duration_ms,
        }
        self._event_bus.publish(
            ctx.session_id, ctx.history_generation, "tool.progress", payload
        )

    def _persist_and_publish_result(
        self,
        ctx: _BatchRunContext,
        *,
        call: ToolCallBlock,
        call_index: int,
        completion_order: int,
        result: ToolExecutionResult,
        status: str,
        stage: str,
        duration_ms: int,
    ) -> None:
        safe_details = sanitize_result_details(result.details)
        enriched_details: dict[str, object] = {
            **safe_details,
            "call_index": call_index,
            "completion_order": completion_order,
            "tool_call_id": call.id,
            "tool_name": call.name,
            "duration_ms": duration_ms,
            "is_error": result.is_error,
        }
        saved = storage.commit_tool_result_message(
            self._db_settings,
            scope_id=ctx.scope_id,
            session_id=ctx.session_id,
            task_id=ctx.task_id,
            history_generation=ctx.history_generation,
            tool_call_id=call.id,
            tool_name=call.name,
            model_content=result.model_content,
            details=enriched_details,
            structured=result.structured,
            is_error=result.is_error,
            call_index=call_index,
            completion_order=completion_order,
            batch_message_id=ctx.batch_message_id,
            duration_ms=duration_ms,
        )
        raw_summary = enriched_details.get("summary")
        self._emit_progress(
            ctx,
            tool_call_id=call.id,
            tool_name=call.name,
            call_index=call_index,
            completion_order=completion_order,
            status=status,
            stage=stage,
            summary=str(raw_summary) if raw_summary is not None else None,
            details=enriched_details,
            is_error=result.is_error,
            duration_ms=duration_ms,
        )
        if saved is not None:
            self._event_bus.publish(
                ctx.session_id,
                ctx.history_generation,
                "message.committed",
                {
                    "replaces_temp_message_id": None,
                    "message": to_message_view(saved).model_dump(mode="json"),
                },
            )

    def _persist_skipped_tail(
        self,
        ctx: _BatchRunContext,
        *,
        entries: Sequence[tuple[int, ToolCallBlock]],
        completion_seq: int,
        message: str,
    ) -> int:
        skipped = build_tool_skipped_result(message)
        for call_index, call in entries:
            completion_seq += 1
            self._persist_and_publish_result(
                ctx,
                call=call,
                call_index=call_index,
                completion_order=completion_seq,
                result=skipped,
                status="skipped",
                stage="cancelled",
                duration_ms=0,
            )
        return completion_seq

    def _invoke_tool_safely(
        self,
        ctx: _BatchRunContext,
        *,
        call: ToolCallBlock,
        call_index: int,
        spec: ToolSpec | None,
    ) -> tuple[ToolExecutionResult, int]:
        started = perf_counter()
        if spec is None:
            elapsed = round((perf_counter() - started) * 1000)
            return (
                build_tool_error_result(
                    "tool_not_found", call.name, f"未找到工具：{call.name}"
                ),
                elapsed,
            )

        def report_progress(
            stage: str, data: Mapping[str, object] | None = None
        ) -> None:
            summary, safe_details = sanitize_progress_data(data)
            self._emit_progress(
                ctx,
                tool_call_id=call.id,
                tool_name=call.name,
                call_index=call_index,
                status="progress",
                stage=stage,
                summary=summary,
                details=safe_details,
            )

        tool_ctx = ToolExecutionContext(
            scope_id=ctx.scope_id,
            session_id=ctx.session_id,
            task_id=ctx.task_id,
            history_generation=ctx.history_generation,
            tool_call_id=call.id,
            call_index=call_index,
            step_number=ctx.step_number,
            cancel_event=self._shutdown_event,
            report_progress=report_progress,
        )
        try:
            result = spec.invoke(dict(call.arguments), tool_ctx)
        except Exception as error:
            logger.warning(
                "Tool %s failed in task %s (%s)",
                call.name,
                ctx.task_id,
                type(error).__name__,
            )
            result = build_tool_error_result(
                "tool_execution_failed",
                call.name,
                "工具执行失败，请检查参数或稍后重试。",
            )
        elapsed = round((perf_counter() - started) * 1000)
        return result, elapsed

    def _is_stopped(self, ctx: _BatchRunContext) -> bool:
        return self._shutdown_event.is_set() or storage.is_task_stop_requested(
            self._db_settings, ctx.session_id, ctx.task_id
        )

    def execute_batch(
        self,
        *,
        scope_id: str,
        session_id: str,
        task_id: str,
        history_generation: int,
        batch_message_id: int,
        step_number: int,
        tool_calls: Sequence[ToolCallBlock],
        tool_registry: ToolRegistry,
        requires_approval: Callable[[ToolSpec, Mapping[str, object]], bool],
        write_policy: storage.WritePolicy | None,
        max_read_only_concurrency: int,
        start_index: int = 0,
    ) -> bool | None:
        """True on cancellation, None when durably suspended, False when complete."""
        ctx = _BatchRunContext(
            scope_id=scope_id,
            session_id=session_id,
            task_id=task_id,
            history_generation=history_generation,
            batch_message_id=batch_message_id,
            step_number=step_number,
        )
        specs = [tool_registry.get(call.name) for call in tool_calls]
        requires_sequential = start_index > 0 or any(
            spec is not None and requires_approval(spec, call.arguments)
            for spec, call in zip(specs, tool_calls, strict=True)
        )
        if requires_sequential:
            return self._execute_sequential(
                ctx,
                tool_calls=tool_calls,
                specs=specs,
                requires_approval=requires_approval,
                write_policy=write_policy,
                start_index=start_index,
            )
        return self._execute_parallel_readonly(
            ctx,
            tool_calls=tool_calls,
            specs=specs,
            max_read_only_concurrency=max_read_only_concurrency,
        )

    def _execute_sequential(
        self,
        ctx: _BatchRunContext,
        *,
        tool_calls: Sequence[ToolCallBlock],
        specs: Sequence[ToolSpec | None],
        requires_approval: Callable[[ToolSpec, Mapping[str, object]], bool],
        write_policy: storage.WritePolicy | None,
        start_index: int,
    ) -> bool | None:
        completion_seq = start_index
        skipping = False
        stopped = False
        target = storage.BatchTarget(
            ctx.scope_id,
            ctx.session_id,
            ctx.task_id,
            ctx.history_generation,
            ctx.batch_message_id,
            self._boot_id,
        )
        for offset, (call, spec) in enumerate(zip(tool_calls, specs, strict=True)):
            idx = start_index + offset
            if storage.is_task_stop_requested(
                self._db_settings, ctx.session_id, ctx.task_id
            ):
                skipping = True
                stopped = True
            if (
                not skipping
                and spec is not None
                and not spec.read_only
                and write_policy is not None
                and not self._shutdown_event.is_set()
            ):
                try:
                    change = storage.suspend_write(
                        self._db_settings, target, write_policy, idx
                    )
                except KernelCommandError:
                    raise
                except Exception:
                    self._persist_and_publish_result(
                        ctx,
                        call=call,
                        call_index=idx,
                        completion_order=idx + 1,
                        result=ToolExecutionResult(
                            "写入提案校验失败，未执行。",
                            details={"status": "failed"},
                            is_error=True,
                        ),
                        status="failed",
                        stage="failed",
                        duration_ms=0,
                    )
                    completion_seq += 1
                    skipping = True
                    continue
                if change is not None:
                    self._publish_approval_change(change)
                    return None
                skipping = True
                stopped = storage.is_task_stop_requested(
                    self._db_settings, ctx.session_id, ctx.task_id
                )
            if self._shutdown_event.is_set():
                stopped = True
            if skipping or self._shutdown_event.is_set():
                remaining = [
                    (start_index + rem_idx, tool_calls[rem_idx])
                    for rem_idx in range(offset, len(tool_calls))
                ]
                self._persist_skipped_tail(
                    ctx,
                    entries=remaining,
                    completion_seq=completion_seq,
                    message="原计划已跳过，此工具调用未执行。",
                )
                return stopped
            if spec is not None and requires_approval(spec, call.arguments):
                completion_seq += 1
                self._persist_and_publish_result(
                    ctx,
                    call=call,
                    call_index=idx,
                    completion_order=completion_seq,
                    result=build_approval_blocked_result(
                        call, self._approval_required_message
                    ),
                    status="blocked",
                    stage="approval_required",
                    duration_ms=0,
                )
                continue
            self._emit_progress(
                ctx,
                tool_call_id=call.id,
                tool_name=call.name,
                call_index=idx,
                status="started",
                stage="started",
            )
            result, elapsed = self._invoke_tool_safely(
                ctx, call=call, call_index=idx, spec=spec
            )
            completion_seq += 1
            self._persist_and_publish_result(
                ctx,
                call=call,
                call_index=idx,
                completion_order=completion_seq,
                result=result,
                status="failed" if result.is_error else "completed",
                stage="failed" if result.is_error else "completed",
                duration_ms=elapsed,
            )
        return False

    def _execute_parallel_readonly(
        self,
        ctx: _BatchRunContext,
        *,
        tool_calls: Sequence[ToolCallBlock],
        specs: Sequence[ToolSpec | None],
        max_read_only_concurrency: int,
    ) -> bool:
        # Pure read-only batch: dynamic slot refill with peak concurrency <= max_read_only_concurrency.
        # Workers push completions into a FIFO queue so completion order stays deterministic even
        # when main-thread persistence stalls.
        concurrency = min(max_read_only_concurrency, len(tool_calls))
        pending_indices = list(range(len(tool_calls)))
        completed: SimpleQueue[
            tuple[int, tuple[ToolExecutionResult, int] | BaseException]
        ] = SimpleQueue()
        in_flight_count = 0
        completion_seq = 0

        def _run_worker(idx: int, call: ToolCallBlock, spec: ToolSpec | None) -> None:
            try:
                outcome = self._invoke_tool_safely(
                    ctx, call=call, call_index=idx, spec=spec
                )
            except BaseException as error:
                completed.put((idx, error))
            else:
                completed.put((idx, outcome))

        def _submit(idx: int, pool: ThreadPoolExecutor) -> None:
            nonlocal in_flight_count
            call = tool_calls[idx]
            spec = specs[idx]
            self._emit_progress(
                ctx,
                tool_call_id=call.id,
                tool_name=call.name,
                call_index=idx,
                status="started",
                stage="started",
            )
            pool.submit(_run_worker, idx, call, spec)
            in_flight_count += 1

        with ThreadPoolExecutor(
            max_workers=concurrency, thread_name_prefix="v2-readonly-tool"
        ) as pool:
            while pending_indices and in_flight_count < concurrency:
                if self._is_stopped(ctx):
                    break
                _submit(pending_indices.pop(0), pool)

            while in_flight_count > 0:
                idx, item = completed.get()
                in_flight_count -= 1
                if isinstance(item, BaseException):
                    raise item
                result, elapsed = item
                completion_seq += 1
                self._persist_and_publish_result(
                    ctx,
                    call=tool_calls[idx],
                    call_index=idx,
                    completion_order=completion_seq,
                    result=result,
                    status="failed" if result.is_error else "completed",
                    stage="failed" if result.is_error else "completed",
                    duration_ms=elapsed,
                )
                if pending_indices and not self._is_stopped(ctx):
                    _submit(pending_indices.pop(0), pool)

        if pending_indices:
            self._persist_skipped_tail(
                ctx,
                entries=[(rem_idx, tool_calls[rem_idx]) for rem_idx in pending_indices],
                completion_seq=completion_seq,
                message="任务已停止，此工具调用未执行。",
            )
            return self._is_stopped(ctx)
        return False
