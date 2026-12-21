"""Generic Agent kernel orchestrating short-request submission and async streaming."""

import logging
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Event
from time import monotonic, sleep
from uuid import uuid4

from app.agent_core import budget as context_budget
from app.agent_core import compaction as context_compaction
from app.agent_core import storage
from app.agent_core.commands import SteeringReceipt, TaskCommandReceipt
from app.agent_core.events import SessionEventBus
from app.agent_core.execution import (
    DEFAULT_APPROVAL_REQUIRED_MESSAGE,
    DEFAULT_MODEL_CONFIG_HINT,
    ClassifiedStep,
    StreamOutcome,
    TaskLoopState,
    ToolBatchRunner,
    classify_model_response,
    normalize_response_content,
    sanitize_result_details,
)
from app.agent_core.models import (
    MAX_OVERFLOW_RECOVERIES,
    MAX_READ_ONLY_CONCURRENCY,
    MAX_TOOL_STEPS,
    ApprovalPolicy,
    ApprovalView,
    BudgetCompactor,
    CompactionPolicy,
    ContextMetricsView,
    ContextPolicy,
    ContextRecoveryPolicy,
    EventCursorView,
    KernelCommandError,
    MessageAttachmentInput,
    ModelBudgetConfig,
    PreparedAttachment,
    SendMessageResponse,
    SessionEventType,
    SessionSummary,
    SessionView,
    StoredMessageRecord,
    ToolRegistry,
    ToolSpec,
    compute_request_hash,
    prepare_attachments,
    to_message_view,
)
from app.agent_core.rewind import RewindCommand, RewindPreview, RewindReceipt
from app.llm import (
    ModelMessage,
    ModelProtocolError,
    ModelProvider,
    ModelRequest,
    ModelResponse,
    ResponseCompletedEvent,
    TextDeltaEvent,
    TokenUsage,
    ToolCallBlock,
    ToolCallEvent,
    sum_token_usage,
)

logger = logging.getLogger(__name__)
Dispatcher = Callable[[Callable[[], None]], None]


@dataclass(frozen=True)
class _PreparedStep:
    request: ModelRequest
    active_compaction_id: int | None
    identity: context_budget.MainRequestIdentity | None
    estimate: int
    full_history: Sequence[StoredMessageRecord]
    kept_history: Sequence[StoredMessageRecord]


class AgentKernel:
    def __init__(
        self,
        *,
        db_settings: storage.KernelDatabaseConfig,
        model_provider: ModelProvider | None = None,
        event_bus: SessionEventBus | None = None,
        boot_id: str | None = None,
        budget: ModelBudgetConfig | None = None,
        model_config_hint: str = DEFAULT_MODEL_CONFIG_HINT,
        approval_required_message: str = DEFAULT_APPROVAL_REQUIRED_MESSAGE,
        tool_registry: ToolRegistry | None = None,
        context_policy: ContextPolicy | None = None,
        approval_policy: ApprovalPolicy | None = None,
        write_policy: storage.WritePolicy | None = None,
        compaction_policy: CompactionPolicy | None = None,
        budget_compactor: BudgetCompactor | None = None,
        context_recovery_policy: ContextRecoveryPolicy | None = None,
        dispatcher: Dispatcher | None = None,
        max_workers: int = 8,
        max_tool_steps: int = MAX_TOOL_STEPS,
        max_read_only_concurrency: int = MAX_READ_ONLY_CONCURRENCY,
    ) -> None:
        if max_tool_steps < 1:
            raise ValueError("max_tool_steps must be at least 1")
        if max_read_only_concurrency < 1:
            raise ValueError("max_read_only_concurrency must be at least 1")
        self._db_settings = db_settings
        self._model_provider = model_provider
        self._event_bus = event_bus or SessionEventBus()
        self._boot_id = boot_id or f"boot_{uuid4().hex[:12]}"
        self._budget = budget or ModelBudgetConfig()
        self._model_config_hint = model_config_hint
        self.tool_registry = tool_registry or ToolRegistry()
        self.context_policy = context_policy
        self.approval_policy = approval_policy
        self.write_policy = write_policy
        self.compaction_policy = compaction_policy
        self.budget_compactor = budget_compactor
        self.context_recovery_policy = context_recovery_policy
        self._dispatcher = dispatcher
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, max_workers), thread_name_prefix="v2-agent-kernel"
        )
        self._shutdown_event = Event()
        self._max_tool_steps = max_tool_steps
        self._max_read_only_concurrency = max_read_only_concurrency
        self._batch_runner = ToolBatchRunner(
            db_settings=self._db_settings,
            event_bus=self._event_bus,
            shutdown_event=self._shutdown_event,
            boot_id=self._boot_id,
            publish_approval_change=self._publish_change,
            approval_required_message=approval_required_message,
        )

    @property
    def event_bus(self) -> SessionEventBus:
        return self._event_bus

    @property
    def boot_id(self) -> str:
        return self._boot_id

    @property
    def model_configured(self) -> bool:
        return self._model_provider is not None

    @property
    def model_config_hint(self) -> str | None:
        return None if self.model_configured else self._model_config_hint

    @property
    def budget(self) -> ModelBudgetConfig:
        return self._budget

    def shutdown(self) -> None:
        self._shutdown_event.set()
        self._executor.shutdown(wait=True, cancel_futures=False)

    def create_session(self, scope_id: str, title: str = "") -> SessionSummary:
        return storage.create_session(self._db_settings, scope_id, title)

    def list_sessions(self, scope_id: str) -> list[SessionSummary]:
        return storage.list_sessions(self._db_settings, scope_id)

    def rename_session(
        self, scope_id: str, session_id: str, title: str
    ) -> SessionSummary:
        return storage.rename_session(self._db_settings, scope_id, session_id, title)

    def archive_session(self, scope_id: str, session_id: str) -> None:
        storage.archive_session(self._db_settings, scope_id, session_id)

    def preview_rewind(
        self, scope_id: str, session_id: str, message_id: int, generation: int
    ) -> RewindPreview:
        return storage.preview_rewind(
            self._db_settings,
            scope_id,
            session_id,
            message_id,
            generation,
            self.write_policy,
        )

    def rewind_session(
        self, scope_id: str, session_id: str, command: RewindCommand
    ) -> RewindReceipt:
        deadline = monotonic() + 3
        stopping: str | None = None
        while True:
            result = storage.apply_rewind(
                self._db_settings, scope_id, session_id, command, self.write_policy
            )
            if isinstance(result, RewindReceipt):
                if not result.deduplicated:
                    self._event_bus.publish(
                        session_id,
                        result.history_generation,
                        "sync_required",
                        {"reason": "history_generation_changed"},
                    )
                return result
            if stopping != result.id:
                try:
                    change = storage.request_task_stop(
                        self._db_settings,
                        scope_id=scope_id,
                        session_id=session_id,
                        task_id=result.id,
                        history_generation=command.history_generation,
                    )
                    self._publish_task_command_change(
                        change, command.history_generation
                    )
                except KernelCommandError as error:
                    # Another confirmation may have settled or removed the task.
                    # Recheck the receipt and generation before deciding the outcome.
                    if error.code not in {
                        "task_not_active",
                        "task_not_found",
                        "stale_history_generation",
                    }:
                        raise
                stopping = result.id
            if monotonic() >= deadline:
                raise KernelCommandError(
                    409, "rewind_stop_timeout", "任务尚未停稳，请稍后重新预览回退。"
                )
            sleep(0.05)

    def get_session_view(
        self,
        scope_id: str,
        session_id: str,
        *,
        before_message_id: int | None = None,
        limit: int = 50,
    ) -> SessionView:
        # Capture cursor BEFORE reading DB so snapshot -> subscribe never drops committed events.
        event_cursor = self._event_bus.current_cursor(session_id)
        data = storage.read_session_snapshot_data(
            self._db_settings,
            scope_id,
            session_id,
            before_message_id=before_message_id,
            limit=limit,
        )
        active_compaction_id = (
            data.compaction_summary.id if data.compaction_summary is not None else None
        )
        estimated_input_tokens = data.estimated_input_tokens
        if (
            estimated_input_tokens is not None
            and data.latest_calibration is not None
            and self._model_provider is not None
        ):
            current_identity = context_budget.main_identity(
                self._model_provider,
                data.session.history_generation,
                active_compaction_id,
            )
            if current_identity != data.latest_calibration.main:
                estimated_input_tokens = None
        latest_usage = data.assistant_usages[-1] if data.assistant_usages else None
        metrics = ContextMetricsView(
            context_tokens=self._budget.context_tokens,
            output_tokens=self._budget.output_tokens,
            input_budget_tokens=self._budget.input_budget_tokens,
            estimated_input_tokens=estimated_input_tokens,
            latest_input_tokens=(
                latest_usage.input_tokens if latest_usage is not None else None
            ),
            latest_output_tokens=(
                latest_usage.output_tokens if latest_usage is not None else None
            ),
            latest_total_tokens=(
                latest_usage.total_tokens if latest_usage is not None else None
            ),
            total_usage=sum_token_usage(data.assistant_usages),
            compaction_usage=sum_token_usage(data.compaction_usages),
            compaction_count=data.compaction_count,
        )
        return SessionView(
            session=data.session,
            messages=[to_message_view(msg) for msg in data.messages],
            has_more=data.has_more,
            next_before_message_id=data.next_before_message_id,
            active_task=data.active_task,
            last_interrupted_task=data.last_interrupted_task,
            pending_approval=data.pending_approval,
            approval_history=data.approval_history,
            inbox_items=data.inbox_items,
            compaction_summary=data.compaction_summary,
            context_metrics=metrics,
            history_generation=data.session.history_generation,
            event_cursor=event_cursor,
            model_configured=self.model_configured,
            model_config_hint=self.model_config_hint,
        )

    def submit_message(
        self,
        scope_id: str,
        session_id: str,
        *,
        client_request_id: str,
        history_generation: int,
        text: str = "",
        attachments: Sequence[MessageAttachmentInput | Mapping[str, object]] = (),
    ) -> SendMessageResponse:
        if not text.strip() and not attachments:
            raise KernelCommandError(
                422, "empty_message", "消息文本和图片附件不能同时为空。"
            )
        # Validate session read-only, then block unconfigured model BEFORE any persistence.
        storage.ensure_session_writable(self._db_settings, scope_id, session_id)
        if self._model_provider is None:
            raise KernelCommandError(
                503,
                "model_not_configured",
                self._model_config_hint,
                extra={"hint": self._model_config_hint},
            )

        prepared = prepare_attachments(attachments)
        request_hash = compute_request_hash(text, prepared)
        result = storage.submit_user_message(
            self._db_settings,
            scope_id=scope_id,
            session_id=session_id,
            client_request_id=client_request_id,
            history_generation=history_generation,
            text=text,
            attachments=prepared,
            request_hash=request_hash,
            boot_id=self._boot_id,
        )
        user_msg_view = to_message_view(result.user_message)
        if result.deduplicated:
            return SendMessageResponse(
                deduplicated=True,
                history_generation=result.history_generation,
                task=result.task,
                user_message=user_msg_view,
                event_cursor=self._event_bus.current_cursor(session_id),
            )

        # Publish ONLY after DB commit succeeded.
        self._event_bus.publish(
            session_id,
            result.history_generation,
            "task.updated",
            {"task": result.task.model_dump(mode="json")},
        )
        last_ev = self._event_bus.publish(
            session_id,
            result.history_generation,
            "message.committed",
            {
                "replaces_temp_message_id": None,
                "message": user_msg_view.model_dump(mode="json"),
            },
        )

        provider = self._model_provider

        def runner() -> None:
            self._run_task(
                provider=provider,
                scope_id=scope_id,
                session_id=session_id,
                task_id=result.task.id,
                history_generation=result.history_generation,
                current_message_id=result.user_message.id,
                ephemeral_attachments=prepared,
            )

        try:
            if self._dispatcher is not None:
                self._dispatcher(runner)
            else:
                self._executor.submit(runner)
        except Exception:
            failed_task = storage.finish_task_terminal(
                self._db_settings,
                scope_id=scope_id,
                session_id=session_id,
                task_id=result.task.id,
                status="failed",
                error_code="dispatch_failed",
                error_message="后台任务派发失败，请稍后重试。",
            )
            if failed_task is not None:
                self._publish_task_command_change(
                    failed_task, result.history_generation
                )
            raise KernelCommandError(
                503,
                "dispatch_failed",
                "后台任务派发失败，任务已结束，请刷新后重试。",
                extra={"task_id": result.task.id},
            ) from None

        return SendMessageResponse(
            deduplicated=False,
            history_generation=result.history_generation,
            task=result.task,
            user_message=user_msg_view,
            event_cursor=EventCursorView(
                buffer_instance_id=last_ev.buffer_instance_id,
                seq=last_ev.seq,
            ),
        )

    def _publish_change(self, change: storage.ApprovalChange) -> None:
        task = change.task

        def notify(kind: SessionEventType, payload: dict[str, object]) -> None:
            try:
                self._event_bus.publish(
                    task.session_id, task.history_generation, kind, payload
                )
            except Exception as error:
                logger.warning(
                    "Approval event %s failed (%s)", kind, type(error).__name__
                )

        notify("approval.updated", {"approval": change.card.model_dump(mode="json")})
        notify("task.updated", {"task": task.model_dump(mode="json")})
        for msg in change.messages:
            notify(
                "message.committed",
                {
                    "replaces_temp_message_id": None,
                    "message": to_message_view(msg).model_dump(mode="json"),
                },
            )

    def decide_approval(
        self,
        scope_id: str,
        session_id: str,
        *,
        task_id: str,
        batch_message_id: int,
        history_generation: int,
        approval_id: str,
        client_request_id: str,
        decision: str,
        decision_options: Mapping[str, object] | None = None,
    ) -> ApprovalView:
        """Return the accepted executing card; duplicate or stale targets conflict."""
        if (
            decision not in ("approve", "reject")
            or not 0 < len(client_request_id.strip()) <= 128
        ):
            raise KernelCommandError(422, "invalid_decision", "无效审批请求。")
        policy = self.write_policy
        provider = self._model_provider
        if policy is None or provider is None:
            raise KernelCommandError(503, "approval_unavailable", "审批暂不可用。")
        target = storage.BatchTarget(
            scope_id,
            session_id,
            task_id,
            history_generation,
            batch_message_id,
            self._boot_id,
        )
        claim = storage.claim_write(
            self._db_settings,
            target,
            policy,
            approval_id,
            client_request_id,
            decision,
            decision_options=decision_options,
        )
        self._publish_change(claim)

        def runner() -> None:
            try:
                change = storage.resolve_write(
                    self._db_settings,
                    target,
                    policy,
                    approval_id,
                    sanitize_result_details,
                )
            except Exception:
                try:
                    change = storage.resolve_write(
                        self._db_settings,
                        target,
                        policy,
                        approval_id,
                        sanitize_result_details,
                        failure="write_failed",
                    )
                except Exception:
                    terminal = storage.fail_claim(
                        self._db_settings, target, approval_id, "receipt_failed"
                    )
                    if terminal:
                        self._publish_change(terminal)
                    return
            self._publish_change(change)
            self._run_task(
                provider=provider,
                scope_id=scope_id,
                session_id=session_id,
                task_id=task_id,
                history_generation=history_generation,
                current_message_id=None,
                ephemeral_attachments=(),
                resume=change,
            )

        try:
            if self._dispatcher:
                self._dispatcher(runner)
            else:
                self._executor.submit(runner)
        except Exception:
            try:
                terminal = storage.resolve_write(
                    self._db_settings,
                    target,
                    policy,
                    approval_id,
                    sanitize_result_details,
                    failure="dispatch_failed",
                )
            except Exception:
                terminal = storage.fail_claim(
                    self._db_settings, target, approval_id, "dispatch_failed"
                )
            if terminal:
                self._publish_change(terminal)
            raise KernelCommandError(503, "dispatch_failed", "审批派发失败。") from None
        return claim.card

    def steer_task(
        self,
        scope_id: str,
        session_id: str,
        *,
        task_id: str,
        history_generation: int,
        client_request_id: str,
        text: str,
    ) -> SteeringReceipt:
        submitted = storage.submit_steering(
            self._db_settings,
            scope_id=scope_id,
            session_id=session_id,
            task_id=task_id,
            history_generation=history_generation,
            client_request_id=client_request_id,
            text=text,
        )
        storage.publish_current_inbox_item(
            self._db_settings,
            scope_id=scope_id,
            session_id=session_id,
            task_id=task_id,
            history_generation=history_generation,
            item_id=submitted.inbox_item.id,
            publish=lambda item: self._event_bus.publish(
                session_id,
                history_generation,
                "inbox.updated",
                {"inbox_item": item.model_dump(mode="json")},
            ),
        )
        return SteeringReceipt(
            deduplicated=submitted.deduplicated,
            task=submitted.task,
            inbox_item=submitted.inbox_item,
        )

    def revise_task(
        self,
        scope_id: str,
        session_id: str,
        *,
        task_id: str,
        approval_id: str,
        history_generation: int,
        client_request_id: str,
        text: str,
    ) -> TaskCommandReceipt:
        provider = self._model_provider
        if provider is None:
            raise KernelCommandError(
                503, "model_not_configured", self._model_config_hint
            )
        change = storage.revise_waiting_task(
            self._db_settings,
            scope_id=scope_id,
            session_id=session_id,
            task_id=task_id,
            approval_id=approval_id,
            history_generation=history_generation,
            client_request_id=client_request_id,
            text=text,
            boot_id=self._boot_id,
        )
        self._publish_task_command_change(change, history_generation)
        message_id = next(
            (
                message.id
                for message in reversed(change.messages)
                if message.kind == "revise"
            ),
            None,
        )
        if message_id is None:
            return TaskCommandReceipt(
                deduplicated=True,
                task=change.task,
                approval=change.approval,
                inbox_item=change.inbox_items[-1] if change.inbox_items else None,
            )

        def runner() -> None:
            self._run_task(
                provider=provider,
                scope_id=scope_id,
                session_id=session_id,
                task_id=task_id,
                history_generation=history_generation,
                current_message_id=message_id,
                ephemeral_attachments=(),
            )

        try:
            if self._dispatcher:
                self._dispatcher(runner)
            else:
                self._executor.submit(runner)
        except Exception:
            finished = storage.finish_task_terminal(
                self._db_settings,
                scope_id=scope_id,
                session_id=session_id,
                task_id=task_id,
                status="failed",
                error_code="dispatch_failed",
                error_message="后台任务派发失败，请刷新后重试。",
            )
            if finished is not None:
                self._publish_task_command_change(finished, history_generation)
            raise KernelCommandError(
                503,
                "dispatch_failed",
                "修改已保存，但后台重新规划派发失败；请同步会话后重试。",
                extra={"task_id": task_id},
            ) from None
        return TaskCommandReceipt(
            task=change.task,
            approval=change.approval,
            inbox_item=change.inbox_items[-1] if change.inbox_items else None,
        )

    def stop_task(
        self,
        scope_id: str,
        session_id: str,
        *,
        task_id: str,
        history_generation: int,
        client_request_id: str,
    ) -> TaskCommandReceipt:
        if not client_request_id.strip():
            raise KernelCommandError(422, "invalid_command", "无效的停止请求。")
        change = storage.request_task_stop(
            self._db_settings,
            scope_id=scope_id,
            session_id=session_id,
            task_id=task_id,
            history_generation=history_generation,
        )
        self._publish_task_command_change(change, history_generation)
        return TaskCommandReceipt(task=change.task, approval=change.approval)

    def _publish_task_command_change(
        self, change: storage.TaskCommandChange, history_generation: int
    ) -> None:
        session_id = change.task.session_id
        if change.approval is not None:
            self._event_bus.publish(
                session_id,
                history_generation,
                "approval.updated",
                {"approval": change.approval.model_dump(mode="json")},
            )
        for item in change.inbox_items:
            self._event_bus.publish(
                session_id,
                history_generation,
                "inbox.updated",
                {"inbox_item": item.model_dump(mode="json")},
            )
        for message in change.messages:
            self._event_bus.publish(
                session_id,
                history_generation,
                "message.committed",
                {
                    "replaces_temp_message_id": None,
                    "message": to_message_view(message).model_dump(mode="json"),
                },
            )
        self._event_bus.publish(
            session_id,
            history_generation,
            "task.updated",
            {"task": change.task.model_dump(mode="json")},
        )

    def _assemble_messages(
        self,
        scope_id: str,
        session_id: str,
        *,
        current_message_id: int | None,
        ephemeral_attachments: tuple[PreparedAttachment, ...],
        extra_instructions: Sequence[ModelMessage],
        history: Sequence[StoredMessageRecord],
        valid_summary: str | None = None,
    ) -> tuple[ModelMessage, ...]:
        del session_id
        base = context_compaction.assemble_with_summary(
            self.context_policy,
            scope_id,
            history,
            current_message_id=current_message_id,
            ephemeral_attachments=ephemeral_attachments,
            valid_summary=valid_summary,
        )
        if extra_instructions:
            return (*base, *extra_instructions)
        return base

    def _stream_model_step(
        self,
        *,
        provider: ModelProvider,
        request: ModelRequest,
        session_id: str,
        task_id: str,
        history_generation: int,
        temp_message_id: str,
    ) -> StreamOutcome:
        final_response: ModelResponse | None = None
        streamed_text_parts: list[str] = []
        streamed_tool_calls: list[ToolCallBlock] = []
        emitted_any_delta = False
        for event in provider.stream(request, cancel_event=self._shutdown_event):
            if final_response is not None:
                raise ModelProtocolError(
                    "stream_incomplete", "模型流在终态事件后仍返回了额外事件。"
                )
            if isinstance(event, TextDeltaEvent) and event.text:
                emitted_any_delta = True
                streamed_text_parts.append(event.text)
                self._event_bus.publish(
                    session_id,
                    history_generation,
                    "message.delta",
                    {
                        "task_id": task_id,
                        "temp_message_id": temp_message_id,
                        "role": "assistant",
                        "delta": event.text,
                    },
                )
            elif isinstance(event, ToolCallEvent):
                streamed_tool_calls.append(event.call)
            elif isinstance(event, ResponseCompletedEvent):
                final_response = event.response
        return StreamOutcome(
            final_response=final_response,
            streamed_text_parts=tuple(streamed_text_parts),
            streamed_tool_calls=tuple(streamed_tool_calls),
            emitted_any_delta=emitted_any_delta,
        )

    def _requires_approval(
        self, spec: ToolSpec, arguments: Mapping[str, object]
    ) -> bool:
        if not spec.read_only:
            return True
        if self.approval_policy is not None:
            return self.approval_policy.requires_approval(spec, arguments)
        return False

    def _publish_message_discarded(
        self,
        *,
        session_id: str,
        history_generation: int,
        task_id: str,
        temp_message_id: str,
        reason: str,
    ) -> None:
        self._event_bus.publish(
            session_id,
            history_generation,
            "message.discarded",
            {
                "task_id": task_id,
                "temp_message_id": temp_message_id,
                "reason": reason,
            },
        )

    def _try_recover_context_overflow(
        self,
        *,
        scope_id: str,
        session_id: str,
        task_id: str,
        history_generation: int,
        reason: str,
        usage: TokenUsage | None,
        overflow_recoveries: int,
        temp_message_id: str,
        emitted_any_delta: bool,
    ) -> bool:
        if emitted_any_delta:
            self._publish_message_discarded(
                session_id=session_id,
                history_generation=history_generation,
                task_id=task_id,
                temp_message_id=temp_message_id,
                reason=reason,
            )
        if self.context_recovery_policy is None:
            self._discard_and_finish(
                scope_id=scope_id,
                session_id=session_id,
                task_id=task_id,
                history_generation=history_generation,
                temp_message_id=temp_message_id,
                emitted_any_delta=False,
                status="failed",
                error_code="context_budget_exceeded"
                if reason == "context_budget_exceeded"
                else "context_window_exceeded",
                error_message="上下文超出模型窗口上限，请缩小内容或启用预算恢复。",
            )
            return False
        if overflow_recoveries >= MAX_OVERFLOW_RECOVERIES:
            self._discard_and_finish(
                scope_id=scope_id,
                session_id=session_id,
                task_id=task_id,
                history_generation=history_generation,
                temp_message_id=temp_message_id,
                emitted_any_delta=False,
                status="failed",
                error_code="context_budget_exceeded",
                error_message="上下文预算已耗尽，压缩后仍无法容纳必需内容。",
            )
            return False
        recovery_reason = (
            "suspected_context_overflow"
            if reason == "suspected_context_overflow"
            else "context_window_exceeded"
        )
        outcome = self.context_recovery_policy.recover_context_overflow(
            scope_id=scope_id,
            session_id=session_id,
            task_id=task_id,
            history_generation=history_generation,
            budget=self._budget,
            reason=recovery_reason,
            usage=usage,
            attempt=overflow_recoveries + 1,
        )
        if outcome.recovered:
            return True
        self._discard_and_finish(
            scope_id=scope_id,
            session_id=session_id,
            task_id=task_id,
            history_generation=history_generation,
            temp_message_id=temp_message_id,
            emitted_any_delta=False,
            status="failed",
            error_code="context_budget_exceeded",
            error_message=outcome.message or "上下文预算不足，无法继续执行。",
        )
        return False

    def _drain_inbox_and_publish(
        self,
        *,
        state: TaskLoopState,
        scope_id: str,
        session_id: str,
        history_generation: int,
    ) -> bool:
        """Drain pending inbox commands; return True when the task has been stopped."""
        drained = storage.drain_task_inbox(
            self._db_settings,
            scope_id=scope_id,
            session_id=session_id,
            task_id=state.task_id,
            history_generation=history_generation,
        )
        if drained is None:
            return False
        for item in drained.inbox_items:
            self._event_bus.publish(
                session_id,
                history_generation,
                "inbox.updated",
                {"inbox_item": item.model_dump(mode="json")},
            )
        for message in drained.messages:
            self._event_bus.publish(
                session_id,
                history_generation,
                "message.committed",
                {
                    "replaces_temp_message_id": None,
                    "message": to_message_view(message).model_dump(mode="json"),
                },
            )
        self._event_bus.publish(
            session_id,
            history_generation,
            "task.updated",
            {"task": drained.task.model_dump(mode="json")},
        )
        if drained.stopped:
            return True
        if drained.messages:
            state.reset_for_steering(drained.messages[-1].id)
        return False

    def _prepare_step(
        self,
        *,
        provider: ModelProvider,
        state: TaskLoopState,
        scope_id: str,
        session_id: str,
        history_generation: int,
        tools_disabled: bool,
        step_instructions: Sequence[ModelMessage],
    ) -> _PreparedStep:
        full_history, raw_compaction = storage.load_history_and_compaction(
            self._db_settings, session_id
        )
        active_compaction, kept_history = context_compaction.resolve_active_compaction(
            full_history, raw_compaction
        )
        active_compaction_id = (
            active_compaction.id if active_compaction is not None else None
        )
        valid_summary = (
            active_compaction.summary_text if active_compaction is not None else None
        )
        identity = context_budget.main_identity(
            provider,
            history_generation,
            active_compaction_id,
        )
        model_messages = self._assemble_messages(
            scope_id,
            session_id,
            current_message_id=state.active_message_id,
            ephemeral_attachments=state.active_attachments,
            extra_instructions=step_instructions,
            history=kept_history,
            valid_summary=valid_summary,
        )
        request = ModelRequest(
            messages=model_messages,
            cache_key=context_budget.session_cache_key(scope_id, session_id),
            tools=() if tools_disabled else self.tool_registry.definitions(),
            max_output_tokens=self._budget.output_tokens,
        )
        estimate = context_budget.estimate_input_tokens(
            request,
            main=identity,
            calibration=None
            if state.overflow_recoveries
            else context_budget.latest_calibration(kept_history),
        )
        return _PreparedStep(
            request=request,
            active_compaction_id=active_compaction_id,
            identity=identity,
            estimate=estimate,
            full_history=full_history,
            kept_history=kept_history,
        )

    def _maybe_compact_preventively(
        self,
        *,
        prepared: _PreparedStep,
        state: TaskLoopState,
        scope_id: str,
        session_id: str,
        history_generation: int,
    ) -> bool:
        turn_message_id, preventive_attempted = (
            context_compaction.preventive_turn_state(
                prepared.full_history, state.task_id
            )
        )
        if (
            self.budget_compactor is None
            or turn_message_id is None
            or preventive_attempted
            or context_budget.exceeds_budget(prepared.estimate, self._budget)
            or not context_budget.should_compact(prepared.estimate, self._budget)
        ):
            return False
        if self.compaction_policy is not None and not (
            self.compaction_policy.should_compact(
                prepared.kept_history, self._budget, prepared.estimate
            )
        ):
            return False
        claimed = storage.claim_message_meta_flag(
            self._db_settings,
            scope_id=scope_id,
            session_id=session_id,
            task_id=state.task_id,
            history_generation=history_generation,
            message_id=turn_message_id,
            flag_key=context_compaction.PREVENTIVE_ATTEMPTED_META_KEY,
        )
        return claimed and self.budget_compactor.compact_if_possible(
            scope_id=scope_id,
            session_id=session_id,
            task_id=state.task_id,
            history_generation=history_generation,
            history=prepared.full_history,
            budget=self._budget,
            estimated_input_tokens=prepared.estimate,
        )

    def _commit_and_run_tool_batch(
        self,
        *,
        state: TaskLoopState,
        action: ClassifiedStep,
        prepared: _PreparedStep,
        usage: TokenUsage | None,
        measurement: context_budget.MainMeasurement,
        scope_id: str,
        session_id: str,
        history_generation: int,
    ) -> bool:
        """Commit a tool batch and execute it; return True to continue the loop."""
        if action.discard_reason is not None:
            self._publish_message_discarded(
                session_id=session_id,
                history_generation=history_generation,
                task_id=state.task_id,
                temp_message_id=state.temp_message_id,
                reason=action.discard_reason,
            )
        next_step = state.step_count + 1
        committed_batch = storage.commit_assistant_tool_calls(
            self._db_settings,
            scope_id=scope_id,
            session_id=session_id,
            task_id=state.task_id,
            history_generation=history_generation,
            content=action.content,
            usage=usage,
            measurement=measurement,
            compaction_id=prepared.active_compaction_id,
            stop_reason=action.stop_reason,
            step_count=next_step,
        )
        if committed_batch is None:
            return False
        batch_msg, updated_task = committed_batch
        state.record_tool_batch_committed(next_step)

        self._event_bus.publish(
            session_id,
            history_generation,
            "message.committed",
            {
                "replaces_temp_message_id": action.replaces_temp_message_id,
                "message": to_message_view(batch_msg).model_dump(mode="json"),
            },
        )
        self._event_bus.publish(
            session_id,
            history_generation,
            "task.updated",
            {"task": updated_task.model_dump(mode="json")},
        )

        cancelled = self._batch_runner.execute_batch(
            scope_id=scope_id,
            session_id=session_id,
            task_id=state.task_id,
            history_generation=history_generation,
            batch_message_id=batch_msg.id,
            step_number=state.step_count,
            tool_calls=action.tool_calls,
            tool_registry=self.tool_registry,
            requires_approval=self._requires_approval,
            write_policy=self.write_policy,
            max_read_only_concurrency=self._max_read_only_concurrency,
        )
        if cancelled is None:
            return False
        if cancelled:
            self._discard_and_finish(
                scope_id=scope_id,
                session_id=session_id,
                task_id=state.task_id,
                history_generation=history_generation,
                temp_message_id=state.temp_message_id,
                emitted_any_delta=False,
                status="stopped",
                error_code="cancelled",
                error_message="任务已停止。",
            )
            return False
        return True

    def _recover_or_fail_overflow(
        self,
        *,
        state: TaskLoopState,
        scope_id: str,
        session_id: str,
        history_generation: int,
        reason: str,
        usage: TokenUsage | None,
        emitted_any_delta: bool,
    ) -> bool:
        recovered = self._try_recover_context_overflow(
            scope_id=scope_id,
            session_id=session_id,
            task_id=state.task_id,
            history_generation=history_generation,
            reason=reason,
            usage=usage,
            overflow_recoveries=state.overflow_recoveries,
            temp_message_id=state.temp_message_id,
            emitted_any_delta=emitted_any_delta,
        )
        if recovered:
            state.record_overflow_recovery()
        return recovered

    def _run_task(
        self,
        *,
        provider: ModelProvider,
        scope_id: str,
        session_id: str,
        task_id: str,
        history_generation: int,
        current_message_id: int | None,
        ephemeral_attachments: tuple[PreparedAttachment, ...],
        resume: storage.ApprovalChange | None = None,
    ) -> None:
        initial_step = resume.task.step_count if resume else 0
        state = TaskLoopState(
            task_id=task_id,
            step_count=initial_step,
            attempt_seq=initial_step,
            active_message_id=current_message_id,
            active_attachments=ephemeral_attachments,
        )

        try:
            # 1. Resume remaining tool calls from an approved/rejected batch before reasoning again.
            if resume and resume.remaining:
                assert resume.card.trigger_message_id is not None
                outcome_batch = self._batch_runner.execute_batch(
                    scope_id=scope_id,
                    session_id=session_id,
                    task_id=task_id,
                    history_generation=history_generation,
                    batch_message_id=resume.card.trigger_message_id,
                    step_number=state.step_count,
                    tool_calls=resume.remaining,
                    tool_registry=self.tool_registry,
                    requires_approval=self._requires_approval,
                    write_policy=self.write_policy,
                    max_read_only_concurrency=self._max_read_only_concurrency,
                    start_index=resume.start_index,
                )
                if outcome_batch is None:
                    return

            while True:
                # 2. Enforce shutdown priority and drain pending stop/steering commands.
                if self._shutdown_event.is_set():
                    self._discard_and_finish(
                        scope_id=scope_id,
                        session_id=session_id,
                        task_id=task_id,
                        history_generation=history_generation,
                        temp_message_id=state.temp_message_id,
                        emitted_any_delta=False,
                        status="stopped",
                        error_code="cancelled",
                        error_message="任务已停止。",
                    )
                    return
                if self._drain_inbox_and_publish(
                    state=state,
                    scope_id=scope_id,
                    session_id=session_id,
                    history_generation=history_generation,
                ):
                    return

                # 3. Assemble request from active compaction anchor and check budgets.
                temp_message_id, tools_disabled, step_instructions = (
                    state.begin_attempt(self._max_tool_steps)
                )
                prepared = self._prepare_step(
                    provider=provider,
                    state=state,
                    scope_id=scope_id,
                    session_id=session_id,
                    history_generation=history_generation,
                    tools_disabled=tools_disabled,
                    step_instructions=step_instructions,
                )
                if self._maybe_compact_preventively(
                    prepared=prepared,
                    state=state,
                    scope_id=scope_id,
                    session_id=session_id,
                    history_generation=history_generation,
                ):
                    continue
                if context_budget.exceeds_budget(prepared.estimate, self._budget):
                    if self._recover_or_fail_overflow(
                        state=state,
                        scope_id=scope_id,
                        session_id=session_id,
                        history_generation=history_generation,
                        reason="context_budget_exceeded",
                        usage=None,
                        emitted_any_delta=False,
                    ):
                        continue
                    return

                # 4. Stream the model step; retry once if the gateway reports window overflow.
                try:
                    outcome = self._stream_model_step(
                        provider=provider,
                        request=prepared.request,
                        session_id=session_id,
                        task_id=task_id,
                        history_generation=history_generation,
                        temp_message_id=temp_message_id,
                    )
                except ModelProtocolError as error:
                    if error.code == "context_window_exceeded":
                        if self._recover_or_fail_overflow(
                            state=state,
                            scope_id=scope_id,
                            session_id=session_id,
                            history_generation=history_generation,
                            reason="context_window_exceeded",
                            usage=None,
                            emitted_any_delta=False,
                        ):
                            continue
                        return
                    raise

                state.emitted_any_delta = outcome.emitted_any_delta
                final_response = outcome.final_response
                if final_response is None:
                    raise ModelProtocolError(
                        "stream_incomplete", "模型回复未完整结束。"
                    )

                measurement = context_budget.MainMeasurement(
                    estimate=prepared.estimate,
                    calibration=context_budget.capture_calibration(
                        prepared.request, final_response.usage, main=prepared.identity
                    ),
                )
                normalized = normalize_response_content(
                    final_response, outcome.streamed_text_parts
                )
                action = classify_model_response(
                    outcome=outcome,
                    response=final_response,
                    normalized=normalized,
                    tools_disabled=tools_disabled,
                    truncation_retries=state.truncation_retries,
                    budget=self._budget,
                    temp_message_id=temp_message_id,
                )

                # 5. Dispatch the classified outcome.
                if action.kind == "retry_overflow":
                    assert action.overflow_reason is not None
                    if self._recover_or_fail_overflow(
                        state=state,
                        scope_id=scope_id,
                        session_id=session_id,
                        history_generation=history_generation,
                        reason=action.overflow_reason,
                        usage=final_response.usage,
                        emitted_any_delta=action.discard_emitted_delta,
                    ):
                        continue
                    return

                if action.kind == "retry_truncation":
                    if action.discard_reason is not None:
                        self._publish_message_discarded(
                            session_id=session_id,
                            history_generation=history_generation,
                            task_id=task_id,
                            temp_message_id=temp_message_id,
                            reason=action.discard_reason,
                        )
                    state.schedule_truncation_retry()
                    continue

                if action.kind in ("stop", "fail"):
                    if action.discard_reason is not None:
                        self._publish_message_discarded(
                            session_id=session_id,
                            history_generation=history_generation,
                            task_id=task_id,
                            temp_message_id=temp_message_id,
                            reason=action.discard_reason,
                        )
                    self._discard_and_finish(
                        scope_id=scope_id,
                        session_id=session_id,
                        task_id=task_id,
                        history_generation=history_generation,
                        temp_message_id=temp_message_id,
                        emitted_any_delta=action.discard_emitted_delta,
                        status="stopped" if action.kind == "stop" else "failed",
                        error_code=action.error_code or "model_error",
                        error_message=action.error_message
                        or "对话执行失败，请稍后重试。",
                    )
                    return

                if action.kind == "execute_tool_batch":
                    if self._commit_and_run_tool_batch(
                        state=state,
                        action=action,
                        prepared=prepared,
                        usage=final_response.usage,
                        measurement=measurement,
                        scope_id=scope_id,
                        session_id=session_id,
                        history_generation=history_generation,
                    ):
                        continue
                    return

                steering_message_id = self._commit_final_assistant_reply(
                    scope_id=scope_id,
                    session_id=session_id,
                    task_id=task_id,
                    history_generation=history_generation,
                    content=action.content,
                    usage=final_response.usage,
                    measurement=measurement,
                    compaction_id=prepared.active_compaction_id,
                    stop_reason=action.stop_reason,
                    truncated=action.truncated,
                    task_status=action.task_status,
                    temp_message_id=temp_message_id,
                    emitted_any_delta=state.emitted_any_delta,
                    error_code=action.error_code,
                    error_message=action.error_message,
                )
                if steering_message_id is not None:
                    state.reset_for_steering(steering_message_id)
                    continue
                return
        except ModelProtocolError as error:
            self._discard_and_finish(
                scope_id=scope_id,
                session_id=session_id,
                task_id=task_id,
                history_generation=history_generation,
                temp_message_id=state.temp_message_id,
                emitted_any_delta=state.emitted_any_delta,
                status="failed",
                error_code=error.code,
                error_message=str(error),
            )
        except Exception as error:
            logger.warning(
                "Agent kernel task %s failed (%s)", task_id, type(error).__name__
            )
            self._discard_and_finish(
                scope_id=scope_id,
                session_id=session_id,
                task_id=task_id,
                history_generation=history_generation,
                temp_message_id=state.temp_message_id,
                emitted_any_delta=state.emitted_any_delta,
                status="failed",
                error_code="model_error",
                error_message="对话执行失败，请稍后重试。",
            )

    def _commit_final_assistant_reply(
        self,
        *,
        scope_id: str,
        session_id: str,
        task_id: str,
        history_generation: int,
        content: Sequence[Mapping[str, object]],
        usage: TokenUsage | None,
        stop_reason: str,
        measurement: context_budget.MainMeasurement,
        compaction_id: int | None = None,
        truncated: bool,
        task_status: str,
        temp_message_id: str,
        emitted_any_delta: bool,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> int | None:
        if task_status == "completed":
            result = storage.commit_final_reply_and_check_inbox(
                self._db_settings,
                scope_id=scope_id,
                session_id=session_id,
                task_id=task_id,
                history_generation=history_generation,
                content=content,
                usage=usage,
                stop_reason=stop_reason,
                measurement=measurement,
                compaction_id=compaction_id,
                truncated=truncated,
            )
        else:
            result = storage.commit_assistant_and_finish_task(
                self._db_settings,
                scope_id=scope_id,
                session_id=session_id,
                task_id=task_id,
                history_generation=history_generation,
                content=content,
                usage=usage,
                stop_reason=stop_reason,
                measurement=measurement,
                compaction_id=compaction_id,
                truncated=truncated,
                task_status=task_status,
                error_code=error_code,
                error_message=error_message,
            )
        if result is None:
            return None
        if result.stopped:
            if emitted_any_delta:
                self._event_bus.publish(
                    session_id,
                    history_generation,
                    "message.discarded",
                    {
                        "task_id": task_id,
                        "temp_message_id": temp_message_id,
                        "reason": "cancelled",
                    },
                )
        elif result.message is not None:
            self._event_bus.publish(
                session_id,
                history_generation,
                "message.committed",
                {
                    "replaces_temp_message_id": temp_message_id
                    if emitted_any_delta
                    else None,
                    "message": to_message_view(result.message).model_dump(mode="json"),
                },
            )
        for item in result.inbox_items:
            self._event_bus.publish(
                session_id,
                history_generation,
                "inbox.updated",
                {"inbox_item": item.model_dump(mode="json")},
            )
        for message in result.steering_messages:
            self._event_bus.publish(
                session_id,
                history_generation,
                "message.committed",
                {
                    "replaces_temp_message_id": None,
                    "message": to_message_view(message).model_dump(mode="json"),
                },
            )
        self._event_bus.publish(
            session_id,
            history_generation,
            "task.updated",
            {"task": result.task.model_dump(mode="json")},
        )
        return result.steering_messages[-1].id if result.steering_messages else None

    def _discard_and_finish(
        self,
        *,
        scope_id: str,
        session_id: str,
        task_id: str,
        history_generation: int,
        temp_message_id: str,
        emitted_any_delta: bool,
        status: str,
        error_code: str,
        error_message: str,
    ) -> None:
        if emitted_any_delta:
            self._event_bus.publish(
                session_id,
                history_generation,
                "message.discarded",
                {
                    "task_id": task_id,
                    "temp_message_id": temp_message_id,
                    "reason": error_code,
                },
            )
        finished = storage.finish_task_terminal(
            self._db_settings,
            scope_id=scope_id,
            session_id=session_id,
            task_id=task_id,
            status=status,
            error_code=error_code,
            error_message=error_message,
        )
        if finished is not None:
            self._publish_task_command_change(finished, history_generation)
