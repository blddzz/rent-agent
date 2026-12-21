"""Generic rolling compaction, budget recovery, and summary scheduling.

This module stays domain-agnostic and only accesses the database through
``app.agent_core.storage``.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol, cast

from app.agent_core import budget as context_budget
from app.agent_core import storage
from app.agent_core.compaction_usage import CompactionUsageOutcome, new_summary_call_id
from app.agent_core.events import SessionEventBus
from app.agent_core.models import (
    CompactionSummaryView,
    ContextPolicy,
    ContextRecoveryOutcome,
    ModelBudgetConfig,
    PreparedAttachment,
    StoredMessageRecord,
    ToolRegistry,
    build_model_messages,
)
from app.llm import (
    ModelMessage,
    ModelProtocolError,
    ModelProvider,
    ModelRequest,
    TextBlock,
    TokenUsage,
    ToolCallBlock,
    ToolResultBlock,
)

logger = logging.getLogger(__name__)

DEFAULT_KEEP_RECENT_TOKENS = 20_000
MIN_KEEP_RECENT_TOKENS = 1_000
MAX_ARCHIVE_TOOL_PREVIEW_CHARS = 1_200
MAX_SUMMARY_CHARS = 1_500
SUMMARY_SYSTEM_HEADER = "滚动摘要（仅作历史参考）"
PREVENTIVE_ATTEMPTED_META_KEY = "preventive_compaction_attempted"
_REJECTED_SUMMARY_RAW_STOP_REASONS = frozenset(
    {
        "length",
        "max_tokens",
        "incomplete",
        "model_context_window_exceeded",
        "tool_calls",
        "tool_use",
        "function_call",
        "pause_turn",
        "refusal",
        "content_filter",
    }
)
_EN_APOSTROPHE = r"['\u2018\u2019]"
_EN_REFUSAL_SEP = r"[,.:;!\-\u2013\u2014，。：；！、\s]"
_REFUSAL_START_RE = re.compile(
    r"^\s*(?:"
    r"(?:很抱歉|抱歉|对不起|不好意思)[，,、:：；。\s]*(?:我)?(?:无法|不能|不便|拒绝)(?:为你|为您|完成|进行|生成|提供)?(?:.{0,12}?)(?:总结|摘要|压缩|概括|合并)"
    r"|(?:我)?(?:无法|不能|拒绝)(?:为你|为您|完成|进行|生成|提供)?(?:总结|摘要|压缩|概括|合并)"
    r"|作为(?:一个)?(?:AI|人工智能|语言模型)[，,\s]*(?:我)?(?:无法|不能)"
    rf"|(?:(?:i(?:{_EN_APOSTROPHE}?m|\s+am)\s+)?sorry"
    rf"{_EN_REFUSAL_SEP}+(?:(?:but|however|yet|though){_EN_REFUSAL_SEP}+)?)?"
    rf"(?:(?:i\s+)?(?:can(?:\s*not|{_EN_APOSTROPHE}?t)|am\s+(?:un|not\s+)able\s+to)"
    rf"|(?:i{_EN_APOSTROPHE}?m\s+)?(?:unable|not\s+able)\s+to)"
    rf"\s+(?:summari[sz]e|(?:provide|generate|create|write|give)\s+a\s+summary)\b"
    r")",
    re.IGNORECASE,
)

SummaryAttemptStatus = Literal[
    "accepted",
    "rejected_stop",
    "empty",
    "refused",
    "invalid",
    "failed",
]

CompactionReason = Literal[
    "preventive",
    "context_budget_exceeded",
    "context_window_exceeded",
    "suspected_context_overflow",
]


@dataclass(frozen=True)
class SummaryRequest:
    previous_summary: str | None
    messages: tuple[StoredMessageRecord, ...]
    budget: ModelBudgetConfig
    reason: CompactionReason
    max_chars: int = MAX_SUMMARY_CHARS


@dataclass(frozen=True)
class SummaryResult:
    summary_text: str
    usage: TokenUsage | None = None


@dataclass(frozen=True)
class SummaryAttempt:
    result: SummaryResult | None
    usage: TokenUsage | None = None
    outcome: SummaryAttemptStatus = "accepted"
    detail_reason: str | None = None
    call_id: str = field(default_factory=new_summary_call_id)


class SummaryValidator(Protocol):
    def __call__(self, summary_text: str, request: SummaryRequest) -> str | None: ...


class ArchiveToolPreviewFormatter(Protocol):
    def __call__(
        self,
        tool_name: str,
        content: str,
        *,
        is_error: bool,
        max_chars: int = MAX_ARCHIVE_TOOL_PREVIEW_CHARS,
    ) -> str: ...


class SummaryPromptBuilder(Protocol):
    def __call__(self, request: SummaryRequest) -> tuple[ModelMessage, ...]: ...


class SummaryGenerator(Protocol):
    def summarize(self, request: SummaryRequest) -> SummaryResult | None: ...


class _AttemptSummaryGenerator(Protocol):
    def summarize_attempt(self, request: SummaryRequest) -> SummaryAttempt: ...


def is_summary_refusal(text: str) -> bool:
    """Detect domain-agnostic refusal replies at the start of a summary or section."""
    return bool(_REFUSAL_START_RE.search(text))


_REJECTION_MESSAGES: dict[str, str] = {
    "summary_rejected": "摘要返回异常终态或工具调用，无法推进历史锚点。",
    "summary_refused": "模型拒绝生成滚动摘要，无法推进历史锚点。",
    "summary_incomplete": "生成的滚动摘要结构不完整，无法推进历史锚点。",
}


def _rejection_outcome_and_message(
    detail_reason: str,
) -> tuple[Literal["rejected_stop", "empty", "refused", "invalid"], str]:
    if detail_reason == "summary_refused":
        return "refused", _REJECTION_MESSAGES["summary_refused"]
    if detail_reason == "summary_rejected":
        return "rejected_stop", _REJECTION_MESSAGES["summary_rejected"]
    if detail_reason == "summary_empty":
        return "empty", "滚动摘要为空，无法推进历史锚点。"
    return (
        "invalid",
        _REJECTION_MESSAGES.get(
            detail_reason, "生成的滚动摘要结构不完整，无法推进历史锚点。"
        ),
    )


def validate_generic_summary(summary_text: str, request: SummaryRequest) -> str | None:
    """Domain-agnostic summary guard rejecting empty output and explicit refusals."""
    del request
    if not summary_text.strip():
        return "summary_empty"
    if is_summary_refusal(summary_text):
        return "summary_refused"
    return None


class _PartsContextPolicy(Protocol):
    def assemble_parts(
        self,
        scope_id: str,
        history: Sequence[StoredMessageRecord],
        *,
        current_message_id: int | None = None,
        ephemeral_attachments: Sequence[PreparedAttachment] = (),
        valid_summary: str | None = None,
    ) -> _PartsResult: ...


class _PartsResult(Protocol):
    def messages(self) -> tuple[ModelMessage, ...]: ...


def compute_keep_recent_tokens(budget: ModelBudgetConfig) -> int:
    """Target ~20k recent tokens on default/large windows, scaling down on small ones."""
    return min(
        DEFAULT_KEEP_RECENT_TOKENS,
        max(MIN_KEEP_RECENT_TOKENS, budget.input_budget_tokens // 4),
    )


def history_digest(records: Sequence[StoredMessageRecord]) -> str:
    """Canonical SHA-256 fingerprint of persisted message rows."""
    return storage.message_history_digest(records)


def preventive_turn_state(
    full_history: Sequence[StoredMessageRecord], task_id: str
) -> tuple[int | None, bool]:
    """Return the latest user turn message ID for task_id and whether preventive ran."""
    for record in reversed(full_history):
        if record.task_id == task_id and record.role == "user":
            attempted = bool(
                isinstance(record.meta, Mapping)
                and record.meta.get(PREVENTIVE_ATTEMPTED_META_KEY) is True
            )
            return record.id, attempted
    return None, False


def resolve_active_compaction(
    history: Sequence[StoredMessageRecord],
    compaction: CompactionSummaryView | None,
) -> tuple[CompactionSummaryView | None, tuple[StoredMessageRecord, ...]]:
    """Apply a stored compaction only when its anchor still exists in history."""
    if compaction is None:
        return None, tuple(history)
    anchor = compaction.first_kept_message_id
    if not any(record.id == anchor for record in history):
        return None, tuple(history)
    kept = tuple(record for record in history if record.id >= anchor)
    return compaction, kept


def group_atomic_messages(
    records: Sequence[StoredMessageRecord],
) -> list[tuple[StoredMessageRecord, ...]]:
    """Keep assistant tool_call messages paired with all following tool_result rows."""
    groups: list[tuple[StoredMessageRecord, ...]] = []
    current: list[StoredMessageRecord] = []
    in_tool_batch = False

    for record in records:
        if record.role == "assistant":
            if current:
                groups.append(tuple(current))
                current = []
                in_tool_batch = False
            has_calls = any(
                block.get("type") == "tool_call" for block in record.content
            )
            if has_calls:
                current = [record]
                in_tool_batch = True
            else:
                groups.append((record,))
        elif record.role == "tool_result":
            if in_tool_batch and current:
                current.append(record)
            else:
                if current:
                    groups.append(tuple(current))
                    current = []
                    in_tool_batch = False
                groups.append((record,))
        else:
            if current:
                groups.append(tuple(current))
                current = []
                in_tool_batch = False
            groups.append((record,))

    if current:
        groups.append(tuple(current))
    return groups


def _group_token_cost(group: Sequence[StoredMessageRecord]) -> int:
    return sum(
        context_budget.estimate_message_tokens(msg)
        for msg in build_model_messages(group)
    )


def select_compaction_cut(
    kept_history: Sequence[StoredMessageRecord],
    *,
    task_id: str | None,
    budget: ModelBudgetConfig,
    emergency: bool = False,
    keep_recent_tokens: int | None = None,
    estimate_kept: Callable[[Sequence[StoredMessageRecord]], int] | None = None,
) -> tuple[tuple[StoredMessageRecord, ...], tuple[StoredMessageRecord, ...]] | None:
    """Choose an archive/kept split protecting the current task and tool pairs.

    Prefers complete turn (``prompt``) boundaries while targeting ~20k recent
    tokens (scaled down for smaller windows). When no complete-turn cut reaches
    the target, picks the earliest cut archiving at least one unit to stay as
    close to the target as possible. When the kept tail exceeds the input budget,
    advances toward the current task boundary without ever archiving the current
    task or splitting a tool_call/tool_result pair.
    """
    if not kept_history:
        return None

    groups = group_atomic_messages(kept_history)
    group_starts: list[int] = []
    offset = 0
    for group in groups:
        group_starts.append(offset)
        offset += len(group)

    protected_idx: int | None = None
    if task_id:
        for idx, record in enumerate(kept_history):
            if record.task_id == task_id:
                protected_idx = idx
                break
    if protected_idx is None:
        protected_idx = next(
            (
                idx
                for idx in reversed(range(len(kept_history)))
                if kept_history[idx].kind == "prompt"
            ),
            None,
        )
    if protected_idx is None:
        return None

    # Snap protected start backward so we never land inside an atomic tool batch.
    snapped = 0
    for start in group_starts:
        if start <= protected_idx:
            snapped = start
        else:
            break
    protected_idx = snapped
    if protected_idx <= 0:
        return None

    group_candidates = [start for start in group_starts if 0 < start <= protected_idx]
    if not group_candidates:
        return None

    turn_candidates = [
        start
        for start in group_candidates
        if (kept_history[start].role == "user" and kept_history[start].kind == "prompt")
        or start == protected_idx
    ]
    if not turn_candidates:
        turn_candidates = group_candidates

    group_costs = [_group_token_cost(group) for group in groups]
    suffix_cost: dict[int, int] = {}
    running = 0
    for start, cost in zip(reversed(group_starts), reversed(group_costs), strict=True):
        running += cost
        suffix_cost[start] = running

    target = (
        keep_recent_tokens
        if keep_recent_tokens is not None
        else compute_keep_recent_tokens(budget)
    )
    summary_reserve = min(1_500, budget.input_budget_tokens // 8)

    def _fits(cut_idx: int) -> bool:
        if estimate_kept is not None:
            return (
                estimate_kept(kept_history[cut_idx:]) + summary_reserve
                <= budget.input_budget_tokens
            )
        return suffix_cost[cut_idx] + summary_reserve <= budget.input_budget_tokens

    eligible = [idx for idx in turn_candidates if suffix_cost[idx] >= target]
    chosen = max(eligible) if eligible else min(turn_candidates)

    if not _fits(chosen):
        later_turns = [idx for idx in turn_candidates if idx > chosen]
        for candidate in later_turns:
            chosen = candidate
            if _fits(candidate):
                break
    del emergency

    archived = tuple(kept_history[:chosen])
    kept = tuple(kept_history[chosen:])
    if not archived or not kept:
        return None
    return archived, kept


def default_tool_preview(
    tool_name: str,
    content: str,
    *,
    is_error: bool,
    max_chars: int = MAX_ARCHIVE_TOOL_PREVIEW_CHARS,
) -> str:
    """Generic preview formatter capping each archived tool result with explicit omission."""
    if len(content) <= max_chars:
        return content
    prefix_label = f"[{tool_name}:error] " if is_error else ""
    omitted = len(content) - max_chars
    suffix = f"…（已省略 {omitted} 字符，可回查原工具轨迹）"
    while True:
        keep = max(0, max_chars - len(prefix_label) - len(suffix))
        omitted = len(content) - keep
        suffix = f"…（已省略 {omitted} 字符，可回查原工具轨迹）"
        result = f"{prefix_label}{content[:keep]}{suffix}"
        if len(result) <= max_chars or keep == 0:
            return result[:max_chars]


def format_archived_messages(
    messages: Sequence[StoredMessageRecord],
    *,
    preview_formatter: ArchiveToolPreviewFormatter = default_tool_preview,
    max_tool_preview_chars: int = MAX_ARCHIVE_TOOL_PREVIEW_CHARS,
) -> str:
    """Render archived rows using image placeholders and bounded tool previews."""
    lines: list[str] = []
    for record in messages:
        header = f"[#{record.id} {record.role}/{record.kind}]"
        parts: list[str] = []
        seen_placeholders: set[str] = set()
        for block in record.content:
            btype = block.get("type")
            if btype == "text":
                text = str(block.get("text", "")).strip()
                if text:
                    parts.append(text)
            elif btype == "image":
                placeholder = str(block.get("placeholder", "")).strip() or "[附带图片]"
                if placeholder not in seen_placeholders:
                    seen_placeholders.add(placeholder)
                    parts.append(placeholder)
            elif btype == "tool_call":
                raw_args = block.get("arguments")
                call = ToolCallBlock(
                    id=str(block.get("id", "")),
                    name=str(block.get("name", "")),
                    arguments=dict(raw_args) if isinstance(raw_args, dict) else {},
                )
                args_json = json.dumps(
                    call.arguments, ensure_ascii=False, separators=(",", ":")
                )
                if len(args_json) > 400:
                    omitted = len(args_json) - 360
                    args_json = f"{args_json[:360]}…（参数已省略 {omitted} 字符）"
                parts.append(f"[调用 {call.name} id={call.id}: {args_json}]")
            elif btype == "tool_result":
                tool_name = str(block.get("name", "tool"))
                call_id = str(block.get("tool_call_id", ""))
                is_error = bool(block.get("is_error", False))
                raw_content = str(block.get("content", ""))
                preview = preview_formatter(
                    tool_name,
                    raw_content,
                    is_error=is_error,
                    max_chars=max_tool_preview_chars,
                )
                status_tag = "错误" if is_error else "结果"
                parts.append(f"[工具{status_tag} {tool_name} id={call_id}]\n{preview}")
        body = "\n".join(parts).strip()
        if body:
            lines.append(f"{header} {body}")
    return "\n\n".join(lines)


def default_summary_prompt_builder(
    request: SummaryRequest,
    *,
    preview_formatter: ArchiveToolPreviewFormatter = default_tool_preview,
) -> tuple[ModelMessage, ...]:
    system_prompt = (
        f"请将已有旧摘要与本次新归档对话合并为不超过 {request.max_chars} 字的五段增量滚动摘要。"
        "不要调用工具，不要虚构未出现的事实。"
    )
    old_text = (request.previous_summary or "").strip() or "（无）"
    archive_text = format_archived_messages(
        request.messages,
        preview_formatter=preview_formatter,
        max_tool_preview_chars=MAX_ARCHIVE_TOOL_PREVIEW_CHARS,
    )
    user_prompt = f"【已有旧摘要】\n{old_text}\n\n【本次新归档对话】\n{archive_text}"
    return (
        ModelMessage(role="system", content=(TextBlock(text=system_prompt),)),
        ModelMessage(role="user", content=(TextBlock(text=user_prompt),)),
    )


class ModelSummaryGenerator:
    """Single-call independent summarizer; transient retries stay inside app.llm."""

    def __init__(
        self,
        provider: ModelProvider,
        *,
        prompt_builder: SummaryPromptBuilder | None = None,
        validator: SummaryValidator | None = None,
        max_output_tokens: int = 1_536,
    ) -> None:
        self._provider = provider
        self._prompt_builder = prompt_builder or default_summary_prompt_builder
        self._validator = validator or validate_generic_summary
        self._max_output_tokens = max(120, max_output_tokens)

    def summarize_attempt(self, request: SummaryRequest) -> SummaryAttempt:
        return self._generate_attempt(request, validate=True)

    def _generate_attempt(
        self, request: SummaryRequest, *, validate: bool
    ) -> SummaryAttempt:
        messages = self._prompt_builder(request)
        # Independent summary request: no tools, no cache_key, no cache breakpoints.
        model_request = ModelRequest(
            messages=tuple(
                msg.model_copy(update={"cache_breakpoint": False})
                if msg.cache_breakpoint
                else msg
                for msg in messages
            ),
            tools=(),
            cache_key=None,
            max_output_tokens=min(
                self._max_output_tokens, request.budget.output_tokens
            ),
        )
        estimated_input = context_budget.estimate_input_tokens(model_request)
        if context_budget.exceeds_budget(estimated_input, request.budget):
            raise ModelProtocolError(
                "context_budget_exceeded",
                "摘要请求估算超过模型输入预算，未发送。",
                retryable=False,
                raw_reason="summary_request_exceeds_budget",
            )
        response = self._provider.generate(model_request)
        call_id = new_summary_call_id()
        raw_stop = (response.raw_stop_reason or "").strip().lower()
        if (
            response.stop_reason != "stop"
            or response.tool_calls_truncated
            or raw_stop in _REJECTED_SUMMARY_RAW_STOP_REASONS
            or any(
                isinstance(block, (ToolCallBlock, ToolResultBlock))
                for block in response.content
            )
        ):
            return SummaryAttempt(
                result=None,
                usage=response.usage,
                outcome="rejected_stop",
                detail_reason="summary_rejected",
                call_id=call_id,
            )
        text = "".join(
            block.text for block in response.content if isinstance(block, TextBlock)
        ).strip()
        if not text:
            return SummaryAttempt(
                result=None,
                usage=response.usage,
                outcome="empty",
                detail_reason="summary_empty",
                call_id=call_id,
            )
        if validate:
            rejection = self._validator(text, request)
            if rejection is not None:
                outcome, _ = _rejection_outcome_and_message(rejection)
                return SummaryAttempt(
                    result=None,
                    usage=response.usage,
                    outcome=outcome,
                    detail_reason=rejection,
                    call_id=call_id,
                )
        return SummaryAttempt(
            result=SummaryResult(summary_text=text, usage=response.usage),
            usage=response.usage,
            outcome="accepted",
            call_id=call_id,
        )

    def summarize(self, request: SummaryRequest) -> SummaryResult | None:
        return self.summarize_attempt(request).result


def assemble_with_summary(
    policy: ContextPolicy | None,
    scope_id: str,
    history: Sequence[StoredMessageRecord],
    *,
    current_message_id: int | None = None,
    ephemeral_attachments: Sequence[PreparedAttachment] = (),
    valid_summary: str | None = None,
) -> tuple[ModelMessage, ...]:
    """Assemble context passing valid_summary when the policy supports it."""
    if policy is None:
        base = build_model_messages(
            history,
            current_message_id=current_message_id,
            ephemeral_attachments=ephemeral_attachments,
        )
        if valid_summary:
            return (
                ModelMessage(
                    role="system",
                    content=(
                        TextBlock(text=f"{SUMMARY_SYSTEM_HEADER}\n{valid_summary}"),
                    ),
                ),
                *base,
            )
        return base
    if hasattr(policy, "assemble_parts"):
        parts_policy = cast(_PartsContextPolicy, policy)
        return parts_policy.assemble_parts(
            scope_id,
            history,
            current_message_id=current_message_id,
            ephemeral_attachments=ephemeral_attachments,
            valid_summary=valid_summary,
        ).messages()
    return policy.assemble_messages(
        scope_id,
        history,
        current_message_id=current_message_id,
        ephemeral_attachments=ephemeral_attachments,
    )


class SummaryCoordinator:
    """Implements BudgetCompactor and ContextRecoveryPolicy with optimistic commit."""

    def __init__(
        self,
        *,
        db_settings: storage.KernelDatabaseConfig,
        summary_generator: SummaryGenerator,
        context_policy: ContextPolicy | None = None,
        tool_registry: ToolRegistry | None = None,
        event_bus: SessionEventBus | None = None,
        summary_validator: SummaryValidator | None = None,
        max_summary_chars: int = MAX_SUMMARY_CHARS,
        keep_recent_tokens: int | None = None,
    ) -> None:
        self._db_settings = db_settings
        self._summary_generator = summary_generator
        self._context_policy = context_policy
        self._tool_registry = tool_registry
        self._event_bus = event_bus
        self._summary_validator = summary_validator or validate_generic_summary
        self._max_summary_chars = max_summary_chars
        self._keep_recent_tokens = keep_recent_tokens

    def _invoke_generator(self, request: SummaryRequest) -> SummaryAttempt:
        if isinstance(self._summary_generator, ModelSummaryGenerator):
            # Coordinator owns the single validation gate unless generator carries a distinct custom validator.
            skip_dup = self._summary_generator._validator in (
                validate_generic_summary,
                self._summary_validator,
            )
            return self._summary_generator._generate_attempt(
                request, validate=not skip_dup
            )
        if callable(getattr(self._summary_generator, "summarize_attempt", None)):
            return cast(
                _AttemptSummaryGenerator, self._summary_generator
            ).summarize_attempt(request)
        result = self._summary_generator.summarize(request)
        if result is None:
            return SummaryAttempt(
                result=None,
                usage=None,
                outcome="empty",
                detail_reason="summary_empty",
            )
        return SummaryAttempt(
            result=result,
            usage=result.usage,
            outcome="accepted",
        )

    def _evaluate_attempt(
        self,
        *,
        attempt: SummaryAttempt,
        scope_id: str,
        new_kept: Sequence[StoredMessageRecord],
        summary_request: SummaryRequest,
        before_estimate: int,
        budget: ModelBudgetConfig,
        emergency: bool,
    ) -> str | tuple[CompactionUsageOutcome, str, str]:
        if attempt.result is None:
            detail_reason = attempt.detail_reason or "summary_empty"
            mapped_outcome, message = _rejection_outcome_and_message(detail_reason)
            usage_outcome: CompactionUsageOutcome = (
                "failed" if attempt.outcome == "failed" else mapped_outcome
            )
            return usage_outcome, detail_reason, message

        summary_text = attempt.result.summary_text.strip()
        validation_error = (
            "summary_empty"
            if not summary_text
            else self._summary_validator(summary_text, summary_request)
        )
        if validation_error is not None:
            invalid_outcome, message = _rejection_outcome_and_message(validation_error)
            return invalid_outcome, validation_error, message

        after_estimate = self._estimate_request(
            scope_id, new_kept, summary_text, budget
        )
        if after_estimate >= before_estimate:
            return (
                "not_smaller",
                "summary_not_smaller",
                "生成的摘要未缩小上下文体积，已保留原历史。",
            )
        if emergency and context_budget.exceeds_budget(after_estimate, budget):
            return (
                "over_budget",
                "context_budget_exceeded",
                "压缩后上下文仍超过模型输入预算，请缩小内容或新开会话。",
            )
        return summary_text

    def _record_non_committed_usage(
        self,
        *,
        attempt: SummaryAttempt,
        scope_id: str,
        session_id: str,
        task_id: str,
        history_generation: int,
        reason: CompactionReason,
        outcome: CompactionUsageOutcome,
        detail_reason: str | None,
    ) -> None:
        if attempt.usage is None:
            return
        storage.record_compaction_usage_event(
            self._db_settings,
            call_id=attempt.call_id,
            scope_id=scope_id,
            session_id=session_id,
            task_id=task_id,
            history_generation=history_generation,
            reason=reason,
            outcome=outcome,
            detail_reason=detail_reason,
            usage=attempt.usage,
        )

    def _estimate_request(
        self,
        scope_id: str,
        kept_history: Sequence[StoredMessageRecord],
        summary_text: str | None,
        budget: ModelBudgetConfig,
    ) -> int:
        messages = assemble_with_summary(
            self._context_policy,
            scope_id,
            kept_history,
            valid_summary=summary_text,
        )
        tools = self._tool_registry.definitions() if self._tool_registry else ()
        return context_budget.estimate_input_tokens(
            ModelRequest(
                messages=messages,
                tools=tools,
                max_output_tokens=budget.output_tokens,
            )
        )

    def _compact_once(
        self,
        *,
        scope_id: str,
        session_id: str,
        task_id: str,
        history_generation: int,
        budget: ModelBudgetConfig,
        reason: CompactionReason,
        emergency: bool,
    ) -> ContextRecoveryOutcome:
        full_history, base_compaction = storage.load_history_and_compaction(
            self._db_settings, session_id
        )
        expected_digest = history_digest(full_history)
        valid_compaction, kept_history = resolve_active_compaction(
            full_history, base_compaction
        )
        previous_summary = (
            valid_compaction.summary_text if valid_compaction is not None else None
        )
        before_estimate = self._estimate_request(
            scope_id, kept_history, previous_summary, budget
        )
        cut = select_compaction_cut(
            kept_history,
            task_id=task_id,
            budget=budget,
            emergency=emergency,
            keep_recent_tokens=self._keep_recent_tokens,
            estimate_kept=(
                lambda rows: self._estimate_request(
                    scope_id, rows, previous_summary, budget
                )
            ),
        )
        if cut is None:
            return ContextRecoveryOutcome(
                recovered=False,
                reason="nothing_to_compact",
                message="当前任务上下文已超过预算上限，且没有更早的历史可压缩。请缩小内容或新开会话。",
            )
        archived_slice, new_kept = cut
        new_anchor = new_kept[0]
        if (
            base_compaction is not None
            and new_anchor.id <= base_compaction.first_kept_message_id
        ):
            return ContextRecoveryOutcome(
                recovered=False,
                reason="anchor_not_advanced",
                message="没有可继续归档的更早历史。",
            )

        summary_request = SummaryRequest(
            previous_summary=previous_summary,
            messages=archived_slice,
            budget=budget,
            reason=reason,
            max_chars=self._max_summary_chars,
        )
        try:
            attempt = self._invoke_generator(summary_request)
        except (ModelProtocolError, ValueError) as error:
            code = getattr(error, "code", type(error).__name__)
            logger.warning(
                "Compaction summary failed for session %s (%s)",
                session_id,
                code,
            )
            if code == "context_budget_exceeded":
                return ContextRecoveryOutcome(
                    recovered=False,
                    reason="context_budget_exceeded",
                    message="摘要请求估算超过模型输入预算，无法在不截断的情况下生成滚动摘要。",
                )
            return ContextRecoveryOutcome(
                recovered=False,
                reason="summary_failed",
                message="滚动摘要生成失败，无法压缩更早历史。",
            )
        evaluated = self._evaluate_attempt(
            attempt=attempt,
            scope_id=scope_id,
            new_kept=new_kept,
            summary_request=summary_request,
            before_estimate=before_estimate,
            budget=budget,
            emergency=emergency,
        )
        if isinstance(evaluated, tuple):
            usage_outcome, detail_reason, message = evaluated
            self._record_non_committed_usage(
                attempt=attempt,
                scope_id=scope_id,
                session_id=session_id,
                task_id=task_id,
                history_generation=history_generation,
                reason=reason,
                outcome=usage_outcome,
                detail_reason=detail_reason,
            )
            return ContextRecoveryOutcome(
                recovered=False,
                reason=detail_reason,
                message=message,
            )
        summary_text = evaluated

        committed = storage.commit_compaction_if_matching(
            self._db_settings,
            scope_id=scope_id,
            session_id=session_id,
            task_id=task_id,
            history_generation=history_generation,
            base_compaction_id=base_compaction.id if base_compaction else None,
            base_first_kept_message_id=(
                base_compaction.first_kept_message_id if base_compaction else None
            ),
            expected_history_digest=expected_digest,
            first_kept_message_id=new_anchor.id,
            expected_anchor_digest=history_digest([new_anchor]),
            summary_text=summary_text,
            usage=attempt.usage,
            call_id=attempt.call_id,
            reason=reason,
        )
        if committed is None:
            return ContextRecoveryOutcome(
                recovered=False,
                reason="history_changed",
                message="压缩期间会话历史已变化，已丢弃过时摘要，请同步后重试。",
            )
        if self._event_bus is not None:
            try:
                self._event_bus.publish(
                    session_id,
                    history_generation,
                    "compaction.updated",
                    {
                        "compaction": committed.summary.model_dump(mode="json"),
                        "compaction_count": committed.compaction_count,
                        "compaction_usage": (
                            committed.compaction_usage.model_dump(mode="json")
                            if committed.compaction_usage is not None
                            else None
                        ),
                    },
                )
            except Exception as error:
                logger.warning(
                    "compaction.updated publish failed (%s)", type(error).__name__
                )
        return ContextRecoveryOutcome(recovered=True)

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
        del history, estimated_input_tokens
        outcome = self._compact_once(
            scope_id=scope_id,
            session_id=session_id,
            task_id=task_id,
            history_generation=history_generation,
            budget=budget,
            reason="preventive",
            emergency=False,
        )
        return outcome.recovered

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
    ) -> ContextRecoveryOutcome:
        del usage, attempt
        return self._compact_once(
            scope_id=scope_id,
            session_id=session_id,
            task_id=task_id,
            history_generation=history_generation,
            budget=budget,
            reason=reason,
            emergency=True,
        )
