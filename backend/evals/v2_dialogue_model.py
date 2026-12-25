"""Isolated V2 real-model HTTP dialogue evaluation runner (core-05 and mixed-08 only)."""

from __future__ import annotations

import argparse
import json
import logging
import socket
import sys
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import replace
from pathlib import Path
from threading import Lock
from typing import Any
from unittest.mock import patch
from urllib.parse import urlsplit

import httpx
from pydantic import ValidationError

from app.agent_core import ModelBudgetConfig
from app.llm import (
    HttpModelProvider,
    ModelProtocolError,
    ProviderConfig,
    TokenUsage,
    anthropic_messages,
    build_model_provider,
    openai_chat,
    openai_responses,
    sum_token_usage,
)
from app.llm import local_trace as _local_trace
from app.rental_agent.model_config import V2ModelSettings
from evals import v2_dialogue_judge, v2_dialogue_local_debug
from evals.v2_dialogue_assessment import assess_dialogue_case
from evals.v2_dialogue_evidence import (
    ALLOWED_APPROVAL_STATUSES as _ALLOWED_APPROVAL_STATUSES,
)
from evals.v2_dialogue_evidence import (
    ALLOWED_DECISIONS as _ALLOWED_DECISIONS,
)
from evals.v2_dialogue_evidence import (
    ALLOWED_FAILURE_STAGES as _ALLOWED_FAILURE_STAGES,
)
from evals.v2_dialogue_evidence import (
    ALLOWED_TASK_STATUSES as _ALLOWED_TASK_STATUSES,
)
from evals.v2_dialogue_evidence import (
    ALLOWED_TOOL_NAMES as _ALLOWED_TOOL_NAMES,
)
from evals.v2_dialogue_evidence import (
    SAFE_JUDGE_TAGS as _SAFE_JUDGE_TAGS,
)
from evals.v2_dialogue_evidence import (
    ObservedModelProvider,
    aggregate_token_usage,
    fallback_unassessed_assessment,
    safe_exception_name,
)
from evals.v2_dialogue_intents import ExtraRejectRule, extra_reject_rules_for_case
from evals.v2_dialogue_judge import assert_model_case
from evals.v2_dialogue_local_debug import (
    LocalDebugCaseCapture,
    collect_runtime_raw_ids,
    collect_runtime_secrets,
    safe_local_debug_reason,
    validate_local_debug_paths,
    write_local_debug_run,
)
from evals.v2_dialogue_offline import (
    CASES,
    INPUTS,
    DialogueTurnFailure,
    block_v1_imports,
    execute_v2_case,
    extract_assistant_tool_reasoning,
    source_cases,
    verify_execution_provenance,
)
from evals.v2_dialogue_simulator import (
    CORE_05_SIMULATION_GOAL_SET,
    SIMULATED_CASE,
    Core05UserSimulator,
    RoleHttpCounts,
    RoleRoutingTransport,
)

CASE_CALL_LIMITS: dict[str, int] = {
    "core-05": 20,
    "mixed-08": 20,
}
MAX_MODEL_REQUEST_TIMEOUT_SECONDS = 90.0
DEFAULT_TURN_WAIT_TIMEOUT_SECONDS = 120.0
MAX_EVAL_OUTPUT_TOKENS = 4_096

MANUAL_REVIEW_NOTE_PASS = "仅事实与工具轨迹通过自动校验，模型回复文本语义待人工复核。"
MANUAL_REVIEW_NOTE_FAIL = "自动事实与轨迹校验未通过；文本语义仍待人工复核。"
MANUAL_REVIEW_NOTE_INTENT_PASS = (
    "历史严格轨迹未通过；业务分项通过，但文本语义仍待人工复核。"
)
MANUAL_REVIEW_NOTE_SIMULATED_PASS = (
    "严格旧轨迹判据不适用（动态模拟多轮）；按业务分项评估通过，但文本语义仍待人工复核。"
)
MANUAL_REVIEW_NOTE_SIMULATED_FAIL = "严格旧轨迹判据不适用（动态模拟多轮）；业务分项评估未通过或提前中止，文本语义仍待人工复核。"
_ALLOWED_INTERACTION_MODES = frozenset({"scripted", "intent", "simulated"})

_SAFE_ERROR_MESSAGES: dict[str, str] = {
    "model_not_configured": "未配置对话模型：请补全环境变量或后端配置后重试。",
    "invalid_model_config": "模型配置无效：请检查提供商、地址、模型名与预算参数。",
    "invalid_model_url": "模型端点地址无效：仅支持合法的 http/https 地址。",
    "auth_failed": "模型服务鉴权失败。",
    "rate_limited": "模型服务触发限流。",
    "upstream_http_error": "模型服务返回非成功 HTTP 状态。",
    "upstream_error": "模型流式响应返回上游错误。",
    "transport_error": "模型服务网络传输失败。",
    "stream_interrupted": "模型流式输出中断。",
    "stream_incomplete": "模型流式响应未完整结束。",
    "protocol_error": "模型服务响应不符合预期协议。",
    "invalid_tool_arguments": "模型返回的工具参数格式无效。",
    "content_filtered": "模型响应触发内容安全过滤。",
    "context_window_exceeded": "模型上下文窗口超限。",
    "context_budget_exceeded": "上下文输入预算超限。",
    "model_call_budget_exceeded": "已达到单案模型 HTTP 调用上限，评测已硬停。",
    "disallowed_endpoint": "模型传输被拦截：仅允许访问已配置的模型端点。",
    "redirect_blocked": "模型传输被拦截：禁止 HTTP 重定向。",
    "turn_timeout": "模型单轮等待超时。",
    "missing_approval_card": "未生成预期的待审批卡片。",
    "unexpected_approval_card": "出现了未预期的待审批卡片。",
    "intent_ambiguous": "意图匹配出现歧义，已在提交决定前安全中止。",
    "intent_args_mismatch": "待审批卡片参数与预期意图不一致，已在提交决定前安全中止。",
    "intent_dependency_blocked": "待审批操作的前置依赖尚未完成，已在提交决定前安全中止。",
    "intent_duplicate_write": "出现了重复或超出拒绝次数的待审批操作，已在提交决定前安全中止。",
    "intent_invalid_card": "待审批卡片结构或工具无效，已在提交决定前安全中止。",
    "intent_missing_args": "意图缺少结构化参数，已在提交决定前安全中止。",
    "intent_no_match": "未找到匹配的授权意图，已在提交决定前安全中止。",
    "intent_rejected_dependent_blocked": "已拒绝操作的依赖写入被提出，已在提交决定前安全中止。",
    "intent_unauthorized_turn": "当前用户请求未授权该待审批操作，已在提交决定前安全中止。",
    "invalid_evidence_response": "审批回执与实际决定或卡片不一致，评测已安全中止。",
    "http_error": "本地会话接口返回非成功 HTTP 状态。",
    "output_truncated": "模型输出达到长度上限且未能恢复。",
    "empty_tool_calls": "模型返回空的工具调用批次。",
    "stream_tool_call_mismatch": "模型流式工具调用与完整响应不一致。",
    "empty_tool_call_id": "模型返回了空的工具调用 ID。",
    "invalid_tool_call_id": "模型返回了无效的工具调用 ID。",
    "invalid_tool_call": "模型返回了缺少名称的工具调用。",
    "duplicate_tool_call_id": "模型在同一批返回了重复的工具调用 ID。",
    "invalid_tool_stop_reason": "模型工具调用结束状态无效。",
    "invalid_stop_reason": "模型返回了不支持的结束状态。",
    "empty_model_response": "模型未返回有效内容。",
    "dispatch_failed": "任务调度失败。",
    "cancelled": "任务已取消。",
    "process_interrupted": "后台任务执行中断。",
    "task_failed": "对话任务执行失败。",
    "task_stopped": "对话任务已停止。",
    "task_interrupted": "对话任务已中断。",
    "judge_failed": "事实与轨迹判据校验未通过（文本语义仍需人工复核）。",
    "judge_error": "判据校验发生结构或类型异常（文本语义仍需人工复核）。",
    "simulator_error": "模拟用户模型调用失败，评测已安全中止（非被测 Agent 失败）。",
    "simulator_invalid_output": "模拟用户输出格式无效或违反约束，评测已安全中止（非被测 Agent 失败）。",
    "simulator_turn_limit_exceeded": "模拟用户超过普通用户消息或调用上限，评测已安全中止（非被测 Agent 失败）。",
    "simulator_incomplete_goals": "模拟用户在上限内未完成全部目标，评测已安全中止（非被测 Agent 失败）。",
    "simulator_budget_exceeded": "模拟用户调用触发共享 HTTP 上限，评测已安全中止（非被测 Agent 失败）。",
    "model_error": "模型任务执行失败。",
}

_ALLOWED_MODEL_PROVIDERS = frozenset({"responses", "openai", "anthropic"})
_UNKNOWN_TOOL_LABEL = "unknown_tool"
_TRACE_LABEL_MAP: dict[tuple[str, str], str] = {
    ("search_listings", "workspace"): "search_listings:workspace",
    ("search_listings", "platform"): "search_listings:platform",
}
_ALLOWED_USAGE_STATUSES = frozenset({"not_called", "missing", "partial", "reported"})
_MODEL_CONFIGURED_LABEL = "configured"
_MODEL_UNCONFIGURED_LABEL = "unconfigured"
_SAFE_JUDGE_CONTEXTS = frozenset(
    {
        *CASES,
        *(
            f"{case_id} turn {turn_no}"
            for case_id in CASES
            for turn_no in range(1, len(INPUTS[case_id]) + 1)
        ),
    }
)
_SAFE_JUDGE_EXCEPTION_LABELS: dict[type[BaseException], str] = {
    KeyError: "judge_exception:KeyError",
    TypeError: "judge_exception:TypeError",
    ValueError: "judge_exception:ValueError",
    IndexError: "judge_exception:IndexError",
    AttributeError: "judge_exception:AttributeError",
}
_UNSET = object()


def _safe_error_message(error_code: str) -> str:
    return _SAFE_ERROR_MESSAGES.get(error_code, "模型评测执行失败。")


def _expected_endpoint_url(config: ProviderConfig) -> httpx.URL:
    trimmed = config.base_url.strip()
    try:
        parsed = urlsplit(trimmed)
        _ = parsed.port
    except ValueError:
        raise ValueError("invalid model base URL") from None
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("invalid model base URL")
    if config.provider == "openai":
        raw = openai_chat.endpoint_url(trimmed)
    elif config.provider == "responses":
        raw = openai_responses.endpoint_url(trimmed)
    else:
        raw = anthropic_messages.endpoint_url(trimmed)
    try:
        return httpx.URL(raw)
    except httpx.InvalidURL:
        raise ValueError("invalid model base URL") from None


def _effective_port(url: httpx.URL) -> int:
    if url.port is not None:
        return url.port
    return 443 if url.scheme == "https" else 80


def _same_endpoint(actual: httpx.URL, expected: httpx.URL) -> bool:
    return (
        actual.scheme == expected.scheme
        and actual.host == expected.host
        and _effective_port(actual) == _effective_port(expected)
        and actual.raw_path == expected.raw_path
        and actual.query == expected.query
    )


class _RestrictedModelTransport(httpx.BaseTransport):
    """Enforces exact endpoint pinning, no redirects, no env proxies, and HTTP call caps."""

    def __init__(
        self,
        *,
        expected_url: str | httpx.URL,
        max_http_calls: int,
        inner_transport: httpx.BaseTransport | None = None,
    ) -> None:
        if max_http_calls < 1:
            raise ValueError("max_http_calls must be at least 1")
        self._expected_url = (
            expected_url
            if isinstance(expected_url, httpx.URL)
            else httpx.URL(expected_url)
        )
        self._max_http_calls = max_http_calls
        self._inner = (
            inner_transport
            if inner_transport is not None
            else httpx.HTTPTransport(trust_env=False, proxy=None)
        )
        self._lock = Lock()
        self.http_calls = 0
        self.budget_exceeded = False

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if request.method.upper() != "POST" or not _same_endpoint(
            request.url, self._expected_url
        ):
            raise ModelProtocolError(
                "disallowed_endpoint",
                _safe_error_message("disallowed_endpoint"),
                retryable=False,
                raw_reason="disallowed_endpoint",
            )
        with self._lock:
            if self.http_calls >= self._max_http_calls:
                self.budget_exceeded = True
                raise ModelProtocolError(
                    "model_call_budget_exceeded",
                    _safe_error_message("model_call_budget_exceeded"),
                    retryable=False,
                    raw_reason="model_call_budget_exceeded",
                )
            self.http_calls += 1

        response = self._inner.handle_request(request)
        if 300 <= response.status_code < 400 or response.is_redirect:
            status = response.status_code
            response.close()
            raise ModelProtocolError(
                "redirect_blocked",
                _safe_error_message("redirect_blocked"),
                retryable=False,
                status=status,
                raw_reason=f"redirect_{status}",
            )
        return response

    def close(self) -> None:
        # HttpModelProvider enters/exits a fresh httpx.Client per call; keep inner alive.
        return None

    def shutdown(self) -> None:
        self._inner.close()


@contextmanager
def _suppress_transport_url_logs() -> Generator[None, None, None]:
    targets = [logging.getLogger(name) for name in ("httpx", "httpcore")]
    previous = [logger.level for logger in targets]
    for logger in targets:
        logger.setLevel(logging.CRITICAL)
    try:
        yield
    finally:
        for logger, level in zip(targets, previous, strict=True):
            logger.setLevel(level)


@contextmanager
def _model_runtime_guard(expected_url: httpx.URL) -> Generator[None, None, None]:
    """Block V1 imports, non-model outbound network calls, and raw URL logging."""
    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex
    orig_getaddrinfo = socket.getaddrinfo
    expected_host = (expected_url.host or "").lower()
    expected_port = _effective_port(expected_url)
    allowed_ips: set[str] = set()
    ips_lock = Lock()

    def _is_loopback(host: str | None) -> bool:
        return host in ("127.0.0.1", "::1", "localhost", None)

    def _check_connect(sock: socket.socket, address: Any) -> None:
        if sock.family not in (socket.AF_INET, socket.AF_INET6):
            return
        host = str(address[0])
        port = int(address[1])
        if _is_loopback(host):
            return
        with ips_lock:
            is_expected_ip = host in allowed_ips
        if (is_expected_ip or host.lower() == expected_host) and port == expected_port:
            return
        raise RuntimeError("Network restricted to configured model endpoint")

    def guarded_connect(sock: socket.socket, address: Any) -> Any:
        _check_connect(sock, address)
        return orig_connect(sock, address)

    def guarded_connect_ex(sock: socket.socket, address: Any) -> Any:
        _check_connect(sock, address)
        return orig_connect_ex(sock, address)

    def guarded_getaddrinfo(
        host: Any, port: Any, *args: Any, **kwargs: Any
    ) -> list[Any]:
        host_str = str(host) if host is not None else None
        if _is_loopback(host_str):
            return orig_getaddrinfo(host, port, *args, **kwargs)
        port_int = (
            int(port)
            if isinstance(port, int) or (isinstance(port, str) and port.isdigit())
            else None
        )
        if (
            host_str is not None
            and host_str.lower() == expected_host
            and (port_int is None or port_int == expected_port)
        ):
            results = orig_getaddrinfo(host, port, *args, **kwargs)
            with ips_lock:
                for entry in results:
                    allowed_ips.add(str(entry[4][0]))
            return results
        raise RuntimeError("Network restricted to configured model endpoint")

    with (
        block_v1_imports(),
        _suppress_transport_url_logs(),
        patch.object(socket.socket, "connect", guarded_connect),
        patch.object(socket.socket, "connect_ex", guarded_connect_ex),
        patch.object(socket, "getaddrinfo", guarded_getaddrinfo),
    ):
        yield


def _extract_safe_judge_location(error: BaseException) -> str | None:
    if not isinstance(error, AssertionError):
        for exc_type, label in _SAFE_JUDGE_EXCEPTION_LABELS.items():
            if isinstance(error, exc_type):
                return label
        return "judge_exception:Exception"
    if not error.args:
        return "assertion_failed"
    first = error.args[0]
    ctx = ""
    tag = ""
    if isinstance(first, tuple) and first:
        head = first[0]
        if isinstance(head, str):
            if head in _SAFE_JUDGE_CONTEXTS:
                ctx = head
            elif head in _SAFE_JUDGE_TAGS:
                tag = head
        elif (
            isinstance(head, tuple)
            and head
            and isinstance(head[0], str)
            and head[0] in _SAFE_JUDGE_CONTEXTS
        ):
            ctx = head[0]
        if (
            len(first) >= 2
            and isinstance(first[1], str)
            and first[1] in _SAFE_JUDGE_TAGS
        ):
            tag = first[1]
        elif ctx and not tag:
            tag = "assertion_failed"
    elif isinstance(first, str):
        if first in _SAFE_JUDGE_CONTEXTS:
            ctx = first
        elif first in _SAFE_JUDGE_TAGS:
            tag = first
    if ctx and tag:
        return f"{ctx}: {tag}"
    return ctx or tag or "assertion_failed"


def _safe_tool_name(raw_tool: object) -> str:
    if isinstance(raw_tool, str) and raw_tool in _ALLOWED_TOOL_NAMES:
        return raw_tool
    return _UNKNOWN_TOOL_LABEL


def _safe_choice(raw: object, allowed: frozenset[str], *, fallback: str) -> str:
    if isinstance(raw, str) and raw in allowed:
        return raw
    return fallback


def _safe_int(raw: object) -> int | None:
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    return None


def _safe_usage_model(raw: object) -> TokenUsage | None:
    if not isinstance(raw, Mapping):
        return None
    try:
        return TokenUsage.model_validate(raw)
    except ValidationError:
        return None


def _safe_usage_dict(raw: object) -> dict[str, Any] | None:
    usage = _safe_usage_model(raw)
    return usage.model_dump(mode="json") if usage is not None else None


def _normalize_error_code(error_code: object, *, stage: str) -> str:
    if isinstance(error_code, str) and error_code in _SAFE_ERROR_MESSAGES:
        return error_code
    if (
        stage == "http"
        and isinstance(error_code, str)
        and error_code.startswith("http_")
    ):
        return "http_error"
    if stage == "judge":
        return "judge_error"
    return "model_error"


def _trace_label(trace: Mapping[str, Any]) -> str:
    tool = trace.get("tool")
    scope = trace.get("scope")
    if isinstance(tool, str) and isinstance(scope, str):
        mapped = _TRACE_LABEL_MAP.get((tool, scope))
        if mapped is not None:
            return mapped
    return _safe_tool_name(tool)


def _summarize_assistant_usage(
    assistant_messages: Sequence[Mapping[str, Any]],
    *,
    http_calls: int,
    had_failure: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    if http_calls == 0 and not assistant_messages:
        return None, "not_called"
    usages: list[TokenUsage] = []
    missing_any = False
    for message in assistant_messages:
        raw_usage = message.get("usage") if isinstance(message, Mapping) else None
        parsed_usage = _safe_usage_model(raw_usage)
        if parsed_usage is not None:
            usages.append(parsed_usage)
        else:
            missing_any = True
    summed = sum_token_usage(usages)
    if summed is None:
        return None, "missing"
    if missing_any or had_failure or http_calls > len(assistant_messages):
        return summed.model_dump(mode="json"), "partial"
    return summed.model_dump(mode="json"), "reported"


def _safe_sequence(raw: object) -> Sequence[Any]:
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return raw
    return ()


def _whitelist_turn(
    turn: Mapping[str, Any] | Any,
    assistant_messages: Sequence[Mapping[str, Any]],
    *,
    default_turn: int = 0,
    include_simulation_goal: bool = False,
) -> dict[str, Any]:
    safe_msgs = _safe_sequence(assistant_messages)
    if not isinstance(turn, Mapping):
        turn_usage, usage_status = _summarize_assistant_usage(safe_msgs, http_calls=0)
        return {
            "turn": default_turn,
            "decision": None,
            "task_status": "unknown",
            "pending": None,
            "tools": [],
            "approvals": [],
            "model_calls": 0,
            "usage": turn_usage,
            "usage_status": _safe_choice(
                usage_status, _ALLOWED_USAGE_STATUSES, fallback="missing"
            ),
            "db_summary": {
                "budget": None,
                "listing_count": 0,
                "memory_count": 0,
                "appointments": 0,
            },
        }
    calls = _safe_int(turn.get("model_calls")) or 0
    turn_usage, usage_status = _summarize_assistant_usage(safe_msgs, http_calls=calls)
    raw_db = turn.get("db")
    db: Mapping[str, Any] = raw_db if isinstance(raw_db, Mapping) else {}
    raw_decision = turn.get("decision")
    raw_pending = turn.get("pending")
    turn_no = _safe_int(turn.get("turn"))
    payload: dict[str, Any] = {
        "turn": turn_no if turn_no is not None else default_turn,
        "decision": (
            None
            if raw_decision is None
            else _safe_choice(raw_decision, _ALLOWED_DECISIONS, fallback="unknown")
        ),
        "task_status": _safe_choice(
            turn.get("task_status"), _ALLOWED_TASK_STATUSES, fallback="unknown"
        ),
        "pending": None if raw_pending is None else _safe_tool_name(raw_pending),
        "tools": [
            _trace_label(tr) if isinstance(tr, Mapping) else _UNKNOWN_TOOL_LABEL
            for tr in _safe_sequence(turn.get("new_traces"))
        ],
        "approvals": [
            {
                "tool": _safe_tool_name(a.get("tool")),
                "status": _safe_choice(
                    a.get("status"), _ALLOWED_APPROVAL_STATUSES, fallback="unknown"
                ),
            }
            if isinstance(a, Mapping)
            else {"tool": _UNKNOWN_TOOL_LABEL, "status": "unknown"}
            for a in _safe_sequence(turn.get("approvals"))
        ],
        "model_calls": calls,
        "usage": turn_usage,
        "usage_status": _safe_choice(
            usage_status, _ALLOWED_USAGE_STATUSES, fallback="missing"
        ),
        "db_summary": {
            "budget": _safe_int(db.get("budget")),
            "listing_count": len(_safe_sequence(db.get("listings"))),
            "memory_count": len(_safe_sequence(db.get("memories"))),
            "appointments": _safe_int(db.get("appointments")) or 0,
        },
    }
    if include_simulation_goal:
        goal = _safe_int(turn.get("simulation_goal"))
        if goal is not None and goal in CORE_05_SIMULATION_GOAL_SET:
            payload["simulation_goal"] = goal
    return payload


def _evaluate_assessment(
    *,
    case: str,
    safe_interaction: str,
    safe_turns: Sequence[Any],
    resolved_assessment_failure: dict[str, Any] | None,
    http_calls: int,
    max_http_calls: int,
    platform_queries: int,
    extra_reject_rules: Sequence[ExtraRejectRule],
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "failure": resolved_assessment_failure,
        "http_calls": http_calls,
        "max_http_calls": max_http_calls,
        "platform_queries": platform_queries,
        "match_intents": safe_interaction in ("intent", "simulated"),
        "extra_reject_rules": extra_reject_rules,
    }
    if safe_interaction == "simulated":
        kwargs["simulated"] = True
    try:
        return assess_dialogue_case(case, safe_turns, **kwargs)
    except Exception:
        expected = (
            len(CORE_05_SIMULATION_GOAL_SET)
            if safe_interaction == "simulated"
            else len(INPUTS.get(case, ()))
        )
        return fallback_unassessed_assessment(expected_turns=expected)


def _resolve_manual_review_note(
    *,
    is_simulated: bool,
    effective_passed: bool,
    safe_interaction: str,
    assessment: Mapping[str, Any],
) -> str:
    if is_simulated:
        return (
            MANUAL_REVIEW_NOTE_SIMULATED_PASS
            if effective_passed
            else MANUAL_REVIEW_NOTE_SIMULATED_FAIL
        )
    if effective_passed:
        return MANUAL_REVIEW_NOTE_PASS
    if safe_interaction == "intent" and assessment.get("overall_status") == "passed":
        return MANUAL_REVIEW_NOTE_INTENT_PASS
    return MANUAL_REVIEW_NOTE_FAIL


def _whitelist_report(
    *,
    case: str,
    passed: bool,
    interaction: str = "scripted",
    model_provider: str | None,
    model_name: str,
    http_calls: int,
    max_http_calls: int,
    platform_queries: int,
    turns: Sequence[Mapping[str, Any]],
    turn_assistant_messages: Sequence[Sequence[Mapping[str, Any]]],
    context_metrics: Mapping[str, Any],
    assistant_messages: Sequence[Mapping[str, Any]],
    failure: Mapping[str, Any] | None = None,
    assessment_failure: Mapping[str, Any] | None | object = _UNSET,
    extra_reject_rules: Sequence[ExtraRejectRule] = (),
    usage_http_calls: int | None = None,
    simulator_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    safe_interaction = _safe_choice(
        interaction, _ALLOWED_INTERACTION_MODES, fallback="scripted"
    )
    is_simulated = safe_interaction == "simulated"
    agent_usage_calls = http_calls if usage_http_calls is None else usage_http_calls
    metrics = context_metrics if isinstance(context_metrics, Mapping) else {}
    total_usage = _safe_usage_dict(metrics.get("total_usage"))
    compaction_usage = _safe_usage_dict(metrics.get("compaction_usage"))
    safe_provider = (
        model_provider if model_provider in _ALLOWED_MODEL_PROVIDERS else None
    )
    safe_model_name = (
        _MODEL_CONFIGURED_LABEL if model_name else _MODEL_UNCONFIGURED_LABEL
    )
    safe_turns = _safe_sequence(turns)
    safe_turn_msgs = _safe_sequence(turn_assistant_messages)
    whitelisted_turns = [
        _whitelist_turn(
            turn,
            safe_turn_msgs[i] if i < len(safe_turn_msgs) else (),
            default_turn=i + 1,
            include_simulation_goal=is_simulated,
        )
        for i, turn in enumerate(safe_turns)
    ]
    safe_failure = dict(failure) if isinstance(failure, Mapping) else None
    resolved_assessment_failure = (
        safe_failure
        if assessment_failure is _UNSET
        else (
            dict(assessment_failure)
            if isinstance(assessment_failure, Mapping)
            else None
        )
    )
    assessment = _evaluate_assessment(
        case=case,
        safe_interaction=safe_interaction,
        safe_turns=safe_turns,
        resolved_assessment_failure=resolved_assessment_failure,
        http_calls=http_calls,
        max_http_calls=max_http_calls,
        platform_queries=platform_queries,
        extra_reject_rules=extra_reject_rules,
    )
    effective_passed = (
        (safe_failure is None and assessment.get("overall_status") == "passed")
        if is_simulated
        else bool(passed)
    )
    _, usage_status = _summarize_assistant_usage(
        _safe_sequence(assistant_messages),
        http_calls=agent_usage_calls,
        had_failure=not effective_passed,
    )
    if total_usage is None:
        usage_status = "not_called" if agent_usage_calls == 0 else "missing"
    manual_note = _resolve_manual_review_note(
        is_simulated=is_simulated,
        effective_passed=effective_passed,
        safe_interaction=safe_interaction,
        assessment=assessment,
    )
    report: dict[str, Any] = {
        "case": case if case in CASES else "unknown_case",
        "mode": "model",
        "interaction": safe_interaction,
        "passed": effective_passed,
        "verification_scope": "facts_and_traces_only",
        "manual_review_required": True,
        "manual_review_note": manual_note,
        "model_provider": safe_provider,
        "model_name": safe_model_name,
        "http_calls": http_calls,
        "max_http_calls": max_http_calls,
        "platform_queries": platform_queries,
        "usage": total_usage,
        "compaction_usage": compaction_usage,
        "usage_status": _safe_choice(
            usage_status, _ALLOWED_USAGE_STATUSES, fallback="missing"
        ),
        "turns": whitelisted_turns,
        "failure": safe_failure,
        "assessment": assessment,
    }
    if is_simulated:
        report["strict_judge_status"] = "not_applicable"
        if isinstance(simulator_summary, Mapping):
            report["simulator"] = dict(simulator_summary)
    return report


def _failure_report(
    *,
    case: str,
    stage: str,
    error_code: str,
    max_http_calls: int,
    interaction: str = "scripted",
    model_provider: str | None = None,
    model_name: str = "",
    failed_turn: int | None = None,
    task_status: str | None = None,
    http_status: int | None = None,
    judge_location: str | None = None,
    http_calls: int = 0,
    platform_queries: int = 0,
    turns: Sequence[Mapping[str, Any]] = (),
    turn_assistant_messages: Sequence[Sequence[Mapping[str, Any]]] = (),
    context_metrics: Mapping[str, Any] | None = None,
    assistant_messages: Sequence[Mapping[str, Any]] = (),
    assessment_failure: Mapping[str, Any] | None | object = _UNSET,
    extra_reject_rules: Sequence[ExtraRejectRule] = (),
    usage_http_calls: int | None = None,
    simulator_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    safe_stage = _safe_choice(stage, _ALLOWED_FAILURE_STAGES, fallback="execution")
    safe_code = _normalize_error_code(error_code, stage=safe_stage)
    safe_turn = _safe_int(failed_turn)
    if safe_turn is not None and (safe_turn < 1 or safe_turn > 20):
        safe_turn = None
    safe_http_status = _safe_int(http_status)
    if safe_http_status is not None and not (100 <= safe_http_status <= 599):
        safe_http_status = None
    safe_task_status = (
        None
        if task_status is None
        else _safe_choice(task_status, _ALLOWED_TASK_STATUSES, fallback="unknown")
    )
    failure_payload = {
        "stage": safe_stage,
        "error_code": safe_code,
        "failed_turn": safe_turn,
        "task_status": safe_task_status,
        "http_status": safe_http_status,
        "judge_location": judge_location,
        "message": _safe_error_message(safe_code),
    }
    return _whitelist_report(
        case=case,
        passed=False,
        interaction=interaction,
        model_provider=model_provider,
        model_name=model_name,
        http_calls=http_calls,
        max_http_calls=max_http_calls,
        platform_queries=platform_queries,
        turns=turns,
        turn_assistant_messages=turn_assistant_messages,
        context_metrics=context_metrics or {},
        assistant_messages=assistant_messages,
        failure=failure_payload,
        assessment_failure=(
            failure_payload if assessment_failure is _UNSET else assessment_failure
        ),
        extra_reject_rules=extra_reject_rules,
        usage_http_calls=usage_http_calls,
        simulator_summary=simulator_summary,
    )


def _resolve_model_runtime_config(
    *,
    _env_file: Any = _UNSET,
) -> tuple[V2ModelSettings, ProviderConfig, ModelBudgetConfig, httpx.URL]:
    try:
        settings = (
            V2ModelSettings()
            if _env_file is _UNSET
            else V2ModelSettings(_env_file=_env_file)
        )
    except (ValidationError, ValueError, OSError):
        raise ValueError("invalid_model_config") from None

    if not settings.is_configured:
        raise ValueError("model_not_configured")

    raw_config = settings.to_provider_config()
    if raw_config is None:
        raise ValueError("model_not_configured")

    bounded_timeout = min(raw_config.timeout_seconds, MAX_MODEL_REQUEST_TIMEOUT_SECONDS)
    bounded_output = min(settings.output_tokens, MAX_EVAL_OUTPUT_TOKENS)
    provider_config = replace(
        raw_config,
        timeout_seconds=bounded_timeout,
        max_retries=0,
    )
    budget = ModelBudgetConfig(
        context_tokens=settings.context_tokens,
        output_tokens=bounded_output,
    )
    try:
        expected_url = _expected_endpoint_url(provider_config)
    except (ValueError, httpx.InvalidURL):
        raise ValueError("invalid_model_url") from None
    return settings, provider_config, budget, expected_url


def _fallback_diagnostics_error(*, case: str, exc: BaseException) -> dict[str, Any]:
    return {
        "case": case if case in CASES else "unknown_case",
        "mode": "model",
        "status": "diagnostics_error",
        "error_code": "diagnostics_error",
        "error_type": safe_exception_name(exc),
    }


def _extract_efficiency_token_usage(
    diagnostics: Mapping[str, Any] | None,
    provider: ObservedModelProvider | None,
) -> Mapping[str, Any] | None:
    if isinstance(diagnostics, Mapping):
        efficiency = diagnostics.get("efficiency")
        if isinstance(efficiency, Mapping):
            token_usage = efficiency.get("token_usage")
            if isinstance(token_usage, Mapping):
                return token_usage
    records = _safe_sequence(getattr(provider, "records", None))
    if records:
        try:
            return aggregate_token_usage(records)
        except (KeyError, TypeError, AttributeError, ValueError):
            return None
    return None


def _apply_observed_token_usage(
    report: dict[str, Any],
    *,
    provider: ObservedModelProvider | None,
    diagnostics: Mapping[str, Any] | None,
) -> None:
    token_usage = _extract_efficiency_token_usage(diagnostics, provider)
    if token_usage is None:
        return
    raw_status = token_usage.get("status")
    if raw_status == "not_called":
        return
    resolved_usage = _safe_usage_dict(
        {
            "input_tokens": token_usage.get("input_tokens"),
            "output_tokens": token_usage.get("output_tokens"),
            "total_tokens": token_usage.get("total_tokens"),
            "cache_read_tokens": token_usage.get("cache_read_tokens"),
            "cache_write_tokens": token_usage.get("cache_write_tokens"),
        }
    )
    if resolved_usage is None:
        http_calls = _safe_int(report.get("http_calls")) or 0
        has_records = bool(_safe_sequence(getattr(provider, "records", None)))
        report["usage"] = None
        report["usage_status"] = (
            "missing" if (has_records or http_calls > 0) else "not_called"
        )
        return
    report["usage"] = resolved_usage
    report["usage_status"] = _safe_choice(
        raw_status, _ALLOWED_USAGE_STATUSES, fallback="missing"
    )


def _attach_model_diagnostics(
    *,
    case: str,
    turns: Sequence[Mapping[str, Any]],
    provider: ObservedModelProvider | None,
    report: dict[str, Any],
) -> dict[str, Any]:
    try:
        from evals.v2_dialogue_diagnostics import build_model_diagnostics

        diagnostics = build_model_diagnostics(
            case=case,
            turns=[dict(t) if isinstance(t, Mapping) else t for t in turns],
            provider=provider,
            report=dict(report),
        )
        if not isinstance(diagnostics, Mapping):
            raise TypeError("build_model_diagnostics must return a mapping")
        report["diagnostics"] = dict(diagnostics)
    except Exception as exc:
        report["diagnostics"] = _fallback_diagnostics_error(case=case, exc=exc)
    with suppress(Exception):
        _apply_observed_token_usage(
            report,
            provider=provider,
            diagnostics=report.get("diagnostics"),
        )
    return report


def _render_diagnostics_markdown(reports: Sequence[Mapping[str, Any]]) -> str:
    from evals.v2_dialogue_diagnostics import render_model_diagnostics

    sections: list[str] = []
    for report in reports:
        safe_case = (
            report.get("case") if report.get("case") in CASES else "unknown_case"
        )
        diag = report.get("diagnostics")
        if not isinstance(diag, Mapping):
            sections.append(
                f"## Case: {safe_case}\n\n- **Diagnostics Status**: `missing`\n"
            )
            continue
        if diag.get("status") == "diagnostics_error":
            err_type = (
                diag.get("error_type")
                if isinstance(diag.get("error_type"), str)
                else "Exception"
            )
            sections.append(
                f"## Case: {safe_case}\n\n"
                f"- **Diagnostics Status**: `diagnostics_error` (`{err_type}`)\n"
            )
            continue
        try:
            rendered = render_model_diagnostics(dict(diag))
            if not isinstance(rendered, str):
                raise TypeError("render_model_diagnostics must return str")
            sections.append(rendered.rstrip("\n") + "\n")
        except Exception as exc:
            sections.append(
                f"## Case: {safe_case}\n\n"
                f"- **Diagnostics Status**: `diagnostics_render_error` (`{safe_exception_name(exc)}`)\n"
            )
    return "\n".join(sections)


def _record_local_debug_capture(
    collector: list[LocalDebugCaseCapture] | None,
    *,
    case: str,
    report: Mapping[str, Any],
    trace_snapshot: Mapping[str, Any],
    observed_provider: ObservedModelProvider | None,
    runtime_secrets: tuple[str, ...],
    collection_failed: bool = False,
    forced_reason: str | None = None,
) -> None:
    if collector is None:
        return
    try:
        if collection_failed or forced_reason is not None:
            collector.append(
                LocalDebugCaseCapture(
                    case=case,
                    report={},
                    provenance=None,
                    provenance_error=safe_local_debug_reason(
                        forced_reason, fallback="local_debug_error"
                    ),
                    turn_replies={},
                    extra_secrets=(),
                    extra_raw_ids=(),
                )
            )
            return
        provenance = trace_snapshot.get("local_debug_provenance")
        if not verify_execution_provenance(provenance, expected_case=case):
            collector.append(
                LocalDebugCaseCapture(
                    case=case,
                    report={},
                    provenance=None,
                    provenance_error=safe_local_debug_reason(
                        trace_snapshot.get("local_debug_provenance_error"),
                        fallback="unverified_execution_source",
                    ),
                    turn_replies={},
                    extra_secrets=(),
                    extra_raw_ids=(),
                )
            )
            return
        raw_replies = trace_snapshot.get("local_debug_turn_replies")
        session_ids = trace_snapshot.get("local_debug_session_ids")
        collector.append(
            LocalDebugCaseCapture(
                case=case,
                report=report,
                provenance=provenance,
                provenance_error=None,
                turn_replies=dict(raw_replies)
                if isinstance(raw_replies, Mapping)
                else {},
                extra_secrets=runtime_secrets,
                extra_raw_ids=collect_runtime_raw_ids(
                    observed_provider,
                    session_ids if isinstance(session_ids, Sequence) else (),
                ),
            )
        )
    except Exception:
        with suppress(Exception):
            collector.append(
                LocalDebugCaseCapture(
                    case=case,
                    report={},
                    provenance=None,
                    provenance_error="local_debug_error",
                    turn_replies={},
                    extra_secrets=(),
                    extra_raw_ids=(),
                )
            )


def _build_eval_trace(
    case: str,
    out_dir: Path,
    secrets: tuple[str, ...],
    *,
    sim_recorder: _local_trace.LocalTraceRecorder | None = None,
) -> tuple[_local_trace.LocalTraceRecorder, Callable[[Any, Path], Any]]:
    recorder = _local_trace.LocalTraceRecorder()
    omitted_fields = {"reasoning", "traces", "new_traces", "platform_requests"}

    def _activate(provenance: Any, folder: Path) -> Any:
        debug_dir, path_error = validate_local_debug_paths(
            out_dir=out_dir, execution_dirs=(folder,)
        )
        if (
            path_error
            or debug_dir is None
            or not verify_execution_provenance(provenance, expected_case=case)
        ):
            return None
        trace_root = (
            debug_dir.parent / "v2-local-trace"
            if v2_dialogue_local_debug.LOCAL_DEBUG_ROOT
            and _local_trace.LOCAL_TRACE_ROOT is None
            else None
        )
        if not recorder.activate(
            f"eval-{case}-",
            trace_root=trace_root,
            protected_paths=(out_dir, debug_dir, folder),
            extra_secrets=secrets,
        ):
            return None
        if sim_recorder is not None and not sim_recorder.activate(
            f"eval-{case}-sim-",
            trace_root=trace_root,
            protected_paths=(out_dir, debug_dir, folder),
            extra_secrets=secrets,
        ):
            recorder.close()
            return None
        return lambda turn_record: recorder.write_event(
            "turn_snapshot",
            {
                key: value
                for key, value in turn_record.items()
                if key not in omitted_fields
            }
            | {"case": case},
        )

    return recorder, _activate


def _build_model_transport_bundle(
    *,
    case: str,
    root: Path,
    interaction: str,
    provider_config: ProviderConfig,
    expected_url: httpx.URL,
    call_limit: int,
    transport: httpx.BaseTransport | None,
    local_trace_enabled: bool,
    runtime_secrets: tuple[str, ...],
) -> tuple[
    _RestrictedModelTransport,
    ObservedModelProvider,
    _local_trace.LocalTraceRecorder | None,
    _local_trace.LocalTraceRecorder | None,
    Callable[[Any, Path], Any] | None,
    RoleHttpCounts | None,
    Core05UserSimulator | None,
]:
    """Assemble shared _RestrictedModelTransport plus isolated agent/simulator roles."""
    is_simulated = interaction == "simulated"
    sim_trace_rec = (
        _local_trace.LocalTraceRecorder()
        if is_simulated and local_trace_enabled
        else None
    )
    trace_rec, local_trace_hook = (
        _build_eval_trace(case, root, runtime_secrets, sim_recorder=sim_trace_rec)
        if local_trace_enabled
        else (None, None)
    )
    role_counts = RoleHttpCounts() if is_simulated else None
    if is_simulated and role_counts is not None:
        base_transport = transport or httpx.HTTPTransport(trust_env=False, proxy=None)
        inner: httpx.BaseTransport | None = RoleRoutingTransport(
            base_transport=base_transport,
            role_counts=role_counts,
            agent_trace_transport=(
                _local_trace.TracingTransport(base_transport, trace_rec)
                if trace_rec is not None
                else None
            ),
            simulator_trace_transport=(
                _local_trace.TracingTransport(base_transport, sim_trace_rec)
                if sim_trace_rec is not None
                else None
            ),
        )
    else:
        inner = (
            _local_trace.TracingTransport(
                transport or httpx.HTTPTransport(trust_env=False, proxy=None), trace_rec
            )
            if trace_rec
            else transport
        )
    guarded_transport = _RestrictedModelTransport(
        expected_url=expected_url,
        max_http_calls=call_limit,
        inner_transport=inner,
    )
    http_provider: HttpModelProvider = build_model_provider(
        provider_config, transport=guarded_transport
    )
    observed_provider = ObservedModelProvider(
        _local_trace.TracingModelProvider(http_provider, trace_rec)
        if trace_rec
        else http_provider,
        is_offline_fixture=False,
    )
    simulator: Core05UserSimulator | None = None
    if is_simulated:
        sim_http_provider: Any = build_model_provider(
            provider_config, transport=guarded_transport
        )
        if sim_trace_rec is not None:
            sim_http_provider = _local_trace.TracingModelProvider(
                sim_http_provider, sim_trace_rec
            )
        simulator = Core05UserSimulator(
            provider=sim_http_provider,
            source_turns=source_cases()[case]["turns"],
            role_counts=role_counts,
            budget_exceeded=lambda: guarded_transport.budget_exceeded,
        )
    return (
        guarded_transport,
        observed_provider,
        trace_rec,
        sim_trace_rec,
        local_trace_hook,
        role_counts,
        simulator,
    )


def _finalize_execution_report(
    *,
    case: str,
    interaction: str,
    result: Mapping[str, Any],
    call_limit: int,
    provider_name: str,
    model_name: str,
    total_http_calls: int,
    usage_http_calls: int,
    extra_reject_rules: Sequence[ExtraRejectRule],
    simulator_summary: Mapping[str, Any] | None,
) -> dict[str, Any]:
    turns = result["turns"]
    if interaction == "simulated":
        return _whitelist_report(
            case=case,
            interaction=interaction,
            passed=False,
            model_provider=provider_name,
            model_name=model_name,
            http_calls=total_http_calls,
            max_http_calls=call_limit,
            platform_queries=int(result["platform_queries"]),
            turns=turns,
            turn_assistant_messages=result["turn_assistant_messages"],
            context_metrics=result["context_metrics"],
            assistant_messages=result["assistant_messages"],
            extra_reject_rules=extra_reject_rules,
            usage_http_calls=usage_http_calls,
            simulator_summary=simulator_summary,
        )
    use_intents = interaction == "intent"
    try:
        assert_model_case(case, turns)
    except Exception as error:
        return _failure_report(
            case=case,
            interaction=interaction,
            stage="judge",
            error_code=(
                "judge_failed" if isinstance(error, AssertionError) else "judge_error"
            ),
            max_http_calls=call_limit,
            model_provider=provider_name,
            model_name=model_name,
            judge_location=_extract_safe_judge_location(error),
            http_calls=total_http_calls,
            platform_queries=int(result["platform_queries"]),
            turns=turns,
            turn_assistant_messages=result["turn_assistant_messages"],
            context_metrics=result["context_metrics"],
            assistant_messages=result["assistant_messages"],
            assessment_failure=None
            if use_intents and isinstance(error, AssertionError)
            else _UNSET,
            extra_reject_rules=extra_reject_rules,
        )
    return _whitelist_report(
        case=case,
        interaction=interaction,
        passed=True,
        model_provider=provider_name,
        model_name=model_name,
        http_calls=total_http_calls,
        max_http_calls=call_limit,
        platform_queries=int(result["platform_queries"]),
        turns=turns,
        turn_assistant_messages=result["turn_assistant_messages"],
        context_metrics=result["context_metrics"],
        assistant_messages=result["assistant_messages"],
        extra_reject_rules=extra_reject_rules,
    )


def run_model_case(
    case: str,
    root: Path,
    *,
    interaction: str = "scripted",
    transport: httpx.BaseTransport | None = None,
    max_http_calls: int | None = None,
    turn_timeout_seconds: float | None = None,
    _env_file: Any = _UNSET,
    local_debug_collector: list[LocalDebugCaseCapture] | None = None,
) -> dict[str, Any]:
    """Run one V2 dialogue case against the formal HttpModelProvider with strict guards."""
    if case not in CASES:
        raise ValueError(f"unsupported model eval case: {case}")
    if interaction not in _ALLOWED_INTERACTION_MODES:
        raise ValueError(f"unsupported interaction mode: {interaction}")
    if interaction == "simulated" and case != SIMULATED_CASE:
        raise ValueError(
            f"simulated interaction is only supported for {SIMULATED_CASE}, got: {case}"
        )
    use_intents = interaction in ("intent", "simulated")
    extra_reject_rules = extra_reject_rules_for_case(case) if use_intents else ()

    cap = CASE_CALL_LIMITS[case]
    if max_http_calls is not None:
        if max_http_calls < 1 or max_http_calls > cap:
            raise ValueError(f"max_http_calls must be between 1 and {cap}")
        call_limit = max_http_calls
    else:
        call_limit = cap

    local_debug_enabled = local_debug_collector is not None
    runtime_secrets: tuple[str, ...] = ()
    local_debug_secret_error = False
    if local_debug_enabled:
        try:
            runtime_secrets = collect_runtime_secrets()
        except Exception:
            runtime_secrets = ()
            local_debug_secret_error = True
    try:
        settings, provider_config, budget, expected_url = _resolve_model_runtime_config(
            _env_file=_env_file
        )
    except ValueError as error:
        report = _attach_model_diagnostics(
            case=case,
            turns=(),
            provider=None,
            report=_failure_report(
                case=case,
                interaction=interaction,
                stage="config",
                error_code=str(error),
                max_http_calls=call_limit,
                extra_reject_rules=extra_reject_rules,
            ),
        )
        _record_local_debug_capture(
            local_debug_collector,
            case=case,
            report=report,
            trace_snapshot={},
            observed_provider=None,
            runtime_secrets=runtime_secrets,
            collection_failed=local_debug_secret_error,
            forced_reason="unverified_execution_source",
        )
        return report

    if local_debug_enabled and not local_debug_secret_error:
        try:
            runtime_secrets = collect_runtime_secrets(settings, provider_config)
        except Exception:
            runtime_secrets = ()
            local_debug_secret_error = True

    provider_name = provider_config.provider
    model_name = provider_config.model
    wait_timeout = (
        turn_timeout_seconds
        if turn_timeout_seconds is not None
        else max(
            DEFAULT_TURN_WAIT_TIMEOUT_SECONDS,
            min(provider_config.timeout_seconds * 2.0, 180.0),
        )
    )
    trace_snapshot: dict[str, Any] = {}
    (
        guarded_transport,
        observed_provider,
        trace_rec,
        sim_trace_rec,
        local_trace_hook,
        role_counts,
        simulator,
    ) = _build_model_transport_bundle(
        case=case,
        root=root,
        interaction=interaction,
        provider_config=provider_config,
        expected_url=expected_url,
        call_limit=call_limit,
        transport=transport,
        local_trace_enabled=local_debug_enabled and not local_debug_secret_error,
        runtime_secrets=runtime_secrets,
    )
    agent_counter = (
        (lambda: role_counts.snapshot()[0])
        if role_counts is not None
        else (lambda: guarded_transport.http_calls)
    )
    report: dict[str, Any]
    diag_turns: Sequence[Mapping[str, Any]]
    try:
        with _model_runtime_guard(expected_url):
            try:
                result = execute_v2_case(
                    case,
                    root,
                    model_provider=observed_provider,
                    model_settings=settings,
                    budget=budget,
                    turn_timeout_seconds=wait_timeout,
                    call_counter=agent_counter,
                    request_counter=lambda: observed_provider.call_count,
                    reasoning_extractor=lambda _start, msgs: (
                        extract_assistant_tool_reasoning(msgs)
                    ),
                    decision_validator=None
                    if use_intents
                    else (
                        lambda c, t, card, dec: (
                            v2_dialogue_judge.validate_model_decision(c, t, card, dec)
                        )
                    ),
                    include_trace_status=True,
                    fail_on_terminal_error=True,
                    match_intents=use_intents,
                    extra_reject_rules=extra_reject_rules,
                    user_simulator=simulator,
                    capture_trace=True,
                    trace_snapshot=trace_snapshot,
                    capture_local_debug=local_debug_enabled,
                    local_trace_hook=local_trace_hook,
                )
            except DialogueTurnFailure as failure:
                error_code = (
                    "model_call_budget_exceeded"
                    if guarded_transport.budget_exceeded
                    and not failure.error_code.startswith("simulator_")
                    else failure.error_code
                )
                judge_location = (
                    _extract_safe_judge_location(failure.judge_error)
                    if failure.judge_error is not None
                    else None
                )
                report = _failure_report(
                    case=case,
                    interaction=interaction,
                    stage=failure.stage,
                    error_code=error_code,
                    max_http_calls=call_limit,
                    model_provider=provider_name,
                    model_name=model_name,
                    failed_turn=failure.failed_turn,
                    task_status=failure.task_status,
                    http_status=failure.http_status,
                    judge_location=judge_location,
                    http_calls=guarded_transport.http_calls,
                    platform_queries=failure.platform_queries,
                    turns=failure.turns,
                    turn_assistant_messages=failure.turn_assistant_messages,
                    context_metrics=failure.context_metrics,
                    assistant_messages=failure.assistant_messages,
                    extra_reject_rules=extra_reject_rules,
                    usage_http_calls=agent_counter(),
                    simulator_summary=simulator.summary() if simulator else None,
                )
                snapshot_turns = trace_snapshot.get("turns")
                diag_turns = (
                    list(snapshot_turns)
                    if isinstance(snapshot_turns, Sequence) and snapshot_turns
                    else (
                        [*failure.turns, failure.partial_turn]
                        if isinstance(failure.partial_turn, Mapping)
                        else list(failure.turns)
                    )
                )
                result = None
            except Exception:
                settled_turns = list(trace_snapshot.get("settled_turns") or ())
                report = _failure_report(
                    case=case,
                    interaction=interaction,
                    stage="execution",
                    error_code="model_error",
                    max_http_calls=call_limit,
                    model_provider=provider_name,
                    model_name=model_name,
                    http_calls=guarded_transport.http_calls,
                    platform_queries=int(trace_snapshot.get("platform_queries") or 0),
                    turns=settled_turns,
                    turn_assistant_messages=(
                        trace_snapshot.get("turn_assistant_messages") or ()
                    ),
                    context_metrics=trace_snapshot.get("context_metrics") or {},
                    assistant_messages=(trace_snapshot.get("assistant_messages") or ()),
                    extra_reject_rules=extra_reject_rules,
                    usage_http_calls=agent_counter(),
                    simulator_summary=simulator.summary() if simulator else None,
                )
                diag_turns = list(trace_snapshot.get("turns") or settled_turns)
                result = None

        if result is not None:
            diag_turns = list(result["turns"])
            report = _finalize_execution_report(
                case=case,
                interaction=interaction,
                result=result,
                call_limit=call_limit,
                provider_name=provider_name,
                model_name=model_name,
                total_http_calls=guarded_transport.http_calls,
                usage_http_calls=agent_counter(),
                extra_reject_rules=extra_reject_rules,
                simulator_summary=simulator.summary() if simulator else None,
            )
    finally:
        guarded_transport.shutdown()
        if trace_rec is not None:
            trace_rec.close()
        if sim_trace_rec is not None:
            sim_trace_rec.close()

    final_report = _attach_model_diagnostics(
        case=case,
        turns=diag_turns,
        provider=observed_provider,
        report=report,
    )
    _record_local_debug_capture(
        local_debug_collector,
        case=case,
        report=final_report,
        trace_snapshot=trace_snapshot,
        observed_provider=observed_provider,
        runtime_secrets=runtime_secrets,
        collection_failed=local_debug_secret_error,
    )
    return final_report


def _format_usage_line(report: Mapping[str, Any]) -> str:
    usage = report.get("usage")
    status = report.get("usage_status", "missing")
    if isinstance(usage, Mapping):
        return (
            f"usage={status}(in={usage.get('input_tokens')},"
            f"out={usage.get('output_tokens')},total={usage.get('total_tokens')})"
        )
    return f"usage={status}"


def _format_assessment_summary(report: Mapping[str, Any]) -> str:
    assessment = report.get("assessment")
    if not isinstance(assessment, Mapping):
        return ""
    goals = assessment.get("goal_completion") or {}
    hard = assessment.get("hard_failures") or {}
    closure = assessment.get("closure") or {}
    if report.get("interaction") in ("intent", "simulated"):
        order = assessment.get("execution_order") or {}
        manual = assessment.get("manual_review") or {}
        return (
            f", assessment={assessment.get('overall_status')}"
            f"(hard={hard.get('status')},goals={goals.get('achieved')}/{goals.get('total')},"
            f"order={order.get('status')},closure={closure.get('status')},"
            f"manual={manual.get('status')})"
        )
    return (
        f", assessment={assessment.get('overall_status')}"
        f"(goals={goals.get('achieved')}/{goals.get('total')},"
        f"hard={hard.get('count')},closure={closure.get('status')})"
    )


def _print_case_summary(report: Mapping[str, Any]) -> None:
    assess_part = _format_assessment_summary(report)
    if report.get("interaction") == "simulated":
        failure = report.get("failure") or {}
        sim = report.get("simulator") or {}
        fail_part = (
            ""
            if not failure
            else f", stage={failure.get('stage')}, code={failure.get('error_code')}, turn={failure.get('failed_turn')}"
        )
        print(
            f"{report['case']}: interaction=simulated, strict=N/A"
            f"{fail_part}, http_calls={report['http_calls']}/{report['max_http_calls']}, "
            f"{_format_usage_line(report)}{assess_part}, "
            f"simulator={sim.get('status')}(calls={sim.get('logical_calls')}/{sim.get('max_logical_calls')},"
            f"msgs={sim.get('user_messages_sent')}/{sim.get('max_user_messages')},"
            f"goals={sim.get('goals_visited')})"
        )
        return
    if report.get("interaction") == "intent":
        strict_label = "PASS" if report["passed"] else "FAIL"
        failure = report.get("failure") or {}
        loc = failure.get("judge_location")
        fail_part = (
            ""
            if report["passed"]
            else f", stage={failure.get('stage')}, code={failure.get('error_code')}, turn={failure.get('failed_turn')}"
            + (f", location={loc}" if loc else "")
        )
        print(
            f"{report['case']}: interaction=intent, strict={strict_label}"
            f"{fail_part}, http_calls={report['http_calls']}/{report['max_http_calls']}, "
            f"{_format_usage_line(report)}{assess_part}"
        )
        return
    if report["passed"]:
        print(
            f"{report['case']}: PASS ({MANUAL_REVIEW_NOTE_PASS}), "
            f"http_calls={report['http_calls']}/{report['max_http_calls']}, "
            f"{_format_usage_line(report)}{assess_part}"
        )
        return
    failure = report.get("failure") or {}
    loc = failure.get("judge_location")
    loc_part = f", location={loc}" if loc else ""
    print(
        f"{report['case']}: FAIL, stage={failure.get('stage')}, "
        f"code={failure.get('error_code')}, turn={failure.get('failed_turn')}, "
        f"http_calls={report['http_calls']}/{report['max_http_calls']}"
        f"{loc_part}{assess_part}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["model"], required=True)
    parser.add_argument(
        "--interaction",
        choices=("scripted", "intent", "simulated"),
        default="scripted",
        help="Interaction mode: 'scripted' (default strict baseline), 'intent' (intent-matched approvals), or 'simulated' (core-05 dynamic user simulator).",
    )
    parser.add_argument("--case", choices=CASES, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--local-debug",
        action="store_true",
        default=False,
        help="Write local-only debug artifacts under .scratch/v2-dialogue-debug/ after provenance checks.",
    )
    args = parser.parse_args()

    selected_cases = list(dict.fromkeys(args.case))
    if args.interaction == "simulated" and any(
        case != SIMULATED_CASE for case in selected_cases
    ):
        parser.error(f"--interaction simulated is only supported for {SIMULATED_CASE}")
    args.out.mkdir(parents=True, exist_ok=True)
    local_debug_collector: list[LocalDebugCaseCapture] | None = (
        [] if args.local_debug else None
    )
    reports = [
        run_model_case(
            case,
            args.out,
            interaction=args.interaction,
            local_debug_collector=local_debug_collector,
        )
        if args.local_debug
        else run_model_case(case, args.out, interaction=args.interaction)
        for case in selected_cases
    ]
    (args.out / "evidence.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    try:
        diagnostics_md = _render_diagnostics_markdown(reports)
    except Exception as exc:
        diagnostics_md = (
            "# V2 Model Dialogue Diagnostics\n\n"
            f"- **Status**: `diagnostics_render_error` (`{safe_exception_name(exc)}`)\n"
        )
    (args.out / "diagnostics.md").write_text(diagnostics_md, encoding="utf-8")
    for report in reports:
        _print_case_summary(report)
    if args.local_debug:
        try:
            debug_result = write_local_debug_run(
                local_debug_collector or (), out_dir=args.out
            )
            if debug_result.generated:
                print(
                    f"local_debug: generated (run_id={debug_result.run_id}, "
                    f"cases={','.join(debug_result.written_cases)})"
                )
            else:
                safe_reason = safe_local_debug_reason(
                    debug_result.reason, fallback="local_debug_error"
                )
                print(f"local_debug: not_generated (reason={safe_reason})")
        except Exception:
            print("local_debug: not_generated (reason=local_debug_error)")
    if not all(report["passed"] for report in reports):
        sys.exit(1)


if __name__ == "__main__":
    main()
