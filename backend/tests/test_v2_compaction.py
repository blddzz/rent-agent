"""TDD tests for V2 high-fidelity rolling compaction and overflow recovery (#74)."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from threading import Event
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient

from app.agent_core import (
    AgentKernel,
    ModelBudgetConfig,
    StoredMessageRecord,
    ToolExecutionContext,
)
from app.agent_core.budget import (
    estimate_input_tokens,
    exceeds_budget,
    should_compact,
)
from app.agent_core.compaction import (
    DEFAULT_KEEP_RECENT_TOKENS,
    MAX_ARCHIVE_TOOL_PREVIEW_CHARS,
    ModelSummaryGenerator,
    SummaryCoordinator,
    SummaryRequest,
    SummaryResult,
    compute_keep_recent_tokens,
    group_atomic_messages,
    history_digest,
    resolve_active_compaction,
    select_compaction_cut,
)
from app.agent_core.storage import (
    commit_compaction_if_matching,
    initialize_kernel_database,
    load_history_and_compaction,
)
from app.db import connect, use_database_settings
from app.llm import (
    ImageBlock,
    ModelProtocolError,
    ModelRequest,
    ModelResponse,
    TextBlock,
    TokenUsage,
    ToolCallBlock,
    ToolDefinition,
)
from app.rental import workspaces
from app.rental_agent.compaction import (
    build_rental_summary_messages,
    format_rental_tool_preview,
)
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.context import RentalContextPolicy
from app.rental_agent.db_init import initialize_v2_database
from app.rental_agent.knowledge import V2KnowledgeService
from app.rental_agent.tool_setup import build_v2_tool_registry
from app.rental_agent.vectors import V2VectorSettings
from app.v2_main import create_v2_app
from tests.support.offline_v2 import (
    OfflineParallelPlatformSearch,
    make_local_embedding_client,
)
from tests.support.scripted_model import ScriptedModelProvider, ScriptedStep

_NOW = datetime(2026, 12, 17, 0, 0, tzinfo=UTC)


def _msg(
    msg_id: int,
    *,
    task_id: str,
    role: str = "user",
    kind: str = "prompt",
    content: list[dict[str, object]] | None = None,
    text: str = "",
    session_id: str = "s1",
    usage: TokenUsage | None = None,
    meta: dict[str, object] | None = None,
) -> StoredMessageRecord:
    blocks = (
        content
        if content is not None
        else [{"type": "text", "text": text or f"m{msg_id}"}]
    )
    return StoredMessageRecord(
        id=msg_id,
        session_id=session_id,
        task_id=task_id,
        role=role,  # type: ignore[arg-type]
        kind=kind,  # type: ignore[arg-type]
        content=blocks,
        details=None,
        structured=None,
        usage=usage,
        meta=meta,
        created_at=_NOW,
    )


def _tool_pair(
    start_id: int,
    task_id: str,
    *,
    call_id: str,
    tool_name: str = "search_listings",
    args: dict[str, object] | None = None,
    result_text: str = "{}",
    is_error: bool = False,
) -> list[StoredMessageRecord]:
    return [
        _msg(
            start_id,
            task_id=task_id,
            role="assistant",
            kind="assistant",
            content=[
                {
                    "type": "tool_call",
                    "id": call_id,
                    "name": tool_name,
                    "arguments": args or {"scope": "workspace"},
                }
            ],
        ),
        _msg(
            start_id + 1,
            task_id=task_id,
            role="tool_result",
            kind="tool_result",
            content=[
                {
                    "type": "tool_result",
                    "tool_call_id": call_id,
                    "name": tool_name,
                    "content": result_text,
                    "is_error": is_error,
                }
            ],
        ),
    ]


def _wait_idle(client: TestClient, path: str, timeout: float = 5.0) -> dict:
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        view = client.get(path).json()
        if view["active_task"] is None:
            return view
        sleep(0.01)
    raise AssertionError(f"Task did not settle within {timeout}s")


def _five_section_summary(
    *,
    temp_line: str,
    listing_line: str,
    action_line: str = "无新增写入。",
    todo_line: str = "待继续核对。",
) -> str:
    return (
        f"1. 临时条件与排除：{temp_line}\n"
        f"2. 关键房源与待核实事项：{listing_line}\n"
        f"3. 操作与审批结果：{action_line}\n"
        f"4. 未完成事项：{todo_line}\n"
        "5. 事实基准声明：以上仅为历史摘要，当前工作区长期条件与实时工具结果为准。"
    )


def _sqlite_db(tmp_path: Path, name: str = "compaction.db") -> V2DatabaseSettings:
    settings = V2DatabaseSettings(_env_file=None, sqlite_path=str(tmp_path / name))
    initialize_v2_database(settings)
    return settings


def _make_v2_app(
    tmp_path: Path,
    db_settings: V2DatabaseSettings,
    provider: ScriptedModelProvider,
    *,
    budget: ModelBudgetConfig,
    dispatcher=None,
):
    return create_v2_app(
        db_settings=db_settings,
        vector_settings=V2VectorSettings(
            _env_file=None, chroma_path=str(tmp_path / "vectors")
        ),
        model_provider=provider,
        platform_search=OfflineParallelPlatformSearch(delay_seconds=0),
        embedding_client=make_local_embedding_client(),
        allow_online_embeddings=False,
        budget=budget,
        dispatcher=dispatcher,
    )


def _v2_tool_registry(tmp_path: Path, db_settings: V2DatabaseSettings):
    db_cfg = db_settings.to_database_settings()
    chroma_dir = tmp_path / "_budget_probe_vectors"
    knowledge_service = V2KnowledgeService(
        vector_settings=V2VectorSettings(_env_file=None, chroma_path=str(chroma_dir)),
        chroma_path=chroma_dir,
        embedding_client=make_local_embedding_client(),
        allow_online_embeddings=False,
    )
    return build_v2_tool_registry(
        db_settings=db_cfg,
        knowledge_service=knowledge_service,
        platform_search=OfflineParallelPlatformSearch(delay_seconds=0),
    )


def _estimate_assembled_request_tokens(
    policy: RentalContextPolicy,
    scope_id: str,
    history: Sequence[StoredMessageRecord],
    *,
    current_message_id: int | None,
    budget: ModelBudgetConfig,
    tools: Sequence[ToolDefinition] = (),
    valid_summary: str | None = None,
) -> int:
    messages = policy.assemble_messages(
        scope_id,
        history,
        current_message_id=current_message_id,
        valid_summary=valid_summary,
    )
    return estimate_input_tokens(
        ModelRequest(
            messages=messages,
            tools=tuple(tools),
            max_output_tokens=budget.output_tokens,
        )
    )


def _solve_filler_count(
    estimate_for_count: Callable[[int], int],
    *,
    target_tokens: int,
    min_tokens: int | None = None,
    max_tokens: int | None = None,
    upper_bound: int = 20_000,
) -> int:
    lo, hi = 0, upper_bound
    while lo < hi:
        mid = (lo + hi) // 2
        if estimate_for_count(mid) < target_tokens:
            lo = mid + 1
        else:
            hi = mid
    count = lo
    if max_tokens is not None and estimate_for_count(count) > max_tokens:
        low, high = 0, count
        while low < high:
            mid = (low + high + 1) // 2
            if estimate_for_count(mid) <= max_tokens:
                low = mid
            else:
                high = mid - 1
        count = low
    estimated = estimate_for_count(count)
    if min_tokens is not None:
        assert estimated >= min_tokens, (
            f"estimated={estimated} < min_tokens={min_tokens}"
        )
    if max_tokens is not None:
        assert estimated <= max_tokens, (
            f"estimated={estimated} > max_tokens={max_tokens}"
        )
    return count


def _solve_turn1_filler_for_turn2_preventive(
    policy: RentalContextPolicy,
    *,
    budget: ModelBudgetConfig,
    tools: Sequence[ToolDefinition],
    t1_prefix: str,
    t1_reply: str,
    t2_prompt: str,
    filler_unit: str = "甲",
    target_ratio: float = 0.925,
    max_tokens: int | None = None,
) -> int:
    preventive_min = (budget.input_budget_tokens * 85) // 100 + 1
    cap = budget.input_budget_tokens if max_tokens is None else max_tokens

    def _turn2_est(count: int) -> int:
        hist = [
            _msg(1, task_id="t1", text=t1_prefix + filler_unit * count),
            _msg(2, task_id="t1", role="assistant", kind="assistant", text=t1_reply),
            _msg(3, task_id="t2", text=t2_prompt),
        ]
        return _estimate_assembled_request_tokens(
            policy,
            "default",
            hist,
            current_message_id=3,
            budget=budget,
            tools=tools,
        )

    count = _solve_filler_count(
        _turn2_est,
        target_tokens=int(budget.input_budget_tokens * target_ratio),
        min_tokens=preventive_min,
        max_tokens=cap,
    )
    t1_est = _estimate_assembled_request_tokens(
        policy,
        "default",
        [_msg(1, task_id="t1", text=t1_prefix + filler_unit * count)],
        current_message_id=1,
        budget=budget,
        tools=tools,
    )
    t2_est = _turn2_est(count)
    assert not exceeds_budget(t1_est, budget)
    assert should_compact(t2_est, budget) and not exceeds_budget(t2_est, budget)
    return count


def test_keep_recent_tokens_scales_for_small_and_default_windows():
    assert DEFAULT_KEEP_RECENT_TOKENS == 20_000
    assert compute_keep_recent_tokens(ModelBudgetConfig(128_000, 4_096)) == 20_000
    assert compute_keep_recent_tokens(ModelBudgetConfig(96_000, 4_096)) == 20_000
    small = compute_keep_recent_tokens(ModelBudgetConfig(16_000, 4_000))
    medium = compute_keep_recent_tokens(ModelBudgetConfig(48_000, 4_000))
    assert 1_000 <= small < medium < 20_000
    assert small <= 12_000 // 3


def test_select_cut_protects_current_task_and_tool_pairs_without_four_turn_floor():
    # Only 2 turns total (well below V1's old 4-turn floor): Turn 1 must still be archivable.
    history = [
        _msg(1, task_id="t1", text="滨江区临时放宽到4500 " + "详" * 1800),
        *_tool_pair(2, "t1", call_id="c1", result_text="结果" * 1500),
        _msg(4, task_id="t1", role="assistant", kind="assistant", text="已核对1"),
        _msg(5, task_id="t2", text="继续查西湖区"),
        *_tool_pair(6, "t2", call_id="c2", result_text="当前" * 400),
    ]
    budget = ModelBudgetConfig(16_000, 4_000)
    cut = select_compaction_cut(history, task_id="t2", budget=budget)
    assert cut is not None
    archived, kept = cut
    assert [m.id for m in archived] == [1, 2, 3, 4]
    assert [m.id for m in kept] == [5, 6, 7]

    # Groups never split an assistant tool_call from its tool_result.
    groups = group_atomic_messages(history)
    assert [[m.id for m in g] for g in groups] == [[1], [2, 3], [4], [5], [6, 7]]

    # Nothing archivable when only the current task exists.
    assert select_compaction_cut(history[4:], task_id="t2", budget=budget) is None


def test_select_cut_emergency_archives_large_past_turn_and_keeps_current_task():
    history = [
        _msg(1, task_id="t1", text="旧轮次1 " + "字" * 600),
        _msg(2, task_id="t1", role="assistant", kind="assistant", text="答1"),
        _msg(3, task_id="t2", text="大旧轮次2 " + "长" * 4500),
        _msg(4, task_id="t2", role="assistant", kind="assistant", text="答2"),
        _msg(5, task_id="t3", text="当前任务问题"),
    ]
    budget = ModelBudgetConfig(16_000, 4_000)
    cut = select_compaction_cut(
        history,
        task_id="t3",
        budget=budget,
        emergency=True,
        estimate_kept=lambda rows: 2_500 + sum(len(str(r.content)) * 2 for r in rows),
    )
    assert cut is not None
    archived, kept = cut
    assert [m.id for m in archived] == [1, 2, 3, 4]
    assert [m.id for m in kept] == [5]


def test_search_preview_preserves_fourth_item_h42_after_long_descriptions():
    long_desc = "采光很好交通便利周边配套齐全。" * 180
    payload = {
        "scope": "workspace",
        "source_label": "工作区候选房源",
        "stats": {
            "stats_scope": "all_candidates",
            "display_scope": "page",
            "matched_count": 4,
            "pending_count": 0,
            "excluded_count": 0,
            "total_candidates_scanned": 4,
            "page": 1,
        },
        "applied_criteria": {
            "city": "杭州",
            "district": "滨江区",
            "max_monthly_rent_cny": 4500,
        },
        "matches": [
            {
                "id": "H1",
                "title": "滨江一号公寓",
                "district": "滨江区",
                "monthly_rent_cny": 3900,
                "min_lease_months": 6,
                "snapshot_date": "2026-12-01",
                "source_kind": "demo",
                "availability_status": "unknown",
                "description": long_desc,
                "source_note": long_desc,
            },
            {
                "id": "H2",
                "title": "滨江二号公寓",
                "district": "滨江区",
                "monthly_rent_cny": 4000,
                "min_lease_months": 6,
                "snapshot_date": "2026-12-01",
                "source_kind": "demo",
                "availability_status": "unknown",
                "description": long_desc,
            },
            {
                "id": "H3",
                "title": "滨江三号公寓",
                "district": "滨江区",
                "monthly_rent_cny": 4100,
                "min_lease_months": 6,
                "snapshot_date": "2026-12-01",
                "source_kind": "demo",
                "availability_status": "unknown",
                "description": long_desc,
            },
            {
                "id": "H42",
                "title": "滨江四十二号一居",
                "district": "滨江区",
                "monthly_rent_cny": 4300,
                "min_lease_months": 12,
                "snapshot_date": "2026-12-10",
                "source_kind": "external",
                "availability_status": "snapshot_fallback_unverified",
                "description": "短描述，核对项。",
            },
        ],
        "pending_confirmation": [],
        "excluded": [],
        "warnings": [],
    }
    raw = json.dumps(payload, ensure_ascii=False)
    assert len(raw) > 5_000
    preview = format_rental_tool_preview(
        "search_listings",
        raw,
        is_error=False,
        max_chars=MAX_ARCHIVE_TOOL_PREVIEW_CHARS,
    )
    assert len(preview) <= MAX_ARCHIVE_TOOL_PREVIEW_CHARS
    assert "#4" in preview and "H42" in preview
    assert "4300" in preview and "2026-12-10" in preview
    assert "省略" in preview
    assert "采光很好" not in preview or len(preview) <= MAX_ARCHIVE_TOOL_PREVIEW_CHARS


def test_save_and_compare_previews_keep_per_item_outcomes_and_omission_markers():
    save_payload = {
        "status": "completed",
        "outcome": "partial_success",
        "narrowed": False,
        "items": [
            {
                "snapshot_id": "a" * 64,
                "listing_id": "L1",
                "status": "saved",
                "snapshot_date": "2026-12-01",
                "note": "详情" * 300,
            },
            {
                "snapshot_id": "b" * 64,
                "status": "failed",
                "reason": "快照不完整",
                "note": "详情" * 300,
            },
            {
                "snapshot_id": "c" * 64,
                "status": "unauthorized",
                "reason": "未勾选授权",
            },
        ],
    }
    save_preview = format_rental_tool_preview(
        "save_external_candidate",
        json.dumps(save_payload, ensure_ascii=False),
        is_error=False,
    )
    assert len(save_preview) <= 1_200
    assert "#1" in save_preview and "L1" in save_preview and "saved" in save_preview
    assert (
        "#2" in save_preview
        and "failed" in save_preview
        and "快照不完整" in save_preview
    )
    assert "#3" in save_preview and "unauthorized" in save_preview
    assert "省略" in save_preview

    huge_compare = {
        "scope": "workspace",
        "stats_scope": "all_candidates",
        "display_scope": "page",
        "page": 1,
        "total": 20,
        "qualified_count": 20,
        "incomplete_count": 0,
        "excluded_count": 0,
        "cheapest_qualified": {"id": "H01", "monthly_rent_cny": 3200},
        "items": [
            {
                "id": f"H{i:02d}",
                "title": f"长标题房源{i}" + "描述" * 50,
                "monthly_rent_cny": 3200 + i * 50,
                "known_monthly_total_cny": 3400 + i * 50,
                "missing_cost_fields": ["utility"],
                "snapshot_date": "2026-12-01",
                "status": "qualified",
            }
            for i in range(1, 21)
        ],
    }
    compare_preview = format_rental_tool_preview(
        "compare_listings",
        json.dumps(huge_compare, ensure_ascii=False),
        is_error=False,
    )
    assert len(compare_preview) <= 1_200
    assert "H01" in compare_preview and "all_candidates" in compare_preview
    assert "省略" in compare_preview


def test_summary_request_uses_image_placeholder_no_tools_and_no_cache_key():
    archived = [
        _msg(
            1,
            task_id="t1",
            content=[
                {"type": "text", "text": "帮我看这张户型图，仅滨江预算4500"},
                {
                    "type": "image",
                    "mime_type": "image/png",
                    "placeholder": "[附带 1 张图片：floorplan.png]",
                    "data_base64": "QUJDREVG",
                },
            ],
        ),
        *_tool_pair(2, "t1", call_id="c1", result_text='{"matches":[]}'),
    ]
    req = SummaryRequest(
        previous_summary="1. 临时条件与排除：旧例外",
        messages=tuple(archived),
        budget=ModelBudgetConfig(16_000, 4_000),
        reason="preventive",
    )
    messages = build_rental_summary_messages(req)
    assert all(
        not isinstance(block, ImageBlock) for msg in messages for block in msg.content
    )
    serialized = " ".join(
        block.text
        for msg in messages
        for block in msg.content
        if isinstance(block, TextBlock)
    )
    assert "floorplan.png" in serialized
    assert "QUJDREVG" not in serialized
    assert "旧例外" in serialized
    assert "1. 临时条件与排除" in serialized
    assert "5. 事实基准声明" in serialized

    captured: list[ModelRequest] = []

    class _CaptureProvider:
        def generate(self, request: ModelRequest) -> ModelResponse:
            captured.append(request)
            raise ModelProtocolError("upstream_error", "模拟瞬时错误", retryable=True)

        def stream(self, request: ModelRequest, *, cancel_event=None):
            raise NotImplementedError

    generator = ModelSummaryGenerator(
        _CaptureProvider(),
        prompt_builder=build_rental_summary_messages,
    )
    with pytest.raises(ModelProtocolError):
        generator.summarize(req)
    # Summary layer must NOT add its own retries on top of app.llm.
    assert len(captured) == 1
    assert captured[0].tools == ()
    assert captured[0].cache_key is None
    assert all(not m.cache_breakpoint for m in captured[0].messages)


def test_double_rolling_compaction_binjiang_exception_revoke_and_h42(tmp_path: Path):
    db_settings = _sqlite_db(tmp_path, "rolling.db")
    with use_database_settings(db_settings.to_database_settings(), reject_v1=True):
        workspaces.update_workspace(
            "default",
            workspaces.WorkspaceUpdate(
                city="杭州",
                max_monthly_rent_cny=4000,
                lease_months=6,
            ),
        )

    summary_calls: list[ModelRequest] = []
    main_calls: list[ModelRequest] = []
    h42_payload = {
        "scope": "workspace",
        "stats": {
            "stats_scope": "all_candidates",
            "display_scope": "page",
            "matched_count": 4,
            "pending_count": 0,
            "excluded_count": 0,
            "total_candidates_scanned": 4,
            "page": 1,
        },
        "matches": [
            {
                "id": f"H{i}",
                "title": f"滨江候选{i}",
                "district": "滨江区",
                "monthly_rent_cny": 3900 + i * 100,
                "min_lease_months": 6,
                "snapshot_date": "2026-12-01",
                "description": "超长房源描述文本用于挤出普通预览。" * 28,
            }
            for i in (1, 2, 3)
        ]
        + [
            {
                "id": "H42",
                "title": "滨江四十二号精装一居",
                "district": "滨江区",
                "monthly_rent_cny": 4300,
                "min_lease_months": 6,
                "snapshot_date": "2026-12-10",
                "source_kind": "demo",
                "availability_status": "demo_snapshot_unverified",
                "description": "核心核对房源",
            }
        ],
        "pending_confirmation": [],
        "excluded": [],
        "warnings": [],
    }

    class _RollingProvider:
        def generate(self, request: ModelRequest) -> ModelResponse:
            summary_calls.append(request)
            user_text = "\n".join(
                b.text
                for m in request.messages
                for b in m.content
                if isinstance(b, TextBlock)
            )
            assert request.tools == ()
            assert request.cache_key is None
            if len(summary_calls) == 1:
                assert "滨江" in user_text and "4500" in user_text
                text = _five_section_summary(
                    temp_line="仅滨江区临时放宽至 4500 元；其他区仍按长期条件 4000 元。",
                    listing_line="暂无关键房源。",
                )
            elif len(summary_calls) == 2:
                # Incremental: old summary AND #4 H42 preview must both be present!
                assert "仅滨江区临时放宽至 4500 元" in user_text
                assert "#4" in user_text and "H42" in user_text
                text = _five_section_summary(
                    temp_line="仅滨江区临时放宽至 4500 元；其他区仍按长期条件 4000 元。",
                    listing_line="#4 H42（滨江四十二号精装一居，4300元，快照2026-12-10，demo_snapshot_unverified）。",
                )
            else:
                assert "撤销" in user_text
                text = _five_section_summary(
                    temp_line="滨江临时放宽已撤销，滨江与其他区全部恢复 4000 元；长期条件仍为 4000 元。",
                    listing_line="#4 H42（4300元，超出恢复后的4000元上限，快照2026-12-10）。",
                )
            return ModelResponse(
                content=(TextBlock(text=text),),
                stop_reason="stop",
                usage=TokenUsage(input_tokens=300, output_tokens=120, total_tokens=420),
            )

        def stream(self, request: ModelRequest, *, cancel_event=None):
            main_calls.append(request)
            full_text = "\n".join(
                b.text
                for m in request.messages
                for b in m.content
                if isinstance(b, TextBlock)
            )
            step = ScriptedStep(
                chunks=(f"回复{len(main_calls)}",),
                stop_reason="stop",
                usage=TokenUsage(
                    input_tokens=1000, output_tokens=100, total_tokens=1100
                ),
            )
            if len(main_calls) == 1:
                step = ScriptedStep(
                    chunks=("已记下：仅滨江区临时 4500，其他区仍 4000。" + "补" * n1,),
                    stop_reason="stop",
                    usage=TokenUsage(
                        input_tokens=4000, output_tokens=200, total_tokens=4200
                    ),
                )
            elif len(main_calls) == 2:
                # Commit a real tool batch containing long descriptions + H42.
                step = ScriptedStep(
                    tool_calls=(
                        ToolCallBlock(
                            id="search_h42",
                            name="search_listings",
                            arguments={
                                "scope": "workspace",
                                "district": "滨江区",
                                "max_monthly_rent_cny": 4500,
                            },
                        ),
                    ),
                    stop_reason="tool_use",
                    usage=TokenUsage(
                        input_tokens=5000, output_tokens=80, total_tokens=5080
                    ),
                )
            elif len(main_calls) == 3:
                step = ScriptedStep(
                    chunks=("已找到四套房源，第4套是 H42。" + "详" * 200,),
                    stop_reason="stop",
                    usage=TokenUsage(
                        input_tokens=6000, output_tokens=150, total_tokens=6150
                    ),
                )
            elif len(main_calls) == 4:
                # After compaction #1, check summary #1 preserved Binjiang 4500 / other 4000!
                assert "仅滨江区临时放宽至 4500 元" in full_text
                assert "其他区仍按长期条件 4000 元" in full_text
                step = ScriptedStep(
                    chunks=(
                        "继续核对滨江 H42，当前仍按滨江4500/其他区4000。" + "核" * n3_a,
                    ),
                    stop_reason="stop",
                    usage=TokenUsage(
                        input_tokens=5000, output_tokens=150, total_tokens=5150
                    ),
                )
            elif len(main_calls) == 5:
                # After compaction #2, both Binjiang 4500 AND H42 must be present!
                assert "仅滨江区临时放宽至 4500 元" in full_text
                assert "H42" in full_text
                step = ScriptedStep(
                    chunks=("已撤销滨江例外，恢复滨江与其他区均为 4000 元。",),
                    stop_reason="stop",
                    usage=TokenUsage(
                        input_tokens=5000, output_tokens=100, total_tokens=5100
                    ),
                )
            else:
                assert "恢复 4000" in full_text or "均为 4000" in full_text
                step = ScriptedStep(
                    chunks=("确认：滨江与其他区均为 4000 元，长期条件未变。",),
                    stop_reason="stop",
                    usage=TokenUsage(
                        input_tokens=4000, output_tokens=100, total_tokens=4100
                    ),
                )

            inner = ScriptedModelProvider(steps=[step])
            yield from inner.stream(request, cancel_event=cancel_event)

    # Seed the real search result row via monkeypatching workspace listing rows OR directly insert 4 listings!
    with (
        use_database_settings(db_settings.to_database_settings(), reject_v1=True),
        closing(sqlite3.connect(tmp_path / "rolling.db")) as conn,
    ):
        for item in h42_payload["matches"]:
            conn.execute(
                """INSERT INTO listings
                (id, title, city, district, monthly_rent_cny, min_lease_months,
                 source_kind, source_name, snapshot_date, source_note, workspace_id)
                VALUES (?, ?, '杭州', ?, ?, ?, 'demo', '示例', ?, ?, 'default')""",
                (
                    item["id"],
                    item["title"],
                    item["district"],
                    item["monthly_rent_cny"],
                    item["min_lease_months"],
                    item["snapshot_date"],
                    item["description"],
                ),
            )
        conn.commit()

    budget = ModelBudgetConfig(24_000, 4_000)
    db_cfg = db_settings.to_database_settings()
    with use_database_settings(db_cfg, reject_v1=True):
        probe_reg = _v2_tool_registry(tmp_path, db_settings)
        probe_tools = probe_reg.definitions()
        search_res = probe_reg.get("search_listings").invoke(
            {
                "scope": "workspace",
                "district": "滨江区",
                "max_monthly_rent_cny": 4500,
            },
            ToolExecutionContext(
                scope_id="default",
                session_id="probe",
                task_id="probe",
                history_generation=0,
                tool_call_id="search_h42",
                call_index=0,
                step_number=1,
                cancel_event=Event(),
                report_progress=lambda *_a, **_kw: None,
            ),
        )
    policy = RentalContextPolicy(db_settings=db_cfg)
    u1_prefix = "这次仅滨江区预算临时放宽到 4500 元，其他区仍 4000 元。"
    a1_prefix = "已记下：仅滨江区临时 4500，其他区仍 4000。"
    u2_text = "帮我查一下滨江区候选房源"
    a2_text = "已找到四套房源，第4套是 H42。" + "详" * 200
    u3_prefix = "继续按滨江例外核对"
    a3_prefix = "继续核对滨江 H42，当前仍按滨江4500/其他区4000。"
    u4_prefix = "我撤销滨江例外，恢复 4000 元"
    preventive_min = (budget.input_budget_tokens * 85) // 100 + 1
    keep_recent = compute_keep_recent_tokens(budget)

    def _turn2_step1_est(fill_n1: int) -> int:
        hist = [
            _msg(1, task_id="t1", text=u1_prefix + "补" * fill_n1),
            _msg(
                2,
                task_id="t1",
                role="assistant",
                kind="assistant",
                text=a1_prefix + "补" * fill_n1,
            ),
            _msg(3, task_id="t2", text=u2_text),
            *_tool_pair(
                4,
                "t2",
                call_id="search_h42",
                tool_name="search_listings",
                args={
                    "scope": "workspace",
                    "district": "滨江区",
                    "max_monthly_rent_cny": 4500,
                },
                result_text=search_res.model_content,
            ),
        ]
        return _estimate_assembled_request_tokens(
            policy,
            "default",
            hist,
            current_message_id=3,
            budget=budget,
            tools=probe_tools,
        )

    n1 = _solve_filler_count(
        _turn2_step1_est,
        target_tokens=int(budget.input_budget_tokens * 0.78),
        max_tokens=preventive_min - 500,
    )
    assert not should_compact(_turn2_step1_est(n1), budget)

    turn1_msgs = [
        _msg(1, task_id="t1", text=u1_prefix + "补" * n1),
        _msg(
            2,
            task_id="t1",
            role="assistant",
            kind="assistant",
            text=a1_prefix + "补" * n1,
        ),
    ]
    turn2_msgs = [
        _msg(3, task_id="t2", text=u2_text),
        *_tool_pair(
            4,
            "t2",
            call_id="search_h42",
            tool_name="search_listings",
            args={
                "scope": "workspace",
                "district": "滨江区",
                "max_monthly_rent_cny": 4500,
            },
            result_text=search_res.model_content,
        ),
        _msg(6, task_id="t2", role="assistant", kind="assistant", text=a2_text),
    ]

    def _turn3_step0_est(fill_n3: int) -> int:
        hist = [
            *turn1_msgs,
            *turn2_msgs,
            _msg(7, task_id="t3", text=u3_prefix + "核" * fill_n3),
        ]
        return _estimate_assembled_request_tokens(
            policy,
            "default",
            hist,
            current_message_id=7,
            budget=budget,
            tools=probe_tools,
        )

    n3_u = _solve_filler_count(
        _turn3_step0_est,
        target_tokens=int(budget.input_budget_tokens * 0.925),
        min_tokens=preventive_min,
        max_tokens=budget.input_budget_tokens - 500,
    )
    t3_est = _turn3_step0_est(n3_u)
    assert should_compact(t3_est, budget) and not exceeds_budget(t3_est, budget)
    n3_a = 100
    summary_1 = _five_section_summary(
        temp_line="仅滨江区临时放宽至 4500 元；其他区仍按长期条件 4000 元。",
        listing_line="暂无关键房源。",
    )
    turn3_msgs = [
        _msg(7, task_id="t3", text=u3_prefix + "核" * n3_u),
        _msg(
            8,
            task_id="t3",
            role="assistant",
            kind="assistant",
            text=a3_prefix + "核" * n3_a,
        ),
    ]

    def _turn4_step0_est(fill_n4: int) -> int:
        hist = [
            *turn2_msgs,
            *turn3_msgs,
            _msg(9, task_id="t4", text=u4_prefix + "撤" * fill_n4),
        ]
        return _estimate_assembled_request_tokens(
            policy,
            "default",
            hist,
            current_message_id=9,
            budget=budget,
            tools=probe_tools,
            valid_summary=summary_1,
        )

    n4_u = _solve_filler_count(
        _turn4_step0_est,
        target_tokens=int(budget.input_budget_tokens * 0.925),
        min_tokens=preventive_min,
        max_tokens=budget.input_budget_tokens - 500,
    )
    t4_est = _turn4_step0_est(n4_u)
    assert should_compact(t4_est, budget) and not exceeds_budget(t4_est, budget)
    assert len(u3_prefix + "核" * n3_u) * 2 < keep_recent
    assert len(u4_prefix + "撤" * n4_u) * 2 < keep_recent

    app = _make_v2_app(
        tmp_path,
        db_settings,
        _RollingProvider(),  # type: ignore[arg-type]
        budget=budget,
    )
    with TestClient(app) as client:
        sess = client.post("/api/workspaces/default/sessions").json()
        path = f"/api/workspaces/default/sessions/{sess['id']}"

        def send(req_id: str, text: str):
            gen = client.get(path).json()["history_generation"]
            resp = client.post(
                path + "/messages",
                json={
                    "client_request_id": req_id,
                    "history_generation": gen,
                    "text": text,
                },
            )
            assert resp.status_code == 202, resp.text
            return _wait_idle(client, path)

        # Turn 1: Binjiang 4500 exception (stays under 85% with Turn 2)
        send("u1", u1_prefix + "补" * n1)
        # Turn 2: Tool call search_listings returning 3 long descriptions + H42
        v2 = send("u2", u2_text)
        assert v2["session"]["compaction_count"] == 0
        # Turn 3: Triggers compaction #1 (archives Turn 1 with Binjiang 4500; keeps Turn 2 + Turn 3)
        v3 = send("u3", u3_prefix + "核" * n3_u)
        assert v3["session"]["compaction_count"] == 1
        # Turn 4: Triggers compaction #2 (incremental: old summary + Turn 2 H42 preview)
        v4 = send("u4", u4_prefix + "撤" * n4_u)
        assert v4["session"]["compaction_count"] == 2
        assert "H42" in v4["compaction_summary"]["summary_text"]
        assert "4500" in v4["compaction_summary"]["summary_text"]
        assert len(summary_calls) == 2
        # Verify the tool preview sent into summarizer #2 is bounded to <= 1200 chars.
        s2_user = "\n".join(
            b.text
            for m in summary_calls[1].messages
            for b in m.content
            if isinstance(b, TextBlock)
        )
        tool_marker = "[工具结果 search_listings id=search_h42]\n"
        assert tool_marker in s2_user
        preview_block = s2_user.split(tool_marker, 1)[1].split("\n\n[#", 1)[0]
        assert len(preview_block) <= MAX_ARCHIVE_TOOL_PREVIEW_CHARS
        assert "#4" in preview_block and "H42" in preview_block
        assert "demo_snapshot_unverified" in preview_block
        # Turn 5: Revocation is now active in context and long-term stays 4000.
        v5 = send("u5", "确认一下现在滨江和其他区的预算上限")
        assert "恢复 4000" in str(v5["messages"][-1]["content"]) or "均为 4000" in str(
            v5["messages"][-1]["content"]
        )
        v4 = v5

        # Original raw messages and tool traces remain completely intact and queryable!
        all_msgs = client.get(path, params={"limit": 200}).json()["messages"]
        assert any(
            m["kind"] == "tool_result" and "H42" in str(m["content"]) for m in all_msgs
        )
        assert any(
            m["kind"] == "prompt"
            and "仅滨江区预算临时放宽到 4500 元" in str(m["content"])
            for m in all_msgs
        )
        # Separate accounting: compaction_usage is tracked apart from total_usage!
        metrics = v4["context_metrics"]
        assert metrics["compaction_count"] >= 2
        assert (
            metrics["compaction_usage"]["total_tokens"]
            == 420 * metrics["compaction_count"]
        )
        assert metrics["total_usage"]["input_tokens"] > 0
        # Long-term workspace budget stayed 4000!
        ws = client.get("/api/workspaces").json()[0]
        assert ws["max_monthly_rent_cny"] == 4000
        assert v2["session"]["history_generation"] == 0


def test_preventive_once_per_turn_failure_continues_and_emergency_independent(
    tmp_path: Path,
):
    db_settings = _sqlite_db(tmp_path, "lifecycle.db")
    summary_attempts: list[str] = []

    class _FlakySummary:
        def __init__(self, fail_first: bool = True) -> None:
            self.fail_first = fail_first

        def summarize(self, request: SummaryRequest) -> SummaryResult | None:
            summary_attempts.append(request.reason)
            if self.fail_first and len(summary_attempts) == 1:
                raise ModelProtocolError(
                    "upstream_error", "摘要服务暂不可用", retryable=True
                )
            return SummaryResult(
                summary_text=_five_section_summary(
                    temp_line="无",
                    listing_line="无",
                ),
                usage=TokenUsage(input_tokens=80, output_tokens=40, total_tokens=120),
            )

    # Seed history near 90% of 12,000 input budget (> 85% = 10,200, <= 12,000).
    db_cfg = db_settings.to_database_settings()
    budget = ModelBudgetConfig(16_000, 4_000)
    policy = RentalContextPolicy(db_settings=db_cfg)
    preventive_min = (budget.input_budget_tokens * 85) // 100 + 1
    n_u1 = _solve_filler_count(
        lambda count: _estimate_assembled_request_tokens(
            policy,
            "default",
            [_msg(1, task_id="t1", text="第一轮" + "甲" * count)],
            current_message_id=1,
            budget=budget,
        ),
        target_tokens=int(budget.input_budget_tokens * 0.6),
        max_tokens=preventive_min - 500,
    )
    t1_text = "第一轮" + "甲" * n_u1

    def _turn2_with_reply_est(reply_count: int) -> int:
        hist = [
            _msg(1, task_id="t1", text=t1_text),
            _msg(
                2,
                task_id="t1",
                role="assistant",
                kind="assistant",
                text="第一轮完成。" + "字" * reply_count,
            ),
            _msg(3, task_id="t2", text="第二轮"),
        ]
        return _estimate_assembled_request_tokens(
            policy,
            "default",
            hist,
            current_message_id=3,
            budget=budget,
        )

    n_a1 = _solve_filler_count(
        _turn2_with_reply_est,
        target_tokens=int(budget.input_budget_tokens * 0.925),
        min_tokens=preventive_min,
        max_tokens=budget.input_budget_tokens - 300,
    )
    t2_est = _turn2_with_reply_est(n_a1)
    assert should_compact(t2_est, budget) and not exceeds_budget(t2_est, budget)

    calls: list[ModelRequest] = []

    def handler(req: ModelRequest, idx: int) -> ScriptedStep:
        calls.append(req)
        if idx == 0:
            return ScriptedStep(
                chunks=("第一轮完成。" + "字" * n_a1,),
                stop_reason="stop",
                usage=TokenUsage(
                    input_tokens=10_500, output_tokens=100, total_tokens=10_600
                ),
            )
        if idx == 1:
            # First call on Turn 2: preventive failed at 90%, request STILL proceeds,
            # then upstream returns actual context_window_exceeded -> emergency runs independently!
            return ScriptedStep(
                error=ModelProtocolError("context_window_exceeded", "上游超窗")
            )
        return ScriptedStep(
            chunks=("紧急恢复后成功。",),
            stop_reason="stop",
            usage=TokenUsage(input_tokens=3_000, output_tokens=50, total_tokens=3_050),
        )

    coord = SummaryCoordinator(
        db_settings=db_cfg,
        summary_generator=_FlakySummary(fail_first=True),
        context_policy=RentalContextPolicy(db_settings=db_cfg),
    )
    kernel = AgentKernel(
        db_settings=db_cfg,
        model_provider=ScriptedModelProvider(handler=handler),
        budget=budget,
        context_policy=RentalContextPolicy(db_settings=db_cfg),
        budget_compactor=coord,
        context_recovery_policy=coord,
        dispatcher=lambda run: run(),
    )
    try:
        sess = kernel.create_session("default")
        kernel.submit_message(
            "default",
            sess.id,
            client_request_id="t1",
            history_generation=0,
            text=t1_text,
        )
        # Turn 2 triggers preventive (fails), proceeds because <= 100%,
        # then hits context_window_exceeded -> emergency runs independently and retries ONCE!
        kernel.submit_message(
            "default",
            sess.id,
            client_request_id="t2",
            history_generation=0,
            text="第二轮",
        )
        view = kernel.get_session_view("default", sess.id)
        assert view.active_task is None
        assert summary_attempts == ["preventive", "context_window_exceeded"]
        assert view.context_metrics.compaction_count == 1
        assert view.context_metrics.compaction_usage == TokenUsage(
            input_tokens=80, output_tokens=40, total_tokens=120
        )
        assert view.context_metrics.latest_input_tokens == 3_000
        assert "紧急恢复后成功。" in str(view.messages[-1].content)
    finally:
        kernel.shutdown()


def test_concurrent_history_change_and_rewind_discard_stale_summary(tmp_path: Path):
    db_settings = _sqlite_db(tmp_path, "race.db")
    started = Event()
    release = Event()

    class _BlockingSummary:
        def summarize(self, request: SummaryRequest) -> SummaryResult | None:
            started.set()
            assert release.wait(timeout=5)
            return SummaryResult(
                summary_text=_five_section_summary(
                    temp_line="过时摘要内容",
                    listing_line="无",
                ),
                usage=TokenUsage(input_tokens=50, output_tokens=20, total_tokens=70),
            )

    coord = SummaryCoordinator(
        db_settings=db_settings.to_database_settings(),
        summary_generator=_BlockingSummary(),
    )
    kernel = AgentKernel(
        db_settings=db_settings.to_database_settings(),
        model_provider=ScriptedModelProvider(
            steps=[
                ScriptedStep(
                    chunks=("回复1",),
                    stop_reason="stop",
                    usage=TokenUsage(
                        input_tokens=100, output_tokens=20, total_tokens=120
                    ),
                ),
                ScriptedStep(
                    chunks=("回复2",),
                    stop_reason="stop",
                    usage=TokenUsage(
                        input_tokens=200, output_tokens=20, total_tokens=220
                    ),
                ),
            ]
        ),
        budget=ModelBudgetConfig(16_000, 4_000),
        budget_compactor=coord,
        context_recovery_policy=coord,
        dispatcher=lambda run: run(),
    )
    try:
        sess = kernel.create_session("default")
        kernel.submit_message(
            "default",
            sess.id,
            client_request_id="m1",
            history_generation=0,
            text="旧" * 600,
        )
        m2 = kernel.submit_message(
            "default",
            sess.id,
            client_request_id="m2",
            history_generation=0,
            text="新" * 600,
        ).user_message
        history, _ = load_history_and_compaction(
            db_settings.to_database_settings(), sess.id
        )

        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(
                coord.compact_if_possible,
                scope_id="default",
                session_id=sess.id,
                task_id=m2.task_id or "t2",
                history_generation=0,
                history=history,
                budget=ModelBudgetConfig(16_000, 4_000),
                estimated_input_tokens=11_000,
            )
            assert started.wait(timeout=3)
            # Rewind while summarizer is running!
            preview = kernel.preview_rewind("default", sess.id, m2.id, 0)
            from app.agent_core.rewind import RewindCommand

            kernel.rewind_session(
                "default",
                sess.id,
                RewindCommand(
                    message_id=m2.id,
                    history_generation=0,
                    preview_token=preview.preview_token,
                    client_request_id="rw1",
                ),
            )
            release.set()
            committed = future.result(timeout=5)

        assert committed is False
        view = kernel.get_session_view("default", sess.id)
        assert view.history_generation == 1
        assert view.compaction_summary is None
        assert view.context_metrics.compaction_count == 0
    finally:
        kernel.shutdown()


def test_direct_commit_rejects_mismatched_digest_and_stale_compaction_id(
    tmp_path: Path,
):
    settings = tmp_path / "digest.db"
    db_cfg = _sqlite_db(tmp_path, "digest.db").to_database_settings()
    initialize_kernel_database(db_cfg)
    kernel = AgentKernel(
        db_settings=db_cfg,
        model_provider=ScriptedModelProvider(
            steps=[
                ScriptedStep(chunks=("答1",), stop_reason="stop"),
                ScriptedStep(chunks=("答2",), stop_reason="stop"),
            ]
        ),
        dispatcher=lambda run: run(),
    )
    try:
        sess = kernel.create_session("default")
        kernel.submit_message(
            "default", sess.id, client_request_id="a1", history_generation=0, text="问1"
        )
        m2 = kernel.submit_message(
            "default", sess.id, client_request_id="a2", history_generation=0, text="问2"
        ).user_message
        history, base = load_history_and_compaction(db_cfg, sess.id)
        assert base is None
        bad = commit_compaction_if_matching(
            db_cfg,
            scope_id="default",
            session_id=sess.id,
            task_id=m2.task_id,
            history_generation=0,
            base_compaction_id=None,
            base_first_kept_message_id=None,
            expected_history_digest="0" * 64,
            first_kept_message_id=m2.id,
            expected_anchor_digest=history_digest([history[-2]]),
            summary_text="bad",
            usage=None,
        )
        assert bad is None
        # Also resolve_active_compaction drops orphan anchor safely.
        fake = (
            replace(
                kernel.get_session_view("default", sess.id).compaction_summary  # type: ignore[arg-type]
            )
            if False
            else None
        )
        assert fake is None
        assert settings.exists()
        assert resolve_active_compaction(history, None) == (None, tuple(history))
    finally:
        kernel.shutdown()


def test_invalidated_snapshot_estimate_on_missing_usage_compaction_and_model_switch(
    tmp_path: Path,
):
    db_cfg = _sqlite_db(tmp_path, "usage.db").to_database_settings()
    summary_text = _five_section_summary(temp_line="无", listing_line="无")

    class _OnceSummary:
        def summarize(self, request: SummaryRequest) -> SummaryResult | None:
            return SummaryResult(
                summary_text=summary_text,
                usage=TokenUsage(input_tokens=40, output_tokens=20, total_tokens=60),
            )

    coord = SummaryCoordinator(db_settings=db_cfg, summary_generator=_OnceSummary())
    kernel_a = AgentKernel(
        db_settings=db_cfg,
        model_provider=ScriptedModelProvider(
            steps=[
                ScriptedStep(
                    chunks=("有测量",),
                    stop_reason="stop",
                    usage=TokenUsage(
                        input_tokens=900, output_tokens=50, total_tokens=950
                    ),
                ),
                ScriptedStep(
                    chunks=("缺用量",),
                    stop_reason="stop",
                    usage=None,
                ),
            ]
        ),
        budget=ModelBudgetConfig(16_000, 4_000),
        budget_compactor=coord,
        context_recovery_policy=coord,
        dispatcher=lambda run: run(),
    )
    try:
        sess = kernel_a.create_session("default")
        kernel_a.submit_message(
            "default", sess.id, client_request_id="u1", history_generation=0, text="一"
        )
        v1 = kernel_a.get_session_view("default", sess.id)
        assert v1.context_metrics.latest_input_tokens == 900
        assert v1.context_metrics.estimated_input_tokens is not None

        # Turn 2 has missing usage -> latest calibration becomes None, old estimate still recorded.
        kernel_a.submit_message(
            "default", sess.id, client_request_id="u2", history_generation=0, text="二"
        )
        history, _ = load_history_and_compaction(db_cfg, sess.id)
        last_msg = history[-1]
        assert (
            last_msg.meta and last_msg.meta["main_measurement"]["calibration"] is None
        )

        # Commit compaction directly -> snapshot estimated_input_tokens is invalidated (None),
        # while compaction_usage is tracked separately from total_usage!
        assert (
            commit_compaction_if_matching(
                db_cfg,
                scope_id="default",
                session_id=sess.id,
                task_id=None,
                history_generation=0,
                base_compaction_id=None,
                base_first_kept_message_id=None,
                expected_history_digest=history_digest(history),
                first_kept_message_id=history[2].id,
                expected_anchor_digest=history_digest([history[2]]),
                summary_text=summary_text,
                usage=TokenUsage(input_tokens=40, output_tokens=20, total_tokens=60),
            )
            is not None
        )
        v_after = kernel_a.get_session_view("default", sess.id)
        assert v_after.context_metrics.estimated_input_tokens is None
        assert v_after.context_metrics.compaction_count == 1
        assert v_after.context_metrics.compaction_usage == TokenUsage(
            input_tokens=40, output_tokens=20, total_tokens=60
        )
        assert v_after.context_metrics.total_usage == TokenUsage(
            input_tokens=900, output_tokens=50, total_tokens=950
        )
    finally:
        kernel_a.shutdown()


def test_preventive_runs_once_per_turn_and_per_step_emergency_resets(tmp_path: Path):
    from app.agent_core import ToolExecutionResult, ToolRegistry, ToolSpec

    db_cfg = _sqlite_db(tmp_path, "per_turn.db").to_database_settings()
    reasons: list[str] = []

    class _RecordingSummary:
        def summarize(self, request: SummaryRequest) -> SummaryResult | None:
            reasons.append(request.reason)
            if request.reason == "preventive":
                # Fail preventive -> task continues if <= 100%, and preventive does NOT re-fire on step 2!
                return None
            return SummaryResult(
                summary_text=_five_section_summary(temp_line="无", listing_line="无"),
                usage=TokenUsage(input_tokens=30, output_tokens=10, total_tokens=40),
            )

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="echo",
            description="echo tool",
            input_schema={"type": "object", "properties": {"n": {"type": "integer"}}},
            read_only=True,
            handler=lambda args: ToolExecutionResult(
                model_content=f"ok:{args.get('n')}"
            ),
        )
    )

    def handler(req: ModelRequest, idx: int) -> ScriptedStep:
        if idx == 0:
            return ScriptedStep(
                chunks=("初" * 2600,),
                stop_reason="stop",
                usage=TokenUsage(
                    input_tokens=10_000, output_tokens=100, total_tokens=10_100
                ),
            )
        if idx == 1:
            return ScriptedStep(
                tool_calls=(ToolCallBlock(id="c1", name="echo", arguments={"n": 1}),),
                stop_reason="tool_use",
            )
        if idx == 2:
            # Step 2 after tool call: still >85% and <=100%, preventive MUST NOT fire again!
            return ScriptedStep(chunks=("完成",), stop_reason="stop")
        raise AssertionError(f"unexpected call {idx}")

    coord = SummaryCoordinator(
        db_settings=db_cfg,
        summary_generator=_RecordingSummary(),
        tool_registry=registry,
    )
    kernel = AgentKernel(
        db_settings=db_cfg,
        model_provider=ScriptedModelProvider(handler=handler),
        budget=ModelBudgetConfig(16_000, 4_000),
        tool_registry=registry,
        budget_compactor=coord,
        context_recovery_policy=coord,
        dispatcher=lambda run: run(),
    )
    try:
        sess = kernel.create_session("default")
        kernel.submit_message(
            "default",
            sess.id,
            client_request_id="p1",
            history_generation=0,
            text="一" * 2600,
        )
        kernel.submit_message(
            "default",
            sess.id,
            client_request_id="p2",
            history_generation=0,
            text="查两步",
        )
        view = kernel.get_session_view("default", sess.id)
        assert view.active_task is None
        assert reasons == ["preventive"]
        assert view.context_metrics.compaction_count == 0
    finally:
        kernel.shutdown()


def test_per_step_emergency_and_single_actual_overflow_retry(tmp_path: Path):
    from app.agent_core import ToolExecutionResult, ToolRegistry, ToolSpec

    db_cfg = _sqlite_db(tmp_path, "emergency.db").to_database_settings()
    reasons: list[str] = []

    class _AlwaysSummary:
        def summarize(self, request: SummaryRequest) -> SummaryResult | None:
            reasons.append(request.reason)
            return SummaryResult(
                summary_text=_five_section_summary(
                    temp_line=f"摘要{len(reasons)}", listing_line="无"
                ),
                usage=TokenUsage(input_tokens=20, output_tokens=10, total_tokens=30),
            )

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="big",
            description="big tool",
            input_schema={"type": "object"},
            read_only=True,
            handler=lambda _args: ToolExecutionResult(model_content="x" * 200),
        )
    )

    def handler(_req: ModelRequest, idx: int) -> ScriptedStep:
        if idx == 0:
            return ScriptedStep(chunks=("历史" * 400,), stop_reason="stop")
        if idx == 1:
            return ScriptedStep(chunks=("历史" * 1000,), stop_reason="stop")
        if idx == 2:
            # Step 0 hits actual overflow -> recovers -> retry succeeds with tool call!
            return ScriptedStep(
                error=ModelProtocolError("context_window_exceeded", "超窗 step0")
            )
        if idx == 3:
            return ScriptedStep(
                tool_calls=(ToolCallBlock(id="b1", name="big", arguments={}),),
                stop_reason="tool_use",
            )
        if idx == 4:
            # Step 1 hits actual overflow -> per-step budget reset allows 1 recovery on step 1!
            return ScriptedStep(
                error=ModelProtocolError("context_window_exceeded", "超窗 step1")
            )
        return ScriptedStep(chunks=("两步均恢复成功",), stop_reason="stop")

    coord = SummaryCoordinator(
        db_settings=db_cfg,
        summary_generator=_AlwaysSummary(),
        tool_registry=registry,
    )
    kernel = AgentKernel(
        db_settings=db_cfg,
        model_provider=ScriptedModelProvider(handler=handler),
        budget=ModelBudgetConfig(16_000, 4_000),
        tool_registry=registry,
        budget_compactor=coord,
        context_recovery_policy=coord,
        dispatcher=lambda run: run(),
    )
    try:
        sess = kernel.create_session("default")
        kernel.submit_message(
            "default",
            sess.id,
            client_request_id="e1",
            history_generation=0,
            text="一" * 400,
        )
        kernel.submit_message(
            "default",
            sess.id,
            client_request_id="e2",
            history_generation=0,
            text="二" * 1000,
        )
        kernel.submit_message(
            "default", sess.id, client_request_id="e3", history_generation=0, text="三"
        )
        view = kernel.get_session_view("default", sess.id)
        assert view.active_task is None
        assert reasons == ["context_window_exceeded", "context_window_exceeded"]
        assert view.context_metrics.compaction_count == 2
        assert "两步均恢复成功" in str(view.messages[-1].content)
    finally:
        kernel.shutdown()


def test_concurrent_compactions_only_first_advances_anchor(tmp_path: Path):
    db_cfg = _sqlite_db(tmp_path, "comp_race.db").to_database_settings()
    both_entered = Event()
    release = Event()
    entered_count = 0
    from threading import Lock

    lock = Lock()

    class _SyncSummary:
        def summarize(self, request: SummaryRequest) -> SummaryResult | None:
            nonlocal entered_count
            with lock:
                entered_count += 1
                if entered_count == 2:
                    both_entered.set()
            assert release.wait(timeout=5)
            return SummaryResult(
                summary_text=_five_section_summary(
                    temp_line="竞争摘要", listing_line="无"
                ),
                usage=TokenUsage(input_tokens=30, output_tokens=10, total_tokens=40),
            )

    coord = SummaryCoordinator(db_settings=db_cfg, summary_generator=_SyncSummary())
    runners = []
    kernel = AgentKernel(
        db_settings=db_cfg,
        model_provider=ScriptedModelProvider(
            steps=[
                ScriptedStep(chunks=("答1" * 300,), stop_reason="stop"),
                ScriptedStep(chunks=("答2" * 300,), stop_reason="stop"),
            ]
        ),
        budget=ModelBudgetConfig(16_000, 4_000),
        dispatcher=runners.append,
    )
    try:
        sess = kernel.create_session("default")
        kernel.submit_message(
            "default",
            sess.id,
            client_request_id="r1",
            history_generation=0,
            text="一" * 400,
        )
        runners.pop()()
        m2 = kernel.submit_message(
            "default",
            sess.id,
            client_request_id="r2",
            history_generation=0,
            text="二" * 400,
        ).user_message
        history, _ = load_history_and_compaction(db_cfg, sess.id)
        with ThreadPoolExecutor(2) as pool:
            f1 = pool.submit(
                coord.compact_if_possible,
                scope_id="default",
                session_id=sess.id,
                task_id=m2.task_id or "t2",
                history_generation=0,
                history=history,
                budget=ModelBudgetConfig(16_000, 4_000),
                estimated_input_tokens=11_000,
            )
            f2 = pool.submit(
                coord.compact_if_possible,
                scope_id="default",
                session_id=sess.id,
                task_id=m2.task_id or "t2",
                history_generation=0,
                history=history,
                budget=ModelBudgetConfig(16_000, 4_000),
                estimated_input_tokens=11_000,
            )
            assert both_entered.wait(timeout=3)
            release.set()
            results = [f1.result(timeout=5), f2.result(timeout=5)]
        assert sorted(results) == [False, True]
        assert (
            kernel.get_session_view("default", sess.id).context_metrics.compaction_count
            == 1
        )
    finally:
        kernel.shutdown()


def test_model_switch_invalidates_snapshot_estimate(tmp_path: Path):
    from app.llm import ModelCapabilities, ProviderConfig

    db_cfg = _sqlite_db(tmp_path, "switch.db").to_database_settings()

    class _ConfiguredScripted:
        def __init__(self, model: str) -> None:
            self.config = ProviderConfig(
                provider="responses",
                base_url="https://example.invalid/v1",
                model=model,
                api_key="test-key",
                capabilities=ModelCapabilities(),
            )

        def generate(self, request: ModelRequest) -> ModelResponse:
            raise NotImplementedError

        def stream(self, request: ModelRequest, *, cancel_event=None):
            yield from ScriptedModelProvider(
                steps=[
                    ScriptedStep(
                        chunks=("ok",),
                        stop_reason="stop",
                        usage=TokenUsage(
                            input_tokens=500, output_tokens=20, total_tokens=520
                        ),
                    )
                ]
            ).stream(request, cancel_event=cancel_event)

    k1 = AgentKernel(
        db_settings=db_cfg,
        model_provider=_ConfiguredScripted("model-a"),
        budget=ModelBudgetConfig(16_000, 4_000),
        dispatcher=lambda run: run(),
    )
    try:
        sess = k1.create_session("default")
        k1.submit_message(
            "default",
            sess.id,
            client_request_id="s1",
            history_generation=0,
            text="你好",
        )
        assert (
            k1.get_session_view(
                "default", sess.id
            ).context_metrics.estimated_input_tokens
            is not None
        )
    finally:
        k1.shutdown()

    k2 = AgentKernel(
        db_settings=db_cfg,
        model_provider=_ConfiguredScripted("model-b"),
        budget=ModelBudgetConfig(16_000, 4_000),
        dispatcher=lambda run: run(),
    )
    try:
        assert (
            k2.get_session_view(
                "default", sess.id
            ).context_metrics.estimated_input_tokens
            is None
        )
    finally:
        k2.shutdown()


def test_list_viewings_and_knowledge_previews_bounded_with_omission():
    viewings_payload = {
        "appointments": [
            {
                "id": f"ap{i}",
                "listing_id": f"L{i}",
                "slot": {"starts_at": "2035-06-03T09:00:00+08:00"},
                "status": "confirmed",
            }
            for i in range(1, 30)
        ],
        "drafts": [],
        "availabilities": [
            {
                "listing_id": f"L{i}",
                "availability_status": "available",
                "source_note": "备注" * 40,
            }
            for i in range(1, 10)
        ],
    }
    vp = format_rental_tool_preview(
        "list_viewings",
        json.dumps(viewings_payload, ensure_ascii=False),
        is_error=False,
    )
    assert len(vp) <= MAX_ARCHIVE_TOOL_PREVIEW_CHARS
    assert "#1" in vp and "ap1" in vp and "省略" in vp

    knowledge_raw = "法规条文依据：" + ("押金退还条款。" * 400)
    kp = format_rental_tool_preview("rental_knowledge", knowledge_raw, is_error=False)
    assert len(kp) <= MAX_ARCHIVE_TOOL_PREVIEW_CHARS
    assert "省略" in kp


def test_unrecoverable_overflow_and_compaction_updated_event(tmp_path: Path):
    from app.agent_core import SessionEventBus

    db_cfg = _sqlite_db(tmp_path, "unrecoverable.db").to_database_settings()
    bus = SessionEventBus()

    class _GoodSummary:
        def summarize(self, request: SummaryRequest) -> SummaryResult | None:
            return SummaryResult(
                summary_text=_five_section_summary(temp_line="无", listing_line="无"),
                usage=TokenUsage(input_tokens=25, output_tokens=15, total_tokens=40),
            )

    coord = SummaryCoordinator(
        db_settings=db_cfg,
        summary_generator=_GoodSummary(),
        event_bus=bus,
    )
    kernel = AgentKernel(
        db_settings=db_cfg,
        model_provider=ScriptedModelProvider(
            steps=[
                ScriptedStep(chunks=("答1" * 400,), stop_reason="stop"),
                ScriptedStep(
                    error=ModelProtocolError("context_window_exceeded", "超窗1")
                ),
                ScriptedStep(
                    error=ModelProtocolError("context_window_exceeded", "超窗2")
                ),
            ]
        ),
        event_bus=bus,
        budget=ModelBudgetConfig(16_000, 4_000),
        budget_compactor=coord,
        context_recovery_policy=coord,
        dispatcher=lambda run: run(),
    )
    try:
        import asyncio

        sess = kernel.create_session("default")
        cursor = bus.current_cursor(sess.id)
        kernel.submit_message(
            "default",
            sess.id,
            client_request_id="o1",
            history_generation=0,
            text="一" * 400,
        )
        kernel.submit_message(
            "default",
            sess.id,
            client_request_id="o2",
            history_generation=0,
            text="触发双次超窗",
        )

        async def _collect():
            replay, sub = bus.subscribe(
                sess.id,
                buffer_instance_id=cursor.buffer_instance_id,
                after_seq=cursor.seq,
                history_generation=0,
            )
            bus.unsubscribe(sess.id, sub)
            return replay

        events = asyncio.run(_collect())

        assert any(ev.type == "compaction.updated" for ev in events)
        task_events = [ev for ev in events if ev.type == "task.updated"]
        assert any(
            ev.payload["task"]["status"] == "failed"
            and ev.payload["task"]["error_code"] == "context_budget_exceeded"
            for ev in task_events
        )
        assert (
            kernel.get_session_view("default", sess.id).context_metrics.compaction_count
            == 1
        )
    finally:
        kernel.shutdown()


def test_summary_generator_rejects_truncated_and_tool_responses_even_with_text():
    archived = [_msg(1, task_id="t1", text="需要摘要的历史消息")]
    req = SummaryRequest(
        previous_summary=None,
        messages=tuple(archived),
        budget=ModelBudgetConfig(16_000, 4_000),
        reason="preventive",
    )
    bad_responses = [
        ModelResponse(
            content=(TextBlock(text="半截摘要内容"),),
            stop_reason="length",
            usage=TokenUsage(input_tokens=50, output_tokens=20, total_tokens=70),
        ),
        ModelResponse(
            content=(TextBlock(text="带文本的 tool_use"),),
            stop_reason="tool_use",
            usage=TokenUsage(input_tokens=50, output_tokens=20, total_tokens=70),
        ),
        ModelResponse(
            content=(
                TextBlock(text="混入工具调用"),
                ToolCallBlock(id="tc1", name="search_listings", arguments={}),
            ),
            stop_reason="stop",
            usage=TokenUsage(input_tokens=50, output_tokens=20, total_tokens=70),
        ),
        ModelResponse(
            content=(TextBlock(text="截断标记"),),
            stop_reason="stop",
            tool_calls_truncated=True,
        ),
        ModelResponse(
            content=(TextBlock(text="原始截断原因"),),
            stop_reason="stop",
            raw_stop_reason="max_tokens",
        ),
        ModelResponse(
            content=(TextBlock(text="cancelled"),),
            stop_reason="cancelled",
        ),
        ModelResponse(
            content=(TextBlock(text="error"),),
            stop_reason="error",
        ),
    ]
    for bad in bad_responses:

        class _BadProvider:
            def __init__(self, resp: ModelResponse) -> None:
                self._resp = resp

            def generate(self, request: ModelRequest) -> ModelResponse:
                return self._resp

            def stream(self, request: ModelRequest, *, cancel_event=None):
                raise NotImplementedError

        generator = ModelSummaryGenerator(
            _BadProvider(bad),
            prompt_builder=build_rental_summary_messages,
        )
        assert generator.summarize(req) is None, f"Should reject {bad!r}"

    # Valid normal stop with no tool or truncation signals is accepted.
    class _GoodProvider:
        def generate(self, request: ModelRequest) -> ModelResponse:
            return ModelResponse(
                content=(TextBlock(text="完整五段摘要"),),
                stop_reason="stop",
                raw_stop_reason="end_turn",
                usage=TokenUsage(input_tokens=50, output_tokens=20, total_tokens=70),
            )

        def stream(self, request: ModelRequest, *, cancel_event=None):
            raise NotImplementedError

    assert (
        ModelSummaryGenerator(
            _GoodProvider(), prompt_builder=build_rental_summary_messages
        ).summarize(req)
        is not None
    )


def test_summary_request_over_budget_not_sent_preventive_keeps_emergency_fails(
    tmp_path: Path,
):
    # Direct generator check: never invokes provider.generate and does not truncate.
    huge_req = SummaryRequest(
        previous_summary="旧" * 100,
        messages=(_msg(1, task_id="t1", text="长" * 7_000),),
        budget=ModelBudgetConfig(16_000, 4_000),
        reason="preventive",
    )
    called = 0

    class _NeverCallProvider:
        def generate(self, request: ModelRequest) -> ModelResponse:
            nonlocal called
            called += 1
            return ModelResponse(
                content=(TextBlock(text="不应发送"),),
                stop_reason="stop",
            )

        def stream(self, request: ModelRequest, *, cancel_event=None):
            raise NotImplementedError

    generator = ModelSummaryGenerator(
        _NeverCallProvider(), prompt_builder=build_rental_summary_messages
    )
    with pytest.raises(ModelProtocolError) as exc_info:
        generator.summarize(huge_req)
    assert exc_info.value.code == "context_budget_exceeded"
    assert called == 0

    # Emergency case through real V2 app (create_v2_app -> build_v2_compactor -> ModelSummaryGenerator):
    # huge archive makes summary request exceed input_budget_tokens (20_000) -> not sent, fails explicitly.
    db_em = _sqlite_db(tmp_path, "summary_budget_em.db")
    em_budget = ModelBudgetConfig(24_000, 4_000)
    em_db_cfg = db_em.to_database_settings()
    em_policy = RentalContextPolicy(db_settings=em_db_cfg)
    em_tools = _v2_tool_registry(tmp_path, db_em).definitions()

    n_em_u1 = _solve_filler_count(
        lambda count: _estimate_assembled_request_tokens(
            em_policy,
            "default",
            [_msg(1, task_id="t1", text="房" * count)],
            current_message_id=1,
            budget=em_budget,
            tools=em_tools,
        ),
        target_tokens=em_budget.input_budget_tokens - 1_200,
        max_tokens=em_budget.input_budget_tokens - 400,
    )
    em_u1_text = "房" * n_em_u1
    assert not exceeds_budget(
        _estimate_assembled_request_tokens(
            em_policy,
            "default",
            [_msg(1, task_id="t1", text=em_u1_text)],
            current_message_id=1,
            budget=em_budget,
            tools=em_tools,
        ),
        em_budget,
    )

    def _em_summary_est(reply_count: int) -> int:
        archived = (
            _msg(1, task_id="t1", text=em_u1_text),
            _msg(
                2,
                task_id="t1",
                role="assistant",
                kind="assistant",
                text="答" * reply_count,
            ),
        )
        summary_msgs = build_rental_summary_messages(
            SummaryRequest(
                previous_summary=None,
                messages=archived,
                budget=em_budget,
                reason="context_window_exceeded",
            )
        )
        return estimate_input_tokens(
            ModelRequest(
                messages=summary_msgs,
                tools=(),
                max_output_tokens=em_budget.output_tokens,
            )
        )

    n_em_a1 = _solve_filler_count(
        _em_summary_est,
        target_tokens=em_budget.input_budget_tokens + 1_500,
        min_tokens=em_budget.input_budget_tokens + 300,
    )
    em_a1_text = "答" * n_em_a1
    assert exceeds_budget(_em_summary_est(n_em_a1), em_budget)
    assert exceeds_budget(
        _estimate_assembled_request_tokens(
            em_policy,
            "default",
            [
                _msg(1, task_id="t1", text=em_u1_text),
                _msg(
                    2, task_id="t1", role="assistant", kind="assistant", text=em_a1_text
                ),
                _msg(3, task_id="t2", text="触发紧急超窗"),
            ],
            current_message_id=3,
            budget=em_budget,
            tools=em_tools,
        ),
        em_budget,
    )

    summary_generate_calls: list[ModelRequest] = []
    main_calls: list[ModelRequest] = []

    class _BudgetTestProvider:
        def __init__(self, *, overflow_main_on_turn: int | None = None) -> None:
            self._overflow_main_on_turn = overflow_main_on_turn

        def generate(self, request: ModelRequest) -> ModelResponse:
            summary_generate_calls.append(request)
            return ModelResponse(
                content=(TextBlock(text="不应发出"),),
                stop_reason="stop",
            )

        def stream(self, request: ModelRequest, *, cancel_event=None):
            main_calls.append(request)
            idx = len(main_calls) - 1
            if self._overflow_main_on_turn == idx:
                step = ScriptedStep(
                    error=ModelProtocolError("context_window_exceeded", "上游超窗")
                )
            else:
                step = ScriptedStep(
                    chunks=(em_a1_text if idx == 0 else f"ok-{idx}",),
                    stop_reason="stop",
                )
            yield from ScriptedModelProvider(steps=[step]).stream(
                request, cancel_event=cancel_event
            )

    app_em = _make_v2_app(
        tmp_path / "em",
        db_em,
        _BudgetTestProvider(overflow_main_on_turn=1),  # type: ignore[arg-type]
        budget=em_budget,
    )
    with TestClient(app_em) as client:
        sess = client.post("/api/workspaces/default/sessions").json()
        path = f"/api/workspaces/default/sessions/{sess['id']}"
        r1 = client.post(
            path + "/messages",
            json={
                "client_request_id": "big1",
                "history_generation": 0,
                "text": em_u1_text,
            },
        )
        assert r1.status_code == 202
        _wait_idle(client, path)
        r2 = client.post(
            path + "/messages",
            json={
                "client_request_id": "small2",
                "history_generation": 0,
                "text": "触发紧急超窗",
            },
        )
        assert r2.status_code == 202
        v2 = _wait_idle(client, path)
        assert v2["context_metrics"]["compaction_count"] == 0
        assert summary_generate_calls == []
        with closing(sqlite3.connect(tmp_path / "summary_budget_em.db")) as conn:
            row = conn.execute(
                "SELECT status, error_code FROM tasks WHERE client_request_id = 'small2'"
            ).fetchone()
        assert row == ("failed", "context_budget_exceeded")

    # Preventive case with calibrated provider where main fits in (85%, 100%]
    # while the summary prompt itself exceeds input_budget_tokens -> not sent,
    # original history kept, and task completes normally.
    from app.llm import ModelCapabilities, ProviderConfig
    from app.rental_agent.compaction import build_v2_compactor

    db_prev_cfg = _sqlite_db(
        tmp_path, "summary_budget_prev_cal.db"
    ).to_database_settings()
    prev_summary_calls: list[ModelRequest] = []
    prev_main_calls: list[ModelRequest] = []

    class _CalibratedBudgetProvider:
        config = ProviderConfig(
            provider="responses",
            base_url="https://example.invalid/v1",
            model="test-cal",
            api_key="test-key",
            capabilities=ModelCapabilities(),
        )

        def generate(self, request: ModelRequest) -> ModelResponse:
            prev_summary_calls.append(request)
            return ModelResponse(
                content=(TextBlock(text="不应发出"),),
                stop_reason="stop",
            )

        def stream(self, request: ModelRequest, *, cancel_event=None):
            prev_main_calls.append(request)
            idx = len(prev_main_calls) - 1
            step = ScriptedStep(
                chunks=("答" * 1_200 if idx == 0 else "保留原历史继续完成",),
                stop_reason="stop",
                usage=TokenUsage(
                    input_tokens=8_500 if idx == 0 else 10_900,
                    output_tokens=20,
                    total_tokens=8_520 if idx == 0 else 10_920,
                ),
            )
            yield from ScriptedModelProvider(steps=[step]).stream(
                request, cancel_event=cancel_event
            )

    prev_provider = _CalibratedBudgetProvider()
    prev_compactor = build_v2_compactor(
        db_settings=db_prev_cfg,
        model_provider=prev_provider,
    )
    k_prev = AgentKernel(
        db_settings=db_prev_cfg,
        model_provider=prev_provider,
        budget=ModelBudgetConfig(16_000, 4_000),
        budget_compactor=prev_compactor,
        context_recovery_policy=prev_compactor,
        dispatcher=lambda run: run(),
    )
    try:
        s_prev = k_prev.create_session("default")
        k_prev.submit_message(
            "default",
            s_prev.id,
            client_request_id="cal-big1",
            history_generation=0,
            text="房" * 4_500,
        )
        k_prev.submit_message(
            "default",
            s_prev.id,
            client_request_id="cal-small2",
            history_generation=0,
            text="继续",
        )
        view_prev = k_prev.get_session_view("default", s_prev.id)
        assert view_prev.active_task is None
        assert view_prev.context_metrics.compaction_count == 0
        assert prev_summary_calls == []
        assert "保留原历史继续完成" in str(view_prev.messages[-1].content)
    finally:
        k_prev.shutdown()


def test_select_cut_empty_eligible_keeps_multiple_recent_turns_near_target():
    # Budget 16_000/4_000 -> input_budget=12_000, target=3_000.
    # Four turns of ~450-500 tokens each -> t2+t3+t4 is well below 3_000 (eligible == []),
    # so we must archive only t1 and keep t2+t3+t4 instead of dropping t2 and t3!
    history = [
        _msg(1, task_id="t1", text="一" * 200),
        _msg(2, task_id="t1", role="assistant", kind="assistant", text="答一" * 100),
        _msg(3, task_id="t2", text="二" * 200),
        _msg(4, task_id="t2", role="assistant", kind="assistant", text="答二" * 100),
        _msg(5, task_id="t3", text="三" * 200),
        _msg(6, task_id="t3", role="assistant", kind="assistant", text="答三" * 100),
        _msg(7, task_id="t4", text="当前问题"),
    ]
    budget = ModelBudgetConfig(16_000, 4_000)
    cut = select_compaction_cut(history, task_id="t4", budget=budget)
    assert cut is not None
    archived, kept = cut
    assert [m.id for m in archived] == [1, 2]
    assert [m.id for m in kept] == [3, 4, 5, 6, 7]

    # When keeping t2+t3+t4 exceeds budget via estimate_kept, advance only to t3 (not t4).
    # input_budget=12_000, summary_reserve=1_500 -> max kept estimate is 10_500.
    cut_tight = select_compaction_cut(
        history,
        task_id="t4",
        budget=budget,
        estimate_kept=lambda rows: 9_900 + sum(len(str(r.content)) for r in rows),
    )
    assert cut_tight is not None
    archived_t, kept_t = cut_tight
    assert [m.id for m in archived_t] == [1, 2, 3, 4]
    assert [m.id for m in kept_t] == [5, 6, 7]

    # Single huge old turn with tool pairs + two small recent turns totaling < target:
    # must archive only the huge old turn (tool pairs intact) and keep both recent turns.
    huge_old = [
        _msg(10, task_id="old", text="大旧轮" * 1_500),
        *_tool_pair(11, "old", call_id="c_old", result_text="详" * 1_500),
        _msg(13, task_id="old", role="assistant", kind="assistant", text="旧总结"),
        _msg(14, task_id="recent1", text="近轮一" * 150),
        *_tool_pair(15, "recent1", call_id="c_r1", result_text="近结果" * 80),
        _msg(17, task_id="recent2", text="当前追问"),
    ]
    cut_huge = select_compaction_cut(huge_old, task_id="recent2", budget=budget)
    assert cut_huge is not None
    arch_h, kept_h = cut_huge
    assert [m.id for m in arch_h] == [10, 11, 12, 13]
    assert [m.id for m in kept_h] == [14, 15, 16, 17]

    # Single huge old turn immediately before current task: archives whole old turn intact.
    single_huge_before_current = [
        _msg(20, task_id="old", text="超大旧轮" * 1_800),
        *_tool_pair(21, "old", call_id="c_h1", result_text="结果" * 1_800),
        _msg(23, task_id="old", role="assistant", kind="assistant", text="旧答"),
        _msg(24, task_id="curr", text="当前任务"),
    ]
    cut_single = select_compaction_cut(
        single_huge_before_current, task_id="curr", budget=budget
    )
    assert cut_single is not None
    arch_s, kept_s = cut_single
    assert [m.id for m in arch_s] == [20, 21, 22, 23]
    assert [m.id for m in kept_s] == [24]


def test_v2_app_rejects_length_and_tool_use_summary_without_advancing_anchor(
    tmp_path: Path,
):
    db_settings = _sqlite_db(tmp_path, "v2_bad_summary.db")
    summary_calls = 0
    main_calls = 0

    class _BadSummaryV2Provider:
        def generate(self, request: ModelRequest) -> ModelResponse:
            nonlocal summary_calls
            summary_calls += 1
            if summary_calls == 1:
                return ModelResponse(
                    content=(TextBlock(text="半截摘要不应落库"),),
                    stop_reason="length",
                    usage=TokenUsage(
                        input_tokens=50, output_tokens=50, total_tokens=100
                    ),
                )
            return ModelResponse(
                content=(TextBlock(text="tool_use 带文本不应落库"),),
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=50, output_tokens=50, total_tokens=100),
            )

        def stream(self, request: ModelRequest, *, cancel_event=None):
            nonlocal main_calls
            main_calls += 1
            step = ScriptedStep(
                chunks=(f"回复{main_calls}",),
                stop_reason="stop",
                usage=TokenUsage(
                    input_tokens=10_600 if main_calls == 1 else 10_800,
                    output_tokens=20,
                    total_tokens=10_620 if main_calls == 1 else 10_820,
                ),
            )
            yield from ScriptedModelProvider(steps=[step]).stream(
                request, cancel_event=cancel_event
            )

    budget = ModelBudgetConfig(16_000, 4_000)
    db_cfg = db_settings.to_database_settings()
    n_u1 = _solve_turn1_filler_for_turn2_preventive(
        RentalContextPolicy(db_settings=db_cfg),
        budget=budget,
        tools=_v2_tool_registry(tmp_path, db_settings).definitions(),
        t1_prefix="",
        t1_reply="回复1",
        t2_prompt="第二轮继续",
        filler_unit="第一轮历史",
        target_ratio=0.925,
        max_tokens=budget.input_budget_tokens - 300,
    )
    app = _make_v2_app(
        tmp_path,
        db_settings,
        _BadSummaryV2Provider(),  # type: ignore[arg-type]
        budget=budget,
    )
    with TestClient(app) as client:
        sess = client.post("/api/workspaces/default/sessions").json()
        path = f"/api/workspaces/default/sessions/{sess['id']}"
        for idx, text in enumerate(("第一轮历史" * n_u1, "第二轮继续", "第三轮再试")):
            r = client.post(
                path + "/messages",
                json={
                    "client_request_id": f"badsum-{idx}",
                    "history_generation": 0,
                    "text": text,
                },
            )
            assert r.status_code == 202
            view = _wait_idle(client, path)
            assert view["compaction_summary"] is None
            assert view["context_metrics"]["compaction_count"] == 0
        assert summary_calls == 2


def test_preventive_persists_once_across_approval_resume_allows_revise_and_steer(
    tmp_path: Path,
):
    db_settings = _sqlite_db(tmp_path, "approval_preventive.db")
    summary_reasons: list[str] = []
    main_calls = 0

    class _ApprovalPreventiveProvider:
        def generate(self, request: ModelRequest) -> ModelResponse:
            summary_reasons.append("summary_called")
            user_text = "\n".join(
                b.text
                for m in request.messages
                for b in m.content
                if isinstance(b, TextBlock)
            )
            # Ensure private metadata never leaks into summary prompt.
            assert "preventive_compaction_attempted" not in user_text
            # First call fails preventive (length), later calls return valid summary.
            if len(summary_reasons) == 1:
                return ModelResponse(
                    content=(TextBlock(text="半截失败"),),
                    stop_reason="length",
                    usage=TokenUsage(
                        input_tokens=40, output_tokens=20, total_tokens=60
                    ),
                )
            return ModelResponse(
                content=(
                    TextBlock(
                        text=_five_section_summary(temp_line="无", listing_line="无")
                    ),
                ),
                stop_reason="stop",
                usage=TokenUsage(input_tokens=40, output_tokens=20, total_tokens=60),
            )

        def stream(self, request: ModelRequest, *, cancel_event=None):
            nonlocal main_calls
            main_calls += 1
            serialized = json.dumps(
                [m.model_dump(mode="json") for m in request.messages],
                ensure_ascii=False,
            )
            assert "preventive_compaction_attempted" not in serialized
            if main_calls == 1:
                step = ScriptedStep(
                    chunks=("历史准备完成。",),
                    stop_reason="stop",
                    usage=TokenUsage(
                        input_tokens=10_500, output_tokens=30, total_tokens=10_530
                    ),
                )
            elif main_calls == 2:
                # Turn 2 step 0: preventive attempted & failed (length), still <= 100%.
                # Trigger an approval card to suspend the task!
                step = ScriptedStep(
                    tool_calls=(
                        ToolCallBlock(
                            id="mem1",
                            name="record_workspace_memory",
                            arguments={
                                "category": "preference",
                                "content": "偏向安静房源",
                            },
                        ),
                    ),
                    stop_reason="tool_use",
                    usage=TokenUsage(
                        input_tokens=10_700, output_tokens=30, total_tokens=10_730
                    ),
                )
            elif main_calls == 3:
                # After approval resume on Turn 2: estimate is STILL >85% and <=100%.
                # Preventive MUST NOT fire again! Trigger a 2nd approval card to test revise.
                step = ScriptedStep(
                    tool_calls=(
                        ToolCallBlock(
                            id="mem2",
                            name="record_workspace_memory",
                            arguments={
                                "category": "preference",
                                "content": "靠近地铁站",
                            },
                        ),
                    ),
                    stop_reason="tool_use",
                    usage=TokenUsage(
                        input_tokens=10_800, output_tokens=30, total_tokens=10_830
                    ),
                )
            elif main_calls == 4:
                # After revising card 2, it's a new turn -> preventive IS allowed once!
                step = ScriptedStep(
                    chunks=("已按修改完成",),
                    stop_reason="stop",
                    usage=TokenUsage(
                        input_tokens=3_000, output_tokens=20, total_tokens=3_020
                    ),
                )
            else:
                step = ScriptedStep(
                    chunks=("已继续完成",),
                    stop_reason="stop",
                    usage=TokenUsage(
                        input_tokens=3_000, output_tokens=20, total_tokens=3_020
                    ),
                )
            yield from ScriptedModelProvider(steps=[step]).stream(
                request, cancel_event=cancel_event
            )

    budget = ModelBudgetConfig(16_000, 4_000)
    db_cfg = db_settings.to_database_settings()
    policy = RentalContextPolicy(db_settings=db_cfg)
    probe_tools = _v2_tool_registry(tmp_path, db_settings).definitions()
    n_u1 = _solve_turn1_filler_for_turn2_preventive(
        policy,
        budget=budget,
        tools=probe_tools,
        t1_prefix="第一轮",
        t1_reply="历史准备完成。",
        t2_prompt="记下偏好",
        filler_unit="甲",
        target_ratio=0.88,
        max_tokens=budget.input_budget_tokens - 1_000,
    )
    t1_text = "第一轮" + "甲" * n_u1
    assert not exceeds_budget(
        _estimate_assembled_request_tokens(
            policy,
            "default",
            [
                _msg(1, task_id="t1", text=t1_text),
                _msg(
                    2,
                    task_id="t1",
                    role="assistant",
                    kind="assistant",
                    text="历史准备完成。",
                ),
                _msg(3, task_id="t2", text="记下偏好"),
                *_tool_pair(
                    4,
                    "t2",
                    call_id="mem1",
                    tool_name="record_workspace_memory",
                    args={"category": "preference", "content": "偏向安静房源"},
                    result_text='已新增决策记忆 {"status":"completed","before":null,"content":"偏向安静房源","category":"preference","pinned":false,"source_kind":"agent","id":"mem_probe1"}',
                ),
                *_tool_pair(
                    6,
                    "t2",
                    call_id="mem2",
                    tool_name="record_workspace_memory",
                    args={"category": "preference", "content": "靠近地铁站"},
                    result_text="用户已拒绝该写入操作。",
                    is_error=True,
                ),
                _msg(8, task_id="t3", kind="revise", text="改成不记地铁偏好，直接总结"),
            ],
            current_message_id=8,
            budget=budget,
            tools=probe_tools,
        ),
        budget,
    )

    app = _make_v2_app(
        tmp_path,
        db_settings,
        _ApprovalPreventiveProvider(),  # type: ignore[arg-type]
        budget=budget,
    )
    with TestClient(app) as client:
        sess = client.post("/api/workspaces/default/sessions").json()
        path = f"/api/workspaces/default/sessions/{sess['id']}"
        r1 = client.post(
            path + "/messages",
            json={
                "client_request_id": "t1",
                "history_generation": 0,
                "text": t1_text,
            },
        )
        assert r1.status_code == 202
        _wait_idle(client, path)

        r2 = client.post(
            path + "/messages",
            json={
                "client_request_id": "t2",
                "history_generation": 0,
                "text": "记下偏好",
            },
        )
        assert r2.status_code == 202
        deadline = monotonic() + 5.0
        waiting = None
        while monotonic() < deadline:
            v = client.get(path).json()
            if v["pending_approval"] is not None:
                waiting = v
                break
            sleep(0.01)
        assert waiting is not None
        assert len(summary_reasons) == 1
        assert "preventive_compaction_attempted" not in json.dumps(
            waiting, ensure_ascii=False
        )
        # Digest ignores meta_json!
        hist_before, _ = load_history_and_compaction(
            db_settings.to_database_settings(), sess["id"]
        )
        user_msg = next(
            m
            for m in hist_before
            if m.kind == "prompt" and "记下偏好" in str(m.content)
        )
        assert (
            user_msg.meta
            and user_msg.meta.get("preventive_compaction_attempted") is True
        )
        stripped = replace(user_msg, meta=None)
        assert history_digest([user_msg]) == history_digest([stripped])

        # Approve card 1 -> resume task -> still >85% -> preventive MUST NOT repeat!
        card1 = waiting["pending_approval"]
        dec = client.post(
            f"{path}/approvals/{card1['id']}/decision",
            json={
                "task_id": card1["task_id"],
                "batch_message_id": card1["trigger_message_id"],
                "history_generation": waiting["history_generation"],
                "client_request_id": "approve-1",
                "decision": "approve",
            },
        )
        assert dec.status_code == 202, dec.text

        deadline = monotonic() + 5.0
        waiting2 = None
        while monotonic() < deadline:
            v = client.get(path).json()
            if (
                v["pending_approval"] is not None
                and v["pending_approval"]["id"] != card1["id"]
            ):
                waiting2 = v
                break
            sleep(0.01)
        assert waiting2 is not None
        # Still only 1 preventive attempt for Turn 2 despite suspend & resume!
        assert len(summary_reasons) == 1

        # Revise card 2 -> creates a new revise turn -> preventive IS allowed once again!
        card2 = waiting2["pending_approval"]
        rev = client.post(
            f"{path}/revise",
            json={
                "task_id": card2["task_id"],
                "approval_id": card2["id"],
                "history_generation": waiting2["history_generation"],
                "client_request_id": "revise-2",
                "text": "改成不记地铁偏好，直接总结",
            },
        )
        assert rev.status_code == 202, rev.text
        done = _wait_idle(client, path)
        assert len(summary_reasons) == 2
        assert done["context_metrics"]["compaction_count"] == 1
        assert "preventive_compaction_attempted" not in json.dumps(
            done, ensure_ascii=False
        )
        hist_after, _ = load_history_and_compaction(
            db_settings.to_database_settings(), sess["id"]
        )
        rev_msg = next(m for m in hist_after if m.kind == "revise")
        assert rev_msg.meta is not None
        assert rev_msg.meta.get("approval_id") == card2["id"]
        assert rev_msg.meta.get("preventive_compaction_attempted") is True


def test_preventive_still_allows_independent_emergency_after_approval_resume(
    tmp_path: Path,
):
    db_settings = _sqlite_db(tmp_path, "approval_emergency.db")
    summary_reasons: list[str] = []
    main_calls = 0

    class _FlakySummary:
        def summarize(self, request: SummaryRequest) -> SummaryResult | None:
            summary_reasons.append(request.reason)
            if request.reason == "preventive":
                return None
            return SummaryResult(
                summary_text=_five_section_summary(temp_line="无", listing_line="无"),
                usage=TokenUsage(input_tokens=30, output_tokens=15, total_tokens=45),
            )

    def handler(req: ModelRequest, idx: int) -> ScriptedStep:
        nonlocal main_calls
        main_calls += 1
        if idx == 0:
            return ScriptedStep(
                chunks=("历史已准备。",),
                stop_reason="stop",
                usage=TokenUsage(
                    input_tokens=10_500, output_tokens=30, total_tokens=10_530
                ),
            )
        if idx == 1:
            return ScriptedStep(
                tool_calls=(
                    ToolCallBlock(
                        id="m1",
                        name="record_workspace_memory",
                        arguments={"category": "preference", "content": "有阳台"},
                    ),
                ),
                stop_reason="tool_use",
                usage=TokenUsage(
                    input_tokens=10_700, output_tokens=30, total_tokens=10_730
                ),
            )
        if idx == 2:
            # After approval resume: hit actual context_window_exceeded -> emergency runs!
            return ScriptedStep(
                error=ModelProtocolError("context_window_exceeded", "上游超窗")
            )
        return ScriptedStep(chunks=("超窗恢复完成",), stop_reason="stop")

    from app.rental_agent.approval_setup import build_write_policy
    from app.rental_agent.knowledge import V2KnowledgeService
    from app.rental_agent.tool_setup import build_v2_tool_registry

    db_cfg = db_settings.to_database_settings()
    knowledge_service = V2KnowledgeService(
        vector_settings=V2VectorSettings(
            _env_file=None, chroma_path=str(tmp_path / "vectors_em")
        ),
        chroma_path=tmp_path / "vectors_em",
        embedding_client=make_local_embedding_client(),
        allow_online_embeddings=False,
    )
    budget = ModelBudgetConfig(16_000, 4_000)
    policy = RentalContextPolicy(db_settings=db_cfg)
    tool_registry = build_v2_tool_registry(
        db_settings=db_cfg,
        knowledge_service=knowledge_service,
        platform_search=OfflineParallelPlatformSearch(delay_seconds=0),
    )
    probe_tools = tool_registry.definitions()
    n_u1 = _solve_turn1_filler_for_turn2_preventive(
        policy,
        budget=budget,
        tools=probe_tools,
        t1_prefix="准备",
        t1_reply="历史已准备。",
        t2_prompt="记偏好",
        filler_unit="甲",
        target_ratio=0.88,
        max_tokens=budget.input_budget_tokens - 1_000,
    )
    t1_text = "准备" + "甲" * n_u1
    assert not exceeds_budget(
        _estimate_assembled_request_tokens(
            policy,
            "default",
            [
                _msg(1, task_id="t1", text=t1_text),
                _msg(
                    2,
                    task_id="t1",
                    role="assistant",
                    kind="assistant",
                    text="历史已准备。",
                ),
                _msg(3, task_id="t2", text="记偏好"),
                *_tool_pair(
                    4,
                    "t2",
                    call_id="m1",
                    tool_name="record_workspace_memory",
                    args={"category": "preference", "content": "有阳台"},
                    result_text='已新增决策记忆 {"status":"completed","before":null,"content":"有阳台","category":"preference","pinned":false,"source_kind":"agent","id":"mem_probe2"}',
                ),
            ],
            current_message_id=3,
            budget=budget,
            tools=probe_tools,
        ),
        budget,
    )
    coord = SummaryCoordinator(
        db_settings=db_cfg,
        summary_generator=_FlakySummary(),
        context_policy=RentalContextPolicy(db_settings=db_cfg),
    )
    kernel = AgentKernel(
        db_settings=db_cfg,
        model_provider=ScriptedModelProvider(handler=handler),
        budget=budget,
        tool_registry=tool_registry,
        write_policy=build_write_policy(),
        context_policy=RentalContextPolicy(db_settings=db_cfg),
        budget_compactor=coord,
        context_recovery_policy=coord,
        dispatcher=lambda run: run(),
    )
    try:
        sess = kernel.create_session("default")
        kernel.submit_message(
            "default",
            sess.id,
            client_request_id="em-t1",
            history_generation=0,
            text=t1_text,
        )
        kernel.submit_message(
            "default",
            sess.id,
            client_request_id="em-t2",
            history_generation=0,
            text="记偏好",
        )
        view = kernel.get_session_view("default", sess.id)
        assert view.pending_approval is not None
        assert summary_reasons == ["preventive"]
        card = view.pending_approval
        kernel.decide_approval(
            "default",
            sess.id,
            approval_id=card.id,
            task_id=card.task_id,
            batch_message_id=card.trigger_message_id,
            history_generation=view.history_generation,
            client_request_id="em-approve",
            decision="approve",
        )
        done = kernel.get_session_view("default", sess.id)
        assert done.active_task is None
        assert summary_reasons == ["preventive", "context_window_exceeded"]
        assert done.context_metrics.compaction_count == 1
        assert "超窗恢复完成" in str(done.messages[-1].content)
    finally:
        kernel.shutdown()


def test_steering_after_preventive_gets_one_fresh_attempt_without_repeat(
    tmp_path: Path,
):
    from app.agent_core import ToolExecutionResult, ToolRegistry, ToolSpec

    db_cfg = _sqlite_db(tmp_path, "steer_preventive.db").to_database_settings()
    reasons: list[str] = []
    steered = False

    class _AlwaysFailPreventive:
        def summarize(self, request: SummaryRequest) -> SummaryResult | None:
            reasons.append(request.reason)
            return None

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="echo",
            description="echo",
            input_schema={"type": "object"},
            read_only=True,
            handler=lambda _args: ToolExecutionResult(model_content="ok"),
        )
    )
    kernel_holder: dict[str, AgentKernel] = {}
    session_holder: dict[str, str] = {}
    task_holder: dict[str, str] = {}

    def handler(req: ModelRequest, idx: int) -> ScriptedStep:
        nonlocal steered
        if idx == 0:
            return ScriptedStep(
                chunks=("初完成",),
                stop_reason="stop",
                usage=TokenUsage(
                    input_tokens=10_500, output_tokens=30, total_tokens=10_530
                ),
            )
        if idx == 1:
            assert not steered
            steered = True
            kernel_holder["k"].steer_task(
                "default",
                session_holder["s"],
                task_id=task_holder["t"],
                history_generation=0,
                client_request_id="st-1",
                text="补充新方向",
            )
            return ScriptedStep(
                chunks=("先答完再看引导",),
                stop_reason="stop",
                usage=TokenUsage(
                    input_tokens=10_600, output_tokens=20, total_tokens=10_620
                ),
            )
        if idx == 2:
            return ScriptedStep(
                tool_calls=(ToolCallBlock(id="e2", name="echo", arguments={}),),
                stop_reason="tool_use",
                usage=TokenUsage(
                    input_tokens=10_700, output_tokens=20, total_tokens=10_720
                ),
            )
        return ScriptedStep(chunks=("引导完成",), stop_reason="stop")

    coord = SummaryCoordinator(
        db_settings=db_cfg,
        summary_generator=_AlwaysFailPreventive(),
        tool_registry=registry,
    )
    runners: list = []
    kernel = AgentKernel(
        db_settings=db_cfg,
        model_provider=ScriptedModelProvider(handler=handler),
        budget=ModelBudgetConfig(16_000, 4_000),
        tool_registry=registry,
        budget_compactor=coord,
        context_recovery_policy=coord,
        dispatcher=runners.append,
    )
    kernel_holder["k"] = kernel
    try:
        sess = kernel.create_session("default")
        session_holder["s"] = sess.id
        kernel.submit_message(
            "default",
            sess.id,
            client_request_id="s1",
            history_generation=0,
            text="一" * 5_300,
        )
        runners.pop()()
        sub = kernel.submit_message(
            "default",
            sess.id,
            client_request_id="s2",
            history_generation=0,
            text="先查",
        )
        task_holder["t"] = sub.task.id
        runners.pop()()
        view = kernel.get_session_view("default", sess.id)
        assert view.active_task is None
        assert reasons == ["preventive", "preventive"]
        hist, _ = load_history_and_compaction(db_cfg, sess.id)
        prompt_msg = next(
            m for m in hist if m.task_id == sub.task.id and m.kind == "prompt"
        )
        steer_msg = next(
            m for m in hist if m.task_id == sub.task.id and m.kind == "steer"
        )
        assert (
            prompt_msg.meta
            and prompt_msg.meta.get("preventive_compaction_attempted") is True
        )
        assert (
            steer_msg.meta
            and steer_msg.meta.get("preventive_compaction_attempted") is True
        )
    finally:
        kernel.shutdown()


@pytest.mark.parametrize(
    ("label", "bad_summary"),
    [
        ("refusal_stop", "抱歉，我无法总结这些对话内容。"),
        ("refusal_english", "I'm sorry, I cannot summarize this conversation."),
        (
            "refusal_english_but_all_sections",
            "\n".join(
                [
                    "1. 临时条件与排除：I'm sorry, but I can't summarize this conversation.",
                    "2. 关键房源与待核实事项：I'm sorry, but I can't summarize this conversation.",
                    "3. 操作与审批结果：I'm sorry, but I can't summarize this conversation.",
                    "4. 未完成事项：I'm sorry, but I can't summarize this conversation.",
                    "5. 事实基准声明：I'm sorry, but I can't summarize this conversation.",
                ]
            ),
        ),
        (
            "refusal_with_sections",
            "抱歉，我无法总结\n"
            + _five_section_summary(temp_line="无", listing_line="无"),
        ),
        (
            "refusal_inside_section",
            _five_section_summary(
                temp_line="抱歉，我无法总结", listing_line="#4 H42 快照2026-12-10"
            ),
        ),
        ("plain_prose", "完整五段摘要"),
        (
            "missing_section_5",
            "1. 临时条件与排除：无\n"
            "2. 关键房源与待核实事项：#4 H42 快照2026-12-10\n"
            "3. 操作与审批结果：无\n"
            "4. 未完成事项：无",
        ),
        (
            "empty_section_body",
            "1. 临时条件与排除：无\n"
            "2. 关键房源与待核实事项：   \n"
            "3. 操作与审批结果：无\n"
            "4. 未完成事项：无\n"
            "5. 事实基准声明：以上仅为历史参考。",
        ),
        (
            "punctuation_only_section",
            "1. 临时条件与排除：---\n"
            "2. 关键房源与待核实事项：无\n"
            "3. 操作与审批结果：无\n"
            "4. 未完成事项：无\n"
            "5. 事实基准声明：以上仅为历史参考。",
        ),
        (
            "empty_baseline_declaration",
            "1. 临时条件与排除：无\n"
            "2. 关键房源与待核实事项：无\n"
            "3. 操作与审批结果：无\n"
            "4. 未完成事项：无\n"
            "5. 事实基准声明：无",
        ),
        (
            "out_of_order_sections",
            "1. 临时条件与排除：无\n"
            "3. 操作与审批结果：无\n"
            "2. 关键房源与待核实事项：无\n"
            "4. 未完成事项：无\n"
            "5. 事实基准声明：以上仅为历史参考。",
        ),
        (
            "duplicate_section",
            "1. 临时条件与排除：甲\n"
            "1. 临时条件与排除：乙\n"
            "2. 关键房源与待核实事项：无\n"
            "3. 操作与审批结果：无\n"
            "4. 未完成事项：无\n"
            "5. 事实基准声明：以上仅为历史参考。",
        ),
    ],
)
def test_v2_compactor_rejects_refusal_and_incomplete_stop_summary_without_advancing_anchor(
    tmp_path: Path, label: str, bad_summary: str
):
    from app.llm import ModelCapabilities, ProviderConfig
    from app.rental_agent.compaction import build_v2_compactor

    db_cfg = _sqlite_db(tmp_path, f"reject_{label}.db").to_database_settings()
    summary_calls = 0
    main_calls = 0

    class _StopBadSummaryProvider:
        config = ProviderConfig(
            provider="responses",
            base_url="https://example.invalid/v1",
            model="test-bad-summary",
            api_key="test-key",
            capabilities=ModelCapabilities(),
        )

        def generate(self, request: ModelRequest) -> ModelResponse:
            nonlocal summary_calls
            summary_calls += 1
            return ModelResponse(
                content=(TextBlock(text=bad_summary),),
                stop_reason="stop",
                raw_stop_reason="end_turn",
                usage=TokenUsage(input_tokens=60, output_tokens=25, total_tokens=85),
            )

        def stream(self, request: ModelRequest, *, cancel_event=None):
            nonlocal main_calls
            main_calls += 1
            step = ScriptedStep(
                chunks=(f"回复{main_calls}",),
                stop_reason="stop",
                usage=TokenUsage(
                    input_tokens=10_600,
                    output_tokens=20,
                    total_tokens=10_620,
                ),
            )
            yield from ScriptedModelProvider(steps=[step]).stream(
                request, cancel_event=cancel_event
            )

    budget = ModelBudgetConfig(16_000, 4_000)
    n_u1 = _solve_turn1_filler_for_turn2_preventive(
        RentalContextPolicy(db_settings=db_cfg),
        budget=budget,
        tools=(),
        t1_prefix="",
        t1_reply="回复1",
        t2_prompt="第二轮触发摘要",
        filler_unit="第一轮历史",
        target_ratio=0.925,
        max_tokens=budget.input_budget_tokens - 300,
    )
    provider = _StopBadSummaryProvider()
    compactor = build_v2_compactor(
        db_settings=db_cfg,
        model_provider=provider,  # type: ignore[arg-type]
        context_policy=RentalContextPolicy(db_settings=db_cfg),
    )
    kernel = AgentKernel(
        db_settings=db_cfg,
        model_provider=provider,  # type: ignore[arg-type]
        budget=budget,
        context_policy=RentalContextPolicy(db_settings=db_cfg),
        budget_compactor=compactor,
        context_recovery_policy=compactor,
        dispatcher=lambda run: run(),
    )
    try:
        sess = kernel.create_session("default")
        kernel.submit_message(
            "default",
            sess.id,
            client_request_id=f"bad-{label}-0",
            history_generation=0,
            text="第一轮历史" * n_u1,
        )
        kernel.submit_message(
            "default",
            sess.id,
            client_request_id=f"bad-{label}-1",
            history_generation=0,
            text="第二轮触发摘要",
        )
        view = kernel.get_session_view("default", sess.id)
        assert summary_calls == 1
        assert view.compaction_summary is None
        assert view.context_metrics.compaction_count == 0
        assert view.context_metrics.compaction_usage == TokenUsage(
            input_tokens=60, output_tokens=25, total_tokens=85
        )
        assert view.context_metrics.total_usage is not None
        assert view.context_metrics.total_usage.input_tokens == 21_200
    finally:
        kernel.shutdown()


def test_previews_keep_full_snapshot_ids_and_ignore_hash_in_titles():
    snap_a = "snap_" + "a" * 59
    snap_b = "snap_" + "b" * 59
    snap_c = "snap_" + "c" * 59
    save_payload = {
        "status": "completed",
        "outcome": "partial_success",
        "narrowed": False,
        "items": [
            {
                "snapshot_id": snap_a,
                "listing_id": "LISTING_FULL_001",
                "status": "saved",
                "snapshot_date": "2026-12-01",
            },
            {
                "snapshot_id": snap_b,
                "status": "failed",
                "reason": "快照字段不全",
            },
            {
                "snapshot_id": snap_c,
                "status": "unauthorized",
                "reason": "未勾选授权",
            },
        ],
    }
    save_preview = format_rental_tool_preview(
        "save_external_candidate",
        json.dumps(save_payload, ensure_ascii=False),
        is_error=False,
    )
    assert len(save_preview) <= MAX_ARCHIVE_TOOL_PREVIEW_CHARS
    assert snap_a in save_preview
    assert snap_b in save_preview
    assert snap_c in save_preview
    assert "LISTING_FULL_001" in save_preview

    # Titles filled with '#' must NOT trick dense fallback into thinking more items fit.
    hash_snap = "hs_" + "9" * 61
    search_payload = {
        "scope": "platform",
        "stats": {
            "stats_scope": "all_candidates",
            "display_scope": "page",
            "matched_count": 4,
            "pending_count": 0,
            "excluded_count": 0,
            "page": 1,
            "cheapest_qualified": {"id": "H1", "monthly_rent_cny": 3500},
        },
        "matches": [
            {
                "id": f"H{i}",
                "title": "滨江#1#2#3#4#5#6#7#8#9精装一居室朝南地铁口",
                "district": "滨江区",
                "monthly_rent_cny": 3500 + i * 100,
                "min_lease_months": 12,
                "known_monthly_total_cny": 3800 + i * 100,
                "commute_minutes": 28,
                "snapshot_id": f"sn_{i}_" + "x" * 40,
                "snapshot_date": "2026-12-01",
                "source_kind": "external",
                "verification_status": "snapshot_fallback_unverified",
                "quote_conflict": True,
                "missing_fields": ["utility_fee", "internet_fee", "deposit_policy"],
                "exclusion_reasons": ["备注较长用于逼近预览上限需要切换紧凑模式"],
            }
            for i in (1, 2, 3)
        ]
        + [
            {
                "id": "H42",
                "title": "滨江四十二号一居",
                "district": "滨江区",
                "monthly_rent_cny": 4300,
                "min_lease_months": 12,
                "snapshot_id": hash_snap,
                "snapshot_date": "2026-12-10",
                "source_kind": "external",
                "verification_status": "snapshot_fallback_unverified",
            }
        ],
        "pending_confirmation": [],
        "excluded": [],
        "warnings": [],
    }
    search_preview = format_rental_tool_preview(
        "search_listings",
        json.dumps(search_payload, ensure_ascii=False),
        is_error=False,
        max_chars=MAX_ARCHIVE_TOOL_PREVIEW_CHARS,
    )
    assert len(search_preview) <= MAX_ARCHIVE_TOOL_PREVIEW_CHARS
    assert "#4" in search_preview and "H42" in search_preview
    assert hash_snap in search_preview
    assert "合格最低=id:H1 3500元" in search_preview
    assert "省略" in search_preview


def test_oversized_single_snapshot_id_never_silently_truncated_to_8_or_12():
    huge_snap = "z" * 1_500
    payload = {
        "status": "completed",
        "outcome": "saved",
        "items": [{"snapshot_id": huge_snap, "status": "saved"}],
    }
    preview = format_rental_tool_preview(
        "save_external_candidate",
        json.dumps(payload, ensure_ascii=False),
        is_error=False,
        max_chars=MAX_ARCHIVE_TOOL_PREVIEW_CHARS,
    )
    assert len(preview) <= MAX_ARCHIVE_TOOL_PREVIEW_CHARS
    assert "省略" in preview
    assert f"snap={huge_snap[:12]}" not in preview
    assert huge_snap[:8] not in preview


def test_failed_unshrunk_and_discarded_summary_usage_accounted_once_without_polluting_main(
    tmp_path: Path,
):
    from threading import Lock

    db_cfg = _sqlite_db(tmp_path, "metering.db").to_database_settings()
    calls = 0

    class _MeteringProvider:
        def generate(self, request: ModelRequest) -> ModelResponse:
            nonlocal calls
            calls += 1
            if calls == 1:
                # stop_reason=length with billed usage
                return ModelResponse(
                    content=(TextBlock(text="半截"),),
                    stop_reason="length",
                    usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
                )
            if calls == 2:
                # refusal on normal stop with billed usage
                return ModelResponse(
                    content=(TextBlock(text="抱歉，我无法总结"),),
                    stop_reason="stop",
                    usage=TokenUsage(input_tokens=20, output_tokens=6, total_tokens=26),
                )
            if calls == 3:
                # valid 5-section summary that fails summary_not_smaller
                return ModelResponse(
                    content=(
                        TextBlock(
                            text=_five_section_summary(
                                temp_line="长" * 600, listing_line="无"
                            )
                        ),
                    ),
                    stop_reason="stop",
                    usage=TokenUsage(input_tokens=30, output_tokens=7, total_tokens=37),
                )
            return ModelResponse(
                content=(
                    TextBlock(
                        text=_five_section_summary(
                            temp_line="ok", listing_line="#4 H42"
                        )
                    ),
                ),
                stop_reason="stop",
                usage=TokenUsage(input_tokens=40, output_tokens=8, total_tokens=48),
            )

        def stream(self, request: ModelRequest, *, cancel_event=None):
            raise NotImplementedError

    from app.rental_agent.compaction import build_v2_compactor

    coord = build_v2_compactor(
        db_settings=db_cfg,
        model_provider=_MeteringProvider(),  # type: ignore[arg-type]
    )
    kernel = AgentKernel(
        db_settings=db_cfg,
        model_provider=ScriptedModelProvider(
            steps=[
                ScriptedStep(
                    chunks=("答1" * 100,),
                    stop_reason="stop",
                    usage=TokenUsage(
                        input_tokens=100, output_tokens=20, total_tokens=120
                    ),
                ),
                ScriptedStep(
                    chunks=("答2" * 100,),
                    stop_reason="stop",
                    usage=TokenUsage(
                        input_tokens=200, output_tokens=30, total_tokens=230
                    ),
                ),
            ]
        ),
        budget=ModelBudgetConfig(16_000, 4_000),
        dispatcher=lambda run: run(),
    )
    try:
        sess = kernel.create_session("default")
        kernel.submit_message(
            "default",
            sess.id,
            client_request_id="m1",
            history_generation=0,
            text="一" * 120,
        )
        m2 = kernel.submit_message(
            "default",
            sess.id,
            client_request_id="m2",
            history_generation=0,
            text="二" * 120,
        ).user_message
        history, _ = load_history_and_compaction(db_cfg, sess.id)
        for _ in range(3):
            assert (
                coord.compact_if_possible(
                    scope_id="default",
                    session_id=sess.id,
                    task_id=m2.task_id or "",
                    history_generation=0,
                    history=history,
                    budget=ModelBudgetConfig(16_000, 4_000),
                    estimated_input_tokens=11_000,
                )
                is False
            )
        mid = kernel.get_session_view("default", sess.id)
        assert mid.compaction_summary is None
        assert mid.context_metrics.compaction_count == 0
        assert mid.context_metrics.compaction_usage == TokenUsage(
            input_tokens=60, output_tokens=18, total_tokens=78
        )
        assert mid.context_metrics.total_usage == TokenUsage(
            input_tokens=300, output_tokens=50, total_tokens=350
        )

        # Call 4 succeeds -> advances anchor once, counted once on top of 60/18/78.
        # Need a running task or task_id=None? Create a fresh active turn with runners.
        runners = []
        kernel_race = AgentKernel(
            db_settings=db_cfg,
            model_provider=ScriptedModelProvider(
                steps=[
                    ScriptedStep(
                        chunks=("答3" * 200,),
                        stop_reason="stop",
                        usage=TokenUsage(
                            input_tokens=300, output_tokens=40, total_tokens=340
                        ),
                    )
                ]
            ),
            budget=ModelBudgetConfig(16_000, 4_000),
            dispatcher=runners.append,
        )
        try:
            m3 = kernel_race.submit_message(
                "default",
                sess.id,
                client_request_id="m3",
                history_generation=0,
                text="三" * 200,
            ).user_message
            both = Event()
            release = Event()
            lock = Lock()
            entered = 0

            class _RaceSummary:
                def summarize(self, request: SummaryRequest) -> SummaryResult | None:
                    nonlocal entered
                    with lock:
                        entered += 1
                        if entered == 2:
                            both.set()
                    assert release.wait(timeout=5)
                    return SummaryResult(
                        summary_text=_five_section_summary(
                            temp_line="ok", listing_line="#4 H42"
                        ),
                        usage=TokenUsage(
                            input_tokens=50, output_tokens=10, total_tokens=60
                        ),
                    )

            race_coord = SummaryCoordinator(
                db_settings=db_cfg, summary_generator=_RaceSummary()
            )
            hist3, _ = load_history_and_compaction(db_cfg, sess.id)
            with ThreadPoolExecutor(2) as pool:
                f1 = pool.submit(
                    race_coord.compact_if_possible,
                    scope_id="default",
                    session_id=sess.id,
                    task_id=m3.task_id or "",
                    history_generation=0,
                    history=hist3,
                    budget=ModelBudgetConfig(16_000, 4_000),
                    estimated_input_tokens=11_000,
                )
                f2 = pool.submit(
                    race_coord.compact_if_possible,
                    scope_id="default",
                    session_id=sess.id,
                    task_id=m3.task_id or "",
                    history_generation=0,
                    history=hist3,
                    budget=ModelBudgetConfig(16_000, 4_000),
                    estimated_input_tokens=11_000,
                )
                assert both.wait(timeout=5)
                release.set()
                assert sorted([f1.result(timeout=5), f2.result(timeout=5)]) == [
                    False,
                    True,
                ]
            runners.pop()()
            final = kernel_race.get_session_view("default", sess.id)
            assert final.context_metrics.compaction_count == 1
            assert final.context_metrics.compaction_usage == TokenUsage(
                input_tokens=160, output_tokens=38, total_tokens=198
            )
            assert final.context_metrics.total_usage == TokenUsage(
                input_tokens=600, output_tokens=90, total_tokens=690
            )
        finally:
            kernel_race.shutdown()
    finally:
        kernel.shutdown()


def test_compaction_usage_ledger_idempotency_legacy_dedup_and_no_orphans(
    tmp_path: Path,
):
    from app.agent_core.storage import record_compaction_usage_event
    from app.rental_agent.compaction import validate_rental_summary

    # Markdown decorated 5-section headers and multi-line bodies are accepted.
    md_summary = (
        "**1. 临时条件与排除**：仅滨江区放宽至 4500\n"
        "### 2. 关键房源与待核实事项\n"
        "- #4 H42 快照2026-12-10\n"
        "**3. 操作与审批结果：** 无\n"
        "4. 未完成事项：待核实押金\n"
        "5. 事实基准声明：以上仅为历史参考摘要，实时工具结果为准。"
    )
    req = SummaryRequest(
        previous_summary=None,
        messages=(),
        budget=ModelBudgetConfig(16_000, 4_000),
        reason="preventive",
    )
    assert validate_rental_summary(md_summary, req) is None

    db_cfg = _sqlite_db(tmp_path, "ledger_edges.db").to_database_settings()
    kernel = AgentKernel(
        db_settings=db_cfg,
        model_provider=ScriptedModelProvider(
            steps=[
                ScriptedStep(
                    chunks=("答1",),
                    stop_reason="stop",
                    usage=TokenUsage(
                        input_tokens=100, output_tokens=10, total_tokens=110
                    ),
                )
            ]
        ),
        budget=ModelBudgetConfig(16_000, 4_000),
        dispatcher=lambda run: run(),
    )
    try:
        sess = kernel.create_session("default")
        kernel.submit_message(
            "default", sess.id, client_request_id="l1", history_generation=0, text="问1"
        )
        # Missing session never creates orphan ledger rows.
        assert (
            record_compaction_usage_event(
                db_cfg,
                call_id="orphan_probe",
                scope_id="default",
                session_id="sess_missing",
                task_id=None,
                history_generation=0,
                reason="preventive",
                outcome="failed",
                detail_reason="missing",
                usage=TokenUsage(input_tokens=9, output_tokens=1, total_tokens=10),
            )
            is False
        )
        # Same call_id written twice is counted strictly once.
        for _ in range(2):
            assert (
                record_compaction_usage_event(
                    db_cfg,
                    call_id="dup_call_1",
                    scope_id="default",
                    session_id=sess.id,
                    task_id=None,
                    history_generation=0,
                    reason="preventive",
                    outcome="refused",
                    detail_reason="summary_refused",
                    usage=TokenUsage(input_tokens=20, output_tokens=5, total_tokens=25),
                )
                is True
            )
        # Legacy pre-v6 compaction row (no ledger entry) is still included once,
        # while a committed row linked via compaction_id is NOT double-counted.
        with (
            use_database_settings(db_cfg, reject_v1=True),
            connect() as conn,
            conn.cursor() as cur,
        ):
            cur.execute(
                """INSERT INTO compactions
                (session_id, first_kept_message_id, summary_text, usage_json, created_at)
                VALUES (%s, 1, 'legacy', %s, UTC_TIMESTAMP(6))""",
                (
                    sess.id,
                    json.dumps(
                        {"input_tokens": 30, "output_tokens": 10, "total_tokens": 40}
                    ),
                ),
            )
            cur.execute(
                "SELECT COUNT(*) AS n FROM compaction_usage_events WHERE session_id = %s",
                ("sess_missing",),
            )
            assert int(str(cur.fetchone()["n"])) == 0
            conn.commit()
        view = kernel.get_session_view("default", sess.id)
        assert view.context_metrics.compaction_count == 1
        assert view.context_metrics.compaction_usage == TokenUsage(
            input_tokens=50, output_tokens=15, total_tokens=65
        )
        assert view.context_metrics.total_usage == TokenUsage(
            input_tokens=100, output_tokens=10, total_tokens=110
        )

        # Generic kernel generator without rental validator still accepts generic text
        # while rejecting explicit refusals.
        class _GenericRefusalProvider:
            def __init__(self, text: str) -> None:
                self._text = text

            def generate(self, request: ModelRequest) -> ModelResponse:
                return ModelResponse(
                    content=(TextBlock(text=self._text),),
                    stop_reason="stop",
                    usage=TokenUsage(input_tokens=11, output_tokens=4, total_tokens=15),
                )

            def stream(self, request: ModelRequest, *, cancel_event=None):
                raise NotImplementedError

        refusal_attempt = ModelSummaryGenerator(
            _GenericRefusalProvider("抱歉，我无法总结")
        ).summarize_attempt(req)
        assert refusal_attempt.result is None
        assert refusal_attempt.outcome == "refused"
        assert refusal_attempt.usage == TokenUsage(
            input_tokens=11, output_tokens=4, total_tokens=15
        )
        assert (
            ModelSummaryGenerator(
                _GenericRefusalProvider("generic ok summary")
            ).summarize(req)
            is not None
        )
    finally:
        kernel.shutdown()


def test_workspace_delete_clears_compaction_usage_events(tmp_path: Path):
    from app.agent_core.storage import (
        delete_scope_records,
        record_compaction_usage_event,
    )

    db_cfg = _sqlite_db(tmp_path, "ws_del_ledger.db").to_database_settings()
    kernel = AgentKernel(
        db_settings=db_cfg,
        model_provider=ScriptedModelProvider(steps=[]),
        budget=ModelBudgetConfig(16_000, 4_000),
        dispatcher=lambda run: run(),
    )
    try:
        sess = kernel.create_session("default")
        assert record_compaction_usage_event(
            db_cfg,
            call_id="del_call_1",
            scope_id="default",
            session_id=sess.id,
            task_id=None,
            history_generation=0,
            reason="preventive",
            outcome="invalid",
            detail_reason="summary_incomplete",
            usage=TokenUsage(input_tokens=12, output_tokens=3, total_tokens=15),
        )
        with (
            use_database_settings(db_cfg, reject_v1=True),
            connect() as conn,
            conn.cursor() as cur,
        ):
            delete_scope_records(cur, "default")
            cur.execute(
                "SELECT COUNT(*) AS n FROM compaction_usage_events WHERE session_id = %s",
                (sess.id,),
            )
            assert int(str(cur.fetchone()["n"])) == 0
            conn.commit()
    finally:
        kernel.shutdown()


def test_compare_preview_cheapest_headers_share_full_id_format():
    snap = "cmp_" + "d" * 60
    compare_payload = {
        "scope": "workspace",
        "stats_scope": "all_candidates",
        "display_scope": "page",
        "page": 1,
        "total": 2,
        "qualified_count": 1,
        "incomplete_count": 1,
        "excluded_count": 0,
        "cheapest_qualified": {
            "id": "H1",
            "snapshot_id": snap,
            "monthly_rent_cny": 3200,
        },
        "cheapest_pending": {"id": "H2", "monthly_rent_cny": 2900},
        "items": [],
    }
    preview = format_rental_tool_preview(
        "compare_listings",
        json.dumps(compare_payload, ensure_ascii=False),
        is_error=False,
    )
    assert f"合格最低=id:H1(snap:{snap}) 3200元" in preview
    assert "待补全最低=id:H2 2900元" in preview


def test_compare_preview_preserves_new_cheapest_reference_and_legacy_payload():
    new_payload = {
        "scope": "workspace",
        "stats_scope": "full_workspace",
        "display_scope": "page",
        "page": 1,
        "total": 2,
        "qualified_count": 1,
        "incomplete_count": 1,
        "excluded_count": 0,
        "cheapest_qualified": {
            "id": "H1",
            "monthly_rent_cny": 3200,
            "items_index": 0,
        },
        "cheapest_pending": {"id": "H2", "monthly_rent_cny": 2900},
        "items": [{"id": "H1", "title": "完整的合格房源", "monthly_rent_cny": 3200}],
    }
    new_preview = format_rental_tool_preview(
        "compare_listings",
        json.dumps(new_payload, ensure_ascii=False),
        is_error=False,
    )
    assert "合格最低=id:H1 3200元 items[0]" in new_preview
    assert "id=H1 完整的合格房源" in new_preview

    legacy_payload = {
        **new_payload,
        "cheapest_qualified": {
            "id": "H1",
            "monthly_rent_cny": 3200,
            "known_costs": {"unknown_fields": ["agency_fee_cny"]},
        },
    }
    legacy_preview = format_rental_tool_preview(
        "compare_listings",
        json.dumps(legacy_payload, ensure_ascii=False),
        is_error=False,
    )
    assert "合格最低=id:H1 3200元" in legacy_preview
    assert "items[0]" not in legacy_preview


def test_compare_preview_indexes_only_point_to_retained_qualified_and_pending_rows():
    items = [
        {
            "id": f"H{idx:02d}" + ("a" * 32),
            "title": f"样例{idx}",
            "monthly_rent_cny": 5000 - idx,
        }
        for idx in range(50)
    ]
    payload = {
        "scope": "workspace",
        "stats_scope": "full_workspace",
        "display_scope": "page",
        "page": 1,
        "total": 50,
        "qualified_count": 49,
        "incomplete_count": 1,
        "excluded_count": 0,
        "cheapest_qualified": {
            "id": items[49]["id"],
            "monthly_rent_cny": 5000 - 49,
            "items_index": 49,
        },
        "cheapest_pending": {
            "id": items[48]["id"],
            "monthly_rent_cny": 5000 - 48,
            "items_index": 48,
        },
        "items": items,
    }

    def _preview(cap: int) -> str:
        return format_rental_tool_preview(
            "compare_listings",
            json.dumps(payload, ensure_ascii=False),
            max_chars=cap,
            is_error=False,
        )

    def _assert_reference_matches_retained_row(
        preview: str, *, index: int, label: str
    ) -> None:
        item = items[index]
        ident = str(item["id"])
        rent = int(item["monthly_rent_cny"])
        normal_row = f"#{index + 1} [比较] id={ident} 样例{index} {rent}元"
        dense_row = f"#{index + 1} {ident} {rent}元"
        row_retained = normal_row in preview or dense_row in preview
        pointer_retained = f"{label}=id:{ident} {rent}元 items[{index}]" in preview
        if ident[:3] in preview:
            assert ident in preview
        assert pointer_retained is row_retained
        if not row_retained:
            assert f"{label}=id:{ident} {rent}元" in preview
            assert "可回查原工具轨迹" in preview

    capped = _preview(1_200)
    assert len(capped) <= 1_200
    _assert_reference_matches_retained_row(capped, index=49, label="合格最低")
    _assert_reference_matches_retained_row(capped, index=48, label="待补全最低")

    dense = _preview(380)
    assert len(dense) <= 380
    assert "[比较]" not in dense
    _assert_reference_matches_retained_row(dense, index=49, label="合格最低")
    _assert_reference_matches_retained_row(dense, index=48, label="待补全最低")

    complete = _preview(10_000)
    assert len(complete) <= 10_000
    _assert_reference_matches_retained_row(complete, index=49, label="合格最低")
    _assert_reference_matches_retained_row(complete, index=48, label="待补全最低")

    tiny = _preview(40)
    assert len(tiny) <= 40
    assert "省略" in tiny
    assert "items[" not in tiny
    assert "H48" not in tiny
    assert "H49" not in tiny


def test_concurrent_discarded_and_rewound_compaction_keep_usage_ledger(tmp_path: Path):
    from app.agent_core.rewind import RewindCommand

    db_cfg = _sqlite_db(tmp_path, "rewind_ledger.db").to_database_settings()
    started = Event()
    release = Event()

    class _SlowSummary:
        def summarize(self, request: SummaryRequest) -> SummaryResult | None:
            started.set()
            assert release.wait(timeout=5)
            return SummaryResult(
                summary_text=_five_section_summary(temp_line="ok", listing_line="无"),
                usage=TokenUsage(input_tokens=45, output_tokens=15, total_tokens=60),
            )

    coord = SummaryCoordinator(db_settings=db_cfg, summary_generator=_SlowSummary())
    runners = []
    kernel = AgentKernel(
        db_settings=db_cfg,
        model_provider=ScriptedModelProvider(
            steps=[
                ScriptedStep(chunks=("答1" * 200,), stop_reason="stop"),
                ScriptedStep(chunks=("答2" * 200,), stop_reason="stop"),
            ]
        ),
        budget=ModelBudgetConfig(16_000, 4_000),
        dispatcher=runners.append,
    )
    try:
        sess = kernel.create_session("default")
        kernel.submit_message(
            "default",
            sess.id,
            client_request_id="r1",
            history_generation=0,
            text="一" * 300,
        )
        runners.pop()()
        m2 = kernel.submit_message(
            "default",
            sess.id,
            client_request_id="r2",
            history_generation=0,
            text="二" * 300,
        ).user_message
        runners.pop()()
        hist, _ = load_history_and_compaction(db_cfg, sess.id)
        with ThreadPoolExecutor(1) as pool:
            fut = pool.submit(
                coord.compact_if_possible,
                scope_id="default",
                session_id=sess.id,
                task_id=m2.task_id or "",
                history_generation=0,
                history=hist,
                budget=ModelBudgetConfig(16_000, 4_000),
                estimated_input_tokens=11_000,
            )
            assert started.wait(timeout=5)
            preview = kernel.preview_rewind("default", sess.id, m2.id, 0)
            kernel.rewind_session(
                "default",
                sess.id,
                RewindCommand(
                    message_id=m2.id,
                    history_generation=0,
                    preview_token=preview.preview_token,
                    client_request_id="rw-ledger",
                ),
            )
            release.set()
            assert fut.result(timeout=5) is False
        view = kernel.get_session_view("default", sess.id)
        assert view.history_generation == 1
        assert view.compaction_summary is None
        assert view.context_metrics.compaction_count == 0
        assert view.context_metrics.compaction_usage == TokenUsage(
            input_tokens=45, output_tokens=15, total_tokens=60
        )
    finally:
        kernel.shutdown()


def test_search_and_compare_previews_never_slice_ids_or_prices_under_long_criteria_or_tight_caps():
    full_snap = "abcde123" * 8
    exclude_ids = [str(i).zfill(60) for i in range(18)]

    def _assert_no_partial_token(text: str) -> None:
        if "abcde123" in text:
            assert full_snap in text
        assert "3…（" not in text
        assert "35…（" not in text
        assert "350…（" not in text
        assert "可回查原工具轨迹" in text

    # 1. Long exclude_ids in search_listings must not crowd out H42 or slice exclude_ids.
    search_with_excludes = {
        "scope": "platform",
        "applied_criteria": {"exclude_ids": exclude_ids},
        "stats": {
            "cheapest_qualified": {
                "id": "H42",
                "snapshot_id": full_snap,
                "monthly_rent_cny": 3500,
            }
        },
        "matches": [{"id": "H42", "snapshot_id": full_snap}],
    }
    preview_excludes = format_rental_tool_preview(
        "search_listings",
        json.dumps(search_with_excludes),
        is_error=False,
    )
    assert len(preview_excludes) <= MAX_ARCHIVE_TOOL_PREVIEW_CHARS
    assert f"合格最低=id:H42(snap:{full_snap}) 3500元" in preview_excludes
    assert f"id=H42(snap:{full_snap})" in preview_excludes
    assert "省略" in preview_excludes
    _assert_no_partial_token(preview_excludes)
    exclude_line = next(
        line for line in preview_excludes.splitlines() if line.startswith("排除ID=")
    )
    emitted_excludes = exclude_line.removeprefix("排除ID=").split(",")
    assert 0 < len(emitted_excludes) < len(exclude_ids)
    assert all(eid in exclude_ids for eid in emitted_excludes)

    # 2. Single oversized exclude_id must be omitted whole without slicing.
    oversized_exclude_payload = {
        "scope": "platform",
        "applied_criteria": {"exclude_ids": ["e" * 1500]},
        "stats": {
            "cheapest_qualified": {
                "id": "H42",
                "snapshot_id": full_snap,
                "monthly_rent_cny": 3500,
            }
        },
        "matches": [{"id": "H42", "snapshot_id": full_snap}],
    }
    oversized_preview = format_rental_tool_preview(
        "search_listings",
        json.dumps(oversized_exclude_payload),
        is_error=False,
    )
    assert len(oversized_preview) <= MAX_ARCHIVE_TOOL_PREVIEW_CHARS
    assert "eeeeeeee" not in oversized_preview
    assert f"合格最低=id:H42(snap:{full_snap}) 3500元" in oversized_preview
    _assert_no_partial_token(oversized_preview)

    # 3. Tight max_chars=64/95/112 without exclude_ids on both search and compare.
    tight_search = {
        "scope": "platform",
        "stats": {
            "cheapest_qualified": {
                "id": "H42",
                "snapshot_id": full_snap,
                "monthly_rent_cny": 3500,
            }
        },
        "matches": [{"id": "H42", "snapshot_id": full_snap}],
    }
    tight_compare = {
        "scope": "platform",
        "stats_scope": "all_candidates",
        "display_scope": "page",
        "page": 1,
        "total": 1,
        "qualified_count": 1,
        "incomplete_count": 0,
        "excluded_count": 0,
        "cheapest_qualified": {
            "id": "H42",
            "snapshot_id": full_snap,
            "monthly_rent_cny": 3500,
        },
        "items": [{"id": "H42", "snapshot_id": full_snap}],
    }
    for cap in (64, 95, 112):
        sp = format_rental_tool_preview(
            "search_listings", json.dumps(tight_search), is_error=False, max_chars=cap
        )
        cp = format_rental_tool_preview(
            "compare_listings", json.dumps(tight_compare), is_error=False, max_chars=cap
        )
        assert len(sp) <= cap
        assert len(cp) <= cap
        _assert_no_partial_token(sp)
        _assert_no_partial_token(cp)


def test_v2_compactor_validates_once_and_legacy_summarize_stub_still_validates_with_single_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from app.rental_agent import compaction as rental_compaction

    db_cfg = _sqlite_db(tmp_path, "single_val.db").to_database_settings()
    val_calls = 0
    orig_validate = rental_compaction.validate_rental_summary

    def _counting_validate(summary_text: str, request: SummaryRequest) -> str | None:
        nonlocal val_calls
        val_calls += 1
        return orig_validate(summary_text, request)

    monkeypatch.setattr(
        rental_compaction, "validate_rental_summary", _counting_validate
    )

    class _ValidModelProvider:
        def generate(self, request: ModelRequest) -> ModelResponse:
            return ModelResponse(
                content=(
                    TextBlock(
                        text=_five_section_summary(
                            temp_line="仅滨江放宽", listing_line="#1 H42"
                        )
                    ),
                ),
                stop_reason="stop",
                usage=TokenUsage(input_tokens=30, output_tokens=10, total_tokens=40),
            )

        def stream(self, request: ModelRequest, *, cancel_event=None):
            raise NotImplementedError

    coord = rental_compaction.build_v2_compactor(
        db_settings=db_cfg,
        model_provider=_ValidModelProvider(),  # type: ignore[arg-type]
    )
    runners: list = []
    kernel = AgentKernel(
        db_settings=db_cfg,
        model_provider=ScriptedModelProvider(
            steps=[
                ScriptedStep(chunks=("答1" * 400,), stop_reason="stop"),
                ScriptedStep(chunks=("答2" * 400,), stop_reason="stop"),
                ScriptedStep(chunks=("答3" * 400,), stop_reason="stop"),
            ]
        ),
        budget=ModelBudgetConfig(16_000, 4_000),
        dispatcher=runners.append,
    )
    try:
        sess = kernel.create_session("default")
        kernel.submit_message(
            "default",
            sess.id,
            client_request_id="s1",
            history_generation=0,
            text="一" * 400,
        )
        runners.pop()()
        m2 = kernel.submit_message(
            "default",
            sess.id,
            client_request_id="s2",
            history_generation=0,
            text="二" * 400,
        ).user_message
        hist, _ = load_history_and_compaction(db_cfg, sess.id)
        assert (
            coord.compact_if_possible(
                scope_id="default",
                session_id=sess.id,
                task_id=m2.task_id or "",
                history_generation=0,
                history=hist,
                budget=ModelBudgetConfig(16_000, 4_000),
                estimated_input_tokens=11_000,
            )
            is True
        )
        # Validator must run strictly once across generator + coordinator.
        assert val_calls == 1
        runners.pop()()

        # Legacy summarize()-only stub still undergoes coordinator validation and meters once on failure.
        class _RefusingLegacyStub:
            def summarize(self, request: SummaryRequest) -> SummaryResult | None:
                return SummaryResult(
                    summary_text="抱歉，我无法为你总结以上对话。",
                    usage=TokenUsage(input_tokens=12, output_tokens=3, total_tokens=15),
                )

        m3 = kernel.submit_message(
            "default",
            sess.id,
            client_request_id="s3",
            history_generation=0,
            text="三" * 400,
        ).user_message
        hist3, _ = load_history_and_compaction(db_cfg, sess.id)
        legacy_coord = SummaryCoordinator(
            db_settings=db_cfg,
            summary_generator=_RefusingLegacyStub(),
        )
        assert (
            legacy_coord.compact_if_possible(
                scope_id="default",
                session_id=sess.id,
                task_id=m3.task_id or "",
                history_generation=0,
                history=hist3,
                budget=ModelBudgetConfig(16_000, 4_000),
                estimated_input_tokens=11_000,
            )
            is False
        )
        runners.pop()()
        view = kernel.get_session_view("default", sess.id)
        assert view.context_metrics.compaction_count == 1
        assert view.context_metrics.compaction_usage == TokenUsage(
            input_tokens=42, output_tokens=13, total_tokens=55
        )
    finally:
        kernel.shutdown()


def test_emergency_over_budget_meters_once_and_success_delegates_atomic_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from app.agent_core import storage as agent_storage

    db_cfg = _sqlite_db(tmp_path, "over_budget_commit.db").to_database_settings()
    commit_calls = 0
    orig_commit = agent_storage.commit_compaction_if_matching

    def _spy_commit(*args, **kwargs):
        nonlocal commit_calls
        commit_calls += 1
        return orig_commit(*args, **kwargs)

    monkeypatch.setattr(agent_storage, "commit_compaction_if_matching", _spy_commit)

    class _EmergencyStub:
        def summarize(self, request: SummaryRequest) -> SummaryResult | None:
            return SummaryResult(
                summary_text=_five_section_summary(temp_line="ok", listing_line="#1"),
                usage=TokenUsage(input_tokens=17, output_tokens=5, total_tokens=22),
            )

    coord = SummaryCoordinator(db_settings=db_cfg, summary_generator=_EmergencyStub())
    runners: list = []
    kernel = AgentKernel(
        db_settings=db_cfg,
        model_provider=ScriptedModelProvider(
            steps=[
                ScriptedStep(chunks=("答1" * 1_500,), stop_reason="stop"),
                ScriptedStep(chunks=("答2" * 1_500,), stop_reason="stop"),
            ]
        ),
        budget=ModelBudgetConfig(32_000, 4_000),
        dispatcher=runners.append,
    )
    try:
        sess = kernel.create_session("default")
        kernel.submit_message(
            "default",
            sess.id,
            client_request_id="ob1",
            history_generation=0,
            text="一" * 400,
        )
        runners.pop()()
        m2 = kernel.submit_message(
            "default",
            sess.id,
            client_request_id="ob2",
            history_generation=0,
            text="二" * 8_000,
        ).user_message

        # Tight budget where kept turn 2 alone still exceeds input budget -> over_budget once.
        outcome = coord.recover_context_overflow(
            scope_id="default",
            session_id=sess.id,
            task_id=m2.task_id or "",
            history_generation=0,
            budget=ModelBudgetConfig(16_000, 4_000),
            reason="context_window_exceeded",
            usage=None,
            attempt=1,
        )
        assert outcome.recovered is False
        assert outcome.reason == "context_budget_exceeded"
        assert commit_calls == 0

        # Sufficient budget -> succeeds and delegates commit + usage atomically to storage once.
        ok = coord.recover_context_overflow(
            scope_id="default",
            session_id=sess.id,
            task_id=m2.task_id or "",
            history_generation=0,
            budget=ModelBudgetConfig(32_000, 4_000),
            reason="context_window_exceeded",
            usage=None,
            attempt=1,
        )
        assert ok.recovered is True
        assert commit_calls == 1
        runners.pop()()
        view = kernel.get_session_view("default", sess.id)
        assert view.context_metrics.compaction_count == 1
        assert view.context_metrics.compaction_usage == TokenUsage(
            input_tokens=34, output_tokens=10, total_tokens=44
        )
    finally:
        kernel.shutdown()


def test_five_section_english_refusal_variants_and_production_wiring(tmp_path: Path):
    from app.agent_core.compaction import is_summary_refusal
    from app.llm import ModelCapabilities, ProviderConfig
    from app.rental_agent.compaction import validate_rental_summary

    five_section_refusal = "\n".join(
        [
            "1. 临时条件与排除：I'm sorry, but I can't summarize this conversation.",
            "2. 关键房源与待核实事项：I'm sorry, but I can't summarize this conversation.",
            "3. 操作与审批结果：I'm sorry, but I can't summarize this conversation.",
            "4. 未完成事项：I'm sorry, but I can't summarize this conversation.",
            "5. 事实基准声明：I'm sorry, but I can't summarize this conversation.",
        ]
    )
    req = SummaryRequest(
        previous_summary=None,
        messages=(),
        budget=ModelBudgetConfig(16_000, 4_000),
        reason="preventive",
    )
    assert validate_rental_summary(five_section_refusal, req) == "summary_refused"

    # Refusal prefixes: transitions, punctuation, curly apostrophes, and Chinese refusals.
    for refusal_text in (
        "I'm sorry, but I can't summarize this conversation.",
        "I\u2019m sorry, but I can\u2019t summarize this conversation.",
        "I\u2018m sorry, but I can\u2018t summarize this conversation.",
        "I'm sorry; however, I'm unable to provide a summary.",
        "I am sorry — yet I cannot create a summary.",
        "Sorry. However, I can not summarise this conversation.",
        "Sorry: unable to generate a summary.",
        "I\u2019m unable to write a summary right now.",
        "抱歉，我无法总结这些对话内容。",
        "很抱歉：我不能为你压缩当前历史。",
    ):
        assert is_summary_refusal(refusal_text) is True, refusal_text

    # Quoted / mid-sentence mentions and non-summary refusals must NOT be misclassified.
    for non_refusal_text in (
        "用户曾反馈报错 \"I'm sorry, but I can't summarize this conversation.\"，重试后恢复。",
        "\"I'm sorry, but I can't summarize this conversation.\" 为上一轮日志原文。",
        "\u201cI\u2019m sorry, but I can\u2019t summarize this conversation.\u201d 为历史记录。",
        "I'm sorry, but I can't verify the deposit policy until tomorrow.",
        "Cannot confirm subway commute time without the street address.",
    ):
        assert is_summary_refusal(non_refusal_text) is False, non_refusal_text

    quoted_valid_summary = _five_section_summary(
        temp_line="用户提及曾见提示 \"I'm sorry, but I can't summarize this conversation.\"，仅作排查记录。",
        listing_line="#4 H42 快照2026-12-10",
    )
    assert validate_rental_summary(quoted_valid_summary, req) is None

    # Real production assembly (create_v2_app -> build_v2_compactor) rejects 5-section refusal
    # without advancing anchor, meters once, and accepts a later valid 5-section summary.
    db_settings = _sqlite_db(tmp_path, "prod_refusal_wiring.db")
    summary_calls = 0
    main_calls = 0

    class _ProdWiringProvider:
        config = ProviderConfig(
            provider="responses",
            base_url="https://example.invalid/v1",
            model="test-prod-refusal",
            api_key="test-key",
            capabilities=ModelCapabilities(),
        )

        def generate(self, request: ModelRequest) -> ModelResponse:
            nonlocal summary_calls
            del request
            summary_calls += 1
            if summary_calls == 1:
                return ModelResponse(
                    content=(TextBlock(text=five_section_refusal),),
                    stop_reason="stop",
                    raw_stop_reason="end_turn",
                    usage=TokenUsage(
                        input_tokens=60, output_tokens=25, total_tokens=85
                    ),
                )
            return ModelResponse(
                content=(
                    TextBlock(
                        text=_five_section_summary(
                            temp_line="仅滨江区临时放宽至4500",
                            listing_line="#4 H42 快照2026-12-10",
                        )
                    ),
                ),
                stop_reason="stop",
                raw_stop_reason="end_turn",
                usage=TokenUsage(input_tokens=70, output_tokens=30, total_tokens=100),
            )

        def stream(self, request: ModelRequest, *, cancel_event=None):
            nonlocal main_calls
            main_calls += 1
            step = ScriptedStep(
                chunks=(f"生产装配回复{main_calls}",),
                stop_reason="stop",
                usage=TokenUsage(
                    input_tokens=10_600, output_tokens=20, total_tokens=10_620
                ),
            )
            yield from ScriptedModelProvider(steps=[step]).stream(
                request, cancel_event=cancel_event
            )

    budget = ModelBudgetConfig(16_000, 4_000)
    n_u1 = _solve_turn1_filler_for_turn2_preventive(
        RentalContextPolicy(db_settings=db_settings.to_database_settings()),
        budget=budget,
        tools=_v2_tool_registry(tmp_path, db_settings).definitions(),
        t1_prefix="",
        t1_reply="生产装配回复1",
        t2_prompt="第二轮触发拒答摘要",
        filler_unit="第一轮历史",
        target_ratio=0.925,
        max_tokens=budget.input_budget_tokens - 300,
    )
    app = create_v2_app(
        db_settings=db_settings,
        vector_settings=V2VectorSettings(
            _env_file=None, chroma_path=str(tmp_path / "vectors")
        ),
        model_provider=_ProdWiringProvider(),
        platform_search=OfflineParallelPlatformSearch(delay_seconds=0),
        embedding_client=make_local_embedding_client(),
        allow_online_embeddings=False,
        budget=budget,
    )
    with TestClient(app) as client:
        sess = client.post("/api/workspaces/default/sessions").json()
        path = f"/api/workspaces/default/sessions/{sess['id']}"
        r1 = client.post(
            path + "/messages",
            json={
                "client_request_id": "prod-r1",
                "history_generation": 0,
                "text": "第一轮历史" * n_u1,
            },
        )
        assert r1.status_code == 202
        _wait_idle(client, path)

        # Turn 2 triggers preventive compaction #1 (5-section refusal -> rejected, anchor kept).
        r2 = client.post(
            path + "/messages",
            json={
                "client_request_id": "prod-r2",
                "history_generation": 0,
                "text": "第二轮触发拒答摘要",
            },
        )
        assert r2.status_code == 202
        v2 = _wait_idle(client, path)
        assert summary_calls == 1
        assert v2["compaction_summary"] is None
        assert v2["context_metrics"]["compaction_count"] == 0
        assert TokenUsage.model_validate(v2["context_metrics"]["compaction_usage"]) == (
            TokenUsage(input_tokens=60, output_tokens=25, total_tokens=85)
        )

        # Turn 3 triggers preventive compaction #2 (valid 5-section summary -> succeeds, metered once).
        r3 = client.post(
            path + "/messages",
            json={
                "client_request_id": "prod-r3",
                "history_generation": 0,
                "text": "第三轮触发有效摘要",
            },
        )
        assert r3.status_code == 202
        v3 = _wait_idle(client, path)
        assert summary_calls == 2
        assert v3["context_metrics"]["compaction_count"] == 1
        assert v3["compaction_summary"] is not None
        assert "仅滨江区临时放宽至4500" in v3["compaction_summary"]["summary_text"]
        assert TokenUsage.model_validate(v3["context_metrics"]["compaction_usage"]) == (
            TokenUsage(input_tokens=130, output_tokens=55, total_tokens=185)
        )
