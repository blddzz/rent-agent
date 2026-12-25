"""Diagnostics and regression tests for V2 planning context, write receipts, and resume state."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path
from threading import Event
from time import monotonic, sleep
from typing import Any, cast

import pytest
from pydantic import HttpUrl, ValidationError

from app.agent_core import (
    AgentKernel,
    SessionView,
    ToolExecutionContext,
    ToolRegistry,
)
from app.agent_core.budget import _text_tokens, estimate_message_tokens
from app.db import DatabaseSettings, connect, use_database_settings
from app.integrations.listing_sources import (
    ExternalSearchQuery,
    ExternalSearchResult,
    ExternalSearchStarted,
    ExternalSourceResult,
    SourceStatus,
)
from app.llm import (
    ModelCapabilities,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ResponseCompletedEvent,
    TextBlock,
    TextDeltaEvent,
    TokenUsage,
    ToolCallBlock,
    ToolCallEvent,
    ToolResultBlock,
)
from app.llm.openai_responses import build_body
from app.rental import listings, memories, viewings, workspaces
from app.rental.candidate_facts import CandidateFactsService, VerificationFact
from app.rental.commute import Commute, MapListingInput, MapResolveResult, Place
from app.rental_agent.approval_setup import (
    RENTAL_APPROVAL_REQUIRED_MESSAGE,
    build_write_policy,
    register_listing_write_tools,
    register_preference_tools,
)
from app.rental_agent.candidate_setup import create_candidate_service
from app.rental_agent.candidate_tools import (
    CompareListingsArgs,
    register_candidate_compare_tool,
)
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.context import RentalContextPolicy
from app.rental_agent.db_init import initialize_v2_database
from app.rental_agent.knowledge import (
    V2KnowledgeService,
    register_rental_knowledge_tool,
)
from app.rental_agent.preference_writes import (
    RECORD,
    UPDATE,
    apply_approved_write,
    prepare_write,
)
from app.rental_agent.search import (
    PlatformSearchPort,
    SearchListingsArgs,
    register_search_tools,
)
from app.rental_agent.vectors import V2VectorSettings
from app.rental_agent.viewing_writes import register_viewing_tools
from tests.support.v2_test_app import make_local_embedding_client


class _CapturingScriptedProvider:
    """Local capturing provider recording exact ModelRequest projections per step."""

    def __init__(self, responses: list[ModelResponse]) -> None:
        self._responses = list(responses)
        self.requests: list[ModelRequest] = []

    def generate(self, request: ModelRequest) -> ModelResponse:
        response: ModelResponse | None = None
        for event in self.stream(request):
            if isinstance(event, ResponseCompletedEvent):
                response = event.response
        if response is None:
            raise AssertionError("Stream ended without ResponseCompletedEvent")
        return response

    def stream(
        self, request: ModelRequest, *, cancel_event: Event | None = None
    ) -> Iterator[TextDeltaEvent | ToolCallEvent | ResponseCompletedEvent]:
        del cancel_event
        self.requests.append(request)
        if not self._responses:
            raise AssertionError("Unexpected extra model call")
        resp = self._responses.pop(0)
        for block in resp.content:
            if isinstance(block, TextBlock) and block.text:
                yield TextDeltaEvent(text=block.text)
            elif isinstance(block, ToolCallBlock):
                yield ToolCallEvent(call=block)
        yield ResponseCompletedEvent(response=resp)


class _FakeSuzhouPlatform:
    def iter_search(
        self, query: ExternalSearchQuery
    ) -> Iterator[ExternalSearchStarted | ExternalSourceResult | ExternalSearchResult]:
        now = datetime(2026, 12, 16, 6, 0, tzinfo=UTC)
        listing = listings.Listing(
            id="sz_dushuhu_01",
            title="独墅湖邻里舍",
            city="苏州",
            district="工业园区",
            monthly_rent_cny=4800,
            min_lease_months=12,
            address="工业园区星湖街88号",
            source_kind="external",
            source_name="贝壳",
            snapshot_date=date(2026, 12, 16),
            external_source=listings.ExternalSource(
                provider="beike",
                reference="sz_dushuhu_01",
                url=HttpUrl("https://example.invalid/suzhou/1"),
                queried_at=now,
                rent_from_cny=4800,
                rent_to_cny=4800,
            ),
        )
        matched = [listing] if listing.city == query.city else []
        status = SourceStatus(
            provider="beike",
            label="贝壳",
            status="ok",
            count=len(matched),
            cache_status="live",
        )
        yield ExternalSearchStarted(
            city=query.city, providers=["beike"], keyword=query.keyword
        )
        yield ExternalSourceResult(
            provider="beike",
            status=status,
            matches=matched,
            pending_confirmation=[],
            partial=False,
        )
        yield ExternalSearchResult(
            matches=matched,
            pending_confirmation=[],
            partial=False,
            cache_status="live",
            source_statuses=[status],
            empty_reason=None if matched else "over_budget",
        )


def _usage() -> TokenUsage:
    return TokenUsage(input_tokens=40, output_tokens=20, total_tokens=60)


def _wait_settled(
    kernel: AgentKernel,
    scope_id: str,
    session_id: str,
    prev_card_id: str | None = None,
) -> SessionView:
    deadline = monotonic() + 10.0
    while monotonic() < deadline:
        view = kernel.get_session_view(scope_id, session_id)
        card = view.pending_approval
        if (card is not None and card.id != prev_card_id) or view.active_task is None:
            return view
        sleep(0.01)
    raise TimeoutError("Kernel session did not settle")


def _decide(
    kernel: AgentKernel,
    scope_id: str,
    session_id: str,
    view: SessionView,
    *,
    client_request_id: str,
    decision: str,
) -> SessionView:
    card = view.pending_approval
    assert card is not None and card.trigger_message_id is not None
    kernel.decide_approval(
        scope_id,
        session_id,
        task_id=card.task_id,
        batch_message_id=card.trigger_message_id,
        history_generation=view.history_generation,
        client_request_id=client_request_id,
        approval_id=card.id,
        decision=decision,
    )
    return _wait_settled(kernel, scope_id, session_id, prev_card_id=card.id)


class _OfflineSuzhouMapProvider:
    """Deterministic offline MapProvider returning single-leg transit estimates."""

    def __init__(self, durations_by_address: dict[str, int]) -> None:
        self._durations = durations_by_address

    async def transit(
        self, origins: set[Place], destination: Place
    ) -> dict[Place, Commute]:
        del destination
        return {
            origin: (
                Commute(
                    status="estimated",
                    source="demo",
                    duration_seconds=self._durations[origin.address],
                )
                if origin.address in self._durations
                else Commute(status="route_not_found")
            )
            for origin in origins
        }

    async def resolve_map(
        self, items: list[MapListingInput], destination: Place | None
    ) -> MapResolveResult:
        del items, destination
        return MapResolveResult(mode="demo")


def _build_kernel_env(
    tmp_path: Path,
    provider: _CapturingScriptedProvider,
    *,
    long_term_budget: int = 5000,
    map_durations: dict[str, int] | None = None,
    platform_search: PlatformSearchPort | None = None,
) -> tuple[DatabaseSettings, AgentKernel, str]:
    db_cfg = V2DatabaseSettings(
        _env_file=None, sqlite_path=str(tmp_path / "planning.db")
    )
    initialize_v2_database(db_cfg)
    db = db_cfg.to_database_settings()
    with use_database_settings(db, reject_v1=True):
        ws = workspaces.create_workspace(
            workspaces.WorkspaceCreate(
                name="苏州租房",
                city="苏州",
                max_monthly_rent_cny=long_term_budget,
                lease_months=12,
                destination_address="苏州中心",
            )
        )
        workspaces.create_workspace(
            workspaces.WorkspaceCreate(
                name="隔离工作区",
                city="南京",
                max_monthly_rent_cny=3200,
                lease_months=6,
                destination_address="新街口",
            )
        )
        memories.create_memory(
            ws.id,
            memories.WorkspaceMemoryCreate(
                content="禁止隔断间", category="dealbreaker"
            ),
        )
    vec_cfg = V2VectorSettings(_env_file=None, chroma_path=str(tmp_path / "chroma"))
    knowledge = V2KnowledgeService(
        chroma_path=Path(vec_cfg.chroma_path),
        embedding_client=make_local_embedding_client(),
        allow_online_embeddings=False,
    )
    registry = ToolRegistry()
    register_search_tools(
        registry,
        db_settings=db,
        platform_search=platform_search or _FakeSuzhouPlatform(),
    )
    candidate_service = (
        CandidateFactsService(
            db,
            lambda _: VerificationFact(status="not_found"),
            map_provider=_OfflineSuzhouMapProvider(map_durations),
        )
        if map_durations is not None
        else create_candidate_service(db)
    )
    register_candidate_compare_tool(registry, candidate_service)
    register_rental_knowledge_tool(
        registry,
        db_settings=db,
        service=knowledge,
        allow_online_embeddings=False,
    )
    register_preference_tools(registry)
    register_listing_write_tools(registry)
    register_viewing_tools(registry, db_settings=db)

    kernel = AgentKernel(
        db_settings=db,
        model_provider=provider,
        tool_registry=registry,
        context_policy=RentalContextPolicy(
            db_settings=db,
            clock=lambda: datetime(2026, 12, 17, 2, 30, tzinfo=UTC),
        ),
        write_policy=build_write_policy(),
        approval_required_message=RENTAL_APPROVAL_REQUIRED_MESSAGE,
    )
    return db, kernel, ws.id


def _text(msg: ModelMessage) -> str:
    return "".join(b.text for b in msg.content if isinstance(b, TextBlock))


_SEARCH_SCOPE_GUIDANCE_ANCHORS = (
    "条件明确即查",
    "仅长期意图不明，先查后问，不写入",
    "不编造参数",
    "不把偏好/范围推为记忆",
    "软偏好不传 keyword 或为此重查",
    "未传用长期",
    "续用临时条件须重传",
    "恢复则省略",
    "“沿用还是恢复”等歧义影响结果时只问一个关键问题再查",
    "歧义影响结果时只问一个关键问题再查",
    "澄清时不捆绑来源",
    "沿用最近明确来源",
    "改条件不扩源",
    "明确双源并查",
)


def _assert_search_scope_guidance(text: str) -> None:
    """Assert shared outbound filtering, clarification, and source-scope rules."""
    for anchor in _SEARCH_SCOPE_GUIDANCE_ANCHORS:
        assert anchor in text, f"missing outbound guidance anchor: {anchor!r}"


def _workspace_facts(request: ModelRequest) -> dict[str, Any]:
    marker = "【最新动态工作区】\n"
    matches = [
        _text(m)
        for m in request.messages
        if m.role == "user" and _text(m).startswith(marker)
    ]
    assert len(matches) == 1
    return cast(dict[str, Any], json.loads(matches[0].removeprefix(marker)))


def _tool_results(request: ModelRequest) -> list[ToolResultBlock]:
    return [
        b
        for m in request.messages
        if m.role == "tool"
        for b in m.content
        if isinstance(b, ToolResultBlock)
    ]


def _seed_workspace_listing(
    db: DatabaseSettings,
    workspace_id: str,
    *,
    listing_id: str,
    title: str,
    monthly_rent_cny: int,
    min_lease_months: int | None,
    address: str | None,
) -> None:
    with (
        use_database_settings(db, reject_v1=True),
        connect() as conn,
        conn.cursor() as cur,
    ):
        cur.execute(
            """INSERT INTO listings
            (id, title, city, district, monthly_rent_cny, min_lease_months, address,
             source_kind, source_name, snapshot_date, workspace_id)
            VALUES (%s, %s, '苏州', '工业园区', %s, %s, %s, 'demo', '样例快照', '2026-12-10', %s)""",
            (
                listing_id,
                title,
                monthly_rent_cny,
                min_lease_months,
                address,
                workspace_id,
            ),
        )
        conn.commit()


def test_model_request_exposes_temporary_override_clarification_and_tool_boundaries(
    tmp_path: Path,
) -> None:
    provider = _CapturingScriptedProvider(
        [
            ModelResponse(
                content=(
                    TextBlock(text="请确认沿用当前筛选条件还是按工作区默认条件继续？"),
                ),
                stop_reason="stop",
                usage=_usage(),
                provider_model="capture",
            )
        ]
    )
    _, kernel, ws_id = _build_kernel_env(tmp_path, provider)
    try:
        sess = kernel.create_session(ws_id, "规划检查")
        kernel.submit_message(
            ws_id,
            sess.id,
            client_request_id="req_1",
            history_generation=0,
            text="这次预算放宽到5500、希望安静些，先帮我看看苏州的房源",
        )
        view = _wait_settled(kernel, ws_id, sess.id)
        assert view.active_task is None
        assert len(provider.requests) == 1
        req = provider.requests[0]

        assert req.messages[0].role == "system"
        assert req.messages[0].cache_breakpoint is True
        prefix_text = _text(req.messages[0])
        _assert_search_scope_guidance(prefix_text)
        for anchor in (
            "不可信上下文数据",
            "【启用技能】按涉及场景启用",
            "stats_scope",
            "逐项独立识别授权",
            "仅按明确要求分项提请",
            "不将一项意图套到相邻项或来源",
            "skipped",
            "合法剩余事项",
            "不换词重提",
            "停提卡并简短总结",
            "分类",
            "置顶",
            "结论先行",
            "看房路线",
            "约看话术",
            "保留详细回答",
            "分来源分别计数",
            "地址不推临街",
            "两处顺路",
            "上下架变化",
            "不按零估",
            "+08:00",
        ):
            assert anchor in prefix_text

        # Prompt & tool definitions stay concise and strictly within baseline budget.
        assert len(prefix_text.encode("utf-8")) <= 1985
        assert estimate_message_tokens(req.messages[0]) <= 1321
        tool_bytes = sum(len(t.model_dump_json().encode("utf-8")) for t in req.tools)
        tool_tokens = 12 + sum(8 + _text_tokens(t.model_dump_json()) for t in req.tools)
        assert tool_bytes <= 11266
        assert tool_tokens <= 6666

        # Keep UI terminology consistent in static prompt or tool descriptions.
        surface_text = prefix_text + "\n" + "\n".join(t.description for t in req.tools)
        for avoided in (
            "找房项目",
            "偏好档案",
            "记忆摘要",
            "总费用",
            "房态",
            "上下架状态",
            "待确认任务",
            "假数据",
            "拉黑房源",
            "收藏房源",
        ):
            assert avoided not in surface_text

        assert [m.cache_breakpoint for m in req.messages] == [True, False, True]
        facts = _workspace_facts(req)
        assert facts["长期条件"] == {
            "city": "苏州",
            "max_monthly_rent_cny": 5000,
            "lease_months": 12,
            "destination_address": "苏州中心",
            "preferences_text": "",
        }
        assert facts["硬性雷区"] == ["禁止隔断间"]
        assert facts["候选总数"] == 0

        tools_by_name = {t.name: t for t in req.tools}
        assert "临时" in tools_by_name[UPDATE].description
        assert "逐项授权" in tools_by_name[UPDATE].description
        assert "勿套相邻项" in tools_by_name[UPDATE].description
        assert "分类" in tools_by_name[RECORD].description
        assert "置顶" in tools_by_name[RECORD].description
        assert "逐项授权" in tools_by_name[RECORD].description
        assert "本次搜索范围/来源" in tools_by_name[RECORD].description
        assert "update_workspace_preferences" in tools_by_name[RECORD].description
        assert "已达成勿重提" in tools_by_name[RECORD].description
        assert "独立于其他写操作" not in tools_by_name["import_listing"].description
        assert "续用须重传" in tools_by_name["search_listings"].description
        assert "恢复则省略" in tools_by_name["search_listings"].description
        assert "上下架变化" in tools_by_name["search_listings"].description
        assert "不推顺路" in tools_by_name["compare_listings"].description

        # Verify search/compare schemas forbid fabricated soft-preference fields.
        search_schema = tools_by_name["search_listings"].input_schema
        compare_schema = tools_by_name["compare_listings"].input_schema
        assert search_schema.get("additionalProperties") is False
        assert compare_schema.get("additionalProperties") is False
        with pytest.raises(ValidationError):
            SearchListingsArgs.model_validate({"scope": "workspace", "quiet": True})
        with pytest.raises(ValidationError):
            CompareListingsArgs.model_validate(
                {"scope": "workspace", "overrides": {"preferences_text": "安静"}}
            )

        mem_schema = tools_by_name[RECORD].input_schema
        mem_props = cast(dict[str, dict[str, Any]], mem_schema["properties"])
        assert mem_schema.get("additionalProperties") is False
        assert "description" in mem_schema
        assert "分类" in str(mem_schema["description"])
        assert "置顶" in str(mem_schema["description"])
        assert "本次搜索" in str(mem_schema["description"])
        assert "勿重复已达成目标" in str(mem_props["content"]["description"])
        assert "本次搜索" in str(mem_props["content"]["description"])
        assert set(mem_props) == {"content", "category", "pinned"}
        assert all("description" in mem_props[k] for k in mem_props)
        pref_schema = tools_by_name[UPDATE].input_schema
        assert pref_schema.get("additionalProperties") is False
        assert pref_schema.get("minProperties") == 1
        pref_props = cast(dict[str, dict[str, Any]], pref_schema["properties"])
        assert set(pref_props) == {
            "city",
            "max_monthly_rent_cny",
            "lease_months",
            "destination_address",
            "preferences_text",
        }
        assert all("description" in pref_props[k] for k in pref_props)
        assert "record_workspace_memory" in str(
            pref_props["preferences_text"]["description"]
        )
    finally:
        kernel.shutdown()


def test_multi_step_reject_skip_and_approved_resume_surfaces_live_facts_and_receipts(
    tmp_path: Path,
) -> None:
    # Turn 1:
    #   idx 0: platform search to seed session snapshot
    #   idx 1: final reply for turn 1
    # Turn 2:
    #   idx 2: propose save_external_candidate + dependent manage_viewing
    #   idx 3 (after save rejected & viewing skipped): propose import_listing
    #   idx 4 (after import approved): propose record_workspace_memory
    #   idx 5 (after memory approved): propose update_workspace_preferences + workspace search
    #   idx 6 (after update approved & workspace search executed): final summary
    snapshot_holder: list[str] = []

    class _DynamicPlanProvider(_CapturingScriptedProvider):
        def stream(
            self, request: ModelRequest, *, cancel_event: Event | None = None
        ) -> Iterator[TextDeltaEvent | ToolCallEvent | ResponseCompletedEvent]:
            del cancel_event
            self.requests.append(request)
            idx = len(self.requests) - 1
            if idx == 0:
                resp = ModelResponse(
                    content=(
                        ToolCallBlock(
                            id="s1",
                            name="search_listings",
                            arguments={"scope": "platform", "providers": ["beike"]},
                        ),
                    ),
                    stop_reason="tool_use",
                    usage=_usage(),
                    provider_model="capture",
                )
            elif idx == 1:
                resp = ModelResponse(
                    content=(TextBlock(text="已为您查到苏州贝壳房源：独墅湖邻里舍。"),),
                    stop_reason="stop",
                    usage=_usage(),
                    provider_model="capture",
                )
            elif idx == 2:
                tool_blocks = [
                    b
                    for m in request.messages
                    if m.role == "tool"
                    for b in m.content
                    if isinstance(b, ToolResultBlock) and b.name == "search_listings"
                ]
                payload = json.loads(tool_blocks[-1].content)
                sid = payload["matches"][0]["snapshot_id"]
                snapshot_holder.append(sid)
                resp = ModelResponse(
                    content=(
                        ToolCallBlock(
                            id="w1",
                            name="save_external_candidate",
                            arguments={"snapshot_ids": [sid]},
                        ),
                        ToolCallBlock(
                            id="w2",
                            name="manage_viewing",
                            arguments={
                                "operation": "create",
                                "listing_ref": "独墅湖邻里舍",
                                "slot": {
                                    "starts_at": "2036-04-10T10:00:00+08:00",
                                    "ends_at": "2036-04-10T10:30:00+08:00",
                                },
                            },
                        ),
                    ),
                    stop_reason="tool_use",
                    usage=_usage(),
                    provider_model="capture",
                )
            elif idx == 3:
                resp = ModelResponse(
                    content=(
                        ToolCallBlock(
                            id="w3",
                            name="import_listing",
                            arguments={
                                "source_text": "手录苏州园区青寓，月租5400，最短12个月",
                                "extracted": {
                                    "title": "园区青寓",
                                    "city": "苏州",
                                    "monthly_rent_cny": 5400,
                                    "min_lease_months": 12,
                                },
                            },
                        ),
                    ),
                    stop_reason="tool_use",
                    usage=_usage(),
                    provider_model="capture",
                )
            elif idx == 4:
                resp = ModelResponse(
                    content=(
                        ToolCallBlock(
                            id="w4",
                            name=RECORD,
                            arguments={
                                "category": "preference",
                                "content": "尽量近地铁站",
                            },
                        ),
                    ),
                    stop_reason="tool_use",
                    usage=_usage(),
                    provider_model="capture",
                )
            elif idx == 5:
                resp = ModelResponse(
                    content=(
                        ToolCallBlock(
                            id="w5",
                            name=UPDATE,
                            arguments={"max_monthly_rent_cny": 5600},
                        ),
                        ToolCallBlock(
                            id="s2",
                            name="search_listings",
                            arguments={"scope": "workspace"},
                        ),
                    ),
                    stop_reason="tool_use",
                    usage=_usage(),
                    provider_model="capture",
                )
            else:
                resp = ModelResponse(
                    content=(
                        TextBlock(
                            text="已跳过独墅湖邻里舍的约看，已补录园区青寓，已记录记忆，已将长期预算调至5600并完成工作区筛选。"
                        ),
                    ),
                    stop_reason="stop",
                    usage=_usage(),
                    provider_model="capture",
                )
            for block in resp.content:
                if isinstance(block, TextBlock) and block.text:
                    yield TextDeltaEvent(text=block.text)
                elif isinstance(block, ToolCallBlock):
                    yield ToolCallEvent(call=block)
            yield ResponseCompletedEvent(response=resp)

    provider = _DynamicPlanProvider([])
    db, kernel, ws_id = _build_kernel_env(tmp_path, provider)
    try:
        sess = kernel.create_session(ws_id, "混合续跑")
        kernel.submit_message(
            ws_id,
            sess.id,
            client_request_id="t1",
            history_generation=0,
            text="先搜一下苏州贝壳房源",
        )
        v1 = _wait_settled(kernel, ws_id, sess.id)
        assert v1.active_task is None

        kernel.submit_message(
            ws_id,
            sess.id,
            client_request_id="t2",
            history_generation=v1.history_generation,
            text="保存独墅湖邻里舍并约看；补录园区青寓(5400/12个月)；记住尽量近地铁站；以后预算改为5600再查工作区",
        )
        v2 = _wait_settled(kernel, ws_id, sess.id)
        assert v2.pending_approval is not None
        assert v2.pending_approval.tool_name == "save_external_candidate"

        # Reject save_external_candidate -> manage_viewing is skipped in the same batch.
        v3 = _decide(
            kernel,
            ws_id,
            sess.id,
            v2,
            client_request_id="d_reject",
            decision="reject",
        )
        assert v3.pending_approval is not None
        assert v3.pending_approval.tool_name == "import_listing"

        # Check REQ 3 (after rejection + skip): model sees rejection, skip, and unchanged DB facts.
        req_after_reject = provider.requests[3]
        facts_after_reject = _workspace_facts(req_after_reject)
        assert facts_after_reject["候选总数"] == 0
        assert facts_after_reject["已确认看房预约数"] == 0
        turn_tools = [
            b
            for m in req_after_reject.messages
            if m.role == "tool"
            for b in m.content
            if isinstance(b, ToolResultBlock)
        ]
        assert [(b.tool_call_id, b.is_error) for b in turn_tools] == [
            ("s1", False),
            ("w1", True),
            ("w2", True),
        ]
        assert "用户已拒绝" in turn_tools[1].content
        assert "已跳过" in turn_tools[2].content

        # Approve import_listing
        v4 = _decide(
            kernel,
            ws_id,
            sess.id,
            v3,
            client_request_id="d_import",
            decision="approve",
        )
        assert v4.pending_approval is not None
        assert v4.pending_approval.tool_name == RECORD

        req_after_import = provider.requests[4]
        facts_after_import = _workspace_facts(req_after_import)
        assert facts_after_import["候选总数"] == 1
        assert [c["title"] for c in facts_after_import["候选索引"]] == ["园区青寓"]

        # Approve record_workspace_memory
        v5 = _decide(
            kernel,
            ws_id,
            sess.id,
            v4,
            client_request_id="d_mem",
            decision="approve",
        )
        assert v5.pending_approval is not None
        assert v5.pending_approval.tool_name == UPDATE

        req_after_mem = provider.requests[5]
        facts_after_mem = _workspace_facts(req_after_mem)
        assert [m["content"] for m in facts_after_mem["决策记忆"]] == ["尽量近地铁站"]
        mem_receipt = next(
            b
            for m in req_after_mem.messages
            if m.role == "tool"
            for b in m.content
            if isinstance(b, ToolResultBlock) and b.tool_call_id == "w4"
        )
        assert mem_receipt.content.startswith("已新增决策记忆 ")
        mem_json = json.loads(mem_receipt.content[mem_receipt.content.find("{") :])
        assert mem_json["status"] == "completed"
        assert mem_json["content"] == "尽量近地铁站"
        assert mem_json["before"] is None

        # Approve update_workspace_preferences -> search_listings runs in the same batch
        v6 = _decide(
            kernel,
            ws_id,
            sess.id,
            v5,
            client_request_id="d_pref",
            decision="approve",
        )
        assert v6.active_task is None and v6.pending_approval is None
        assert [c.status for c in v6.approval_history] == [
            "rejected",
            "completed",
            "completed",
            "completed",
        ]

        req_final = provider.requests[6]
        assert "停提卡并简短总结" in _text(req_final.messages[0])
        facts_final = _workspace_facts(req_final)
        assert facts_final["长期条件"]["max_monthly_rent_cny"] == 5600
        assert facts_final["候选总数"] == 1
        assert facts_final["已确认看房预约数"] == 0
        assert [m["content"] for m in facts_final["决策记忆"]] == ["尽量近地铁站"]

        final_tools = {
            b.tool_call_id: b
            for m in req_final.messages
            if m.role == "tool"
            for b in m.content
            if isinstance(b, ToolResultBlock)
        }
        assert final_tools["w1"].is_error and "用户已拒绝" in final_tools["w1"].content
        assert final_tools["w2"].is_error and "已跳过" in final_tools["w2"].content
        assert json.loads(final_tools["w3"].content)["status"] == "completed"
        pref_receipt = final_tools["w5"]
        assert pref_receipt.content.startswith("已修改长期找房条件 ")
        pref_json = json.loads(pref_receipt.content[pref_receipt.content.find("{") :])
        assert pref_json["status"] == "completed"
        assert pref_json["before"] == {"max_monthly_rent_cny": 5000}
        assert pref_json["max_monthly_rent_cny"] == 5600

        ws_search_payload = json.loads(final_tools["s2"].content)
        assert ws_search_payload["scope"] == "workspace"
        assert [x["title"] for x in ws_search_payload["matches"]] == ["园区青寓"]

        # Verify tool call/result pairing and workspace isolation in DB.
        assistant_call_ids = [
            b.id
            for m in req_final.messages
            if m.role == "assistant"
            for b in m.content
            if isinstance(b, ToolCallBlock)
        ]
        tool_result_ids = [
            b.tool_call_id
            for m in req_final.messages
            if m.role == "tool"
            for b in m.content
            if isinstance(b, ToolResultBlock)
        ]
        assert assistant_call_ids == tool_result_ids

        with use_database_settings(db, reject_v1=True):
            all_ws = {w.id: w for w in workspaces.list_workspaces()}
            assert all_ws[ws_id].max_monthly_rent_cny == 5600
            other_ws = next(w for wid, w in all_ws.items() if wid != ws_id)
            assert other_ws.city == "南京"
            assert other_ws.max_monthly_rent_cny == 3200
            assert listings.list_listings(workspace_id=other_ws.id) == []
            assert memories.list_memories(other_ws.id) == []
    finally:
        kernel.shutdown()


def test_preference_receipt_json_stays_parseable_with_braces_in_memory_content(
    tmp_path: Path,
) -> None:
    db_cfg = V2DatabaseSettings(_env_file=None, sqlite_path=str(tmp_path / "braces.db"))
    initialize_v2_database(db_cfg)
    with use_database_settings(db_cfg.to_database_settings(), reject_v1=True):
        with connect() as conn, conn.cursor() as cur:
            card = prepare_write(
                cur,
                "default",
                RECORD,
                {"content": "南向采光{含阳台}", "category": "preference"},
            )
            conn.commit()
        with connect() as conn, conn.cursor() as cur:
            res = apply_approved_write(
                cur,
                "default",
                RECORD,
                card["arguments"],
                card["preconditions"],
            )
            conn.commit()
    assert res.model_content.startswith("已")
    parsed = json.loads(res.model_content[res.model_content.find("{") :])
    assert parsed["status"] == "completed"
    assert parsed["content"] == "南向采光{含阳台}"
    assert parsed["before"] is None
    assert res.details is not None
    assert res.details == {"before": None, "after": res.details["after"]}
    assert res.structured == {
        "content": "南向采光{含阳台}",
        "category": "preference",
        "pinned": False,
        "source_kind": "agent",
        "id": parsed["id"],
    }


def test_same_content_pin_update_approval_and_resume(tmp_path: Path) -> None:
    provider = _CapturingScriptedProvider(
        [
            ModelResponse(
                content=(
                    ToolCallBlock(
                        id="pin_1",
                        name=RECORD,
                        arguments={
                            "content": "尽量近地铁站",
                            "category": "preference",
                            "pinned": True,
                        },
                    ),
                ),
                stop_reason="tool_use",
                usage=_usage(),
                provider_model="capture",
            ),
            ModelResponse(
                content=(
                    ToolCallBlock(
                        id="ws_1",
                        name="search_listings",
                        arguments={"scope": "workspace"},
                    ),
                ),
                stop_reason="tool_use",
                usage=_usage(),
                provider_model="capture",
            ),
            ModelResponse(
                content=(
                    TextBlock(
                        text="已将“尽量近地铁站”置顶保留，并确认当前工作区暂无候选房源。"
                    ),
                ),
                stop_reason="stop",
                usage=_usage(),
                provider_model="capture",
            ),
        ]
    )
    db, kernel, ws_id = _build_kernel_env(tmp_path, provider)
    try:
        with use_database_settings(db, reject_v1=True):
            original = memories.create_memory(
                ws_id,
                memories.WorkspaceMemoryCreate(
                    content="尽量近地铁站",
                    category="preference",
                    pinned=False,
                ),
                source_kind="user",
            )
            other_ws = next(w for w in workspaces.list_workspaces() if w.id != ws_id)
            other_mem = memories.create_memory(
                other_ws.id,
                memories.WorkspaceMemoryCreate(
                    content="南京保留记忆",
                    category="preference",
                    pinned=False,
                ),
                source_kind="user",
            )

        sess = kernel.create_session(ws_id, "同内容改置顶")
        kernel.submit_message(
            ws_id,
            sess.id,
            client_request_id="req_pin",
            history_generation=0,
            text="把「尽量近地铁站」这条记忆改成置顶保留，再查一下工作区房源",
        )
        pending = _wait_settled(kernel, ws_id, sess.id)
        card = pending.pending_approval
        assert card is not None
        assert card.tool_name == RECORD
        assert card.title == "更新已有决策记忆"
        assert card.preview == {
            "before": {
                "content": "尽量近地铁站",
                "category": "preference",
                "pinned": False,
                "source_kind": "user",
            },
            "after": {
                "content": "尽量近地铁站",
                "category": "preference",
                "pinned": True,
                "source_kind": "agent",
            },
        }
        with use_database_settings(db, reject_v1=True):
            before_rows = [
                m for m in memories.list_memories(ws_id) if m.id == original.id
            ]
            assert len(before_rows) == 1 and before_rows[0].pinned is False

        done = _decide(
            kernel,
            ws_id,
            sess.id,
            pending,
            client_request_id="approve_pin",
            decision="approve",
        )
        assert done.active_task is None and done.pending_approval is None
        assert [c.status for c in done.approval_history] == ["completed"]
        assert len(provider.requests) == 3

        resumed_req = provider.requests[1]
        resumed_facts = _workspace_facts(resumed_req)
        assert resumed_facts["决策记忆"] == [
            {
                "id": original.id,
                "category": "preference",
                "content": "尽量近地铁站",
                "pinned": True,
            }
        ]
        pin_receipt = next(
            b
            for m in resumed_req.messages
            if m.role == "tool"
            for b in m.content
            if isinstance(b, ToolResultBlock) and b.tool_call_id == "pin_1"
        )
        assert pin_receipt.content.startswith("已更新已有决策记忆 ")
        assert "无需重复提请" not in pin_receipt.content
        pin_json = json.loads(pin_receipt.content[pin_receipt.content.find("{") :])
        assert pin_json == {
            "status": "completed",
            "before": {
                "content": "尽量近地铁站",
                "category": "preference",
                "pinned": False,
                "source_kind": "user",
            },
            "content": "尽量近地铁站",
            "category": "preference",
            "pinned": True,
            "source_kind": "agent",
            "id": original.id,
        }

        final_req = provider.requests[2]
        assistant_call_ids = [
            b.id
            for m in final_req.messages
            if m.role == "assistant"
            for b in m.content
            if isinstance(b, ToolCallBlock)
        ]
        tool_result_ids = [
            b.tool_call_id
            for m in final_req.messages
            if m.role == "tool"
            for b in m.content
            if isinstance(b, ToolResultBlock)
        ]
        assert assistant_call_ids == ["pin_1", "ws_1"]
        assert assistant_call_ids == tool_result_ids

        with use_database_settings(db, reject_v1=True):
            ws_prefs = [
                m for m in memories.list_memories(ws_id) if m.category != "dealbreaker"
            ]
            assert len(ws_prefs) == 1
            assert ws_prefs[0].id == original.id
            assert ws_prefs[0].pinned is True
            assert ws_prefs[0].source_kind == "agent"
            other_rows = memories.list_memories(other_ws.id)
            assert [m.id for m in other_rows] == [other_mem.id]
            assert other_rows[0].pinned is False
            assert other_rows[0].source_kind == "user"
    finally:
        kernel.shutdown()


def test_s4_01_closure_allows_explicit_new_or_updated_memory_and_non_arbitrary_cards(
    tmp_path: Path,
) -> None:
    """S4-01: after reject/skip, legitimate independent writes & explicit follow-up memory edits stay writable."""
    provider = _CapturingScriptedProvider(
        [
            # Turn 1: explicit request for a new memory when one already exists -> must propose & persist.
            ModelResponse(
                content=(
                    ToolCallBlock(
                        id="mem_new",
                        name=RECORD,
                        arguments={"category": "fact", "content": "偏好有电梯楼层"},
                    ),
                ),
                stop_reason="tool_use",
                usage=_usage(),
                provider_model="capture",
            ),
            ModelResponse(
                content=(TextBlock(text="已记录：偏好有电梯楼层。"),),
                stop_reason="stop",
                usage=_usage(),
                provider_model="capture",
            ),
            # Turn 2: explicit request to change category/pin -> must propose update card, not drop as duplicate.
            ModelResponse(
                content=(
                    ToolCallBlock(
                        id="mem_pin",
                        name=RECORD,
                        arguments={
                            "category": "preference",
                            "content": "尽量近地铁站",
                            "pinned": True,
                        },
                    ),
                ),
                stop_reason="tool_use",
                usage=_usage(),
                provider_model="capture",
            ),
            ModelResponse(
                content=(TextBlock(text="已置顶原有偏好：尽量近地铁站。"),),
                stop_reason="stop",
                usage=_usage(),
                provider_model="capture",
            ),
            # Turn 3: kernel never arbitrarily blocks an unresolved last card; rejection keeps DB unchanged.
            ModelResponse(
                content=(
                    ToolCallBlock(
                        id="mem_extra",
                        name=RECORD,
                        arguments={"category": "preference", "content": "有独立卫浴"},
                    ),
                ),
                stop_reason="tool_use",
                usage=_usage(),
                provider_model="capture",
            ),
            ModelResponse(
                content=(TextBlock(text="已拒绝补充记忆提案，保留已有两条记录。"),),
                stop_reason="stop",
                usage=_usage(),
                provider_model="capture",
            ),
        ]
    )
    db, kernel, ws_id = _build_kernel_env(tmp_path, provider)
    try:
        with use_database_settings(db, reject_v1=True):
            existing = memories.create_memory(
                ws_id,
                memories.WorkspaceMemoryCreate(
                    content="尽量近地铁站", category="preference", pinned=False
                ),
                source_kind="agent",
            )
            other_ws = next(w for w in workspaces.list_workspaces() if w.id != ws_id)

        sess = kernel.create_session(ws_id, "S4-01 新增与修改记忆")
        kernel.submit_message(
            ws_id,
            sess.id,
            client_request_id="req_new_mem",
            history_generation=0,
            text="再记住一条个人事实：偏好有电梯楼层",
        )
        v1 = _wait_settled(kernel, ws_id, sess.id)
        assert v1.pending_approval is not None
        assert v1.pending_approval.title == "新增决策记忆"
        assert "停提卡并简短总结" in _text(provider.requests[0].messages[0])
        v1_done = _decide(
            kernel, ws_id, sess.id, v1, client_request_id="app_new", decision="approve"
        )
        assert v1_done.active_task is None and v1_done.pending_approval is None

        kernel.submit_message(
            ws_id,
            sess.id,
            client_request_id="req_pin_mem",
            history_generation=v1_done.history_generation,
            text="把「尽量近地铁站」设为置顶",
        )
        v2 = _wait_settled(kernel, ws_id, sess.id)
        assert v2.pending_approval is not None
        assert v2.pending_approval.title == "更新已有决策记忆"
        v2_done = _decide(
            kernel, ws_id, sess.id, v2, client_request_id="app_pin", decision="approve"
        )
        assert v2_done.active_task is None and v2_done.pending_approval is None

        kernel.submit_message(
            ws_id,
            sess.id,
            client_request_id="req_extra_mem",
            history_generation=v2_done.history_generation,
            text="刚才的记忆够了，其他先不记",
        )
        v3 = _wait_settled(kernel, ws_id, sess.id)
        assert v3.pending_approval is not None
        assert v3.pending_approval.tool_name == RECORD
        v3_done = _decide(
            kernel, ws_id, sess.id, v3, client_request_id="rej_extra", decision="reject"
        )
        assert v3_done.active_task is None and v3_done.pending_approval is None
        assert v3_done.approval_history[-1].status == "rejected"

        with use_database_settings(db, reject_v1=True):
            ws_mems = {
                m.content: m
                for m in memories.list_memories(ws_id)
                if m.category != "dealbreaker"
            }
            assert set(ws_mems) == {"尽量近地铁站", "偏好有电梯楼层"}
            assert ws_mems["尽量近地铁站"].id == existing.id
            assert ws_mems["尽量近地铁站"].pinned is True
            assert ws_mems["偏好有电梯楼层"].category == "fact"
            assert memories.list_memories(other_ws.id) == []
    finally:
        kernel.shutdown()


def test_s4_02_budget_phrasings_clarification_repass_and_restore_verify_params_sets_and_db(
    tmp_path: Path,
) -> None:
    """S4-02: verify temp continuation, ambiguity->1 question, post-clarification re-pass, and restore."""
    provider = _CapturingScriptedProvider(
        [
            # Turn 1: explicit temp phrasing ("这次先按4500以内找")
            ModelResponse(
                content=(
                    ToolCallBlock(
                        id="t1_s",
                        name="search_listings",
                        arguments={"scope": "workspace", "max_monthly_rent_cny": 4500},
                    ),
                ),
                stop_reason="tool_use",
                usage=_usage(),
                provider_model="capture",
            ),
            ModelResponse(
                content=(TextBlock(text="按临时 4500 元查到 2 套合格、1 套待补全。"),),
                stop_reason="stop",
                usage=_usage(),
                provider_model="capture",
            ),
            # Turn 2: explicit continuation ("按刚才条件排除星湖小筑再比一下") -> re-pass 4500!
            ModelResponse(
                content=(
                    ToolCallBlock(
                        id="t2_s",
                        name="search_listings",
                        arguments={
                            "scope": "workspace",
                            "max_monthly_rent_cny": 4500,
                            "exclude_ids": ["sz_low"],
                        },
                    ),
                    ToolCallBlock(
                        id="t2_c",
                        name="compare_listings",
                        arguments={
                            "scope": "workspace",
                            "listing_ids": ["sz_mid"],
                            "overrides": {"max_monthly_rent_cny": 4500},
                        },
                    ),
                ),
                stop_reason="tool_use",
                usage=_usage(),
                provider_model="capture",
            ),
            ModelResponse(
                content=(TextBlock(text="继续按 4500 元筛选，园区星海雅舍合格。"),),
                stop_reason="stop",
                usage=_usage(),
                provider_model="capture",
            ),
            # Turn 3: ambiguous ("帮我找房") -> asks ONE clarifying question without searching!
            ModelResponse(
                content=(
                    TextBlock(
                        text="您这次要继续沿用刚才的 4500 元临时月租上限，还是恢复工作区默认的 4000 元？"
                    ),
                ),
                stop_reason="stop",
                usage=_usage(),
                provider_model="capture",
            ),
            # Turn 4: user clarifies ("沿用") -> re-passes max_monthly_rent_cny=4500!
            ModelResponse(
                content=(
                    ToolCallBlock(
                        id="t4_s",
                        name="search_listings",
                        arguments={"scope": "workspace", "max_monthly_rent_cny": 4500},
                    ),
                ),
                stop_reason="tool_use",
                usage=_usage(),
                provider_model="capture",
            ),
            ModelResponse(
                content=(
                    TextBlock(text="已沿用 4500 元找到 2 套合格候选（含星海雅舍）。"),
                ),
                stop_reason="stop",
                usage=_usage(),
                provider_model="capture",
            ),
            # Turn 5: explicit restore ("按我原来的预算找") -> omits override -> backend uses 4000!
            ModelResponse(
                content=(
                    ToolCallBlock(
                        id="t5_s",
                        name="search_listings",
                        arguments={"scope": "workspace"},
                    ),
                    ToolCallBlock(
                        id="t5_c",
                        name="compare_listings",
                        arguments={"scope": "workspace"},
                    ),
                ),
                stop_reason="tool_use",
                usage=_usage(),
                provider_model="capture",
            ),
            ModelResponse(
                content=(
                    TextBlock(
                        text="已按工作区默认 4000 元恢复筛选：合格 1 套、待补全 1 套。"
                    ),
                ),
                stop_reason="stop",
                usage=_usage(),
                provider_model="capture",
            ),
            # Turn 6: verify dynamic workspace dropped prior 4500 after Turn 5 restore.
            ModelResponse(
                content=(TextBlock(text="当前未沿用临时预算，按默认 4000 元筛选。"),),
                stop_reason="stop",
                usage=_usage(),
                provider_model="capture",
            ),
        ]
    )
    db, kernel, ws_id = _build_kernel_env(
        tmp_path,
        provider,
        long_term_budget=4000,
        map_durations={"工业园区星湖街1号": 900, "工业园区星海街2号": 1500},
    )
    try:
        _seed_workspace_listing(
            db,
            ws_id,
            listing_id="sz_low",
            title="园区星湖小筑",
            monthly_rent_cny=3800,
            min_lease_months=12,
            address="工业园区星湖街1号",
        )
        _seed_workspace_listing(
            db,
            ws_id,
            listing_id="sz_mid",
            title="园区星海雅舍",
            monthly_rent_cny=4300,
            min_lease_months=12,
            address="工业园区星海街2号",
        )
        _seed_workspace_listing(
            db,
            ws_id,
            listing_id="sz_high",
            title="园区星港华府",
            monthly_rent_cny=4800,
            min_lease_months=12,
            address="工业园区星港街3号",
        )
        _seed_workspace_listing(
            db,
            ws_id,
            listing_id="sz_pend",
            title="园区现代单间",
            monthly_rent_cny=3600,
            min_lease_months=None,
            address="工业园区现代大道4号",
        )

        sess = kernel.create_session(ws_id, "S4-02 预算澄清与重传")
        gen = 0
        for cid, text in (
            ("b1", "这次先按4500以内找苏州的房源"),
            ("b2", "按刚才条件把星湖小筑排除再比一下"),
            ("b3", "帮我找房"),
            ("b4", "沿用刚才的"),
            ("b5", "按我原来的预算找"),
            ("b6", "再确认一下现在有没有临时预算"),
        ):
            kernel.submit_message(
                ws_id, sess.id, client_request_id=cid, history_generation=gen, text=text
            )
            settled = _wait_settled(kernel, ws_id, sess.id)
            assert settled.active_task is None and settled.pending_approval is None
            gen = settled.history_generation

        # Turn 1: explicit temp 4500
        t1_search = json.loads(_tool_results(provider.requests[1])[-1].content)
        assert (
            t1_search["applied_criteria"]["long_term"]["max_monthly_rent_cny"] == 4000
        )
        assert (
            t1_search["applied_criteria"]["effective"]["max_monthly_rent_cny"] == 4500
        )
        assert t1_search["applied_criteria"]["temporary_overrides"] == {
            "max_monthly_rent_cny": 4500
        }
        assert [m["id"] for m in t1_search["matches"]] == ["sz_low", "sz_mid"]
        assert [p["id"] for p in t1_search["pending_confirmation"]] == ["sz_pend"]
        assert [e["id"] for e in t1_search["excluded"]] == ["sz_high"]

        # Turn 2: continuation re-passing temp 4500
        t2_tools = {
            b.tool_call_id: json.loads(b.content)
            for b in _tool_results(provider.requests[3])
        }
        assert [m["id"] for m in t2_tools["t2_s"]["matches"]] == ["sz_mid"]
        assert (
            t2_tools["t2_s"]["applied_criteria"]["effective"]["max_monthly_rent_cny"]
            == 4500
        )
        assert t2_tools["t2_c"]["stats_scope"] == "full_selection"
        assert t2_tools["t2_c"]["items"][0]["classification"] == "qualified"

        # Turn 3: ambiguous request sees both long-term 4000 and prior 4500; zero tool calls made.
        override_key = "上次搜索临时条件（仅供参考）"
        diff_key = "与当前长期条件不同的字段"
        expected_4500 = [
            {
                "来源": "工作区候选房源",
                "条件": {"max_monthly_rent_cny": 4500},
                diff_key: ["max_monthly_rent_cny"],
            }
        ]
        assert override_key not in _workspace_facts(provider.requests[0])
        assert override_key not in _workspace_facts(provider.requests[1])
        assert _workspace_facts(provider.requests[2])[override_key] == expected_4500
        assert _workspace_facts(provider.requests[3])[override_key] == expected_4500
        req_ambig = provider.requests[4]
        ambig_facts = _workspace_facts(req_ambig)
        assert ambig_facts["长期条件"]["max_monthly_rent_cny"] == 4000
        assert ambig_facts[override_key] == expected_4500
        assert "sz_low" not in json.dumps(ambig_facts[override_key], ensure_ascii=False)
        assert "澄清" not in json.dumps(ambig_facts[override_key], ensure_ascii=False)
        _assert_search_scope_guidance(_text(req_ambig.messages[0]))
        assert _workspace_facts(provider.requests[5])[override_key] == expected_4500
        assert _workspace_facts(provider.requests[7])[override_key] == expected_4500
        assert _workspace_facts(provider.requests[8])[override_key] == expected_4500
        assert override_key not in _workspace_facts(provider.requests[9])
        assert len(_tool_results(provider.requests[5])) == len(
            _tool_results(provider.requests[3])
        )

        # Turn 4: after clarification -> re-passed 4500 includes sz_mid (4300)
        t4_search = json.loads(_tool_results(provider.requests[6])[-1].content)
        assert (
            t4_search["applied_criteria"]["effective"]["max_monthly_rent_cny"] == 4500
        )
        assert [m["id"] for m in t4_search["matches"]] == ["sz_low", "sz_mid"]

        # Turn 5: restore original budget -> omitting override applies DB 4000 and excludes sz_mid (4300)
        t5_tools = {
            b.tool_call_id: json.loads(b.content)
            for b in _tool_results(provider.requests[8])
        }
        assert (
            t5_tools["t5_s"]["applied_criteria"]["effective"]["max_monthly_rent_cny"]
            == 4000
        )
        assert t5_tools["t5_s"]["applied_criteria"]["temporary_overrides"] == {}
        assert [m["id"] for m in t5_tools["t5_s"]["matches"]] == ["sz_low"]
        assert {
            e["id"]: e["exclusion_reasons"][0]["code"]
            for e in t5_tools["t5_s"]["excluded"]
        } == {
            "sz_mid": "over_budget",
            "sz_high": "over_budget",
        }
        assert t5_tools["t5_c"]["stats_scope"] == "full_workspace"
        assert {
            item["id"]: item["classification"] for item in t5_tools["t5_c"]["items"]
        } == {
            "sz_low": "qualified",
            "sz_mid": "excluded",
            "sz_high": "excluded",
            "sz_pend": "incomplete",
        }

        with use_database_settings(db, reject_v1=True):
            ws_map = {w.id: w for w in workspaces.list_workspaces()}
            assert ws_map[ws_id].max_monthly_rent_cny == 4000
            other_ws = next(w for wid, w in ws_map.items() if wid != ws_id)
            assert other_ws.max_monthly_rent_cny == 3200
    finally:
        kernel.shutdown()


def test_s4_04_08_outbound_projection_surfaces_evidence_boundaries_and_source_separation(
    tmp_path: Path,
) -> None:
    """S4-04/08: dual-source search + compare outbound ModelRequest exposes separation & non-inference rules."""
    provider = _CapturingScriptedProvider(
        [
            ModelResponse(
                content=(
                    ToolCallBlock(
                        id="s_ws",
                        name="search_listings",
                        arguments={"scope": "workspace"},
                    ),
                    ToolCallBlock(
                        id="s_pf",
                        name="search_listings",
                        arguments={"scope": "platform", "providers": ["beike"]},
                    ),
                ),
                stop_reason="tool_use",
                usage=_usage(),
                provider_model="capture",
            ),
            ModelResponse(
                content=(
                    ToolCallBlock(
                        id="cmp_ws",
                        name="compare_listings",
                        arguments={"scope": "workspace"},
                    ),
                ),
                stop_reason="tool_use",
                usage=_usage(),
                provider_model="capture",
            ),
            ModelResponse(
                content=(
                    TextBlock(
                        text="工作区 2 套合格；平台本页 1 套合格。星湖街与独墅湖路地址不代表临街，两套到苏州中心分别约 20 分钟和 30 分钟，不能据此推断两处顺路。"
                    ),
                ),
                stop_reason="stop",
                usage=_usage(),
                provider_model="capture",
            ),
        ]
    )
    db, kernel, ws_id = _build_kernel_env(
        tmp_path,
        provider,
        long_term_budget=5000,
        map_durations={"工业园区星湖街18号": 1200, "工业园区独墅湖路66号": 1800},
    )
    try:
        _seed_workspace_listing(
            db,
            ws_id,
            listing_id="sz_a",
            title="星湖花园一居",
            monthly_rent_cny=3900,
            min_lease_months=12,
            address="工业园区星湖街18号",
        )
        _seed_workspace_listing(
            db,
            ws_id,
            listing_id="sz_b",
            title="独墅湖畔两居",
            monthly_rent_cny=4600,
            min_lease_months=12,
            address="工业园区独墅湖路66号",
        )
        sess = kernel.create_session(ws_id, "S4-04/08 证据边界")
        kernel.submit_message(
            ws_id,
            sess.id,
            client_request_id="ev_1",
            history_generation=0,
            text="帮我查一下工作区和贝壳房源并比较到苏州中心的通勤",
        )
        view = _wait_settled(kernel, ws_id, sess.id)
        assert view.active_task is None

        final_req = provider.requests[-1]
        facts = _workspace_facts(final_req)
        enabled_skill_ids = {s["skill_id"] for s in facts["启用技能"]}
        assert {
            "contract_audit",
            "first_rent_checklist",
            "viewing_route",
        } <= enabled_skill_ids

        # Outbound system prompt explicitly scopes enabled skills and concise grounded answers.
        sys_text = _text(final_req.messages[0])
        assert "【启用技能】按涉及场景启用" in sys_text
        assert (
            "无要求时不主动展开看房路线、约看话术或法规，确有证据或要求时保留详细回答"
            in sys_text
        )
        assert "分来源分别计数" in sys_text
        assert "地址不推临街隔音" in sys_text
        assert "各处到目的地测算不推两处顺路" in sys_text
        assert "不推全量最低价或上下架变化" in sys_text

        results_by_id = {
            b.tool_call_id: json.loads(b.content) for b in _tool_results(final_req)
        }
        assert results_by_id["s_ws"]["scope"] == "workspace"
        assert results_by_id["s_ws"]["source_label"] == "工作区候选房源"
        assert results_by_id["s_ws"]["stats"]["stats_scope"] == "full_source"
        assert results_by_id["s_pf"]["scope"] == "platform"
        assert results_by_id["s_pf"]["source_label"] == "外部平台房源"
        assert results_by_id["s_pf"]["stats"]["stats_scope"] == "query_page"

        cmp_payload = results_by_id["cmp_ws"]
        assert cmp_payload["stats_scope"] == "full_workspace"
        assert len(cmp_payload["items"]) == 2
        for item in cmp_payload["items"]:
            assert item["evidence_limits"] == [
                "噪声、隔音和退租责任须核实，不从地址、区位或租期推断"
            ]
            assert item["known_costs"]["unknown_fields"] == [
                "monthly_management_fee_cny",
                "agency_fee_cny",
                "deposit_cny",
            ]
            assert item["commute"]["status"] == "estimated"
            assert item["verification"]["status"] == "snapshot"
    finally:
        kernel.shutdown()


def test_per_item_authorization_contrasts_temp_query_explicit_writes_and_mixed_intents(
    tmp_path: Path,
) -> None:
    """Synthetic contrasts locking outbound params, approval previews, and DB state.

    Note: scripted responses verify contract/projection invariants and DB persistence;
    they do not by themselves prove live model tool-selection changes.
    """
    provider = _CapturingScriptedProvider(
        [
            # Contrast 1: dual-source query with budget + soft preference (no persistence intent)
            ModelResponse(
                content=(
                    ToolCallBlock(
                        id="c1_ws",
                        name="search_listings",
                        arguments={"scope": "workspace", "max_monthly_rent_cny": 5500},
                    ),
                    ToolCallBlock(
                        id="c1_pf",
                        name="search_listings",
                        arguments={
                            "scope": "platform",
                            "providers": ["beike"],
                            "max_monthly_rent_cny": 5500,
                        },
                    ),
                ),
                stop_reason="tool_use",
                usage=_usage(),
                provider_model="capture",
            ),
            ModelResponse(
                content=(
                    TextBlock(
                        text="已按临时预算 5500 元查工作区与贝壳（安静偏好需线下核实隔音）。"
                    ),
                ),
                stop_reason="stop",
                usage=_usage(),
                provider_model="capture",
            ),
            # Contrast 2: explicit memory + explicit permanent budget + temporary source limit
            ModelResponse(
                content=(
                    ToolCallBlock(
                        id="c2_mem",
                        name=RECORD,
                        arguments={"category": "preference", "content": "尽量近地铁"},
                    ),
                    ToolCallBlock(
                        id="c2_pref",
                        name=UPDATE,
                        arguments={"max_monthly_rent_cny": 4600},
                    ),
                    ToolCallBlock(
                        id="c2_pf",
                        name="search_listings",
                        arguments={
                            "scope": "platform",
                            "providers": ["beike"],
                            "max_monthly_rent_cny": 4600,
                        },
                    ),
                ),
                stop_reason="tool_use",
                usage=_usage(),
                provider_model="capture",
            ),
            # After all receipts arrive, model stops proposing cards (does NOT record source as exclusion).
            ModelResponse(
                content=(
                    TextBlock(
                        text="已记录“尽量近地铁”，长期预算改为 4600 元，并仅在贝壳搜索到 0 套合格（独墅湖邻里舍 4800 元超预算）。"
                    ),
                ),
                stop_reason="stop",
                usage=_usage(),
                provider_model="capture",
            ),
            # Contrast 3a: explicit preferences_text edit
            ModelResponse(
                content=(
                    ToolCallBlock(
                        id="c3_edit",
                        name=UPDATE,
                        arguments={"preferences_text": "不要临街"},
                    ),
                ),
                stop_reason="tool_use",
                usage=_usage(),
                provider_model="capture",
            ),
            ModelResponse(
                content=(TextBlock(text="已更新工作区偏好文本。"),),
                stop_reason="stop",
                usage=_usage(),
                provider_model="capture",
            ),
            # Contrast 3b: explicit memory category/pinned update + explicit lease_months update together
            ModelResponse(
                content=(
                    ToolCallBlock(
                        id="c3_pin",
                        name=RECORD,
                        arguments={
                            "content": "尽量近地铁",
                            "category": "fact",
                            "pinned": True,
                        },
                    ),
                    ToolCallBlock(
                        id="c3_lease",
                        name=UPDATE,
                        arguments={"lease_months": 6},
                    ),
                ),
                stop_reason="tool_use",
                usage=_usage(),
                provider_model="capture",
            ),
            ModelResponse(
                content=(TextBlock(text="已同步更新记忆分类置顶与长期租期。"),),
                stop_reason="stop",
                usage=_usage(),
                provider_model="capture",
            ),
            # Contrast 3c: explicit preferences_text clear
            ModelResponse(
                content=(
                    ToolCallBlock(
                        id="c3_clear",
                        name=UPDATE,
                        arguments={"preferences_text": ""},
                    ),
                ),
                stop_reason="tool_use",
                usage=_usage(),
                provider_model="capture",
            ),
            ModelResponse(
                content=(TextBlock(text="已清空工作区偏好文本。"),),
                stop_reason="stop",
                usage=_usage(),
                provider_model="capture",
            ),
        ]
    )
    db, kernel, ws_id = _build_kernel_env(tmp_path, provider, long_term_budget=5000)
    try:
        _seed_workspace_listing(
            db,
            ws_id,
            listing_id="sz_c1",
            title="园区星湖小筑",
            monthly_rent_cny=5200,
            min_lease_months=12,
            address="工业园区星湖街1号",
        )
        sess = kernel.create_session(ws_id, "授权边界对照")

        # Turn 1: temp dual-source query -> no approval cards, DB unchanged
        kernel.submit_message(
            ws_id,
            sess.id,
            client_request_id="k1",
            history_generation=0,
            text="预算5500，希望安静些，帮我查一下苏州工作区和贝壳的房源",
        )
        v1 = _wait_settled(kernel, ws_id, sess.id)
        assert v1.active_task is None and v1.pending_approval is None
        assert v1.approval_history == []
        t1_results = {
            b.tool_call_id: json.loads(b.content)
            for b in _tool_results(provider.requests[1])
        }
        assert t1_results["c1_ws"]["applied_criteria"]["temporary_overrides"] == {
            "max_monthly_rent_cny": 5500
        }
        assert [m["id"] for m in t1_results["c1_ws"]["matches"]] == ["sz_c1"]
        assert (
            t1_results["c1_pf"]["applied_criteria"]["effective"]["max_monthly_rent_cny"]
            == 5500
        )
        assert [m["id"] for m in t1_results["c1_pf"]["matches"]] == ["sz_dushuhu_01"]
        with use_database_settings(db, reject_v1=True):
            ws_row = next(w for w in workspaces.list_workspaces() if w.id == ws_id)
            assert ws_row.max_monthly_rent_cny == 5000
            assert [m.content for m in memories.list_memories(ws_id)] == ["禁止隔断间"]

        # Turn 2: mixed intent -> only memory + budget cards, source limit stays temporary
        kernel.submit_message(
            ws_id,
            sess.id,
            client_request_id="k2",
            history_generation=v1.history_generation,
            text="记住尽量近地铁，以后月租上限固定改为4600，这次只查贝壳房源",
        )
        v2_c1 = _wait_settled(kernel, ws_id, sess.id)
        assert v2_c1.pending_approval is not None
        assert v2_c1.pending_approval.tool_name == RECORD
        assert v2_c1.pending_approval.preview == {
            "before": None,
            "after": {
                "content": "尽量近地铁",
                "category": "preference",
                "pinned": False,
                "source_kind": "agent",
            },
        }
        v2_c2 = _decide(
            kernel, ws_id, sess.id, v2_c1, client_request_id="k2_a1", decision="approve"
        )
        assert v2_c2.pending_approval is not None
        assert v2_c2.pending_approval.tool_name == UPDATE
        assert v2_c2.pending_approval.preview == {
            "before": {"max_monthly_rent_cny": 5000},
            "after": {"max_monthly_rent_cny": 4600},
        }
        v2_done = _decide(
            kernel, ws_id, sess.id, v2_c2, client_request_id="k2_a2", decision="approve"
        )
        assert v2_done.active_task is None and v2_done.pending_approval is None
        assert [c.tool_name for c in v2_done.approval_history] == [RECORD, UPDATE]
        t2_pf = json.loads(
            next(
                b.content
                for b in _tool_results(provider.requests[3])
                if b.tool_call_id == "c2_pf"
            )
        )
        assert t2_pf["applied_criteria"]["effective"]["max_monthly_rent_cny"] == 4600
        assert t2_pf["excluded"][0]["exclusion_reasons"][0]["code"] == "over_budget"

        # Turn 3a: edit preferences_text
        kernel.submit_message(
            ws_id,
            sess.id,
            client_request_id="k3a",
            history_generation=v2_done.history_generation,
            text="把工作区偏好备注改成不要临街",
        )
        v3a = _wait_settled(kernel, ws_id, sess.id)
        assert v3a.pending_approval is not None
        assert v3a.pending_approval.preview == {
            "before": {"preferences_text": ""},
            "after": {"preferences_text": "不要临街"},
        }
        v3a_done = _decide(
            kernel, ws_id, sess.id, v3a, client_request_id="k3a_app", decision="approve"
        )
        assert v3a_done.active_task is None

        # Turn 3b: simultaneous memory category/pin update + workspace lease_months update
        kernel.submit_message(
            ws_id,
            sess.id,
            client_request_id="k3b",
            history_generation=v3a_done.history_generation,
            text="把「尽量近地铁」改成个人事实并置顶，同时把长期租期改为6个月",
        )
        v3b_1 = _wait_settled(kernel, ws_id, sess.id)
        assert v3b_1.pending_approval is not None
        assert v3b_1.pending_approval.tool_name == RECORD
        assert v3b_1.pending_approval.preview == {
            "before": {
                "content": "尽量近地铁",
                "category": "preference",
                "pinned": False,
                "source_kind": "agent",
            },
            "after": {
                "content": "尽量近地铁",
                "category": "fact",
                "pinned": True,
                "source_kind": "agent",
            },
        }
        v3b_2 = _decide(
            kernel,
            ws_id,
            sess.id,
            v3b_1,
            client_request_id="k3b_a1",
            decision="approve",
        )
        assert v3b_2.pending_approval is not None
        assert v3b_2.pending_approval.tool_name == UPDATE
        assert v3b_2.pending_approval.preview == {
            "before": {"lease_months": 12},
            "after": {"lease_months": 6},
        }
        v3b_done = _decide(
            kernel,
            ws_id,
            sess.id,
            v3b_2,
            client_request_id="k3b_a2",
            decision="approve",
        )
        assert v3b_done.active_task is None

        # Turn 3c: clear preferences_text
        kernel.submit_message(
            ws_id,
            sess.id,
            client_request_id="k3c",
            history_generation=v3b_done.history_generation,
            text="把工作区偏好备注清空",
        )
        v3c = _wait_settled(kernel, ws_id, sess.id)
        assert v3c.pending_approval is not None
        assert v3c.pending_approval.preview == {
            "before": {"preferences_text": "不要临街"},
            "after": {"preferences_text": ""},
        }
        v3c_done = _decide(
            kernel, ws_id, sess.id, v3c, client_request_id="k3c_app", decision="approve"
        )
        assert v3c_done.active_task is None

        with use_database_settings(db, reject_v1=True):
            ws_map = {w.id: w for w in workspaces.list_workspaces()}
            ws_now = ws_map[ws_id]
            assert ws_now.max_monthly_rent_cny == 4600
            assert ws_now.lease_months == 6
            assert ws_now.preferences_text == ""
            mems_now = {m.content: m for m in memories.list_memories(ws_id)}
            assert set(mems_now) == {"尽量近地铁", "禁止隔断间"}
            assert mems_now["尽量近地铁"].category == "fact"
            assert mems_now["尽量近地铁"].pinned is True
            other_ws = next(w for wid, w in ws_map.items() if wid != ws_id)
            assert other_ws.max_monthly_rent_cny == 3200
            assert memories.list_memories(other_ws.id) == []
    finally:
        kernel.shutdown()


def test_s6_04_and_s6_03_outbound_boundaries_source_dedup_and_saved_markers(
    tmp_path: Path,
) -> None:
    """Counterexample for Round 80 S6-04 / S4-04 / S4-08 / S6-03 outbound info gaps."""
    provider = _CapturingScriptedProvider(
        [
            # Turn 1: workspace search with batch-exhausting exclude_ids vs non-exhausting exclude_ids
            ModelResponse(
                content=(
                    ToolCallBlock(
                        id="s_ws_partial",
                        name="search_listings",
                        arguments={
                            "scope": "workspace",
                            "max_monthly_rent_cny": 4700,
                            "exclude_ids": ["sz_a"],
                        },
                    ),
                    ToolCallBlock(
                        id="s_ws_exhausted",
                        name="search_listings",
                        arguments={
                            "scope": "workspace",
                            "max_monthly_rent_cny": 4700,
                            "exclude_ids": ["sz_a", "sz_b"],
                        },
                    ),
                    ToolCallBlock(
                        id="s_ws_mixed_over_budget",
                        name="search_listings",
                        arguments={
                            "scope": "workspace",
                            "max_monthly_rent_cny": 4700,
                            "exclude_ids": ["sz_a", "sz_b", "sz_pending"],
                        },
                    ),
                    ToolCallBlock(
                        id="s_ws_all_excluded",
                        name="search_listings",
                        arguments={
                            "scope": "workspace",
                            "max_monthly_rent_cny": 4700,
                            "exclude_ids": [
                                "sz_a",
                                "sz_b",
                                "sz_pending",
                                "sz_dushuhu_01",
                            ],
                        },
                    ),
                    ToolCallBlock(
                        id="s_pf_saved_mix",
                        name="search_listings",
                        arguments={"scope": "platform", "providers": ["beike"]},
                    ),
                    ToolCallBlock(
                        id="s_pf_page_empty",
                        name="search_listings",
                        arguments={
                            "scope": "platform",
                            "providers": ["beike"],
                            "exclude_ids": ["sz_dushuhu_01"],
                        },
                    ),
                    ToolCallBlock(
                        id="cmp_ws_mix",
                        name="compare_listings",
                        arguments={"scope": "workspace"},
                    ),
                ),
                stop_reason="tool_use",
                usage=_usage(),
                provider_model="capture",
            ),
            ModelResponse(
                content=(
                    TextBlock(
                        text="工作区换批已无其他新合格房源，可回指此前同来源同条件的星湖花园一居与独墅湖畔两居；星湖花园一居已测算通勤约20分钟，未测算项与未测平台不纳入最短排名，待补全项不承诺可租。"
                    ),
                ),
                stop_reason="stop",
                usage=_usage(),
                provider_model="capture",
            ),
        ]
    )
    db, kernel, ws_id = _build_kernel_env(
        tmp_path,
        provider,
        long_term_budget=5000,
        map_durations={"工业园区星湖街18号": 1200},
    )
    try:
        _seed_workspace_listing(
            db,
            ws_id,
            listing_id="sz_a",
            title="星湖花园一居",
            monthly_rent_cny=3900,
            min_lease_months=12,
            address="工业园区星湖街18号",
        )
        _seed_workspace_listing(
            db,
            ws_id,
            listing_id="sz_b",
            title="独墅湖畔两居",
            monthly_rent_cny=4600,
            min_lease_months=12,
            address="工业园区无路线路66号",
        )
        _seed_workspace_listing(
            db,
            ws_id,
            listing_id="sz_pending",
            title="园区待补全一居",
            monthly_rent_cny=3500,
            min_lease_months=None,
            address="工业园区星湖街88号",
        )
        with use_database_settings(db, reject_v1=True):
            listings.save_external_listing(
                listings.Listing(
                    id="sz_dushuhu_01",
                    title="独墅湖邻里舍",
                    city="苏州",
                    district="工业园区",
                    monthly_rent_cny=4800,
                    min_lease_months=12,
                    address="工业园区星湖街88号",
                    source_kind="external",
                    source_name="贝壳",
                    snapshot_date=date(2026, 12, 16),
                    external_source=listings.ExternalSource(
                        provider="beike",
                        reference="sz_dushuhu_01",
                        url=HttpUrl("https://example.invalid/suzhou/1"),
                        queried_at=datetime(2026, 12, 16, 6, 0, tzinfo=UTC),
                        rent_from_cny=4800,
                        rent_to_cny=4800,
                    ),
                ),
                workspace_id=ws_id,
            )

        sess = kernel.create_session(ws_id, "S6-04/03 出站边界")
        kernel.submit_message(
            ws_id,
            sess.id,
            client_request_id="ce_1",
            history_generation=0,
            text="只看工作区换一批并比较可比房源",
        )
        view = _wait_settled(kernel, ws_id, sess.id)
        assert view.active_task is None

        final_req = provider.requests[-1]
        sys_text = _text(final_req.messages[0])
        _assert_search_scope_guidance(sys_text)
        assert "换批去重耗尽" in sys_text
        assert "比较默认覆盖相关全部合格项" in sys_text
        assert "不把未测平台算进排名" in sys_text
        assert "不承诺可租" in sys_text
        assert "不重复建议保存" in sys_text

        tools_by_name = {t.name: t for t in final_req.tools}
        search_desc = tools_by_name["search_listings"].description
        compare_desc = tools_by_name["compare_listings"].description
        assert "最近明确来源" in search_desc and "不扩源" in search_desc
        assert "合格项" in compare_desc and "不编算" in compare_desc

        results_by_id = {
            b.tool_call_id: json.loads(b.content) for b in _tool_results(final_req)
        }
        # Non-exhausted batch still has match sz_b, so no exhaustion warning.
        assert not any(
            "无更多新合格项" in w for w in results_by_id["s_ws_partial"]["warnings"]
        )
        # Original s_ws_exhausted query leaves pending sz_pending and over-budget sz_dushuhu_01:
        # mixed counterexample must NOT trigger exhaustion or refer-back warning.
        mixed_pending = results_by_id["s_ws_exhausted"]
        assert [item["id"] for item in mixed_pending["pending_confirmation"]] == [
            "sz_pending"
        ]
        assert mixed_pending["empty_reason"] == "lease_unconfirmed"
        assert not any(
            "无更多新合格项" in w or "回指" in w for w in mixed_pending["warnings"]
        )
        # Mixed excluded + over-budget (0 pending, 0 matches) must NOT trigger exhaustion/refer-back.
        mixed_over_budget = results_by_id["s_ws_mixed_over_budget"]
        assert mixed_over_budget["pending_confirmation"] == []
        assert mixed_over_budget["empty_reason"] == "over_budget"
        assert not any(
            "无更多新合格项" in w or "回指" in w for w in mixed_over_budget["warnings"]
        )
        # True full-source exhaustion (including pending and saved external listing)
        # informs model with conditional refer-back wording only when history has qualified items.
        all_excluded = results_by_id["s_ws_all_excluded"]
        assert all_excluded["empty_reason"] == "all_excluded"
        assert all_excluded["stats"]["stats_scope"] == "full_source"
        assert all_excluded["matches"] == []
        assert all_excluded["pending_confirmation"] == []
        assert any(
            "无更多新合格项" in w
            and "回指" in w
            and "仅在历史" in w
            and "同来源同条件已展示合格项" in w
            for w in all_excluded["warnings"]
        )
        # Verify details and structured channels stay unchanged for all_excluded.
        direct_registry = ToolRegistry()
        direct_spec = register_search_tools(direct_registry, db_settings=db)
        assert direct_spec.contextual_handler is not None
        direct_res = direct_spec.contextual_handler(
            {
                "scope": "workspace",
                "max_monthly_rent_cny": 4700,
                "exclude_ids": ["sz_a", "sz_b", "sz_pending", "sz_dushuhu_01"],
            },
            ToolExecutionContext(
                scope_id=ws_id,
                session_id=sess.id,
                task_id="direct_check",
                history_generation=0,
                tool_call_id="direct_all_excluded",
                call_index=0,
                step_number=0,
                cancel_event=Event(),
                report_progress=lambda _k, _p: None,
            ),
        )
        assert direct_res.details is not None
        assert direct_res.structured is not None
        assert direct_res.details["empty_reason"] == "all_excluded"
        assert direct_res.details["matches"] == []
        assert not any(
            "无更多新合格项" in w
            for w in cast(list[str], direct_res.details["warnings"])
        )
        assert direct_res.structured["empty_reason"] == "all_excluded"
        assert direct_res.structured["match_ids"] == []
        assert direct_res.structured["pending_ids"] == []
        excluded_ids = set(cast(list[str], direct_res.structured["excluded_ids"]))
        assert len(excluded_ids) == 4
        assert {"sz_a", "sz_b", "sz_pending"}.issubset(excluded_ids)
        assert any(
            item.get("reference") == "sz_dushuhu_01"
            for item in cast(list[dict[str, Any]], direct_res.details["excluded"])
        )
        page = results_by_id["s_pf_page_empty"]
        assert page["stats"]["stats_scope"] == "query_page"
        assert page["stats"]["excluded_count"] == 1 and not page["matches"]
        assert not any("无更多新合格项" in w for w in page["warnings"])

        # Platform search marks items already saved in workspace so model does not suggest saving again.
        pf_matches = results_by_id["s_pf_saved_mix"]["matches"]
        assert len(pf_matches) == 1
        assert pf_matches[0]["already_in_workspace"] is True
        assert any(
            "already_in_workspace" in w
            for w in results_by_id["s_pf_saved_mix"]["warnings"]
        )

        # Workspace compare separates measured vs unmeasured qualified items and pending items.
        cmp_facts = results_by_id["cmp_ws_mix"]["comparison_facts"]
        assert cmp_facts["source_scope"] == "workspace"
        assert cmp_facts["candidates_already_in_workspace"] is True
        assert cmp_facts["page_qualified_commute_measured_ids"] == ["sz_a"]
        assert "sz_b" in cmp_facts["page_qualified_commute_unmeasured_ids"]
        assert cmp_facts["page_incomplete_ids"] == ["sz_pending"]
    finally:
        kernel.shutdown()


def _planned(*blocks: TextBlock | ToolCallBlock) -> ModelResponse:
    return ModelResponse(
        content=blocks,
        stop_reason="tool_use"
        if any(isinstance(b, ToolCallBlock) for b in blocks)
        else "stop",
        usage=_usage(),
        provider_model="capture",
    )


def _search(call_id: str, scope: str, **criteria: object) -> ToolCallBlock:
    return ToolCallBlock(
        id=call_id, name="search_listings", arguments={"scope": scope, **criteria}
    )


def _wire(request: ModelRequest) -> dict[str, object]:
    return build_body(
        request,
        model="offline",
        capabilities=ModelCapabilities(),
        stream=True,
        include_cache_key=False,
    )


@pytest.mark.parametrize(
    ("text", "keyword", "expected"),
    [
        ("希望安静些，先看看房", None, {"quiet", "metro", "plain"}),
        ("尽量找安静一点的", None, {"quiet", "metro", "plain"}),
        ("名称必须含安静两字", "安静", {"quiet"}),
        ("只找星湖地铁站附近的", "星湖地铁站", {"metro"}),
    ],
)
def test_search_keyword_contract_and_real_results(
    tmp_path: Path, text: str, keyword: str | None, expected: set[str]
) -> None:
    # The script controls the call; these checks cover the wire contract and actual filtering.
    criteria = {} if keyword is None else {"keyword": keyword}
    platform = _ChangingSuzhouPlatform()
    provider = _CapturingScriptedProvider(
        [
            _planned(
                _search("s", "workspace", **criteria),
                _search("p", "platform", providers=["beike"], **criteria),
            ),
            _planned(TextBlock(text="已查")),
        ]
    )
    db, kernel, ws_id = _build_kernel_env(tmp_path, provider, platform_search=platform)
    try:
        for lid, title in (
            ("quiet", "安静庭院"),
            ("metro", "星湖地铁站小居"),
            ("plain", "普通小居"),
        ):
            _seed_workspace_listing(
                db,
                ws_id,
                listing_id=lid,
                title=title,
                monthly_rent_cny=3900,
                min_lease_months=12,
                address=None,
            )
        session = kernel.create_session(ws_id, "关键词边界")
        kernel.submit_message(
            ws_id,
            session.id,
            client_request_id="keyword",
            history_generation=0,
            text=text,
        )
        assert _wait_settled(kernel, ws_id, session.id).pending_approval is None
        wire = _wire(provider.requests[0])
        instructions = str(wire["instructions"])
        search_tool = next(
            t
            for t in cast(list[dict[str, Any]], wire["tools"])
            if t["name"] == "search_listings"
        )
        keyword_description = search_tool["parameters"]["properties"]["keyword"][
            "description"
        ]
        _assert_search_scope_guidance(instructions)
        assert "明确" in keyword_description and "文本" in keyword_description
        assert "地铁" in keyword_description and "商圈" in keyword_description
        assert text in json.dumps(wire["input"], ensure_ascii=False)
        assert len(provider.requests) == 2 and len(platform.queries) == 1
        assert platform.queries[0].keyword == keyword
        results = {
            b.tool_call_id: json.loads(b.content)
            for b in _tool_results(provider.requests[-1])
        }
        result = results["s"]
        assert result["applied_criteria"]["effective"]["keyword"] == keyword
        assert {m["id"] for m in result["matches"]} == expected
        assert any("文本匹配" in w for w in result["warnings"]) == (keyword is not None)
        assert any("未作本地字面过滤" in w for w in results["p"]["warnings"]) == (
            keyword is not None
        )
        with use_database_settings(db, reject_v1=True):
            ws = next(w for w in workspaces.list_workspaces() if w.id == ws_id)
            assert ws.max_monthly_rent_cny == 5000 and ws.preferences_text == ""
            assert ws.listing_count == 3
    finally:
        kernel.shutdown()


class _ChangingSuzhouPlatform(_FakeSuzhouPlatform):
    def __init__(self) -> None:
        self.queries: list[ExternalSearchQuery] = []

    def iter_search(
        self, query: ExternalSearchQuery
    ) -> Iterator[ExternalSearchStarted | ExternalSourceResult | ExternalSearchResult]:
        self.queries.append(query)
        for event in super().iter_search(query):
            if query.max_monthly_rent_cny == 4000:
                if isinstance(event, ExternalSourceResult):
                    event = event.model_copy(
                        update={
                            "matches": [],
                            "status": event.status.model_copy(update={"count": 0}),
                        }
                    )
                elif isinstance(event, ExternalSearchResult):
                    event = event.model_copy(
                        update={
                            "matches": [],
                            "source_statuses": [
                                s.model_copy(update={"count": 0})
                                for s in event.source_statuses
                            ],
                        }
                    )
            yield event


def test_budget_clarification_preserves_scope_and_page_evidence(tmp_path: Path) -> None:
    platform = _ChangingSuzhouPlatform()
    provider = _CapturingScriptedProvider(
        [
            _planned(
                _search("w1", "workspace", max_monthly_rent_cny=5000),
                _search(
                    "p1", "platform", providers=["beike"], max_monthly_rent_cny=5000
                ),
            ),
            _planned(TextBlock(text="工作区和平台本页已查")),
            _planned(_search("w2", "workspace", max_monthly_rent_cny=4500)),
            _planned(TextBlock(text="临时按4500查工作区")),
            _planned(TextBlock(text="预算沿用4500还是恢复4000？")),
            _planned(_search("w3", "workspace", max_monthly_rent_cny=4500)),
            _planned(TextBlock(text="继续查工作区")),
            _planned(_search("w4", "workspace")),
            _planned(TextBlock(text="恢复工作区长期预算")),
            _planned(_search("p2", "platform", providers=["beike"])),
            _planned(TextBlock(text="旧报价4800超预算，本页未返回，当前在租待核实")),
            _planned(
                _search("w5", "workspace", max_monthly_rent_cny=5000),
                _search(
                    "p3", "platform", providers=["beike"], max_monthly_rent_cny=5000
                ),
            ),
            _planned(TextBlock(text="两路均已查")),
        ]
    )
    db, kernel, ws_id = _build_kernel_env(
        tmp_path, provider, long_term_budget=4000, platform_search=platform
    )
    try:
        _seed_workspace_listing(
            db,
            ws_id,
            listing_id="known",
            title="已核实小居",
            monthly_rent_cny=3900,
            min_lease_months=12,
            address=None,
        )
        with use_database_settings(db, reject_v1=True):
            viewings.record_availability(
                "known",
                viewings.ListingAvailabilityInput(
                    status="available", source_note="房东今日确认"
                ),
                workspace_id=ws_id,
            )
        session = kernel.create_session(ws_id, "范围和证据")
        for text in (
            "预算5000，工作区和贝壳都查",
            "现在只看工作区，临时按4500",
            "继续找房",
            "沿用刚才预算",
            "恢复原预算",
            "改查贝壳，按原预算",
            "这次工作区和贝壳都查，预算5000",
        ):
            kernel.submit_message(
                ws_id,
                session.id,
                client_request_id=text,
                history_generation=0,
                text=text,
            )
            settled = _wait_settled(kernel, ws_id, session.id)
            assert settled.active_task is None and settled.pending_approval is None
        requests = provider.requests
        assert len(requests) == 13
        instructions = str(_wire(requests[4])["instructions"])
        _assert_search_scope_guidance(instructions)
        ambig_facts = _workspace_facts(requests[4])
        assert ambig_facts["长期条件"]["max_monthly_rent_cny"] == 4000
        assert ambig_facts["上次搜索临时条件（仅供参考）"] == [
            {
                "来源": "工作区候选房源",
                "条件": {"max_monthly_rent_cny": 4500},
                "与当前长期条件不同的字段": ["max_monthly_rent_cny"],
            }
        ]
        assert "澄清" not in json.dumps(
            ambig_facts["上次搜索临时条件（仅供参考）"], ensure_ascii=False
        )
        assert "上次搜索临时条件（仅供参考）" not in _workspace_facts(requests[9])
        assert len(_tool_results(requests[4])) == len(_tool_results(requests[3]))
        assert [q.max_monthly_rent_cny for q in platform.queries] == [5000, 4000, 5000]
        results = {
            b.tool_call_id: json.loads(b.content) for b in _tool_results(requests[-1])
        }
        for call_id, budget in (("w2", 4500), ("w3", 4500), ("w4", 4000), ("p2", 4000)):
            assert (
                results[call_id]["applied_criteria"]["effective"][
                    "max_monthly_rent_cny"
                ]
                == budget
            )
        assert results["w1"]["matches"][0]["availability_status"] == "available"
        assert results["p1"]["matches"][0]["availability_status"] == "unknown"
        assert (
            results["p1"]["matches"][0]["monthly_rent_cny"]
            > results["p2"]["applied_criteria"]["effective"]["max_monthly_rent_cny"]
        )
        assert not results["p2"]["matches"]
        assert results["p2"]["stats"]["stats_scope"] == "query_page"
        assert any("未返回不证明" in w for w in results["p2"]["warnings"])
        assert any("旧报价" in w for w in results["p2"]["warnings"])
        assert not any("未返回不证明" in w for w in results["w4"]["warnings"])
        assert (
            results["w5"]["scope"] == "workspace"
            and results["p3"]["scope"] == "platform"
        )
        with (
            use_database_settings(db, reject_v1=True),
            connect() as conn,
            conn.cursor() as cur,
        ):
            ws = next(w for w in workspaces.list_workspaces() if w.id == ws_id)
            assert ws.max_monthly_rent_cny == 4000 and ws.listing_count == 1
            assert [m.content for m in memories._read_memories(cur, ws_id)] == [
                "禁止隔断间"
            ]
            cur.execute("SELECT COUNT(*) AS n FROM viewing_appointments")
            assert cur.fetchall()[0]["n"] == 0
    finally:
        kernel.shutdown()


def test_deambiguated_temp_dual_soft_pref_and_explicit_long_term_workspace_only(
    tmp_path: Path,
) -> None:
    """Contrast outbound wire constraints and DB state for two de-ambiguated intents.

    Scripted provider calls verify outbound prompt/tool contracts and DB persistence;
    they do not by themselves prove live model tool-selection behavior.
    """
    platform = _ChangingSuzhouPlatform()
    provider = _CapturingScriptedProvider(
        [
            _planned(
                _search("d1_ws", "workspace", max_monthly_rent_cny=5000),
                _search(
                    "d1_pf", "platform", providers=["beike"], max_monthly_rent_cny=5000
                ),
            ),
            _planned(
                TextBlock(
                    text="已先按 5000 元查工作区与贝壳（安静偏好待核实）；是否将 5000 元设为长期默认？"
                )
            ),
            _planned(
                ToolCallBlock(
                    id="d2_pref",
                    name=UPDATE,
                    arguments={"max_monthly_rent_cny": 4500},
                ),
                _search("d2_ws", "workspace"),
            ),
            _planned(
                TextBlock(text="已将长期月租上限设为 4500 元，并仅查工作区房源。")
            ),
        ]
    )
    db, kernel, ws_id = _build_kernel_env(
        tmp_path, provider, long_term_budget=4000, platform_search=platform
    )
    try:
        _seed_workspace_listing(
            db,
            ws_id,
            listing_id="sz_fit",
            title="园区星海小居",
            monthly_rent_cny=4300,
            min_lease_months=12,
            address="工业园区星海街2号",
        )
        sess = kernel.create_session(ws_id, "两案去歧义对照")

        # Contrast 1: unclear long-term intent + soft preference + explicit dual-source -> search first, no write
        kernel.submit_message(
            ws_id,
            sess.id,
            client_request_id="da_1",
            history_generation=0,
            text="预算改成 5000，优先安静，同时查工作区和贝壳房源",
        )
        v1 = _wait_settled(kernel, ws_id, sess.id)
        assert v1.active_task is None and v1.pending_approval is None
        wire0 = _wire(provider.requests[0])
        _assert_search_scope_guidance(str(wire0["instructions"]))
        assert "预算改成 5000，优先安静，同时查工作区和贝壳房源" in json.dumps(
            wire0["input"], ensure_ascii=False
        )
        t1_tools = {
            b.tool_call_id: json.loads(b.content)
            for b in _tool_results(provider.requests[1])
        }
        assert [m["id"] for m in t1_tools["d1_ws"]["matches"]] == ["sz_fit"]
        assert (
            t1_tools["d1_ws"]["applied_criteria"]["effective"]["max_monthly_rent_cny"]
            == 5000
        )
        assert t1_tools["d1_ws"]["applied_criteria"]["effective"]["keyword"] is None
        assert [m["id"] for m in t1_tools["d1_pf"]["matches"]] == ["sz_dushuhu_01"]
        assert (
            t1_tools["d1_pf"]["applied_criteria"]["effective"]["max_monthly_rent_cny"]
            == 5000
        )
        assert [q.keyword for q in platform.queries] == [None]
        with use_database_settings(db, reject_v1=True):
            ws_mid = next(w for w in workspaces.list_workspaces() if w.id == ws_id)
            assert ws_mid.max_monthly_rent_cny == 4000
            assert [m.content for m in memories.list_memories(ws_id)] == ["禁止隔断间"]

        # Contrast 2: explicit permanent budget + one-time workspace-only search -> no field spill or source expansion
        turn2_text = "把默认月租上限改为4500元，批准后这次只查工作区"
        kernel.submit_message(
            ws_id,
            sess.id,
            client_request_id="da_2",
            history_generation=v1.history_generation,
            text=turn2_text,
        )
        v2_pending = _wait_settled(kernel, ws_id, sess.id)
        wire2 = _wire(provider.requests[2])
        _assert_search_scope_guidance(str(wire2["instructions"]))
        assert turn2_text in json.dumps(wire2["input"], ensure_ascii=False)
        assert v2_pending.pending_approval is not None
        assert v2_pending.pending_approval.tool_name == UPDATE
        assert v2_pending.pending_approval.preview == {
            "before": {"max_monthly_rent_cny": 4000},
            "after": {"max_monthly_rent_cny": 4500},
        }
        v2_done = _decide(
            kernel,
            ws_id,
            sess.id,
            v2_pending,
            client_request_id="da_2_ok",
            decision="approve",
        )
        assert v2_done.active_task is None and v2_done.pending_approval is None
        assert [c.tool_name for c in v2_done.approval_history] == [UPDATE]
        assert len(provider.requests) == 4
        assert len(platform.queries) == 1
        d2_ws = json.loads(
            next(
                b.content
                for b in _tool_results(provider.requests[-1])
                if b.tool_call_id == "d2_ws"
            )
        )
        assert d2_ws["scope"] == "workspace"
        assert d2_ws["applied_criteria"]["effective"]["max_monthly_rent_cny"] == 4500
        with use_database_settings(db, reject_v1=True):
            ws_end = next(w for w in workspaces.list_workspaces() if w.id == ws_id)
            assert ws_end.max_monthly_rent_cny == 4500
            assert ws_end.lease_months == 12
            assert ws_end.preferences_text == ""
            assert [m.content for m in memories.list_memories(ws_id)] == ["禁止隔断间"]
    finally:
        kernel.shutdown()


@pytest.mark.parametrize(
    (
        "field_name",
        "temp_prompt",
        "ambig_prompt",
        "clarify_prompt",
        "question_text",
        "temp_args",
        "expected_ids",
    ),
    [
        (
            "max_monthly_rent_cny",
            "这次只看工作区，临时按4500找",
            "继续按刚才范围找房",
            "沿用4500",
            "预算沿用刚才的 4500 元还是恢复工作区默认的 4000 元？",
            {"max_monthly_rent_cny": 4500},
            ["sz_short", "sz_long_fit", "sz_long"],
        ),
        (
            "lease_months",
            "这次只看工作区，按6个月短租找",
            "继续按刚才范围找房",
            "沿用6个月",
            "租期继续按刚才临时的 6 个月还是恢复工作区默认的 12 个月？",
            {"lease_months": 6},
            ["sz_short"],
        ),
    ],
    ids=["budget_ambiguity", "non_budget_lease_ambiguity"],
)
def test_non_budget_and_budget_clarification_preserve_recent_source_without_fallback(
    tmp_path: Path,
    field_name: str,
    temp_prompt: str,
    ambig_prompt: str,
    clarify_prompt: str,
    question_text: str,
    temp_args: dict[str, int],
    expected_ids: list[str],
) -> None:
    """Contrast outbound wire instructions & source continuity across budget and non-budget clarifications.

    Scripted provider calls test outbound constraints, tool scoping, and DB state;
    live model adherence is evaluated separately.
    """
    platform = _ChangingSuzhouPlatform()
    provider = _CapturingScriptedProvider(
        [
            _planned(
                _search("e1_ws", "workspace", max_monthly_rent_cny=5000),
                _search(
                    "e1_pf", "platform", providers=["beike"], max_monthly_rent_cny=5000
                ),
            ),
            _planned(TextBlock(text="已查工作区与贝壳。")),
            _planned(_search("e2_ws", "workspace", **temp_args)),
            _planned(TextBlock(text="已按临时条件仅查工作区。")),
            _planned(TextBlock(text=question_text)),
            _planned(_search("e4_ws", "workspace", **temp_args)),
            _planned(TextBlock(text="已按明确条件继续仅查工作区。")),
        ]
    )
    db, kernel, ws_id = _build_kernel_env(
        tmp_path, provider, long_term_budget=4000, platform_search=platform
    )
    try:
        _seed_workspace_listing(
            db,
            ws_id,
            listing_id="sz_short",
            title="园区短租小居",
            monthly_rent_cny=3900,
            min_lease_months=6,
            address="工业园区星湖街1号",
        )
        _seed_workspace_listing(
            db,
            ws_id,
            listing_id="sz_long_fit",
            title="园区平价长租一居",
            monthly_rent_cny=3950,
            min_lease_months=12,
            address="工业园区星海街1号",
        )
        _seed_workspace_listing(
            db,
            ws_id,
            listing_id="sz_long",
            title="园区长租一居",
            monthly_rent_cny=4300,
            min_lease_months=12,
            address="工业园区星海街2号",
        )
        sess = kernel.create_session(ws_id, "非预算与预算澄清对照")
        gen = 0
        for cid, msg_text in (
            ("nb_1", "预算5000，工作区和贝壳都查"),
            ("nb_2", temp_prompt),
            ("nb_3", ambig_prompt),
            ("nb_4", clarify_prompt),
        ):
            kernel.submit_message(
                ws_id,
                sess.id,
                client_request_id=cid,
                history_generation=gen,
                text=msg_text,
            )
            settled = _wait_settled(kernel, ws_id, sess.id)
            assert settled.active_task is None and settled.pending_approval is None
            gen = settled.history_generation

        ambig_wire = _wire(provider.requests[4])
        _assert_search_scope_guidance(str(ambig_wire["instructions"]))
        ambig_facts = _workspace_facts(provider.requests[4])
        assert ambig_facts["上次搜索临时条件（仅供参考）"] == [
            {
                "来源": "工作区候选房源",
                "条件": temp_args,
                "与当前长期条件不同的字段": [field_name],
            }
        ]

        # Ambiguous turn runs zero searches; follow-up stays on recent workspace without falling back to dual-source.
        assert len(_tool_results(provider.requests[4])) == len(
            _tool_results(provider.requests[3])
        )
        assert len(platform.queries) == 1
        final_ws = json.loads(
            next(
                b.content
                for b in _tool_results(provider.requests[-1])
                if b.tool_call_id == "e4_ws"
            )
        )
        assert final_ws["scope"] == "workspace"
        assert (
            final_ws["applied_criteria"]["effective"][field_name]
            == temp_args[field_name]
        )
        assert [m["id"] for m in final_ws["matches"]] == expected_ids
        if field_name == "lease_months":
            excluded = {
                e["id"]: e["exclusion_reasons"][0]["code"] for e in final_ws["excluded"]
            }
            assert excluded["sz_long_fit"] == "lease_too_short"
        with use_database_settings(db, reject_v1=True):
            ws_now = next(w for w in workspaces.list_workspaces() if w.id == ws_id)
            assert ws_now.max_monthly_rent_cny == 4000
            assert ws_now.lease_months == 12
    finally:
        kernel.shutdown()
