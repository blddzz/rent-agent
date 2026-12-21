"""Standalone offline V2 test application launcher for manual/Playwright verification.

Usage (from backend/):
    uv run --locked python -m tests.support.v2_test_app --host 127.0.0.1 --port 8012 --scenario slow-stream --delay-ms 120
"""

import argparse
import json
import re
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from app.agent_core import Dispatcher
from app.db import use_database_settings
from app.integrations.embeddings import EmbeddingClient
from app.integrations.maps import DemoMap
from app.llm import (
    ModelProtocolError,
    ModelRequest,
    TextBlock,
    TokenUsage,
    ToolCallBlock,
    ToolResultBlock,
)
from app.rental import documents, listings, workspaces
from app.rental.candidate_facts import CandidateFactsService, VerificationFact
from app.rental_agent.approval_setup import build_write_policy
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.db_init import initialize_v2_database
from app.rental_agent.vectors import (
    V2DocumentParser,
    V2VectorSettings,
    V2WorkspaceDocumentIndexPort,
)
from app.v2_main import create_v2_app
from tests.support.offline_v2 import (
    OfflineParallelPlatformSearch,
    make_local_embedding_client,
)
from tests.support.scripted_model import ScriptedModelProvider, ScriptedStep

_SAMPLE_HZ_DOC_TITLE = "示例·杭州云溪合同"
_SAMPLE_HZ_DOC_CONTENT = (
    "# 费用与押金\n示例脱敏合同：月租物业费由租客按实际账单承担，押金为一个月租金。"
)
_SAMPLE_BJ_DOC_TITLE = "示例·北京星河合同"
_SAMPLE_BJ_DOC_CONTENT = (
    "# 押金条款\n示例脱敏合同：乙方支付两个月租金作为押金，退租前三十日书面通知。"
)


class OfflineRentUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    monthly_rent_cny: int = Field(gt=0, le=2_000_000)


def _last_user_text(request: ModelRequest) -> str:
    for msg in reversed(request.messages):
        if msg.role == "user":
            text = "".join(
                block.text for block in msg.content if isinstance(block, TextBlock)
            )
            if not text.startswith("【最新动态工作区】"):
                return text
    return ""


def _current_turn_tool_results(request: ModelRequest) -> list[ToolResultBlock]:
    collected: list[ToolResultBlock] = []
    for msg in reversed(request.messages):
        if msg.role == "user":
            text = "".join(
                block.text for block in msg.content if isinstance(block, TextBlock)
            )
            if not text.startswith("【最新动态工作区】"):
                break
        if msg.role == "tool":
            collected.extend(
                block for block in msg.content if isinstance(block, ToolResultBlock)
            )
    collected.reverse()
    return collected


def _scripted_evidence_reply(request: ModelRequest) -> ScriptedStep:
    raw = "".join(
        block.text
        for msg in reversed(request.messages)
        if msg.role == "user"
        for block in msg.content
        if isinstance(block, TextBlock)
    )
    try:
        payload = json.loads(raw)
    except ValueError:
        payload = {}
    evidence = payload.get("evidence") if isinstance(payload, dict) else None
    ev_ids = [
        item["id"]
        for item in (evidence if isinstance(evidence, list) else [])
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    ]
    doc_ids = [eid for eid in ev_ids if eid.startswith("doc-")]
    official_ids = [eid for eid in ev_ids if not eid.startswith("doc-")]
    selected = (doc_ids[:1] + official_ids[:1]) or ev_ids[:1]
    region = payload.get("region") if isinstance(payload, dict) else None
    reply = {
        "answer": (
            f"离线脚本综合核对（适用地区：{region or '全国'}）："
            f"已引用 {len(selected)} 条证据片段供核对。"
            if selected
            else "现有离线资料不足以回答该问题。"
        ),
        "citations": selected,
        "insufficient": not bool(selected),
    }
    return ScriptedStep(
        chunks=(json.dumps(reply, ensure_ascii=False),),
        stop_reason="stop",
        usage=TokenUsage(input_tokens=48, output_tokens=24, total_tokens=72),
    )


def _seed_parallel_search_workspace(
    db_settings: V2DatabaseSettings,
    chroma_path: Path,
    embedding_client: EmbeddingClient,
) -> None:
    active_db = db_settings.to_database_settings()
    parser = V2DocumentParser()
    index_port = V2WorkspaceDocumentIndexPort(
        chroma_path, embedding_client=embedding_client
    )
    with use_database_settings(active_db, reject_v1=True):
        initialize_v2_database(db_settings)
        existing = workspaces.list_workspaces()
        default_ws = next((w for w in existing if w.id == "default"), None)
        if default_ws is not None and not default_ws.city:
            workspaces.update_workspace(
                "default",
                workspaces.WorkspaceUpdate(
                    city="杭州",
                    max_monthly_rent_cny=4500,
                    lease_months=6,
                    destination_address="杭州东站",
                ),
            )
        if not documents.list_documents("default"):
            documents.import_text_document(
                "default",
                _SAMPLE_HZ_DOC_TITLE,
                "contract",
                _SAMPLE_HZ_DOC_CONTENT,
                parser=parser,
                index_port=index_port,
            )
        second_ws = next((w for w in existing if w.id != "default"), None)
        if second_ws is None:
            second_ws = workspaces.create_workspace(
                workspaces.WorkspaceCreate(
                    name="示例·北京核验工作区",
                    city="北京",
                    max_monthly_rent_cny=5000,
                    lease_months=12,
                    destination_address="国贸",
                )
            )
        if not documents.list_documents(second_ws.id):
            documents.import_text_document(
                second_ws.id,
                _SAMPLE_BJ_DOC_TITLE,
                "contract",
                _SAMPLE_BJ_DOC_CONTENT,
                parser=parser,
                index_port=index_port,
            )


def _seed_viewings_workspace(
    db_settings: V2DatabaseSettings,
    platform_search: OfflineParallelPlatformSearch,
) -> None:
    active_db = db_settings.to_database_settings()
    with use_database_settings(active_db, reject_v1=True):
        initialize_v2_database(db_settings)
        default_ws = next(
            (w for w in workspaces.list_workspaces() if w.id == "default"), None
        )
        if default_ws is None or not default_ws.city:
            workspaces.update_workspace(
                "default",
                workspaces.WorkspaceUpdate(
                    city="杭州",
                    max_monthly_rent_cny=4500,
                    lease_months=6,
                    destination_address="杭州东站",
                ),
            )
        for offer in platform_search.test_offers():
            listings.save_external_listing(offer, workspace_id="default")


def _seed_task_commands_workspace(db_settings: V2DatabaseSettings) -> None:
    with use_database_settings(db_settings.to_database_settings(), reject_v1=True):
        initialize_v2_database(db_settings)
        workspaces.update_workspace(
            "default",
            workspaces.WorkspaceUpdate(
                city="杭州", max_monthly_rent_cny=4500, lease_months=6
            ),
        )
        # Deliberately insert out of price order to verify the search result ordering.
        for title, district, rent in (
            ("示例·滨江乙", "滨江区", 4100),
            ("示例·西湖", "西湖区", 4000),
            ("示例·滨江甲", "滨江区", 3800),
        ):
            listings.import_listing(
                listings.ListingInput(
                    title=title,
                    city="杭州",
                    district=district,
                    monthly_rent_cny=rent,
                    min_lease_months=6,
                )
            )


def build_scenario_provider(
    scenario: str,
    *,
    delay_seconds: float,
    platform_search: OfflineParallelPlatformSearch | None = None,
) -> ScriptedModelProvider | None:
    if scenario in ("unconfigured", "viewings-unconfigured"):
        return None

    def handler(request: ModelRequest, _index: int) -> ScriptedStep:
        if not request.tools:
            return _scripted_evidence_reply(request)
        text = _last_user_text(request)
        if scenario == "task-commands":
            revision = "预算维持" in text and "只看滨江" in text
            if text in ("只看滨江", "按租金排序") or revision:
                requested: set[str] = set()
                for msg in reversed(request.messages):
                    if msg.role != "user":
                        continue
                    user_text = "".join(
                        block.text
                        for block in msg.content
                        if isinstance(block, TextBlock)
                    )
                    if user_text.startswith("【最新动态工作区】"):
                        continue
                    if user_text not in ("只看滨江", "按租金排序") and not (
                        "预算维持" in user_text and "只看滨江" in user_text
                    ):
                        break
                    requested.add(user_text)
                sorted_by_rent = "按租金排序" in requested
                results = _current_turn_tool_results(request)
                search_result = next(
                    (
                        item
                        for item in reversed(results)
                        if item.name == "search_listings"
                    ),
                    None,
                )
                if search_result is None:
                    return ScriptedStep(
                        tool_calls=(
                            ToolCallBlock(
                                id=f"task_search_{_index}",
                                name="search_listings",
                                arguments={
                                    "scope": "workspace",
                                    "district": "滨江",
                                    "sort_by": "rent_asc"
                                    if sorted_by_rent
                                    else "default",
                                },
                            ),
                        ),
                        stop_reason="tool_use",
                        delay_seconds=delay_seconds,
                    )
                if search_result.is_error:
                    return ScriptedStep(chunks=("离线查询失败，请核对工具结果。",))
                payload = json.loads(search_result.content)
                matches = payload.get("matches", [])
                rents = "、".join(str(item["monthly_rent_cny"]) for item in matches)
                sort_note = "，按租金升序排列" if sorted_by_rent else ""
                reply = (
                    f"{'已按修改要求保留预算并限定滨江' if revision else '已限定滨江'}{sort_note}。"
                    f"找到 {len(matches)} 套，月租：{rents or '无'}。"
                )
                return ScriptedStep(chunks=(reply,), delay_seconds=delay_seconds)
            if "预算" not in text and "[审批]" not in text:
                # A long stream leaves time to submit multiple commands in the UI.
                reply = (
                    "我会先检查工作区中已经保存的候选房源，核对城市、预算、租期和在租信息。"
                    "接下来会逐项整理匹配结果，列出已知费用和缺失信息，并说明每套房源的筛选依据。"
                    "在整理期间可以继续补充区域或排序要求，我会在当前步骤结束后按提交顺序处理。"
                    "每项补充都会保存在会话中，处理完成后可以查看查询结果和对应的筛选条件。"
                )
                return ScriptedStep(
                    chunks=tuple(reply[i : i + 3] for i in range(0, len(reply), 3)),
                    delay_seconds=delay_seconds,
                )
        if scenario == "viewings-flow":
            turn_tools = _current_turn_tool_results(request)
            if turn_tools:
                last_tool = turn_tools[-1]
                if last_tool.name == "list_viewings":
                    return ScriptedStep(
                        chunks=(f"已核对当前看房日程：{last_tool.content}",),
                        delay_seconds=delay_seconds,
                    )
                if any(
                    block.name == "manage_viewing"
                    and (
                        block.is_error
                        or "skipped" in block.content
                        or "rejected" in block.content
                        or "跳过" in block.content
                        or "拒绝" in block.content
                    )
                    for block in turn_tools
                ):
                    return ScriptedStep(
                        tool_calls=(
                            ToolCallBlock(
                                id=f"list_viewings_after_rejection_{_index}",
                                name="list_viewings",
                                arguments={},
                            ),
                        ),
                        stop_reason="tool_use",
                        delay_seconds=delay_seconds,
                    )
                if last_tool.name == "search_listings":
                    return ScriptedStep(
                        chunks=(
                            "平台搜索已完成。请从搜索结果卡勾选要保存的房源；"
                            "我只会按提交的 snapshot_id 建立保存审批。",
                        ),
                        delay_seconds=delay_seconds,
                    )
                if last_tool.name == "save_external_candidate":
                    return ScriptedStep(
                        chunks=(f"已处理所选房源保存结果：{last_tool.content}",),
                        delay_seconds=delay_seconds,
                    )
                if last_tool.name == "compare_listings":
                    return ScriptedStep(
                        chunks=(f"已完成所选候选房源比较：{last_tool.content}",),
                        delay_seconds=delay_seconds,
                    )
                return ScriptedStep(
                    chunks=(f"已处理离线看房工具结果：{last_tool.content}",),
                    delay_seconds=delay_seconds,
                )

            selected_snapshot_ids = list(
                dict.fromkeys(
                    re.findall(r"snapshot_id\s*[=:：]\s*([0-9a-f]{64})", text)
                )
            )
            if selected_snapshot_ids:
                return ScriptedStep(
                    tool_calls=(
                        ToolCallBlock(
                            id=f"save_selected_{_index}",
                            name="save_external_candidate",
                            arguments={"snapshot_ids": selected_snapshot_ids},
                        ),
                    ),
                    stop_reason="tool_use",
                    delay_seconds=delay_seconds,
                )
            if "[比较候选]" in text:
                ids_match = re.search(r"listing_ids\s*[=:：]\s*([0-9a-fA-F,-]+)", text)
                listing_ids = (
                    [item for item in ids_match.group(1).split(",") if item]
                    if ids_match
                    else []
                )
                if len(listing_ids) >= 2:
                    return ScriptedStep(
                        tool_calls=(
                            ToolCallBlock(
                                id=f"compare_saved_{_index}",
                                name="compare_listings",
                                arguments={"listing_ids": listing_ids},
                            ),
                        ),
                        stop_reason="tool_use",
                        delay_seconds=delay_seconds,
                    )
            if "[批量约看]" in text:
                ids_match = re.search(r"listing_ids\s*[=:：]\s*([0-9a-fA-F,-]+)", text)
                time_match = re.search(
                    r"时间\s*[=:：]\s*(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:?\d{2}|Z)?)",
                    text,
                )
                listing_ids = (
                    [item for item in ids_match.group(1).split(",") if item]
                    if ids_match
                    else []
                )
                if len(listing_ids) == 2 and len(set(listing_ids)) == 2 and time_match:
                    first_start = datetime.fromisoformat(
                        time_match.group(1).replace(" ", "T")
                    )
                    calls = []
                    for call_index, listing_id in enumerate(listing_ids):
                        starts_at = first_start + timedelta(hours=2 * call_index)
                        calls.append(
                            ToolCallBlock(
                                id=f"batch_viewing_{_index}_{call_index}",
                                name="manage_viewing",
                                arguments={
                                    "operation": "create",
                                    "listing_ref": listing_id,
                                    "slot": {
                                        "starts_at": starts_at.isoformat(),
                                        "ends_at": (
                                            starts_at + timedelta(minutes=60)
                                        ).isoformat(),
                                        "travel_buffer_minutes": 30,
                                    },
                                },
                            )
                        )
                    return ScriptedStep(
                        tool_calls=tuple(calls),
                        stop_reason="tool_use",
                        delay_seconds=delay_seconds,
                    )
            if "[看房列表]" in text:
                return ScriptedStep(
                    tool_calls=(
                        ToolCallBlock(
                            id=f"list_viewings_{_index}",
                            name="list_viewings",
                            arguments={},
                        ),
                    ),
                    stop_reason="tool_use",
                    delay_seconds=delay_seconds,
                )
            if "[看房新建]" in text or "[看房改期]" in text:
                match = re.search(
                    r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:?\d{2}|Z)?)",
                    text,
                )
                if match:
                    starts_at = datetime.fromisoformat(match.group(1).replace(" ", "T"))
                    if "[看房新建]" in text:
                        title_match = re.search(
                            r"标题\s*[=:：]\s*(.*?)(?=\s+时间\s*[=:：]|[;；\n]|$)",
                            text,
                        )
                        listing_ref = (
                            title_match.group(1).strip()
                            if title_match
                            else "示例·滨江地铁精装一居"
                        )
                        operation = "create"
                        arguments = {"listing_ref": listing_ref}
                    else:
                        appointment_match = re.search(r"预约\s*[=:：]\s*([\w-]+)", text)
                        operation = "reschedule"
                        arguments = (
                            {"appointment_id": appointment_match.group(1)}
                            if appointment_match
                            else {}
                        )
                    if arguments:
                        arguments.update(
                            {
                                "operation": operation,
                                "slot": {
                                    "starts_at": starts_at.isoformat(),
                                    "ends_at": (
                                        starts_at + timedelta(minutes=60)
                                    ).isoformat(),
                                    "travel_buffer_minutes": 30,
                                },
                            }
                        )
                        return ScriptedStep(
                            tool_calls=(
                                ToolCallBlock(
                                    id=f"viewing_{_index}",
                                    name="manage_viewing",
                                    arguments=arguments,
                                ),
                            ),
                            stop_reason="tool_use",
                            delay_seconds=delay_seconds,
                        )
            if "[看房取消]" in text:
                appointment_match = re.search(r"预约\s*[=:：]\s*([\w-]+)", text)
                if appointment_match:
                    return ScriptedStep(
                        tool_calls=(
                            ToolCallBlock(
                                id=f"cancel_viewing_{_index}",
                                name="manage_viewing",
                                arguments={
                                    "operation": "cancel",
                                    "appointment_id": appointment_match.group(1),
                                },
                            ),
                        ),
                        stop_reason="tool_use",
                        delay_seconds=delay_seconds,
                    )
            return ScriptedStep(
                tool_calls=(
                    ToolCallBlock(
                        id=f"search_platform_{_index}",
                        name="search_listings",
                        arguments={"scope": "platform"},
                    ),
                ),
                stop_reason="tool_use",
                delay_seconds=delay_seconds,
            )

        if scenario in ("listing-save", "listing-partial"):
            turn_tools = _current_turn_tool_results(request)
            save_results = [
                block for block in turn_tools if block.name == "save_external_candidate"
            ]
            if save_results:
                return ScriptedStep(
                    chunks=(f"已处理批量保存结果：{save_results[-1].content}",),
                    stop_reason="stop",
                    delay_seconds=delay_seconds,
                )
            selected_ids = list(
                dict.fromkeys(re.findall(r"snapshot_id\s*:\s*([0-9a-f]{64})", text))
            )
            if selected_ids:
                return ScriptedStep(
                    tool_calls=(
                        ToolCallBlock(
                            id=f"save_selected_{_index}",
                            name="save_external_candidate",
                            arguments={"snapshot_ids": selected_ids},
                        ),
                    ),
                    stop_reason="tool_use",
                    delay_seconds=delay_seconds,
                )
            if not turn_tools:
                if "[batch]" not in text and "保存全部" not in text:
                    return ScriptedStep(
                        tool_calls=(
                            ToolCallBlock(
                                id=f"search_plat_{_index}",
                                name="search_listings",
                                arguments={"scope": "platform"},
                            ),
                        ),
                        stop_reason="tool_use",
                        delay_seconds=delay_seconds,
                    )
                return ScriptedStep(
                    tool_calls=(
                        ToolCallBlock(
                            id=f"search_plat_{_index}",
                            name="search_listings",
                            arguments={"scope": "platform"},
                        ),
                    ),
                    stop_reason="tool_use",
                    delay_seconds=delay_seconds,
                )
            search_payload = json.loads(turn_tools[-1].content)
            candidates = [
                *search_payload.get("matches", []),
                *search_payload.get("pending_confirmation", []),
            ]
            sids = [
                item["snapshot_id"]
                for item in candidates
                if isinstance(item, dict) and isinstance(item.get("snapshot_id"), str)
            ]
            if not sids:
                return ScriptedStep(
                    chunks=("没有可提案的精确房源快照，请重新搜索并勾选。",),
                    delay_seconds=delay_seconds,
                )
            wants_batch = (
                "[batch]" in text
                or "保存全部" in text
                or (scenario == "listing-partial" and "批量保存" in text)
            )
            if not wants_batch:
                return ScriptedStep(
                    chunks=(
                        "搜索已完成。请在搜索结果卡勾选要保存的房源；我会只按所选 snapshot_id 生成审批。",
                    ),
                    delay_seconds=delay_seconds,
                )
            calls: list[ToolCallBlock] = [
                ToolCallBlock(
                    id=f"save_batch_{_index}",
                    name="save_external_candidate",
                    arguments={"snapshot_ids": sids},
                )
            ]
            if (
                scenario == "listing-partial"
                or "[batch]" in text
                or "[followup]" in text
            ):
                calls.append(
                    ToolCallBlock(
                        id=f"followup_ws_{_index}",
                        name="search_listings",
                        arguments={"scope": "workspace"},
                    )
                )
            return ScriptedStep(
                tool_calls=tuple(calls),
                stop_reason="tool_use",
                delay_seconds=delay_seconds,
            )
        if scenario == "viewings":
            if _current_turn_tool_results(request):
                return ScriptedStep(
                    chunks=("已读取看房日程，请核对页面中的当前预约与待处理草稿。",),
                    delay_seconds=delay_seconds,
                )
            if "[看房列表]" in text:
                return ScriptedStep(
                    tool_calls=(
                        ToolCallBlock(
                            id=f"list_viewings_{_index}",
                            name="list_viewings",
                            arguments={},
                        ),
                    ),
                    stop_reason="tool_use",
                    delay_seconds=delay_seconds,
                )
            match = re.search(
                r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:?\d{2}|Z)?)",
                text,
            )
            if "[看房新建]" in text and match:
                starts_at = datetime.fromisoformat(match.group(1).replace(" ", "T"))
                ends_at = starts_at + timedelta(minutes=60)
                title_match = re.search(
                    r"标题\s*[=:：]\s*(.*?)(?=\s+时间\s*[=:：]|[;；\n]|$)",
                    text,
                )
                listing_ref = (
                    title_match.group(1).strip()
                    if title_match
                    else "示例·滨江地铁精装一居"
                )
                return ScriptedStep(
                    tool_calls=(
                        ToolCallBlock(
                            id=f"create_viewing_{_index}",
                            name="manage_viewing",
                            arguments={
                                "operation": "create",
                                "listing_ref": listing_ref,
                                "slot": {
                                    "starts_at": starts_at.isoformat(),
                                    "ends_at": ends_at.isoformat(),
                                    "travel_buffer_minutes": 30,
                                },
                            },
                        ),
                    ),
                    stop_reason="tool_use",
                    delay_seconds=delay_seconds,
                )
            if "[看房改期]" in text and match:
                appointment_match = re.search(r"预约\s*[=:：]\s*([\w-]+)", text)
                if appointment_match:
                    starts_at = datetime.fromisoformat(match.group(1).replace(" ", "T"))
                    return ScriptedStep(
                        tool_calls=(
                            ToolCallBlock(
                                id=f"reschedule_viewing_{_index}",
                                name="manage_viewing",
                                arguments={
                                    "operation": "reschedule",
                                    "appointment_id": appointment_match.group(1),
                                    "slot": {
                                        "starts_at": starts_at.isoformat(),
                                        "ends_at": (
                                            starts_at + timedelta(minutes=60)
                                        ).isoformat(),
                                        "travel_buffer_minutes": 30,
                                    },
                                },
                            ),
                        ),
                        stop_reason="tool_use",
                        delay_seconds=delay_seconds,
                    )
            if "[看房取消]" in text:
                appointment_match = re.search(r"预约\s*[=:：]\s*([\w-]+)", text)
                if appointment_match:
                    return ScriptedStep(
                        tool_calls=(
                            ToolCallBlock(
                                id=f"cancel_viewing_{_index}",
                                name="manage_viewing",
                                arguments={
                                    "operation": "cancel",
                                    "appointment_id": appointment_match.group(1),
                                },
                            ),
                        ),
                        stop_reason="tool_use",
                        delay_seconds=delay_seconds,
                    )
            return ScriptedStep(
                chunks=(
                    "离线看房指令： [看房新建] 标题=示例·滨江地铁精装一居 时间=2035-06-03T09:00:00+08:00。改期/取消请提供预约 ID；独立日程页也可直接创建本地草稿。",
                ),
                delay_seconds=delay_seconds,
            )
        if scenario == "listing-import":
            turn_tools = _current_turn_tool_results(request)
            import_results = [b for b in turn_tools if b.name == "import_listing"]
            if not import_results:
                raw_text = (
                    text.strip() or "示例手动导入房源原文：滨江一居 3800 元/月"
                )[:500]
                return ScriptedStep(
                    tool_calls=(
                        ToolCallBlock(
                            id=f"import_{_index}",
                            name="import_listing",
                            arguments={
                                "source_text": raw_text,
                                "extracted": {
                                    "title": "示例·滨江手动导入一居",
                                    "city": "杭州",
                                    "district": "滨江区",
                                    "layout": "1室1厅",
                                    "area_sqm": 42,
                                    "monthly_rent_cny": 3800,
                                    "min_lease_months": None,
                                    "address": "滨江区示例路88号",
                                },
                            },
                        ),
                    ),
                    stop_reason="tool_use",
                    delay_seconds=delay_seconds,
                )
            return ScriptedStep(
                chunks=(f"已完成房源导入核对：{import_results[-1].content}",),
                stop_reason="stop",
                delay_seconds=delay_seconds,
            )
        if scenario in ("approvals", "task-commands"):
            if "只看滨江" in text and "预算维持" in text:
                return ScriptedStep(
                    chunks=("已按修改后的要求重新规划。",),
                    delay_seconds=delay_seconds,
                )
            if request.messages[-1].role == "tool":
                return ScriptedStep(
                    chunks=("已处理本轮请求，请核对审批记录。",),
                    delay_seconds=delay_seconds,
                )
            budget = ToolCallBlock(
                id=f"budget_{_index}",
                name="update_workspace_preferences",
                arguments={"max_monthly_rent_cny": 4000},
            )
            search = ToolCallBlock(
                id=f"search_{_index}",
                name="search_listings",
                arguments={"scope": "workspace"},
            )
            memory = ToolCallBlock(
                id=f"memory_{_index}",
                name="record_workspace_memory",
                arguments={"content": "优先选择安静的小区"},
            )
            if "[batch]" in text or ("记忆" in text and "预算" in text):
                calls = (budget, search, memory)
            elif "[memory]" in text or "记忆" in text or "记住" in text:
                calls = (memory,)
            elif (
                "[budget]" in text
                or "[审批]" in text
                or "预算" in text
                or "4000" in text
            ):
                calls = (budget, search)
            else:
                return ScriptedStep(chunks=("请通过审批卡决定是否写入。",))
            return ScriptedStep(
                tool_calls=calls, stop_reason="tool_use", delay_seconds=delay_seconds
            )
        if scenario == "parallel-search":
            has_tool_results = any(msg.role == "tool" for msg in request.messages)
            if not has_tool_results:
                if "[knowledge]" in text:
                    return ScriptedStep(
                        tool_calls=(
                            ToolCallBlock(
                                id="call_parallel_knowledge",
                                name="rental_knowledge",
                                arguments={
                                    "question": text.replace("[knowledge]", "").strip()
                                    or "比较合同押金和官方规定"
                                },
                            ),
                        ),
                        stop_reason="tool_use",
                        usage=TokenUsage(
                            input_tokens=64, output_tokens=24, total_tokens=88
                        ),
                    )
                if platform_search is not None:
                    platform_search.reset_coordination()
                return ScriptedStep(
                    tool_calls=(
                        ToolCallBlock(
                            id="call_parallel_slow",
                            name="search_listings",
                            arguments={"scope": "platform", "district": "西湖"},
                        ),
                        ToolCallBlock(
                            id="call_parallel_fast",
                            name="search_listings",
                            arguments={"scope": "platform", "district": "滨江"},
                        ),
                    ),
                    stop_reason="tool_use",
                    usage=TokenUsage(
                        input_tokens=72, output_tokens=32, total_tokens=104
                    ),
                )
            tool_blocks = [
                block
                for msg in request.messages
                if msg.role == "tool"
                for block in msg.content
                if isinstance(block, ToolResultBlock)
            ]
            ordered_ids = [b.tool_call_id for b in tool_blocks]
            if ordered_ids == ["call_parallel_knowledge"]:
                reply = f"已完成知识检索与证据核对（{', '.join(ordered_ids)}）。"
            else:
                reply = (
                    "并行找房已完成：西湖与滨江两路平台查询已按调用序配对"
                    f"（{', '.join(ordered_ids)}），请结合工具结果查看各来源进展。"
                )
            chunks = tuple(reply[i : i + 6] for i in range(0, len(reply), 6)) or (
                "完成",
            )
            return ScriptedStep(
                chunks=chunks,
                delay_seconds=min(delay_seconds, 0.08),
                stop_reason="stop",
                usage=TokenUsage(input_tokens=128, output_tokens=36, total_tokens=164),
            )
        if scenario == "error" or "[error]" in text:
            return ScriptedStep(
                chunks=("已收到请求，",),
                delay_seconds=delay_seconds,
                error=ModelProtocolError(
                    "injected_stream_error",
                    "离线测试应用注入了流中错误，请重试。",
                ),
                error_after_chunks=1,
            )
        if scenario == "followup" or "[followup]" in text:
            return ScriptedStep(
                chunks=("你更倾向", "哪个区域，", "计划租多久？"),
                delay_seconds=delay_seconds,
                stop_reason="stop",
                usage=TokenUsage(input_tokens=64, output_tokens=16, total_tokens=80),
            )
        reply = f"已收到：{text}" if text else "已收到你发送的图片。"
        chunks = tuple(reply[i : i + 4] for i in range(0, len(reply), 4)) or ("完成",)
        return ScriptedStep(
            chunks=chunks,
            delay_seconds=delay_seconds,
            stop_reason="stop",
            usage=TokenUsage(
                input_tokens=max(24, len(text) + 16),
                output_tokens=max(8, len(reply)),
                total_tokens=max(32, len(text) + len(reply) + 16),
            ),
        )

    return ScriptedModelProvider(handler=handler)


def create_offline_test_app(
    *,
    scenario: str = "slow-stream",
    delay_ms: int = 120,
    db_path: Path | None = None,
    chroma_path: Path | None = None,
    dispatcher: Dispatcher | None = None,
) -> tuple[FastAPI, tempfile.TemporaryDirectory[str] | None]:
    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    if db_path is None or chroma_path is None:
        temp_dir = tempfile.TemporaryDirectory(prefix="rent-agent-v2-test-")
        root = Path(temp_dir.name)
        db_path = db_path or (root / "v2_test.db")
        chroma_path = chroma_path or (root / "chroma_v2_test")
    delay_seconds = max(0.0, delay_ms / 1000.0)
    db_settings = V2DatabaseSettings(
        _env_file=None,
        backend="sqlite",
        sqlite_path=str(db_path),
        auto_init=True,
        seed_demo=False,
        host="127.0.0.1",
        port=3307,
        name="rent_agent_v2",
        user="rent_agent",
        password=None,
    )
    embedding_client = make_local_embedding_client()
    platform_search = OfflineParallelPlatformSearch(delay_seconds=delay_seconds)
    if (
        scenario
        in (
            "approvals",
            "listing-save",
            "listing-import",
            "listing-partial",
            "viewings-flow",
        )
        and not db_path.exists()
    ):
        with use_database_settings(db_settings.to_database_settings(), reject_v1=True):
            initialize_v2_database(db_settings)
            workspaces.update_workspace(
                "default",
                workspaces.WorkspaceUpdate(
                    city="杭州",
                    max_monthly_rent_cny=4500,
                    lease_months=6,
                    destination_address="杭州东站",
                ),
            )
    if scenario == "parallel-search":
        _seed_parallel_search_workspace(db_settings, chroma_path, embedding_client)
    if scenario == "task-commands" and not db_path.exists():
        _seed_task_commands_workspace(db_settings)
    if scenario in ("viewings", "viewings-unconfigured"):
        _seed_viewings_workspace(db_settings, platform_search)
    write_policy = None
    if scenario == "listing-partial":

        def _partial_saver(
            listing: listings.Listing,
            *,
            workspace_id: str,
            transaction=None,
        ) -> listings.Listing:
            saved = listings.save_external_listing(
                listing, workspace_id=workspace_id, transaction=transaction
            )
            if (
                listing.external_source is not None
                and listing.external_source.reference == "sample_hz_xh_3950"
            ):
                raise listings.RecoverableListingSaveError(
                    "listing_validation_failed",
                    "该房源业务校验未通过（离线部分失败演练），已回滚该套并保留其余结果",
                )
            return saved

        write_policy = build_write_policy(save_listing=_partial_saver)
    provider = build_scenario_provider(
        scenario,
        delay_seconds=delay_seconds,
        platform_search=platform_search,
    )

    def fetch_offline_candidate(record: listings.Listing) -> VerificationFact:
        fresh = platform_search.lookup_candidate(record)
        if fresh is None:
            return VerificationFact(status="not_found")
        return VerificationFact(status="verified", listing=fresh)

    offline_candidate_service = CandidateFactsService(
        db_settings.to_database_settings(),
        fetch_offline_candidate,
        map_provider=DemoMap(),
        ttl_by_provider={
            provider: 0
            for provider in ("guanyu", "fang", "wellcee", "anjuke", "beike", "lianjia")
        },
    )
    app = create_v2_app(
        db_settings=db_settings,
        vector_settings=V2VectorSettings(_env_file=None, chroma_path=str(chroma_path)),
        model_provider=provider,
        platform_search=platform_search,
        candidate_service=offline_candidate_service,
        embedding_client=embedding_client,
        allow_online_embeddings=False,
        write_policy=write_policy,
        dispatcher=dispatcher,
    )
    app.state.test_model_provider = provider

    @app.post("/__test__/sources/{provider}/{reference}/rent")
    def inject_offline_rent(
        provider: str, reference: str, update: OfflineRentUpdate
    ) -> dict[str, object]:
        if not platform_search.set_offer_rent(
            provider, reference, update.monthly_rent_cny
        ):
            raise HTTPException(status_code=404, detail="offline_offer_not_found")
        return {
            "status": "updated",
            "provider": provider,
            "reference": reference,
            "monthly_rent_cny": update.monthly_rent_cny,
        }

    return app, temp_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch offline V2 session test app")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8012)
    parser.add_argument(
        "--scenario",
        choices=(
            "slow-stream",
            "error",
            "followup",
            "unconfigured",
            "parallel-search",
            "approvals",
            "task-commands",
            "listing-save",
            "listing-import",
            "listing-partial",
            "viewings",
            "viewings-unconfigured",
            "viewings-flow",
        ),
        default="slow-stream",
    )
    parser.add_argument("--delay-ms", type=int, default=120)
    parser.add_argument("--db-path", type=Path, default=None)
    parser.add_argument("--chroma-path", type=Path, default=None)
    args = parser.parse_args()

    app, temp_dir = create_offline_test_app(
        scenario=args.scenario,
        delay_ms=args.delay_ms,
        db_path=args.db_path,
        chroma_path=args.chroma_path,
    )
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


if __name__ == "__main__":
    main()
