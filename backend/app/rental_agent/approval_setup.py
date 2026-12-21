"""Local write adapters for the V2 approval transaction."""

from collections.abc import Mapping
from typing import Literal

from app.agent_core import (
    ApprovalView,
    ToolExecutionResult,
    ToolRegistry,
    ToolSpec,
    WriteContext,
    WritePolicy,
)
from app.agent_core.rewind import RewindEffect
from app.db import TransactionCursor
from app.rental import listings, viewings, workspaces
from app.rental_agent.listing_writes import (
    IMPORT_LISTING,
    LISTING_WRITE_SCHEMAS,
    SAVE_EXTERNAL,
    SaveListingFn,
    apply_listing_write,
    is_listing_write_tool,
    prepare_listing_write,
    validate_listing_decision_options,
)
from app.rental_agent.preference_writes import (
    RECORD,
    UPDATE,
    WRITE_SCHEMAS,
    apply_approved_write,
    prepare_write,
)
from app.rental_agent.viewing_writes import (
    MANAGE_VIEWING,
    apply_viewing_write,
    prepare_viewing_write,
    validate_viewing_decision_options,
)

RentalRewindTarget = Literal["candidates", "viewings", "workspace", "memories"]
RENTAL_APPROVAL_REQUIRED_MESSAGE = (
    "该写入操作需要租客批准后才能执行，当前阶段未授予写入权限。"
)


class RentalRewindEffect(RewindEffect):
    target: RentalRewindTarget


def _lock_workspace(cursor: TransactionCursor, scope_id: str) -> None:
    workspaces.require_workspace(cursor, scope_id, lock="update")


def _rewind_scope_state(cursor: TransactionCursor, scope_id: str) -> object:
    # Manual schedule writes take the same guard. Locking reads see the latest
    # committed data on MySQL even if an earlier consistent read exists.
    viewings.lock_schedule(cursor)
    result = {}
    for name, query in (
        ("workspace", "SELECT * FROM workspaces WHERE id=%s FOR UPDATE"),
        (
            "listings",
            "SELECT * FROM listings WHERE workspace_id=%s ORDER BY id FOR UPDATE",
        ),
        (
            "memories",
            "SELECT * FROM workspace_memories WHERE workspace_id=%s ORDER BY id FOR UPDATE",
        ),
        (
            "appointments",
            """SELECT a.* FROM viewing_appointments a JOIN listings l ON l.id=a.listing_id
            WHERE l.workspace_id=%s ORDER BY a.id FOR UPDATE""",
        ),
    ):
        cursor.execute(query, (scope_id,))
        result[name] = cursor.fetchall()
    return result


def _describe_rewind_effects(card: ApprovalView) -> list[RewindEffect]:
    result = card.result or {}
    if result.get("status") != "completed":
        return []
    if card.tool_name == SAVE_EXTERNAL:
        items = result.get("items")
        if not isinstance(items, list):
            return []
        return [
            RentalRewindEffect(
                approval_id=card.id,
                title=str(item.get("title") or card.title),
                target="candidates",
                detail=dict(item),
            )
            for item in items
            if isinstance(item, dict)
            and item.get("status") == "saved"
            and item.get("listing_id")
            and item.get("changed", True)
        ]
    if card.tool_name == "import_listing" and result.get("listing_id"):
        extracted = (card.preview or {}).get("extracted")
        title = extracted.get("title") if isinstance(extracted, Mapping) else None
        return [
            RentalRewindEffect(
                approval_id=card.id,
                title=f"{card.title}：{title}" if title else card.title,
                target="candidates",
                detail=result,
            )
        ]
    if card.tool_name == MANAGE_VIEWING and result.get("appointment_id"):
        return [
            RentalRewindEffect(
                approval_id=card.id,
                title=card.title,
                target="viewings",
                detail=result,
            )
        ]
    if card.tool_name in (UPDATE, RECORD):
        before, after = result.get("before"), result.get("after")
        if before == after or not isinstance(after, dict):
            return []
        return [
            RentalRewindEffect(
                approval_id=card.id,
                title=card.title,
                target="workspace" if card.tool_name == UPDATE else "memories",
                detail=result,
            )
        ]
    return []


def _deny_direct_execution(_: dict[str, object]) -> ToolExecutionResult:
    raise RuntimeError("写入必须由审批事务执行。")


def _save_candidate_listing(
    listing: listings.Listing,
    *,
    workspace_id: str,
    transaction: TransactionCursor | None = None,
) -> listings.Listing:
    return listings.save_external_listing(
        listing,
        workspace_id=workspace_id,
        transaction=transaction,
        reset_verification=True,
    )


def register_preference_tools(registry: ToolRegistry) -> None:
    for name, description in (
        (
            UPDATE,
            "用户明确修改工作区默认条件时提请审批（逐项授权，勿套相邻项）；临时筛选用 search_listings/compare_listings。",
        ),
        (
            RECORD,
            "用户明确要求记住或改分类/置顶时提请审批（逐项授权，每次一条）。本次搜索范围/来源不代表长期偏好。默认条件用 update_workspace_preferences，已达成勿重提。",
        ),
    ):
        registry.register(
            ToolSpec(
                name=name,
                description=description,
                input_schema=WRITE_SCHEMAS[name],
                read_only=False,
                handler=_deny_direct_execution,
            )
        )


def register_listing_write_tools(registry: ToolRegistry) -> None:
    for name, description in (
        (
            SAVE_EXTERNAL,
            "提请待审批操作批量保存当前会话平台搜索结果中的房源快照（最多 6 套，未实时核验在租状态）。",
        ),
        (
            IMPORT_LISTING,
            "提请待审批操作手动导入房源，保留原文、提取字段与批准时的字段确认三层数据。",
        ),
    ):
        registry.register(
            ToolSpec(
                name=name,
                description=description,
                input_schema=LISTING_WRITE_SCHEMAS[name],
                read_only=False,
                handler=_deny_direct_execution,
            )
        )


def build_write_policy(
    *,
    save_listing: SaveListingFn = _save_candidate_listing,
) -> WritePolicy:
    def _prepare_with_context(
        cursor: TransactionCursor,
        scope_id: str,
        tool_name: str,
        arguments: dict,
        ctx: WriteContext,
    ) -> dict:
        if is_listing_write_tool(tool_name):
            return prepare_listing_write(cursor, scope_id, tool_name, arguments, ctx)
        if tool_name == MANAGE_VIEWING:
            return prepare_viewing_write(cursor, scope_id, tool_name, arguments, ctx)
        return prepare_write(cursor, scope_id, tool_name, arguments)

    def _validate_options(
        tool_name: str,
        arguments: dict,
        preconditions: dict,
        decision: str,
        decision_options: Mapping[str, object] | None,
    ) -> dict[str, object]:
        if tool_name == MANAGE_VIEWING:
            return validate_viewing_decision_options(
                tool_name,
                arguments,
                preconditions,
                decision,
                dict(decision_options) if decision_options is not None else None,
            )
        return validate_listing_decision_options(
            tool_name, arguments, preconditions, decision, decision_options
        )

    def _apply_with_context(
        cursor: TransactionCursor,
        scope_id: str,
        tool_name: str,
        arguments: dict,
        preconditions: dict,
        ctx: WriteContext,
    ) -> ToolExecutionResult:
        if is_listing_write_tool(tool_name):
            return apply_listing_write(
                cursor,
                scope_id,
                tool_name,
                arguments,
                preconditions,
                ctx,
                save_listing=save_listing,
            )
        if tool_name == MANAGE_VIEWING:
            return apply_viewing_write(
                cursor,
                scope_id,
                tool_name,
                arguments,
                preconditions,
                ctx,
            )
        return apply_approved_write(
            cursor, scope_id, tool_name, arguments, preconditions
        )

    return WritePolicy(
        prepare_write=prepare_write,
        apply_approved_write=apply_approved_write,
        lock_scope=_lock_workspace,
        prepare_write_with_context=_prepare_with_context,
        validate_decision_options=_validate_options,
        apply_approved_write_with_context=_apply_with_context,
        rewind_scope_state=_rewind_scope_state,
        describe_rewind_effects=_describe_rewind_effects,
    )
