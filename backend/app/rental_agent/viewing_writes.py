"""V2 viewing tools and approval adapters over the shared viewing service."""

from __future__ import annotations

import json
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, StringConstraints, model_validator

from app.agent_core import (
    KernelCommandError,
    ToolExecutionContext,
    ToolExecutionResult,
    ToolRegistry,
    ToolSpec,
    WriteContext,
)
from app.db import DatabaseSettings, TransactionCursor, connect, use_database_settings
from app.rental import listings, viewings, workspaces

MANAGE_VIEWING = "manage_viewing"
LIST_VIEWINGS = "list_viewings"
_LABELS = {"create": "新建", "reschedule": "改期", "cancel": "取消"}
_RecordId = Annotated[str, StringConstraints(min_length=1, max_length=32)]
_ListingRef = Annotated[str, StringConstraints(min_length=1, max_length=200)]


class ManageViewingArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    operation: Literal["create", "reschedule", "cancel"]
    listing_ref: _ListingRef | None = None
    appointment_id: _RecordId | None = None
    slot: viewings.ViewingSlot | None = None

    @model_validator(mode="after")
    def validate_operation(self) -> Self:
        if self.operation == "create":
            if self.listing_ref is None or self.appointment_id is not None:
                raise ValueError("新建看房须指定已保存候选的 listing_ref")
            if self.slot is None:
                raise ValueError("新建看房须指定 slot")
        elif self.operation == "reschedule":
            if (self.appointment_id is None) == (self.listing_ref is None):
                raise ValueError("改期须且只能指定 appointment_id 或 listing_ref")
            if self.slot is None:
                raise ValueError("改期须指定新的 slot")
        else:
            if (self.appointment_id is None) == (self.listing_ref is None):
                raise ValueError("取消须且只能指定 appointment_id 或 listing_ref")
            if self.slot is not None:
                raise ValueError("取消看房不可传入 slot")
        return self


MANAGE_VIEWING_SCHEMA: dict[str, object] = ManageViewingArgs.model_json_schema()
LIST_VIEWINGS_SCHEMA: dict[str, object] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {},
}


def _deny_direct_execution(_: dict[str, object]) -> ToolExecutionResult:
    raise RuntimeError("看房预约必须由审批事务执行。")


def register_viewing_tools(
    registry: ToolRegistry, *, db_settings: DatabaseSettings
) -> None:
    def list_handler(
        _raw: dict[str, object], context: ToolExecutionContext
    ) -> ToolExecutionResult:
        with (
            use_database_settings(db_settings, reject_v1=True),
            connect() as connection,
            connection.cursor() as cursor,
        ):
            workspaces.require_workspace(cursor, context.scope_id)
            schedule = viewings.read_schedule(cursor, workspace_id=context.scope_id)
        schedule.appointments = [
            item for item in schedule.appointments if item.status == "confirmed"
        ]
        payload = schedule.model_dump(mode="json")
        return ToolExecutionResult(
            model_content=json.dumps(payload, ensure_ascii=False),
            details={"summary": f"已确认看房预约 {len(schedule.appointments)} 场"},
            structured=payload,
        )

    registry.register(
        ToolSpec.with_context(
            name=LIST_VIEWINGS,
            description=(
                "读取已确认预约、待确认草稿及候选在租记录（含来源说明、记录时间；无记录为未知，均非实时核验）。"
                "普通搜索已含候选状态；需要日程/草稿或核对状态来源与时间时调用。"
            ),
            input_schema=LIST_VIEWINGS_SCHEMA,
            read_only=True,
            contextual_handler=list_handler,
        )
    )
    registry.register(
        ToolSpec(
            name=MANAGE_VIEWING,
            description=(
                "为已保存候选房源新建、改期或取消看房预约，产生逐项待审批操作。"
                "create 使用 listing_ref 和 slot；reschedule 使用 appointment_id 或唯一 listing_ref 及新 slot；"
                "cancel 使用 appointment_id 或唯一 listing_ref。时间使用 ISO 8601，预约只更新本地日程，不联系房东或中介。"
            ),
            input_schema=MANAGE_VIEWING_SCHEMA,
            read_only=False,
            handler=_deny_direct_execution,
        )
    )


def _resolve_listing_id(
    cursor: TransactionCursor, scope_id: str, listing_ref: str
) -> str:
    cursor.execute(
        "SELECT id FROM listings WHERE workspace_id=%s AND (id=%s OR title=%s) ORDER BY id LIMIT 2",
        (scope_id, listing_ref, listing_ref),
    )
    rows = cursor.fetchall()
    if not rows:
        raise viewings.ViewingError(
            "listing_not_found", "找不到该工作区的已保存候选房源。", status=404
        )
    if len(rows) > 1:
        raise viewings.ViewingError(
            "listing_reference_ambiguous", "存在同名候选房源，请使用精确 listing_ref。"
        )
    return str(rows[0]["id"])


def _request_for(
    cursor: TransactionCursor,
    scope_id: str,
    args: ManageViewingArgs,
) -> viewings.DraftRequest:
    if args.operation == "create":
        assert args.listing_ref is not None and args.slot is not None
        return viewings.CreateDraft(
            operation="create",
            listing_id=_resolve_listing_id(cursor, scope_id, args.listing_ref),
            slot=args.slot,
        )

    appointment_id = args.appointment_id
    if appointment_id is None:
        assert args.listing_ref is not None
        listing_id = _resolve_listing_id(cursor, scope_id, args.listing_ref)
        schedule = viewings.read_schedule(cursor, workspace_id=scope_id)
        matching = [
            item
            for item in schedule.appointments
            if item.status == "confirmed" and item.listing_id == listing_id
        ]
        if not matching:
            raise viewings.ViewingError(
                "appointment_not_found", "该候选房源没有已确认的看房预约。"
            )
        if len(matching) > 1:
            raise viewings.ViewingError(
                "appointment_ambiguous", "该候选房源有多场预约，请指定 appointment_id。"
            )
        appointment_id = matching[0].id

    if args.operation == "cancel":
        return viewings.CancelDraft(operation="cancel", appointment_id=appointment_id)
    assert args.slot is not None
    return viewings.RescheduleDraft(
        operation="reschedule", appointment_id=appointment_id, slot=args.slot
    )


def prepare_viewing_write(
    cursor: TransactionCursor,
    scope_id: str,
    tool_name: str,
    raw_arguments: dict,
    context: WriteContext,
) -> dict:
    if tool_name != MANAGE_VIEWING:
        raise ValueError("无效的看房写入工具")
    args = ManageViewingArgs.model_validate(raw_arguments)
    workspaces.require_workspace(cursor, scope_id)
    # Serialize proposal checks with independent page writes. No draft row is written.
    viewings.lock_schedule(cursor)
    request = _request_for(cursor, scope_id, args)
    workspace = workspaces.require_workspace(cursor, scope_id)
    max_rent = (
        workspace["max_monthly_rent_cny"]
        if args.operation in ("create", "reschedule")
        else None
    )
    change, original = viewings.prepare_approval_change(
        cursor,
        request,
        workspace_id=scope_id,
        max_monthly_rent_cny=max_rent,
    )
    [record] = listings.read_listings(
        cursor, [change.listing_id], workspace_id=scope_id
    )
    availability = viewings.lookup_listing(
        cursor, change.listing_id, workspace_id=scope_id
    )
    preview: dict[str, object] = {
        "operation": change.operation,
        "operation_label": _LABELS[change.operation],
        "listing_id": change.listing_id,
        "listing_title": record.title,
        "appointment_id": change.appointment_id,
        "appointment_revision": change.appointment_revision,
        "new_slot": change.slot.model_dump(mode="json") if change.slot else None,
        "old_slot": original.slot.model_dump(mode="json") if original else None,
        "availability_status_label": {
            "available": "来源报告可约",
            "off_market": "来源报告已下架",
            None: "未知，来源尚未核实在租状态",
        }[availability["availability_status"]],
        "travel_buffer_minutes": (
            change.slot.travel_buffer_minutes
            if change.slot is not None
            else original.slot.travel_buffer_minutes
            if original
            else None
        ),
        "availability_status": availability["availability_status"],
        "time_impact": {
            "create": "在本地日程新增该时段",
            "reschedule": "在本地日程释放原时段并改用新时段",
            "cancel": "在本地日程取消原时段",
        }[change.operation]
        + "。不会联系房东或中介，也不代表对方已确认。",
    }
    if (
        availability["availability_status"] is None
        and record.external_source is not None
        and record.external_source.snapshot_fallback
    ):
        preview["availability_note"] = listings.snapshot_fallback_note(
            record.snapshot_date
        )
    arguments = args.model_dump(mode="json", exclude_none=True)
    preconditions = {
        "scope_id": scope_id,
        "session_id": context.session_id,
        "tool_name": tool_name,
        "arguments": arguments,
        "change": change.model_dump(mode="json"),
    }
    return {
        "title": f"{_LABELS[change.operation]}看房预约",
        "summary": f"{_LABELS[change.operation]}《{record.title}》的看房预约",
        "preview": preview,
        "arguments": arguments,
        "preconditions": preconditions,
    }


def validate_viewing_decision_options(
    tool_name: str,
    _arguments: dict,
    _preconditions: dict,
    _decision: str,
    options: dict | None,
) -> dict[str, object]:
    if tool_name == MANAGE_VIEWING and options:
        raise KernelCommandError(
            422, "invalid_decision", "看房预约审批不支持附加选项。"
        )
    return {}


def apply_viewing_write(
    cursor: TransactionCursor,
    scope_id: str,
    tool_name: str,
    arguments: dict,
    preconditions: dict,
    context: WriteContext,
) -> ToolExecutionResult:
    if (
        tool_name != MANAGE_VIEWING
        or preconditions.get("scope_id") != scope_id
        or preconditions.get("session_id") != context.session_id
        or preconditions.get("tool_name") != tool_name
        or preconditions.get("arguments") != arguments
    ):
        raise workspaces.WorkspaceError(
            "approval_stale", "审批前提已变化，请重新核对。", 409
        )
    raw_change = preconditions.get("change")
    if not isinstance(raw_change, dict):
        raise workspaces.WorkspaceError(
            "approval_stale", "预约提案信息不完整，请重新核对。", 409
        )
    change = viewings.ViewingChange.model_validate(raw_change)
    if change.operation != arguments.get("operation"):
        raise workspaces.WorkspaceError(
            "approval_stale", "预约操作与提案不一致，请重新核对。", 409
        )
    workspace = workspaces.require_workspace(cursor, scope_id)
    max_rent = (
        workspace["max_monthly_rent_cny"]
        if change.operation in ("create", "reschedule")
        else None
    )
    applied = viewings.execute_change(
        cursor,
        change,
        workspace_id=scope_id,
        max_monthly_rent_cny=max_rent,
    )
    [record] = listings.read_listings(
        cursor, [applied.listing_id], workspace_id=scope_id
    )
    slot = applied.slot.model_dump(mode="json")
    result = {
        "operation": applied.operation,
        "listing_id": applied.listing_id,
        "listing_title": record.title,
        "appointment_id": applied.result_appointment_id,
        "slot": slot,
    }
    return ToolExecutionResult(
        model_content=(
            f"已在本地日程{_LABELS[applied.operation]}《{record.title}》的看房预约。"
            "该操作不会联系房东或中介，也不代表对方已确认。"
        ),
        details={"status": "completed", **result},
        structured=result,
    )
