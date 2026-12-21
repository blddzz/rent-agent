"""Host-only adapters. Only the approval owner may dispatch a claimed write."""

import json
import re

from app.agent_core import ToolExecutionResult
from app.db import TransactionCursor
from app.rental import memories, workspaces

UPDATE = "update_workspace_preferences"
RECORD = "record_workspace_memory"
LABELS = {
    "city": "城市",
    "max_monthly_rent_cny": "月租上限（元）",
    "lease_months": "计划租期（月）",
    "destination_address": "通勤目的地",
    "preferences_text": "偏好",
}


_PREFERENCE_FIELD_DESCRIPTIONS = {
    "city": "默认找房城市。",
    "max_monthly_rent_cny": "默认月租上限（元），不用于当次预算。",
    "lease_months": "默认租期（月）。",
    "destination_address": "默认通勤目的地。",
    "preferences_text": "仅按明确要求替换工作区偏好全文，空串清空；单条记忆用 record_workspace_memory。",
}


def _preference_schema() -> dict:
    schema = workspaces.WorkspaceUpdate.model_json_schema()
    schema.pop("title", None)
    properties = schema["properties"]
    schema["properties"] = {}
    for key in LABELS:
        if key == "preferences_text":
            field: dict = {"type": "string", "maxLength": 2000}
        else:
            field = dict(properties[key])
            field.pop("default", None)
            field.pop("title", None)
        field["description"] = _PREFERENCE_FIELD_DESCRIPTIONS[key]
        schema["properties"][key] = field
    schema["minProperties"] = 1
    schema["description"] = (
        "仅传明确要求长期变更的字段；省略保留，除偏好文本外用 null 清空。换城未传目的地则清空原目的地。"
    )
    return schema


def _memory_schema() -> dict:
    schema = memories.WorkspaceMemoryCreate.model_json_schema()
    schema.pop("title", None)
    properties = schema["properties"]
    for field in properties.values():
        field.pop("title", None)
    properties["content"]["description"] = (
        "单条正文；勿重复已达成目标、默认条件或本次搜索指令。"
    )
    properties["category"]["description"] = (
        "dealbreaker=雷区，preference=软偏好，decision=决定，fact=事实（均须明确长期）。"
    )
    properties["pinned"]["description"] = "置顶，默认false；仅要求或改置顶时传。"
    schema["description"] = (
        "单条决策记忆；仅新增或改分类/置顶时提，本次搜索限制不自动沿用。"
    )
    return schema


WRITE_SCHEMAS = {
    UPDATE: _preference_schema(),
    RECORD: _memory_schema(),
}


def _stale() -> workspaces.WorkspaceError:
    return workspaces.WorkspaceError(
        "approval_stale", "审批前提已变化，请重新核对。", 409
    )


def _memory_preview(
    cursor: TransactionCursor, scope_id: str, args: dict, *, locked: bool
) -> tuple[str, dict, str | None]:
    # create_memory uses a consistent read. Reject an older InnoDB snapshot if
    # its duplicate or capacity differs from the current locking read.
    rows = memories._read_memories(cursor, scope_id)
    duplicate = next((m for m in rows if m.content == args["content"]), None)
    if locked:
        cursor.execute(
            "SELECT id, content, category, pinned, source_kind FROM workspace_memories WHERE workspace_id=%s FOR UPDATE",
            (scope_id,),
        )
        latest = cursor.fetchall()
        match = next((m for m in latest if m["content"] == args["content"]), None)
        visible = (
            duplicate.model_dump(
                include={"id", "content", "category", "pinned", "source_kind"}
            )
            if duplicate
            else None
        )
        if match != visible or (
            not duplicate
            and (len(latest) >= memories.MAX_MEMORIES)
            != (len(rows) >= memories.MAX_MEMORIES)
        ):
            raise _stale()
    before = None
    after = args | {"source_kind": "agent"}
    title = "新增决策记忆"
    if duplicate:
        before = duplicate.model_dump(
            include={"content", "category", "pinned", "source_kind"}
        )
        title = "更新已有决策记忆"
        if (
            duplicate.category == args["category"]
            and duplicate.pinned == args["pinned"]
        ):
            title = "保留已有决策记忆"
            after = before.copy()
    elif len(rows) >= memories.MAX_MEMORIES:
        raise workspaces.WorkspaceError(
            "memory_limit_reached",
            f"每个工作区最多保留 {memories.MAX_MEMORIES} 条记忆。",
            409,
        )
    return (
        title,
        {"before": before, "after": after},
        duplicate.id if duplicate else None,
    )


def _proposal(
    cursor: TransactionCursor,
    scope_id: str,
    tool_name: str,
    arguments: dict,
    *,
    locked: bool,
) -> dict:
    if not isinstance(scope_id, str) or not re.fullmatch(
        workspaces.WORKSPACE_ID_PATTERN, scope_id
    ):
        raise ValueError("无效的工作区标识")
    if not isinstance(arguments, dict) or tool_name not in (UPDATE, RECORD):
        raise ValueError("无效的写入工具或参数")
    row = workspaces.require_workspace(
        cursor, scope_id, lock="update" if locked else None
    )
    facts: dict = {"scope_id": scope_id, "tool_name": tool_name}
    if tool_name == UPDATE:
        if arguments.keys() - LABELS.keys():
            raise ValueError("仅允许修改长期找房条件")
        args = workspaces.WorkspaceUpdate.model_validate(
            arguments, strict=True
        ).model_dump(exclude_unset=True)
        after = workspaces.workspace_update_values(row, args)
        preview = {"before": {key: row[key] for key in after}, "after": after}
        title = "修改长期找房条件"
        summary = "、".join(
            ("清空" if value is None or value == "" else "修改") + LABELS[key]
            for key, value in after.items()
        )
        if "destination_address" in args:
            facts["city"] = row["city"]
    else:
        args = memories.WorkspaceMemoryCreate.model_validate(
            arguments, strict=True
        ).model_dump()
        title, preview, memory_id = _memory_preview(
            cursor, scope_id, args, locked=locked
        )
        facts["memory_id"] = memory_id
        summary = args["content"]
    return {
        "title": title,
        "summary": summary,
        "preview": preview,
        "arguments": args,
        "preconditions": facts
        | {"arguments": args.copy(), "before": preview["before"]},
    }


def prepare_write(
    cursor: TransactionCursor, scope_id: str, tool_name: str, arguments: dict
) -> dict:
    """Persist arguments and preconditions privately. Only title, summary and preview are public."""
    return _proposal(cursor, scope_id, tool_name, arguments, locked=False)


def apply_approved_write(
    cursor: TransactionCursor,
    scope_id: str,
    tool_name: str,
    arguments: dict,
    preconditions: dict,
) -> ToolExecutionResult:
    """Call after approval in the receipt transaction. Propagate exceptions for rollback."""
    card = _proposal(cursor, scope_id, tool_name, arguments, locked=True)
    if card["preconditions"] != preconditions:
        raise _stale()
    after = card["preview"]["after"]
    if tool_name == UPDATE:
        workspaces.update_workspace(
            scope_id,
            workspaces.WorkspaceUpdate.model_validate(card["arguments"]),
            transaction=cursor,
        )
        saved = after
        receipt_payload = {
            "status": "completed",
            "summary": card["summary"],
            "before": card["preview"]["before"],
        } | saved
    else:
        memory = memories.create_memory(
            scope_id,
            memories.WorkspaceMemoryCreate.model_validate(card["arguments"]),
            transaction=cursor,
            source_kind="agent",
        )
        saved = after | {"id": memory.id}
        receipt_payload = {
            "status": "completed",
            "before": card["preview"]["before"],
        } | saved
    return ToolExecutionResult(
        "已" + card["title"] + " " + json.dumps(receipt_payload, ensure_ascii=False),
        details=card["preview"],
        structured=saved,
    )
