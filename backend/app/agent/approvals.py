import json
from collections.abc import Callable
from datetime import UTC
from uuid import uuid4

from pydantic import BaseModel

from app.agent.errors import AgentError
from app.agent.models import SEARCH_FIELDS, ApprovalTool, Facts, PendingActionView
from app.agent.search_criteria import LONG_TERM_SEARCH, REMEMBER_PREFERENCE
from app.agent.tool_registry import (
    CITY_CHANGE_DESTINATION_PREVIEW,
    TOOL_REGISTRY,
    ToolCall,
    WriteAccess,
    broker_source,
    declined_action,
    requested_action,
    require_write_access,
)
from app.rental import undo


def initialize_approvals(cursor) -> None:
    undo.initialize(cursor)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS agent_pending_actions (
            id VARCHAR(32) PRIMARY KEY,
            session_id VARCHAR(32) NOT NULL,
            workspace_id VARCHAR(32) NOT NULL,
            tool VARCHAR(64) NOT NULL,
            title VARCHAR(120) NOT NULL,
            summary VARCHAR(400) NOT NULL,
            arguments_json JSON NOT NULL,
            preview_json JSON NOT NULL,
            status ENUM('pending', 'approved', 'rejected', 'expired', 'failed', 'verifying') NOT NULL DEFAULT 'pending',
            result_json JSON NULL,
            created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
            resolved_at DATETIME(6) NULL,
            INDEX agent_pending_session (session_id, status, created_at),
            INDEX agent_pending_workspace (workspace_id, status)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)


def upgrade_approval_outcomes(cursor) -> None:
    migration = "task_approval_outcomes"
    cursor.execute("SELECT name FROM schema_migrations WHERE name = %s", (migration,))
    if cursor.fetchone() is not None:
        return
    cursor.execute("""
        ALTER TABLE agent_pending_actions MODIFY COLUMN status
        ENUM('pending', 'approved', 'rejected', 'expired', 'failed') NOT NULL DEFAULT 'pending'
    """)
    cursor.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (migration,))


def upgrade_approval_verification(cursor) -> None:
    migration = "task_approval_verification"
    cursor.execute("SELECT name FROM schema_migrations WHERE name = %s", (migration,))
    if cursor.fetchone() is not None:
        return
    cursor.execute("""
        ALTER TABLE agent_pending_actions MODIFY COLUMN status
        ENUM('pending', 'approved', 'rejected', 'expired', 'failed', 'verifying') NOT NULL DEFAULT 'pending'
    """)
    cursor.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (migration,))


def _action_view(row: dict) -> PendingActionView:
    preview = json.loads(row["preview_json"])
    # Disclose the current city-change behavior on previously created pending cards.
    if (
        row["tool"] == "update_workspace_preferences"
        and row["status"] in ("pending", "verifying")
        and preview.get("城市") is not None
        and preview.get("通勤目的地") is None
    ):
        preview["通勤目的地"] = CITY_CHANGE_DESTINATION_PREVIEW
    options = []
    if row["tool"] == "save_external_candidate":
        arguments = json.loads(row["arguments_json"])
        selected = arguments.get("selected_ids", arguments.get("initial_ids"))
        for entry in arguments.get("entries", []):
            options.append(
                {
                    "id": entry["id"],
                    "title": entry["title"],
                    "monthly_rent_cny": entry["monthly_rent_cny"],
                    "selected": row["status"] not in ("rejected", "expired")
                    and (selected is None or entry["id"] in selected),
                }
            )
    return PendingActionView.model_validate(
        row
        | {
            "preview": preview,
            "save_options": options,
            "result": json.loads(row["result_json"]) if row["result_json"] else None,
            "created_at": row["created_at"].replace(tzinfo=UTC),
            "resolved_at": row["resolved_at"].replace(tzinfo=UTC)
            if row["resolved_at"]
            else None,
        }
    )


def latest_pending(
    cursor, workspace_id: str, session_id: str
) -> PendingActionView | None:
    cursor.execute(
        """
        SELECT * FROM agent_pending_actions
        WHERE session_id = %s AND workspace_id = %s AND status = 'pending'
        ORDER BY created_at DESC, id DESC LIMIT 1
        """,
        (session_id, workspace_id),
    )
    row = cursor.fetchone()
    return _action_view(row) if row else None


def list_resolved_actions(
    cursor, workspace_id: str, session_id: str
) -> list[PendingActionView]:
    cursor.execute(
        """
        SELECT * FROM agent_pending_actions
        WHERE session_id = %s AND workspace_id = %s AND status != 'pending'
        ORDER BY created_at ASC, id ASC
        """,
        (session_id, workspace_id),
    )
    return [_action_view(row) for row in cursor.fetchall()]


def find_action(
    cursor, workspace_id: str, session_id: str, action_id: str
) -> PendingActionView | None:
    cursor.execute(
        "SELECT * FROM agent_pending_actions WHERE workspace_id = %s AND session_id = %s AND id = %s",
        (workspace_id, session_id, action_id),
    )
    row = cursor.fetchone()
    return _action_view(row) if row and row["id"] == action_id else None


def create_action(
    cursor,
    workspace_id: str,
    session_id: str,
    tool: ApprovalTool,
    *,
    title: str,
    summary: str,
    arguments: dict,
    preview: dict,
) -> PendingActionView:
    action_id = uuid4().hex
    cursor.execute(
        """
        INSERT INTO agent_pending_actions
            (id, session_id, workspace_id, tool, title, summary, arguments_json, preview_json,
             created_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, UTC_TIMESTAMP(6))
        """,
        (
            action_id,
            session_id,
            workspace_id,
            tool,
            title,
            summary,
            json.dumps(arguments, ensure_ascii=False),
            json.dumps(preview, ensure_ascii=False),
        ),
    )
    cursor.execute("SELECT * FROM agent_pending_actions WHERE id = %s", (action_id,))
    return _action_view(cursor.fetchone())


def _action_row(cursor, workspace_id: str, session_id: str, action_id: str) -> dict:
    cursor.execute(
        """
        SELECT * FROM agent_pending_actions
        WHERE session_id = %s AND workspace_id = %s AND id = %s FOR UPDATE
        """,
        (session_id, workspace_id, action_id),
    )
    row = cursor.fetchone()
    if row is None or row["id"] != action_id:
        raise AgentError("action_not_found", "找不到该待审批操作。", 404)
    return row


def read_action(
    cursor, workspace_id: str, session_id: str, action_id: str
) -> PendingActionView:
    return _action_view(_action_row(cursor, workspace_id, session_id, action_id))


def select_entries(
    cursor, action: PendingActionView, selected_ids: list[str] | None
) -> None:
    if not action.save_options and selected_ids is None:
        return
    ids = [option.id for option in action.save_options]
    chosen = (
        [o.id for o in action.save_options if o.selected]
        if selected_ids is None
        else selected_ids
    )
    if not chosen or len(set(chosen)) != len(chosen) or not set(chosen) <= set(ids):
        raise AgentError(
            "invalid_selection", "请勾选卡片中的房源，不能重复或为空。", 422
        )
    row = _action_row(cursor, action.workspace_id, action.session_id, action.id)
    arguments = json.loads(row["arguments_json"])
    arguments["selected_ids"] = [key for key in ids if key in chosen]
    for option in action.save_options:
        option.selected = option.id in chosen
    cursor.execute(
        "UPDATE agent_pending_actions SET arguments_json = %s WHERE id = %s",
        (json.dumps(arguments, ensure_ascii=False), action.id),
    )


def accept_for_verification(cursor, action_id: str) -> None:
    cursor.execute(
        "UPDATE agent_pending_actions SET status = 'verifying' WHERE id = %s AND status = 'pending'",
        (action_id,),
    )


def resolve_action(
    cursor,
    workspace_id: str,
    session_id: str,
    action_id: str,
    *,
    approve: bool,
    execute: Callable[[ApprovalTool, dict], dict],
    accepted: bool = False,
) -> PendingActionView:
    # The caller holds the workspace and session locks for the entire write transaction.
    row = _action_row(cursor, workspace_id, session_id, action_id)

    action = _action_view(row)
    if action.status != "pending" and not (
        action.status == "verifying" and approve and accepted
    ):
        return resolved_decision(action, approve=approve)

    arguments = json.loads(row["arguments_json"])
    if "selected_ids" in arguments:
        arguments["entries"] = [
            entry
            for entry in arguments["entries"]
            if entry["id"] in arguments["selected_ids"]
        ]
    before = (
        undo.snapshot(cursor, workspace_id, action.tool, arguments) if approve else None
    )
    result = execute(action.tool, arguments) if approve else None
    if result is not None:
        undo.record(
            cursor, workspace_id, action_id, action.tool, arguments, before, result
        )
    return finish_action(cursor, action, "approved" if approve else "rejected", result)


def resolved_decision(
    action: PendingActionView, *, approve: bool, selected_ids: list[str] | None = None
) -> PendingActionView:
    if (
        approve
        and action.status in ("approved", "verifying", "failed")
        and action.save_options
    ):
        expected = {o.id for o in action.save_options if o.selected}
        submitted = selected_ids if selected_ids is not None else list(expected)
        if len(submitted) != len(expected) or set(submitted) != expected:
            raise AgentError(
                "action_selection_conflict", "该卡已处理，请核对实际勾选范围。"
            )
    if action.status == ("approved" if approve else "rejected"):
        return action
    if action.status == "rejected":
        raise AgentError("action_already_rejected", "该待审批操作已被拒绝。")
    if action.status == "approved":
        raise AgentError("action_already_approved", "该待审批操作已执行，无法拒绝。")
    if action.status == "expired":
        raise AgentError("action_expired", "该待审批操作已失效。")
    if action.status == "failed":
        if approve:
            return action
        raise AgentError("action_already_failed", "该批准已受理，执行失败。")
    if action.status == "verifying":
        if approve:
            return action
        raise AgentError("action_verifying", "该批准已受理，正在核实执行结果。")

    raise AgentError("action_pending", "该待审批操作尚未处理。")


def finish_action(
    cursor, action: PendingActionView, status: str, result: dict | None
) -> PendingActionView:
    if action.save_options and result is not None:
        result = result | {
            "selected_ids": [o.id for o in action.save_options if o.selected],
            "unselected_ids": [o.id for o in action.save_options if not o.selected],
        }
    cursor.execute(
        """
        UPDATE agent_pending_actions SET status = %s, result_json = %s, preview_json = %s,
            resolved_at = UTC_TIMESTAMP(6) WHERE id = %s
        """,
        (
            status,
            json.dumps(result, ensure_ascii=False) if result is not None else None,
            json.dumps(action.preview, ensure_ascii=False),
            action.id,
        ),
    )
    cursor.execute("SELECT * FROM agent_pending_actions WHERE id = %s", (action.id,))
    return _action_view(cursor.fetchone())


def execute_approved(
    tool: ApprovalTool, arguments: dict, facts: Facts, access: WriteAccess
) -> tuple[str, dict]:
    approval = TOOL_REGISTRY[tool].approval
    if approval is None:
        raise AgentError("tool_not_allowed", "当前消息没有授权此操作。")
    return approval.execute(arguments, facts, access)


def apply_approval(tool: ApprovalTool, args: BaseModel, call: ToolCall) -> str:
    approval = TOOL_REGISTRY[tool].approval
    if approval is None:
        raise AgentError("tool_not_allowed", "当前消息没有授权此操作。")
    request_text = call.text
    if (
        tool == "import_listing"
        and call.model is None
        and (source := broker_source(call.text))
    ):
        request_text = source[0]
    if declined_action(request_text, approval.keywords):
        raise AgentError(approval.declined_code, "已按你的要求暂缓这项操作。")

    if call.context.locked_search_fields.issuperset(SEARCH_FIELDS):
        if tool == "update_workspace_preferences":
            explicit = LONG_TERM_SEARCH.search(request_text) or requested_action(
                request_text, approval.keywords
            )
        elif tool == "record_workspace_memory":
            explicit = (
                REMEMBER_PREFERENCE.search(request_text)
                or LONG_TERM_SEARCH.search(request_text)
                or requested_action(request_text, approval.keywords)
            )
        else:
            explicit = True
        if not explicit:
            raise AgentError(approval.declined_code, "已按本次找房条件处理。")
    request = approval.prepare(args, call)
    access = require_write_access(call.access)
    if call.task_step and request.approval_tool is not None:
        raise AgentError(
            "viewing_requires_saved_listing",
            "该房源尚未保存到工作区，请先保存后再约看。",
        )
    if (
        call.model is None
        and not call.task_step
        and not approval.approval_required
        and request.approval_tool is None
        and approval.explicitly_requested(call.text)
    ):
        reply, call.trace.result = approval.execute(
            request.arguments, call.context.facts, access
        )
        if approval.sync_context is not None:
            approval.sync_context(call.context, call.trace.result)
        return reply

    if call.session_id is None:
        raise AgentError("session_required", "请在会话中确认这项操作。")
    action = access.create_pending_action(
        call.session_id, request.approval_tool or tool, request
    )
    call.trace.status = "needs_input"
    call.trace.result["pending_action"] = action.model_dump(mode="json")
    reply = f"请批准或拒绝这项操作：{request.summary}。"
    if action.tool == "manage_viewing":
        reply += "批准后仅更新本地日程，不会联系房东或中介。"
    return reply
