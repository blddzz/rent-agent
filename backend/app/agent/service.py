from collections.abc import Callable, Sequence
from sqlite3 import DatabaseError as SqliteError
from threading import Event
from time import perf_counter

from pydantic import ValidationError
from pymysql import MySQLError

from app.agent import approvals, store
from app.agent.context import prepare_messages
from app.agent.errors import TurnCancelled
from app.agent.models import (
    SEARCH_FIELDS,
    ApprovalTool,
    Context,
    ContextMetrics,
    PendingActionView,
    ReviseTaskInput,
    SessionView,
    Trace,
    Turn,
    TurnAttachment,
    TurnRequest,
)
from app.agent.policy import Decision, allowed_tools
from app.agent.policy import demo_decision as demo_decision
from app.agent.runtime_settings import effective_agent_settings
from app.agent.store import AgentError, load_for_turn, read_turn_request, save_turn
from app.agent.tool_registry import READ_ONLY_TOOLS as READ_ONLY_TOOLS
from app.agent.tool_registry import (
    TOOL_REGISTRY,
    BatchSaveFailure,
    ReadContext,
    ToolAccess,
    ToolCall,
    WriteContext,
)
from app.agent.tool_registry import candidate as candidate
from app.agent.turn_runner import MAX_AGENT_STEPS as MAX_AGENT_STEPS
from app.agent.turn_runner import TurnRunner, decide_turn
from app.agent.viewing_tasks import ViewingTask, read_task, save_task
from app.db import TransactionCursor
from app.integrations.listing_source_errors import ListingSourceError
from app.integrations.maps import get_map_provider
from app.integrations.model import Model, ModelError, settings
from app.rental import listings, viewings, workspaces

# Compatibility name for the read scope formerly defined here.
_TurnReadContext = ReadContext


def _queue_task_resume(cursor: TransactionCursor, task: ViewingTask) -> TurnRequest:
    task.pending_action_id = None
    task.status = "running"
    request = store.register_resume(cursor, task.session_id)
    task.resume_request_id = request.request_id
    return request


def resolve_workspace_action(
    workspace_id: str,
    session_id: str,
    action_id: str,
    *,
    approve: bool,
    selected_ids: list[str] | None = None,
) -> PendingActionView:
    receipt = _read_action_receipt(
        workspace_id, session_id, action_id, approve=approve, selected_ids=selected_ids
    )
    if receipt is not None:
        return receipt
    accepted = False
    try:
        with load_for_turn(
            session_id, None, workspace_id=workspace_id, lock_timeout=4
        ) as (
            cursor,
            context,
            elapsed,
        ):
            store.lock_turn_state(
                cursor, session_id, None, context, workspace_id=workspace_id
            )
            task = read_task(cursor, session_id)
            action = approvals.read_action(cursor, workspace_id, session_id, action_id)
            current = task is not None and task.pending_action_id == action_id
            pending = action.status == "pending"
            if not pending:
                return approvals.resolved_decision(
                    action, approve=approve, selected_ids=selected_ids
                )
            if approve:
                # Legacy synchronous turns have no task or checkbox submission.
                if task is None and action.save_options and selected_ids is None:
                    selected_ids = [option.id for option in action.save_options]
                approvals.select_entries(cursor, action, selected_ids)
            task_item = (
                next((item for item in task.items if item.action_id == action_id), None)
                if task is not None and current
                else None
            )
            if task and task_item is not None and approve and pending:
                # Commit the decision before attempting the write. Keep the turn lock so
                # a verifier cannot decide the write rolled back while it is in progress.
                accepted = True
                task.status = "verifying"
                approvals.accept_for_verification(cursor, action.id)
                save_task(cursor, task)
                cursor.connection.commit()
                store.lock_turn_state(
                    cursor, session_id, None, context, workspace_id=workspace_id
                )
                task = read_task(cursor, session_id)
                if (
                    not task
                    or task.status != "verifying"
                    or task.pending_action_id != action_id
                ):
                    return approvals.read_action(
                        cursor, workspace_id, session_id, action_id
                    )

            if accepted and task and task.stop_requested:
                action = approvals.finish_action(
                    cursor, action, "failed", _not_applied()
                )
            else:
                action = _resolve_action(
                    cursor,
                    workspace_id,
                    session_id,
                    action_id,
                    approve=approve,
                    context=context,
                    task_action=action if accepted else None,
                )
            if task and current and pending:
                if task_item is not None:
                    _record_task_action(cursor, task, action, context, elapsed)
                else:
                    task.status = "completed"
                    task.pending_action_id = None
                    save_task(cursor, task)
            resume = _action_resume(cursor, task, action_id)
    except store.TurnBusy:
        # The decision can commit between the first read and acquiring the turn lock.
        receipt = _read_action_receipt(
            workspace_id,
            session_id,
            action_id,
            approve=approve,
            selected_ids=selected_ids,
        )
        if receipt is None:
            raise
        return receipt
    except (MySQLError, SqliteError):
        if not accepted:
            raise
        try:
            recovered = verify_workspace_action(workspace_id, session_id, action_id)
        except (store.TurnBusy, MySQLError, SqliteError):
            from app.agent.stream import schedule_approval_verification

            schedule_approval_verification(workspace_id, session_id, action_id)
            raise
        if recovered is None:
            raise
        return recovered

    _dispatch_resume(workspace_id, session_id, resume)
    return action


def _read_action_receipt(
    workspace_id: str,
    session_id: str,
    action_id: str,
    *,
    approve: bool,
    selected_ids: list[str] | None = None,
) -> PendingActionView | None:
    # A committed decision can be read while the writer or the next step holds the turn lock.
    with store.connect() as connection, connection.cursor() as cursor:
        store.authorized_session(cursor, session_id, None, workspace_id=workspace_id)
        action = approvals.find_action(cursor, workspace_id, session_id, action_id)
        if action is None or action.status == "pending":
            return None
        receipt = approvals.resolved_decision(
            action, approve=approve, selected_ids=selected_ids
        )
        if receipt.status == "verifying":
            from app.agent.stream import schedule_approval_verification

            schedule_approval_verification(workspace_id, session_id, action_id)
            return receipt
        resume = _action_resume(cursor, read_task(cursor, session_id), action_id)
    _dispatch_resume(workspace_id, session_id, resume)
    return receipt


def _resolve_action(
    cursor: TransactionCursor,
    workspace_id: str,
    session_id: str,
    action_id: str,
    *,
    approve: bool,
    context: Context,
    task_action: PendingActionView | None,
) -> PendingActionView:
    def execute_write(tool: ApprovalTool, arguments: dict) -> dict:
        workspace = workspaces.require_workspace(cursor, workspace_id, lock="update")
        session = store.authorized_session(
            cursor, session_id, None, workspace_id=workspace_id, lock=True
        )
        facts = store.read_facts(session, workspace)
        _, result = approvals.execute_approved(
            tool, arguments, facts, WriteContext(cursor, workspace_id)
        )
        context.facts = facts
        if "listing_id" in result:
            cursor.execute(
                "UPDATE agent_sessions SET facts_json = %s, updated_at = UTC_TIMESTAMP(6) WHERE id = %s",
                (facts.session_json(), session_id),
            )
        elif SEARCH_FIELDS.keys() & result.keys():
            cursor.execute(
                "UPDATE agent_sessions SET updated_at = UTC_TIMESTAMP(6) WHERE id = %s",
                (session_id,),
            )
        return result

    if task_action:
        cursor.execute("SAVEPOINT task_approval")
    try:
        action = approvals.resolve_action(
            cursor,
            workspace_id,
            session_id,
            action_id,
            approve=approve,
            execute=execute_write,
            accepted=task_action is not None,
        )
    except (
        AgentError,
        ListingSourceError,
        listings.ListingNotFound,
        viewings.ViewingError,
        workspaces.WorkspaceError,
    ) as error:
        if task_action is None:
            raise
        cursor.execute("ROLLBACK TO SAVEPOINT task_approval")
        detail: dict = (
            error.detail
            if isinstance(error, viewings.ViewingError)
            else {
                "code": "listing_not_found"
                if isinstance(error, listings.ListingNotFound)
                else error.code,
                "message": str(error),
            }
        )
        if isinstance(error, BatchSaveFailure):
            detail.update(failures=error.failures, retry_ids=error.retry_ids)
        action = approvals.finish_action(cursor, task_action, "failed", detail)
    if task_action:
        cursor.execute("RELEASE SAVEPOINT task_approval")
    return action


def _not_applied() -> dict:
    return {"code": "approval_not_applied", "message": "已核实这次批准的变更未生效。"}


def _record_task_action(
    cursor: TransactionCursor,
    task: ViewingTask,
    action: PendingActionView,
    context: Context,
    elapsed: float,
) -> None:
    item = next(item for item in task.items if item.action_id == action.id)
    item.record_action(action)
    if action.status == "approved" and item.tool == "manage_viewing":
        item.appointment_id = (action.result or {}).get("appointment_id")
    elif action.status == "failed":
        code = (action.result or {}).get("code")
        if item.tool == "save_external_candidate" and not task.stop_requested:
            task.retry_save(item, action)
        elif code == "approval_not_applied" and not task.stop_requested:
            # Keep the receipt ID until a new card is published for a fresh decision.
            item.status = "queued"
            item.reason = None
        elif item.tool == "manage_viewing":
            item.approval_failure = code

    if task.stop_requested:
        _save_stopped_task(cursor, task, context, elapsed, perf_counter())
        return
    # A lone resolved card has no remaining calls. Finish under the same lock
    # so a subsequent message cannot race a background no-op.
    if (
        len(task.items) == 1
        and action.status in ("approved", "rejected")
        and not any(entry.status == "pending" for entry in task.inputs)
    ):
        task.status = "completed"
        task.pending_action_id = None
        if item.tool == "manage_viewing":
            save_turn(
                cursor,
                task.session_id,
                context,
                "",
                task.result_reply(),
                task.mode,
                Trace(tool="direct_reply", arguments={}, decision_source="rule"),
                ContextMetrics(
                    load_ms=elapsed,
                    sql_queries=context.load_sql_queries,
                    estimated_input_tokens=0,
                    output_reserved=0,
                ),
                started_at=perf_counter(),
                task=task,
            )
            return
    else:
        _queue_task_resume(cursor, task)
    save_task(cursor, task)


def _action_resume(
    cursor: TransactionCursor, task: ViewingTask | None, action_id: str
) -> TurnRequest | None:
    if (
        task is not None
        and task.status == "running"
        and task.resume_request_id is not None
        and any(item.action_id == action_id for item in task.items)
    ):
        return store.read_turn_request(cursor, task.session_id, task.resume_request_id)
    return None


def _dispatch_resume(
    workspace_id: str, session_id: str, resume: TurnRequest | None
) -> None:
    if resume is not None and resume.status == "running":
        from app.agent.stream import start_turn

        start_turn(session_id, None, resume, workspace_id=workspace_id)


def verify_workspace_action(
    workspace_id: str, session_id: str, action_id: str
) -> PendingActionView | None:
    with load_for_turn(session_id, None, workspace_id=workspace_id, lock_timeout=4) as (
        cursor,
        context,
        elapsed,
    ):
        store.lock_turn_state(
            cursor, session_id, None, context, workspace_id=workspace_id
        )
        task = read_task(cursor, session_id)
        action = approvals.read_action(cursor, workspace_id, session_id, action_id)
        if task and task.status == "verifying" and task.pending_action_id == action_id:
            if action.status == "verifying":
                # The approval outcome and business write commit atomically. With the
                # turn lock held, an unchanged row proves this attempt did not commit.
                action = approvals.finish_action(
                    cursor, action, "failed", _not_applied()
                )
            _record_task_action(cursor, task, action, context, elapsed)
        elif action.status == "pending":
            return None
        resume = _action_resume(cursor, task, action_id)
    _dispatch_resume(workspace_id, session_id, resume)
    return action


def revise_viewing_task(
    workspace_id: str, session_id: str, task_id: str, data: ReviseTaskInput
) -> SessionView:
    revision_conflict = "待审批操作已变动，请核对任务当前进度。"
    with store.connect() as connection, connection.cursor() as cursor:
        store.authorized_session(cursor, session_id, None, workspace_id=workspace_id)
        existing = approvals.find_action(
            cursor, workspace_id, session_id, data.pending_action_id
        )
        if existing is None or existing.status != "pending":
            raise AgentError("task_revision_conflict", revision_conflict)
    started = perf_counter()
    with load_for_turn(session_id, None, workspace_id=workspace_id, lock_timeout=4) as (
        cursor,
        context,
        elapsed,
    ):
        store.lock_turn_state(
            cursor, session_id, None, context, workspace_id=workspace_id
        )
        task = read_task(cursor, session_id)
        action = approvals.latest_pending(cursor, workspace_id, session_id)
        if (
            task is None
            or task.id != task_id
            or not task.can_revise_action(data.pending_action_id)
            or action is None
            or action.id != data.pending_action_id
        ):
            raise AgentError("task_revision_conflict", revision_conflict)
        approvals.finish_action(cursor, action, "expired", {"code": "task_revised"})
        task.revision_text = data.text
        resume = _queue_task_resume(cursor, task)
        save_turn(
            cursor,
            session_id,
            context,
            data.text,
            "",
            task.mode,
            Trace(tool="direct_reply", arguments={}, decision_source="rule"),
            ContextMetrics(
                load_ms=elapsed,
                sql_queries=context.load_sql_queries,
                estimated_input_tokens=0,
                output_reserved=0,
            ),
            started_at=started,
            task=task,
        )
    _dispatch_resume(workspace_id, session_id, resume)
    return store.read_session(
        session_id, None, None, task.mode, workspace_id=workspace_id
    )


def stop_viewing_task(workspace_id: str, session_id: str, task_id: str) -> SessionView:
    if not _stop_during_verification(workspace_id, session_id, task_id):
        _stop_active_task(workspace_id, session_id, task_id)
    return store.read_session(
        session_id, None, None, settings().mode, workspace_id=workspace_id
    )


def _stop_during_verification(workspace_id: str, session_id: str, task_id: str) -> bool:
    # An accepted write owns the turn lock. Record the stop independently of it
    # so verification can finish without dispatching any of the remaining items.
    with store.connect() as connection, connection.cursor() as cursor:
        workspaces.require_workspace(cursor, workspace_id, lock="update")
        store.authorized_session(
            cursor, session_id, None, workspace_id=workspace_id, lock=True
        )
        task = read_task(cursor, session_id, task_id)
        if task is None:
            raise AgentError("task_not_found", "找不到该任务。", 404)
        if task.status != "verifying":
            return False
        if not task.stop_requested:
            task.stop_requested = True
            save_task(cursor, task)
            connection.commit()
        return True


def _stop_active_task(workspace_id: str, session_id: str, task_id: str) -> None:
    started = perf_counter()
    request_id = None
    with load_for_turn(
        session_id, None, workspace_id=workspace_id, lock_state=True
    ) as (
        cursor,
        context,
        elapsed,
    ):
        task = read_task(cursor, session_id, task_id)
        if task is None:
            raise AgentError("task_not_found", "找不到该任务。", 404)
        action = approvals.latest_pending(cursor, workspace_id, session_id)
        owns_pending = action is not None and task.pending_action_id == action.id
        if owns_pending or task.status in (
            "running",
            "waiting_approval",
            "waiting_input",
            "waiting_continue",
        ):
            if action is not None and owns_pending:
                approvals.finish_action(
                    cursor, action, "expired", {"code": "task_stopped"}
                )
            request_id = task.resume_request_id
            _save_stopped_task(cursor, task, context, elapsed, started)
        elif task.status == "verifying":
            # The decision may have committed before this stop acquired the turn lock.
            task.stop_requested = True
            save_task(cursor, task)
    if request_id is not None:
        from app.agent.stream import cancel_turn

        cancel_turn(session_id, request_id)


def _save_stopped_task(
    cursor: TransactionCursor,
    task: ViewingTask,
    context: Context,
    elapsed: float,
    started: float,
) -> None:
    if task.resume_request_id is not None:
        cursor.execute(
            "UPDATE agent_turn_requests SET status = 'failed', error_code = 'turn_cancelled' "
            "WHERE session_id = %s AND request_id = %s AND status = 'running'",
            (task.session_id, task.resume_request_id),
        )
    for item in task.items:
        if item.status in ("queued", "pending"):
            item.status = "stopped"
            item.reason = "你已中止本轮任务"
    task.status = "stopped"
    task.continue_after_turn_id = None
    task.deferred.clear()
    task.question = None
    for task_input in task.inputs:
        if task_input.status == "pending":
            task_input.status = "unapplied"
    task.pending_action_id = task.resume_request_id = None
    task.stop_requested = False
    task.revision_text = None
    save_turn(
        cursor,
        task.session_id,
        context,
        task.initial_text if task.last_turn_id is None else "",
        task.result_reply() if task.items else "已中止本轮任务。",
        task.mode,
        Trace(tool="direct_reply", arguments={}, decision_source="rule"),
        ContextMetrics(
            load_ms=elapsed,
            sql_queries=context.load_sql_queries,
            estimated_input_tokens=0,
            output_reserved=0,
        ),
        started_at=started,
        task=task,
    )


def fail_viewing_task_resume(
    workspace_id: str, session_id: str, request_id: str, error: AgentError
) -> None:
    started = perf_counter()
    with load_for_turn(session_id, None, workspace_id=workspace_id, lock_timeout=4) as (
        cursor,
        context,
        elapsed,
    ):
        store.lock_turn_state(
            cursor, session_id, None, context, workspace_id=workspace_id
        )
        task = read_task(cursor, session_id)
        if task is None or task.resume_request_id != request_id:
            return
        for item in task.items:
            if item.status in ("queued", "pending"):
                item.status = "failed"
                item.reason = str(error)
        for task_input in task.inputs:
            if task_input.status == "pending":
                task_input.status = "unapplied"
        task.status = "completed"
        task.pending_action_id = task.resume_request_id = None
        task.revision_text = None
        save_turn(
            cursor,
            session_id,
            context,
            "",
            task.result_reply() if task.items else str(error),
            task.mode,
            Trace(
                tool="direct_reply",
                arguments={},
                decision_source="rule",
                status="error",
                result={"code": error.code},
            ),
            ContextMetrics(
                load_ms=elapsed,
                sql_queries=context.load_sql_queries,
                estimated_input_tokens=0,
                output_reserved=0,
            ),
            request_id,
            started_at=started,
            task=task,
        )


def execute(
    decision: Decision,
    text: str,
    context: Context,
    access: ToolAccess,
    model: Model | None = None,
    *,
    source_text: str | None = None,
    session_id: str | None = None,
    task_step: bool = False,
) -> tuple[str, Trace]:
    trace = Trace(
        tool=decision.name,
        arguments=decision.arguments if isinstance(decision.arguments, dict) else {},
        decision_source=decision.source,
    )
    try:
        tools = allowed_tools(text, mode="model" if model is not None else "demo")
        if decision.name not in tools:
            raise AgentError("tool_not_allowed", "当前消息没有授权此操作。")
        args = TOOL_REGISTRY[decision.name].arguments.model_validate(decision.arguments)
        return apply_tool(
            decision.name,
            args,
            text,
            context,
            access,
            trace,
            model,
            source_text=source_text,
            session_id=session_id,
            task_step=task_step,
        ), trace
    except ValidationError as error:
        trace.status = "needs_input"
        trace.result = {
            "code": "invalid_arguments",
            "fields": [".".join(map(str, issue["loc"])) for issue in error.errors()],
        }
        return "工具参数不完整或格式有误，请核对：" + "、".join(
            trace.result["fields"]
        ), trace
    except TurnCancelled:
        raise
    except (AgentError, workspaces.WorkspaceError) as error:
        trace.status = "blocked"
        trace.result = {"code": error.code}
        return str(error), trace
    except viewings.ViewingError as error:
        trace.status = "blocked"
        trace.result = error.detail
        return str(error), trace
    except ListingSourceError as error:
        trace.status = "blocked"
        trace.result = {"code": error.code, "setup_command": error.setup_command}
        return str(error), trace
    except listings.ListingNotFound:
        trace.status = "blocked"
        trace.result = {"code": "listing_not_found"}
        return "找不到所选房源，请重新筛选。", trace
    except ModelError as error:
        trace.status = "error"
        trace.result = {"code": "model_unavailable"}
        return str(error), trace


def apply_tool(
    name,
    args,
    text,
    context: Context,
    access: ToolAccess,
    trace: Trace,
    model: Model | None,
    *,
    source_text: str | None = None,
    session_id: str | None = None,
    task_step: bool = False,
) -> str:
    spec = TOOL_REGISTRY.get(name)
    if spec is None:
        raise AgentError("tool_not_allowed", "当前消息没有授权此操作。")
    return spec.dispatch(
        args,
        ToolCall(
            name=name,
            text=text,
            context=context,
            access=access,
            trace=trace,
            model=model,
            source_text=source_text,
            session_id=session_id,
            task_step=task_step,
        ),
    )


def run_turn(
    session_id: str,
    token: str | None,
    text: str,
    *,
    request_id: str | None = None,
    workspace_id: str | None = None,
    exclude_listing_ids: Sequence[str] = (),
    attachments: Sequence[TurnAttachment] = (),
    on_progress: Callable[[dict], None] | None = None,
    on_delta: Callable[[str], None] | None = None,
    cancel_event: Event | None = None,
) -> Turn:
    return TurnRunner(
        settings=lambda: effective_agent_settings(settings()),
        load_for_turn=load_for_turn,
        read_turn_request=read_turn_request,
        save_turn=save_turn,
        prepare_messages=prepare_messages,
        decide_turn=decide_turn,
        get_map_provider=get_map_provider,
        execute=execute,
    ).run(
        session_id,
        token,
        text,
        request_id=request_id,
        workspace_id=workspace_id,
        exclude_listing_ids=exclude_listing_ids,
        attachments=attachments,
        on_progress=on_progress,
        on_delta=on_delta,
        cancel_event=cancel_event,
    )
