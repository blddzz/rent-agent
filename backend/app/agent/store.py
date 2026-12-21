import hashlib
import hmac
import json
from contextlib import contextmanager
from datetime import UTC, datetime
from secrets import token_urlsafe
from sqlite3 import OperationalError
from threading import Event
from time import perf_counter
from typing import Literal
from uuid import uuid4

from app.agent.approvals import latest_pending, list_resolved_actions
from app.agent.errors import AgentError as AgentError
from app.agent.errors import TurnCancellation, check_cancelled
from app.agent.models import (
    DEFAULT_SESSION_TITLE,
    SEARCH_FIELDS,
    ActiveMemory,
    ActiveSkill,
    ActiveTurn,
    Context,
    ContextMetrics,
    Credentials,
    Facts,
    Pending,
    RewindResult,
    SessionSummary,
    SessionView,
    TaskView,
    Trace,
    Turn,
    TurnRequest,
    TurnSnapshot,
    WorkspaceSessionCreated,
)
from app.agent.viewing_tasks import (
    ViewingTask,
    initialize_viewing_tasks,
    inputs_for_turns,
    read_task,
    save_task,
)
from app.db import SqliteConnection, connect
from app.rental.documents import WorkspaceDocumentSummary, document_summaries
from app.rental.skills import enabled_skill_fields
from app.rental.workspaces import DEFAULT_WORKSPACE, require_workspace


class TurnBusy(AgentError):
    def __init__(self) -> None:
        super().__init__("turn_in_progress", "这条会话还在处理上一条消息。")


def initialize_agent(cursor) -> None:
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS agent_sessions (
            id VARCHAR(32) PRIMARY KEY,
            token_hash CHAR(64) NOT NULL,
            facts_json JSON NOT NULL,
            pending_json JSON NULL,
            summary TEXT NOT NULL,
            summarized_through BIGINT UNSIGNED NOT NULL DEFAULT 0,
            workspace_id VARCHAR(32) NOT NULL DEFAULT 'default',
            title VARCHAR(120) NOT NULL DEFAULT '新对话',
            updated_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
            archived TINYINT(1) NOT NULL DEFAULT 0,
            INDEX agent_workspace_sessions (workspace_id, archived, updated_at, id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS agent_rewind_receipts (
            request_hash VARCHAR(64) PRIMARY KEY,
            workspace_id VARCHAR(32) NOT NULL,
            result_json JSON NOT NULL
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS agent_turns (
            id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
            session_id VARCHAR(32) NOT NULL,
            user_text TEXT NOT NULL,
            assistant_text TEXT NOT NULL,
            mode ENUM('demo', 'model') NOT NULL,
            metrics_json JSON NOT NULL,
            FOREIGN KEY (session_id) REFERENCES agent_sessions(id),
            INDEX agent_history (session_id, id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS agent_turn_snapshots (
            turn_id BIGINT UNSIGNED PRIMARY KEY,
            session_id VARCHAR(32) NOT NULL,
            facts_json JSON NOT NULL,
            pending_json JSON NULL,
            summary TEXT NOT NULL,
            summarized_through BIGINT UNSIGNED NOT NULL DEFAULT 0,
            FOREIGN KEY (turn_id) REFERENCES agent_turns(id),
            FOREIGN KEY (session_id) REFERENCES agent_sessions(id),
            INDEX agent_turn_snapshots_session (session_id, turn_id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS agent_turn_requests (
            session_id VARCHAR(32) NOT NULL,
            request_id CHAR(32) NOT NULL,
            user_text TEXT NOT NULL,
            status ENUM('running', 'completed', 'failed') NOT NULL,
            tool VARCHAR(64) NULL,
            turn_id BIGINT UNSIGNED NULL,
            error_code VARCHAR(64) NULL,
            error_message VARCHAR(200) NULL,
            PRIMARY KEY (session_id, request_id),
            INDEX agent_active_requests (session_id, status),
            FOREIGN KEY (session_id) REFERENCES agent_sessions(id),
            FOREIGN KEY (turn_id) REFERENCES agent_turns(id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS agent_tool_runs (
            turn_id BIGINT UNSIGNED PRIMARY KEY,
            tool_run_json JSON NOT NULL,
            FOREIGN KEY (turn_id) REFERENCES agent_turns(id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)
    initialize_viewing_tasks(cursor)


def create_session() -> Credentials:
    with connect() as connection, connection.cursor() as cursor:
        workspace = require_workspace(cursor, DEFAULT_WORKSPACE, lock="share")
        credentials = insert_session(cursor, workspace["id"], DEFAULT_SESSION_TITLE)
        connection.commit()
    return Credentials(id=credentials.id, token=credentials.token)


def create_workspace_session(
    workspace_id: str, title: str | None
) -> WorkspaceSessionCreated:
    with connect() as connection, connection.cursor() as cursor:
        workspace = require_workspace(cursor, workspace_id, lock="share")
        credentials = insert_session(
            cursor,
            workspace["id"],
            title or DEFAULT_SESSION_TITLE,
        )
        connection.commit()
    return credentials


def insert_session(cursor, workspace_id: str, title: str) -> WorkspaceSessionCreated:
    credentials = WorkspaceSessionCreated(
        id=uuid4().hex, token=token_urlsafe(32), workspace_id=workspace_id, title=title
    )
    cursor.execute(
        """
        INSERT INTO agent_sessions (id, token_hash, facts_json, summary, workspace_id, title, updated_at)
        VALUES (%s, %s, %s, '', %s, %s, UTC_TIMESTAMP(6))
        """,
        (
            credentials.id,
            token_hash(credentials.token),
            Facts().session_json(),
            workspace_id,
            title,
        ),
    )
    return credentials


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def authorized_session(
    cursor,
    session_id: str,
    token: str | None,
    *,
    workspace_id: str | None = None,
    lock: bool = False,
    include_profile: bool = False,
) -> dict:
    columns = "s.*"
    join = ""
    if include_profile:
        columns += (
            ", w.city, w.max_monthly_rent_cny, w.lease_months"
            ", w.destination_address, w.preferences_text"
        )
        join = " LEFT JOIN workspaces w ON w.id = s.workspace_id"
    where = "s.id = %s"
    params = (session_id,)
    if workspace_id is not None:
        where += " AND s.workspace_id = %s AND s.archived = 0"
        params += (workspace_id,)
    cursor.execute(
        f"SELECT {columns} FROM agent_sessions s{join} WHERE {where}"
        + (" FOR UPDATE" if lock else ""),
        params,
    )
    row = cursor.fetchone()
    if workspace_id is not None:
        if row is None or row["workspace_id"] != workspace_id:
            raise AgentError("session_not_found", "找不到该会话。", 404)
    elif (
        row is None
        or token is None
        or not hmac.compare_digest(row["token_hash"], token_hash(token))
    ):
        raise AgentError("session_unauthorized", "会话凭据无效。", 401)
    return row


SESSION_SUMMARY_SQL = """
    SELECT s.id, s.workspace_id, s.title, s.updated_at,
        (s.pending_json IS NOT NULL OR EXISTS (
            SELECT 1 FROM agent_pending_actions a
            WHERE a.session_id = s.id AND a.workspace_id = s.workspace_id AND a.status = 'pending'
        )) AS has_pending,
        (SELECT COUNT(*) FROM agent_turns t WHERE t.session_id = s.id) AS turn_count,
        COALESCE(latest.mode, %s) AS mode, LEFT(latest.assistant_text, 120) AS last_message_preview
    FROM agent_sessions s
    LEFT JOIN agent_turns latest ON latest.id = (
        SELECT t.id FROM agent_turns t WHERE t.session_id = s.id ORDER BY t.id DESC LIMIT 1
    )
    WHERE s.workspace_id = %s AND s.archived = 0
"""


def read_session_summary(row: dict) -> SessionSummary:
    return SessionSummary.model_validate(
        row | {"updated_at": row["updated_at"].replace(tzinfo=UTC)}
    )


def list_workspace_sessions(workspace_id: str, mode) -> list[SessionSummary]:
    with connect() as connection, connection.cursor() as cursor:
        require_workspace(cursor, workspace_id)
        cursor.execute(
            SESSION_SUMMARY_SQL + " ORDER BY s.updated_at DESC, s.id DESC",
            (mode, workspace_id),
        )
        return [read_session_summary(row) for row in cursor.fetchall()]


def rename_workspace_session(
    workspace_id: str, session_id: str, title: str, mode
) -> SessionSummary:
    with connect() as connection, connection.cursor() as cursor:
        authorized_session(
            cursor, session_id, None, workspace_id=workspace_id, lock=True
        )
        cursor.execute(
            "UPDATE agent_sessions SET title = %s, updated_at = UTC_TIMESTAMP(6) WHERE id = %s",
            (title, session_id),
        )
        cursor.execute(
            SESSION_SUMMARY_SQL + " AND s.id = %s", (mode, workspace_id, session_id)
        )
        summary = read_session_summary(cursor.fetchone())
        connection.commit()
    return summary


def archive_workspace_session(workspace_id: str, session_id: str) -> None:
    with connect() as connection, connection.cursor() as cursor:
        authorized_session(
            cursor, session_id, None, workspace_id=workspace_id, lock=True
        )
        cursor.execute(
            "UPDATE agent_sessions SET archived = 1 WHERE id = %s", (session_id,)
        )
        connection.commit()


TURNS_SQL = """
    SELECT t.id, t.user_text, t.assistant_text, t.mode, t.metrics_json, r.tool_run_json, a.task_id
    FROM agent_turns t JOIN agent_tool_runs r ON r.turn_id = t.id
    LEFT JOIN agent_task_turns a ON a.turn_id = t.id WHERE t.session_id = %s
"""


def read_turn(row: dict) -> Turn:
    return Turn(
        id=row["id"],
        text=row["user_text"],
        reply=row["assistant_text"],
        mode=row["mode"],
        trace=Trace.model_validate_json(row["tool_run_json"]),
        metrics=ContextMetrics.model_validate_json(row["metrics_json"]),
        task_id=row.get("task_id"),
    )


def read_turn_request(cursor, session_id: str, request_id: str) -> TurnRequest | None:
    cursor.execute(
        """
        SELECT q.request_id, q.user_text AS request_text, q.status, q.tool, q.error_code,
               q.error_message, t.id, t.user_text, t.assistant_text, t.mode, t.metrics_json,
               r.tool_run_json, a.task_id
        FROM agent_turn_requests q
        LEFT JOIN agent_turns t ON t.id = q.turn_id
        LEFT JOIN agent_tool_runs r ON r.turn_id = t.id
        LEFT JOIN agent_task_turns a ON a.turn_id = t.id
        WHERE q.session_id = %s AND q.request_id = %s
        """,
        (session_id, request_id),
    )
    row = cursor.fetchone()
    if row is None:
        return None
    return TurnRequest(
        request_id=row["request_id"],
        text=row["request_text"],
        status=row["status"],
        tool=row["tool"],
        error_code=row["error_code"],
        error_message=row["error_message"],
        turn=read_turn(row) if row["id"] is not None else None,
    )


def active_turn_request(cursor, session_id: str) -> ActiveTurn | None:
    cursor.execute(
        "SELECT request_id, user_text AS text, tool FROM agent_turn_requests WHERE session_id = %s AND status = 'running' LIMIT 1",
        (session_id,),
    )
    row = cursor.fetchone()
    return ActiveTurn.model_validate(row) if row else None


def register_turn(
    session_id: str,
    token: str | None,
    request_id: str,
    text: str,
    *,
    workspace_id: str | None = None,
    exclude_listing_ids: list[str] | None = None,
    task_mode: Literal["demo", "model"] | None = None,
) -> TurnRequest:
    with connect() as connection, connection.cursor() as cursor:
        authorized_session(
            cursor, session_id, token, workspace_id=workspace_id, lock=True
        )
        existing = read_turn_request(cursor, session_id, request_id)
        if existing:
            if existing.text != text:
                raise AgentError(
                    "turn_request_conflict", "这个请求编号已经用于另一条消息。"
                )
            if existing.turn is not None:
                existing.task_id = existing.turn.task_id
            elif (
                task_mode is not None
                and (active := read_task(cursor, session_id))
                and active.initial_request_id == request_id
            ):
                existing.task_id = active.id
            return existing
        if active_turn_request(cursor, session_id):
            raise AgentError("turn_in_progress", "这条会话还在处理上一条消息。")
        require_no_active_task(read_task(cursor, session_id))
        cursor.execute(
            "INSERT INTO agent_turn_requests (session_id, request_id, user_text, status) VALUES (%s, %s, %s, 'running')",
            (session_id, request_id, text),
        )
        task_id = None
        if task_mode is not None:
            task_id = uuid4().hex
            save_task(
                cursor,
                ViewingTask(
                    id=task_id,
                    session_id=session_id,
                    mode=task_mode,
                    status="running",
                    exclude_listing_ids=exclude_listing_ids or [],
                    initial_text=text,
                    initial_request_id=request_id,
                    resume_request_id=request_id,
                ),
            )
        connection.commit()
        return TurnRequest(
            request_id=request_id,
            text=text,
            status="running",
            task_id=task_id,
        )


def turn_request_status(session_id: str, request_id: str) -> TurnRequest:
    with connect() as connection, connection.cursor() as cursor:
        request = read_turn_request(cursor, session_id, request_id)
    if request is None:
        raise AgentError("turn_request_missing", "没有找到这轮请求。", 404)
    return request


def register_resume(cursor, session_id: str) -> TurnRequest:
    request_id = uuid4().hex
    cursor.execute(
        "INSERT INTO agent_turn_requests (session_id, request_id, user_text, status) VALUES (%s, %s, '', 'running')",
        (session_id, request_id),
    )
    return TurnRequest(request_id=request_id, text="", status="running")


def require_no_active_task(task: ViewingTask | None) -> None:
    if task is None:
        return
    if task.status == "waiting_approval":
        raise AgentError(
            "task_waiting_approval", "请先处理当前待审批操作，或中止本轮任务。"
        )
    if task.status == "waiting_continue":
        raise AgentError("task_waiting_continue", "请先继续或中止本轮任务。")
    if task.status == "waiting_input":
        raise AgentError("task_waiting_input", "请先补答当前问题，或中止本轮任务。")
    if task.status in ("running", "verifying"):
        raise TurnBusy()


def require_workspace_session(workspace_id: str, session_id: str) -> None:
    with connect() as connection, connection.cursor() as cursor:
        authorized_session(cursor, session_id, None, workspace_id=workspace_id)


def record_request_tool(session_id: str, request_id: str, tool: str) -> None:
    with connect() as connection, connection.cursor() as cursor:
        cursor.execute(
            "UPDATE agent_turn_requests SET tool = %s WHERE session_id = %s AND request_id = %s AND status = 'running'",
            (tool, session_id, request_id),
        )
        connection.commit()


def fail_turn_request(session_id: str, request_id: str, error: AgentError) -> None:
    with connect() as connection, connection.cursor() as cursor:
        cursor.execute(
            "SELECT id FROM agent_sessions WHERE id = %s FOR UPDATE", (session_id,)
        )
        task = read_task(cursor, session_id)
        cursor.execute(
            """
            UPDATE agent_turn_requests SET status = 'failed', error_code = %s, error_message = %s
            WHERE session_id = %s AND request_id = %s AND status = 'running'
            """,
            (error.code, str(error)[:200], session_id, request_id),
        )
        if (
            cursor.rowcount == 1
            and task is not None
            and task.status == "running"
            and task.resume_request_id == request_id
        ):
            task.status = "stopped" if error.code == "turn_cancelled" else "completed"
            task.resume_request_id = None
            for item in task.inputs:
                if item.status == "pending":
                    item.status = "unapplied"
            save_task(cursor, task)
        connection.commit()


def read_session(
    session_id: str,
    token: str | None,
    before: int | None,
    mode,
    *,
    workspace_id: str | None = None,
) -> SessionView:
    with connect() as connection, connection.cursor() as cursor:
        if isinstance(connection, SqliteConnection):
            # Read the task status, its cards and their turns from the same snapshot.
            cursor.execute("BEGIN")
        row = authorized_session(
            cursor, session_id, token, workspace_id=workspace_id, include_profile=True
        )
        return _read_session_view(cursor, row, before, mode)


def read_facts(row: dict, workspace: dict) -> Facts:
    # Older sessions and rewind snapshots may contain their last search filters.
    facts = Facts.model_validate_json(row["facts_json"])
    return facts.model_copy(update={field: workspace[field] for field in SEARCH_FIELDS})


def _read_session_view(cursor, row: dict, before: int | None, mode) -> SessionView:
    session_id = row["id"]
    if before is None:
        cursor.execute(TURNS_SQL + " ORDER BY t.id DESC LIMIT 31", (session_id,))
    else:
        cursor.execute(
            TURNS_SQL + " AND t.id < %s ORDER BY t.id DESC LIMIT 31",
            (session_id, before),
        )
    records = cursor.fetchall()
    active = active_turn_request(cursor, session_id) if before is None else None
    task = read_task(cursor, session_id)
    if (
        task
        and active
        and active.request_id == task.resume_request_id
        and active.request_id != task.initial_request_id
    ):
        active = None
    task_view = None
    if task and (
        task.status
        in (
            "running",
            "waiting_approval",
            "waiting_input",
            "waiting_continue",
            "verifying",
        )
        or (records and records[0]["task_id"] == task.id)
    ):
        task_view = TaskView.model_validate(task.model_dump())
    pending_action = latest_pending(cursor, row["workspace_id"], session_id)
    if task_view is not None and task is not None and pending_action is not None:
        task_view.can_revise = task.can_revise_action(pending_action.id)
    turns = [read_turn(record) for record in reversed(records[:30])]
    return SessionView(
        id=row["id"],
        facts=read_facts(row, row),
        pending=Pending.model_validate_json(row["pending_json"])
        if row["pending_json"]
        else None,
        pending_action=pending_action,
        resolved_actions=list_resolved_actions(cursor, row["workspace_id"], session_id),
        summary=row["summary"],
        turns=turns,
        before=records[29]["id"] if len(records) > 30 else None,
        mode=mode,
        active_request=active,
        task=task_view,
        task_inputs=inputs_for_turns(cursor, session_id, {turn.id for turn in turns}),
        workspace_id=row["workspace_id"],
        title=row["title"],
        updated_at=row["updated_at"].replace(tzinfo=UTC),
    )


def _workspace_prompt_resources(
    cursor, workspace_id: str
) -> tuple[
    list[WorkspaceDocumentSummary],
    list[ActiveSkill],
    list[ActiveMemory],
    dict[str, str],
    int,
]:
    try:
        cursor.execute(
            """
            SELECT 'document' AS kind, id, title AS name, doc_type AS category,
                NULL AS instructions, NULL AS enabled, created_at AS ordered_at
            FROM workspace_documents WHERE workspace_id = %s
            UNION ALL
            SELECT 'skill', skill_id, name, category, instructions, enabled, updated_at
            FROM workspace_skills WHERE workspace_id = %s
            UNION ALL
            SELECT 'memory', id, NULL, category, content, pinned, updated_at
            FROM workspace_memories WHERE workspace_id = %s
            UNION ALL
            SELECT 'listing', id, title, NULL, NULL, NULL, snapshot_date
            FROM listings WHERE workspace_id = %s
            ORDER BY ordered_at DESC, id DESC
            """,
            (workspace_id, workspace_id, workspace_id, workspace_id),
        )
    except OperationalError as error:
        if str(error) != "no such table: workspace_skills":
            raise
        cursor.execute(
            "SELECT id, title FROM listings WHERE workspace_id = %s ORDER BY snapshot_date DESC, id DESC",
            (workspace_id,),
        )
        saved_listing_titles = {row["id"]: row["title"] for row in cursor.fetchall()}
        return document_summaries(cursor, workspace_id), [], [], saved_listing_titles, 3

    documents = []
    skill_rows = []
    memory_rows = []
    saved_listing_titles = {}
    for row in cursor.fetchall():
        if row["kind"] == "document":
            documents.append(
                WorkspaceDocumentSummary(
                    id=row["id"], title=row["name"], doc_type=row["category"]
                )
            )
        elif row["kind"] == "skill":
            skill_rows.append(row | {"skill_id": row["id"]})
        elif row["kind"] == "listing":
            saved_listing_titles[row["id"]] = row["name"]
        else:
            memory_rows.append(row)
    active_skills = [
        ActiveSkill(
            id=row["skill_id"], name=row["name"], instructions=row["instructions"]
        )
        for row in enabled_skill_fields(skill_rows)
    ]
    active_memories = [
        ActiveMemory(
            id=row["id"], category=row["category"], content=row["instructions"]
        )
        for row in sorted(memory_rows, key=lambda row: row["enabled"], reverse=True)
    ]
    return documents, active_skills, active_memories, saved_listing_titles, 1


def acquire_turn_lock(cursor, session_id: str, *, timeout: int = 0) -> None:
    cursor.execute(
        "SELECT GET_LOCK(CONCAT('rent_agent.turn.', LOWER(%s)), %s) AS acquired",
        (session_id, timeout),
    )
    if cursor.fetchone()["acquired"] != 1:
        raise TurnBusy()


@contextmanager
def load_for_turn(
    session_id: str,
    token: str | None,
    *,
    workspace_id: str | None = None,
    cancel_event: Event | None = None,
    lock_timeout: int = 0,
    lock_state: bool = False,
):
    with connect() as connection, connection.cursor() as cursor:
        if lock_state and workspace_id is not None:
            require_workspace(cursor, workspace_id, lock="update")
        else:
            acquire_turn_lock(cursor, session_id, timeout=lock_timeout)
        started = perf_counter()
        row = authorized_session(
            cursor,
            session_id,
            token,
            workspace_id=workspace_id,
            include_profile=True,
            lock=lock_state,
        )
        cursor.execute(
            TURNS_SQL + " AND t.id > %s ORDER BY t.id",
            (row["id"], row["summarized_through"]),
        )
        history = [read_turn(record) for record in cursor.fetchall()]
        (
            workspace_documents,
            active_skills,
            active_memories,
            saved_listing_titles,
            resource_queries,
        ) = _workspace_prompt_resources(cursor, row["workspace_id"])
        context = Context(
            facts=read_facts(row, row),
            pending=Pending.model_validate_json(row["pending_json"])
            if row["pending_json"]
            else None,
            summary=row["summary"],
            summarized_through=row["summarized_through"],
            history=history,
            task_inputs=inputs_for_turns(
                cursor, session_id, {turn.id for turn in history}
            ),
            now=datetime.now(UTC),
            workspace_id=row["workspace_id"],
            destination_address=row["destination_address"],
            preferences_text=row["preferences_text"] or "",
            saved_listing_titles=saved_listing_titles,
            workspace_documents=workspace_documents,
            active_skills=active_skills,
            active_memories=active_memories,
            load_sql_queries=2 + resource_queries,
            before_snapshot=TurnSnapshot.model_validate(row),
            workspace_conditions={
                field: row[field] for field in (*SEARCH_FIELDS, "destination_address")
            },
        )
        load_ms = round((perf_counter() - started) * 1000, 2)
        # Close the context snapshot while keeping the advisory lock.
        if not lock_state:
            connection.commit()
        yield cursor, context, load_ms
        if isinstance(cancel_event, TurnCancellation):
            cancel_event.commit(connection.commit)
        else:
            check_cancelled(cancel_event)
            connection.commit()


def lock_turn_state(
    cursor,
    session_id: str,
    token: str | None,
    context: Context,
    *,
    workspace_id: str | None,
) -> None:
    # End the snapshot used to read the request so the tool sees current rows after locking.
    cursor.connection.commit()
    # Acquire workspace and session locks in the same order as workspace deletion.
    require_workspace(cursor, context.workspace_id, lock="update")
    authorized_session(cursor, session_id, token, workspace_id=workspace_id, lock=True)


def title_from_message(text: str) -> str:
    single_line = " ".join(text.split())
    return single_line if len(single_line) <= 28 else single_line[:27].rstrip() + "…"


def rewind_legacy_session(
    session_id: str, token: str | None, turn_id: int, mode
) -> RewindResult:
    with connect() as connection, connection.cursor() as cursor:
        owner_id = authorized_session(cursor, session_id, token)["workspace_id"]
        # Start a fresh read snapshot before acquiring the locks.
        connection.commit()
        acquire_turn_lock(cursor, session_id)
        require_workspace(cursor, owner_id, lock="update")
        session_row = authorized_session(cursor, session_id, token, lock=True)
        if active_turn_request(cursor, session_id):
            raise TurnBusy()
        require_no_active_task(read_task(cursor, session_id))

        cursor.execute(
            "SELECT MAX(id) AS latest_id FROM agent_turns WHERE session_id = %s",
            (session_id,),
        )
        # Bound the supplied integer before passing it to the database driver.
        latest_id = cursor.fetchone()["latest_id"] or 0
        target = None
        if turn_id <= latest_id:
            cursor.execute(
                "SELECT user_text FROM agent_turns WHERE session_id = %s AND id = %s",
                (session_id, turn_id),
            )
            target = cursor.fetchone()
        if target is None or not target["user_text"]:
            raise AgentError("turn_not_found", "找不到要回退的历史消息。", 404)
        restored_text = target["user_text"]

        result = truncate_history(cursor, session_row, turn_id, restored_text, mode)
        connection.commit()
        return result


def rewind_context(
    cursor, owner_id: str, snapshot: TurnSnapshot, updates: tuple[str, ...]
) -> Context:
    from app.agent.turn_runner import apply_input_conditions

    workspace = require_workspace(cursor, owner_id)
    context = Context(
        facts=read_facts({"facts_json": snapshot.facts_json}, workspace),
        pending=None,
        summary=snapshot.summary,
        summarized_through=snapshot.summarized_through,
        history=[],
        now=datetime.now(UTC),
        workspace_id=owner_id,
        before_snapshot=snapshot,
        destination_address=workspace["destination_address"],
        workspace_conditions={
            k: workspace[k] for k in (*SEARCH_FIELDS, "destination_address")
        },
    )
    for text in updates:
        apply_input_conditions(context, text)
    return context


def retain_unfinished_request(
    cursor, session: dict, task: ViewingTask, sequence: int
) -> int:
    # Before the first reply there is no turn to anchor the surviving user inputs.
    kept = [i for i in task.inputs if i.sequence < sequence]
    updates = []
    for item in kept:
        if item.status == "pending":
            updates.append(item.text)
            item.status = "processed"
        if item.after_turn_id is None:
            item.after_turn_id = task.last_turn_id
    stopped = ViewingTask(
        id=task.id,
        session_id=task.session_id,
        status="stopped",
        mode=task.mode,
        initial_text=task.initial_text,
        initial_request_id=task.initial_request_id,
        last_turn_id=task.last_turn_id,
        inputs=kept,
    )
    context = rewind_context(
        cursor,
        session["workspace_id"],
        TurnSnapshot.model_validate(session),
        () if task.last_turn_id else (task.initial_text,),
    )
    if updates:
        from app.agent.turn_runner import apply_input_conditions

        stopped.rewind_input_facts_json = context.facts.session_json()
        for text in updates:
            apply_input_conditions(context, text)
    if task.last_turn_id is not None:
        save_task(cursor, stopped)
        session["facts_json"] = context.facts.session_json()
        return task.last_turn_id + 1
    turn = save_turn(
        cursor,
        task.session_id,
        context,
        task.initial_text,
        "",
        task.mode,
        Trace(tool="direct_reply", arguments={}, decision_source="rule"),
        ContextMetrics(
            load_ms=0, sql_queries=0, estimated_input_tokens=0, output_reserved=0
        ),
        started_at=perf_counter(),
        task=stopped,
    )
    session.update(
        facts_json=context.facts.session_json(),
        title=title_from_message(task.initial_text)
        if session["title"] == DEFAULT_SESSION_TITLE
        else session["title"],
    )
    return turn.id + 1


def truncate_history(
    cursor,
    session_row: dict,
    turn_id: int,
    restored_text: str,
    mode,
    *,
    retained_task: ViewingTask | None = None,
) -> RewindResult:
    session_id, owner_id = session_row["id"], session_row["workspace_id"]
    cursor.execute(
        "SELECT MAX(id) AS remaining_id FROM agent_turns WHERE session_id = %s AND id < %s",
        (session_id, turn_id),
    )
    remaining_id = cursor.fetchone()["remaining_id"] or 0
    title = session_row["title"]
    if not remaining_id and title == title_from_message(restored_text):
        title = DEFAULT_SESSION_TITLE
    cursor.execute(
        """
        SELECT facts_json, pending_json, summary, summarized_through FROM agent_turn_snapshots
        WHERE session_id = %s AND turn_id = %s
        """,
        (session_id, turn_id),
    )
    saved = cursor.fetchone()
    if saved is None:
        cursor.execute(
            "SELECT id FROM agent_turns WHERE session_id=%s AND id >= %s LIMIT 1",
            (session_id, turn_id),
        )
        if cursor.fetchone() is None:
            # A request or input may still be waiting for its first persisted reply.
            saved = session_row
    if saved is not None:
        snapshot = TurnSnapshot.model_validate(saved)
    else:
        snapshot = TurnSnapshot(facts_json=Facts().session_json())
    facts = Facts.model_validate_json(snapshot.facts_json)
    if retained_task:
        # A second rewind within the same batch must start before any retained
        # inputs were applied, even if a later request took a new snapshot.
        baseline = retained_task.rewind_input_facts_json or snapshot.facts_json
        updates = []
        for item in retained_task.inputs:
            if (
                item.after_turn_id == retained_task.last_turn_id
                and item.status != "unapplied"
            ):
                item.status = "processed"
                updates.append(item.text)
        retained_task.rewind_input_facts_json = baseline if updates else None
        save_task(cursor, retained_task)
        facts = rewind_context(
            cursor,
            owner_id,
            snapshot.model_copy(update={"facts_json": baseline}),
            tuple(updates),
        ).facts
    for statement in (
        "DELETE FROM agent_turn_requests WHERE session_id = %s AND turn_id >= %s",
        "DELETE FROM agent_turn_snapshots WHERE session_id = %s AND turn_id >= %s",
        """DELETE FROM agent_tool_runs WHERE turn_id IN (
            SELECT id FROM agent_turns WHERE session_id = %s AND id >= %s
        )""",
        "DELETE FROM agent_turns WHERE session_id = %s AND id >= %s",
    ):
        cursor.execute(statement, (session_id, turn_id))
    removed_turns = cursor.rowcount
    cursor.execute(
        """DELETE FROM agent_tasks WHERE session_id = %s AND NOT EXISTS (
            SELECT 1 FROM agent_task_turns WHERE task_id = agent_tasks.id
        )""",
        (session_id,),
    )
    cursor.execute(
        "DELETE FROM agent_pending_actions WHERE session_id = %s AND status = 'pending'",
        (session_id,),
    )
    cursor.execute(
        """
        UPDATE agent_sessions SET facts_json = %s, pending_json = %s, summary = %s,
            summarized_through = %s, title = %s, updated_at = UTC_TIMESTAMP(6)
        WHERE id = %s
        """,
        (
            facts.session_json(),
            snapshot.pending_json,
            snapshot.summary if remaining_id else "",
            min(snapshot.summarized_through, remaining_id),
            title,
            session_id,
        ),
    )
    cursor.execute(
        "UPDATE workspaces SET updated_at = UTC_TIMESTAMP(6) WHERE id = %s",
        (owner_id,),
    )
    row = authorized_session(
        cursor, session_id, None, workspace_id=owner_id, include_profile=True
    )
    view = _read_session_view(cursor, row, None, mode)
    return RewindResult(
        session=view,
        rewound_turn_id=turn_id,
        removed_turns=removed_turns,
        restored_text=restored_text,
        had_snapshot=saved is not None,
    )


def save_turn(
    cursor,
    session_id: str,
    context: Context,
    text: str,
    reply: str,
    mode,
    trace: Trace,
    metrics: ContextMetrics,
    request_id: str | None = None,
    *,
    started_at: float,
    task: ViewingTask | None = None,
) -> Turn:
    cursor.execute(
        "INSERT INTO agent_turns (session_id, user_text, assistant_text, mode, metrics_json) VALUES (%s, %s, %s, %s, %s)",
        (session_id, text, reply, mode, metrics.model_dump_json()),
    )
    turn_id = cursor.lastrowid
    if task is not None:
        task.last_turn_id = turn_id
        if task.status == "waiting_continue":
            task.continue_after_turn_id = turn_id
        for task_input in task.inputs:
            if task_input.after_turn_id is None:
                task_input.after_turn_id = turn_id
        save_task(cursor, task)
        cursor.execute(
            "INSERT INTO agent_task_turns (turn_id, task_id) VALUES (%s, %s)",
            (turn_id, task.id),
        )
    if (snapshot := context.before_snapshot) is not None:
        cursor.execute(
            """
            INSERT INTO agent_turn_snapshots
                (turn_id, session_id, facts_json, pending_json, summary, summarized_through)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (
                turn_id,
                session_id,
                snapshot.facts_json,
                snapshot.pending_json,
                snapshot.summary,
                snapshot.summarized_through,
            ),
        )
    if request_id:
        cursor.execute(
            """
            UPDATE agent_turn_requests SET status = 'completed', turn_id = %s
            WHERE session_id = %s AND request_id = %s AND status = 'running'
            """,
            (turn_id, session_id, request_id),
        )
        if cursor.rowcount != 1:
            raise AgentError("turn_request_closed", "这轮请求已经结束。")
    cursor.execute(
        "INSERT INTO agent_tool_runs (turn_id, tool_run_json) VALUES (%s, %s)",
        (turn_id, trace.model_dump_json()),
    )
    cursor.execute(
        """
        SELECT t.user_text FROM agent_sessions s JOIN agent_turns t ON t.session_id = s.id
        WHERE s.id = %s AND s.title = %s ORDER BY t.id LIMIT 1
        """,
        (session_id, DEFAULT_SESSION_TITLE),
    )
    first = cursor.fetchone()
    cursor.execute(
        """
        UPDATE agent_sessions SET facts_json = %s, summary = %s,
            summarized_through = %s, title = COALESCE(%s, title), updated_at = UTC_TIMESTAMP(6)
        WHERE id = %s
    """,
        (
            context.facts.session_json(),
            context.summary,
            context.summarized_through,
            title_from_message(first["user_text"]) if first else None,
            session_id,
        ),
    )
    cursor.execute(
        "UPDATE workspaces SET updated_at = UTC_TIMESTAMP(6) WHERE id = %s",
        (context.workspace_id,),
    )
    metrics.total_duration_ms = max(1, round((perf_counter() - started_at) * 1000))
    cursor.execute(
        "UPDATE agent_turns SET metrics_json = %s WHERE id = %s",
        (metrics.model_dump_json(), turn_id),
    )
    return Turn(
        id=turn_id,
        text=text,
        reply=reply,
        mode=mode,
        trace=trace,
        metrics=metrics,
        task_id=task.id if task else None,
    )


def encoded(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
