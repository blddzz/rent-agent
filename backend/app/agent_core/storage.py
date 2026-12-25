"""Database storage for the 6 generic kernel tables (SQLite & MySQL compatible).

This is the ONLY module inside app.agent_core allowed to import app.db.
"""

import json
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from typing import Protocol, cast
from uuid import uuid4

from app.agent_core.budget import InputCalibration, MainMeasurement, read_measurement
from app.agent_core.compaction_usage import (
    CompactionUsageOutcome,
    aggregate_compaction_usages,
    new_summary_call_id,
)
from app.agent_core.models import (
    ACTIVE_TASK_STATUSES,
    ApprovalStatus,
    ApprovalView,
    CompactionSummaryView,
    InboxItemView,
    InboxStatus,
    InterruptedTaskView,
    KernelCommandError,
    MessageKind,
    MessageRole,
    PreparedAttachment,
    SessionSummary,
    StoredMessageRecord,
    TaskStatus,
    TaskView,
    ToolExecutionResult,
    to_message_view,
)
from app.agent_core.rewind import (
    RewindCommand,
    RewindEffect,
    RewindPreview,
    RewindReceipt,
)
from app.db import (
    DatabaseSettings,
    SqliteConnection,
    SqliteCursor,
    TransactionCursor,
    connect,
    sqlite_database_path,
    use_database_settings,
)
from app.llm import TokenUsage, ToolCallBlock, sum_token_usage

SCHEMA_MIGRATIONS_TABLE = "schema_migrations"
type KernelDatabaseConfig = DatabaseSettings


@dataclass(frozen=True)
class KernelMigration:
    version: int
    name: str


@dataclass(frozen=True)
class ScopeSessionStats:
    session_count: int = 0
    pending_count: int = 0


class ScopeLifecyclePort(Protocol):
    def load_session_stats(
        self, scope_ids: Sequence[str]
    ) -> Mapping[str, ScopeSessionStats]: ...


KERNEL_SESSION_SCHEMA_MIGRATION = KernelMigration(
    version=2, name="kernel_session_schema"
)
KERNEL_REWIND_RECEIPT_MIGRATION = KernelMigration(
    version=5, name="session_rewind_receipt"
)
KERNEL_COMPACTION_USAGE_MIGRATION = KernelMigration(
    version=6, name="compaction_usage_ledger"
)
KERNEL_TABLES: tuple[str, ...] = (
    "sessions",
    "tasks",
    "messages",
    "approvals",
    "inbox",
    "compactions",
    "compaction_usage_events",
)


def _list_table_names(cursor: TransactionCursor) -> set[str]:
    if isinstance(cursor, SqliteCursor):
        cursor.execute(
            "SELECT name AS table_name FROM sqlite_schema WHERE type = 'table'"
        )
    else:
        cursor.execute(
            "SELECT TABLE_NAME AS table_name FROM information_schema.TABLES "
            "WHERE TABLE_SCHEMA = DATABASE()"
        )
    return {row["table_name"].lower() for row in cursor.fetchall()}


def initialize_migrations_table(cursor: TransactionCursor) -> None:
    cursor.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {SCHEMA_MIGRATIONS_TABLE} (
            version INT UNSIGNED PRIMARY KEY,
            name VARCHAR(64) NOT NULL UNIQUE,
            applied_at DATETIME(6) NOT NULL
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """
    )


def list_applied_migrations(cursor: TransactionCursor) -> list[dict]:
    if SCHEMA_MIGRATIONS_TABLE not in _list_table_names(cursor):
        return []
    cursor.execute(
        f"SELECT version, name, applied_at FROM {SCHEMA_MIGRATIONS_TABLE} "
        "ORDER BY version ASC"
    )
    return list(cursor.fetchall())


def record_migration(cursor: TransactionCursor, migration: KernelMigration) -> None:
    cursor.execute(
        f"""
        INSERT INTO {SCHEMA_MIGRATIONS_TABLE} (version, name, applied_at)
        VALUES (%s, %s, UTC_TIMESTAMP(6))
        """,
        (migration.version, migration.name),
    )


def initialize_kernel_session_schema(cursor: TransactionCursor) -> None:
    """Create the 6 generic kernel tables (migration version 2) idempotently."""
    initialize_migrations_table(cursor)
    applied = {int(row["version"]) for row in list_applied_migrations(cursor)}
    if KERNEL_SESSION_SCHEMA_MIGRATION.version in applied:
        return

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            id VARCHAR(64) PRIMARY KEY,
            scope_id VARCHAR(64) NOT NULL,
            title VARCHAR(120) NOT NULL DEFAULT '',
            archived TINYINT(1) NOT NULL DEFAULT 0,
            history_generation INT UNSIGNED NOT NULL DEFAULT 0,
            created_at DATETIME(6) NOT NULL,
            updated_at DATETIME(6) NOT NULL,
            INDEX idx_sessions_scope_updated (scope_id, archived, updated_at, id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS tasks (
            id VARCHAR(64) PRIMARY KEY,
            session_id VARCHAR(64) NOT NULL,
            history_generation INT UNSIGNED NOT NULL DEFAULT 0,
            client_request_id VARCHAR(128) NOT NULL,
            request_hash VARCHAR(64) NOT NULL,
            status VARCHAR(24) NOT NULL,
            active_task_slot TINYINT UNSIGNED NULL,
            boot_id VARCHAR(64) NOT NULL,
            active_batch_message_id BIGINT UNSIGNED NULL,
            next_tool_index INT UNSIGNED NOT NULL DEFAULT 0,
            step_count INT UNSIGNED NOT NULL DEFAULT 0,
            workspace_state_hash VARCHAR(64) NULL,
            stop_requested TINYINT(1) NOT NULL DEFAULT 0,
            error_code VARCHAR(64) NULL,
            error_message VARCHAR(500) NULL,
            created_at DATETIME(6) NOT NULL,
            updated_at DATETIME(6) NOT NULL,
            UNIQUE (session_id, history_generation, client_request_id),
            UNIQUE (session_id, active_task_slot),
            INDEX idx_tasks_session_created (session_id, created_at, id),
            FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS messages (
            id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
            session_id VARCHAR(64) NOT NULL,
            task_id VARCHAR(64) NULL,
            role VARCHAR(24) NOT NULL,
            kind VARCHAR(24) NOT NULL,
            content_json JSON NOT NULL,
            details_json JSON NULL,
            structured_json JSON NULL,
            usage_json JSON NULL,
            meta_json JSON NULL,
            created_at DATETIME(6) NOT NULL,
            INDEX idx_messages_session_id (session_id, id),
            INDEX idx_messages_task_id (task_id, id),
            FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS compactions (
            id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
            session_id VARCHAR(64) NOT NULL,
            first_kept_message_id BIGINT UNSIGNED NOT NULL,
            summary_text TEXT NOT NULL,
            usage_json JSON NULL,
            created_at DATETIME(6) NOT NULL,
            INDEX idx_compactions_session_kept (session_id, first_kept_message_id, id),
            FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin
        """
    )
    # approvals intentionally avoid FK cascade from messages/tasks so rewind preserves audit history.
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS approvals (
            id VARCHAR(64) PRIMARY KEY,
            session_id VARCHAR(64) NOT NULL,
            scope_id VARCHAR(64) NOT NULL,
            task_id VARCHAR(64) NOT NULL,
            tool_call_id VARCHAR(128) NOT NULL,
            tool_name VARCHAR(64) NOT NULL,
            title VARCHAR(200) NOT NULL,
            summary VARCHAR(1000) NOT NULL,
            arguments_json JSON NOT NULL,
            preview_json JSON NULL,
            status VARCHAR(24) NOT NULL,
            boot_id VARCHAR(64) NOT NULL,
            result_json JSON NULL,
            trigger_message_id BIGINT UNSIGNED NULL,
            created_at DATETIME(6) NOT NULL,
            resolved_at DATETIME(6) NULL,
            INDEX idx_approvals_scope_status (scope_id, status),
            INDEX idx_approvals_session_created (session_id, created_at, id),
            INDEX idx_approvals_task (task_id, tool_call_id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS inbox (
            id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
            session_id VARCHAR(64) NOT NULL,
            task_id VARCHAR(64) NOT NULL,
            client_request_id VARCHAR(128) NOT NULL,
            text TEXT NOT NULL,
            status VARCHAR(24) NOT NULL,
            consumed_message_id BIGINT UNSIGNED NULL,
            created_at DATETIME(6) NOT NULL,
            consumed_at DATETIME(6) NULL,
            UNIQUE (session_id, client_request_id),
            INDEX idx_inbox_task_status (task_id, status, created_at, id),
            FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin
        """
    )
    record_migration(cursor, KERNEL_SESSION_SCHEMA_MIGRATION)


def initialize_kernel_rewind_receipt_migration(cursor: TransactionCursor) -> None:
    """Add the receipt after the caller's earlier migrations, including on existing DBs."""
    applied = {int(row["version"]) for row in list_applied_migrations(cursor)}
    if KERNEL_REWIND_RECEIPT_MIGRATION.version in applied:
        return
    cursor.execute("SHOW COLUMNS FROM sessions")
    if all(row["Field"] != "rewind_receipt_json" for row in cursor.fetchall()):
        cursor.execute("ALTER TABLE sessions ADD COLUMN rewind_receipt_json JSON NULL")
    record_migration(cursor, KERNEL_REWIND_RECEIPT_MIGRATION)


def initialize_kernel_compaction_usage_migration(cursor: TransactionCursor) -> None:
    """Create the compaction usage ledger table (migration version 6) idempotently."""
    applied = {int(row["version"]) for row in list_applied_migrations(cursor)}
    if KERNEL_COMPACTION_USAGE_MIGRATION.version in applied:
        return
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS compaction_usage_events (
            id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
            call_id VARCHAR(64) NOT NULL,
            session_id VARCHAR(64) NOT NULL,
            task_id VARCHAR(64) NULL,
            history_generation INT UNSIGNED NOT NULL DEFAULT 0,
            reason VARCHAR(40) NOT NULL,
            outcome VARCHAR(32) NOT NULL,
            detail_reason VARCHAR(64) NULL,
            compaction_id BIGINT UNSIGNED NULL,
            usage_json JSON NOT NULL,
            created_at DATETIME(6) NOT NULL,
            UNIQUE (call_id),
            INDEX idx_compaction_usage_session (session_id, id),
            FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin
        """
    )
    record_migration(cursor, KERNEL_COMPACTION_USAGE_MIGRATION)


def initialize_kernel_schema(cursor: TransactionCursor) -> None:
    """Initialize all generic kernel tables and migrations without rental tables."""
    initialize_kernel_session_schema(cursor)
    initialize_kernel_rewind_receipt_migration(cursor)
    initialize_kernel_compaction_usage_migration(cursor)


def initialize_kernel_database(settings: DatabaseSettings) -> None:
    """Initialize only the kernel migration tables (usable with zero rental tables)."""
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        cursor.execute(
            "SELECT GET_LOCK(CONCAT('rent_agent_kernel.init.', SHA1(DATABASE())), 4) AS acquired"
        )
        if cursor.fetchone()["acquired"] != 1:
            raise RuntimeError("无法取得内核数据库初始化锁，请稍后重试。")
        cursor.execute("SET time_zone = '+00:00'")
        transaction = (
            connection.schema_transaction()
            if isinstance(connection, SqliteConnection)
            else nullcontext()
        )
        with transaction:
            initialize_kernel_schema(cursor)
        connection.commit()


def reconcile_kernel_startup(settings: DatabaseSettings) -> list[dict]:
    """Read-only V1 detection and migration version inspection before startup."""
    if settings.backend == "sqlite" and not sqlite_database_path(settings).is_file():
        return []
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        return list_applied_migrations(cursor)


def _dump_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _load_json(value: object) -> object:
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray)):
        return json.loads(value.decode("utf-8"))
    if isinstance(value, str):
        return json.loads(value)
    return value


def _parse_utc(value: object) -> datetime:
    if isinstance(value, datetime):
        return (
            value.astimezone(UTC)
            if value.tzinfo is not None
            else value.replace(tzinfo=UTC)
        )
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value)
        return (
            parsed.astimezone(UTC)
            if parsed.tzinfo is not None
            else parsed.replace(tzinfo=UTC)
        )
    raise TypeError(f"Unsupported datetime value: {type(value)!r}")


def _parse_optional_utc(value: object) -> datetime | None:
    return None if value is None else _parse_utc(value)


def _parse_usage(raw: object) -> TokenUsage | None:
    data = _load_json(raw)
    if not isinstance(data, Mapping):
        return None
    return TokenUsage.model_validate(data)


def _row_to_session_summary(
    row: Mapping[str, object], compaction_count: int = 0
) -> SessionSummary:
    return SessionSummary(
        id=str(row["id"]),
        workspace_id=str(row["scope_id"]),
        title=str(row["title"]),
        archived=bool(row["archived"]),
        history_generation=int(str(row["history_generation"])),
        compaction_count=compaction_count,
        created_at=_parse_utc(row["created_at"]),
        updated_at=_parse_utc(row["updated_at"]),
    )


def _row_to_task_view(row: Mapping[str, object]) -> TaskView:
    raw_code = row.get("error_code")
    raw_msg = row.get("error_message")
    return TaskView(
        id=str(row["id"]),
        session_id=str(row["session_id"]),
        client_request_id=str(row["client_request_id"]),
        history_generation=int(str(row["history_generation"])),
        status=cast(TaskStatus, str(row["status"])),
        step_count=int(str(row["step_count"])),
        stop_requested=bool(row["stop_requested"]),
        error_code=str(raw_code) if raw_code is not None else None,
        error_message=str(raw_msg) if raw_msg is not None else None,
        created_at=_parse_utc(row["created_at"]),
        updated_at=_parse_utc(row["updated_at"]),
    )


def _row_to_stored_message(row: Mapping[str, object]) -> StoredMessageRecord:
    raw_content = _load_json(row["content_json"])
    content = list(raw_content) if isinstance(raw_content, list) else []
    raw_details = _load_json(row.get("details_json"))
    raw_structured = _load_json(row.get("structured_json"))
    raw_meta = _load_json(row.get("meta_json"))
    raw_task_id = row.get("task_id")
    return StoredMessageRecord(
        id=int(str(row["id"])),
        session_id=str(row["session_id"]),
        task_id=str(raw_task_id) if raw_task_id is not None else None,
        role=cast(MessageRole, str(row["role"])),
        kind=cast(MessageKind, str(row["kind"])),
        content=[item for item in content if isinstance(item, dict)],
        details=dict(raw_details) if isinstance(raw_details, Mapping) else None,
        structured=dict(raw_structured)
        if isinstance(raw_structured, Mapping)
        else None,
        usage=_parse_usage(row.get("usage_json")),
        meta=dict(raw_meta) if isinstance(raw_meta, Mapping) else None,
        created_at=_parse_utc(row["created_at"]),
    )


def _row_to_approval_view(row: Mapping[str, object]) -> ApprovalView:
    raw_args = _load_json(row.get("arguments_json"))
    if isinstance(raw_args, dict) and "_kernel_write" in raw_args:
        raw_args = {}  # normalized inputs and preconditions are host-only
    raw_preview = _load_json(row.get("preview_json"))
    raw_result = _load_json(row.get("result_json"))
    raw_trigger = row.get("trigger_message_id")
    return ApprovalView(
        id=str(row["id"]),
        session_id=str(row["session_id"]),
        workspace_id=str(row["scope_id"]),
        task_id=str(row["task_id"]),
        tool_call_id=str(row["tool_call_id"]),
        tool_name=str(row["tool_name"]),
        title=str(row["title"]),
        summary=str(row["summary"]),
        arguments=dict(raw_args) if isinstance(raw_args, Mapping) else {},
        preview=dict(raw_preview) if isinstance(raw_preview, Mapping) else None,
        status=cast(ApprovalStatus, str(row["status"])),
        result=dict(raw_result) if isinstance(raw_result, Mapping) else None,
        trigger_message_id=int(str(raw_trigger)) if raw_trigger is not None else None,
        created_at=_parse_utc(row["created_at"]),
        resolved_at=_parse_optional_utc(row.get("resolved_at")),
    )


def _row_to_inbox_view(row: Mapping[str, object]) -> InboxItemView:
    raw_consumed = row.get("consumed_message_id")
    return InboxItemView(
        id=int(str(row["id"])),
        session_id=str(row["session_id"]),
        task_id=str(row["task_id"]),
        client_request_id=str(row["client_request_id"]),
        text=str(row["text"]),
        status=cast(InboxStatus, str(row["status"])),
        consumed_message_id=(
            int(str(raw_consumed)) if raw_consumed is not None else None
        ),
        created_at=_parse_utc(row["created_at"]),
        consumed_at=_parse_optional_utc(row.get("consumed_at")),
    )


def _row_to_compaction_view(row: Mapping[str, object]) -> CompactionSummaryView:
    return CompactionSummaryView(
        id=int(str(row["id"])),
        first_kept_message_id=int(str(row["first_kept_message_id"])),
        summary_text=str(row["summary_text"]),
        usage=_parse_usage(row.get("usage_json")),
        created_at=_parse_utc(row["created_at"]),
    )


class _RollbackableConnection(Protocol):
    def rollback(self) -> None: ...


@contextmanager
def _consistent_read_snapshot(
    connection: _RollbackableConnection, cursor: TransactionCursor
) -> Generator[None]:
    """Open a consistent read snapshot on SQLite or MySQL and always roll it back."""
    try:
        if isinstance(connection, SqliteConnection):
            if not connection.in_transaction:
                connection.execute("BEGIN")
        else:
            cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            cursor.execute("START TRANSACTION WITH CONSISTENT SNAPSHOT")
        yield
    finally:
        if not isinstance(connection, SqliteConnection) or connection.in_transaction:
            with suppress(Exception):
                connection.rollback()


def _find_active_task_slot(cursor: TransactionCursor, session_id: str) -> dict | None:
    cursor.execute(
        """
        SELECT * FROM tasks
        WHERE session_id = %s AND active_task_slot = 1
        LIMIT 1
        """,
        (session_id,),
    )
    return cursor.fetchone()


def _is_task_running_for_update(
    cursor: TransactionCursor, session_id: str, task_id: str
) -> bool:
    cursor.execute(
        "SELECT status, stop_requested FROM tasks WHERE id = %s AND session_id = %s FOR UPDATE",
        (task_id, session_id),
    )
    task_row = cursor.fetchone()
    return (
        task_row is not None
        and task_row["status"] == "running"
        and not bool(task_row["stop_requested"])
    )


def _extract_tool_calls(batch_row: Mapping[str, object]) -> list[ToolCallBlock]:
    return [
        ToolCallBlock.model_validate(item)
        for item in _row_to_stored_message(batch_row).content
        if item.get("type") == "tool_call"
    ]


def _pending_card_tool_index(
    card: Mapping[str, object], task: Mapping[str, object]
) -> int:
    raw = _load_json(card.get("arguments_json"))
    if isinstance(raw, Mapping):
        return int(str(raw.get("index", task["next_tool_index"])))
    return int(str(task["next_tool_index"]))


def _skip_remaining_tool_calls(
    cursor: TransactionCursor,
    *,
    scope_id: str,
    session_id: str,
    task_id: str,
    batch_id: int,
    calls: Sequence[ToolCallBlock],
    start_index: int,
    model_content: str,
) -> list[StoredMessageRecord]:
    messages: list[StoredMessageRecord] = []
    for pos in range(start_index, len(calls)):
        call = calls[pos]
        messages.append(
            _insert_tool_result(
                cursor,
                scope_id=scope_id,
                session_id=session_id,
                task_id=task_id,
                tool_call_id=call.id,
                tool_name=call.name,
                model_content=model_content,
                details={"status": "skipped", "executed": False},
                structured={"status": "skipped", "executed": False},
                is_error=True,
                call_index=pos,
                completion_order=pos - start_index + 1,
                batch_message_id=batch_id,
                duration_ms=0,
            )
        )
    return messages


def _lock_session_row(
    cursor: TransactionCursor, scope_id: str, session_id: str
) -> dict:
    cursor.execute(
        "SELECT * FROM sessions WHERE id = %s AND scope_id = %s FOR UPDATE",
        (session_id, scope_id),
    )
    row = cursor.fetchone()
    if row is None:
        raise KernelCommandError(404, "session_not_found", "找不到该会话。")
    return row


def _read_session_row(
    cursor: TransactionCursor, scope_id: str, session_id: str
) -> dict:
    cursor.execute(
        "SELECT * FROM sessions WHERE id = %s AND scope_id = %s",
        (session_id, scope_id),
    )
    row = cursor.fetchone()
    if row is None:
        raise KernelCommandError(404, "session_not_found", "找不到该会话。")
    return row


def _paginate_message_window(
    anchors: Sequence[tuple[int, str, str]],
    *,
    before_message_id: int | None,
    limit: int,
) -> tuple[list[int], bool, int | None]:
    if not anchors:
        return [], False, None

    if before_message_id is not None and before_message_id <= anchors[-1][0]:
        owning_prompt_idx: int | None = None
        for idx, (msg_id, role, kind) in enumerate(anchors):
            if msg_id > before_message_id:
                break
            if role == "user" and kind == "prompt":
                owning_prompt_idx = idx
        upper_idx = 0 if owning_prompt_idx is None else owning_prompt_idx
    else:
        upper_idx = len(anchors)

    if upper_idx == 0:
        return [], False, None

    raw_start = max(0, upper_idx - limit)
    start_idx = 0
    for idx in range(raw_start, -1, -1):
        _, role, kind = anchors[idx]
        if role == "user" and kind == "prompt":
            start_idx = idx
            break

    selected_ids = [anchors[idx][0] for idx in range(start_idx, upper_idx)]
    has_more = start_idx > 0
    next_before = selected_ids[0] if has_more else None
    return selected_ids, has_more, next_before


@dataclass(frozen=True)
class SessionSnapshotData:
    session: SessionSummary
    messages: list[StoredMessageRecord]
    has_more: bool
    next_before_message_id: int | None
    active_task: TaskView | None
    pending_approval: ApprovalView | None
    approval_history: list[ApprovalView]
    inbox_items: list[InboxItemView]
    compaction_summary: CompactionSummaryView | None
    estimated_input_tokens: int | None
    assistant_usages: list[TokenUsage]
    compaction_usages: list[TokenUsage]
    compaction_count: int
    last_interrupted_task: InterruptedTaskView | None = None
    latest_calibration: InputCalibration | None = None


@dataclass(frozen=True)
class CompactionCommitResult:
    summary: CompactionSummaryView
    compaction_count: int
    compaction_usage: TokenUsage | None


@dataclass(frozen=True)
class SubmitMessageResult:
    deduplicated: bool
    history_generation: int
    task: TaskView
    user_message: StoredMessageRecord


@dataclass(frozen=True)
class SteeringSubmission:
    deduplicated: bool
    task: TaskView
    inbox_item: InboxItemView


@dataclass(frozen=True)
class TaskCommandChange:
    task: TaskView
    approval: ApprovalView | None = None
    messages: tuple[StoredMessageRecord, ...] = ()
    inbox_items: tuple[InboxItemView, ...] = ()


@dataclass(frozen=True)
class TaskInboxDrain:
    task: TaskView
    messages: tuple[StoredMessageRecord, ...] = ()
    inbox_items: tuple[InboxItemView, ...] = ()
    stopped: bool = False


@dataclass(frozen=True)
class FinalReplyChange:
    message: StoredMessageRecord | None
    task: TaskView
    steering_messages: tuple[StoredMessageRecord, ...] = ()
    inbox_items: tuple[InboxItemView, ...] = ()
    stopped: bool = False


def create_session_in_transaction(
    cursor: TransactionCursor, scope_id: str, title: str = ""
) -> SessionSummary:
    session_id = f"sess_{uuid4().hex[:16]}"
    cursor.execute(
        """
        INSERT INTO sessions (id, scope_id, title, archived, history_generation, created_at, updated_at)
        VALUES (%s, %s, %s, 0, 0, UTC_TIMESTAMP(6), UTC_TIMESTAMP(6))
        """,
        (session_id, scope_id, title.strip()[:120]),
    )
    row = _read_session_row(cursor, scope_id, session_id)
    return _row_to_session_summary(row)


def submit_steering(
    settings: DatabaseSettings,
    *,
    scope_id: str,
    session_id: str,
    task_id: str,
    history_generation: int,
    client_request_id: str,
    text: str,
) -> SteeringSubmission:
    """Queue an ordered, idempotent steering message while its task is running."""
    normalized = text.strip()
    if not normalized:
        raise KernelCommandError(422, "empty_steering", "中途引导内容不能为空。")
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        try:
            session = _lock_session_row(cursor, scope_id, session_id)
            if (
                session["archived"]
                or int(str(session["history_generation"])) != history_generation
            ):
                raise KernelCommandError(
                    409, "stale_history_generation", "会话状态已变化，请同步后重试。"
                )
            cursor.execute(
                "SELECT * FROM inbox WHERE session_id=%s AND client_request_id=%s FOR UPDATE",
                (session_id, client_request_id),
            )
            existing = cursor.fetchone()
            if existing is not None:
                if (
                    str(existing["task_id"]) != task_id
                    or str(existing["text"]) != normalized
                ):
                    raise KernelCommandError(
                        409, "request_id_conflict", "同一请求标识对应了不同的引导内容。"
                    )
                consumed_message_id = existing.get("consumed_message_id")
                if consumed_message_id is not None:
                    cursor.execute(
                        "SELECT kind FROM messages WHERE id=%s AND task_id=%s",
                        (consumed_message_id, task_id),
                    )
                    consumed = cursor.fetchone()
                    if consumed is None or consumed["kind"] != "steer":
                        raise KernelCommandError(
                            409,
                            "request_id_conflict",
                            "同一请求标识已用于其他任务命令。",
                        )
                cursor.execute(
                    "SELECT * FROM tasks WHERE id=%s AND session_id=%s",
                    (task_id, session_id),
                )
                task = cursor.fetchone()
                if task is None:
                    raise KernelCommandError(
                        409, "task_not_active", "当前任务已结束，请先同步会话。"
                    )
                connection.commit()
                return SteeringSubmission(
                    True, _row_to_task_view(task), _row_to_inbox_view(existing)
                )

            cursor.execute(
                "SELECT * FROM tasks WHERE id=%s AND session_id=%s FOR UPDATE",
                (task_id, session_id),
            )
            task = cursor.fetchone()
            if (
                task is None
                or int(str(task["history_generation"])) != history_generation
                or task["status"] != "running"
                or task["stop_requested"]
            ):
                if task is not None and task["status"] == "waiting_approval":
                    raise KernelCommandError(
                        409,
                        "approval_pending",
                        "当前操作正在等待审批。请使用「修改要求」调整本轮请求。",
                        extra={"task_id": task_id},
                    )
                raise KernelCommandError(
                    409,
                    "task_not_running",
                    "当前任务已停止或完成。输入已保留，请同步会话状态后重试。",
                    extra={"task_id": task_id},
                )
            cursor.execute(
                """INSERT INTO inbox (session_id,task_id,client_request_id,text,status,created_at)
                VALUES (%s,%s,%s,%s,'queued',UTC_TIMESTAMP(6))""",
                (session_id, task_id, client_request_id, normalized),
            )
            item_id = int(str(cursor.lastrowid))
            cursor.execute("SELECT * FROM inbox WHERE id=%s", (item_id,))
            item = cursor.fetchone()
            cursor.execute("SELECT * FROM tasks WHERE id=%s", (task_id,))
            task = cursor.fetchone()
            connection.commit()
            assert item is not None and task is not None
            return SteeringSubmission(
                False, _row_to_task_view(task), _row_to_inbox_view(item)
            )
        except Exception:
            connection.rollback()
            raise


def create_session(
    settings: DatabaseSettings, scope_id: str, title: str = ""
) -> SessionSummary:
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        try:
            session = create_session_in_transaction(cursor, scope_id, title)
            connection.commit()
            return session
        except Exception:
            connection.rollback()
            raise


def list_sessions(settings: DatabaseSettings, scope_id: str) -> list[SessionSummary]:
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        cursor.execute(
            """
            SELECT s.*,
                (SELECT COUNT(*) FROM compactions c WHERE c.session_id = s.id) AS compaction_count
            FROM sessions s
            WHERE s.scope_id = %s AND s.archived = 0
            ORDER BY s.updated_at DESC, s.id ASC
            """,
            (scope_id,),
        )
        rows = cursor.fetchall()
    return [
        _row_to_session_summary(row, int(str(row.get("compaction_count", 0))))
        for row in rows
    ]


def rename_session(
    settings: DatabaseSettings, scope_id: str, session_id: str, title: str
) -> SessionSummary:
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        row = _lock_session_row(cursor, scope_id, session_id)
        if row["archived"]:
            raise KernelCommandError(
                409, "session_archived", "会话已归档，无法修改标题。"
            )
        cursor.execute(
            "UPDATE sessions SET title = %s, updated_at = UTC_TIMESTAMP(6) WHERE id = %s AND scope_id = %s",
            (title.strip()[:120], session_id, scope_id),
        )
        updated = _read_session_row(cursor, scope_id, session_id)
        cursor.execute(
            "SELECT COUNT(*) AS n FROM compactions WHERE session_id = %s",
            (session_id,),
        )
        compaction_count = int(str(cursor.fetchone()["n"]))
        connection.commit()
    return _row_to_session_summary(updated, compaction_count)


def archive_session(settings: DatabaseSettings, scope_id: str, session_id: str) -> None:
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        row = _lock_session_row(cursor, scope_id, session_id)
        if row["archived"]:
            connection.commit()
            return
        active = _find_active_task_slot(cursor, session_id)
        if active is not None:
            raise KernelCommandError(
                409,
                "session_has_active_task",
                "当前会话仍有进行中的任务，暂不可归档。",
                extra={
                    "active_task_id": str(active["id"]),
                    "active_task_status": str(active["status"]),
                },
            )
        cursor.execute(
            "UPDATE sessions SET archived = 1, updated_at = UTC_TIMESTAMP(6) WHERE id = %s AND scope_id = %s",
            (session_id, scope_id),
        )
        connection.commit()


def ensure_session_writable(
    settings: DatabaseSettings, scope_id: str, session_id: str
) -> SessionSummary:
    """Read-only check used before any persistence (e.g. before returning 503 model_not_configured)."""
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        row = _read_session_row(cursor, scope_id, session_id)
        if row["archived"]:
            raise KernelCommandError(
                409, "session_archived", "会话已归档，无法继续发送消息。"
            )
        return _row_to_session_summary(row)


def _read_message_window(
    cursor: TransactionCursor,
    session_id: str,
    *,
    before_message_id: int | None,
    limit: int,
) -> tuple[list[StoredMessageRecord], bool, int | None]:
    cursor.execute(
        "SELECT id, role, kind FROM messages WHERE session_id = %s ORDER BY id ASC",
        (session_id,),
    )
    anchors = [
        (int(str(r["id"])), str(r["role"]), str(r["kind"])) for r in cursor.fetchall()
    ]
    selected_ids, has_more, next_before = _paginate_message_window(
        anchors, before_message_id=before_message_id, limit=limit
    )
    if not selected_ids:
        return [], has_more, next_before
    cursor.execute(
        """
        SELECT * FROM messages
        WHERE session_id = %s AND id >= %s AND id <= %s
        ORDER BY id ASC
        """,
        (session_id, selected_ids[0], selected_ids[-1]),
    )
    return [_row_to_stored_message(r) for r in cursor.fetchall()], has_more, next_before


def _read_assistant_usage_state(
    cursor: TransactionCursor, session_id: str
) -> tuple[object, MainMeasurement | None, list[TokenUsage]]:
    cursor.execute(
        """
        SELECT usage_json, meta_json FROM messages
        WHERE session_id = %s AND role = 'assistant'
        ORDER BY id ASC
        """,
        (session_id,),
    )
    assistant_rows = cursor.fetchall()
    last_meta = _load_json(assistant_rows[-1]["meta_json"]) if assistant_rows else None
    measurement = read_measurement(last_meta) if assistant_rows else None
    assistant_usages = [
        usage
        for r in assistant_rows
        if (usage := _parse_usage(r.get("usage_json"))) is not None
    ]
    return last_meta, measurement, assistant_usages


def _read_task_status_snapshot(
    cursor: TransactionCursor, session_id: str, history_generation: int
) -> tuple[TaskView | None, InterruptedTaskView | None]:
    active_row = _find_active_task_slot(cursor, session_id)
    if active_row is not None and active_row["status"] in ACTIVE_TASK_STATUSES:
        return _row_to_task_view(active_row), None
    # Use created_at then latest message ID so recovery timestamp bumps
    # or clock ties never let an earlier interruption override a newer task.
    cursor.execute(
        """
        SELECT id, status, error_code, error_message, updated_at,
               COALESCE(
                   (
                       SELECT MAX(m.id) FROM messages m
                       WHERE m.session_id = tasks.session_id
                         AND m.task_id = tasks.id
                   ),
                   0
               ) AS latest_message_id
        FROM tasks
        WHERE session_id = %s AND history_generation = %s
        ORDER BY created_at DESC, latest_message_id DESC, id DESC
        LIMIT 1
        """,
        (session_id, history_generation),
    )
    latest_task_row = cursor.fetchone()
    if latest_task_row is None or str(latest_task_row["status"]) != "interrupted":
        return None, None
    raw_code = latest_task_row.get("error_code")
    raw_msg = latest_task_row.get("error_message")
    return (
        None,
        InterruptedTaskView(
            id=str(latest_task_row["id"]),
            status="interrupted",
            error_code=str(raw_code) if raw_code is not None else None,
            error_message=str(raw_msg) if raw_msg is not None else None,
            updated_at=_parse_utc(latest_task_row["updated_at"]),
        ),
    )


def _resolve_valid_measurement(
    last_meta: object,
    measurement: MainMeasurement | None,
    *,
    active_compaction_id: int | None,
    history_generation: int,
) -> tuple[int | None, InputCalibration | None]:
    if measurement is None:
        return None, None
    if isinstance(last_meta, Mapping) and "compaction_id" in last_meta:
        raw_cid = last_meta["compaction_id"]
        recorded_compaction_id = int(str(raw_cid)) if raw_cid is not None else None
    elif measurement.calibration is not None:
        recorded_compaction_id = measurement.calibration.main.compaction_id
    else:
        recorded_compaction_id = None
    if recorded_compaction_id != active_compaction_id:
        return None, None
    if (
        measurement.calibration is not None
        and measurement.calibration.main.history_generation != history_generation
    ):
        return None, None
    return measurement.estimate, measurement.calibration


def read_session_snapshot_data(
    settings: DatabaseSettings,
    scope_id: str,
    session_id: str,
    *,
    before_message_id: int | None = None,
    limit: int = 50,
) -> SessionSnapshotData:
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
        _consistent_read_snapshot(connection, cursor),
    ):
        session_row = _read_session_row(cursor, scope_id, session_id)
        messages, has_more, next_before = _read_message_window(
            cursor,
            session_id,
            before_message_id=before_message_id,
            limit=limit,
        )
        last_meta, measurement, assistant_usages = _read_assistant_usage_state(
            cursor, session_id
        )
        active_task, last_interrupted_task = _read_task_status_snapshot(
            cursor, session_id, int(str(session_row["history_generation"]))
        )
        cursor.execute(
            "SELECT * FROM approvals WHERE session_id = %s ORDER BY created_at ASC, id ASC",
            (session_id,),
        )
        approval_history = [_row_to_approval_view(r) for r in cursor.fetchall()]
        pending_approval = next(
            (a for a in approval_history if a.status in {"pending", "executing"}),
            None,
        )
        cursor.execute(
            """SELECT * FROM inbox WHERE session_id = %s
            ORDER BY created_at ASC, id ASC""",
            (session_id,),
        )
        inbox_items = [_row_to_inbox_view(r) for r in cursor.fetchall()]
        cursor.execute(
            "SELECT * FROM compactions WHERE session_id = %s ORDER BY id ASC",
            (session_id,),
        )
        compaction_rows = cursor.fetchall()
        compaction_count = len(compaction_rows)
        compaction_summary = (
            _row_to_compaction_view(compaction_rows[-1]) if compaction_rows else None
        )
        compaction_usages = _load_compaction_usages(cursor, session_id, compaction_rows)
        summary = _row_to_session_summary(session_row, compaction_count)
        estimated_input_tokens, latest_calibration = _resolve_valid_measurement(
            last_meta,
            measurement,
            active_compaction_id=(
                compaction_summary.id if compaction_summary is not None else None
            ),
            history_generation=summary.history_generation,
        )
        return SessionSnapshotData(
            session=summary,
            messages=messages,
            has_more=has_more,
            next_before_message_id=next_before,
            active_task=active_task,
            pending_approval=pending_approval,
            approval_history=approval_history,
            inbox_items=inbox_items,
            compaction_summary=compaction_summary,
            estimated_input_tokens=estimated_input_tokens,
            assistant_usages=assistant_usages,
            compaction_usages=compaction_usages,
            compaction_count=compaction_count,
            last_interrupted_task=last_interrupted_task,
            latest_calibration=latest_calibration,
        )


def _build_user_prompt_payload(
    text: str, attachments: Sequence[PreparedAttachment]
) -> tuple[list[dict[str, object]], dict[str, object] | None, str]:
    normalized_text = text.strip()
    content_blocks: list[dict[str, object]] = []
    if normalized_text:
        content_blocks.append({"type": "text", "text": normalized_text})
    if attachments:
        content_blocks.append(
            {
                "type": "image",
                "mime_type": attachments[0].mime_type,
                "placeholder": attachments[0].placeholder,
            }
        )
    meta: dict[str, object] | None = (
        {"attachments": [item.to_meta_dict() for item in attachments]}
        if attachments
        else None
    )
    title_seed = normalized_text or (attachments[0].placeholder if attachments else "")
    return content_blocks, meta, title_seed[:30]


def _find_existing_prompt_submission(
    cursor: TransactionCursor,
    *,
    session_id: str,
    history_generation: int,
    client_request_id: str,
    request_hash: str,
) -> tuple[dict, dict] | None:
    cursor.execute(
        """
        SELECT * FROM tasks
        WHERE session_id = %s AND history_generation = %s AND client_request_id = %s
        LIMIT 1
        """,
        (session_id, history_generation, client_request_id),
    )
    existing = cursor.fetchone()
    if existing is None:
        return None
    if str(existing["request_hash"]) != request_hash:
        raise KernelCommandError(
            409,
            "request_id_conflict",
            "同一请求标识对应了不同的消息内容，请勿自动重发。",
            extra={"existing_task_id": str(existing["id"])},
        )
    cursor.execute(
        """
        SELECT * FROM messages
        WHERE task_id = %s AND role = 'user' AND kind = 'prompt'
        ORDER BY id ASC
        LIMIT 1
        """,
        (existing["id"],),
    )
    msg_row = cursor.fetchone()
    if msg_row is None:
        raise RuntimeError("Existing task is missing its prompt message")
    return existing, msg_row


def submit_user_message(
    settings: DatabaseSettings,
    *,
    scope_id: str,
    session_id: str,
    client_request_id: str,
    history_generation: int,
    text: str,
    attachments: Sequence[PreparedAttachment],
    request_hash: str,
    boot_id: str,
) -> SubmitMessageResult:
    """Atomically verify generation, idempotency, active task, and insert task + prompt message."""
    content_blocks, meta, default_title = _build_user_prompt_payload(text, attachments)

    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        try:
            session_row = _lock_session_row(cursor, scope_id, session_id)
            if session_row["archived"]:
                raise KernelCommandError(
                    409, "session_archived", "会话已归档，无法发送消息。"
                )
            current_gen = int(str(session_row["history_generation"]))
            if history_generation != current_gen:
                raise KernelCommandError(
                    409,
                    "stale_history_generation",
                    "会话历史已发生变化，请刷新后重试。",
                    extra={"current_history_generation": current_gen},
                )

            existing = _find_existing_prompt_submission(
                cursor,
                session_id=session_id,
                history_generation=current_gen,
                client_request_id=client_request_id,
                request_hash=request_hash,
            )
            if existing is not None:
                task_row, msg_row = existing
                connection.commit()
                return SubmitMessageResult(
                    deduplicated=True,
                    history_generation=current_gen,
                    task=_row_to_task_view(task_row),
                    user_message=_row_to_stored_message(msg_row),
                )

            active = _find_active_task_slot(cursor, session_id)
            if active is not None:
                raise KernelCommandError(
                    409,
                    "active_task_exists",
                    "当前会话仍有进行中的任务，请等待完成后再发送。",
                    extra={
                        "active_task_id": str(active["id"]),
                        "active_task_status": str(active["status"]),
                    },
                )

            task_id = f"task_{uuid4().hex[:16]}"
            cursor.execute(
                """
                INSERT INTO tasks (
                    id, session_id, history_generation, client_request_id, request_hash,
                    status, active_task_slot, boot_id, next_tool_index, step_count,
                    stop_requested, created_at, updated_at
                ) VALUES (
                    %s, %s, %s, %s, %s,
                    'running', 1, %s, 0, 0,
                    0, UTC_TIMESTAMP(6), UTC_TIMESTAMP(6)
                )
                """,
                (
                    task_id,
                    session_id,
                    current_gen,
                    client_request_id,
                    request_hash,
                    boot_id,
                ),
            )
            cursor.execute(
                """
                INSERT INTO messages (
                    session_id, task_id, role, kind, content_json, meta_json, created_at
                ) VALUES (%s, %s, 'user', 'prompt', %s, %s, UTC_TIMESTAMP(6))
                """,
                (
                    session_id,
                    task_id,
                    _dump_json(content_blocks),
                    _dump_json(meta) if meta is not None else None,
                ),
            )
            msg_id = int(str(cursor.lastrowid))
            new_title = str(session_row["title"]) or default_title
            cursor.execute(
                """
                UPDATE sessions
                SET title = %s, updated_at = UTC_TIMESTAMP(6)
                WHERE id = %s AND scope_id = %s
                """,
                (new_title, session_id, scope_id),
            )
            cursor.execute("SELECT * FROM tasks WHERE id = %s", (task_id,))
            task_row = cursor.fetchone()
            cursor.execute("SELECT * FROM messages WHERE id = %s", (msg_id,))
            msg_row = cursor.fetchone()
            connection.commit()
            assert task_row is not None and msg_row is not None
            return SubmitMessageResult(
                deduplicated=False,
                history_generation=current_gen,
                task=_row_to_task_view(task_row),
                user_message=_row_to_stored_message(msg_row),
            )
        except Exception:
            connection.rollback()
            raise


def message_history_digest(records: Sequence[StoredMessageRecord]) -> str:
    """Canonical SHA-256 fingerprint of persisted message rows."""
    payload = [
        [record.id, record.task_id, record.role, record.kind, record.content]
        for record in records
    ]
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def claim_message_meta_flag(
    settings: DatabaseSettings,
    *,
    scope_id: str,
    session_id: str,
    task_id: str,
    history_generation: int,
    message_id: int,
    flag_key: str,
) -> bool:
    """Atomically set a private boolean flag in a user message's meta_json if unset."""
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        try:
            cursor.execute(
                "SELECT archived, history_generation FROM sessions WHERE id = %s AND scope_id = %s FOR UPDATE",
                (session_id, scope_id),
            )
            session_row = cursor.fetchone()
            if (
                session_row is None
                or session_row["archived"]
                or int(str(session_row["history_generation"])) != history_generation
            ):
                connection.rollback()
                return False
            if not _is_task_running_for_update(cursor, session_id, task_id):
                connection.rollback()
                return False
            cursor.execute(
                "SELECT meta_json FROM messages WHERE id = %s AND session_id = %s AND task_id = %s AND role = 'user' FOR UPDATE",
                (message_id, session_id, task_id),
            )
            msg_row = cursor.fetchone()
            if msg_row is None:
                connection.rollback()
                return False
            raw_meta = _load_json(msg_row.get("meta_json"))
            if raw_meta is None:
                meta: dict[str, object] = {}
            elif isinstance(raw_meta, Mapping):
                meta = dict(raw_meta)
            else:
                connection.rollback()
                return False
            if meta.get(flag_key) is True:
                connection.rollback()
                return False
            meta[flag_key] = True
            cursor.execute(
                "UPDATE messages SET meta_json = %s WHERE id = %s AND session_id = %s AND task_id = %s",
                (_dump_json(meta), message_id, session_id, task_id),
            )
            connection.commit()
            return True
        except Exception:
            connection.rollback()
            raise


def load_history_and_compaction(
    settings: DatabaseSettings, session_id: str
) -> tuple[list[StoredMessageRecord], CompactionSummaryView | None]:
    """Read session messages and the latest compaction summary on one snapshot."""
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
        _consistent_read_snapshot(connection, cursor),
    ):
        cursor.execute(
            "SELECT * FROM messages WHERE session_id = %s ORDER BY id ASC",
            (session_id,),
        )
        history = [_row_to_stored_message(r) for r in cursor.fetchall()]
        cursor.execute(
            "SELECT * FROM compactions WHERE session_id = %s ORDER BY id DESC LIMIT 1",
            (session_id,),
        )
        comp_row = cursor.fetchone()
        compaction = _row_to_compaction_view(comp_row) if comp_row else None
        return history, compaction


def _insert_compaction_usage_event(
    cursor: TransactionCursor,
    *,
    call_id: str,
    session_id: str,
    task_id: str | None,
    history_generation: int,
    reason: str,
    outcome: CompactionUsageOutcome,
    detail_reason: str | None,
    compaction_id: int | None,
    usage: TokenUsage,
) -> None:
    cursor.execute(
        """
        INSERT INTO compaction_usage_events (
            call_id, session_id, task_id, history_generation,
            reason, outcome, detail_reason, compaction_id, usage_json, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, UTC_TIMESTAMP(6))
        ON DUPLICATE KEY UPDATE id = id
        """,
        (
            call_id,
            session_id,
            task_id,
            history_generation,
            reason[:40],
            outcome,
            detail_reason[:64] if detail_reason is not None else None,
            compaction_id,
            _dump_json(usage.model_dump()),
        ),
    )


def _load_compaction_usages(
    cursor: TransactionCursor,
    session_id: str,
    compaction_rows: Sequence[Mapping[str, object]],
) -> list[TokenUsage]:
    cursor.execute(
        """
        SELECT compaction_id, usage_json
        FROM compaction_usage_events
        WHERE session_id = %s
        ORDER BY id ASC
        """,
        (session_id,),
    )
    event_entries: list[tuple[int | None, TokenUsage]] = []
    for row in cursor.fetchall():
        parsed = _parse_usage(row.get("usage_json"))
        if parsed is None:
            continue
        raw_cid = row.get("compaction_id")
        cid = int(str(raw_cid)) if raw_cid is not None else None
        event_entries.append((cid, parsed))
    compaction_entries = [
        (int(str(row["id"])), parsed)
        for row in compaction_rows
        if (parsed := _parse_usage(row.get("usage_json"))) is not None
    ]
    return aggregate_compaction_usages(event_entries, compaction_entries)


def record_compaction_usage_event(
    settings: DatabaseSettings,
    *,
    call_id: str,
    scope_id: str,
    session_id: str,
    task_id: str | None,
    history_generation: int,
    reason: str,
    outcome: CompactionUsageOutcome,
    detail_reason: str | None,
    usage: TokenUsage,
) -> bool:
    """Persist one non-committed summary call's billed usage idempotently if session exists."""
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        try:
            cursor.execute(
                "SELECT id FROM sessions WHERE id = %s AND scope_id = %s FOR UPDATE",
                (session_id, scope_id),
            )
            if cursor.fetchone() is None:
                connection.rollback()
                return False
            _insert_compaction_usage_event(
                cursor,
                call_id=call_id,
                session_id=session_id,
                task_id=task_id,
                history_generation=history_generation,
                reason=reason,
                outcome=outcome,
                detail_reason=detail_reason,
                compaction_id=None,
                usage=usage,
            )
            connection.commit()
            return True
        except Exception:
            connection.rollback()
            raise


def _compaction_target_mismatch(
    cursor: TransactionCursor,
    session_id: str,
    *,
    base_compaction_id: int | None,
    base_first_kept_message_id: int | None,
    first_kept_message_id: int,
    expected_history_digest: str,
    expected_anchor_digest: str,
) -> str | None:
    cursor.execute(
        "SELECT id, first_kept_message_id FROM compactions WHERE session_id = %s ORDER BY id DESC LIMIT 1",
        (session_id,),
    )
    latest_comp = cursor.fetchone()
    current_comp_id = int(str(latest_comp["id"])) if latest_comp is not None else None
    current_kept_id = (
        int(str(latest_comp["first_kept_message_id"]))
        if latest_comp is not None
        else None
    )
    if (
        current_comp_id != base_compaction_id
        or current_kept_id != base_first_kept_message_id
    ):
        return "stale_base"
    if (
        base_first_kept_message_id is not None
        and first_kept_message_id <= base_first_kept_message_id
    ):
        return "anchor_not_advanced"

    cursor.execute(
        "SELECT * FROM messages WHERE session_id = %s ORDER BY id ASC",
        (session_id,),
    )
    rows = [_row_to_stored_message(r) for r in cursor.fetchall()]
    if message_history_digest(rows) != expected_history_digest:
        return "history_changed"
    anchor_row = next((row for row in rows if row.id == first_kept_message_id), None)
    if (
        anchor_row is None
        or message_history_digest([anchor_row]) != expected_anchor_digest
    ):
        return "anchor_changed"
    return None


def commit_compaction_if_matching(
    settings: DatabaseSettings,
    *,
    scope_id: str,
    session_id: str,
    task_id: str | None,
    history_generation: int,
    base_compaction_id: int | None,
    base_first_kept_message_id: int | None,
    expected_history_digest: str,
    first_kept_message_id: int,
    expected_anchor_digest: str,
    summary_text: str,
    usage: TokenUsage | None,
    call_id: str | None = None,
    reason: str = "preventive",
) -> CompactionCommitResult | None:
    """Persist a compaction summary only when history, generation, and base match under lock.

    When the session still exists in ``scope_id`` and the call returned ``usage``,
    the billed usage is recorded once in ``compaction_usage_events`` even if the
    candidate summary is discarded due to concurrency, rewind, or task state.
    """
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        try:
            cursor.execute(
                "SELECT * FROM sessions WHERE id = %s AND scope_id = %s FOR UPDATE",
                (session_id, scope_id),
            )
            session_row = cursor.fetchone()
            if session_row is None:
                connection.rollback()
                return None

            discard_reason: str | None = None
            if session_row["archived"]:
                discard_reason = "session_archived"
            elif int(str(session_row["history_generation"])) != history_generation:
                discard_reason = "stale_generation"
            elif task_id is not None and not _is_task_running_for_update(
                cursor, session_id, task_id
            ):
                discard_reason = "task_not_running"
            else:
                discard_reason = _compaction_target_mismatch(
                    cursor,
                    session_id,
                    base_compaction_id=base_compaction_id,
                    base_first_kept_message_id=base_first_kept_message_id,
                    first_kept_message_id=first_kept_message_id,
                    expected_history_digest=expected_history_digest,
                    expected_anchor_digest=expected_anchor_digest,
                )

            if discard_reason is not None:
                if usage is None:
                    connection.rollback()
                else:
                    _insert_compaction_usage_event(
                        cursor,
                        call_id=call_id or new_summary_call_id(),
                        session_id=session_id,
                        task_id=task_id,
                        history_generation=history_generation,
                        reason=reason,
                        outcome="discarded",
                        detail_reason=discard_reason,
                        compaction_id=None,
                        usage=usage,
                    )
                    connection.commit()
                return None

            cursor.execute(
                """
                INSERT INTO compactions (
                    session_id, first_kept_message_id, summary_text, usage_json, created_at
                ) VALUES (%s, %s, %s, %s, UTC_TIMESTAMP(6))
                """,
                (
                    session_id,
                    first_kept_message_id,
                    summary_text,
                    _dump_json(usage.model_dump()) if usage is not None else None,
                ),
            )
            inserted_id = int(str(cursor.lastrowid))
            if usage is not None:
                _insert_compaction_usage_event(
                    cursor,
                    call_id=call_id or f"comp_{inserted_id}",
                    session_id=session_id,
                    task_id=task_id,
                    history_generation=history_generation,
                    reason=reason,
                    outcome="committed",
                    detail_reason=None,
                    compaction_id=inserted_id,
                    usage=usage,
                )
            cursor.execute("SELECT * FROM compactions WHERE id = %s", (inserted_id,))
            saved_row = cursor.fetchone()
            assert saved_row is not None
            cursor.execute(
                "SELECT id, usage_json FROM compactions WHERE session_id = %s ORDER BY id ASC",
                (session_id,),
            )
            compaction_rows = cursor.fetchall()
            compaction_usages = _load_compaction_usages(
                cursor, session_id, compaction_rows
            )
            connection.commit()
            return CompactionCommitResult(
                summary=_row_to_compaction_view(saved_row),
                compaction_count=len(compaction_rows),
                compaction_usage=sum_token_usage(compaction_usages),
            )
        except Exception:
            connection.rollback()
            raise


def load_session_history(
    settings: DatabaseSettings, session_id: str
) -> list[StoredMessageRecord]:
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        cursor.execute(
            "SELECT * FROM messages WHERE session_id = %s ORDER BY id ASC",
            (session_id,),
        )
        return [_row_to_stored_message(r) for r in cursor.fetchall()]


def latest_compaction_id(settings: DatabaseSettings, session_id: str) -> int | None:
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        cursor.execute(
            "SELECT MAX(id) AS latest FROM compactions WHERE session_id = %s",
            (session_id,),
        )
        latest = cursor.fetchone()["latest"]
        return int(str(latest)) if latest is not None else None


def commit_assistant_and_finish_task(
    settings: DatabaseSettings,
    *,
    scope_id: str,
    session_id: str,
    task_id: str,
    history_generation: int,
    content: Sequence[Mapping[str, object]],
    usage: TokenUsage | None,
    stop_reason: str,
    measurement: MainMeasurement | None = None,
    compaction_id: int | None = None,
    truncated: bool = False,
    task_status: str = "completed",
    error_code: str | None = None,
    error_message: str | None = None,
) -> FinalReplyChange | None:
    """Commit assistant reply and transition task out of active state atomically.

    Returns None if the session generation changed or task is no longer running.
    """
    meta: dict[str, object] = {
        "stop_reason": stop_reason,
        "truncated": truncated,
        "compaction_id": compaction_id,
    }
    if measurement is not None:
        meta["main_measurement"] = measurement.model_dump()
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        try:
            session_row = _lock_session_row(cursor, scope_id, session_id)
            if int(str(session_row["history_generation"])) != history_generation:
                connection.rollback()
                return None
            cursor.execute(
                "SELECT * FROM tasks WHERE id = %s AND session_id = %s FOR UPDATE",
                (task_id, session_id),
            )
            task_row = cursor.fetchone()
            if task_row is None or task_row["status"] != "running":
                connection.rollback()
                return None

            items = _cancel_queued_inbox(cursor, session_id=session_id, task_id=task_id)
            stopped = bool(task_row["stop_requested"])
            saved_msg = None
            if stopped:
                task_status = "stopped"
                error_code = "cancelled"
                error_message = "任务已停止。"
            else:
                cursor.execute(
                    """
                    INSERT INTO messages (
                        session_id, task_id, role, kind, content_json,
                        usage_json, meta_json, created_at
                    ) VALUES (%s, %s, 'assistant', 'assistant', %s, %s, %s, UTC_TIMESTAMP(6))
                    """,
                    (
                        session_id,
                        task_id,
                        _dump_json(list(content)),
                        _dump_json(usage.model_dump()) if usage is not None else None,
                        _dump_json(meta),
                    ),
                )
                cursor.execute(
                    "SELECT * FROM messages WHERE id = %s", (cursor.lastrowid,)
                )
                saved_msg = cursor.fetchone()
                assert saved_msg is not None
            cursor.execute(
                """
                UPDATE tasks
                SET status = %s, active_task_slot = NULL, active_batch_message_id = NULL, next_tool_index = 0,
                    error_code = %s, error_message = %s,
                    updated_at = UTC_TIMESTAMP(6)
                WHERE id = %s AND session_id = %s
                """,
                (task_status, error_code, error_message, task_id, session_id),
            )
            cursor.execute(
                "UPDATE sessions SET updated_at = UTC_TIMESTAMP(6) WHERE id = %s AND scope_id = %s",
                (session_id, scope_id),
            )
            cursor.execute("SELECT * FROM tasks WHERE id = %s", (task_id,))
            saved_task = cursor.fetchone()
            connection.commit()
            assert saved_task is not None
            return FinalReplyChange(
                _row_to_stored_message(saved_msg) if saved_msg is not None else None,
                _row_to_task_view(saved_task),
                inbox_items=items,
                stopped=stopped,
            )
        except Exception:
            connection.rollback()
            raise


def commit_final_reply_and_check_inbox(
    settings: DatabaseSettings,
    *,
    scope_id: str,
    session_id: str,
    task_id: str,
    history_generation: int,
    content: Sequence[Mapping[str, object]],
    usage: TokenUsage | None,
    stop_reason: str,
    measurement: MainMeasurement | None = None,
    compaction_id: int | None = None,
    truncated: bool = False,
) -> FinalReplyChange | None:
    """Commit a final reply and atomically decide whether to finish or consume steering."""
    meta: dict[str, object] = {
        "stop_reason": stop_reason,
        "truncated": truncated,
        "compaction_id": compaction_id,
    }
    if measurement is not None:
        meta["main_measurement"] = measurement.model_dump()
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        try:
            session = _lock_session_row(cursor, scope_id, session_id)
            if int(str(session["history_generation"])) != history_generation:
                connection.rollback()
                return None
            cursor.execute(
                "SELECT * FROM tasks WHERE id=%s AND session_id=%s FOR UPDATE",
                (task_id, session_id),
            )
            task = cursor.fetchone()
            if task is None or task["status"] != "running":
                connection.rollback()
                return None
            if task["stop_requested"]:
                items = _cancel_queued_inbox(
                    cursor, session_id=session_id, task_id=task_id
                )
                cursor.execute(
                    """UPDATE tasks SET status='stopped',active_task_slot=NULL,active_batch_message_id=NULL,
                    next_tool_index=0,error_code='cancelled',error_message='任务已停止。',updated_at=UTC_TIMESTAMP(6)
                    WHERE id=%s AND status='running'""",
                    (task_id,),
                )
                cursor.execute("SELECT * FROM tasks WHERE id=%s", (task_id,))
                saved_task = cursor.fetchone()
                connection.commit()
                assert saved_task is not None
                return FinalReplyChange(
                    None, _row_to_task_view(saved_task), inbox_items=items, stopped=True
                )

            cursor.execute(
                """INSERT INTO messages (session_id,task_id,role,kind,content_json,usage_json,meta_json,created_at)
                VALUES (%s,%s,'assistant','assistant',%s,%s,%s,UTC_TIMESTAMP(6))""",
                (
                    session_id,
                    task_id,
                    _dump_json(list(content)),
                    _dump_json(usage.model_dump()) if usage is not None else None,
                    _dump_json(meta),
                ),
            )
            message_id = int(str(cursor.lastrowid))
            cursor.execute("SELECT * FROM messages WHERE id=%s", (message_id,))
            saved_message = cursor.fetchone()
            assert saved_message is not None
            saved_msg = _row_to_stored_message(saved_message)
            steering_messages, inbox_items = _consume_queued_inbox(
                cursor, session_id=session_id, task_id=task_id
            )
            if steering_messages:
                cursor.execute(
                    "UPDATE tasks SET step_count=0,updated_at=UTC_TIMESTAMP(6) WHERE id=%s",
                    (task_id,),
                )
            else:
                cursor.execute(
                    """UPDATE tasks SET status='completed',active_task_slot=NULL,active_batch_message_id=NULL,
                    next_tool_index=0,error_code=NULL,error_message=NULL,updated_at=UTC_TIMESTAMP(6)
                    WHERE id=%s AND status='running'""",
                    (task_id,),
                )
            cursor.execute(
                "UPDATE sessions SET updated_at=UTC_TIMESTAMP(6) WHERE id=%s",
                (session_id,),
            )
            cursor.execute("SELECT * FROM tasks WHERE id=%s", (task_id,))
            saved_task = cursor.fetchone()
            connection.commit()
            assert saved_task is not None
            return FinalReplyChange(
                saved_msg,
                _row_to_task_view(saved_task),
                steering_messages,
                inbox_items,
            )
        except Exception:
            connection.rollback()
            raise


def commit_assistant_tool_calls(
    settings: DatabaseSettings,
    *,
    scope_id: str,
    session_id: str,
    task_id: str,
    history_generation: int,
    content: Sequence[Mapping[str, object]],
    usage: TokenUsage | None,
    stop_reason: str,
    measurement: MainMeasurement | None = None,
    compaction_id: int | None = None,
    step_count: int,
) -> tuple[StoredMessageRecord, TaskView] | None:
    """Persist an assistant tool_call batch and increment task.step_count atomically.

    Keeps the task running so tool executions follow strictly after message commit.
    """
    meta: dict[str, object] = {
        "stop_reason": stop_reason,
        "truncated": False,
        "step_number": step_count,
        "compaction_id": compaction_id,
    }
    if measurement is not None:
        meta["main_measurement"] = measurement.model_dump()
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        try:
            session_row = _lock_session_row(cursor, scope_id, session_id)
            if int(str(session_row["history_generation"])) != history_generation:
                connection.rollback()
                return None
            cursor.execute(
                "SELECT * FROM tasks WHERE id = %s AND session_id = %s FOR UPDATE",
                (task_id, session_id),
            )
            task_row = cursor.fetchone()
            if task_row is None or task_row["status"] != "running":
                connection.rollback()
                return None
            cursor.execute(
                """
                INSERT INTO messages (
                    session_id, task_id, role, kind, content_json,
                    usage_json, meta_json, created_at
                ) VALUES (%s, %s, 'assistant', 'assistant', %s, %s, %s, UTC_TIMESTAMP(6))
                """,
                (
                    session_id,
                    task_id,
                    _dump_json(list(content)),
                    _dump_json(usage.model_dump()) if usage is not None else None,
                    _dump_json(meta),
                ),
            )
            msg_id = int(str(cursor.lastrowid))
            cursor.execute(
                """
                UPDATE tasks
                SET step_count = %s,
                    active_batch_message_id = %s,
                    next_tool_index = 0,
                    updated_at = UTC_TIMESTAMP(6)
                WHERE id = %s AND session_id = %s
                """,
                (step_count, msg_id, task_id, session_id),
            )
            cursor.execute(
                "UPDATE sessions SET updated_at = UTC_TIMESTAMP(6) WHERE id = %s AND scope_id = %s",
                (session_id, scope_id),
            )
            cursor.execute("SELECT * FROM messages WHERE id = %s", (msg_id,))
            saved_msg = cursor.fetchone()
            cursor.execute("SELECT * FROM tasks WHERE id = %s", (task_id,))
            saved_task = cursor.fetchone()
            connection.commit()
            assert saved_msg is not None and saved_task is not None
            return _row_to_stored_message(saved_msg), _row_to_task_view(saved_task)
        except Exception:
            connection.rollback()
            raise


def _insert_tool_result(
    cursor: TransactionCursor,
    *,
    scope_id: str,
    session_id: str,
    task_id: str,
    tool_call_id: str,
    tool_name: str,
    model_content: str,
    details: Mapping[str, object] | None,
    structured: Mapping[str, object] | None,
    is_error: bool,
    call_index: int,
    completion_order: int,
    batch_message_id: int,
    duration_ms: int,
) -> StoredMessageRecord:
    """Persist one completed tool_result row in actual completion order."""
    content = [
        {
            "type": "tool_result",
            "tool_call_id": tool_call_id,
            "name": tool_name,
            "content": model_content,
            "is_error": is_error,
        }
    ]
    meta: dict[str, object] = {
        "call_index": call_index,
        "completion_order": completion_order,
        "batch_message_id": batch_message_id,
        "duration_ms": duration_ms,
    }
    cursor.execute(
        """
        INSERT INTO messages (
            session_id, task_id, role, kind, content_json,
            details_json, structured_json, meta_json, created_at
        ) VALUES (%s, %s, 'tool_result', 'tool_result', %s, %s, %s, %s, UTC_TIMESTAMP(6))
        """,
        (
            session_id,
            task_id,
            _dump_json(content),
            _dump_json(dict(details)) if details is not None else None,
            _dump_json(dict(structured)) if structured is not None else None,
            _dump_json(meta),
        ),
    )
    msg_id = int(str(cursor.lastrowid))
    cursor.execute(
        "UPDATE sessions SET updated_at = UTC_TIMESTAMP(6) WHERE id = %s AND scope_id = %s",
        (session_id, scope_id),
    )
    cursor.execute("SELECT * FROM messages WHERE id = %s", (msg_id,))
    saved_msg = cursor.fetchone()
    assert saved_msg is not None
    return _row_to_stored_message(saved_msg)


def commit_tool_result_message(
    settings: DatabaseSettings,
    *,
    scope_id: str,
    session_id: str,
    task_id: str,
    history_generation: int,
    tool_call_id: str,
    tool_name: str,
    model_content: str,
    details: Mapping[str, object] | None,
    structured: Mapping[str, object] | None,
    is_error: bool,
    call_index: int,
    completion_order: int,
    batch_message_id: int,
    duration_ms: int,
) -> StoredMessageRecord | None:
    """Persist one completed tool_result row in actual completion order."""
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        try:
            session_row = _lock_session_row(cursor, scope_id, session_id)
            if int(str(session_row["history_generation"])) != history_generation:
                connection.rollback()
                return None
            cursor.execute(
                "SELECT status FROM tasks WHERE id = %s AND session_id = %s FOR UPDATE",
                (task_id, session_id),
            )
            task_row = cursor.fetchone()
            if task_row is None or task_row["status"] != "running":
                connection.rollback()
                return None
            saved = _insert_tool_result(
                cursor,
                scope_id=scope_id,
                session_id=session_id,
                task_id=task_id,
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                model_content=model_content,
                details=details,
                structured=structured,
                is_error=is_error,
                call_index=call_index,
                completion_order=completion_order,
                batch_message_id=batch_message_id,
                duration_ms=duration_ms,
            )
            connection.commit()
            return saved
        except Exception:
            connection.rollback()
            raise


def _insert_user_text_message(
    cursor: TransactionCursor,
    *,
    session_id: str,
    task_id: str,
    kind: str,
    text: str,
    meta: Mapping[str, object] | None = None,
) -> StoredMessageRecord:
    cursor.execute(
        """INSERT INTO messages (session_id,task_id,role,kind,content_json,meta_json,created_at)
        VALUES (%s,%s,'user',%s,%s,%s,UTC_TIMESTAMP(6))""",
        (
            session_id,
            task_id,
            kind,
            _dump_json([{"type": "text", "text": text}]),
            _dump_json(meta) if meta is not None else None,
        ),
    )
    cursor.execute("SELECT * FROM messages WHERE id=%s", (int(str(cursor.lastrowid)),))
    row = cursor.fetchone()
    assert row is not None
    return _row_to_stored_message(row)


def _consume_queued_inbox(
    cursor: TransactionCursor, *, session_id: str, task_id: str, kind: str = "steer"
) -> tuple[tuple[StoredMessageRecord, ...], tuple[InboxItemView, ...]]:
    cursor.execute(
        """SELECT * FROM inbox WHERE session_id=%s AND task_id=%s AND status='queued'
        ORDER BY id ASC FOR UPDATE""",
        (session_id, task_id),
    )
    rows = cursor.fetchall()
    messages: list[StoredMessageRecord] = []
    items: list[InboxItemView] = []
    for row in rows:
        message = _insert_user_text_message(
            cursor,
            session_id=session_id,
            task_id=task_id,
            kind=kind,
            text=str(row["text"]),
        )
        cursor.execute(
            """UPDATE inbox SET status='consumed',consumed_message_id=%s,consumed_at=UTC_TIMESTAMP(6)
            WHERE id=%s AND status='queued'""",
            (message.id, row["id"]),
        )
        cursor.execute("SELECT * FROM inbox WHERE id=%s", (row["id"],))
        saved = cursor.fetchone()
        assert saved is not None
        messages.append(message)
        items.append(_row_to_inbox_view(saved))
    return tuple(messages), tuple(items)


def _cancel_queued_inbox(
    cursor: TransactionCursor, *, session_id: str, task_id: str
) -> tuple[InboxItemView, ...]:
    cursor.execute(
        """SELECT * FROM inbox WHERE session_id=%s AND task_id=%s AND status='queued'
        ORDER BY id ASC FOR UPDATE""",
        (session_id, task_id),
    )
    rows = cursor.fetchall()
    items: list[InboxItemView] = []
    for row in rows:
        cursor.execute(
            "UPDATE inbox SET status='cancelled',consumed_at=UTC_TIMESTAMP(6) WHERE id=%s AND status='queued'",
            (row["id"],),
        )
        cursor.execute("SELECT * FROM inbox WHERE id=%s", (row["id"],))
        saved = cursor.fetchone()
        assert saved is not None
        items.append(_row_to_inbox_view(saved))
    return tuple(items)


def drain_task_inbox(
    settings: DatabaseSettings,
    *,
    scope_id: str,
    session_id: str,
    task_id: str,
    history_generation: int,
) -> TaskInboxDrain | None:
    """At a task boundary, consume all queued steering or atomically stop the task."""
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        try:
            session = _lock_session_row(cursor, scope_id, session_id)
            if int(str(session["history_generation"])) != history_generation:
                connection.rollback()
                return None
            cursor.execute(
                "SELECT * FROM tasks WHERE id=%s AND session_id=%s FOR UPDATE",
                (task_id, session_id),
            )
            task = cursor.fetchone()
            if task is None or task["status"] not in ACTIVE_TASK_STATUSES:
                connection.rollback()
                return None
            if task["stop_requested"]:
                items = _cancel_queued_inbox(
                    cursor, session_id=session_id, task_id=task_id
                )
                cursor.execute(
                    """UPDATE tasks SET status='stopped',active_task_slot=NULL,active_batch_message_id=NULL,
                    next_tool_index=0,error_code='cancelled',error_message='任务已停止。',updated_at=UTC_TIMESTAMP(6)
                    WHERE id=%s AND status IN ('running','waiting_approval')""",
                    (task_id,),
                )
                cursor.execute("SELECT * FROM tasks WHERE id=%s", (task_id,))
                saved_task = cursor.fetchone()
                connection.commit()
                assert saved_task is not None
                return TaskInboxDrain(
                    _row_to_task_view(saved_task), inbox_items=items, stopped=True
                )
            if task["status"] != "running":
                connection.rollback()
                return None
            messages, items = _consume_queued_inbox(
                cursor, session_id=session_id, task_id=task_id
            )
            if not messages:
                connection.rollback()
                return None
            cursor.execute(
                "UPDATE tasks SET step_count=0,updated_at=UTC_TIMESTAMP(6) WHERE id=%s",
                (task_id,),
            )
            cursor.execute(
                "UPDATE sessions SET updated_at=UTC_TIMESTAMP(6) WHERE id=%s",
                (session_id,),
            )
            cursor.execute("SELECT * FROM tasks WHERE id=%s", (task_id,))
            saved_task = cursor.fetchone()
            connection.commit()
            assert saved_task is not None
            return TaskInboxDrain(_row_to_task_view(saved_task), messages, items)
        except Exception:
            connection.rollback()
            raise


def is_task_stop_requested(
    settings: DatabaseSettings, session_id: str, task_id: str
) -> bool:
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        cursor.execute(
            "SELECT stop_requested FROM tasks WHERE id=%s AND session_id=%s",
            (task_id, session_id),
        )
        row = cursor.fetchone()
        return bool(row and row["stop_requested"])


def request_task_stop(
    settings: DatabaseSettings,
    *,
    scope_id: str,
    session_id: str,
    task_id: str,
    history_generation: int,
) -> TaskCommandChange:
    """Request stop, preserving an executing approved write until its transaction settles."""
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        try:
            session = _lock_session_row(cursor, scope_id, session_id)
            if int(str(session["history_generation"])) != history_generation:
                raise KernelCommandError(
                    409, "stale_history_generation", "会话历史已变化，请同步后重试。"
                )
            cursor.execute(
                "SELECT * FROM tasks WHERE id=%s AND session_id=%s FOR UPDATE",
                (task_id, session_id),
            )
            task = cursor.fetchone()
            if task is None:
                raise KernelCommandError(404, "task_not_found", "找不到该任务。")
            if task["status"] not in ACTIVE_TASK_STATUSES:
                if task["status"] == "stopped":
                    connection.commit()
                    return TaskCommandChange(_row_to_task_view(task))
                raise KernelCommandError(
                    409, "task_not_active", "当前任务已完成，无法停止。"
                )

            inbox_items = _cancel_queued_inbox(
                cursor, session_id=session_id, task_id=task_id
            )
            messages: list[StoredMessageRecord] = []
            approval_view: ApprovalView | None = None
            if task["status"] == "waiting_approval":
                cursor.execute(
                    """SELECT * FROM approvals WHERE session_id=%s AND task_id=%s AND status='pending'
                    ORDER BY created_at ASC,id ASC FOR UPDATE""",
                    (session_id, task_id),
                )
                card = cursor.fetchone()
                if card is not None:
                    approval_view = _row_to_approval_view(card)
                    batch_id = card.get("trigger_message_id")
                    index = _pending_card_tool_index(card, task)
                    cursor.execute(
                        "SELECT * FROM messages WHERE id=%s AND task_id=%s AND role='assistant'",
                        (batch_id, task_id),
                    )
                    batch = cursor.fetchone()
                    if batch is not None and batch_id is not None:
                        messages.extend(
                            _skip_remaining_tool_calls(
                                cursor,
                                scope_id=scope_id,
                                session_id=session_id,
                                task_id=task_id,
                                batch_id=int(str(batch_id)),
                                calls=_extract_tool_calls(batch),
                                start_index=index,
                                model_content="任务已停止，此工具调用未执行。",
                            )
                        )
                    cursor.execute(
                        """UPDATE approvals SET status='cancelled',result_json=%s,resolved_at=UTC_TIMESTAMP(6)
                        WHERE id=%s AND status='pending'""",
                        (
                            _dump_json({"status": "cancelled", "reason": "stopped"}),
                            card["id"],
                        ),
                    )
                    cursor.execute("SELECT * FROM approvals WHERE id=%s", (card["id"],))
                    saved_card = cursor.fetchone()
                    assert saved_card is not None
                    approval_view = _row_to_approval_view(saved_card)
                cursor.execute(
                    """UPDATE tasks SET status='stopped',stop_requested=1,active_task_slot=NULL,
                    active_batch_message_id=NULL,next_tool_index=0,error_code='cancelled',
                    error_message='任务已停止。',updated_at=UTC_TIMESTAMP(6) WHERE id=%s""",
                    (task_id,),
                )
            else:
                cursor.execute(
                    "UPDATE tasks SET stop_requested=1,updated_at=UTC_TIMESTAMP(6) WHERE id=%s",
                    (task_id,),
                )
            cursor.execute(
                "UPDATE sessions SET updated_at=UTC_TIMESTAMP(6) WHERE id=%s",
                (session_id,),
            )
            cursor.execute("SELECT * FROM tasks WHERE id=%s", (task_id,))
            saved_task = cursor.fetchone()
            connection.commit()
            assert saved_task is not None
            return TaskCommandChange(
                _row_to_task_view(saved_task),
                approval_view,
                tuple(messages),
                inbox_items,
            )
        except Exception:
            connection.rollback()
            raise


def _replay_revision_command(
    cursor: TransactionCursor,
    *,
    task: dict,
    existing: dict,
    task_id: str,
    approval_id: str,
    normalized_text: str,
) -> TaskCommandChange:
    if str(existing["task_id"]) != task_id or str(existing["text"]) != normalized_text:
        raise KernelCommandError(
            409, "request_id_conflict", "同一请求标识对应了不同的修改内容。"
        )
    consumed_message_id = existing.get("consumed_message_id")
    if consumed_message_id is None:
        raise KernelCommandError(
            409,
            "request_id_conflict",
            "同一请求标识已用于其他任务命令。",
        )
    cursor.execute(
        "SELECT kind,meta_json FROM messages WHERE id=%s AND task_id=%s",
        (consumed_message_id, task_id),
    )
    consumed = cursor.fetchone()
    command_meta = (
        _load_json(consumed.get("meta_json")) if consumed is not None else None
    )
    if (
        consumed is None
        or consumed["kind"] != "revise"
        or not isinstance(command_meta, Mapping)
        or command_meta.get("approval_id") != approval_id
    ):
        raise KernelCommandError(
            409,
            "request_id_conflict",
            "同一请求标识对应了不同的审批卡或任务命令。",
        )
    cursor.execute("SELECT * FROM approvals WHERE id=%s", (approval_id,))
    old_card = cursor.fetchone()
    return TaskCommandChange(
        _row_to_task_view(task),
        _row_to_approval_view(old_card) if old_card else None,
        inbox_items=(_row_to_inbox_view(existing),),
    )


def revise_waiting_task(
    settings: DatabaseSettings,
    *,
    scope_id: str,
    session_id: str,
    task_id: str,
    approval_id: str,
    history_generation: int,
    client_request_id: str,
    text: str,
    boot_id: str,
) -> TaskCommandChange:
    """Atomically invalidate the current card, persist skipped results and replan text."""
    normalized = text.strip()
    if not normalized:
        raise KernelCommandError(422, "empty_revision", "修改要求不能为空。")
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        try:
            session = _lock_session_row(cursor, scope_id, session_id)
            if (
                int(str(session["history_generation"])) != history_generation
                or session["archived"]
            ):
                raise KernelCommandError(
                    409, "stale_history_generation", "会话历史已变化，请同步后重试。"
                )
            cursor.execute(
                "SELECT * FROM tasks WHERE id=%s AND session_id=%s FOR UPDATE",
                (task_id, session_id),
            )
            task = cursor.fetchone()
            if task is None:
                raise KernelCommandError(404, "task_not_found", "找不到该任务。")
            cursor.execute(
                "SELECT * FROM inbox WHERE session_id=%s AND client_request_id=%s FOR UPDATE",
                (session_id, client_request_id),
            )
            existing = cursor.fetchone()
            if existing is not None:
                replayed = _replay_revision_command(
                    cursor,
                    task=task,
                    existing=existing,
                    task_id=task_id,
                    approval_id=approval_id,
                    normalized_text=normalized,
                )
                connection.commit()
                return replayed
            if task["status"] != "waiting_approval" or task["stop_requested"]:
                raise KernelCommandError(
                    409, "approval_conflict", "当前审批卡已处理，请同步后核对。"
                )
            cursor.execute(
                """SELECT * FROM approvals WHERE id=%s AND session_id=%s AND task_id=%s AND status='pending'
                FOR UPDATE""",
                (approval_id, session_id, task_id),
            )
            card = cursor.fetchone()
            batch_id = card.get("trigger_message_id") if card else None
            if card is None or batch_id is None or card["boot_id"] != task["boot_id"]:
                raise KernelCommandError(
                    409, "approval_conflict", "当前审批卡已处理，请同步后核对。"
                )
            cursor.execute(
                "SELECT * FROM messages WHERE id=%s AND task_id=%s AND role='assistant'",
                (batch_id, task_id),
            )
            batch = cursor.fetchone()
            if batch is None:
                raise KernelCommandError(
                    409, "approval_conflict", "当前审批卡对应的工具批次已变化。"
                )
            cursor.execute(
                """INSERT INTO inbox (session_id,task_id,client_request_id,text,status,created_at)
                VALUES (%s,%s,%s,%s,'queued',UTC_TIMESTAMP(6))""",
                (session_id, task_id, client_request_id, normalized),
            )
            inbox_id = int(str(cursor.lastrowid))
            messages = _skip_remaining_tool_calls(
                cursor,
                scope_id=scope_id,
                session_id=session_id,
                task_id=task_id,
                batch_id=int(str(batch_id)),
                calls=_extract_tool_calls(batch),
                start_index=_pending_card_tool_index(card, task),
                model_content="原计划已跳过，助手将按新的修改要求重新规划。",
            )
            cursor.execute(
                """UPDATE approvals SET status='cancelled',result_json=%s,resolved_at=UTC_TIMESTAMP(6)
                WHERE id=%s AND status='pending'""",
                (_dump_json({"status": "cancelled", "reason": "revised"}), approval_id),
            )
            cursor.execute("SELECT * FROM approvals WHERE id=%s", (approval_id,))
            saved_card = cursor.fetchone()
            assert saved_card is not None
            revise_message = _insert_user_text_message(
                cursor,
                session_id=session_id,
                task_id=task_id,
                kind="revise",
                text=normalized,
                meta={"approval_id": approval_id},
            )
            messages.append(revise_message)
            cursor.execute(
                """UPDATE inbox SET status='consumed',consumed_message_id=%s,consumed_at=UTC_TIMESTAMP(6)
                WHERE id=%s AND status='queued'""",
                (revise_message.id, inbox_id),
            )
            cursor.execute(
                """UPDATE tasks SET status='running',boot_id=%s,stop_requested=0,step_count=0,
                active_batch_message_id=NULL,next_tool_index=0,error_code=NULL,error_message=NULL,
                updated_at=UTC_TIMESTAMP(6) WHERE id=%s""",
                (boot_id, task_id),
            )
            cursor.execute(
                "UPDATE sessions SET updated_at=UTC_TIMESTAMP(6) WHERE id=%s",
                (session_id,),
            )
            cursor.execute("SELECT * FROM tasks WHERE id=%s", (task_id,))
            saved_task = cursor.fetchone()
            cursor.execute("SELECT * FROM inbox WHERE id=%s", (inbox_id,))
            saved_inbox = cursor.fetchone()
            connection.commit()
            assert saved_task is not None and saved_inbox is not None
            return TaskCommandChange(
                _row_to_task_view(saved_task),
                _row_to_approval_view(saved_card),
                tuple(messages),
                (_row_to_inbox_view(saved_inbox),),
            )
        except Exception:
            connection.rollback()
            raise


def read_task_tool_records(
    settings: DatabaseSettings,
    scope_id: str,
    session_id: str,
    task_id: str,
) -> list[StoredMessageRecord]:
    """Host-only lookup returning full tool_result records including structured data."""
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        _read_session_row(cursor, scope_id, session_id)
        cursor.execute(
            """
            SELECT * FROM messages
            WHERE session_id = %s AND task_id = %s AND role = 'tool_result'
            ORDER BY id ASC
            """,
            (session_id, task_id),
        )
        return [_row_to_stored_message(r) for r in cursor.fetchall()]


def publish_current_inbox_item(
    settings: DatabaseSettings,
    *,
    scope_id: str,
    session_id: str,
    task_id: str,
    history_generation: int,
    item_id: int,
    publish: Callable[[InboxItemView], object],
) -> None:
    """Publish committed inbox state while holding the same lock as task transitions."""
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        try:
            session = _lock_session_row(cursor, scope_id, session_id)
            if int(str(session["history_generation"])) != history_generation:
                connection.rollback()
                return
            cursor.execute(
                "SELECT * FROM inbox WHERE id=%s AND session_id=%s AND task_id=%s FOR UPDATE",
                (item_id, session_id, task_id),
            )
            item = cursor.fetchone()
            if item is not None:
                publish(_row_to_inbox_view(item))
            connection.commit()
        except Exception:
            connection.rollback()
            raise


def finish_task_terminal(
    settings: DatabaseSettings,
    *,
    scope_id: str,
    session_id: str,
    task_id: str,
    status: str,
    error_code: str | None = None,
    error_message: str | None = None,
) -> TaskCommandChange | None:
    """Finalize a running task without saving an assistant reply (error/dispatch failure/stop)."""
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        try:
            _lock_session_row(cursor, scope_id, session_id)
            cursor.execute(
                "SELECT * FROM tasks WHERE id = %s AND session_id = %s FOR UPDATE",
                (task_id, session_id),
            )
            task_row = cursor.fetchone()
            if task_row is None or task_row["status"] not in ACTIVE_TASK_STATUSES:
                connection.rollback()
                return None
            items = _cancel_queued_inbox(cursor, session_id=session_id, task_id=task_id)
            if task_row["stop_requested"]:
                status = "stopped"
                error_code = "cancelled"
                error_message = "任务已停止。"
            cursor.execute(
                """
                UPDATE tasks
                SET status = %s, active_task_slot = NULL, active_batch_message_id = NULL, next_tool_index = 0,
                    error_code = %s, error_message = %s,
                    updated_at = UTC_TIMESTAMP(6)
                WHERE id = %s AND session_id = %s
                """,
                (status, error_code, error_message, task_id, session_id),
            )
            cursor.execute(
                "UPDATE sessions SET updated_at = UTC_TIMESTAMP(6) WHERE id = %s AND scope_id = %s",
                (session_id, scope_id),
            )
            cursor.execute("SELECT * FROM tasks WHERE id = %s", (task_id,))
            saved_task = cursor.fetchone()
            connection.commit()
            assert saved_task is not None
            return TaskCommandChange(_row_to_task_view(saved_task), inbox_items=items)
        except Exception:
            connection.rollback()
            raise


def load_scope_session_stats(
    cursor: TransactionCursor, scope_ids: Sequence[str]
) -> dict[str, tuple[int, int]]:
    """Return {scope_id: (non_archived_session_count, pending_approval_count)}."""
    if not scope_ids:
        return {}
    unique_ids = list(dict.fromkeys(scope_ids))
    placeholders = ", ".join(["%s"] * len(unique_ids))
    counts: dict[str, list[int]] = {sid: [0, 0] for sid in unique_ids}

    cursor.execute(
        f"""
        SELECT scope_id, COUNT(*) AS n
        FROM sessions
        WHERE archived = 0 AND scope_id IN ({placeholders})
        GROUP BY scope_id
        """,
        unique_ids,
    )
    for row in cursor.fetchall():
        counts[str(row["scope_id"])][0] = int(str(row["n"]))

    cursor.execute(
        f"""
        SELECT s.scope_id, COUNT(*) AS n
        FROM approvals a
        JOIN sessions s ON a.session_id = s.id
        WHERE s.archived = 0 AND a.status = 'pending' AND s.scope_id IN ({placeholders})
        GROUP BY s.scope_id
        """,
        unique_ids,
    )
    for row in cursor.fetchall():
        counts[str(row["scope_id"])][1] = int(str(row["n"]))

    return {sid: (pair[0], pair[1]) for sid, pair in counts.items()}


def delete_scope_records(cursor: TransactionCursor, scope_id: str) -> None:
    """Delete all 6 kernel tables' rows for a scope inside the caller's transaction."""
    cursor.execute(
        "SELECT id FROM sessions WHERE scope_id = %s ORDER BY id FOR UPDATE",
        (scope_id,),
    )
    session_ids = [str(row["id"]) for row in cursor.fetchall()]
    if session_ids:
        placeholders = ", ".join(["%s"] * len(session_ids))
        for table in (
            "inbox",
            "compaction_usage_events",
            "compactions",
            "messages",
            "tasks",
        ):
            cursor.execute(
                f"DELETE FROM {table} WHERE session_id IN ({placeholders})",
                session_ids,
            )
    cursor.execute("DELETE FROM approvals WHERE scope_id = %s", (scope_id,))
    cursor.execute("DELETE FROM sessions WHERE scope_id = %s", (scope_id,))


@dataclass(frozen=True)
class WriteContext:
    """Generic session/batch identity and validated decision options passed to WritePolicy."""

    session_id: str
    task_id: str
    batch_message_id: int
    decision: str | None = None
    decision_options: Mapping[str, object] | None = None


@dataclass(frozen=True)
class WritePolicy:
    """Local callbacks only. prepare is read-only; apply rechecks facts under lock.

    Raise on failure to roll back. For partial success return continue_batch=False.
    Neither callback may commit, dispatch or call external services.
    """

    prepare_write: Callable[[TransactionCursor, str, str, dict], dict]
    apply_approved_write: Callable[
        [TransactionCursor, str, str, dict, dict], ToolExecutionResult
    ]
    lock_scope: Callable[[TransactionCursor, str], object] | None = None
    prepare_write_with_context: (
        Callable[[TransactionCursor, str, str, dict, WriteContext], dict] | None
    ) = None
    validate_decision_options: (
        Callable[[str, dict, dict, str, Mapping[str, object] | None], dict[str, object]]
        | None
    ) = None
    apply_approved_write_with_context: (
        Callable[
            [TransactionCursor, str, str, dict, dict, WriteContext], ToolExecutionResult
        ]
        | None
    ) = None
    rewind_scope_state: Callable[[TransactionCursor, str], object] | None = None
    describe_rewind_effects: Callable[[ApprovalView], list[RewindEffect]] | None = None


@dataclass(frozen=True)
class BatchTarget:
    scope_id: str
    session_id: str
    task_id: str
    generation: int
    batch_id: int
    boot_id: str


@dataclass(frozen=True)
class ApprovalChange:
    task: TaskView
    card: ApprovalView
    messages: tuple[StoredMessageRecord, ...] = ()
    remaining: tuple[ToolCallBlock, ...] = ()
    start_index: int = 0


def _conflict() -> KernelCommandError:
    return KernelCommandError(
        409, "approval_conflict", "审批或任务状态已变化，请刷新后核对。"
    )


def _lock_batch(
    cursor: TransactionCursor,
    target: BatchTarget,
    policy: WritePolicy | None,
    status: str,
    *,
    allow_stop_requested: bool = False,
) -> tuple[dict, list[ToolCallBlock]]:
    if policy and policy.lock_scope:
        policy.lock_scope(cursor, target.scope_id)
    session = _lock_session_row(cursor, target.scope_id, target.session_id)
    if session["history_generation"] != target.generation or session["archived"]:
        raise _conflict()
    cursor.execute(
        "SELECT * FROM tasks WHERE id=%s AND session_id=%s FOR UPDATE",
        (target.task_id, target.session_id),
    )
    task = cursor.fetchone()
    if (
        not task
        or task["status"] != status
        or task["history_generation"] != target.generation
        or task["active_batch_message_id"] != target.batch_id
        or (task["stop_requested"] and not allow_stop_requested)
        or (status == "running" and task["boot_id"] != target.boot_id)
    ):
        raise _conflict()
    cursor.execute(
        "SELECT * FROM messages WHERE id=%s AND task_id=%s AND session_id=%s AND role='assistant'",
        (target.batch_id, target.task_id, target.session_id),
    )
    row = cursor.fetchone()
    if not row:
        raise _conflict()
    calls = _extract_tool_calls(row)
    return task, calls


def _queued(cursor: TransactionCursor, target: BatchTarget) -> bool:
    cursor.execute(
        "SELECT id FROM inbox WHERE task_id=%s AND status='queued' FOR UPDATE",
        (target.task_id,),
    )
    return bool(cursor.fetchall())


def _change(
    cursor: TransactionCursor,
    target: BatchTarget,
    card_id: str,
    messages: tuple[StoredMessageRecord, ...] = (),
    remaining: tuple[ToolCallBlock, ...] = (),
    start_index: int = 0,
) -> ApprovalChange:
    cursor.execute(
        "UPDATE sessions SET updated_at=UTC_TIMESTAMP(6) WHERE id=%s",
        (target.session_id,),
    )
    cursor.execute("SELECT * FROM tasks WHERE id=%s", (target.task_id,))
    task = cursor.fetchone()
    cursor.execute("SELECT * FROM approvals WHERE id=%s", (card_id,))
    card = cursor.fetchone()
    assert task and card
    return ApprovalChange(
        _row_to_task_view(task),
        _row_to_approval_view(card),
        messages,
        remaining,
        start_index,
    )


def _commit_change(
    commit: Callable[[], None],
    rollback: Callable[[], None],
    change: ApprovalChange,
    nonce: str | None = None,
) -> None:
    """On lost commit acknowledgement, verify the exact transition from a fresh connection."""
    try:
        commit()
    except Exception:
        with suppress(Exception):
            rollback()
        with connect() as check, check.cursor() as cursor:
            cursor.execute(
                "SELECT status,arguments_json FROM approvals WHERE id=%s FOR UPDATE",
                (change.card.id,),
            )
            row = cursor.fetchone()
            if not row or row["status"] != change.card.status:
                raise
            private = _load_json(row["arguments_json"])
            if nonce and (
                not isinstance(private, dict) or private.get("claim_nonce") != nonce
            ):
                raise


def suspend_write(
    settings: DatabaseSettings, target: BatchTarget, policy: WritePolicy, index: int
) -> ApprovalChange | None:
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        task, calls = _lock_batch(
            cursor, target, policy, "running", allow_stop_requested=True
        )
        if task["stop_requested"]:
            return None
        if index < task["next_tool_index"] or index >= len(calls):
            raise _conflict()
        if _queued(cursor, target):
            return None
        call = calls[index]
        if policy.prepare_write_with_context is not None:
            proposal = policy.prepare_write_with_context(
                cursor,
                target.scope_id,
                call.name,
                dict(call.arguments),
                WriteContext(
                    session_id=target.session_id,
                    task_id=target.task_id,
                    batch_message_id=target.batch_id,
                ),
            )
        else:
            proposal = policy.prepare_write(
                cursor, target.scope_id, call.name, dict(call.arguments)
            )
        private = {
            "_kernel_write": 1,
            "index": index,
            "arguments": proposal["arguments"],
            "preconditions": proposal["preconditions"],
        }
        card_id = "approval_" + uuid4().hex
        cursor.execute(
            """INSERT INTO approvals (id,session_id,scope_id,task_id,tool_call_id,tool_name,title,summary,
            arguments_json,preview_json,status,boot_id,trigger_message_id,created_at)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'pending',%s,%s,UTC_TIMESTAMP(6))""",
            (
                card_id,
                target.session_id,
                target.scope_id,
                target.task_id,
                call.id,
                call.name,
                proposal["title"],
                proposal["summary"],
                _dump_json(private),
                _dump_json(proposal.get("preview")),
                target.boot_id,
                target.batch_id,
            ),
        )
        cursor.execute(
            """UPDATE tasks SET status='waiting_approval', next_tool_index=%s, updated_at=UTC_TIMESTAMP(6)
            WHERE id=%s AND status='running'""",
            (index, target.task_id),
        )
        change = _change(cursor, target, card_id)
        _commit_change(connection.commit, connection.rollback, change)
        return change


def _lock_card(
    cursor: TransactionCursor,
    target: BatchTarget,
    card_id: str,
    task: dict,
    calls: list[ToolCallBlock],
    status: str,
) -> dict:
    cursor.execute(
        """SELECT * FROM approvals WHERE id=%s AND session_id=%s AND scope_id=%s
        AND task_id=%s AND trigger_message_id=%s AND status=%s FOR UPDATE""",
        (
            card_id,
            target.session_id,
            target.scope_id,
            target.task_id,
            target.batch_id,
            status,
        ),
    )
    card = cursor.fetchone()
    index = task["next_tool_index"]
    if not card or card["boot_id"] != task["boot_id"] or not 0 <= index < len(calls):
        raise _conflict()
    private = _load_json(card["arguments_json"])
    if (
        not isinstance(private, dict)
        or private.get("index") != index
        or private.get("_kernel_write") != 1
        or calls[index].id != card["tool_call_id"]
        or calls[index].name != card["tool_name"]
    ):
        raise _conflict()
    return private


def claim_write(
    settings: DatabaseSettings,
    target: BatchTarget,
    policy: WritePolicy,
    card_id: str,
    request_id: str,
    decision: str,
    decision_options: Mapping[str, object] | None = None,
) -> ApprovalChange:
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        task, calls = _lock_batch(cursor, target, policy, "waiting_approval")
        private = _lock_card(cursor, target, card_id, task, calls, "pending")
        normalized_options: dict[str, object] = {}
        if policy.validate_decision_options is not None:
            normalized_options = policy.validate_decision_options(
                calls[task["next_tool_index"]].name,
                private["arguments"],
                private["preconditions"],
                decision,
                decision_options,
            )
        elif decision_options:
            raise KernelCommandError(
                422, "invalid_decision", "当前审批不支持附加选项。"
            )
        nonce = uuid4().hex
        private.update(request_id=request_id, decision=decision, claim_nonce=nonce)
        if normalized_options:
            private["decision_options"] = normalized_options
        cursor.execute(
            """UPDATE tasks SET status='running',boot_id=%s,updated_at=UTC_TIMESTAMP(6)
            WHERE id=%s AND status='waiting_approval'""",
            (target.boot_id, target.task_id),
        )
        if cursor.rowcount != 1:
            raise _conflict()
        cursor.execute(
            """UPDATE approvals SET status='executing',boot_id=%s,arguments_json=%s
            WHERE id=%s AND status='pending'""",
            (target.boot_id, _dump_json(private), card_id),
        )
        if cursor.rowcount != 1:
            raise _conflict()
        change = _change(cursor, target, card_id)
        _commit_change(connection.commit, connection.rollback, change, nonce)
        return change


def resolve_write(
    settings: DatabaseSettings,
    target: BatchTarget,
    policy: WritePolicy,
    card_id: str,
    sanitize: Callable[[Mapping[str, object] | None], dict[str, object]],
    *,
    failure: str | None = None,
) -> ApprovalChange:
    """Re-lock before failure cleanup: an ambiguous successful commit cannot be overwritten."""
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        task, calls = _lock_batch(
            cursor,
            target,
            None if failure else policy,
            "running",
            allow_stop_requested=True,
        )
        private = _lock_card(cursor, target, card_id, task, calls, "executing")
        index = task["next_tool_index"]
        call = calls[index]
        if private["decision"] == "reject":
            status = "rejected"
            result = ToolExecutionResult(
                "用户已拒绝本项。本轮不要再次提出此操作，跳过依赖它的事项。"
                "请按原请求、最新指示和当前事实继续处理未完成的独立事项，写入仍须逐项审批。",
                is_error=True,
            )
        elif failure:
            status = "failed"
            result = ToolExecutionResult(
                "写入失败，未生效，请重新核对当前事实。",
                details={"error_code": failure},
                is_error=True,
            )
        else:
            if policy.apply_approved_write_with_context is not None:
                raw_options = private.get("decision_options")
                result = policy.apply_approved_write_with_context(
                    cursor,
                    target.scope_id,
                    call.name,
                    private["arguments"],
                    private["preconditions"],
                    WriteContext(
                        session_id=target.session_id,
                        task_id=target.task_id,
                        batch_message_id=target.batch_id,
                        decision=str(private["decision"]),
                        decision_options=raw_options
                        if isinstance(raw_options, Mapping)
                        else None,
                    ),
                )
            else:
                result = policy.apply_approved_write(
                    cursor,
                    target.scope_id,
                    call.name,
                    private["arguments"],
                    private["preconditions"],
                )
            if result.is_error:
                if not result.commit_failure_receipt:
                    raise ValueError("write failed")
                status = "failed"
            else:
                status = "completed"
        resume = (
            status == "completed"
            and result.continue_batch
            and not _queued(cursor, target)
        )
        public = {**sanitize(result.details), "status": status}
        cursor.execute(
            """UPDATE approvals SET status=%s,result_json=%s,resolved_at=UTC_TIMESTAMP(6)
            WHERE id=%s AND status='executing' AND boot_id=%s""",
            (status, _dump_json(public), card_id, target.boot_id),
        )
        if cursor.rowcount != 1:
            raise _conflict()
        end = index + 1 if resume else len(calls)
        skipped_content = (
            "原计划已跳过，本调用未执行。跳过不代表用户拒绝，请重新判断。"
            if status == "rejected"
            else "原计划已跳过，请重新规划。"
        )
        messages = []
        for pos in range(index, end):
            item = calls[pos]
            receipt = (
                result
                if pos == index
                else ToolExecutionResult(skipped_content, is_error=True)
            )
            details = (
                public if pos == index else {"status": "skipped", "executed": False}
            )
            saved = _insert_tool_result(
                cursor,
                scope_id=target.scope_id,
                session_id=target.session_id,
                task_id=target.task_id,
                tool_call_id=item.id,
                tool_name=item.name,
                model_content=receipt.model_content,
                details={
                    **details,
                    "call_index": pos,
                    "completion_order": pos + 1,
                    "tool_call_id": item.id,
                    "tool_name": item.name,
                    "is_error": receipt.is_error,
                },
                structured=receipt.structured,
                is_error=receipt.is_error,
                call_index=pos,
                completion_order=pos + 1,
                batch_message_id=target.batch_id,
                duration_ms=0,
            )
            to_message_view(saved).model_dump(mode="json")
            messages.append(saved)
        cursor.execute(
            """UPDATE tasks SET next_tool_index=%s,active_batch_message_id=%s,updated_at=UTC_TIMESTAMP(6)
            WHERE id=%s""",
            (
                end if end < len(calls) else 0,
                target.batch_id if end < len(calls) else None,
                target.task_id,
            ),
        )
        if failure == "dispatch_failed":
            cursor.execute(
                """UPDATE tasks SET status='failed',active_task_slot=NULL,error_code='dispatch_failed'
                WHERE id=%s""",
                (target.task_id,),
            )
        change = _change(
            cursor, target, card_id, tuple(messages), tuple(calls[end:]), end
        )
        _commit_change(connection.commit, connection.rollback, change)
        return change


def fail_claim(
    settings: DatabaseSettings, target: BatchTarget, card_id: str, code: str
) -> ApprovalChange | None:
    """Last resort when even the failure receipt cannot be inserted."""
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        try:
            task, calls = _lock_batch(
                cursor, target, None, "running", allow_stop_requested=True
            )
            _lock_card(cursor, target, card_id, task, calls, "executing")
        except KernelCommandError:
            return None
        cursor.execute(
            """UPDATE approvals SET status='failed',resolved_at=UTC_TIMESTAMP(6),result_json=%s WHERE id=%s""",
            (_dump_json({"error_code": code}), card_id),
        )
        cursor.execute(
            """UPDATE tasks SET status='failed',active_task_slot=NULL,error_code=%s,
            active_batch_message_id=NULL,next_tool_index=0,updated_at=UTC_TIMESTAMP(6) WHERE id=%s""",
            (code, target.task_id),
        )
        change = _change(cursor, target, card_id)
        _commit_change(connection.commit, connection.rollback, change)
        return change


@dataclass(frozen=True)
class _RewindState:
    preview: RewindPreview
    active_task: TaskView | None
    target_task_id: str


def _rewind_conflict() -> KernelCommandError:
    return KernelCommandError(
        409, "rewind_preview_stale", "会话或工作区已变化，请重新预览并核对后回退。"
    )


def _rewind_state(
    cursor: TransactionCursor,
    scope_id: str,
    session_id: str,
    message_id: int,
    generation: int,
    policy: WritePolicy | None,
) -> _RewindState:
    # Use the same lock order as approved writes. Workspace state is read under
    # its business locks, including the schedule guard used by the manual page.
    if policy and policy.lock_scope:
        policy.lock_scope(cursor, scope_id)
    session = _lock_session_row(cursor, scope_id, session_id)
    if session["archived"] or int(str(session["history_generation"])) != generation:
        raise KernelCommandError(
            409, "stale_history_generation", "会话历史已变化，请同步。"
        )
    cursor.execute(
        "SELECT * FROM messages WHERE session_id=%s AND id=%s FOR UPDATE",
        (session_id, message_id),
    )
    target = cursor.fetchone()
    if (
        not target
        or target["role"] != "user"
        or target["kind"] not in ("prompt", "steer", "revise")
        or not target["task_id"]
    ):
        raise KernelCommandError(
            409, "rewind_target_invalid", "该消息不能作为回退起点。"
        )
    cursor.execute(
        "SELECT id FROM messages WHERE session_id=%s ORDER BY id DESC LIMIT 1 FOR UPDATE",
        (session_id,),
    )
    last = cursor.fetchone()
    cursor.execute(
        "SELECT * FROM approvals WHERE session_id=%s AND status='executing' FOR UPDATE",
        (session_id,),
    )
    if cursor.fetchone():
        raise KernelCommandError(
            409, "approval_executing", "审批正在执行，请等待执行完成。"
        )
    cursor.execute(
        """SELECT a.* FROM approvals a JOIN messages m ON m.id=a.trigger_message_id
        AND m.session_id=a.session_id WHERE a.session_id=%s AND m.id >= %s
        ORDER BY a.created_at,a.id FOR UPDATE""",
        (session_id, message_id),
    )
    cards = [_row_to_approval_view(row) for row in cursor.fetchall()]
    effects: list[RewindEffect] = []
    if policy and policy.describe_rewind_effects:
        for card in cards:
            if card.status == "completed":
                effects.extend(policy.describe_rewind_effects(card))
    scope_state = (
        policy.rewind_scope_state(cursor, scope_id)
        if policy and policy.rewind_scope_state
        else None
    )
    # The token binds the exact target, tail, approval results and current
    # workspace state. It is recomputed inside the deletion transaction.
    material = {
        "session": session_id,
        "generation": generation,
        "target": message_id,
        "last": last["id"] if last else None,
        "cards": [card.model_dump(mode="json") for card in cards],
        "scope": scope_state,
    }
    token = sha256(
        json.dumps(material, ensure_ascii=False, sort_keys=True, default=str).encode()
    ).hexdigest()
    record = _row_to_stored_message(target)
    text = "\n".join(
        str(block["text"]) for block in record.content if block.get("type") == "text"
    )
    cursor.execute(
        "SELECT * FROM tasks WHERE session_id=%s AND active_task_slot=1 FOR UPDATE",
        (session_id,),
    )
    active = cursor.fetchone()
    return _RewindState(
        RewindPreview(
            message_id=message_id,
            history_generation=generation,
            text=text,
            has_attachments=bool((record.meta or {}).get("attachments")),
            effects=effects,
            preview_token=token,
        ),
        _row_to_task_view(active) if active else None,
        str(target["task_id"]),
    )


def preview_rewind(
    settings: DatabaseSettings,
    scope_id: str,
    session_id: str,
    message_id: int,
    generation: int,
    policy: WritePolicy | None,
) -> RewindPreview:
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        try:
            return _rewind_state(
                cursor, scope_id, session_id, message_id, generation, policy
            ).preview
        finally:
            connection.rollback()


def apply_rewind(
    settings: DatabaseSettings,
    scope_id: str,
    session_id: str,
    command: RewindCommand,
    policy: WritePolicy | None,
) -> RewindReceipt | TaskView:
    """Return a running task to stop, or atomically trim the verified history."""
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        try:
            if policy and policy.lock_scope:
                policy.lock_scope(cursor, scope_id)
            session = _lock_session_row(cursor, scope_id, session_id)
            receipt = _load_json(session.get("rewind_receipt_json"))
            if (
                isinstance(receipt, Mapping)
                and receipt.get("request_id") == command.client_request_id
            ):
                if (
                    receipt.get("message_id") != command.message_id
                    or receipt.get("generation") != command.history_generation
                    or receipt.get("token") != command.preview_token
                    or receipt.get("next_generation") != session["history_generation"]
                ):
                    raise _rewind_conflict()
                connection.commit()
                return RewindReceipt(
                    message_id=command.message_id,
                    history_generation=int(str(session["history_generation"])),
                    deduplicated=True,
                )
            state = _rewind_state(
                cursor,
                scope_id,
                session_id,
                command.message_id,
                command.history_generation,
                policy,
            )
            if state.preview.preview_token != command.preview_token:
                raise _rewind_conflict()
            if state.active_task and state.active_task.status == "running":
                connection.rollback()
                return state.active_task

            cursor.execute(
                "SELECT DISTINCT task_id FROM messages WHERE session_id=%s AND id >= %s",
                (session_id, command.message_id),
            )
            affected = [
                str(row["task_id"]) for row in cursor.fetchall() if row["task_id"]
            ]
            for task_id in affected:
                # Approval records are an independent audit trail.
                cursor.execute(
                    """UPDATE approvals SET status='cancelled',result_json=%s,
                    resolved_at=UTC_TIMESTAMP(6)
                    WHERE session_id=%s AND task_id=%s AND status='pending'""",
                    (
                        _dump_json({"status": "cancelled", "reason": "rewound"}),
                        session_id,
                        task_id,
                    ),
                )
                cursor.execute(
                    "DELETE FROM inbox WHERE session_id=%s AND task_id=%s AND "
                    "(consumed_message_id >= %s OR consumed_message_id IS NULL)",
                    (session_id, task_id, command.message_id),
                )
                if task_id == state.target_task_id:
                    cursor.execute(
                        "SELECT id FROM messages WHERE session_id=%s AND task_id=%s AND id < %s LIMIT 1",
                        (session_id, task_id, command.message_id),
                    )
                    if cursor.fetchone():
                        # A steering/revision anchor retains the earlier task shell.
                        cursor.execute(
                            """UPDATE tasks SET status='stopped',active_task_slot=NULL,
                            stop_requested=1,active_batch_message_id=NULL,next_tool_index=0,
                            error_code='rewound',error_message='会话已回退，任务前段保留。',
                            updated_at=UTC_TIMESTAMP(6) WHERE id=%s""",
                            (task_id,),
                        )
                        continue
                cursor.execute(
                    "DELETE FROM tasks WHERE session_id=%s AND id=%s",
                    (session_id, task_id),
                )
            cursor.execute(
                "DELETE FROM messages WHERE session_id=%s AND id >= %s",
                (session_id, command.message_id),
            )
            cursor.execute(
                "DELETE FROM compactions WHERE session_id=%s AND first_kept_message_id >= %s",
                (session_id, command.message_id),
            )
            next_generation = command.history_generation + 1
            saved_receipt = {
                "request_id": command.client_request_id,
                "message_id": command.message_id,
                "generation": command.history_generation,
                "token": command.preview_token,
                "next_generation": next_generation,
            }
            cursor.execute(
                """UPDATE sessions SET history_generation=%s,rewind_receipt_json=%s,
                updated_at=UTC_TIMESTAMP(6) WHERE id=%s""",
                (next_generation, _dump_json(saved_receipt), session_id),
            )
            connection.commit()
            return RewindReceipt(
                message_id=command.message_id,
                history_generation=next_generation,
                deduplicated=False,
            )
        except Exception:
            connection.rollback()
            raise
