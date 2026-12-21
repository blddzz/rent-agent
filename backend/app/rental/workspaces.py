import logging
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Annotated, Literal, Self
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from app.db import TransactionCursor, connect

logger = logging.getLogger(__name__)
DEFAULT_WORKSPACE = "default"
WORKSPACE_ID_PATTERN = r"^[A-Za-z0-9_-]{1,32}$"
_workspace_cleanup: Callable[[str], None] | None = None

SessionStatsLoader = Callable[
    [TransactionCursor, Sequence[str]], Mapping[str, tuple[int, int]]
]
ManualUpdateHook = Callable[[TransactionCursor, str], None]
BeforeDeleteHook = Callable[[TransactionCursor, str], None]

WorkspaceName = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)
]
City = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)
]
Destination = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
]
Preferences = Annotated[str, Field(max_length=2000)]
MonthlyRent = Annotated[int, Field(strict=True, gt=0, le=4_294_967_295)]
LeaseMonths = Annotated[int, Field(strict=True, gt=0, le=65_535)]


class Workspace(BaseModel):
    id: str
    name: str
    city: str | None = None
    max_monthly_rent_cny: int | None = None
    lease_months: int | None = None
    destination_address: str | None = None
    preferences_text: str = ""
    created_at: datetime
    updated_at: datetime
    session_count: int = 0
    listing_count: int = 0
    pending_count: int = 0


class WorkspaceUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: WorkspaceName | None = None
    city: City | None = None
    max_monthly_rent_cny: MonthlyRent | None = None
    lease_months: LeaseMonths | None = None
    destination_address: Destination | None = None
    preferences_text: Preferences | None = None

    @field_validator("name", "preferences_text")
    @classmethod
    def reject_explicit_null(cls, value: str | None) -> str:
        if value is None:
            raise ValueError("该字段不能为 null")
        return value

    @model_validator(mode="after")
    def require_change(self) -> Self:
        if not self.model_fields_set:
            raise ValueError("至少提交一个要更新的字段")
        return self


class WorkspaceCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: WorkspaceName
    city: City | None = None
    max_monthly_rent_cny: MonthlyRent | None = None
    lease_months: LeaseMonths | None = None
    destination_address: Destination | None = None
    preferences_text: Preferences = ""


class WorkspaceError(Exception):
    def __init__(self, code: str, message: str, status: int):
        super().__init__(message)
        self.code = code
        self.status = status


def workspace_not_found() -> WorkspaceError:
    return WorkspaceError("workspace_not_found", "找不到该工作区。", 404)


def initialize_workspaces(cursor: TransactionCursor) -> None:
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS workspaces (
            id VARCHAR(32) PRIMARY KEY,
            name VARCHAR(80) NOT NULL,
            city VARCHAR(40) NULL,
            max_monthly_rent_cny INT UNSIGNED NULL,
            lease_months SMALLINT UNSIGNED NULL,
            destination_address VARCHAR(200) NULL,
            preferences_text TEXT NOT NULL,
            created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
            updated_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)


def seed_default_workspace(cursor: TransactionCursor) -> None:
    cursor.execute("""
        INSERT INTO workspaces
            (id, name, city, max_monthly_rent_cny, lease_months, preferences_text)
        VALUES ('default', '默认找房工作区', NULL, NULL, NULL, '')
        ON DUPLICATE KEY UPDATE id = id
    """)


def apply_column_and_index_migrations(
    cursor: TransactionCursor,
    definitions: Sequence[tuple[str, Mapping[str, str], str, str]],
) -> None:
    for table, columns, index, index_columns in definitions:
        cursor.execute(f"SHOW COLUMNS FROM {table}")
        existing_columns = {row["Field"] for row in cursor.fetchall()}
        cursor.execute(f"SHOW INDEX FROM {table} WHERE Key_name = %s", (index,))
        clauses = [
            f"ADD COLUMN {name} {definition}"
            for name, definition in columns.items()
            if name not in existing_columns
        ]
        if not cursor.fetchall():
            clauses.append(f"ADD INDEX {index} ({index_columns})")
        if clauses:
            cursor.execute(f"ALTER TABLE {table} " + ", ".join(clauses))


def upgrade_listings_workspace_schema(cursor: TransactionCursor) -> None:
    apply_column_and_index_migrations(
        cursor,
        (
            (
                "listings",
                {"workspace_id": "VARCHAR(32) NOT NULL DEFAULT 'default'"},
                "listings_workspace",
                "workspace_id, source_kind, snapshot_date, id",
            ),
        ),
    )


WORKSPACES_SQL = """
    SELECT w.*,
        0 AS session_count,
        (SELECT COUNT(*) FROM listings l WHERE l.workspace_id = w.id) AS listing_count,
        0 AS pending_count
    FROM workspaces w
"""


def _apply_session_stats(
    cursor: TransactionCursor,
    rows: list[dict],
    session_stats: SessionStatsLoader | None,
) -> list[Workspace]:
    if not rows:
        return []
    if session_stats is None:
        return [row_to_workspace(row) for row in rows]
    stats = session_stats(cursor, [row["id"] for row in rows])
    result = []
    for row in rows:
        session_count, pending_count = stats.get(row["id"], (0, 0))
        result.append(
            row_to_workspace(
                row | {"session_count": session_count, "pending_count": pending_count}
            )
        )
    return result


def row_to_workspace(row: dict) -> Workspace:
    return Workspace.model_validate(
        row
        | {
            "created_at": row["created_at"].replace(tzinfo=UTC),
            "updated_at": row["updated_at"].replace(tzinfo=UTC),
        }
    )


def list_workspaces(
    *, session_stats: SessionStatsLoader | None = None
) -> list[Workspace]:
    with connect() as connection, connection.cursor() as cursor:
        cursor.execute(WORKSPACES_SQL + " ORDER BY w.updated_at DESC, w.id ASC")
        return _apply_session_stats(cursor, list(cursor.fetchall()), session_stats)


def require_workspace(
    cursor: TransactionCursor,
    workspace_id: str,
    *,
    lock: Literal["share", "update"] | None = None,
) -> dict:
    cursor.execute(
        "SELECT * FROM workspaces WHERE id = %s"
        + (f" FOR {lock.upper()}" if lock else ""),
        (workspace_id,),
    )
    row = cursor.fetchone()
    if row is None or row["id"] != workspace_id:
        raise workspace_not_found()
    return row


def read_workspace(
    cursor: TransactionCursor,
    workspace_id: str,
    *,
    session_stats: SessionStatsLoader | None = None,
) -> Workspace:
    cursor.execute(WORKSPACES_SQL + " WHERE w.id = %s", (workspace_id,))
    row = cursor.fetchone()
    if row is None:
        raise workspace_not_found()
    return _apply_session_stats(cursor, [row], session_stats)[0]


def create_workspace(
    data: WorkspaceCreate,
    *,
    session_stats: SessionStatsLoader | None = None,
) -> Workspace:
    workspace_id = uuid4().hex
    with connect() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO workspaces (id, name, city, max_monthly_rent_cny, lease_months,
                destination_address, preferences_text, created_at, updated_at)
            VALUES (%(id)s, %(name)s, %(city)s, %(max_monthly_rent_cny)s, %(lease_months)s,
                %(destination_address)s, %(preferences_text)s, UTC_TIMESTAMP(6), UTC_TIMESTAMP(6))
            """,
            data.model_dump() | {"id": workspace_id},
        )
        workspace = read_workspace(cursor, workspace_id, session_stats=session_stats)
        connection.commit()
    return workspace


def update_workspace(
    workspace_id: str,
    data: WorkspaceUpdate,
    *,
    transaction: TransactionCursor | None = None,
    session_stats: SessionStatsLoader | None = None,
    on_manual_update: ManualUpdateHook | None = None,
) -> Workspace:
    values = data.model_dump(exclude_unset=True)
    if transaction is not None:
        return _update_workspace(
            transaction, workspace_id, values, session_stats=session_stats
        )
    with connect() as connection, connection.cursor() as cursor:
        workspace = _update_workspace(
            cursor,
            workspace_id,
            values,
            manual=True,
            session_stats=session_stats,
            on_manual_update=on_manual_update,
        )
        connection.commit()
    return workspace


def workspace_update_values(current: dict, values: dict) -> dict:
    """Include the implicit destination reset in both previews and writes."""
    if (
        "city" in values
        and "destination_address" not in values
        and (old_city := current["city"])
        and (values["city"] or "").removesuffix("市") != old_city.removesuffix("市")
    ):
        return values | {"destination_address": None}
    return values.copy()


def _update_workspace(
    cursor: TransactionCursor,
    workspace_id: str,
    values: dict,
    *,
    manual: bool = False,
    session_stats: SessionStatsLoader | None = None,
    on_manual_update: ManualUpdateHook | None = None,
) -> Workspace:
    current = require_workspace(cursor, workspace_id, lock="update")
    if (
        manual
        and on_manual_update is not None
        and any(
            key != "name" and current[key] != value for key, value in values.items()
        )
    ):
        on_manual_update(cursor, workspace_id)
    values = workspace_update_values(current, values)
    fields = ", ".join(f"{field} = %({field})s" for field in values)
    cursor.execute(
        f"UPDATE workspaces SET {fields}, updated_at = UTC_TIMESTAMP(6) WHERE id = %(id)s",
        values | {"id": workspace_id},
    )
    return read_workspace(cursor, workspace_id, session_stats=session_stats)


def register_workspace_cleanup(
    cleanup: Callable[[str], None], *, replace: bool = True
) -> None:
    global _workspace_cleanup
    if replace or _workspace_cleanup is None:
        _workspace_cleanup = cleanup


def delete_workspace(
    workspace_id: str,
    *,
    before_workspace_delete: BeforeDeleteHook | None = None,
    on_workspace_deleted: Callable[[str], None] | None = None,
) -> None:
    with connect() as connection, connection.cursor() as cursor:
        try:
            # Lock the registry in a consistent order so two deletes cannot remove the last workspace.
            cursor.execute("SELECT id FROM workspaces ORDER BY id FOR UPDATE")
            ids = [row["id"] for row in cursor.fetchall()]
            if workspace_id not in ids:
                raise workspace_not_found()
            if len(ids) == 1:
                raise WorkspaceError(
                    "last_workspace_protected", "至少保留一个工作区。", 409
                )

            # Serialize with standalone viewing writes. Agent writes use the same workspace-first order.
            cursor.execute(
                "SELECT id FROM viewing_schedule_guard WHERE id = 1 FOR UPDATE"
            )
            if before_workspace_delete is not None:
                before_workspace_delete(cursor, workspace_id)
            for statement in (
                """DELETE d FROM viewing_drafts d
                   JOIN listings l ON d.listing_id = l.id WHERE l.workspace_id = %s""",
                """DELETE a FROM viewing_appointments a
                   JOIN listings l ON a.listing_id = l.id WHERE l.workspace_id = %s""",
                """DELETE a FROM viewing_listing_availability a
                   JOIN listings l ON a.listing_id = l.id WHERE l.workspace_id = %s""",
                "DELETE FROM listings WHERE workspace_id = %s",
                "DELETE FROM workspace_document_chunks WHERE workspace_id = %s",
                "DELETE FROM workspace_documents WHERE workspace_id = %s",
                "DELETE FROM workspace_skills WHERE workspace_id = %s",
                "DELETE FROM workspace_memories WHERE workspace_id = %s",
                "DELETE FROM workspaces WHERE id = %s",
            ):
                cursor.execute(statement, (workspace_id,))
            connection.commit()
        except Exception:
            connection.rollback()
            raise
    cleanup = (
        _workspace_cleanup if on_workspace_deleted is None else on_workspace_deleted
    )
    if cleanup is not None:
        try:
            cleanup(workspace_id)
        except Exception as error:
            logger.warning("Workspace cleanup deferred (%s)", type(error).__name__)
