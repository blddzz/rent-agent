from datetime import UTC, datetime
from typing import Annotated, Literal, Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, StringConstraints, model_validator

from app.db import connect
from app.rental.workspaces import WorkspaceError, require_workspace

MemoryCategory = Literal["dealbreaker", "preference", "decision", "fact"]
MemorySource = Literal["user", "agent"]
MemoryContent = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)
]
MAX_MEMORIES = 30


class WorkspaceMemoryCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: MemoryContent
    category: MemoryCategory = "decision"
    pinned: bool = False


class WorkspaceMemoryUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: MemoryContent | None = None
    category: MemoryCategory | None = None
    pinned: bool | None = None

    @model_validator(mode="after")
    def require_change(self) -> Self:
        values = self.model_dump(exclude_unset=True)
        if not values or None in values.values():
            raise ValueError("请提供至少一个要修改的字段，字段不能为 null。")
        return self


class WorkspaceMemory(WorkspaceMemoryCreate):
    id: str
    workspace_id: str
    source_kind: MemorySource
    created_at: datetime
    updated_at: datetime


def initialize_memories(cursor) -> None:
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS workspace_memories (
            id VARCHAR(32) PRIMARY KEY,
            workspace_id VARCHAR(32) NOT NULL,
            category VARCHAR(32) NOT NULL DEFAULT 'decision',
            content VARCHAR(300) NOT NULL,
            source_kind VARCHAR(32) NOT NULL DEFAULT 'user',
            pinned TINYINT(1) NOT NULL DEFAULT 0,
            created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
            updated_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
            INDEX workspace_memories_order (workspace_id, pinned, updated_at, id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)


def _memory_not_found() -> WorkspaceError:
    return WorkspaceError("memory_not_found", "找不到该工作区记忆。", 404)


def _read_memories(cursor, workspace_id: str) -> list[WorkspaceMemory]:
    cursor.execute(
        """
        SELECT * FROM workspace_memories WHERE workspace_id = %s
        ORDER BY pinned DESC, updated_at DESC, id DESC
        """,
        (workspace_id,),
    )
    return [
        WorkspaceMemory.model_validate(
            row
            | {
                "created_at": row["created_at"].replace(tzinfo=UTC),
                "updated_at": row["updated_at"].replace(tzinfo=UTC),
            }
        )
        for row in cursor.fetchall()
    ]


def list_memories(workspace_id: str) -> list[WorkspaceMemory]:
    with connect() as connection, connection.cursor() as cursor:
        require_workspace(cursor, workspace_id)
        return _read_memories(cursor, workspace_id)


def _update_memory(cursor, memory: WorkspaceMemory, values: dict) -> WorkspaceMemory:
    now = datetime.now(UTC)
    fields = ", ".join(f"{field} = %({field})s" for field in values)
    cursor.execute(
        f"UPDATE workspace_memories SET {fields}, updated_at = %(updated_at)s WHERE id = %(id)s",
        values | {"id": memory.id, "updated_at": now.replace(tzinfo=None)},
    )
    return memory.model_copy(update=values | {"updated_at": now})


def _create_memory(cursor, workspace_id, data, source_kind) -> WorkspaceMemory:
    # A workspace lock serializes the cap check and exact content comparison on both backends.
    require_workspace(cursor, workspace_id, lock="update")
    memories = _read_memories(cursor, workspace_id)
    values = data.model_dump() | {"source_kind": source_kind}
    duplicate = next((row for row in memories if row.content == data.content), None)
    if duplicate is not None:
        if (
            source_kind == "agent"
            and duplicate.category == data.category
            and duplicate.pinned == data.pinned
        ):
            return duplicate
        return _update_memory(cursor, duplicate, values)
    if len(memories) >= MAX_MEMORIES:
        raise WorkspaceError(
            "memory_limit_reached", "每个工作区最多保留 30 条记忆。", 409
        )

    now = datetime.now(UTC)
    memory = WorkspaceMemory(
        **values,
        id=uuid4().hex,
        workspace_id=workspace_id,
        created_at=now,
        updated_at=now,
    )
    cursor.execute(
        """
        INSERT INTO workspace_memories
            (id, workspace_id, category, content, source_kind, pinned, created_at, updated_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            memory.id,
            workspace_id,
            memory.category,
            memory.content,
            source_kind,
            memory.pinned,
            now.replace(tzinfo=None),
            now.replace(tzinfo=None),
        ),
    )
    return memory


def create_memory(
    workspace_id: str,
    data: WorkspaceMemoryCreate,
    *,
    source_kind: MemorySource = "user",
    transaction=None,
) -> WorkspaceMemory:
    if transaction is not None:
        return _create_memory(transaction, workspace_id, data, source_kind)
    with connect() as connection, connection.cursor() as cursor:
        memory = _create_memory(cursor, workspace_id, data, source_kind)
        connection.commit()
        return memory


def update_memory(
    workspace_id: str, memory_id: str, data: WorkspaceMemoryUpdate
) -> WorkspaceMemory:
    with connect() as connection, connection.cursor() as cursor:
        require_workspace(cursor, workspace_id, lock="update")
        memories = _read_memories(cursor, workspace_id)
        memory = next((row for row in memories if row.id == memory_id), None)
        if memory is None:
            raise _memory_not_found()
        if any(row.id != memory_id and row.content == data.content for row in memories):
            raise WorkspaceError(
                "memory_content_conflict", "已存在内容相同的记忆。", 409
            )
        updated = _update_memory(cursor, memory, data.model_dump(exclude_unset=True))
        connection.commit()
        return updated


def delete_memory(workspace_id: str, memory_id: str) -> None:
    with connect() as connection, connection.cursor() as cursor:
        require_workspace(cursor, workspace_id, lock="update")
        cursor.execute(
            """
            DELETE FROM workspace_memories
            WHERE workspace_id = %s AND CAST(id AS BINARY) = CAST(%s AS BINARY)
            """,
            (workspace_id, memory_id),
        )
        if not cursor.rowcount:
            raise _memory_not_found()
        connection.commit()


def restore_memory(cursor, owner: str, memory_id: str, before: dict | None) -> None:
    if before is None:
        cursor.execute(
            "DELETE FROM workspace_memories WHERE workspace_id=%s AND id=%s",
            (owner, memory_id),
        )
        return
    memory = WorkspaceMemory.model_validate(before)
    cursor.execute(
        """UPDATE workspace_memories SET category=%s, pinned=%s,source_kind=%s,updated_at=%s
            WHERE workspace_id=%s AND id=%s""",
        (
            memory.category,
            memory.pinned,
            memory.source_kind,
            memory.updated_at.replace(tzinfo=None),
            owner,
            memory_id,
        ),
    )
