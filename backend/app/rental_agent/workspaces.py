"""V2 application-level workspace coordination."""

from collections.abc import Callable, Sequence
from pathlib import Path

from app.agent_core.models import SessionSummary
from app.agent_core.storage import (
    create_session_in_transaction,
    delete_scope_records,
    load_scope_session_stats,
)
from app.db import TransactionCursor, connect
from app.rental import workspaces
from app.rental_agent.vectors import V2WorkspaceDocumentIndexPort


def create_workspace_session(workspace_id: str, title: str = "") -> SessionSummary:
    """Lock and verify the workspace before inserting its session in one transaction."""
    with connect() as connection, connection.cursor() as cursor:
        try:
            workspaces.require_workspace(cursor, workspace_id, lock="update")
            session = create_session_in_transaction(cursor, workspace_id, title)
            connection.commit()
            return session
        except Exception:
            connection.rollback()
            raise


def load_workspace_session_stats(
    cursor: TransactionCursor, workspace_ids: Sequence[str]
) -> dict[str, tuple[int, int]]:
    return load_scope_session_stats(cursor, workspace_ids)


def delete_workspace_session_records(
    cursor: TransactionCursor, workspace_id: str
) -> None:
    delete_scope_records(cursor, workspace_id)


def list_workspaces(
    *, session_stats: workspaces.SessionStatsLoader | None = None
) -> list[workspaces.Workspace]:
    return workspaces.list_workspaces(
        session_stats=(
            load_workspace_session_stats if session_stats is None else session_stats
        )
    )


def create_workspace(
    data: workspaces.WorkspaceCreate,
    *,
    session_stats: workspaces.SessionStatsLoader | None = None,
) -> workspaces.Workspace:
    return workspaces.create_workspace(
        data,
        session_stats=(
            load_workspace_session_stats if session_stats is None else session_stats
        ),
    )


def update_workspace(
    workspace_id: str,
    data: workspaces.WorkspaceUpdate,
    *,
    session_stats: workspaces.SessionStatsLoader | None = None,
) -> workspaces.Workspace:
    return workspaces.update_workspace(
        workspace_id,
        data,
        session_stats=(
            load_workspace_session_stats if session_stats is None else session_stats
        ),
    )


def delete_workspace(
    workspace_id: str,
    *,
    chroma_path: Path | None = None,
    before_workspace_delete: workspaces.BeforeDeleteHook | None = None,
    on_workspace_deleted: Callable[[str], None] | None = None,
) -> None:
    if on_workspace_deleted is not None:
        cleanup = on_workspace_deleted
    else:
        index_port = V2WorkspaceDocumentIndexPort(chroma_path)
        cleanup = index_port.drop_workspace_index

    def before_delete(cursor: TransactionCursor, target_workspace_id: str) -> None:
        delete_workspace_session_records(cursor, target_workspace_id)
        if before_workspace_delete is not None:
            before_workspace_delete(cursor, target_workspace_id)

    workspaces.delete_workspace(
        workspace_id,
        before_workspace_delete=before_delete,
        on_workspace_deleted=cleanup,
    )
