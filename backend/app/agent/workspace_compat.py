"""V1 session, undo, and migration hooks wired at the V1 app/init boundary."""

from collections.abc import Sequence

from app.db import TransactionCursor
from app.rental.workspaces import apply_column_and_index_migrations

V1_WORKSPACE_MIGRATION = "workspaces_and_session_history"


def upgrade_v1_workspace_schema(cursor: TransactionCursor) -> None:
    workspace_column = "VARCHAR(32) NOT NULL DEFAULT 'default'"
    apply_column_and_index_migrations(
        cursor,
        (
            (
                "listings",
                {"workspace_id": workspace_column},
                "listings_workspace",
                "workspace_id, source_kind, snapshot_date, id",
            ),
            (
                "agent_sessions",
                {
                    "workspace_id": workspace_column,
                    "title": "VARCHAR(120) NOT NULL DEFAULT '新对话'",
                    "updated_at": "DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6)",
                    "archived": "TINYINT(1) NOT NULL DEFAULT 0",
                },
                "agent_workspace_sessions",
                "workspace_id, archived, updated_at, id",
            ),
        ),
    )


def load_v1_session_stats(
    cursor: TransactionCursor, workspace_ids: Sequence[str]
) -> dict[str, tuple[int, int]]:
    if not workspace_ids:
        return {}
    placeholders = ", ".join(["%s"] * len(workspace_ids))
    cursor.execute(
        f"""
        SELECT s.workspace_id,
            COUNT(*) AS session_count,
            SUM(CASE WHEN s.pending_json IS NOT NULL OR EXISTS (
                SELECT 1 FROM agent_pending_actions a
                WHERE a.session_id = s.id
                    AND a.workspace_id = s.workspace_id
                    AND a.status = 'pending'
            ) THEN 1 ELSE 0 END) AS pending_count
        FROM agent_sessions s
        WHERE s.workspace_id IN ({placeholders}) AND s.archived = 0
        GROUP BY s.workspace_id
        """,
        tuple(workspace_ids),
    )
    return {
        row["workspace_id"]: (
            int(row["session_count"] or 0),
            int(row["pending_count"] or 0),
        )
        for row in cursor.fetchall()
    }


def protect_v1_preferences_changes(
    cursor: TransactionCursor, workspace_id: str
) -> None:
    cursor.execute(
        """UPDATE workspace_changes SET protected=1
           WHERE workspace_id=%s AND record_id='preferences' AND undone=0""",
        (workspace_id,),
    )


def delete_v1_workspace_agent_rows(
    cursor: TransactionCursor, workspace_id: str
) -> None:
    cursor.execute(
        "SELECT id FROM agent_sessions WHERE workspace_id = %s FOR UPDATE",
        (workspace_id,),
    )
    cursor.fetchall()
    for statement in (
        """DELETE q FROM agent_turn_requests q
           JOIN agent_sessions s ON q.session_id = s.id WHERE s.workspace_id = %s""",
        """DELETE r FROM agent_turn_snapshots r
           JOIN agent_sessions s ON r.session_id = s.id WHERE s.workspace_id = %s""",
        """DELETE r FROM agent_tool_runs r
           JOIN agent_turns t ON r.turn_id = t.id
           JOIN agent_sessions s ON t.session_id = s.id WHERE s.workspace_id = %s""",
        """DELETE t FROM agent_turns t
           JOIN agent_sessions s ON t.session_id = s.id WHERE s.workspace_id = %s""",
        "DELETE FROM agent_rewind_receipts WHERE workspace_id = %s",
        "DELETE FROM workspace_changes WHERE workspace_id = %s",
        "DELETE FROM agent_pending_actions WHERE workspace_id = %s",
        "DELETE FROM agent_sessions WHERE workspace_id = %s",
    ):
        cursor.execute(statement, (workspace_id,))
