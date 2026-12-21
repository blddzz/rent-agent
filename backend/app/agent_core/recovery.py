"""Pure generic kernel crash recovery and approval reconciliation (#70).

This module deliberately avoids importing app.db so app.agent_core preserves its
layering boundary; host adapters open the database connection and pass it in.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

PROCESS_INTERRUPTED_CODE = "process_interrupted"
INTERRUPTED_TASK_MESSAGE = "服务重启导致任务中断，请核对工作区当前记录后再继续。"
INTERRUPTED_EXEC_APPROVAL_MESSAGE = (
    "服务重启导致写入执行中断，结果未确认；系统不会自动重放，请先核对工作区当前记录。"
)
INTERRUPTED_CALL_MESSAGE = (
    "服务重启导致该调用中断，未确认是否完成；系统不会自动重放，请核对工作区当前记录。"
)
CANCELLED_ORPHAN_APPROVAL_MESSAGE = "关联任务已中断或结束，未执行该待审批操作。"

REQUIRED_RECOVERY_TABLES: frozenset[str] = frozenset(
    {"sessions", "tasks", "messages", "approvals", "inbox"}
)


class RecoveryCursor(Protocol):
    @property
    def rowcount(self) -> int: ...

    def execute(self, sql: str, params: Sequence[object] | None = None) -> object: ...

    def fetchone(self) -> dict[str, Any] | None: ...

    def fetchall(self) -> Sequence[dict[str, Any]]: ...


class RecoveryConnection(Protocol):
    def commit(self) -> None: ...

    def rollback(self) -> None: ...


@dataclass(frozen=True)
class RecoveryReport:
    boot_id: str
    interrupted_task_ids: tuple[str, ...] = ()
    interrupted_approval_ids: tuple[str, ...] = ()
    cancelled_approval_ids: tuple[str, ...] = ()
    preserved_waiting_task_ids: tuple[str, ...] = ()
    preserved_approval_ids: tuple[str, ...] = ()
    cancelled_inbox_ids: tuple[int, ...] = ()
    backfilled_tool_results: int = 0

    @property
    def changed(self) -> bool:
        return bool(
            self.interrupted_task_ids
            or self.interrupted_approval_ids
            or self.cancelled_approval_ids
            or self.cancelled_inbox_ids
            or self.backfilled_tool_results
        )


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


def _parse_optional_int(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    try:
        return int(str(value))
    except ValueError:
        return None


def _extract_tool_calls(raw_content: object) -> list[tuple[int, str, str]]:
    parsed = _load_json(raw_content)
    if not isinstance(parsed, list):
        return []
    calls: list[tuple[int, str, str]] = []
    for item in parsed:
        if isinstance(item, Mapping) and item.get("type") == "tool_call":
            call_id = str(item.get("id", ""))
            call_name = str(item.get("name", ""))
            calls.append((len(calls), call_id, call_name))
    return calls


def _row_has_tool_call_blocks(raw_content: object) -> bool:
    parsed = _load_json(raw_content)
    return isinstance(parsed, list) and any(
        isinstance(item, Mapping) and item.get("type") == "tool_call" for item in parsed
    )


def _load_batch_calls(
    cursor: RecoveryCursor,
    *,
    session_id: str,
    task_id: str,
    batch_message_id: int | None,
) -> list[tuple[int, str, str]] | None:
    if batch_message_id is None:
        return None
    cursor.execute(
        """
        SELECT content_json
        FROM messages
        WHERE id = %s AND session_id = %s AND task_id = %s AND role = 'assistant'
        """,
        (batch_message_id, session_id, task_id),
    )
    row = cursor.fetchone()
    if row is None:
        return None
    return _extract_tool_calls(row.get("content_json"))


def _load_existing_batch_results(
    cursor: RecoveryCursor,
    *,
    session_id: str,
    task_id: str,
    batch_message_id: int,
    expected_call_ids: Collection[str],
) -> tuple[set[str], int]:
    """Return (covered_tool_call_ids, max_completion_order) for a batch."""
    cursor.execute(
        """
        SELECT id, role, content_json, meta_json
        FROM messages
        WHERE session_id = %s AND task_id = %s AND id > %s
          AND role IN ('tool_result', 'assistant')
        ORDER BY id ASC
        """,
        (session_id, task_id, batch_message_id),
    )
    covered: set[str] = set()
    max_order = 0
    seen_next_batch = False
    for row in cursor.fetchall():
        role = str(row.get("role", ""))
        if role == "assistant":
            if _row_has_tool_call_blocks(row.get("content_json")):
                seen_next_batch = True
            continue
        meta = _load_json(row.get("meta_json"))
        matches_batch = False
        if isinstance(meta, Mapping) and meta.get("batch_message_id") is not None:
            matches_batch = (
                _parse_optional_int(meta["batch_message_id"]) == batch_message_id
            )
        elif not seen_next_batch:
            matches_batch = True
        if not matches_batch:
            continue
        parsed_content = _load_json(row.get("content_json"))
        found_for_batch = False
        if isinstance(parsed_content, list):
            for block in parsed_content:
                if isinstance(block, Mapping) and block.get("type") == "tool_result":
                    call_id = str(block.get("tool_call_id", ""))
                    if call_id and (
                        not expected_call_ids or call_id in expected_call_ids
                    ):
                        covered.add(call_id)
                        found_for_batch = True
        if found_for_batch:
            if isinstance(meta, Mapping) and meta.get("completion_order") is not None:
                try:
                    max_order = max(max_order, int(str(meta["completion_order"])))
                except ValueError:
                    max_order += 1
            else:
                max_order += 1
    return covered, max_order


def _insert_interrupted_tool_result(
    cursor: RecoveryCursor,
    *,
    session_id: str,
    task_id: str,
    batch_message_id: int,
    call_index: int,
    completion_order: int,
    tool_call_id: str,
    tool_name: str,
    model_content: str,
    message: str,
    recovered_by_boot_id: str,
) -> None:
    content = [
        {
            "type": "tool_result",
            "tool_call_id": tool_call_id,
            "name": tool_name,
            "content": model_content,
            "is_error": True,
        }
    ]
    details = {
        "status": "interrupted",
        "error_code": PROCESS_INTERRUPTED_CODE,
        "needs_workspace_check": True,
        "message": message,
        "call_index": call_index,
        "completion_order": completion_order,
        "tool_call_id": tool_call_id,
        "tool_name": tool_name,
        "duration_ms": 0,
        "is_error": True,
    }
    structured = {
        "status": "interrupted",
        "error_code": PROCESS_INTERRUPTED_CODE,
        "needs_workspace_check": True,
    }
    meta = {
        "call_index": call_index,
        "completion_order": completion_order,
        "batch_message_id": batch_message_id,
        "duration_ms": 0,
        "recovered_by_boot_id": recovered_by_boot_id,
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
            _dump_json(details),
            _dump_json(structured),
            _dump_json(meta),
        ),
    )


@dataclass(frozen=True)
class _SessionState:
    id: str
    scope_id: str
    archived: bool
    history_generation: int | None


@dataclass(frozen=True)
class _RecoveryCandidates:
    sessions: dict[str, _SessionState]
    stale_tasks: list[dict[str, Any]]
    stale_task_by_id: dict[str, dict[str, Any]]
    stale_executing: list[dict[str, Any]]
    stale_pending: list[dict[str, Any]]
    pending_by_task: dict[str, list[dict[str, Any]]]
    queued_inbox: list[dict[str, Any]]


@dataclass
class _ReconciliationState:
    cursor: RecoveryCursor
    boot_id: str
    candidates: _RecoveryCandidates
    interrupted_tasks: list[str] = field(default_factory=list)
    interrupted_approvals: list[str] = field(default_factory=list)
    cancelled_approvals: list[str] = field(default_factory=list)
    preserved_tasks: list[str] = field(default_factory=list)
    preserved_approvals: list[str] = field(default_factory=list)
    cancelled_inbox: list[int] = field(default_factory=list)
    backfilled_count: int = 0
    touched_sessions: set[str] = field(default_factory=set)
    interrupted_exec_keys: set[tuple[str, str, int | None, str]] = field(
        default_factory=set
    )
    interrupted_exec_tasks: set[tuple[str, str]] = field(default_factory=set)
    backfilled_batches: set[tuple[str, str, int]] = field(default_factory=set)
    owner_cache: dict[tuple[str, str], dict[str, Any] | None] = field(
        default_factory=dict
    )

    def is_current_generation(
        self, session_id: str, task_row: Mapping[str, Any]
    ) -> bool:
        session = self.candidates.sessions.get(session_id)
        if session is None or session.history_generation is None:
            return False
        return (
            _parse_optional_int(task_row.get("history_generation"))
            == session.history_generation
        )

    def load_task_owner(self, session_id: str, task_id: str) -> dict[str, Any] | None:
        key = (session_id, task_id)
        if key not in self.owner_cache:
            self.cursor.execute(
                "SELECT status, boot_id, history_generation FROM tasks WHERE id = %s AND session_id = %s",
                (task_id, session_id),
            )
            self.owner_cache[key] = self.cursor.fetchone()
        return self.owner_cache[key]

    def is_live_current_boot_owner(self, session_id: str, task_id: str) -> bool:
        session = self.candidates.sessions.get(session_id)
        if session is None or session.archived:
            return False
        owner = self.load_task_owner(session_id, task_id)
        if owner is None:
            return False
        return (
            str(owner.get("status", "")) in {"running", "waiting_approval"}
            and str(owner.get("boot_id", "")) == self.boot_id
            and self.is_current_generation(session_id, owner)
        )

    def mark_session_touched(self, session_id: str) -> None:
        if session_id in self.candidates.sessions:
            self.touched_sessions.add(session_id)

    def to_report(self) -> RecoveryReport:
        return RecoveryReport(
            boot_id=self.boot_id,
            interrupted_task_ids=tuple(self.interrupted_tasks),
            interrupted_approval_ids=tuple(self.interrupted_approvals),
            cancelled_approval_ids=tuple(self.cancelled_approvals),
            preserved_waiting_task_ids=tuple(self.preserved_tasks),
            preserved_approval_ids=tuple(self.preserved_approvals),
            cancelled_inbox_ids=tuple(self.cancelled_inbox),
            backfilled_tool_results=self.backfilled_count,
        )


def _is_valid_pending_card(
    *,
    card: Mapping[str, Any],
    task: Mapping[str, Any],
    session: _SessionState,
    batch_id: int,
    calls: Sequence[tuple[int, str, str]],
    covered_call_ids: Collection[str],
) -> bool:
    if session.archived:
        return False
    task_gen = _parse_optional_int(task.get("history_generation"))
    if session.history_generation is None or task_gen != session.history_generation:
        return False
    index = _parse_optional_int(task.get("next_tool_index"))
    if index is None or not (0 <= index < len(calls)):
        return False
    if card.get("session_id") is None or str(card["session_id"]) != session.id:
        return False
    if card.get("scope_id") is None or str(card["scope_id"]) != session.scope_id:
        return False
    task_boot = task.get("boot_id")
    card_boot = card.get("boot_id")
    if (
        task_boot is None
        or card_boot is None
        or not str(task_boot)
        or str(card_boot) != str(task_boot)
    ):
        return False
    if _parse_optional_int(card.get("trigger_message_id")) != batch_id:
        return False
    if any(
        not prior_id or prior_id not in covered_call_ids
        for _, prior_id, _ in calls[:index]
    ):
        return False
    _, expected_call_id, expected_call_name = calls[index]
    if (
        not expected_call_id
        or not expected_call_name
        or expected_call_id in covered_call_ids
    ):
        return False
    if str(card.get("tool_call_id", "")) != expected_call_id:
        return False
    if str(card.get("tool_name", "")) != expected_call_name:
        return False
    private = _load_json(card.get("arguments_json"))
    return (
        isinstance(private, dict)
        and type(private.get("_kernel_write")) is int
        and private.get("_kernel_write") == 1
        and type(private.get("index")) is int
        and private.get("index") == index
    )


def _lock_recovery_candidates(
    cursor: RecoveryCursor, normalized_boot_id: str
) -> _RecoveryCandidates:
    """Lock all candidate rows in strict sessions -> tasks -> approvals -> inbox order."""
    cursor.execute(
        """
        SELECT id, scope_id, archived, history_generation
        FROM sessions
        WHERE id IN (
            SELECT session_id FROM tasks
            WHERE status IN ('running', 'waiting_approval') AND boot_id <> %s
            UNION
            SELECT session_id FROM approvals
            WHERE status IN ('executing', 'pending') AND boot_id <> %s
            UNION
            SELECT session_id FROM inbox
            WHERE status = 'queued'
        )
        ORDER BY id ASC
        FOR UPDATE
        """,
        (normalized_boot_id, normalized_boot_id),
    )
    sessions = {
        str(row["id"]): _SessionState(
            id=str(row["id"]),
            scope_id=str(row["scope_id"]),
            archived=bool(row.get("archived")),
            history_generation=_parse_optional_int(row.get("history_generation")),
        )
        for row in cursor.fetchall()
    }

    cursor.execute(
        """
        SELECT * FROM tasks
        WHERE status IN ('running', 'waiting_approval') AND boot_id <> %s
        ORDER BY id ASC
        FOR UPDATE
        """,
        (normalized_boot_id,),
    )
    stale_tasks = list(cursor.fetchall())

    cursor.execute(
        """
        SELECT * FROM approvals
        WHERE status = 'executing' AND boot_id <> %s
        ORDER BY id ASC
        FOR UPDATE
        """,
        (normalized_boot_id,),
    )
    stale_executing = list(cursor.fetchall())

    cursor.execute(
        """
        SELECT * FROM approvals
        WHERE status = 'pending' AND boot_id <> %s
        ORDER BY id ASC
        FOR UPDATE
        """,
        (normalized_boot_id,),
    )
    stale_pending = list(cursor.fetchall())
    pending_by_task: dict[str, list[dict[str, Any]]] = {}
    for card in stale_pending:
        pending_by_task.setdefault(str(card["task_id"]), []).append(card)

    # Avoid LEFT JOIN ... FOR UPDATE for broad MySQL/InnoDB compatibility.
    cursor.execute(
        """
        SELECT id, session_id, task_id
        FROM inbox
        WHERE status = 'queued'
        ORDER BY id ASC
        FOR UPDATE
        """
    )
    queued_inbox = list(cursor.fetchall())

    return _RecoveryCandidates(
        sessions=sessions,
        stale_tasks=stale_tasks,
        stale_task_by_id={str(row["id"]): row for row in stale_tasks},
        stale_executing=stale_executing,
        stale_pending=stale_pending,
        pending_by_task=pending_by_task,
        queued_inbox=queued_inbox,
    )


def _interrupt_executing_approvals(
    state: _ReconciliationState, exec_result_json: str
) -> None:
    """Transition stale executing approvals first so backfills record exact cause."""
    for card in state.candidates.stale_executing:
        card_id = str(card["id"])
        session_id = str(card["session_id"])
        task_id = str(card["task_id"])
        trigger_id = _parse_optional_int(card.get("trigger_message_id"))
        tool_call_id = str(card["tool_call_id"])
        state.cursor.execute(
            """
            UPDATE approvals
            SET status = 'interrupted',
                resolved_at = COALESCE(resolved_at, UTC_TIMESTAMP(6)),
                result_json = COALESCE(result_json, %s)
            WHERE id = %s AND status = 'executing' AND boot_id <> %s
            """,
            (exec_result_json, card_id, state.boot_id),
        )
        if state.cursor.rowcount == 1:
            state.interrupted_approvals.append(card_id)
            state.interrupted_exec_keys.add(
                (session_id, task_id, trigger_id, tool_call_id)
            )
            state.interrupted_exec_tasks.add((session_id, task_id))
            state.mark_session_touched(session_id)


def _backfill_missing_batch_results(
    state: _ReconciliationState,
    *,
    session_id: str,
    task_id: str,
    batch_id: int,
    calls: Sequence[tuple[int, str, str]],
    existing_results: tuple[set[str], int] | None = None,
    target_call_id: str | None = None,
) -> None:
    """Insert interrupted tool_result rows only for missing calls in a current-gen batch."""
    if existing_results is None:
        expected_ids = {cid for _, cid, _ in calls if cid}
        covered, max_order = _load_existing_batch_results(
            state.cursor,
            session_id=session_id,
            task_id=task_id,
            batch_message_id=batch_id,
            expected_call_ids=expected_ids,
        )
    else:
        covered, max_order = set(existing_results[0]), existing_results[1]

    for call_index, call_id, call_name in calls:
        if not call_id or call_id in covered:
            continue
        if target_call_id is not None and call_id != target_call_id:
            continue
        max_order += 1
        is_exec_interrupted = (
            target_call_id is not None
            or (session_id, task_id, batch_id, call_id) in state.interrupted_exec_keys
        )
        message = (
            INTERRUPTED_EXEC_APPROVAL_MESSAGE
            if is_exec_interrupted
            else INTERRUPTED_CALL_MESSAGE
        )
        _insert_interrupted_tool_result(
            state.cursor,
            session_id=session_id,
            task_id=task_id,
            batch_message_id=batch_id,
            call_index=call_index,
            completion_order=max_order,
            tool_call_id=call_id,
            tool_name=call_name,
            model_content=message,
            message=message,
            recovered_by_boot_id=state.boot_id,
        )
        covered.add(call_id)
        state.backfilled_count += 1
        state.mark_session_touched(session_id)
    if target_call_id is None:
        state.backfilled_batches.add((session_id, task_id, batch_id))


def _check_preservable_waiting_card(
    state: _ReconciliationState,
    *,
    task: Mapping[str, Any],
    session: _SessionState | None,
    batch_id: int | None,
    calls: Sequence[tuple[int, str, str]] | None,
) -> tuple[str | None, tuple[set[str], int] | None]:
    task_id = str(task["id"])
    session_id = str(task["session_id"])
    if (
        str(task["status"]) != "waiting_approval"
        or task.get("stop_requested")
        or (session_id, task_id) in state.interrupted_exec_tasks
        or session is None
        or batch_id is None
        or not calls
    ):
        return None, None
    task_pending = state.candidates.pending_by_task.get(task_id, [])
    if len(task_pending) != 1:
        return None, None
    expected_ids = {cid for _, cid, _ in calls if cid}
    existing_results = _load_existing_batch_results(
        state.cursor,
        session_id=session_id,
        task_id=task_id,
        batch_message_id=batch_id,
        expected_call_ids=expected_ids,
    )
    candidate_card = task_pending[0]
    if _is_valid_pending_card(
        card=candidate_card,
        task=task,
        session=session,
        batch_id=batch_id,
        calls=calls,
        covered_call_ids=existing_results[0],
    ):
        return str(candidate_card["id"]), existing_results
    return None, existing_results


def _reconcile_stale_tasks(state: _ReconciliationState) -> None:
    """Preserve strictly valid waiting_approval cards; interrupt all other stale tasks."""
    for task in state.candidates.stale_tasks:
        task_id = str(task["id"])
        session_id = str(task["session_id"])
        session = state.candidates.sessions.get(session_id)
        batch_id = _parse_optional_int(task.get("active_batch_message_id"))
        calls = _load_batch_calls(
            state.cursor,
            session_id=session_id,
            task_id=task_id,
            batch_message_id=batch_id,
        )
        preserved_card_id, existing_results = _check_preservable_waiting_card(
            state,
            task=task,
            session=session,
            batch_id=batch_id,
            calls=calls,
        )
        if preserved_card_id is not None:
            state.preserved_tasks.append(task_id)
            state.preserved_approvals.append(preserved_card_id)
            continue

        # Never backfill stale-generation tool results into the session's current history.
        if (
            batch_id is not None
            and calls
            and state.is_current_generation(session_id, task)
        ):
            _backfill_missing_batch_results(
                state,
                session_id=session_id,
                task_id=task_id,
                batch_id=batch_id,
                calls=calls,
                existing_results=existing_results,
            )

        state.cursor.execute(
            """
            UPDATE tasks
            SET status = 'interrupted',
                active_task_slot = NULL,
                active_batch_message_id = NULL,
                next_tool_index = 0,
                error_code = %s,
                error_message = %s,
                updated_at = UTC_TIMESTAMP(6)
            WHERE id = %s AND status IN ('running', 'waiting_approval') AND boot_id <> %s
            """,
            (
                PROCESS_INTERRUPTED_CODE,
                INTERRUPTED_TASK_MESSAGE,
                task_id,
                state.boot_id,
            ),
        )
        if state.cursor.rowcount == 1:
            state.interrupted_tasks.append(task_id)
            state.mark_session_touched(session_id)


def _backfill_orphan_executing_approvals(state: _ReconciliationState) -> None:
    """Backfill interrupted executing cards on current-gen tasks not already backfilled."""
    interrupted_set = set(state.interrupted_approvals)
    for card in state.candidates.stale_executing:
        if str(card["id"]) not in interrupted_set:
            continue
        session_id = str(card["session_id"])
        task_id = str(card["task_id"])
        trigger_id = _parse_optional_int(card.get("trigger_message_id"))
        tool_call_id = str(card["tool_call_id"])
        if (
            trigger_id is None
            or not tool_call_id
            or (session_id, task_id, trigger_id) in state.backfilled_batches
        ):
            continue
        owner = state.load_task_owner(session_id, task_id)
        if owner is None or not state.is_current_generation(session_id, owner):
            continue
        calls = _load_batch_calls(
            state.cursor,
            session_id=session_id,
            task_id=task_id,
            batch_message_id=trigger_id,
        )
        if not calls:
            continue
        _backfill_missing_batch_results(
            state,
            session_id=session_id,
            task_id=task_id,
            batch_id=trigger_id,
            calls=calls,
            target_call_id=tool_call_id,
        )


def _cancel_orphan_pending_approvals(
    state: _ReconciliationState, cancelled_result_json: str
) -> None:
    """Cancel stale pending cards that do not belong to a valid preserved waiting task."""
    preserved_approval_set = set(state.preserved_approvals)
    for card in state.candidates.stale_pending:
        card_id = str(card["id"])
        if card_id in preserved_approval_set:
            continue
        session_id = str(card["session_id"])
        task_id = str(card["task_id"])
        if (
            task_id not in state.candidates.stale_task_by_id
            and state.is_live_current_boot_owner(session_id, task_id)
        ):
            continue
        state.cursor.execute(
            """
            UPDATE approvals
            SET status = 'cancelled',
                resolved_at = COALESCE(resolved_at, UTC_TIMESTAMP(6)),
                result_json = COALESCE(result_json, %s)
            WHERE id = %s AND status = 'pending' AND boot_id <> %s
            """,
            (cancelled_result_json, card_id, state.boot_id),
        )
        if state.cursor.rowcount == 1:
            state.cancelled_approvals.append(card_id)
            state.mark_session_touched(session_id)


def _cancel_stale_queued_inbox(state: _ReconciliationState) -> None:
    """Explicitly cancel unconsumed queued steering items while preserving original text."""
    for row in state.candidates.queued_inbox:
        session_id = str(row["session_id"])
        task_id = str(row["task_id"])
        if state.is_live_current_boot_owner(session_id, task_id):
            continue
        inbox_id = int(str(row["id"]))
        state.cursor.execute(
            "UPDATE inbox SET status = 'cancelled' WHERE id = %s AND status = 'queued'",
            (inbox_id,),
        )
        if state.cursor.rowcount == 1:
            state.cancelled_inbox.append(inbox_id)
            state.mark_session_touched(session_id)


def _touch_updated_sessions(state: _ReconciliationState) -> None:
    for session_id in sorted(state.touched_sessions):
        state.cursor.execute(
            "UPDATE sessions SET updated_at = UTC_TIMESTAMP(6) WHERE id = %s",
            (session_id,),
        )


def reconcile_interrupted_state(
    connection: RecoveryConnection,
    cursor: RecoveryCursor,
    *,
    current_boot_id: str,
) -> RecoveryReport:
    """Atomically reconcile stale running/executing/queued rows left by dead instances.

    Callers MUST hold the database single-instance ownership lock before calling
    this function. Commits once at the end and rolls back everything on failure.
    """
    normalized_boot_id = current_boot_id.strip()
    if not normalized_boot_id:
        raise ValueError("current_boot_id must be a non-empty string")

    exec_result_json = _dump_json(
        {
            "status": "interrupted",
            "error_code": PROCESS_INTERRUPTED_CODE,
            "needs_workspace_check": True,
            "message": INTERRUPTED_EXEC_APPROVAL_MESSAGE,
        }
    )
    cancelled_result_json = _dump_json(
        {
            "status": "cancelled",
            "error_code": PROCESS_INTERRUPTED_CODE,
            "message": CANCELLED_ORPHAN_APPROVAL_MESSAGE,
        }
    )

    try:
        candidates = _lock_recovery_candidates(cursor, normalized_boot_id)
        state = _ReconciliationState(
            cursor=cursor, boot_id=normalized_boot_id, candidates=candidates
        )
        _interrupt_executing_approvals(state, exec_result_json)
        _reconcile_stale_tasks(state)
        _backfill_orphan_executing_approvals(state)
        _cancel_orphan_pending_approvals(state, cancelled_result_json)
        _cancel_stale_queued_inbox(state)
        _touch_updated_sessions(state)
        connection.commit()
        return state.to_report()
    except Exception:
        connection.rollback()
        raise
