import logging
from asyncio import sleep
from collections.abc import AsyncIterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import groupby
from sqlite3 import DatabaseError as SqliteError
from threading import Event, Lock, Timer
from time import monotonic

from pymysql import MySQLError
from starlette.concurrency import run_in_threadpool

from app.agent import store
from app.agent.errors import TurnCancellation, TurnCancelled, check_cancelled
from app.agent.models import TurnAttachment, TurnRequest
from app.agent.service import (
    fail_viewing_task_resume,
    run_turn,
    verify_workspace_action,
)
from app.agent.store import (
    AgentError,
    TurnBusy,
    encoded,
    fail_turn_request,
    read_turn_request,
    turn_request_status,
)
from app.agent.viewing_tasks import restore_single_proposals, running_tasks

_logger = logging.getLogger(__name__)
_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="agent-turn")
_guard = Lock()


class TurnProgress:
    def __init__(self) -> None:
        self._events: list[tuple[str, dict]] = []
        self._guard = Lock()
        self.finished = Event()
        # Internal diagnostics only. Never expose exception messages as stream events.
        self.failure_type: str | None = None

    def append(self, event: dict) -> None:
        with self._guard:
            self._events.append(("progress", event))

    def delta(self, text: str) -> None:
        with self._guard:
            self._events.append(("delta", {"text": text}))

    def since(self, index: int) -> list[tuple[str, dict]]:
        with self._guard:
            return self._events[index:]


_running: dict[tuple[str, str], tuple[Future, TurnProgress, TurnCancellation]] = {}


def _execute(
    session_id: str,
    token: str | None,
    request: TurnRequest,
    workspace_id: str | None,
    text: str,
    exclude_listing_ids: Sequence[str],
    attachments: Sequence[TurnAttachment],
    progress: TurnProgress,
    cancel_event: Event,
) -> None:
    # The session lock serializes turns alongside the durable request state.
    try:
        while True:
            check_cancelled(cancel_event)
            try:
                turn = run_turn(
                    session_id,
                    token,
                    text,
                    request_id=request.request_id,
                    workspace_id=workspace_id,
                    exclude_listing_ids=exclude_listing_ids,
                    attachments=attachments,
                    on_progress=progress.append,
                    on_delta=progress.delta,
                    cancel_event=cancel_event,
                )
            except TurnBusy:
                cancel_event.wait(0.25)
            else:
                if workspace_id is None or turn.task_id is None:
                    return
                current = turn_request_status(session_id, request.request_id)
                if current.status != "running":
                    return
                progress.append(
                    {"stage": "reply_completed", "turn": turn.model_dump(mode="json")}
                )
    except Exception as error:
        if cancel_event.is_set():
            failure = TurnCancelled()
        elif isinstance(error, AgentError):
            failure = error
        else:
            progress.failure_type = type(error).__name__
            _logger.exception("Agent turn failed for request %s", request.request_id)
            failure = AgentError("turn_failed", "这轮处理失败，可以重新发起。", 503)
    try:
        if request.text or workspace_id is None:
            fail_turn_request(session_id, request.request_id, failure)
        else:
            fail_viewing_task_resume(
                workspace_id, session_id, request.request_id, failure
            )
    except (MySQLError, SqliteError):
        _logger.exception(
            "Could not record the failed agent request %s", request.request_id
        )


def recover_viewing_tasks() -> None:
    try:
        _resume_saved_tasks()
    except (MySQLError, SqliteError):
        _logger.warning("Startup recovery deferred until the database is available")
        with _guard:
            if None not in _checks:
                _schedule_check(None, 0.25)


def _resume_saved_tasks() -> None:
    with store.connect() as connection, connection.cursor() as cursor:
        restore_single_proposals(cursor)
        connection.commit()
        tasks = running_tasks(cursor)
        requests = [
            (
                workspace_id,
                task.session_id,
                read_turn_request(cursor, task.session_id, task.resume_request_id),
            )
            for workspace_id, task in tasks
            if task.resume_request_id is not None
        ]
    for workspace_id, task in tasks:
        if task.status == "verifying" and task.pending_action_id is not None:
            schedule_approval_verification(
                workspace_id, task.session_id, task.pending_action_id
            )
    for workspace_id, session_id, request in requests:
        if request is not None and request.status == "running":
            start_turn(session_id, None, request, workspace_id=workspace_id)


# None identifies the initial database scan before individual action IDs are known.
_checks: dict[tuple[str, str, str] | None, Timer] = {}


def stop_approval_verification() -> None:
    with _guard:
        for timer in _checks.values():
            timer.cancel()
        _checks.clear()


def schedule_approval_verification(
    workspace_id: str, session_id: str, action_id: str
) -> None:
    key = workspace_id, session_id, action_id
    with _guard:
        if key not in _checks:
            _schedule_check(key, 0)


def _schedule_check(key: tuple[str, str, str] | None, delay: float) -> None:
    # Keep one timer per decision, including while the check itself is running.
    # Backoff never occupies a turn worker. Shutdown invalidates in-flight retries.
    def check() -> None:
        retry = False
        try:
            if key is None:
                _resume_saved_tasks()
            else:
                verify_workspace_action(*key)
        except (TurnBusy, MySQLError, SqliteError):
            retry = True
        except AgentError:
            _logger.warning(
                "Could not recover saved task %s", key[2] if key else "startup"
            )
        finally:
            with _guard:
                if _checks.get(key) is timer:
                    del _checks[key]
                    if retry:
                        _schedule_check(key, min(30, delay * 2 or 0.1))

    timer = Timer(delay, check)
    timer.daemon = True
    _checks[key] = timer
    timer.start()


def start_turn(
    session_id: str,
    token: str | None,
    request: TurnRequest,
    *,
    workspace_id: str | None = None,
    text: str | None = None,
    exclude_listing_ids: Sequence[str] = (),
    attachments: Sequence[TurnAttachment] = (),
) -> TurnProgress:
    key = session_id, request.request_id
    with _guard:
        if key in _running:
            return _running[key][1]
        progress = TurnProgress()
        if request.task_id is not None:
            progress.append({"stage": "task_started", "task_id": request.task_id})
        cancel_event = TurnCancellation()
        future = _executor.submit(
            _execute,
            session_id,
            token,
            request,
            workspace_id,
            request.text if text is None else text,
            tuple(exclude_listing_ids),
            tuple(attachments),
            progress,
            cancel_event,
        )
        _running[key] = future, progress, cancel_event

    def remove_finished(completed: Future) -> None:
        progress.finished.set()
        with _guard:
            running = _running.get(key)
            if running is not None and running[0] is completed:
                del _running[key]

    future.add_done_callback(remove_finished)
    return progress


def cancel_turn(session_id: str, request_id: str) -> dict:
    with _guard:
        running = _running.get((session_id, request_id))
    if running is not None and not running[0].done() and running[2].request():
        return {"cancelled": True, "request_id": request_id, "status": "cancelling"}
    try:
        request = turn_request_status(session_id, request_id)
    except AgentError as error:
        if error.code != "turn_request_missing":
            raise
    else:
        if request.status == "completed":
            return {"cancelled": False, "request_id": request_id, "status": "completed"}
        if request.status == "failed" and request.error_code == "turn_cancelled":
            return {"cancelled": True, "request_id": request_id, "status": "cancelled"}
    return {"cancelled": False, "request_id": request_id, "status": "not_running"}


def event(name: str, data: dict) -> str:
    return f"event: {name}\ndata: {encoded(data)}\n\n"


def saved_progress(request: TurnRequest) -> list[dict]:
    if not request.turn:
        return []
    events = []
    groups = groupby(
        enumerate(request.turn.trace.steps),
        key=lambda indexed: (
            ("parallel", indexed[1].parallel_group)
            if indexed[1].parallel_group is not None
            else ("serial", indexed[0])
        ),
    )
    for index, (_, members) in enumerate(groups, 1):
        steps = [step for _, step in members]
        events.append({"stage": "planning", "step": index})
        if len(steps) > 1:
            events.append(
                {
                    "stage": "parallel_started",
                    "step": index,
                    "tools": [step.tool for step in steps],
                }
            )
        events.extend(
            {"stage": "tool_started", "step": index, "tool": step.tool}
            | (
                {"parallel_index": batch_index}
                if step.parallel_group is not None
                else {}
            )
            for batch_index, step in enumerate(steps)
        )
        for batch_index, step in enumerate(steps):
            events.append(
                {
                    "stage": "tool_finished",
                    "step": index,
                    "tool": step.tool,
                    "status": step.status,
                    "summary": step.summary,
                }
                | step.model_dump(
                    include={"duration_ms", "parallel_group"}, exclude_none=True
                )
                | (
                    {"parallel_index": batch_index}
                    if step.parallel_group is not None
                    else {}
                )
            )
    return events


async def stream_turn(
    session_id: str, request: TurnRequest, progress: TurnProgress | None = None
) -> AsyncIterator[str]:
    if progress is None and not (request.turn and request.turn.trace.steps):
        yield event("progress", {"stage": "planning"})
    current_tool = None
    emitted = 0
    last_event = monotonic()
    last_poll = last_event
    while True:
        updates = progress.since(emitted) if progress is not None else []
        if request.turn is not None and not emitted and not updates:
            updates = [("progress", update) for update in saved_progress(request)]
        for name, update in updates:
            yield event(name, update)
        if updates:
            emitted += len(updates)
            last_event = monotonic()
        if (
            progress is None
            and not emitted
            and request.tool
            and request.tool != current_tool
        ):
            current_tool = request.tool
            yield event("progress", {"stage": "tool_started", "tool": current_tool})
            last_event = monotonic()
        if request.turn is not None:
            if current_tool:
                yield event(
                    "progress",
                    {
                        "stage": "tool_finished",
                        "tool": current_tool,
                        "status": request.turn.trace.status,
                    },
                )
            yield event("completed", request.turn.model_dump(mode="json"))
            return
        if request.status == "failed":
            if request.error_code == "turn_cancelled":
                cancelled = TurnCancelled()
                yield event(
                    "cancelled", {"code": cancelled.code, "message": str(cancelled)}
                )
                return
            yield event(
                "failed", {"code": request.error_code, "message": request.error_message}
            )
            return
        if monotonic() - last_event >= 10:
            yield ": heartbeat\n\n"
            last_event = monotonic()
        if progress is None:
            await sleep(0.25)
        else:
            await sleep(0.05 if updates else 0.1)
            if not progress.finished.is_set() and monotonic() - last_poll < 0.25:
                continue
        last_poll = monotonic()
        try:
            request = await run_in_threadpool(
                turn_request_status, session_id, request.request_id
            )
        except (AgentError, MySQLError, SqliteError):
            yield event("interrupted", {"message": "连接暂时中断，请恢复这轮请求。"})
            return
