"""SSE framing and replay for a single V2 session event stream."""

import asyncio
import json
from collections.abc import AsyncIterator

from anyio import CancelScope
from fastapi import Request
from fastapi.responses import StreamingResponse

from app.agent_core.events import SessionEventBus, parse_last_event_id
from app.agent_core.models import SessionEvent

MAX_SESSION_KEEPALIVE_SECONDS = 3.0


def format_session_sse_frame(event: SessionEvent) -> str:
    payload = json.dumps(
        event.model_dump(mode="json"),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    if event.type == "sync_required":
        # A stale cursor must not be advanced before the replacement snapshot loads.
        return f"event: {event.type}\ndata: {payload}\n\n"
    return f"id: {event.event_id}\nevent: {event.type}\ndata: {payload}\n\n"


def create_session_event_stream_response(
    request: Request,
    *,
    event_bus: SessionEventBus,
    session_id: str,
    history_generation: int,
    buffer_instance_id: str | None,
    after_seq: int | None,
    keepalive_seconds: float,
) -> StreamingResponse:
    """Replay from the caller's snapshot watermark, then deliver live events."""
    effective_instance_id = buffer_instance_id
    effective_after_seq = after_seq
    invalid_last_event_id = False
    if effective_instance_id is None and effective_after_seq is None:
        raw_last_event_id = request.headers.get("last-event-id")
        if raw_last_event_id is not None and raw_last_event_id.strip():
            parsed_instance_id, parsed_seq, valid = parse_last_event_id(
                raw_last_event_id
            )
            if valid:
                effective_instance_id = parsed_instance_id
                effective_after_seq = parsed_seq
            else:
                invalid_last_event_id = True

    async def event_stream() -> AsyncIterator[str]:
        if invalid_last_event_id:
            replay, subscription = event_bus.subscribe(
                session_id,
                buffer_instance_id="__invalid__",
                after_seq=-1,
                history_generation=history_generation,
            )
        else:
            replay, subscription = event_bus.subscribe(
                session_id,
                buffer_instance_id=effective_instance_id,
                after_seq=effective_after_seq,
                history_generation=history_generation,
            )
        shutdown_event = request.scope.get("v2_events_shutdown_event")
        shutdown_task = (
            asyncio.create_task(shutdown_event.wait())
            if isinstance(shutdown_event, asyncio.Event)
            else None
        )
        queue_task: asyncio.Task[SessionEvent] | None = None
        try:
            for event in replay:
                if shutdown_event is not None and shutdown_event.is_set():
                    break
                yield format_session_sse_frame(event)
            while True:
                if shutdown_event is not None and shutdown_event.is_set():
                    break
                if await request.is_disconnected():
                    break
                queue_task = asyncio.create_task(subscription.queue.get())
                waiters = {queue_task}
                if shutdown_task is not None:
                    waiters.add(shutdown_task)
                done, _ = await asyncio.wait(
                    waiters,
                    timeout=max(
                        0.05, min(keepalive_seconds, MAX_SESSION_KEEPALIVE_SECONDS)
                    ),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if shutdown_task is not None and shutdown_task in done:
                    break
                if queue_task not in done:
                    queue_task.cancel()
                    await asyncio.gather(queue_task, return_exceptions=True)
                    queue_task = None
                    yield ": keepalive\n\n"
                    continue
                event = queue_task.result()
                queue_task = None
                yield format_session_sse_frame(event)
        finally:
            # Disconnects cancel the stream inside Starlette's AnyIO cancel scope.
            # Remove the subscription before any cancellable cleanup awaits.
            event_bus.unsubscribe(session_id, subscription)
            pending_tasks = [
                task
                for task in (queue_task, shutdown_task)
                if task is not None and not task.done()
            ]
            for task in pending_tasks:
                task.cancel()
            if pending_tasks:
                with CancelScope(shield=True):
                    await asyncio.gather(*pending_tasks, return_exceptions=True)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
        },
    )
