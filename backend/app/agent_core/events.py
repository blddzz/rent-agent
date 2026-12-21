"""Thread-safe per-session event bus with bounded ring buffer and cursor watermarks."""

import asyncio
from collections import deque
from dataclasses import dataclass, field
from threading import Lock
from uuid import uuid4

from app.agent_core.models import EventCursorView, SessionEvent, SessionEventType


@dataclass
class _SessionBufferState:
    seq: int = 0
    buffer: deque[SessionEvent] = field(default_factory=deque)
    subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[SessionEvent]]] = (
        field(default_factory=list)
    )


@dataclass(frozen=True)
class EventSubscription:
    session_id: str
    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue[SessionEvent]


class SessionEventBus:
    """In-memory event bus. Always call current_cursor() BEFORE reading DB snapshots."""

    def __init__(
        self,
        *,
        buffer_instance_id: str | None = None,
        max_buffer_size: int = 256,
        max_subscriber_queue_size: int = 256,
    ) -> None:
        self._buffer_instance_id = buffer_instance_id or f"buf_{uuid4().hex[:12]}"
        self._max_buffer_size = max(1, max_buffer_size)
        self._max_subscriber_queue_size = max(1, max_subscriber_queue_size)
        self._lock = Lock()
        self._sessions: dict[str, _SessionBufferState] = {}

    @property
    def buffer_instance_id(self) -> str:
        return self._buffer_instance_id

    def _state(self, session_id: str) -> _SessionBufferState:
        state = self._sessions.get(session_id)
        if state is None:
            state = _SessionBufferState(buffer=deque(maxlen=self._max_buffer_size))
            self._sessions[session_id] = state
        return state

    def current_cursor(self, session_id: str) -> EventCursorView:
        with self._lock:
            state = self._sessions.get(session_id)
            seq = 0 if state is None else state.seq
            return EventCursorView(buffer_instance_id=self._buffer_instance_id, seq=seq)

    def _make_event_id(self, seq: int) -> str:
        return f"{self._buffer_instance_id}:{seq}"

    def _sync_required_event(
        self,
        session_id: str,
        history_generation: int,
        seq: int,
        reason: str,
    ) -> SessionEvent:
        cursor = EventCursorView(buffer_instance_id=self._buffer_instance_id, seq=seq)
        return SessionEvent(
            event_id=self._make_event_id(seq),
            buffer_instance_id=self._buffer_instance_id,
            seq=seq,
            session_id=session_id,
            history_generation=history_generation,
            type="sync_required",
            payload={
                "reason": reason,
                "current_cursor": cursor.model_dump(),
            },
        )

    def publish(
        self,
        session_id: str,
        history_generation: int,
        event_type: SessionEventType,
        payload: dict[str, object],
    ) -> SessionEvent:
        with self._lock:
            state = self._state(session_id)
            state.seq += 1
            event = SessionEvent(
                event_id=self._make_event_id(state.seq),
                buffer_instance_id=self._buffer_instance_id,
                seq=state.seq,
                session_id=session_id,
                history_generation=history_generation,
                type=event_type,
                payload=payload,
            )
            state.buffer.append(event)
            dead: list[
                tuple[asyncio.AbstractEventLoop, asyncio.Queue[SessionEvent]]
            ] = []
            # Schedule while holding _lock so concurrent publishers preserve seq order.
            for loop, queue in state.subscribers:
                try:
                    loop.call_soon_threadsafe(self._deliver, queue, event)
                except RuntimeError:
                    dead.append((loop, queue))
            if dead:
                state.subscribers = [
                    item for item in state.subscribers if item not in dead
                ]
        return event

    @staticmethod
    def _deliver(queue: asyncio.Queue[SessionEvent], event: SessionEvent) -> None:
        if queue.full():
            while not queue.empty():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            overflow = SessionEvent(
                event_id=event.event_id,
                buffer_instance_id=event.buffer_instance_id,
                seq=event.seq,
                session_id=event.session_id,
                history_generation=event.history_generation,
                type="sync_required",
                payload={
                    "reason": "subscriber_overflow",
                    "current_cursor": {
                        "buffer_instance_id": event.buffer_instance_id,
                        "seq": event.seq,
                    },
                },
            )
            queue.put_nowait(overflow)
            return
        queue.put_nowait(event)

    def subscribe(
        self,
        session_id: str,
        *,
        buffer_instance_id: str | None = None,
        after_seq: int | None = None,
        history_generation: int = 0,
    ) -> tuple[list[SessionEvent], EventSubscription]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[SessionEvent] = asyncio.Queue(
            maxsize=self._max_subscriber_queue_size
        )
        subscription = EventSubscription(session_id=session_id, loop=loop, queue=queue)
        replay: list[SessionEvent] = []
        with self._lock:
            state = self._state(session_id)
            if buffer_instance_id is not None or after_seq is not None:
                if buffer_instance_id is None or after_seq is None or after_seq < 0:
                    replay.append(
                        self._sync_required_event(
                            session_id,
                            history_generation,
                            state.seq,
                            "invalid_cursor",
                        )
                    )
                elif buffer_instance_id != self._buffer_instance_id:
                    replay.append(
                        self._sync_required_event(
                            session_id,
                            history_generation,
                            state.seq,
                            "buffer_instance_mismatch",
                        )
                    )
                elif after_seq > state.seq:
                    replay.append(
                        self._sync_required_event(
                            session_id,
                            history_generation,
                            state.seq,
                            "cursor_ahead",
                        )
                    )
                elif after_seq < state.seq:
                    if not state.buffer or after_seq < state.buffer[0].seq - 1:
                        replay.append(
                            self._sync_required_event(
                                session_id,
                                history_generation,
                                state.seq,
                                "cursor_expired",
                            )
                        )
                    else:
                        replay.extend(ev for ev in state.buffer if ev.seq > after_seq)
            state.subscribers.append((loop, queue))
        return replay, subscription

    def unsubscribe(self, session_id: str, subscription: EventSubscription) -> None:
        with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                return
            state.subscribers = [
                item
                for item in state.subscribers
                if not (item[0] is subscription.loop and item[1] is subscription.queue)
            ]


def parse_last_event_id(value: str | None) -> tuple[str | None, int | None, bool]:
    """Parse SSE Last-Event-ID '{buffer_instance_id}:{seq}'.

    Returns (buffer_instance_id, after_seq, valid).
    """
    if value is None or not value.strip():
        return None, None, True
    raw = value.strip()
    if ":" not in raw:
        return None, None, False
    buf_id, seq_part = raw.rsplit(":", 1)
    if not buf_id or not seq_part.isdigit():
        return None, None, False
    return buf_id, int(seq_part), True
