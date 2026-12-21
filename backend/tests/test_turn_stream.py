import json
from contextlib import contextmanager

import pytest
from httpx import ASGITransport, AsyncClient
from test_sqlite_backend import database_file as database_file

from app.agent import service, stream
from app.agent.models import ContextMetrics, Trace, Turn, TurnRequest
from app.api import agent
from app.main import app

SESSION = "a" * 32
REQUEST = "b" * 32
TEXT = "确认预约"
TURN = Turn(
    id=7,
    text=TEXT,
    reply="已确认。",
    mode="demo",
    trace=Trace(
        tool="confirm_viewing", arguments={}, result={"appointment_id": "viewing-1"}
    ),
    metrics=ContextMetrics(
        load_ms=1, sql_queries=2, estimated_input_tokens=10, output_reserved=650
    ),
)


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_progress_precedes_completion_and_replay_does_not_start_worker(
    monkeypatch,
):
    running = TurnRequest(request_id=REQUEST, text=TEXT, status="running")
    active = running.model_copy(update={"tool": TURN.trace.tool})
    completed = active.model_copy(update={"status": "completed", "turn": TURN})
    statuses = iter([active, completed])
    starts = []
    registration = iter([running, completed])

    def register(
        session_id, token, request_id, text, *, exclude_listing_ids, workspace_id
    ):
        assert exclude_listing_ids == []
        assert workspace_id is None
        assert (session_id, token, request_id, text) == (
            SESSION,
            "secret",
            REQUEST,
            TEXT,
        )
        return next(registration)

    async def no_wait(_):
        return

    monkeypatch.setattr(agent, "register_turn", register)
    monkeypatch.setattr(
        agent, "start_turn", lambda *args, **kwargs: starts.append(args)
    )
    monkeypatch.setattr(stream, "turn_request_status", lambda *_: next(statuses))
    monkeypatch.setattr(stream, "sleep", no_wait)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        route = f"/api/agent/sessions/{SESSION}/turns/stream"
        body = {"request_id": REQUEST, "text": TEXT}
        denied = await client.post(route, json=body)
        assert denied.status_code == 401
        for _ in range(2):
            result = await client.post(
                route, json=body, headers={"Authorization": "Bearer secret"}
            )
            assert result.status_code == 200
            assert result.headers["content-type"].startswith("text/event-stream")
            blocks = [part.splitlines() for part in result.text.strip().split("\n\n")]
            events = [
                (
                    event.removeprefix("event: "),
                    json.loads(value.removeprefix("data: ")),
                )
                for event, value in blocks
            ]
            assert events[:3] == [
                ("progress", {"stage": "planning"}),
                ("progress", {"stage": "tool_started", "tool": "confirm_viewing"}),
                (
                    "progress",
                    {
                        "stage": "tool_finished",
                        "tool": "confirm_viewing",
                        "status": "ok",
                    },
                ),
            ]
            assert events[-1] == ("completed", TURN.model_dump(mode="json"))
    assert len(starts) == 1


def test_worker_checks_durable_completion_before_running_a_business_tool(
    monkeypatch, database_file
):
    completed = TurnRequest(
        request_id=REQUEST, text=TEXT, status="completed", turn=TURN
    )

    @contextmanager
    def open_turn(*_):
        yield object(), None, 0

    def unexpected(*args, **kwargs):
        pytest.fail(
            "The saved request should be replayed without running a tool or saving a turn"
        )

    monkeypatch.setattr(service, "load_for_turn", open_turn)
    monkeypatch.setattr(service, "read_turn_request", lambda *_: completed)
    monkeypatch.setattr(service, "decide_turn", unexpected)
    monkeypatch.setattr(service, "save_turn", unexpected)
    assert service.run_turn(SESSION, "secret", TEXT, request_id=REQUEST) == TURN
