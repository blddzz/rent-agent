"""Deterministic races at task execution and final reply boundaries (#69)."""

import asyncio
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event, current_thread

import pytest
from fastapi.testclient import TestClient

from app import db
from app.agent_core import AgentKernel, KernelCommandError, SessionEventBus, storage
from app.api.v2_session_events import format_session_sse_frame
from app.llm import ToolCallBlock
from tests.support.scripted_model import ScriptedModelProvider, ScriptedStep
from tests.support.v2_test_app import create_offline_test_app

TIMEOUT = 5


def _wait(event: Event) -> None:
    assert event.wait(TIMEOUT), "Timed out waiting for race barrier"


def _events(bus: SessionEventBus, session_id: str) -> list[dict]:
    async def replay():
        events, subscription = bus.subscribe(
            session_id, buffer_instance_id=bus.buffer_instance_id, after_seq=0
        )
        bus.unsubscribe(session_id, subscription)
        return events

    # Check the same frames sent by the SSE endpoint.
    return [
        json.loads(format_session_sse_frame(event).split("data: ", 1)[1])
        for event in asyncio.run(replay())
    ]


def _watch_terminal(bus, monkeypatch):
    terminal = Event()
    publish = bus.publish

    def watched(session_id, generation, event_type, payload):
        event = publish(session_id, generation, event_type, payload)
        if event_type == "task.updated" and payload["task"]["status"] in (
            "completed",
            "failed",
            "stopped",
        ):
            terminal.set()
        return event

    monkeypatch.setattr(bus, "publish", watched)
    return terminal


def _task_row(path, task_id):
    with closing(sqlite3.connect(path)) as connection:
        connection.row_factory = sqlite3.Row
        row = connection.execute(
            "SELECT * FROM tasks WHERE id=?", (task_id,)
        ).fetchone()
        assert row is not None
        return dict(row)


def _kernel(tmp_path, model, **options):
    settings = db.DatabaseSettings(
        _env_file=None,
        backend="sqlite",
        sqlite_path=str(tmp_path / "race.db"),
        auto_init=True,
    )
    storage.initialize_kernel_database(settings)
    bus = SessionEventBus()
    kernel = AgentKernel(
        db_settings=settings, model_provider=model, event_bus=bus, **options
    )
    session_id = kernel.create_session("default").id
    return kernel, bus, session_id


def _send(kernel, session_id):
    return kernel.submit_message(
        "default",
        session_id,
        client_request_id="start",
        history_generation=0,
        text="找房",
    ).task.id


def _steer(kernel, session_id, task_id, request_id, text):
    return kernel.steer_task(
        "default",
        session_id,
        task_id=task_id,
        history_generation=0,
        client_request_id=request_id,
        text=text,
    )


def test_stop_between_check_and_suspend_keeps_committed_write(tmp_path, monkeypatch):
    db_path = tmp_path / "stop.db"
    runners = []
    app, _ = create_offline_test_app(
        scenario="approvals",
        delay_ms=0,
        db_path=db_path,
        chroma_path=tmp_path / "chroma",
        dispatcher=runners.append,
    )
    reached, release = Event(), Event()
    suspend = storage.suspend_write

    def pause_before_suspend(settings, target, policy, index):
        if index == 2:
            reached.set()
            _wait(release)
        return suspend(settings, target, policy, index)

    monkeypatch.setattr(storage, "suspend_write", pause_before_suspend)
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        base = "/api/workspaces/default/sessions"
        sid = client.post(base).json()["id"]
        path = f"{base}/{sid}"
        sent = client.post(
            path + "/messages",
            json={
                "client_request_id": "start",
                "history_generation": 0,
                "text": "[batch] 调预算再记忆",
            },
        )
        assert sent.status_code == 202
        tid = sent.json()["task"]["id"]
        runners.pop(0)()
        card = client.get(path).json()["pending_approval"]
        assert card is not None
        approved = client.post(
            path + f"/approvals/{card['id']}/decision",
            json={
                "task_id": tid,
                "batch_message_id": card["trigger_message_id"],
                "history_generation": 0,
                "client_request_id": "approve",
                "decision": "approve",
            },
        )
        assert approved.status_code == 202
        future = pool.submit(runners.pop(0))
        try:
            _wait(reached)
            stopped = client.post(
                path + "/stop",
                json={
                    "task_id": tid,
                    "history_generation": 0,
                    "client_request_id": "stop",
                },
            )
            assert stopped.status_code == 202
        finally:
            release.set()
        future.result(timeout=TIMEOUT)
        view = client.get(path).json()
        assert view["active_task"] is None
        assert view["pending_approval"] is None
        assert [card["status"] for card in view["approval_history"]] == ["completed"]
        assert client.get("/api/workspaces").json()[0]["max_monthly_rent_cny"] == 4000
        assert client.get("/api/workspaces/default/memories").json() == []
        calls = [
            b["id"]
            for m in view["messages"]
            for b in m["content"]
            if b["type"] == "tool_call"
        ]
        results = [
            (b["tool_call_id"], (m["details"] or {}).get("status"))
            for m in view["messages"]
            for b in m["content"]
            if b["type"] == "tool_result"
        ]
        assert len(calls) == 3
        assert [call_id for call_id, _ in results] == calls
        assert results[-1][1] == "skipped"
        task = _task_row(db_path, tid)
        assert task["status"] == "stopped"
        assert task["active_task_slot"] is None
        assert task["active_batch_message_id"] is None


def test_model_error_cancels_queued_steering_and_publishes_snapshot(
    tmp_path, monkeypatch
):
    started, release = Event(), Event()
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                started_event=started, wait_event=release, error=RuntimeError("fail")
            )
        ]
    )
    kernel, bus, sid = _kernel(tmp_path, model)
    terminal = _watch_terminal(bus, monkeypatch)
    try:
        tid = _send(kernel, sid)
        _wait(started)
        queued = _steer(kernel, sid, tid, "steer", "只看滨江")
        assert queued.inbox_item.status == "queued"
        release.set()
        _wait(terminal)
        view = kernel.get_session_view("default", sid)
        assert view.active_task is None
        assert [(item.status, item.text) for item in view.inbox_items] == [
            ("cancelled", "只看滨江")
        ]
        assert not any(message.kind == "steer" for message in view.messages)
        events = _events(bus, sid)
        inbox_events = [
            event["payload"]["inbox_item"]
            for event in events
            if event["type"] == "inbox.updated"
        ]
        assert [item["status"] for item in inbox_events] == ["queued", "cancelled"]
        assert inbox_events[-1] == view.inbox_items[0].model_dump(mode="json")
        tasks = [
            event["payload"]["task"]
            for event in events
            if event["type"] == "task.updated"
        ]
        assert tasks[-1]["status"] == "failed"
        assert tasks[-1]["error_code"] == "model_error"
        assert _task_row(tmp_path / "race.db", tid)["status"] == "failed"
    finally:
        release.set()
        kernel.shutdown()


def test_steering_event_delayed_until_after_failure(tmp_path, monkeypatch):
    started, release, submitted, allow_return = Event(), Event(), Event(), Event()
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                started_event=started, wait_event=release, error=RuntimeError("fail")
            )
        ]
    )
    kernel, bus, sid = _kernel(tmp_path, model)
    terminal = _watch_terminal(bus, monkeypatch)
    submit = storage.submit_steering

    def delayed(*args, **kwargs):
        result = submit(*args, **kwargs)
        submitted.set()
        _wait(allow_return)
        return result

    monkeypatch.setattr(storage, "submit_steering", delayed)
    try:
        tid = _send(kernel, sid)
        _wait(started)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_steer, kernel, sid, tid, "steer", "只看滨江")
            try:
                _wait(submitted)
                release.set()
                _wait(terminal)
            finally:
                allow_return.set()
            future.result(timeout=TIMEOUT)
        view = kernel.get_session_view("default", sid)
        inbox_events = [
            event["payload"]["inbox_item"]
            for event in _events(bus, sid)
            if event["type"] == "inbox.updated"
        ]
        assert inbox_events[-1] == view.inbox_items[0].model_dump(mode="json")
    finally:
        release.set()
        allow_return.set()
        kernel.shutdown()


def test_stop_wins_over_late_model_error(tmp_path, monkeypatch):
    started, release = Event(), Event()
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                started_event=started, wait_event=release, error=RuntimeError("fail")
            )
        ]
    )
    kernel, bus, sid = _kernel(tmp_path, model)
    terminal = _watch_terminal(bus, monkeypatch)
    try:
        tid = _send(kernel, sid)
        _wait(started)
        _steer(kernel, sid, tid, "steer", "只看滨江")
        kernel.stop_task(
            "default", sid, task_id=tid, history_generation=0, client_request_id="stop"
        )
        release.set()
        _wait(terminal)
        view = kernel.get_session_view("default", sid)
        assert view.active_task is None
        assert [(item.status, item.text) for item in view.inbox_items] == [
            ("cancelled", "只看滨江")
        ]
        task = _task_row(tmp_path / "race.db", tid)
        assert task["status"] == "stopped" and task["error_code"] == "cancelled"
        assert not any(message.kind == "steer" for message in view.messages)
    finally:
        release.set()
        kernel.shutdown()


def test_terminal_failure_rolls_back_inbox_cancellation_with_task_update(tmp_path):
    runners = []
    kernel, _bus, sid = _kernel(
        tmp_path, ScriptedModelProvider(), dispatcher=runners.append
    )
    db_path = tmp_path / "race.db"
    try:
        tid = _send(kernel, sid)
        _steer(kernel, sid, tid, "steer", "保留原文")
        with closing(sqlite3.connect(db_path)) as connection:
            connection.execute(
                """CREATE TRIGGER fail_terminal BEFORE UPDATE OF status ON tasks
                WHEN NEW.status='failed' BEGIN SELECT RAISE(ABORT, 'terminal failure'); END"""
            )
            connection.commit()
        with pytest.raises(sqlite3.IntegrityError, match="terminal failure"):
            storage.finish_task_terminal(
                kernel._db_settings,
                scope_id="default",
                session_id=sid,
                task_id=tid,
                status="failed",
                error_code="model_error",
            )
        view = kernel.get_session_view("default", sid)
        assert view.active_task is not None and view.active_task.status == "running"
        assert [(item.status, item.text) for item in view.inbox_items] == [
            ("queued", "保留原文")
        ]
        with closing(sqlite3.connect(db_path)) as connection:
            connection.execute("DROP TRIGGER fail_terminal")
            connection.commit()
        finished = storage.finish_task_terminal(
            kernel._db_settings,
            scope_id="default",
            session_id=sid,
            task_id=tid,
            status="failed",
            error_code="model_error",
        )
        assert finished is not None
        assert [(item.status, item.text) for item in finished.inbox_items] == [
            ("cancelled", "保留原文")
        ]
    finally:
        kernel.shutdown()


def test_truncated_reply_cancels_queued_steering(tmp_path, monkeypatch):
    started, release = Event(), Event()
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                chunks=("不完整",),
                stop_reason="length",
                started_event=started,
                wait_event=release,
            )
        ]
    )
    kernel, bus, sid = _kernel(tmp_path, model)
    terminal = _watch_terminal(bus, monkeypatch)
    try:
        tid = _send(kernel, sid)
        _wait(started)
        _steer(kernel, sid, tid, "steer", "只看滨江")
        release.set()
        _wait(terminal)
        view = kernel.get_session_view("default", sid)
        assert view.active_task is None
        assert [(item.status, item.text) for item in view.inbox_items] == [
            ("cancelled", "只看滨江")
        ]
        assert view.messages[-1].truncated
        events = _events(bus, sid)
        inbox_events = [
            event["payload"]["inbox_item"]
            for event in events
            if event["type"] == "inbox.updated"
        ]
        assert [item["status"] for item in inbox_events] == ["queued", "cancelled"]
        assert inbox_events[-1] == view.inbox_items[0].model_dump(mode="json")
        assert _task_row(tmp_path / "race.db", tid)["error_code"] == "output_truncated"
    finally:
        release.set()
        kernel.shutdown()


def test_step_limit_reply_continues_when_steering_arrives(tmp_path, monkeypatch):
    started, release, resumed = Event(), Event(), Event()
    call = ToolCallBlock(id="call", name="unknown", arguments={})
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(tool_calls=(call,), stop_reason="tool_use"),
            ScriptedStep(
                tool_calls=(call,),
                stop_reason="tool_use",
                started_event=started,
                wait_event=release,
            ),
            ScriptedStep(chunks=("按引导回复",), started_event=resumed),
        ]
    )
    kernel, bus, sid = _kernel(tmp_path, model, max_tool_steps=1)
    terminal = _watch_terminal(bus, monkeypatch)
    try:
        tid = _send(kernel, sid)
        _wait(started)
        _steer(kernel, sid, tid, "steer", "只看滨江")
        _steer(kernel, sid, tid, "steer-2", "按租金排序")
        release.set()
        _wait(resumed)
        _wait(terminal)
        view = kernel.get_session_view("default", sid)
        assert view.active_task is None
        assert [item.status for item in view.inbox_items] == ["consumed", "consumed"]
        assert [message.kind for message in view.messages][-3:] == [
            "steer",
            "steer",
            "assistant",
        ]
        assert [
            block.text
            for message in view.messages
            if message.kind == "steer"
            for block in message.content
            if block.type == "text"
        ] == ["只看滨江", "按租金排序"]
        assert _task_row(tmp_path / "race.db", tid)["status"] == "completed"
    finally:
        release.set()
        kernel.shutdown()


@pytest.mark.parametrize("first", ["steering", "completion"])
def test_final_reply_and_steering_serialize_on_session_lock(
    tmp_path, monkeypatch, first
):
    started, finish = Event(), Event()
    next_started, next_finish = Event(), Event()
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                chunks=("第一次回复",), started_event=started, wait_event=finish
            ),
            ScriptedStep(
                chunks=("按引导回复",),
                started_event=next_started,
                wait_event=next_finish,
            ),
        ]
    )
    kernel, bus, sid = _kernel(tmp_path, model)
    terminal = _watch_terminal(bus, monkeypatch)
    locked, release_lock, contender = Event(), Event(), Event()
    lock_session = storage._lock_session_row
    commit = storage.commit_final_reply_and_check_inbox
    submit = storage.submit_steering
    armed = Event()

    def gated_lock(cursor, scope_id, session_id):
        row = lock_session(cursor, scope_id, session_id)
        name = current_thread().name
        owner = (
            name.startswith("steering")
            if first == "steering"
            else name.startswith("v2-agent-kernel")
        )
        if armed.is_set() and owner and not locked.is_set():
            locked.set()
            _wait(release_lock)
        return row

    def gated_commit(*args, **kwargs):
        if first == "steering":
            contender.set()
        return commit(*args, **kwargs)

    def gated_submit(*args, **kwargs):
        if first == "completion":
            contender.set()
        return submit(*args, **kwargs)

    monkeypatch.setattr(storage, "_lock_session_row", gated_lock)
    monkeypatch.setattr(storage, "commit_final_reply_and_check_inbox", gated_commit)
    monkeypatch.setattr(storage, "submit_steering", gated_submit)
    try:
        tid = _send(kernel, sid)
        _wait(started)
        with closing(sqlite3.connect(tmp_path / "race.db")) as connection:
            connection.execute("UPDATE tasks SET step_count=4 WHERE id=?", (tid,))
            connection.commit()
        armed.set()
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="steering") as pool:
            if first == "steering":
                future = pool.submit(_steer, kernel, sid, tid, "s1", "只看滨江")
                _wait(locked)
                finish.set()
            else:
                finish.set()
                _wait(locked)
                future = pool.submit(_steer, kernel, sid, tid, "s1", "只看滨江")
            try:
                _wait(contender)
            finally:
                release_lock.set()
            if first == "steering":
                assert future.result(timeout=TIMEOUT).inbox_item.status == "queued"
                _wait(next_started)
                view = kernel.get_session_view("default", sid)
                assert view.active_task is not None and view.active_task.step_count == 0
                assert [item.status for item in view.inbox_items] == ["consumed"]
                assert [message.kind for message in view.messages] == [
                    "prompt",
                    "assistant",
                    "steer",
                ]
                next_finish.set()
            else:
                with pytest.raises(KernelCommandError) as error:
                    future.result(timeout=TIMEOUT)
                assert error.value.code == "task_not_running"
        _wait(terminal)
        view = kernel.get_session_view("default", sid)
        assert view.active_task is None
        assert not any(item.status == "queued" for item in view.inbox_items)
        assert _task_row(tmp_path / "race.db", tid)["status"] == "completed"
        if first == "completion":
            assert not view.inbox_items
            assert [message.kind for message in view.messages] == [
                "prompt",
                "assistant",
            ]
    finally:
        release_lock.set()
        finish.set()
        next_finish.set()
        kernel.shutdown()
