"""End-to-end HTTP + SSE + isolated DB tests for V2 sessions (#62)."""

import asyncio
import json
import socket
import sqlite3
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from threading import Barrier, Event, Lock, Thread
from time import monotonic, sleep
from unittest.mock import Mock

import httpx
import pymysql
import pytest
import uvicorn
from fastapi import Request
from fastapi.testclient import TestClient

from app import db, v2_main
from app.agent_core import SessionEventBus
from app.api import v2_sessions
from app.api.v2_session_events import create_session_event_stream_response
from app.llm import (
    ImageBlock,
    ModelProtocolError,
    ModelRequest,
    ModelResponse,
    ModelStreamEvent,
    ResponseCompletedEvent,
    TextBlock,
    TokenUsage,
)
from app.rental import workspaces
from app.rental_agent import workspaces as v2_workspaces
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.vectors import V2VectorSettings
from app.v2_main import create_v2_app
from tests.support.scripted_model import ScriptedModelProvider, ScriptedStep
from tests.support.v2_test_app import create_offline_test_app

TINY_PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="


def _wait_until(predicate, timeout: float = 3.0) -> None:
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        if predicate():
            return
        sleep(0.01)
    raise AssertionError("Timed out waiting for condition")


def _parse_sse_events(text: str) -> list[dict]:
    events: list[dict] = []
    for block in text.strip().split("\n\n"):
        if not block or block.startswith(":"):
            continue
        event_id = None
        event_name = None
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("id: "):
                event_id = line[4:]
            elif line.startswith("event: "):
                event_name = line[7:]
            elif line.startswith("data: "):
                data_lines.append(line[6:])
        if data_lines:
            events.append(
                {
                    "id": event_id,
                    "event": event_name,
                    "data": json.loads("\n".join(data_lines)),
                }
            )
    return events


def _settings(tmp_path, name: str = "v2-sessions.db"):
    return (
        V2DatabaseSettings(_env_file=None, sqlite_path=str(tmp_path / name)),
        V2VectorSettings(_env_file=None, chroma_path=str(tmp_path / "chroma_v2")),
    )


def test_sse_idle_stream_sends_heartbeat_within_client_deadline():
    async def run():
        bus = SessionEventBus()
        scope = {"type": "http", "headers": []}

        async def receive():
            await asyncio.Event().wait()
            return {"type": "http.disconnect"}

        response = create_session_event_stream_response(
            Request(scope, receive),
            event_bus=bus,
            session_id="s",
            history_generation=0,
            buffer_instance_id=None,
            after_seq=None,
            keepalive_seconds=15,
        )
        try:
            assert await asyncio.wait_for(anext(response.body_iterator), 4.5) == (
                ": keepalive\n\n"
            )
        finally:
            await response.body_iterator.aclose()
        assert not bus._sessions["s"].subscribers

    asyncio.run(run())


def test_sse_disconnect_unsubscribes_without_affecting_active_subscriber(monkeypatch):
    async def run():
        bus = SessionEventBus()
        unsubscribe = Mock(wraps=bus.unsubscribe)
        monkeypatch.setattr(bus, "unsubscribe", unsubscribe)

        async def disconnect_stream():
            scope = {
                "type": "http",
                "headers": [],
                "asgi": {"spec_version": "2.3"},
                "v2_events_shutdown_event": asyncio.Event(),
            }

            async def receive():
                await asyncio.sleep(0.03)
                return {"type": "http.disconnect"}

            async def send(message):
                pass

            response = create_session_event_stream_response(
                Request(scope, receive),
                event_bus=bus,
                session_id="s",
                history_generation=0,
                buffer_instance_id=None,
                after_seq=None,
                keepalive_seconds=30,
            )
            await asyncio.wait_for(response(scope, receive, send), 1)

        counts = []
        initial_tasks = asyncio.all_tasks()
        for _ in range(3):
            await disconnect_stream()
            counts.append(len(bus._sessions["s"].subscribers))
            assert asyncio.all_tasks() == initial_tasks
        assert counts == [0, 0, 0]
        assert unsubscribe.call_count == 3

        _, active = bus.subscribe("s")
        try:
            await disconnect_stream()
            assert len(bus._sessions["s"].subscribers) == 1
            event = bus.publish("s", 0, "task.updated", {"status": "running"})
            assert await asyncio.wait_for(active.queue.get(), 1) == event
        finally:
            bus.unsubscribe("s", active)
        assert not bus._sessions["s"].subscribers

    asyncio.run(run())


def test_sse_external_cancellation_propagates_and_cleans_up(monkeypatch):
    async def run():
        bus = SessionEventBus()
        subscribed = asyncio.Event()
        subscribe = bus.subscribe

        def track_subscribe(*args, **kwargs):
            result = subscribe(*args, **kwargs)
            subscribed.set()
            return result

        monkeypatch.setattr(bus, "subscribe", track_subscribe)
        scope = {
            "type": "http",
            "headers": [],
            "asgi": {"spec_version": "2.3"},
            "v2_events_shutdown_event": asyncio.Event(),
        }

        async def receive():
            await asyncio.Event().wait()
            return {"type": "http.disconnect"}

        async def send(message):
            pass

        response = create_session_event_stream_response(
            Request(scope, receive),
            event_bus=bus,
            session_id="s",
            history_generation=0,
            buffer_instance_id=None,
            after_seq=None,
            keepalive_seconds=30,
        )
        initial_tasks = asyncio.all_tasks()
        stream = asyncio.create_task(response(scope, receive, send))
        await asyncio.wait_for(subscribed.wait(), 1)
        stream.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stream
        assert stream.cancelled()
        assert not bus._sessions["s"].subscribers
        assert asyncio.all_tasks() == initial_tasks

    asyncio.run(run())


def test_unconfigured_model_returns_503_before_any_persistence(tmp_path, monkeypatch):
    monkeypatch.setenv("RENT_AGENT_MODE", "demo")
    db_settings, vec_settings = _settings(tmp_path)
    with TestClient(
        create_v2_app(db_settings=db_settings, vector_settings=vec_settings)
    ) as client:
        status = client.get("/api/v2/status").json()
        assert status["model_configured"] is False
        assert status["model_config_hint"]

        created = client.post(
            "/api/workspaces/default/sessions", json={"title": "无模型"}
        )
        assert created.status_code == 201
        sid = created.json()["id"]

        resp = client.post(
            f"/api/workspaces/default/sessions/{sid}/messages",
            json={
                "client_request_id": "req_no_model",
                "history_generation": 0,
                "text": "帮我找房",
            },
        )
        assert resp.status_code == 503
        assert resp.headers["Cache-Control"] == "no-store"
        assert resp.json()["detail"]["code"] == "model_not_configured"

        # No tasks or messages may have been written.
        with closing(sqlite3.connect(tmp_path / "v2-sessions.db")) as conn:
            assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone() == (0,)
            assert conn.execute("SELECT COUNT(*) FROM messages").fetchone() == (0,)


@contextmanager
def _run_loopback_server(app):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="error",
        timeout_graceful_shutdown=2,
    )
    server = uvicorn.Server(config)
    thread = Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = monotonic() + 5.0
        while not server.started:
            if not thread.is_alive():
                raise RuntimeError("Loopback uvicorn test server exited early")
            if monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for loopback uvicorn server")
            sleep(0.01)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


@pytest.mark.anyio
async def test_http_sse_streaming_snapshot_no_gap_restart_and_privacy(tmp_path):
    db_settings, vec_settings = _settings(tmp_path, "v2-stream.db")
    gate = Event()
    started = Event()
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                chunks=("滨江", "一居室", "你看哪天方便？"),
                started_event=started,
                wait_event=gate,
                usage=TokenUsage(input_tokens=80, output_tokens=15, total_tokens=95),
            )
        ]
    )
    bus = SessionEventBus(max_buffer_size=64)
    app = create_v2_app(
        db_settings=db_settings,
        vector_settings=vec_settings,
        model_provider=model,
        event_bus=bus,
        keepalive_seconds=5.0,
    )

    with _run_loopback_server(app) as base_url:
        async with httpx.AsyncClient(
            base_url=base_url, timeout=httpx.Timeout(5.0, read=5.0)
        ) as client:
            status = (await client.get("/api/v2/status")).json()
            assert status["model_configured"] is True
            assert [m["version"] for m in status["migrations"]] == [1, 2, 3, 4, 5, 6]

            sess_resp = await client.post(
                "/api/workspaces/default/sessions", json={"title": "流式对话"}
            )
            assert sess_resp.status_code == 201
            sid = sess_resp.json()["id"]

            # Take initial snapshot BEFORE submitting message (cursor seq = 0).
            snap = (await client.get(f"/api/workspaces/default/sessions/{sid}")).json()
            cursor = snap["event_cursor"]
            assert cursor["buffer_instance_id"] == bus.buffer_instance_id
            assert cursor["seq"] == 0

            # Submit message with image attachment; returns 202 immediately while model waits on gate.
            send_resp = await client.post(
                f"/api/workspaces/default/sessions/{sid}/messages",
                json={
                    "client_request_id": "req_stream_1",
                    "history_generation": 0,
                    "text": "看看户型图",
                    "attachments": [
                        {
                            "filename": "floor.png",
                            "mime_type": "image/png",
                            "data_base64": TINY_PNG_B64,
                        }
                    ],
                },
            )
            assert send_resp.status_code == 202
            send_body = send_resp.json()
            assert send_body["deduplicated"] is False
            assert send_body["task"]["status"] == "running"
            assert started.wait(timeout=2)

            # Idempotent retry while running returns 200 deduplicated without invoking model twice.
            dup_resp = await client.post(
                f"/api/workspaces/default/sessions/{sid}/messages",
                json={
                    "client_request_id": "req_stream_1",
                    "history_generation": 0,
                    "text": "看看户型图",
                    "attachments": [
                        {
                            "filename": "floor.png",
                            "mime_type": "image/png",
                            "data_base64": TINY_PNG_B64,
                        }
                    ],
                },
            )
            assert dup_resp.status_code == 200
            assert dup_resp.json()["deduplicated"] is True
            assert dup_resp.json()["task"]["id"] == send_body["task"]["id"]

            # Same request id with different text -> 409 request_id_conflict.
            diff_resp = await client.post(
                f"/api/workspaces/default/sessions/{sid}/messages",
                json={
                    "client_request_id": "req_stream_1",
                    "history_generation": 0,
                    "text": "换了文本",
                },
            )
            assert diff_resp.status_code == 409
            assert diff_resp.json()["detail"]["code"] == "request_id_conflict"

            # Different request id while active task running -> 409 active_task_exists.
            busy_resp = await client.post(
                f"/api/workspaces/default/sessions/{sid}/messages",
                json={
                    "client_request_id": "req_stream_2",
                    "history_generation": 0,
                    "text": "抢占测试",
                },
            )
            assert busy_resp.status_code == 409
            assert busy_resp.json()["detail"]["code"] == "active_task_exists"

            # Subscribe using the snapshot cursor taken BEFORE submit_message -> must replay zero-gap!
            gate.set()
            collected_chunks: list[str] = []
            async with client.stream(
                "GET",
                f"/api/workspaces/default/sessions/{sid}/events",
                params={
                    "buffer_instance_id": cursor["buffer_instance_id"],
                    "after_seq": cursor["seq"],
                },
            ) as stream:
                assert stream.status_code == 200
                assert stream.headers["content-type"].startswith("text/event-stream")
                async for line in stream.aiter_lines():
                    collected_chunks.append(line + "\n")
                    if (
                        '"status":"completed"' in line
                        or '"status": "completed"' in line
                    ):
                        break

            events = _parse_sse_events("".join(collected_chunks))
            types = [e["event"] for e in events]
            assert "task.updated" in types
            assert types.count("message.delta") == 3
            assert types.count("message.committed") == 2

            # Verify temporary delta ID is replaced by real DB message ID.
            delta_events = [e for e in events if e["event"] == "message.delta"]
            temp_id = delta_events[0]["data"]["payload"]["temp_message_id"]
            assert "".join(e["data"]["payload"]["delta"] for e in delta_events) == (
                "滨江一居室你看哪天方便？"
            )
            committed_assistant = [
                e for e in events if e["event"] == "message.committed"
            ][-1]
            assert (
                committed_assistant["data"]["payload"]["replaces_temp_message_id"]
                == temp_id
            )
            committed_msg = committed_assistant["data"]["payload"]["message"]
            assert isinstance(committed_msg["id"], int)
            assert committed_msg["content"] == [
                {"type": "text", "text": "滨江一居室你看哪天方便？"}
            ]
            # Every event id uses "{buffer_instance_id}:{seq}".
            for ev in events:
                assert (
                    ev["id"]
                    == f"{ev['data']['buffer_instance_id']}:{ev['data']['seq']}"
                )

            # Verify image binary never persisted in DB or returned in SessionView.
            assert TINY_PNG_B64.encode() not in (tmp_path / "v2-stream.db").read_bytes()
            after_view = (
                await client.get(f"/api/workspaces/default/sessions/{sid}")
            ).json()
            assert after_view["active_task"] is None
            assert TINY_PNG_B64 not in json.dumps(after_view)
            assert after_view["messages"][0]["attachments"][0]["placeholder"] == (
                "[附带 1 张图片：floor.png]"
            )
            assert after_view["messages"][1]["id"] == committed_msg["id"]
            assert model.call_count == 1

    # Restart app against the same DB and verify message persistence and new buffer_instance_id sync_required.
    app2 = create_v2_app(db_settings=db_settings, vector_settings=vec_settings)
    with _run_loopback_server(app2) as base_url2:
        async with httpx.AsyncClient(
            base_url=base_url2, timeout=httpx.Timeout(5.0, read=5.0)
        ) as client2:
            reloaded = (
                await client2.get(f"/api/workspaces/default/sessions/{sid}")
            ).json()
            assert (
                reloaded["event_cursor"]["buffer_instance_id"] != bus.buffer_instance_id
            )
            assert [m["id"] for m in reloaded["messages"]] == [
                after_view["messages"][0]["id"],
                after_view["messages"][1]["id"],
            ]
            async with client2.stream(
                "GET",
                f"/api/workspaces/default/sessions/{sid}/events",
                headers={"Last-Event-ID": f"{bus.buffer_instance_id}:5"},
            ) as stream2:
                lines = []
                async for line in stream2.aiter_lines():
                    lines.append(line + "\n")
                    if line == "":
                        break
            sync_events = _parse_sse_events("".join(lines))
            assert sync_events[0]["event"] == "sync_required"
            assert sync_events[0]["id"] is None


@pytest.mark.anyio
async def test_http_sse_replays_an_approval_created_after_snapshot(tmp_path):
    app, temp_dir = create_offline_test_app(
        scenario="approvals",
        delay_ms=0,
        db_path=tmp_path / "sse-approval.db",
        chroma_path=tmp_path / "sse-approval-chroma",
    )
    assert temp_dir is None
    with _run_loopback_server(app) as base_url:
        async with httpx.AsyncClient(
            base_url=base_url, timeout=httpx.Timeout(5.0, read=5.0)
        ) as client:
            session = (
                await client.post("/api/workspaces/default/sessions", json={})
            ).json()
            sid = session["id"]
            snapshot = (
                await client.get(f"/api/workspaces/default/sessions/{sid}")
            ).json()
            cursor = snapshot["event_cursor"]

            accepted = await client.post(
                f"/api/workspaces/default/sessions/{sid}/messages",
                json={
                    "client_request_id": "req_approval_after_snapshot",
                    "history_generation": 0,
                    "text": "[budget] 将预算改到 4000 元",
                },
            )
            assert accepted.status_code == 202

            lines: list[str] = []
            async with client.stream(
                "GET",
                f"/api/workspaces/default/sessions/{sid}/events",
                params={
                    "buffer_instance_id": cursor["buffer_instance_id"],
                    "after_seq": cursor["seq"],
                },
            ) as stream:
                assert stream.status_code == 200
                async for line in stream.aiter_lines():
                    lines.append(line + "\n")
                    if line == "" and any(
                        item == "event: approval.updated\n" for item in lines
                    ):
                        break

            events = _parse_sse_events("".join(lines))
            approval_events = [
                event
                for event in events
                if event["event"] == "approval.updated"
                and event["data"]["payload"]["approval"]["status"] == "pending"
            ]
            assert len(approval_events) == 1
            assert approval_events[0]["id"] is not None
            assert approval_events[0]["data"]["payload"]["approval"]["id"]


@pytest.mark.anyio
async def test_http_sse_expired_cursor_requires_snapshot_without_advancing_id(tmp_path):
    db_settings, vec_settings = _settings(tmp_path, "v2-sse-expired.db")
    bus = SessionEventBus(max_buffer_size=1)
    app = create_v2_app(
        db_settings=db_settings,
        vector_settings=vec_settings,
        event_bus=bus,
        keepalive_seconds=5.0,
    )
    with _run_loopback_server(app) as base_url:
        async with httpx.AsyncClient(
            base_url=base_url, timeout=httpx.Timeout(5.0, read=5.0)
        ) as client:
            sid = (
                await client.post("/api/workspaces/default/sessions", json={})
            ).json()["id"]
            snapshot = (
                await client.get(f"/api/workspaces/default/sessions/{sid}")
            ).json()
            old_cursor = snapshot["event_cursor"]
            bus.publish(sid, 0, "message.delta", {"delta": "一"})
            bus.publish(sid, 0, "message.delta", {"delta": "二"})

            lines: list[str] = []
            async with client.stream(
                "GET",
                f"/api/workspaces/default/sessions/{sid}/events",
                params={
                    "buffer_instance_id": old_cursor["buffer_instance_id"],
                    "after_seq": old_cursor["seq"],
                },
            ) as stream:
                async for line in stream.aiter_lines():
                    lines.append(line + "\n")
                    if line == "" and any(
                        item == "event: sync_required\n" for item in lines
                    ):
                        break

            events = _parse_sse_events("".join(lines))
            assert len(events) == 1
            assert events[0]["event"] == "sync_required"
            assert events[0]["data"]["payload"]["reason"] == "cursor_expired"
            assert events[0]["id"] is None


def test_http_validation_strips_base64_and_model_error_cleans_up(tmp_path):
    db_settings, vec_settings = _settings(tmp_path, "v2-err.db")
    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                chunks=("先说一半",),
                error=ModelProtocolError("rate_limited", "模型服务繁忙"),
                error_after_chunks=1,
            )
        ]
    )
    with TestClient(
        create_v2_app(
            db_settings=db_settings,
            vector_settings=vec_settings,
            model_provider=model,
        )
    ) as client:
        sid = client.post("/api/workspaces/default/sessions", json={}).json()["id"]

        # Invalid mime_type with base64 must NOT echo input back in 422.
        bad = client.post(
            f"/api/workspaces/default/sessions/{sid}/messages",
            json={
                "client_request_id": "req_bad",
                "history_generation": 0,
                "text": "坏附件",
                "attachments": [
                    {
                        "filename": "x.txt",
                        "mime_type": "text/plain",
                        "data_base64": TINY_PNG_B64,
                    }
                ],
            },
        )
        assert bad.status_code == 422
        assert TINY_PNG_B64 not in bad.text

        # Model error cleans up active_task and unlocks session.
        sent = client.post(
            f"/api/workspaces/default/sessions/{sid}/messages",
            json={
                "client_request_id": "req_err_1",
                "history_generation": 0,
                "text": "触发异常",
            },
        )
        assert sent.status_code == 202
        _wait_until(
            lambda: (
                client.get(f"/api/workspaces/default/sessions/{sid}").json()[
                    "active_task"
                ]
                is None
            )
        )
        view = client.get(f"/api/workspaces/default/sessions/{sid}").json()
        assert len(view["messages"]) == 1  # only user prompt, no broken partial reply


def test_workspace_session_stats_and_same_tx_cascade_delete_rollback(tmp_path):
    db_settings, vec_settings = _settings(tmp_path, "v2-ws-cascade.db")
    model = ScriptedModelProvider(steps=[ScriptedStep(chunks=("好了",))])
    with TestClient(
        create_v2_app(
            db_settings=db_settings,
            vector_settings=vec_settings,
            model_provider=model,
        )
    ) as client:
        ws = client.post("/api/workspaces", json={"name": "级联测试区"}).json()
        ws_id = ws["id"]
        s1 = client.post(
            f"/api/workspaces/{ws_id}/sessions", json={"title": "会话一"}
        ).json()
        s2 = client.post(
            f"/api/workspaces/{ws_id}/sessions", json={"title": "会话二"}
        ).json()
        assert (
            client.delete(f"/api/workspaces/{ws_id}/sessions/{s2['id']}").status_code
            == 200
        )

        client.post(
            f"/api/workspaces/{ws_id}/sessions/{s1['id']}/messages",
            json={
                "client_request_id": "req_ws_1",
                "history_generation": 0,
                "text": "你好",
            },
        )
        _wait_until(
            lambda: (
                client.get(f"/api/workspaces/{ws_id}/sessions/{s1['id']}").json()[
                    "active_task"
                ]
                is None
            )
        )

        # Seed one pending approval, one inbox item, one compaction row.
        with (
            db.use_database_settings(
                db_settings.to_database_settings(), reject_v1=True
            ),
            db.connect() as conn,
            conn.cursor() as cursor,
        ):
            cursor.execute(
                """
                INSERT INTO approvals (
                    id, session_id, scope_id, task_id, tool_call_id, tool_name,
                    title, summary, arguments_json, status, boot_id, created_at
                ) VALUES ('appr_1', %s, %s, 't_1', 'c_1', 'save', '保存', '说明', '{}', 'pending', 'b1', UTC_TIMESTAMP(6))
                """,
                (s1["id"], ws_id),
            )
            cursor.execute(
                """
                INSERT INTO inbox (
                    session_id, task_id, client_request_id, text, status, created_at
                ) VALUES (%s, 't_1', 'steer_1', '只看滨江', 'queued', UTC_TIMESTAMP(6))
                """,
                (s1["id"],),
            )
            cursor.execute(
                """
                INSERT INTO compactions (
                    session_id, first_kept_message_id, summary_text, usage_json, created_at
                ) VALUES (%s, 1, '摘要内容', '{"input_tokens":10,"output_tokens":5,"total_tokens":15}', UTC_TIMESTAMP(6))
                """,
                (s1["id"],),
            )
            conn.commit()

        by_id = {w["id"]: w for w in client.get("/api/workspaces").json()}
        assert by_id[ws_id]["session_count"] == 1  # archived excluded
        assert by_id[ws_id]["pending_count"] == 1

        # Inject trigger failure on workspaces delete -> all 6 kernel tables must roll back!
        with closing(sqlite3.connect(tmp_path / "v2-ws-cascade.db")) as conn:
            conn.execute(
                """
                CREATE TRIGGER fail_ws_cascade
                BEFORE DELETE ON workspaces
                BEGIN
                    SELECT RAISE(ABORT, 'cascade rollback probe');
                END
                """
            )
            conn.commit()

        failed_delete = client.delete(f"/api/workspaces/{ws_id}")
        assert failed_delete.status_code == 503
        assert failed_delete.json()["detail"]["code"] == "database_unavailable"

        with closing(sqlite3.connect(tmp_path / "v2-ws-cascade.db")) as conn:
            assert (
                conn.execute(
                    "SELECT COUNT(*) FROM workspaces WHERE id = ?", (ws_id,)
                ).fetchone()[0]
                == 1
            )
            for table, col in (
                ("sessions", "scope_id"),
                ("approvals", "scope_id"),
            ):
                assert (
                    conn.execute(
                        f"SELECT COUNT(*) FROM {table} WHERE {col} = ?", (ws_id,)
                    ).fetchone()[0]
                    >= 1
                )
            for table in ("tasks", "messages", "inbox", "compactions"):
                assert (
                    conn.execute(
                        f"SELECT COUNT(*) FROM {table} WHERE session_id IN (?, ?)",
                        (s1["id"], s2["id"]),
                    ).fetchone()[0]
                    >= 1
                )
            conn.execute("DROP TRIGGER fail_ws_cascade")
            conn.commit()

        # Now delete succeeds and removes all 6 kernel tables for this workspace.
        assert client.delete(f"/api/workspaces/{ws_id}").status_code == 200
        with closing(sqlite3.connect(tmp_path / "v2-ws-cascade.db")) as conn:
            for table in ("sessions", "approvals"):
                assert (
                    conn.execute(
                        f"SELECT COUNT(*) FROM {table} WHERE scope_id = ?", (ws_id,)
                    ).fetchone()[0]
                    == 0
                )
            for table in ("tasks", "messages", "inbox", "compactions"):
                assert (
                    conn.execute(
                        f"SELECT COUNT(*) FROM {table} WHERE session_id IN (?, ?)",
                        (s1["id"], s2["id"]),
                    ).fetchone()[0]
                    == 0
                )


def test_create_session_race_with_workspace_delete_leaves_no_orphan(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "v2-orphan-race.db"
    db_settings, vec_settings = _settings(tmp_path, "v2-orphan-race.db")
    app = create_v2_app(db_settings=db_settings, vector_settings=vec_settings)

    with TestClient(app) as client:
        # Interleaving 1: delete_workspace fires right after create_session verifies workspace.
        ws1_id = client.post("/api/workspaces", json={"name": "竞态区1"}).json()["id"]
        real_require = workspaces.require_workspace
        delete_started = Event()
        delete_done = Event()
        delete_errors: list[Exception] = []
        hook_active = True

        def hooked_require(cursor, workspace_id, *, lock=None):
            nonlocal hook_active
            row = real_require(cursor, workspace_id, lock=lock)
            if hook_active and workspace_id == ws1_id:
                hook_active = False

                def run_delete():
                    delete_started.set()
                    try:
                        with db.use_database_settings(
                            db_settings.to_database_settings(), reject_v1=True
                        ):
                            v2_workspaces.delete_workspace(
                                ws1_id, chroma_path=tmp_path / "chroma_v2"
                            )
                    except Exception as exc:
                        delete_errors.append(exc)
                    finally:
                        delete_done.set()

                Thread(target=run_delete, daemon=True).start()
                assert delete_started.wait(timeout=2)
                # Give delete_workspace a moment: if create_session does not hold the lock,
                # delete_workspace will finish before INSERT INTO sessions and leave an orphan.
                delete_done.wait(timeout=0.15)
            return row

        monkeypatch.setattr(workspaces, "require_workspace", hooked_require)
        resp = client.post(
            f"/api/workspaces/{ws1_id}/sessions", json={"title": "不应成孤儿"}
        )
        assert delete_done.wait(timeout=5)
        assert not delete_errors
        assert resp.status_code == 201

        with closing(sqlite3.connect(db_path)) as conn:
            ws_count = conn.execute(
                "SELECT COUNT(*) FROM workspaces WHERE id = ?", (ws1_id,)
            ).fetchone()[0]
            sess_count = conn.execute(
                "SELECT COUNT(*) FROM sessions WHERE scope_id = ?", (ws1_id,)
            ).fetchone()[0]
        assert ws_count == 0
        assert sess_count == 0

        # Interleaving 2: delete_workspace holds lock first; concurrent create_session gets 404.
        monkeypatch.setattr(workspaces, "require_workspace", real_require)
        ws2_id = client.post("/api/workspaces", json={"name": "竞态区2"}).json()["id"]
        in_delete = Event()
        release_delete = Event()

        def wait_for_delete_release(_cur, _wid) -> None:
            in_delete.set()
            release_delete.wait(timeout=3)

        def hold_delete():
            with db.use_database_settings(
                db_settings.to_database_settings(), reject_v1=True
            ):
                v2_workspaces.delete_workspace(
                    ws2_id,
                    chroma_path=tmp_path / "chroma_v2",
                    before_workspace_delete=wait_for_delete_release,
                )

        del_thread = Thread(target=hold_delete, daemon=True)
        del_thread.start()
        assert in_delete.wait(timeout=2)

        create_holder: list = []

        def run_create():
            create_holder.append(
                client.post(
                    f"/api/workspaces/{ws2_id}/sessions", json={"title": "迟到创建"}
                )
            )

        create_thread = Thread(target=run_create, daemon=True)
        create_thread.start()
        sleep(0.1)
        release_delete.set()
        del_thread.join(timeout=5)
        create_thread.join(timeout=5)

        assert len(create_holder) == 1
        assert create_holder[0].status_code == 404
        assert create_holder[0].json()["detail"]["code"] == "workspace_not_found"
        with closing(sqlite3.connect(db_path)) as conn:
            assert (
                conn.execute(
                    "SELECT COUNT(*) FROM sessions WHERE scope_id = ?", (ws2_id,)
                ).fetchone()[0]
                == 0
            )


@pytest.mark.anyio
async def test_sse_stream_offloads_sync_db_and_concurrent_kernel_init_is_singleton(
    tmp_path, monkeypatch
):
    db_settings, vec_settings = _settings(tmp_path, "v2-sse-pool.db")
    real_require_ws = v2_sessions._require_workspace_exists
    in_sse_db = Event()
    release_sse_db = Event()
    blocked_once = False

    def blocking_require_ws(workspace_id: str) -> None:
        nonlocal blocked_once
        if not blocked_once:
            blocked_once = True
            in_sse_db.set()
            assert release_sse_db.wait(timeout=3.0)
        real_require_ws(workspace_id)

    app = create_v2_app(
        db_settings=db_settings,
        vector_settings=vec_settings,
        keepalive_seconds=5.0,
    )
    with _run_loopback_server(app) as base_url:
        async with httpx.AsyncClient(
            base_url=base_url, timeout=httpx.Timeout(5.0, read=5.0)
        ) as client:
            sid = (
                await client.post("/api/workspaces/default/sessions", json={})
            ).json()["id"]
            monkeypatch.setattr(
                v2_sessions, "_require_workspace_exists", blocking_require_ws
            )

            async def open_stream():
                async with client.stream(
                    "GET", f"/api/workspaces/default/sessions/{sid}/events"
                ) as resp:
                    return resp.status_code, resp.headers["content-type"]

            stream_task = asyncio.create_task(open_stream())
            try:
                assert await asyncio.to_thread(in_sse_db.wait, 2.0)
                # While SSE sync DB check is blocked, another endpoint must respond immediately.
                t0 = monotonic()
                status_resp = await client.get("/api/v2/status")
                elapsed = monotonic() - t0
                assert status_resp.status_code == 200
                assert elapsed < 1.0
            finally:
                release_sse_db.set()
            code, ctype = await stream_task
            assert code == 200
            assert ctype.startswith("text/event-stream")

    # Concurrent first access to _active_kernel() must construct only one AgentKernel.
    monkeypatch.setattr(v2_sessions, "_require_workspace_exists", real_require_ws)
    real_kernel_cls = v2_main.AgentKernel
    init_count = 0
    init_lock = Lock()

    def slow_kernel_factory(*args, **kwargs):
        nonlocal init_count
        sleep(0.08)
        with init_lock:
            init_count += 1
        return real_kernel_cls(*args, **kwargs)

    monkeypatch.setattr(v2_main, "AgentKernel", slow_kernel_factory)
    db_settings2, vec_settings2 = _settings(tmp_path, "v2-kernel-singleton.db")
    app2 = create_v2_app(db_settings=db_settings2, vector_settings=vec_settings2)
    with _run_loopback_server(app2) as base_url2:
        barrier = Barrier(4)

        def hit_status(_idx: int) -> int:
            barrier.wait(timeout=3)
            with httpx.Client(base_url=base_url2, timeout=5.0) as c:
                return c.get("/api/v2/status").status_code

        with ThreadPoolExecutor(max_workers=4) as pool:
            codes = list(pool.map(hit_status, range(4)))
        assert codes == [200] * 4
        assert init_count == 1


def test_offline_test_app_forces_sqlite_ignoring_mysql_env(tmp_path, monkeypatch):
    monkeypatch.setenv("RENT_V2_DB_BACKEND", "mysql")
    monkeypatch.setenv("RENT_V2_DB_AUTO_INIT", "false")
    monkeypatch.setenv("RENT_V2_DB_HOST", "127.0.0.1")
    monkeypatch.setenv("RENT_V2_DB_PORT", "33999")
    monkeypatch.setenv("RENT_V2_DB_NAME", "should_never_connect_mysql")
    monkeypatch.setenv("RENT_V2_DB_USER", "fake_user")
    monkeypatch.setenv("RENT_V2_DB_PASSWORD", "fake_secret")

    def forbid_mysql(*_args, **_kwargs):
        raise AssertionError("offline test app must never connect to MySQL")

    monkeypatch.setattr(pymysql, "connect", forbid_mysql)

    db_path = tmp_path / "offline-forced.db"
    chroma_path = tmp_path / "offline-chroma"
    app, temp_dir = create_offline_test_app(db_path=db_path, chroma_path=chroma_path)
    assert temp_dir is None
    with TestClient(app) as client:
        status = client.get("/api/v2/status")
        assert status.status_code == 200
        body = status.json()
        assert body["db_backend"] == "sqlite"
        assert body["db_target"] == "offline-forced.db"
        assert [m["version"] for m in body["migrations"]] == [1, 2, 3, 4, 5, 6]
    assert db_path.is_file()


@pytest.mark.anyio
async def test_http_sse_assistant_image_block_redacted_end_to_end(tmp_path):
    db_path = tmp_path / "v2-aimg.db"
    db_settings, vec_settings = _settings(tmp_path, "v2-aimg.db")
    secret_b64 = "c2VjcmV0X2h0dHBfc3NlX2ltYWdlX3BheWxvYWQ="

    class _AssistantImageProvider:
        def __init__(self) -> None:
            self.requests: list[ModelRequest] = []

        def generate(self, request: ModelRequest) -> ModelResponse:
            raise NotImplementedError

        def stream(
            self, request: ModelRequest, *, cancel_event: Event | None = None
        ) -> Iterator[ModelStreamEvent]:
            self.requests.append(request)
            if len(self.requests) == 1:
                yield ResponseCompletedEvent(
                    response=ModelResponse(
                        content=(
                            TextBlock(text="这是房源示意图"),
                            ImageBlock(
                                mime_type="image/png",
                                data_base64=secret_b64,
                                placeholder="[房源示意图]",
                            ),
                        ),
                        stop_reason="stop",
                        usage=TokenUsage(
                            input_tokens=18, output_tokens=9, total_tokens=27
                        ),
                    )
                )
            else:
                yield ResponseCompletedEvent(
                    response=ModelResponse(
                        content=(TextBlock(text="后续答复"),),
                        stop_reason="stop",
                        usage=TokenUsage(
                            input_tokens=24, output_tokens=6, total_tokens=30
                        ),
                    )
                )

    bus = SessionEventBus(max_buffer_size=32)
    provider = _AssistantImageProvider()
    app = create_v2_app(
        db_settings=db_settings,
        vector_settings=vec_settings,
        model_provider=provider,
        event_bus=bus,
        keepalive_seconds=5.0,
    )
    with _run_loopback_server(app) as base_url:
        async with httpx.AsyncClient(
            base_url=base_url, timeout=httpx.Timeout(5.0, read=5.0)
        ) as client:
            sid = (
                await client.post("/api/workspaces/default/sessions", json={})
            ).json()["id"]
            snap = (await client.get(f"/api/workspaces/default/sessions/{sid}")).json()
            cursor = snap["event_cursor"]

            sent = await client.post(
                f"/api/workspaces/default/sessions/{sid}/messages",
                json={
                    "client_request_id": "req_aimg_http_1",
                    "history_generation": 0,
                    "text": "请返回示意图",
                },
            )
            assert sent.status_code == 202

            lines: list[str] = []
            async with client.stream(
                "GET",
                f"/api/workspaces/default/sessions/{sid}/events",
                params={
                    "buffer_instance_id": cursor["buffer_instance_id"],
                    "after_seq": cursor["seq"],
                },
            ) as stream:
                async for line in stream.aiter_lines():
                    lines.append(line + "\n")
                    if (
                        '"status":"completed"' in line
                        or '"status": "completed"' in line
                    ):
                        break
            sse_text = "".join(lines)
            assert secret_b64 not in sse_text
            assert "data_base64" not in sse_text
            assert "[房源示意图]" in sse_text

            # DB bytes and content_json must never contain base64.
            raw_bytes = db_path.read_bytes()
            assert secret_b64.encode() not in raw_bytes
            assert b"data_base64" not in raw_bytes

            # Second turn request must carry placeholder text only.
            sent2 = await client.post(
                f"/api/workspaces/default/sessions/{sid}/messages",
                json={
                    "client_request_id": "req_aimg_http_2",
                    "history_generation": 0,
                    "text": "继续",
                },
            )
            assert sent2.status_code == 202
            deadline = monotonic() + 3.0
            while monotonic() < deadline:
                view2 = (
                    await client.get(f"/api/workspaces/default/sessions/{sid}")
                ).json()
                if view2["active_task"] is None and len(view2["messages"]) == 4:
                    break
                await asyncio.sleep(0.01)
            assert len(provider.requests) == 2
            second_req_json = provider.requests[1].model_dump_json()
            assert secret_b64 not in second_req_json
            assert "data_base64" not in second_req_json
            assert "[房源示意图]" in second_req_json
