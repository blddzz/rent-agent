import asyncio
import base64
import json
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

import httpx
import pytest
from fastapi.testclient import TestClient
from test_sqlite_backend import MANUAL, SLOT
from test_sqlite_backend import database_file as database_file
from test_sqlite_backend import sqlite_client as sqlite_client

from app.agent import service, store
from app.agent.models import TurnAttachment
from app.agent.tool_registry import ReadContext, WriteContext
from app.integrations import knowledge, listing_sources, model
from app.integrations.model_stream import ImageRedactingDeltas
from app.main import app

FIRST_REQUEST = "1".zfill(32)
SECOND_REQUEST = "2".zfill(32)
REPLY = '已找到一套。\n请核对“押金”与"租期" 🏠。'
SEARCH = ("search_listings", {"scope": "workspace"})
MEDIA_TYPE = {"Content-Type": "text/event-stream"}


def create_session(client):
    workspace = client.post(
        "/api/workspaces",
        json={
            "name": "Phase 8",
            "city": "杭州",
            "max_monthly_rent_cny": 4000,
            "lease_months": 6,
        },
    )
    assert workspace.status_code == 201, workspace.text
    path = f"/api/workspaces/{workspace.json()['id']}"
    session = client.post(f"{path}/sessions")
    assert session.status_code == 201, session.text
    return path, f"{path}/sessions/{session.json()['id']}"


def send(client, session, text, request_id=FIRST_REQUEST, *, attachments=()):
    response = client.post(
        f"{session}/turns/stream",
        json={"text": text, "request_id": request_id, "attachments": attachments},
    )
    assert response.status_code == 200, response.text
    events = [
        (name.removeprefix("event: "), json.loads(data.removeprefix("data: ")))
        for name, data in (
            block.splitlines()
            for block in response.text.strip().split("\n\n")
            if not block.startswith(":")
        )
    ]
    # These tests exercise provider deltas and the tool-step stream.
    return [event for event in events if event[1].get("stage") != "task_started"]


def packet(data: dict | str) -> bytes:
    payload = json.dumps(data, ensure_ascii=False) if isinstance(data, dict) else data
    return f"data: {payload}\n\n".encode()


def provider_reply(
    provider, calls, input_tokens=11, output_tokens=3, *, stream=True, text=None
):
    usage = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
    if provider == "responses":
        terminal = {
            "type": "response.completed",
            "response": {
                "output": [
                    {
                        "type": "function_call",
                        "name": name,
                        "arguments": json.dumps(args),
                    }
                    for name, args in calls
                ],
                "usage": usage,
            },
        }
        if text is not None:
            terminal["response"]["output"].append(
                {"type": "message", "content": [{"type": "output_text", "text": text}]}
            )
        if stream:
            return httpx.Response(200, content=packet(terminal), headers=MEDIA_TYPE)
        return httpx.Response(200, json=terminal["response"])
    if provider == "anthropic":
        del usage["total_tokens"]
        return httpx.Response(
            200,
            json={
                "content": (
                    [{"type": "text", "text": text}] if text is not None else []
                )
                + [
                    {"type": "tool_use", "name": name, "input": args}
                    for name, args in calls
                ],
                "usage": usage,
            },
        )
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "message": {
                        "content": text,
                        "tool_calls": [
                            {"function": {"name": name, "arguments": json.dumps(args)}}
                            for name, args in calls
                        ],
                    }
                }
            ],
            "usage": {
                "prompt_tokens": input_tokens,
                "completion_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            },
        },
    )


def model_gateway(monkeypatch, provider, initial, live, *, fallback=None):
    config = model.AgentSettings(
        _env_file=None,
        mode="model",
        model_provider=provider,
        model_url="https://model.test/v1",
        model_name="fixture",
        model_key="test-only",
    )
    monkeypatch.setattr(service, "settings", lambda: config)
    sync_client, async_client = httpx.Client, httpx.AsyncClient
    sync_requests = []

    def sync_gateway(request):
        body = json.loads(request.content)
        assert request.url.host == "model.test"
        sync_requests.append(body)
        if fallback is not None:
            return provider_reply(
                provider, [], 23, 8, stream=body.get("stream", False), text=fallback
            )
        return provider_reply(provider, initial)

    async def async_gateway(request):
        body = json.loads(request.content)
        assert body["stream"] is True
        if provider == "openai":
            assert body["stream_options"] == {"include_usage": True}
        return live(request)

    monkeypatch.setattr(
        model.httpx,
        "Client",
        lambda **kwargs: sync_client(
            transport=httpx.MockTransport(sync_gateway), **kwargs
        ),
    )
    monkeypatch.setattr(
        model.httpx,
        "AsyncClient",
        lambda **kwargs: async_client(
            transport=httpx.MockTransport(async_gateway), **kwargs
        ),
    )
    return sync_requests


def streamed_reply(provider, *, text=REPLY, calls=(), usage=None):
    texts = [text[:6], text[6:]] if text else []
    if provider == "responses":
        for chunk in texts:
            yield packet({"type": "response.output_text.delta", "delta": chunk})
        response = provider_reply(
            provider, calls, 23, 8, stream=False, text=text
        ).json()
        if usage is not None:
            response["usage"] = usage
        yield packet({"type": "response.completed", "response": response})
    elif provider == "openai":
        for chunk in texts:
            yield packet({"choices": [{"index": 0, "delta": {"content": chunk}}]})
        tool_calls = [
            {
                "index": index,
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
            for index, (name, arguments) in enumerate(calls)
        ]
        yield packet(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": tool_calls} if tool_calls else {},
                        "finish_reason": "tool_calls" if tool_calls else "stop",
                    }
                ]
            }
        )
        yield packet(
            {
                "choices": [],
                "usage": usage
                or {"prompt_tokens": 23, "completion_tokens": 8, "total_tokens": 31},
            }
        )
        yield packet("[DONE]")
    else:
        usage = usage or {"input_tokens": 23, "output_tokens": 8}
        yield packet({"type": "message_start", "message": {"usage": usage}})
        if texts:
            yield packet(
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                }
            )
            for chunk in texts:
                yield packet(
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": chunk},
                    }
                )
            yield packet({"type": "content_block_stop", "index": 0})
        for index, (name, arguments) in enumerate(calls, bool(texts)):
            yield packet(
                {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {
                        "type": "tool_use",
                        "name": name,
                        "input": arguments,
                    },
                }
            )
            yield packet({"type": "content_block_stop", "index": index})
        yield packet(
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use" if calls else "end_turn"},
            }
        )
        yield packet({"type": "message_stop"})


def live_reply(provider, **kwargs):
    return httpx.Response(
        200, content=b"".join(streamed_reply(provider, **kwargs)), headers=MEDIA_TYPE
    )


@pytest.mark.parametrize("provider", ["responses", "openai", "anthropic"])
def test_provider_publishes_deltas_before_terminal_usage(
    sqlite_client, monkeypatch, provider
):
    _, session = create_session(sqlite_client)
    first_delta = Event()

    class GatedStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            for chunk in streamed_reply(provider):
                if any(
                    field in chunk
                    for field in (
                        b"response.completed",
                        b"finish_reason",
                        b"message_delta",
                    )
                ):
                    assert await asyncio.to_thread(first_delta.wait, 5)
                yield chunk

    async def observe_asgi(scope, receive, send_message):
        async def observe(message):
            await send_message(message)
            if message.get("body", b"").startswith(b"event: delta"):
                first_delta.set()

        await app(scope, receive, observe)

    sync_requests = model_gateway(
        monkeypatch,
        provider,
        [SEARCH],
        lambda _: httpx.Response(200, stream=GatedStream(), headers=MEDIA_TYPE),
    )
    events = send(TestClient(observe_asgi), session, "帮我找房")
    kinds = [kind for kind, _ in events]
    assert kinds[-1] == "completed"
    assert kinds.count("delta") > 1
    assert "".join(data["text"] for kind, data in events if kind == "delta") == REPLY
    turn = events[-1][1]
    assert turn["reply"] == REPLY
    assert sync_requests == []
    assert turn["trace"] == {
        "tool": "direct_reply",
        "arguments": {},
        "decision_source": "model",
        "status": "ok",
        "result": {},
        "steps": [],
    }
    assert turn["metrics"]["actual_input_tokens"] == 23
    assert turn["metrics"]["actual_output_tokens"] == 8
    assert turn["metrics"]["actual_total_tokens"] == 31
    assert turn["metrics"]["total_duration_ms"] >= 1
    replay = send(sqlite_client, session, "帮我找房")
    assert replay[-1] == ("completed", turn)
    assert all(kind != "delta" for kind, _ in replay)


@pytest.mark.parametrize(
    ("provider", "status", "content", "headers"),
    [
        (
            "openai",
            400,
            b"",
            {},
        ),
        ("openai", 200, b"{}", {"Content-Type": "application/json"}),
        ("openai", 200, b"", MEDIA_TYPE),
        ("openai", 200, packet({"error": {"message": "stream failed"}}), MEDIA_TYPE),
        ("openai", 200, packet("not JSON"), MEDIA_TYPE),
        (
            "openai",
            200,
            packet({"choices": [{"delta": {"tool_calls": {"index": 0}}}]}),
            MEDIA_TYPE,
        ),
        ("responses", 200, packet({"type": "response.incomplete"}), MEDIA_TYPE),
        (
            "responses",
            200,
            packet(
                {"type": "response.output_item.done", "item": {"type": "function_call"}}
            ),
            MEDIA_TYPE,
        ),
        ("responses", 200, packet({"type": "error"}), MEDIA_TYPE),
    ],
    ids=[
        "rejected",
        "wrong-media-type",
        "truncated",
        "chat-error",
        "invalid-sse-data",
        "chat-malformed-tool-list",
        "responses-incomplete",
        "responses-missing-terminal",
        "responses-error",
    ],
)
def test_rejected_stream_uses_sync_choice(
    sqlite_client, monkeypatch, provider, status, content, headers
):
    _, session = create_session(sqlite_client)
    streamed = []

    def broken_stream(request):
        streamed.append(json.loads(request.content))
        return httpx.Response(status, content=content, headers=headers)

    sync_requests = model_gateway(
        monkeypatch,
        provider,
        [SEARCH],
        broken_stream,
        fallback=REPLY,
    )
    events = send(sqlite_client, session, "帮我找房")
    assert "".join(data["text"] for kind, data in events if kind == "delta") == REPLY
    kind, turn = events[-1]
    assert kind == "completed"
    assert turn["metrics"]["actual_total_tokens"] == 31
    assert turn["trace"]["decision_source"] == "model"
    [fallback] = sync_requests
    assert not fallback.get("stream")
    assert (
        fallback["parallel_tool_calls"] is streamed[-1]["parallel_tool_calls"] is True
    )
    key = "input" if provider == "responses" else "messages"
    assert fallback[key] == streamed[-1][key]


def test_invalid_stream_tool_arguments_append_format_repair(sqlite_client, monkeypatch):
    _, session = create_session(sqlite_client)
    streamed = []
    invalid_tool = {
        "index": 0,
        "function": {"name": "search_listings", "arguments": "{invalid"},
    }
    content = (
        packet({"choices": [{"delta": {"content": "正在找房。"}}]})
        + packet(
            {
                "choices": [
                    {
                        "delta": {"tool_calls": [invalid_tool]},
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        )
        + packet("[DONE]")
    )

    def invalid_stream(request):
        streamed.append(json.loads(request.content))
        return httpx.Response(200, content=content, headers=MEDIA_TYPE)

    sync_requests = model_gateway(
        monkeypatch,
        "openai",
        [SEARCH],
        invalid_stream,
        fallback=REPLY,
    )

    events = send(sqlite_client, session, "帮我找房")
    kind, turn = events[-1]

    assert kind == "completed"
    assert turn["reply"] == REPLY
    assert turn["trace"]["tool"] == "direct_reply"
    assert turn["trace"]["steps"] == []
    assert events[1:4] == [
        ("delta", {"text": "正在找房。"}),
        ("progress", {"stage": "planning", "step": 1, "reset_reply": True}),
        ("delta", {"text": REPLY}),
    ]
    [stream_request] = streamed
    [retry] = sync_requests
    assert retry["tools"] == stream_request["tools"]
    assert retry["tool_choice"] == stream_request["tool_choice"] == "auto"
    assert retry["messages"][:-1] == stream_request["messages"]
    assert retry["messages"][-1]["content"].startswith("上次工具调用无效")


@pytest.mark.parametrize("done_marker", [False, True])
def test_interrupted_after_first_delta_does_not_retry(
    sqlite_client, monkeypatch, done_marker
):
    _, session = create_session(sqlite_client)
    partial = packet({"choices": [{"index": 0, "delta": {"content": "已找到"}}]})
    if done_marker:
        partial += packet("[DONE]")
    model_gateway(
        monkeypatch,
        "openai",
        [SEARCH],
        lambda _: httpx.Response(200, content=partial, headers=MEDIA_TYPE),
    )
    events = send(sqlite_client, session, "帮我找房")
    assert ("delta", {"text": "已找到"}) in events
    assert events[-1][0] == "failed"
    assert events[-1][1]["code"] == "model_stream_interrupted"
    assert not sqlite_client.get(session).json()["turns"]


def test_attachment_data_is_redacted_across_deltas():
    data = base64.b64encode(b"placeholder image data").decode()
    attachment = TurnAttachment(mime_type="image/png", data_base64=data)
    uri = f"data:image/png;base64,{data}"
    chunks = []
    publish = ImageRedactingDeltas(chunks.append, [attachment])
    publish(f"截图：{uri[:12]}")
    assert chunks == ["截图："]
    publish(uri[12:30])
    assert chunks == ["截图："]
    publish(f"{uri[30:]}。")
    publish(f"原文：{data[:10]}")
    publish(data[10:])
    publish(" 已核对。")
    publish.flush()
    assert "".join(chunks) == "截图：[图片数据]。原文：[图片数据] 已核对。"


def test_demo_image_review_reports_missing_details_without_proposing_an_import(
    sqlite_client, monkeypatch
):
    monkeypatch.setattr(
        service, "settings", lambda: model.AgentSettings(_env_file=None, mode="demo")
    )
    _, session = create_session(sqlite_client)
    image = {
        "mime_type": "image/png",
        "data_base64": base64.b64encode(b"offline attachment fixture").decode(),
    }
    kind, turn = send(
        sqlite_client, session, "请评估房源截图里的风险。", attachments=[image]
    )[-1]
    assert kind == "completed"
    assert turn["trace"]["tool"] == "direct_reply"
    assert "无法识别图片" in turn["reply"] and "押金" in turn["reply"]
    assert "pending_action" not in turn["trace"]["result"]


def test_native_stream_caps_the_redacted_reply(sqlite_client, monkeypatch):
    _, session = create_session(sqlite_client)
    data = base64.b64encode(b"offline attachment fixture" * 4).decode()
    uri = f"data:image/png;base64,{data}"
    prefix = "房" * 2390
    tail = "源" * 30
    chunks = [prefix + uri[:25], uri[25:] + tail]
    frames = [packet({"choices": [{"delta": {"content": chunk}}]}) for chunk in chunks]
    frames.extend([packet({"choices": [{"finish_reason": "stop"}]}), packet("[DONE]")])

    model_gateway(
        monkeypatch,
        "openai",
        [],
        lambda _: httpx.Response(200, content=b"".join(frames), headers=MEDIA_TYPE),
    )
    attachment = {"mime_type": "image/png", "data_base64": data}
    events = send(sqlite_client, session, "识别截图。", attachments=[attachment])
    kind, turn = events[-1]
    expected = (prefix + "[图片数据]" + tail)[:2400]
    assert kind == "completed" and turn["reply"] == expected
    assert "".join(row["text"] for kind, row in events if kind == "delta") == expected
    assert sqlite_client.get(session).json()["turns"] == [turn]


@pytest.mark.parametrize(
    "tool_fails", [False, True], ids=["tool-returns", "tool-raises"]
)
def test_turn_cancellation_rolls_back_viewing_approval_card(
    sqlite_client, monkeypatch, tool_fails
):
    workspace, session = create_session(sqlite_client)
    workspace_id = workspace.rsplit("/", 1)[1]
    listing = sqlite_client.post(
        "/api/listings", params={"workspace_id": workspace_id}, json=MANUAL
    )
    assert listing.status_code == 201, listing.text
    assert send(sqlite_client, session, "帮我找房")[-1][0] == "completed"
    completed = sqlite_client.post(f"{session}/turns/{FIRST_REQUEST}/cancel")
    assert completed.json() == {
        "cancelled": False,
        "request_id": FIRST_REQUEST,
        "status": "completed",
    }
    assert completed.headers["Cache-Control"] == "no-store"
    unknown = sqlite_client.post(f"{session}/turns/{SECOND_REQUEST}/cancel")
    assert unknown.json() == {
        "cancelled": False,
        "request_id": SECOND_REQUEST,
        "status": "not_running",
    }
    other_workspace, _ = create_session(sqlite_client)
    wrong_session = f"{other_workspace}/sessions/{session.rsplit('/', 1)[1]}"

    action_written, release_action = Event(), Event()
    original_create = WriteContext.create_pending_action

    def slow_create(self, session_id, tool, request):
        action = original_create(self, session_id, tool, request)
        action_written.set()
        assert release_action.wait(5)
        if tool_fails:
            raise RuntimeError("simulated tool failure after cancellation")
        return action

    monkeypatch.setattr(WriteContext, "create_pending_action", slow_create)
    text = "安排第一套看房，2030-06-05 10:00 到 10:30"
    cancel_url = f"{session}/turns/{SECOND_REQUEST}/cancel"
    with ThreadPoolExecutor(max_workers=1) as worker:
        ongoing = worker.submit(send, sqlite_client, session, text, SECOND_REQUEST)
        try:
            assert action_written.wait(5)
            assert (
                sqlite_client.post(
                    f"{wrong_session}/turns/{SECOND_REQUEST}/cancel"
                ).status_code
                == 404
            )
            cancelled = sqlite_client.post(cancel_url)
            assert cancelled.json() == {
                "cancelled": True,
                "request_id": SECOND_REQUEST,
                "status": "cancelling",
            }
        finally:
            release_action.set()
        events = ongoing.result(5)
    failure = {"code": "turn_cancelled", "message": "已停止生成。"}
    assert events[-1] == ("cancelled", failure)
    assert send(sqlite_client, session, text, SECOND_REQUEST)[-1] == (
        "cancelled",
        failure,
    )
    assert sqlite_client.post(cancel_url).json() == {
        "cancelled": True,
        "request_id": SECOND_REQUEST,
        "status": "cancelled",
    }
    saved = sqlite_client.get(session).json()
    assert saved["pending_action"] is None
    assert len(saved["turns"]) == 1
    request = store.turn_request_status(saved["id"], SECOND_REQUEST)
    assert request.status == "failed" and request.error_code == "turn_cancelled"
    with store.connect() as connection, connection.cursor() as cursor:
        cursor.execute(
            "SELECT COUNT(*) AS count FROM agent_pending_actions WHERE session_id = %s",
            (saved["id"],),
        )
        assert cursor.fetchone()["count"] == 0


def test_cancellation_closes_idle_upstream(sqlite_client, monkeypatch):
    _, session = create_session(sqlite_client)
    idle, closed = Event(), Event()

    class IdleStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield packet({"choices": [{"index": 0, "delta": {"content": "生成中"}}]})
            idle.set()
            await asyncio.Future()

        async def aclose(self):
            closed.set()

    model_gateway(
        monkeypatch,
        "openai",
        [SEARCH],
        lambda _: httpx.Response(200, stream=IdleStream(), headers=MEDIA_TYPE),
    )
    with ThreadPoolExecutor(max_workers=1) as worker:
        ongoing = worker.submit(send, sqlite_client, session, "帮我找房")
        assert idle.wait(5)
        result = sqlite_client.post(f"{session}/turns/{FIRST_REQUEST}/cancel")
        assert result.json()["status"] == "cancelling"
        assert ongoing.result(5)[-1][0] == "cancelled"
    assert closed.is_set()
    assert not sqlite_client.get(session).json()["turns"]


def test_independent_tools_run_concurrently_and_merge_in_batch_order(
    sqlite_client, monkeypatch
):
    _, session = create_session(sqlite_client)
    barrier = Barrier(2, timeout=5)

    def search(self, filters, **_):
        assert type(self) is ReadContext
        assert not hasattr(self, "cursor")
        assert filters.max_monthly_rent_cny == 3500
        barrier.wait()
        return listing_sources.ExternalSearchResult(
            matches=[],
            pending_confirmation=[],
            empty_reason="over_budget",
            source_statuses=[],
        )

    def retrieve(*args, **kwargs):
        barrier.wait()
        return []

    monkeypatch.setattr(ReadContext, "search_external", search)
    monkeypatch.setattr(knowledge, "retrieve_dual", retrieve)
    monkeypatch.setattr(
        knowledge,
        "generate",
        lambda *_: knowledge.Answer(
            answer="请核对合同。", citations=[], insufficient=True
        ),
    )
    calls = [
        ("search_listings", {"scope": "platform", "max_monthly_rent_cny": 3500}),
        ("rental_knowledge", {"question": "租期有什么约定？"}),
    ]
    replies = iter(
        [
            live_reply("openai", text="我先核对。", calls=calls),
            live_reply("openai"),
        ]
    )
    sync_requests = model_gateway(monkeypatch, "openai", [], lambda _: next(replies))
    text = "帮我找月租3500以内的真实房源并查租期约定"
    events = send(sqlite_client, session, text)
    names = ["search_listings", "rental_knowledge"]
    assert events[1] == ("delta", {"text": "我先核对。"})
    assert events[2] == (
        "progress",
        {
            "stage": "parallel_started",
            "step": 1,
            "tools": names,
            "parallel_group": 1,
        },
    )
    assert events[-1][0] == "completed"
    turn = events[-1][1]
    assert turn["reply"] == REPLY
    assert not sync_requests
    first, second = turn["trace"]["steps"]
    assert [first["tool"], second["tool"]] == names
    assert first["parallel_group"] == second["parallel_group"] == 1
    assert first["duration_ms"] >= 1 and second["duration_ms"] >= 1
    assert turn["metrics"]["parallel_steps"] == 2
    finished = [
        data
        for kind, data in events
        if kind == "progress" and data["stage"] == "tool_finished"
    ]
    assert [event["tool"] for event in finished[:2]] == names
    assert all(
        event["parallel_group"] == 1 and event["duration_ms"] >= 1
        for event in finished[:2]
    )
    assert sqlite_client.get(session).json()["facts"]["max_monthly_rent_cny"] == 4000
    replayed = send(sqlite_client, session, text)
    for observed in (events, replayed):
        assert [
            (
                payload["stage"],
                payload["step"],
                payload["tool"],
                payload["parallel_index"],
            )
            for kind, payload in observed
            if kind == "progress"
            and payload["stage"] in {"tool_started", "tool_finished"}
        ] == [
            (stage, 1, name, index)
            for stage in ("tool_started", "tool_finished")
            for index, name in enumerate(names)
        ]


@pytest.mark.parametrize("provider", ["responses", "openai", "anthropic"])
def test_mixed_batch_executes_only_first_valid_tool(
    sqlite_client, monkeypatch, provider
):
    _, session = create_session(sqlite_client)
    calls = [
        ("unknown", {}),
        SEARCH,
        (
            "manage_viewing",
            {"operation": "create", "listing_ref": "第一套", "slot": SLOT},
        ),
    ]
    replies = iter(
        [live_reply(provider, text="先执行。", calls=calls), live_reply(provider)]
    )

    def gateway(request):
        assert "先执行。" not in request.content.decode()
        return next(replies)

    model_gateway(monkeypatch, provider, [], gateway)
    events = send(sqlite_client, session, "帮我找房并安排看房")
    assert events[-1][0] == "completed"
    turn = events[-1][1]
    assert [step["tool"] for step in turn["trace"]["steps"]] == [
        "search_listings",
    ]
    assert events[1] == ("delta", {"text": "先执行。"})
    assert events[2][1]["stage"] == "tool_started"
    assert turn["reply"] == REPLY
    assert turn["metrics"]["parallel_steps"] == 0
    assert sqlite_client.get(session).json()["pending"] is None
