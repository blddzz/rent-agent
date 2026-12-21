import asyncio
import json
import sqlite3
from contextlib import closing

import httpx
import pytest
from test_sqlite_backend import database_file as database_file
from test_sqlite_backend import sqlite_client as sqlite_client
from test_streaming_parallel_cancel import (
    MEDIA_TYPE,
    create_session,
    live_reply,
    packet,
    provider_reply,
    send,
)

from app.agent import context, models, service
from app.integrations import model

REPLY = "收到。"
PROVIDERS = ("openai", "responses", "anthropic")
CONTEXT_BUDGET = 200_000
USAGE = {
    "openai": {
        "prompt_tokens": 20,
        "completion_tokens": 4,
        "total_tokens": 24,
        "prompt_tokens_details": {"cached_tokens": 7},
    },
    "responses": {
        "input_tokens": 20,
        "output_tokens": 4,
        "total_tokens": 24,
        "input_tokens_details": {"cached_tokens": 7},
    },
    "anthropic": {
        "input_tokens": 10,
        "output_tokens": 4,
        "cache_read_input_tokens": 7,
        "cache_creation_input_tokens": 3,
    },
}


@pytest.fixture
def context_budget_override(sqlite_client):
    response = sqlite_client.put(
        "/api/system/agent-config",
        json={"context_tokens": CONTEXT_BUDGET, "output_tokens": 1200},
    )
    assert response.status_code == 200, response.text
    assert response.json()["context_tokens"] == CONTEXT_BUDGET


def install_gateway(monkeypatch, provider, handle, *, host):
    config = model.AgentSettings(
        _env_file=None,
        mode="model",
        model_provider=provider,
        model_url=f"https://{host}/v1",
        model_name="fixture",
        model_key="test-only",
    )
    monkeypatch.setattr(service, "settings", lambda: config)
    sync_client, async_client = httpx.Client, httpx.AsyncClient

    async def handle_async(request):
        return handle(request)

    monkeypatch.setattr(
        model.httpx,
        "Client",
        lambda **kwargs: sync_client(transport=httpx.MockTransport(handle), **kwargs),
    )
    monkeypatch.setattr(
        model.httpx,
        "AsyncClient",
        lambda **kwargs: async_client(
            transport=httpx.MockTransport(handle_async), **kwargs
        ),
    )


def create_sync_session(client):
    response = client.post("/api/agent/sessions")
    assert response.status_code == 201, response.text
    session = response.json()
    return f"/api/agent/sessions/{session['id']}", {
        "Authorization": f"Bearer {session['token']}"
    }


def send_sync(client, session, headers, text):
    response = client.post(f"{session}/turns", headers=headers, json={"text": text})
    assert response.status_code == 201, response.text
    return response.json()


def usage_with_input(provider, total_input):
    usage = USAGE[provider]
    if provider == "anthropic":
        cache_tokens = (
            usage["cache_read_input_tokens"] + usage["cache_creation_input_tokens"]
        )
        return usage | {"input_tokens": total_input - cache_tokens}
    input_key = "prompt_tokens" if provider == "openai" else "input_tokens"
    return usage | {input_key: total_input, "total_tokens": total_input + 4}


def json_reply(provider, calls, usage, *, text=None):
    reply = provider_reply(provider, calls, stream=False, text=text)
    return httpx.Response(200, json=reply.json() | {"usage": usage})


def stored_metrics(database_file, turn_id):
    with closing(sqlite3.connect(database_file)) as connection:
        row = connection.execute(
            "SELECT metrics_json FROM agent_turns WHERE id = ?", (turn_id,)
        ).fetchone()
    return json.loads(row[0])


def streamed_usage_reply(provider):
    usage = USAGE[provider]
    if provider == "responses":
        event = {
            "type": "response.completed",
            "response": {
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": REPLY}],
                    }
                ],
                "usage": usage,
            },
        }
        events = [event]
    elif provider == "openai":
        events = [
            {"choices": [{"delta": {"content": REPLY}, "finish_reason": "stop"}]},
            {"choices": [], "usage": usage},
            "[DONE]",
        ]
    else:
        events = [
            {
                "type": "message_start",
                "message": {
                    "usage": usage
                    | {"output_tokens": 1, "cache_creation_input_tokens": 0}
                },
            },
            {
                "type": "content_block_start",
                "content_block": {"type": "text", "text": REPLY},
            },
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {
                    "output_tokens": 4,
                    "cache_read_input_tokens": None,
                    "cache_creation_input_tokens": 3,
                },
            },
            {"type": "message_stop"},
        ]
    return httpx.Response(
        200, content=b"".join(map(packet, events)), headers=MEDIA_TYPE
    )


def token_counts(turn):
    metrics = turn["metrics"]
    return tuple(
        metrics[key]
        for key in (
            "actual_input_tokens",
            "actual_output_tokens",
            "actual_total_tokens",
            "cache_read_tokens",
            "cache_write_tokens",
        )
    )


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
def test_internal_message_markers_are_absent_from_model_requests(
    monkeypatch, provider, stream
):
    declared_markers = {
        value
        for module in (models, context, model)
        for name, value in vars(module).items()
        if name.isupper() and name.endswith("_MARKER") and isinstance(value, str)
    }
    assert declared_markers
    assert declared_markers == models.INTERNAL_MESSAGE_MARKERS

    metadata = dict.fromkeys(declared_markers, True)
    messages = [
        metadata
        | {
            "role": "system",
            "content": "Static instructions",
            models.PROMPT_BOUNDARY_MARKER: "static_prefix",
        },
        metadata
        | {
            "role": "user",
            "content": "User message",
            models.PROMPT_BOUNDARY_MARKER: "dynamic_tail",
        },
    ]
    requests = []

    def handle(request):
        requests.append(request)
        return (
            streamed_usage_reply(provider) if stream else httpx.Response(200, json={})
        )

    install_gateway(monkeypatch, provider, handle, host="message-markers.test")
    planner = model.Model(service.settings())
    if stream:
        output = model.StreamOutput(lambda _: None)
        asyncio.run(planner.stream_calls(messages, {}, (), output, None))
        usage = planner.pop_usage()
        assert usage is not None
        assert usage.peak_input_tokens == usage.input_tokens == 20
    else:
        planner.request_json(messages, {}, ())

    [request] = requests
    for marker in declared_markers:
        assert marker.encode() not in request.content, f"{provider} leaked {marker!r}"
    assert b"Static instructions" in request.content
    assert b"User message" in request.content


@pytest.mark.parametrize("provider", ["openai", "responses"])
def test_cache_key_is_stable_across_turns_and_scoped_to_the_session(
    sqlite_client, monkeypatch, provider
):
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        return (
            live_reply(provider, text=REPLY)
            if requests[-1].get("stream")
            else provider_reply(provider, [], text=REPLY)
        )

    install_gateway(monkeypatch, provider, handle, host="stable-key.test")
    workspace, session = create_session(sqlite_client)
    separate = sqlite_client.post(f"{workspace}/sessions")
    assert separate.status_code == 201, separate.text
    other_session = f"{workspace}/sessions/{separate.json()['id']}"

    for index, path in enumerate([session, session, other_session], start=1):
        events = send(sqlite_client, path, f"你好，第 {index} 次。", f"{index:032x}")
        assert events[-1][0] == "completed"
        assert events[-1][1]["reply"] == REPLY

    first, second, other = [body["prompt_cache_key"] for body in requests]
    assert 0 < len(first) <= 64
    assert first == second and first != other
    assert session.rsplit("/", 1)[-1] not in first


@pytest.mark.parametrize("status", [400, 422])
@pytest.mark.parametrize("provider", ["openai", "responses"])
def test_rejected_cache_key_is_retried_once_and_skipped_by_later_turns(
    sqlite_client, monkeypatch, provider, status
):
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        if "prompt_cache_key" in requests[-1]:
            return httpx.Response(status)
        return (
            live_reply(provider, text=REPLY)
            if requests[-1].get("stream")
            else provider_reply(provider, [], text=REPLY)
        )

    install_gateway(
        monkeypatch, provider, handle, host=f"reject-key-{provider}-{status}.test"
    )
    _, session = create_session(sqlite_client)
    for index in (1, 2):
        events = send(sqlite_client, session, f"你好，第 {index} 次。", f"{index:032x}")
        assert events[-1][0] == "completed"
        assert events[-1][1]["reply"] == REPLY

    keyed, retry, later = requests
    assert keyed.pop("prompt_cache_key")
    assert retry == keyed
    assert "prompt_cache_key" not in later


def test_downgrade_is_scoped_to_both_protocol_and_base_url(sqlite_client, monkeypatch):
    keyed = []

    def handle(request):
        provider = "responses" if request.url.path.endswith("/responses") else "openai"
        scope = (provider, request.url.host)
        if "prompt_cache_key" in json.loads(request.content):
            keyed.append(scope)
            if scope == ("openai", "reject-chat-only.test"):
                return httpx.Response(400)
        return provider_reply(provider, [], text=REPLY)

    install_gateway(monkeypatch, "openai", handle, host="reject-chat-only.test")
    config = service.settings()
    session, headers = create_sync_session(sqlite_client)
    assert send_sync(sqlite_client, session, headers, "你好。")["reply"] == REPLY

    for overrides in (
        {"model_provider": "responses"},
        {"model_url": "https://accept-chat.test/v1"},
    ):
        active = config.model_copy(update=overrides)
        monkeypatch.setattr(service, "settings", lambda active=active: active)
        assert send_sync(sqlite_client, session, headers, "你好。")["reply"] == REPLY

    assert keyed == [
        ("openai", "reject-chat-only.test"),
        ("responses", "reject-chat-only.test"),
        ("openai", "accept-chat.test"),
    ]


def test_anthropic_caches_static_history_and_latest_step_prefixes(
    sqlite_client, monkeypatch
):
    requests = []
    replies = iter(
        [
            None,
            ("search_listings", {"scope": "workspace"}),
            ("list_viewings", {}),
            None,
        ]
    )

    def handle(request):
        requests.append(json.loads(request.content))
        call = next(replies)
        return provider_reply(
            "anthropic", [call] if call else [], text=REPLY if call is None else None
        )

    install_gateway(monkeypatch, "anthropic", handle, host="cache-breakpoints.test")
    session, headers = create_sync_session(sqlite_client)
    assert send_sync(sqlite_client, session, headers, "你好。")["reply"] == REPLY
    assert (
        send_sync(sqlite_client, session, headers, "找房，再看看我的预约。")["reply"]
        == REPLY
    )

    first, second, after_search, after_viewings = requests
    [static] = first["system"]
    assert static["type"] == "text"
    assert static["cache_control"] == {"type": "ephemeral"}
    assert all(body["system"] == first["system"] for body in requests)
    assert all("prompt_boundary" not in json.dumps(body) for body in requests)
    assert all("prompt_cache_key" not in body for body in requests)

    def breakpoints(body):
        return [
            (index, part["text"])
            for index, message in enumerate(body["messages"])
            if isinstance(message["content"], list)
            for part in message["content"]
            if part.get("cache_control") == {"type": "ephemeral"}
        ]

    assert breakpoints(first) == []
    [(history_index, history)] = breakpoints(second)
    assert history_index == 1 and history.startswith(REPLY)
    for name, body in [
        ("search_listings", after_search),
        ("list_viewings", after_viewings),
    ]:
        [history_breakpoint, (step_index, observation)] = breakpoints(body)
        assert history_breakpoint == (history_index, history)
        assert step_index == len(body["messages"]) - 2
        assert name in observation


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("step_inputs", [(20,), (20, 35, 25)], ids=["single", "multi"])
def test_normalized_cache_usage_round_trips_through_http(
    sqlite_client, monkeypatch, provider, step_inputs
):
    planned_calls = [
        ("search_listings", {"scope": "workspace"}),
        ("list_viewings", {}),
        None,
    ]
    replies = iter(zip(planned_calls[-len(step_inputs) :], step_inputs, strict=True))
    requests = []

    def handle(request):
        stream = json.loads(request.content).get("stream", False)
        requests.append(stream)
        if stream:
            assert provider == "responses"
            return httpx.Response(405)
        call, input_tokens = next(replies)
        return json_reply(
            provider,
            [call] if call else [],
            usage_with_input(provider, input_tokens),
            text=REPLY if call is None else None,
        )

    install_gateway(
        monkeypatch,
        provider,
        handle,
        host="http-cache-usage.test",
    )
    session, headers = create_sync_session(sqlite_client)
    turn = send_sync(sqlite_client, session, headers, "帮我找房并看看预约。")
    count = len(step_inputs)
    total = sum(step_inputs)
    assert turn["reply"] == REPLY
    assert requests == ([True, False] if provider == "responses" else [False]) * count
    assert token_counts(turn) == (
        total,
        4 * count,
        total + 4 * count,
        7 * count,
        3 * count if provider == "anthropic" else None,
    )
    assert turn["metrics"]["peak_input_tokens"] == max(step_inputs)
    if count == 1:
        assert (
            turn["metrics"]["peak_input_tokens"]
            == turn["metrics"]["actual_input_tokens"]
        )
    else:
        assert (
            turn["metrics"]["peak_input_tokens"]
            < turn["metrics"]["actual_input_tokens"]
        )
    assert sqlite_client.get(session, headers=headers).json()["turns"] == [turn]


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize(
    "first_input", [15, 30], ids=["peak-in-stream", "peak-before-stream"]
)
def test_streaming_terminal_cache_usage_is_persisted_and_replayed(
    sqlite_client,
    database_file,
    context_budget_override,
    monkeypatch,
    provider,
    first_input,
):
    requests = []

    def handle(request):
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            return live_reply(
                provider,
                calls=[("search_listings", {"scope": "workspace"})],
                text=None,
                usage=usage_with_input(provider, first_input),
            )
        if "prompt_cache_key" in body:
            return httpx.Response(422)
        return streamed_usage_reply(provider)

    install_gateway(monkeypatch, provider, handle, host="sse-cache-usage.test")
    _, session = create_session(sqlite_client)
    events = send(sqlite_client, session, "帮我找房。")
    kind, turn = events[-1]
    assert kind == "completed" and turn["reply"] == REPLY
    assert token_counts(turn) == (
        first_input + 20,
        8,
        first_input + 28,
        14,
        6 if provider == "anthropic" else None,
    )
    assert turn["metrics"]["context_budget_tokens"] == CONTEXT_BUDGET
    assert (
        turn["metrics"]["peak_input_tokens"]
        == max(first_input, 20)
        < turn["metrics"]["actual_input_tokens"]
    )
    assert stored_metrics(database_file, turn["id"]) == turn["metrics"]
    assert ("delta", {"text": REPLY}) in events
    if provider != "anthropic":
        _, rejected, retry = requests
        assert rejected["stream"] is True and rejected.pop("prompt_cache_key")
        assert retry == rejected
    assert sqlite_client.get(session).json()["turns"] == [turn]
    assert send(sqlite_client, session, "帮我找房。")[-1] == ("completed", turn)


@pytest.mark.parametrize(
    ("mode", "message", "model_calls", "code"),
    [
        ("demo", "你好。", 0, None),
        ("model", "批准", 0, "approval_card_required"),
        ("model", "你好。", 2, "model_unavailable"),
    ],
    ids=["demo", "approval-blocked", "model-error"],
)
def test_budget_is_persisted_and_streamed_without_model_usage(
    sqlite_client,
    database_file,
    context_budget_override,
    monkeypatch,
    mode,
    message,
    model_calls,
    code,
):
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(403)

    if mode == "model":
        install_gateway(monkeypatch, "openai", handle, host="no-usage.test")
    _, session = create_session(sqlite_client)
    kind, turn = send(sqlite_client, session, message)[-1]
    assert kind == "completed" and turn["mode"] == mode
    assert len(requests) == model_calls
    if code is not None:
        assert turn["trace"]["result"]["code"] == code
    assert turn["metrics"]["context_budget_tokens"] == CONTEXT_BUDGET
    assert turn["metrics"]["peak_input_tokens"] is None
    assert turn["metrics"]["actual_input_tokens"] is None
    assert stored_metrics(database_file, turn["id"]) == turn["metrics"]
    assert sqlite_client.get(session).json()["turns"] == [turn]


def test_legacy_stored_turn_defaults_missing_context_and_cache_fields_to_null(
    sqlite_client, database_file
):
    session, headers = create_sync_session(sqlite_client)
    turn = send_sync(sqlite_client, session, headers, "你好。")
    later = send_sync(sqlite_client, session, headers, "再补充一条。")
    legacy_step = models.TraceStep(
        tool="respond_to_user",
        arguments={"message": turn["reply"]},
        decision_source="model",
    )
    legacy_trace = models.Trace(
        tool=legacy_step.tool,
        arguments=legacy_step.arguments,
        decision_source="model",
        steps=[legacy_step],
    )
    with closing(sqlite3.connect(database_file)) as connection, connection:
        connection.execute(
            "UPDATE agent_turns SET metrics_json = json_remove(metrics_json, "
            "'$.context_budget_tokens', '$.peak_input_tokens', "
            "'$.cache_read_tokens', '$.cache_write_tokens') WHERE id = ?",
            (turn["id"],),
        )
        connection.execute(
            "UPDATE agent_tool_runs SET tool_run_json = ? WHERE turn_id = ?",
            (legacy_trace.model_dump_json(), turn["id"]),
        )

    expected = turn | {
        "metrics": turn["metrics"]
        | {"context_budget_tokens": None, "peak_input_tokens": None},
        "trace": legacy_trace.model_dump(mode="json"),
    }
    response = sqlite_client.get(session, headers=headers)
    assert response.status_code == 200, response.text
    assert response.json()["turns"] == [expected, later]
    rewound = sqlite_client.post(
        f"{session}/rewind", headers=headers, json={"turn_id": later["id"]}
    )
    assert rewound.status_code == 200, rewound.text
    assert rewound.json()["session"]["turns"] == [expected]


@pytest.mark.parametrize("provider", PROVIDERS)
def test_evidence_question_omits_cache_controls_but_counts_usage(
    sqlite_client, monkeypatch, tmp_path, provider
):
    monkeypatch.setenv("RENT_AGENT_CHROMA_PATH", str(tmp_path / "chroma"))
    model.settings.cache_clear()
    document = sqlite_client.post(
        "/api/workspaces/default/documents/text",
        json={
            "title": "租赁合同",
            "content": "押金为两个月租金。",
            "doc_type": "contract",
        },
    )
    assert document.status_code == 201, document.text
    question = "比较我的北京租赁合同押金条款和北京住房租赁企业的押金规定。"
    answer = {
        "answer": "合同写明押金为两个月租金，北京相关规定的一般上限为一个月租金。",
        "citations": ["doc-1", "beijing-36-deposit"],
        "insufficient": False,
    }
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return provider_reply(
                provider,
                [("rental_knowledge", {"question": question, "region": "北京"})],
            )
        if len(requests) == 2:
            if provider == "openai":
                return httpx.Response(
                    200,
                    json={
                        "choices": [{"message": {"content": json.dumps(answer)}}],
                        "usage": USAGE[provider],
                    },
                )
            return json_reply(
                provider, [("answer_from_evidence", answer)], USAGE[provider]
            )
        return provider_reply(provider, [], text=answer["answer"])

    install_gateway(monkeypatch, provider, handle, host="evidence-cache-usage.test")
    session, headers = create_sync_session(sqlite_client)
    turn = send_sync(sqlite_client, session, headers, question)

    planned, evidence, followup = requests
    assert "prompt_cache_key" not in evidence
    assert "cache_control" not in json.dumps(evidence)
    if provider == "anthropic":
        assert "cache_control" in json.dumps(planned)
        assert "cache_control" in json.dumps(followup)
    else:
        assert planned["prompt_cache_key"] == followup["prompt_cache_key"]
    step = turn["trace"]["steps"][0]
    assert step["tool"] == "rental_knowledge" and step["status"] == "ok"
    assert {item["id"] for item in step["result"]["citations"]} == {
        f"{document.json()['id']}:c000",
        "beijing-36-deposit",
    }
    assert token_counts(turn) == (42, 10, 52, 7, 3 if provider == "anthropic" else None)
    assert turn["metrics"]["peak_input_tokens"] == 20
