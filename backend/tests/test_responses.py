import json

import httpx
import pytest
from test_streaming_parallel_cancel import (
    MEDIA_TYPE,
    live_reply,
    packet,
    provider_reply,
)

from app.agent.policy import NativeReply, allowed_tools
from app.integrations import model as integration
from app.integrations.model import (
    AgentSettings,
    Model,
    ModelProtocolError,
    ToolOutputError,
    completed_response,
)


@pytest.mark.parametrize(
    "defect",
    [
        "responses-missing-terminal",
        "responses-incomplete-terminal",
        "responses-malformed-output",
        "openai-malformed-json",
        "openai-malformed-call",
        "anthropic-malformed-content",
        "anthropic-malformed-call",
    ],
)
def test_protocol_failures_do_not_repair_or_select_a_partial_batch(monkeypatch, defect):
    provider = defect.split("-")[0]
    planner = Model(
        AgentSettings(
            _env_file=None,
            mode="model",
            model_provider=provider,
            model_url="https://model.test",
            model_key="test-only",
            model_name="fixture",
        )
    )
    request_bodies = []

    def gateway(request):
        request_bodies.append(json.loads(request.content))
        if defect == "openai-malformed-json":
            return httpx.Response(200, content=b"not json")
        call = ("search_listings", {"scope": "workspace"})
        payload = provider_reply(provider, [call], stream=False).json()
        if provider == "responses":
            content = packet(
                {"type": "response.output_item.done", "item": payload["output"][0]}
            )
            if defect == "responses-incomplete-terminal":
                content += packet({"type": "response.incomplete"})
            if defect == "responses-malformed-output":
                payload["output"].append(
                    {"type": "function_call", "name": "compare_listings"}
                )
                content += packet({"type": "response.completed", "response": payload})
            return httpx.Response(200, content=content, headers=MEDIA_TYPE)
        if provider == "openai":
            payload["choices"][0]["message"]["tool_calls"].append({"type": "function"})
        elif defect == "anthropic-malformed-content":
            payload["content"] = {"type": "text", "text": "格式不对"}
        else:
            payload["content"].append({"type": "tool_use", "name": "compare_listings"})
        return httpx.Response(200, json=payload)

    client_class = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kwargs: client_class(transport=httpx.MockTransport(gateway), **kwargs),
    )
    messages = [{"role": "user", "content": "筛选工作区候选房源"}]
    with pytest.raises(ModelProtocolError):
        planner.choose_many(
            messages, allowed_tools(messages[0]["content"], mode="model")
        )
    [body] = request_bodies
    assert len(messages) == 1
    assert (
        body["tool_choice"]["disable_parallel_tool_use"] is False
        if provider == "anthropic"
        else body["parallel_tool_calls"] is True
    )


@pytest.mark.parametrize("provider", ["responses", "openai", "anthropic"])
@pytest.mark.parametrize("stream", [False, True], ids=["sync", "stream"])
@pytest.mark.parametrize(
    "reply", ["管理费还需向中介核实。", "[费用] 待核对", "   ", None]
)
def test_native_text_and_unusable_output_retry(monkeypatch, provider, stream, reply):
    planner = Model(
        AgentSettings(
            _env_file=None,
            mode="model",
            model_provider=provider,
            model_url="https://model.test",
            model_key="test-only",
            model_name="fixture",
        )
    )
    requests = []

    def gateway(request):
        requests.append(json.loads(request.content))
        if reply is None:
            if provider == "openai":
                refusal = {"refusal": "无法回答"}
                choices = [{"finish_reason": "stop", "delta": refusal}]
                if stream and len(requests) == 1:
                    return httpx.Response(
                        200,
                        content=packet({"choices": choices}) + packet("[DONE]"),
                        headers=MEDIA_TYPE,
                    )
                return httpx.Response(200, json={"choices": [{"message": refusal}]})
            if provider == "anthropic":
                if stream and len(requests) == 1:
                    return httpx.Response(
                        200,
                        content=packet(
                            {
                                "type": "message_delta",
                                "delta": {"stop_reason": "refusal"},
                            }
                        )
                        + packet({"type": "message_stop"}),
                        headers=MEDIA_TYPE,
                    )
                return httpx.Response(
                    200, json={"content": [], "stop_reason": "refusal"}
                )
            response = {
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "refusal", "refusal": "无法回答"}],
                    }
                ]
            }
            return httpx.Response(
                200,
                content=packet({"type": "response.completed", "response": response}),
                headers=MEDIA_TYPE,
            )
        if stream and len(requests) == 1:
            return live_reply(provider, text=reply)
        return provider_reply(provider, [], text=reply)

    client_class, async_client = httpx.Client, httpx.AsyncClient
    transport = httpx.MockTransport(gateway)
    monkeypatch.setattr(
        httpx, "Client", lambda **kwargs: client_class(transport=transport, **kwargs)
    )
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: async_client(transport=transport, **kwargs),
    )
    tools = allowed_tools("管理费包含吗？", mode="model")
    deltas = []
    messages = [{"role": "user", "content": "管理费包含吗？"}]
    if reply is None or not reply.strip():
        with pytest.raises(ToolOutputError):
            planner.choose_many(
                messages, tools, on_delta=deltas.append if stream else None
            )
        assert len(requests) == 2
        assert "上次工具调用无效" in messages[-1]["content"]
        assert not deltas
        return
    outcome = planner.choose_many(
        messages, tools, on_delta=deltas.append if stream else None
    )
    assert outcome == NativeReply(reply)
    assert len(requests) == 1
    assert "".join(deltas) == (reply if stream else "")


def stream_event(kind: str, **payload):
    return f"event: {kind}\ndata: {json.dumps({'type': kind, **payload})}\n\n"


def test_responses_waits_for_complete_function_call_and_decodes_json(monkeypatch):
    config = AgentSettings(
        _env_file=None,
        mode="model",
        model_provider="responses",
        model_url="https://model.test/v1",
        model_key="test-only",
        model_name="fixture",
    )
    model = Model(config)
    calls = []

    def gateway(request):
        body = json.loads(request.content)
        calls.append(body)
        assert request.url.path == "/v1/responses"
        assert request.headers["authorization"] == "Bearer test-only"
        assert body["stream"] is True and body["store"] is False
        assert body["instructions"] == "根据已保存信息处理。"
        tools = {tool["name"]: tool["parameters"] for tool in body["tools"]}
        if "search_listings" in tools:
            assert body["tool_choice"] == "auto" and body["parallel_tool_calls"] is True
            assert tools["search_listings"]["required"] == ["scope"]
            chunks = stream_event(
                "response.function_call_arguments.delta",
                delta='{"scope":"workspace","city":',
            )
            output = [
                {
                    "type": "function_call",
                    "name": "search_listings",
                    "arguments": '{"scope":"workspace","city":"杭州"}',
                }
            ]
        else:
            assert (
                body["tool_choice"] == "required"
                and body["parallel_tool_calls"] is False
            )
            assert tools["answer_from_evidence"]["required"] == [
                "answer",
                "citations",
                "insufficient",
            ]
            chunks = stream_event("response.function_call_arguments.delta", delta="{")
            answer = {
                "answer": "可核对的回答",
                "citations": ["source-1"],
                "insufficient": False,
            }
            output = [
                {
                    "type": "function_call",
                    "name": "answer_from_evidence",
                    "arguments": json.dumps(answer),
                }
            ]
        chunks += stream_event("response.completed", response={"output": output})
        return httpx.Response(
            200, text=chunks, headers={"Content-Type": "text/event-stream"}
        )

    client_class = httpx.Client
    monkeypatch.setattr(
        integration.httpx,
        "Client",
        lambda **options: client_class(
            transport=httpx.MockTransport(gateway), **options
        ),
    )
    messages = [
        {"role": "system", "content": "根据已保存信息处理。"},
        {"role": "user", "content": "杭州找房"},
    ]
    decision = model.choose(messages, allowed_tools("杭州找房", mode="model"))
    assert decision.name == "search_listings"
    assert decision.arguments == {"scope": "workspace", "city": "杭州"}
    assert model.answer(messages)["citations"] == ["source-1"]
    assert all(body["input"] == messages[1:] for body in calls)


@pytest.mark.parametrize("terminal_status", [None, "incomplete"])
def test_responses_does_not_execute_arguments_from_a_truncated_stream(terminal_status):
    item = {"type": "function_call", "name": "draft_viewing", "arguments": "{}"}
    event = stream_event(
        "response.output_item.done",
        item=item,
    )
    if terminal_status:
        event += stream_event(
            "response.completed", response={"status": terminal_status, "output": [item]}
        )
    with pytest.raises(ModelProtocolError):
        completed_response(event.splitlines())


def test_responses_loads_existing_credentials_using_explicit_env_prefix(tmp_path):
    source = tmp_path / "credentials.env"
    source.write_text(
        "ANTHROPIC_API_KEY=test-only\nANTHROPIC_MODEL=fixture\n", encoding="utf-8"
    )
    config = AgentSettings(
        _env_file=None,
        mode="model",
        model_provider="responses",
        model_env_prefix="ANTHROPIC",
        model_env_file=str(source),
    )
    assert config.model_key and config.model_key.get_secret_value() == "test-only"
    assert config.model_name == "fixture"
