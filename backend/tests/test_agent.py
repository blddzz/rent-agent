import json
from datetime import date

import pytest
from httpx import (
    ASGITransport,
    AsyncClient,
    Client,
    MockTransport,
    ReadTimeout,
    Response,
)

from app.agent.context import prepare_messages
from app.agent.models import PROMPT_BOUNDARY_MARKER, ContextMetrics, Trace, Turn
from app.agent.policy import Decision, allowed_tools, demo_decision
from app.agent.service import decide_turn, execute
from app.agent.store import AgentError
from app.integrations import model as model_integration
from app.integrations.knowledge import retrieve
from app.integrations.model import AgentSettings, Model, ToolOutputError, estimate_input
from app.main import app
from evals.run import SESSION_ID, FixtureBusiness, load_cases, tool_case

METRICS = ContextMetrics(
    load_ms=0, sql_queries=2, estimated_input_tokens=1, output_reserved=600
)


def mock_model_gateway(monkeypatch, handler):
    monkeypatch.setattr(
        model_integration.httpx,
        "Client",
        lambda **kwargs: Client(transport=MockTransport(handler), **kwargs),
    )


def test_compaction_and_updated_budget_keep_pending_target_and_safe_confirmation():
    access = FixtureBusiness("pending")
    context = access.context
    initial = access.actions["action-1"]
    oversized = Turn(
        id=1,
        text="我更在意交通便利。" * 36,
        reply="条件已记录。",
        mode="demo",
        trace=Trace(
            tool="compare_listings", arguments={}, result={"raw": "路径详情" * 1000}
        ),
        metrics=METRICS,
    )
    context.history = [
        oversized.model_copy(update={"id": index}) for index in range(1, 12)
    ]
    user = "月租预算改成3500元。"
    _, metrics = prepare_messages(context, user, allowed_tools(user), 8000, 650)
    _, change = execute(demo_decision(user, context), user, context, access)
    assert metrics.trimmed_tools > 0 and metrics.summarized_turns > 0
    assert context.summary and oversized.trace.result["raw"].startswith("路径详情")
    assert change.status == "ok" and context.facts.max_monthly_rent_cny == 3500
    assert access.actions["action-1"] == initial
    assert access.writes == []
    confirmed = access.resolve_pending_action("action-1", approve=True)
    repeated = access.resolve_pending_action("action-1", approve=True)
    assert confirmed.result == repeated.result
    assert confirmed.result["listing_id"] == "demo-005"
    assert (
        access.appointments["appointment-1"].slot.starts_at.isoformat()
        == "2030-06-06T06:00:00+00:00"
    )
    assert access.writes == ["apply_viewing"]


def test_short_history_grows_past_twelve_turns_without_rewriting_summary():
    context = FixtureBusiness().context
    context.summary = "已有摘要：早期优先考虑近地铁。"
    context.summarized_through = 1
    context.history = [
        Turn(
            id=number,
            text=f"看房记录 {number}",
            reply="收到。",
            mode="demo",
            trace=Trace(tool="respond_to_user", arguments={}),
            metrics=METRICS,
        )
        for number in range(2, 16)
    ]
    original = context.model_copy(deep=True)

    messages, metrics = prepare_messages(context, "继续比较", {}, 20_650, 650)

    assert metrics.estimated_input_tokens < 17_000
    assert metrics.summarized_turns == 0
    assert context == original
    assert [message["content"] for message in messages[2:-2:2]] == [
        turn.text for turn in original.history
    ]


def test_history_compaction_triggers_above_high_watermark_and_stops_at_low_watermark():
    context = FixtureBusiness().context
    context.history = [
        Turn(
            id=number,
            text=f"看房记录 {number}",
            reply="预约前确认步行距离。" * 45 if number <= 8 else "收到。",
            mode="demo",
            trace=Trace(tool="respond_to_user", arguments={}),
            metrics=METRICS,
        )
        for number in range(1, 13)
    ]
    original_history = context.history.copy()
    text = "复盘看房记录"
    # ASCII padding makes the measured input exactly 85% of an integer budget.
    _, baseline = prepare_messages(context, text, {}, 32_000, 650)
    padding = -baseline.estimated_input_tokens % 17
    text += "." * padding
    budget = (baseline.estimated_input_tokens + padding) * 20 // 17

    _, high = prepare_messages(context, text, {}, budget + 650, 650)
    assert high.estimated_input_tokens * 100 == budget * 85
    assert high.summarized_turns == 0
    assert context.history == original_history and not context.summary

    messages, compacted = prepare_messages(context, text + ".", {}, budget + 650, 650)

    assert compacted.estimated_input_tokens * 100 <= budget * 55
    assert 1 < compacted.summarized_turns <= len(original_history) - 4
    assert context.history == original_history[compacted.summarized_turns :]
    assert (
        context.summarized_through
        == original_history[compacted.summarized_turns - 1].id
    )
    assert "用户：看房记录 1\n已处理：respond_to_user（ok）" in context.summary
    assert [
        (index, message[PROMPT_BOUNDARY_MARKER])
        for index, message in enumerate(messages)
        if PROMPT_BOUNDARY_MARKER in message
    ] == [
        (0, "static_prefix"),
        (len(messages) - 3, "history_tail"),
        (len(messages) - 2, "dynamic_tail"),
    ]
    summary, cursor = context.summary, context.summarized_through
    for number in range(13, 16):
        context.history.append(original_history[-1].model_copy(update={"id": number}))
        _, subsequent = prepare_messages(context, text, {}, budget + 650, 650)
        assert subsequent.summarized_turns == 0
        assert (context.summary, context.summarized_through) == (summary, cursor)


@pytest.mark.parametrize(("budget", "retained"), [(8_500, 4), (6_600, 3), (1_000, 0)])
def test_history_keeps_four_turns_until_the_hard_budget_requires_trimming(
    budget, retained
):
    context = FixtureBusiness().context
    context.history = [
        Turn(
            id=number,
            text=f"看房记录 {number}",
            reply="预约前确认步行距离。" * 45,
            mode="demo",
            trace=Trace(tool="respond_to_user", arguments={}),
            metrics=METRICS,
        )
        for number in range(1, 7)
    ]
    if not retained:
        with pytest.raises(AgentError) as error:
            prepare_messages(context, "复盘看房记录", {}, budget + 650, 650)
        assert error.value.code == "context_budget_exceeded"
        return

    _, metrics = prepare_messages(context, "复盘看房记录", {}, budget + 650, 650)

    assert budget * 55 < metrics.estimated_input_tokens * 100 <= budget * 100
    assert [turn.id for turn in context.history] == list(range(7 - retained, 7))
    assert context.summarized_through == 6 - retained


def test_initial_budget_fallback_keeps_the_user_message():
    context = FixtureBusiness().context
    context.preferences_text = "保留原始偏好。" * 280
    original = context.model_copy(deep=True)
    config = AgentSettings(_env_file=None, context_tokens=6500, output_tokens=650)
    model = Model(config)
    text = "请比较通勤。"

    messages, metrics = prepare_messages(
        context, text, {}, config.context_tokens, config.output_tokens, model=model
    )

    system, user = messages
    assert system[PROMPT_BOUNDARY_MARKER] == "static_prefix"
    assert user == {"role": "user", "content": text}
    assert (
        metrics.estimated_input_tokens <= config.context_tokens - config.output_tokens
    )
    assert context == original


def test_viewing_approval_uses_current_budget_and_keeps_action_when_blocked():
    access = FixtureBusiness("pending")
    original = access.actions["action-1"]
    access.context.facts.max_monthly_rent_cny = 3200
    trace = access.resolve_pending_action("action-1", approve=True)
    assert trace.result["code"] == "pending_exceeds_budget"
    assert access.actions["action-1"] == original
    assert access.writes == []


def test_anthropic_tool_choice_retries_invalid_output(monkeypatch):
    model = Model(
        AgentSettings(
            mode="demo",
            model_provider="anthropic",
            model_url="https://model.test/v1",
            model_name="fake",
            model_key="test",
        )
    )
    valid = {
        "type": "tool_use",
        "name": "compare_listings",
        "input": {"listing_refs": ["第一套", "第二套"]},
    }
    outputs = iter([[{"type": "text", "text": "  "}], [valid]])
    requests = []

    def request(outbound):
        requests.append(json.loads(outbound.content))
        return Response(200, json={"content": next(outputs)})

    mock_model_gateway(monkeypatch, request)
    messages = [{"role": "user", "content": "比较前两套"}]
    choice = model.choose(messages, allowed_tools(messages[0]["content"]))
    assert choice == Decision("compare_listings", valid["input"], "model_retry")
    assert len(requests) == 2 and requests[0]["system"] == requests[1]["system"]
    assert requests[0]["messages"] == requests[1]["messages"][:-1]
    assert "上次工具调用无效" in requests[1]["messages"][-1]["content"]


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("valid_retry", [True, False])
def test_default_budget_covers_retry_after_two_comparisons(
    monkeypatch, provider, valid_retry
):
    access = FixtureBusiness()
    context = access.context
    model = Model(
        AgentSettings(
            mode="demo",
            model_provider=provider,
            model_url="https://model.test/v1",
            model_name="fake",
            model_key="test",
            context_tokens=11500,
            output_tokens=650,
        )
    )
    comparison = "比较前两套，通勤到杭州东站。"
    for text, source in (
        ("帮我在杭州找房，月租预算4000元，租12个月。", "model"),
        (comparison, "model_retry"),
        (comparison, "read_only_fallback"),
    ):
        decision = demo_decision(text, context)._replace(source=source)
        reply, trace = execute(decision, text, context, access)
        assert trace.status == "ok"
        if source == "model_retry":
            trace.result["route_notes"] = "地图返回的路线细节。" * 40
        context.history.append(
            Turn(
                id=len(context.history) + 1,
                text=text,
                reply=reply,
                mode="model",
                trace=trace,
                metrics=METRICS,
            )
        )

    user = "安排第一套2030-07-08 10:00到10:30看房。"
    arguments = demo_decision(user, context).arguments
    requests = []

    def request(outbound):
        body = json.loads(outbound.content)
        requests.append(body)
        assert body["messages"][-len(requests)] == {"role": "user", "content": user}
        assert not access.writes
        valid = len(requests) == 2 and valid_retry
        if provider == "anthropic":
            calls = (
                [{"type": "tool_use", "name": "manage_viewing", "input": arguments}]
                if valid
                else []
            )
            return Response(200, json={"content": calls})
        calls = (
            [
                {
                    "function": {
                        "name": "manage_viewing",
                        "arguments": json.dumps(arguments),
                    }
                }
            ]
            if valid
            else []
        )
        return Response(200, json={"choices": [{"message": {"tool_calls": calls}}]})

    mock_model_gateway(monkeypatch, request)
    tools = allowed_tools(user)
    history = context.history.copy()
    messages, metrics = prepare_messages(context, user, tools, 11500, 650, model=model)
    assert metrics.trimmed_tools or metrics.summarized_turns
    assert "items" in history[1].trace.result and "items" in history[2].trace.result
    assert history[1].trace.result["route_notes"].startswith("地图返回")
    if valid_retry:
        decision = decide_turn(user, context, messages, tools, model)
        assert decision.source == "model_retry"
        _, trace = execute(decision, user, context, access, session_id=SESSION_ID)
        assert trace.status == "needs_input"
        assert trace.result["pending_action"]["preview"]["操作类型"] == "新建"
        assert access.writes == ["propose"] and context.pending is None
    else:
        with pytest.raises(ToolOutputError):
            decide_turn(user, context, messages, tools, model)
        assert not access.writes and context.pending is None
    assert not access.appointments and len(requests) == 2
    sizes = [
        estimate_input(
            {
                key: value
                for key, value in body.items()
                if key not in ("model", "temperature", "max_tokens")
            }
        )
        for body in requests
    ]
    assert "上次工具调用无效" not in json.dumps(requests[0], ensure_ascii=False)
    assert "上次工具调用无效" in json.dumps(requests[1], ensure_ascii=False)
    assert sizes[0] < sizes[1] == metrics.estimated_input_tokens
    assert sizes[1] + metrics.output_reserved <= 11500


@pytest.mark.parametrize("second_timeout", [False, True])
def test_transient_transport_error_retries_at_most_once(monkeypatch, second_timeout):
    attempts = []

    def request(message):
        attempts.append(message)
        if len(attempts) == 1 or second_timeout:
            raise ReadTimeout("temporary timeout", request=message)
        return Response(200, json={"success": True})

    monkeypatch.setattr(model_integration, "sleep", lambda _: None)
    with Client(transport=MockTransport(request)) as client:
        if second_timeout:
            with pytest.raises(ReadTimeout):
                model_integration.request_model(client, "https://model.test", {})
        else:
            assert model_integration.request_model(
                client, "https://model.test", {}
            ).json() == {"success": True}
    assert len(attempts) == 2


def test_invalid_calls_fall_back_only_to_explicit_read_only_comparison(monkeypatch):
    model = Model(AgentSettings(mode="demo"))
    access = FixtureBusiness("candidates")
    context = access.context
    attempts = []

    def malformed(messages, *_args, **_kwargs):
        attempts.append(list(messages))
        return [("compare_listings", {"listing_refs": []})]

    monkeypatch.setattr(model, "turn_output", malformed)
    command = "比较前两套，通勤到杭州东站。"
    decision = decide_turn(command, context, [], allowed_tools(command), model)
    _, trace = execute(decision, command, context, access)
    assert len(attempts) == 2 and trace.decision_source == "read_only_fallback"
    assert (
        trace.status == "ok" and trace.arguments["destination"]["address"] == "杭州东站"
    )
    assert trace.result["ids"] == ["demo-005", "demo-006"] and not access.writes

    for unresolved in (
        "比较前两套的通勤。",
        "安排第一套明天看房。",
        "确认之前先比较前两套。",
    ):
        with pytest.raises(ToolOutputError):
            decide_turn(unresolved, context, [], allowed_tools(unresolved), model)
    context.facts.candidates.pop()
    with pytest.raises(ToolOutputError):
        decide_turn(command, context, [], allowed_tools(command), model)


def test_knowledge_filters_other_regions_and_expired_evidence(tmp_path):
    question = "上海租房增加同住人，是否必须书面告知出租人？"
    day = date(2026, 12, 1)
    unfiltered = retrieve(question, "上海", day, filtered=False, path=str(tmp_path))
    filtered = retrieve(question, "上海", day, path=str(tmp_path))
    assert "shanghai-old-cohabit" in {item.id for item in unfiltered}
    assert all(item.applies("上海", day) for item in filtered)


@pytest.mark.parametrize("case", load_cases("tool"), ids=lambda item: item["id"])
def test_offline_annotated_tools(case):
    assert tool_case(case, None)["passed"]


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_session_id_without_bearer_does_not_grant_access():
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get(
            "/api/agent/sessions/0123456789abcdef0123456789abcdef"
        )
    assert response.status_code == 401
