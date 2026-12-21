import json
from datetime import UTC, datetime

import httpx
import pytest
from test_external_search_stream import install_orchestrator
from test_sqlite_backend import MANUAL, SLOT
from test_sqlite_backend import database_file as database_file
from test_streaming_parallel_cancel import provider_reply
from test_turn_runner import run_turn, session_view, workspace_state
from test_turn_runner import session as session

from app.agent import service, store
from app.agent.models import PROMPT_BOUNDARY_MARKER, TurnAttachment
from app.agent.policy import allowed_tools
from app.integrations import model
from app.rental import listings, memories, skills, workspaces


def gateway(monkeypatch, provider, *responses):
    config = model.AgentSettings(
        _env_file=None,
        mode="model",
        model_provider=provider,
        model_url="https://model.test/v1",
        model_name="fixture",
        model_key="test-only",
    )
    monkeypatch.setattr(service, "settings", lambda: config)
    requests = []
    replies = iter(responses)

    def handle(request):
        assert request.url.host == "model.test"
        requests.append(json.loads(request.content))
        reply = next(replies)
        return (
            provider_reply(provider, [], text=reply)
            if isinstance(reply, str)
            else provider_reply(provider, reply)
        )

    client = httpx.Client
    monkeypatch.setattr(
        model.httpx,
        "Client",
        lambda **kwargs: client(transport=httpx.MockTransport(handle), **kwargs),
    )
    return requests


def tool(name, **arguments):
    return [(name, arguments)]


def tool_contract(body):
    return json.dumps(
        {
            key: body[key]
            for key in ("tools", "tool_choice", "parallel_tool_calls")
            if key in body
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()


def wire_prompt(body):
    if "instructions" in body:
        return body["instructions"], body["input"]
    if "system" in body:
        system = "\n".join(block["text"] for block in body["system"])
        dialogue = []
        for message in body["messages"]:
            content = message["content"]
            if isinstance(content, list) and all(
                part["type"] == "text" for part in content
            ):
                message = message | {
                    "content": "".join(part["text"] for part in content)
                }
            dialogue.append(message)
        return system, dialogue
    system, *dialogue = body["messages"]
    assert set(system) == {"role", "content"} and system["role"] == "system"
    return system["content"], dialogue


@pytest.mark.parametrize("provider", ["openai", "responses", "anthropic"])
def test_model_turn_freezes_dynamic_tail_and_only_appends_steps(
    session, monkeypatch, provider
):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 6, 5, 17, 23, 48, 123456, tzinfo=UTC)

    monkeypatch.setattr(store, "datetime", Clock)
    boundaries = []
    choose_many = model.Model.choose_many

    def observe(model, messages, *args, **kwargs):
        boundaries.append([message.get(PROMPT_BOUNDARY_MARKER) for message in messages])
        return choose_many(model, messages, *args, **kwargs)

    monkeypatch.setattr(model.Model, "choose_many", observe)
    requests = gateway(
        monkeypatch,
        provider,
        tool("search_listings", scope="workspace", max_monthly_rent_cny=3600),
        tool("list_viewings"),
        "已核对工作区房源和看房预约。",
    )

    turn = run_turn(session, "按 3600 元查工作区房源，再看看已有预约。")

    assert [step.tool for step in turn.trace.steps] == [
        "search_listings",
        "list_viewings",
    ]
    first, second, third = map(wire_prompt, requests)
    assert first[0] == second[0] == third[0]
    assert "结构化事实：" not in first[0]
    dialogue = first[1]
    assert len(dialogue) == 2
    assert "2026-06-06T01:23+08:00 星期六" in dialogue[0]["content"]
    assert dialogue[1] == {"role": "user", "content": turn.text}
    assert second[1][: len(dialogue)] == dialogue
    assert third[1][: len(second[1])] == second[1]
    assert len(second[1]) - len(dialogue) == len(third[1]) - len(second[1]) == 2
    assert "search_listings" in second[1][-2]["content"]
    assert "list_viewings" in third[1][-2]["content"]
    assert "search_listings" not in third[1][-2]["content"]
    initial_boundaries = ["static_prefix", "dynamic_tail", None]
    step_boundaries = ["step_observation", None]
    assert boundaries == [
        initial_boundaries,
        initial_boundaries + step_boundaries,
        initial_boundaries + step_boundaries * 2,
    ]
    for body in requests:
        assert len(body["tools"]) == 9
        assert tool_contract(body) == tool_contract(requests[0])
        if provider == "anthropic":
            assert body["tool_choice"] == {
                "type": "auto",
                "disable_parallel_tool_use": False,
            }
        else:
            assert body["tool_choice"] == "auto"
            assert body["parallel_tool_calls"] is True
        assert all(
            set(message) == {"role", "content"} for message in wire_prompt(body)[1]
        )


@pytest.mark.parametrize("provider", ["openai", "responses", "anthropic"])
def test_format_retry_and_next_step_keep_the_entire_wire_prefix(
    session, monkeypatch, provider
):
    requests = gateway(
        monkeypatch,
        provider,
        [],
        tool("list_viewings"),
        "当前没有预约。",
    )

    turn = run_turn(session, "看一下我的看房预约。")

    assert turn.reply == "当前没有预约。"
    initial, retry, followup = map(wire_prompt, requests)
    assert initial[0] == retry[0] == followup[0]
    assert retry[1][:-1] == initial[1]
    assert "上次工具调用无效" in retry[1][-1]["content"]
    assert followup[1][:-2] == retry[1]
    assert "list_viewings" in followup[1][-2]["content"]
    for body in requests[1:]:
        assert body["tools"] == requests[0]["tools"]
        assert body.get("parallel_tool_calls") == requests[0].get("parallel_tool_calls")
        assert body["tool_choice"] == requests[0]["tool_choice"]


def test_format_retry_keeps_images_on_the_original_user_message(monkeypatch):
    requests = gateway(monkeypatch, "openai", [], tool("list_viewings"))
    planner = model.Model(service.settings())
    prompt = [{"role": "user", "content": "查看这张图片和看房安排。"}]
    attachment = TurnAttachment(mime_type="image/png", data_base64="YWJjZGVmZ2hpamts")

    planner.choose(
        prompt, allowed_tools(prompt[0]["content"], mode="model"), [attachment]
    )

    first, retried = requests
    assert retried["messages"][:-1] == first["messages"]
    assert "上次工具调用无效" in retried["messages"][-1]["content"]


@pytest.mark.parametrize("arguments", [{"preferences_text": "不要临街"}, {}])
def test_second_write_after_pending_approval_is_rejected_with_full_tool_pool(
    session, monkeypatch, arguments
):
    requests = gateway(
        monkeypatch,
        "openai",
        tool("update_workspace_preferences", preferences_text="靠近地铁"),
        tool("update_workspace_preferences", **arguments),
    )

    turn = run_turn(session, "请更新工作区偏好为靠近地铁。")

    assert [step.tool for step in turn.trace.steps] == ["update_workspace_preferences"]
    assert "靠近地铁" in json.dumps(
        turn.trace.result["pending_action"], ensure_ascii=False
    )
    assert "请批准或拒绝" in turn.reply
    assert turn.trace.result["followup_error"] == "final_reply_required"
    assert workspace_state(session).preferences_text == ""
    first, followup = requests
    assert followup["tools"] == first["tools"]
    assert first["parallel_tool_calls"] is followup["parallel_tool_calls"] is True
    assert "不要再调用任何工具" in followup["messages"][-1]["content"]


@pytest.mark.parametrize("provider", ["openai", "responses", "anthropic"])
def test_workspace_changes_only_affect_the_new_tail_and_history_appends(
    session, monkeypatch, provider
):
    workspace_id = session.workspace_id
    skill = skills.create_skill(
        workspace_id,
        skills.WorkspaceSkillCreate(name="核对噪声", instructions="关窗听噪声。"),
    )
    requests = gateway(
        monkeypatch,
        provider,
        *(reply for reply in ("收到。", "已了解。", "可以。", "你好。")),
    )
    first = run_turn(session, "先记录找房进度。")
    second = run_turn(session, "现在还在比较。")
    listing = listings.import_listing(
        listings.ListingInput(**MANUAL), workspace_id=workspace_id
    )
    memories.create_memory(
        workspace_id, memories.WorkspaceMemoryCreate(content="优先采光好的开间。")
    )
    skills.update_skill(
        workspace_id, skill.id, skills.WorkspaceSkillUpdate(enabled=False)
    )
    run_turn(session, "现在有哪些变化？")
    other = workspaces.create_workspace(workspaces.WorkspaceCreate(name="另一个工作区"))
    run_turn(store.create_workspace_session(other.id, None), "你好。")

    one, two, three, separate = map(wire_prompt, requests)
    assert one[0] == two[0] == three[0] == separate[0]
    assert all(tool_contract(body) == tool_contract(requests[0]) for body in requests)
    assert two[1][0] == {"role": "user", "content": first.text}
    assert three[1][:2] == two[1][:2]
    assert three[1][2] == {"role": "user", "content": second.text}
    assert three[1][3]["content"].startswith(second.reply)
    old = two[1][-2]["content"]
    new = three[1][-2]["content"]
    assert "关窗听噪声。" in old and "关窗听噪声。" not in new
    assert listing.title not in old and listing.title in new
    assert "优先采光好的开间。" not in old and "优先采光好的开间。" in new
    assert listing.title not in separate[1][-2]["content"]


def test_viewing_approval_gets_one_finish_step_and_rejects_a_second_proposal(
    session, monkeypatch
):
    listing = listings.import_listing(
        listings.ListingInput(**MANUAL), workspace_id=session.workspace_id
    )
    requests = gateway(
        monkeypatch,
        "openai",
        tool("search_listings", scope="workspace"),
        tool("manage_viewing", operation="create", listing_ref=listing.id, slot=SLOT),
        tool(
            "manage_viewing",
            operation="create",
            listing_ref=listing.id,
            slot=SLOT | {"ends_at": "2030-06-05T10:00:00+08:00"},
        ),
    )

    turn = run_turn(session, f"请安排{listing.title}在 2030 年 6 月 5 日 9 点看房。")

    search_step, draft_step = turn.trace.steps
    assert search_step.tool == "search_listings"
    assert draft_step.status == "needs_input"
    assert "请批准或拒绝" in turn.reply
    assert turn.trace.result["followup_error"] == "final_reply_required"
    view = session_view(session)
    assert view.pending is None
    assert (
        view.pending_action
        and view.pending_action.id == draft_step.result["pending_action"]["id"]
    )
    first, _, followup = requests
    assert first["tools"] == followup["tools"]
    assert first["parallel_tool_calls"] is followup["parallel_tool_calls"] is True
    assert "不要再调用任何工具" in followup["messages"][-1]["content"]


def test_tool_cap_rejects_another_call_and_summarizes(session, monkeypatch):
    requests = gateway(
        monkeypatch,
        "openai",
        *(
            tool(
                "search_listings", scope="workspace", max_monthly_rent_cny=3200 + index
            )
            for index in range(service.MAX_AGENT_STEPS)
        ),
        tool("update_workspace_preferences", preferences_text="靠近地铁"),
    )

    turn = run_turn(session, "逐档比较不同月租上限的候选，并更新工作区偏好为靠近地铁。")

    assert [step.tool for step in turn.trace.steps] == [
        "search_listings"
    ] * service.MAX_AGENT_STEPS
    assert [
        step.result["effective_criteria"]["max_monthly_rent_cny"]
        for step in turn.trace.steps
    ] == list(range(3200, 3212))
    assert turn.trace.result["followup_error"] == "final_reply_required"
    assert turn.reply and session_view(session).pending_action is None
    assert all(
        body["tools"] == requests[0]["tools"] and body["parallel_tool_calls"]
        for body in requests
    )
    assert (
        "已到工具步数上限。请直接用中文自然语言回复用户，不要再调用任何工具"
        in requests[-1]["messages"][-1]["content"]
    )


def test_missing_district_rejects_repeat_platform_call_and_reports_observation(
    session, monkeypatch
):
    workspaces.update_workspace(
        session.workspace_id,
        workspaces.WorkspaceUpdate(destination_address="无名办公点甲乙"),
    )

    def unexpected_fetch(*_args):
        pytest.fail("缺少行政区时不应访问房源来源")

    install_orchestrator(monkeypatch, ["guanyu"], fetch_page=unexpected_fetch)
    search = tool("search_listings", scope="platform", providers=["guanyu"])
    requests = gateway(
        monkeypatch,
        "openai",
        search,
        search,
        "请补充行政区，或回复全城找房。",
    )

    turn = run_turn(session, "帮我在冠寓找房。")

    assert turn.trace.status == "needs_input"
    assert turn.trace.result["missing"] == ["destination_district"]
    original, refused = turn.trace.steps
    assert original.tool == refused.tool == "search_listings"
    assert original.arguments["scope"] == refused.arguments["scope"] == "platform"
    assert (
        refused.status == "blocked"
        and refused.result["code"] == "destination_district_required"
    )
    assert turn.reply == "请补充行政区，或回复全城找房。"
    assert all(
        body["tools"] == requests[0]["tools"] and body["parallel_tool_calls"]
        for body in requests
    )
    assert (
        "本轮不要再用 scope=platform 调用 search_listings"
        in requests[1]["messages"][-1]["content"]
    )
    assert "destination_district_required" in requests[2]["messages"][-2]["content"]
