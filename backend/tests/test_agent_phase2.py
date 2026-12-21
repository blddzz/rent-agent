import asyncio
import base64
import json
from datetime import UTC, date, datetime
from threading import Event

import httpx
import pytest
from pydantic import HttpUrl, ValidationError
from test_streaming_parallel_cancel import provider_reply
from test_workspaces import client as client
from test_workspaces import create_session, create_workspace
from test_workspaces import offline_db as offline_db

from app.agent import service, store, stream
from app.agent.context import prepare_messages
from app.agent.models import (
    IMAGE_PROMPT,
    MAX_IMAGE_BYTES,
    Context,
    Facts,
    TurnAttachment,
    TurnInput,
)
from app.agent.policy import Decision, NativeReply, allowed_tools
from app.api import agent
from app.integrations import listing_sources
from app.integrations.listing_source_errors import ListingSourceError
from app.integrations.maps import DemoMap
from app.integrations.model import AgentSettings, Model, estimate_input
from app.rental import listings, viewings

NOW = datetime(2026, 12, 2, 3, tzinfo=UTC)
QUERY = "找杭州预算4000元的真实房源，比较前两套通勤到杭州东站。"
SEARCH = Decision(
    "search_listings",
    {"scope": "platform", "keyword": "西兴", "providers": ["anjuke", "beike"]},
    "model",
)
COMPARE = Decision(
    "compare_listings",
    {
        "listing_refs": ["第一套", "第二套"],
        "destination": {"city": "杭州", "address": "杭州东站"},
    },
    "model",
)
ANSWER = NativeReply("第一套演示估算 42 分钟，第二套缺少地址。")
IMAGE = base64.b64encode(b"offline screenshot fixture data").decode()
PREVIEW = {
    "title": "西兴房源",
    "city": "杭州",
    "monthly_rent_cny": 3500,
    "address": "西兴地铁站",
    "district": "滨江",
    "layout": "一居",
    "area_sqm": 45,
    "monthly_management_fee_cny": 200,
    "agency_fee_cny": 0,
    "source_note": "图片中的待核对报价",
    "risk_notes": ["确认押金金额", "核对月租是否包含管理费"],
}


def config(provider="responses", mode="model"):
    return AgentSettings(
        _env_file=None,
        mode=mode,
        model_provider=provider,
        model_url="https://model.test/v1",
        model_key="test-only",
        model_name="fixture",
    )


def fake_model(monkeypatch, *decisions):
    calls = []
    queued = iter(decisions)

    def choose(self, messages, tools, attachments=(), **_kwargs):
        calls.append((messages, tools, attachments))
        choice = next(queued, None)
        if choice is None:
            prefix = "本轮工具调用及结果：\n"
            assert messages[-2]["content"].startswith(prefix)
            assert len(tools) == 9
            observations = json.loads(messages[-2]["content"].removeprefix(prefix))
            return NativeReply(observations[-1]["summary"])
        decision = choice(messages, tools) if callable(choice) else choice
        return [decision] if isinstance(decision, Decision) else decision

    monkeypatch.setattr(service, "settings", config)
    monkeypatch.setattr(agent, "settings", config)
    monkeypatch.setattr(Model, "choose_many", choose)
    return calls


def session_path(client, **profile):
    workspace = create_workspace(client, **profile)
    session = create_session(client, workspace["id"])
    return workspace["id"], session["id"]


def approve_card(client, workspace, session, turn, status=200):
    action_id = turn.trace.result["pending_action"]["id"]
    response = client.post(
        f"/api/workspaces/{workspace}/sessions/{session}/approvals/{action_id}/approve"
    )
    assert response.status_code == status, response.text
    return response.json()


def external_offer(offer_id, reference, provider, rent, **fields):
    return listings.Listing(
        id=offer_id,
        title=f"西兴 {reference}",
        city="杭州",
        monthly_rent_cny=rent,
        source_kind="external",
        source_name=listing_sources.LABELS[provider],
        snapshot_date=NOW.date(),
        district="滨江",
        layout="一居",
        area_sqm=38,
        **fields,
        external_source=listings.ExternalSource(
            provider=provider,
            reference=reference,
            url=f"https://listings.test/{reference}",
            photo_url=f"https://listings.test/{reference}.png",
            queried_at=NOW,
            rent_from_cny=rent - 100,
            rent_to_cny=rent,
        ),
    )


@pytest.fixture
def external(monkeypatch):
    first = external_offer(
        "source-1",
        "anjuke-1",
        "anjuke",
        3200,
        address="西兴地铁站",
        min_lease_months=3,
        monthly_management_fee_cny=200,
    )
    second = external_offer("source-2", "beike-2", "beike", 3400)
    over_budget = external_offer("source-3", "beike-3", "beike", 4500)
    searches = []
    saves = []

    def search(_orchestrator, query):
        filters = query.listing_filters()
        searches.append((filters, query.providers, query.keyword))
        result = listings.filter_listings([second, first, over_budget], filters)
        return listing_sources.ExternalSearchResult(
            matches=result.matches,
            pending_confirmation=result.pending_confirmation,
            empty_reason=result.empty_reason,
            source_statuses=[
                listing_sources.SourceStatus(
                    provider="anjuke", label="安居客", status="ok", count=1
                ),
                listing_sources.SourceStatus(
                    provider="beike", label="贝壳", status="ok", count=1
                ),
            ],
        )

    def resolve(selection):
        saves.append(selection)
        assert selection.reference == first.external_source.reference
        return first

    monkeypatch.setattr(listing_sources.ListingSourceOrchestrator, "search", search)
    monkeypatch.setattr(listing_sources, "resolve_external", resolve)
    monkeypatch.setattr(service, "get_map_provider", DemoMap)
    return searches, saves


def test_model_chains_live_search_unsaved_comparison_and_final_reply(
    client, external, monkeypatch
):
    workspace, session = session_path(
        client, city="杭州", max_monthly_rent_cny=4000, lease_months=12
    )
    calls = fake_model(monkeypatch, SEARCH, COMPARE, ANSWER)
    turn = service.run_turn(session, None, QUERY, workspace_id=workspace)
    assert not listings.list_listings(workspace_id=workspace)
    assert turn.reply == ANSWER.text
    assert [step.tool for step in turn.trace.steps] == [
        SEARCH.name,
        COMPARE.name,
    ]
    assert turn.trace.tool == COMPARE.name and turn.trace.decision_source == "model"
    assert turn.trace.arguments["listing_ids"] == ["source-1", "source-2"]
    result = turn.trace.result
    assert result["ids"] == ["source-1", "source-2"]
    assert [offer["id"] for offer in result["external_matches"]] == result["ids"]
    assert [status["provider"] for status in result["source_statuses"]] == [
        "anjuke",
        "beike",
    ]
    first, second = result["items"]
    assert first["listing"]["external_source"]["queried_at"] == "2026-12-02T03:00:00Z"
    assert first["costs"]["monthly_known_total_cny"] == 3400
    assert first["commute"]["duration_seconds"] == 42 * 60
    assert second["commute"]["status"] == "missing_origin"
    assert all(len(call[1]) == 9 for call in calls)
    assert "source-1" in calls[1][0][-2]["content"]
    assert "2520" in calls[2][0][-2]["content"]
    context = client.get(f"/api/workspaces/{workspace}/sessions/{session}").json()
    candidate = context["facts"]["candidates"][0]
    assert candidate["reference"] == "anjuke-1"
    assert candidate["photo_url"] == "https://listings.test/anjuke-1.png"
    assert candidate["keyword"] == "西兴" and candidate["area_sqm"] == 38


@pytest.mark.parametrize("duplicate", [True, False])
def test_loop_stops_on_duplicate_arguments_or_step_cap(
    client, external, monkeypatch, duplicate
):
    workspace, session = session_path(client, city="杭州", max_monthly_rent_cny=4000)
    if duplicate:
        decisions = [
            SEARCH,
            SEARCH._replace(arguments=dict(reversed(list(SEARCH.arguments.items())))),
        ]
    else:
        decisions = [
            SEARCH._replace(arguments=SEARCH.arguments | {"keyword": f"关键词{index}"})
            for index in range(service.MAX_AGENT_STEPS)
        ]
        decisions.append(ANSWER)
    calls = fake_model(monkeypatch, *decisions)
    turn = service.run_turn(session, None, QUERY, workspace_id=workspace)
    expected = 1 if duplicate else service.MAX_AGENT_STEPS
    assert len(turn.trace.steps) == expected
    assert len(calls) == expected + 1
    assert len(external[0]) == expected
    if duplicate:
        assert turn.trace.steps[0].summary in turn.reply
    else:
        assert turn.trace.steps[-1].tool == "search_listings"
        assert turn.reply == ANSWER.text
    assert len(turn.trace.result["external_matches"]) == 2


def test_demo_list_search_and_commute_compound_turn(client, monkeypatch):
    monkeypatch.setattr(service, "get_map_provider", DemoMap)
    listings.import_listing(
        listings.ListingInput(
            title="测试一居",
            city="杭州",
            monthly_rent_cny=3100,
            min_lease_months=6,
            address="西兴地铁站",
        )
    )
    session = store.create_session()
    request = "帮我在杭州找房，月租预算4000元，租12个月，并比较前两套通勤到杭州东站"
    turn = service.run_turn(session.id, session.token, request)
    assert [step.tool for step in turn.trace.steps] == [
        "search_listings",
        "compare_listings",
    ]
    assert len(turn.trace.result["matches"]) == len(turn.trace.result["items"]) == 2
    assert turn.trace.result["items"][0]["commute"]["duration_seconds"] == 2520
    assert "演示估算 42 分钟" in turn.reply


def test_search_then_save_updates_workspace_candidate_and_keeps_keyword(
    client, external, monkeypatch
):
    workspace, session = session_path(client, city="杭州", max_monthly_rent_cny=4000)
    fake_model(
        monkeypatch,
        SEARCH,
        Decision("save_external_candidate", {"listing_ref": "第一套"}),
    )
    turn = service.run_turn(
        session, None, "搜索真实房源，并把第一套加入候选。", workspace_id=workspace
    )
    assert [step.tool for step in turn.trace.steps] == [
        SEARCH.name,
        "save_external_candidate",
    ]
    assert turn.trace.status == "needs_input"
    assert turn.trace.result["external_matches"][0]["id"] == "source-1"
    assert not external[1]
    saved = approve_card(client, workspace, session, turn)["result"]
    [selection] = external[1]
    assert (selection.workspace_id, selection.keyword, selection.lease_months) == (
        workspace,
        "西兴",
        6,
    )
    [stored] = listings.list_listings(workspace_id=workspace)
    assert stored.id != "source-1" and stored.id == saved["listing_id"]
    assert not listings.list_listings(["source-1"], workspace_id="default")
    view = client.get(f"/api/workspaces/{workspace}/sessions/{session}").json()
    assert view["facts"]["candidates"][0]["id"] == stored.id
    assert view["facts"]["lease_months"] is None


def test_external_recomparison_uses_confirmed_workspace_fields(
    client, external, monkeypatch
):
    workspace, session = session_path(client, city="杭州", max_monthly_rent_cny=4000)
    fake_model(
        monkeypatch,
        SEARCH,
        Decision("save_external_candidate", {"listing_ref": "anjuke-1"}),
        ANSWER,
        SEARCH,
        COMPARE,
        ANSWER,
    )
    proposal = service.run_turn(
        session, None, "搜索并收藏安居客的第一套。", workspace_id=workspace
    )
    assert proposal.trace.status == "needs_input"
    saved = approve_card(client, workspace, session, proposal)["result"]
    listings.confirm_listing_fields(
        saved["listing_id"],
        listings.ListingCorrection(monthly_rent_cny=3100, monthly_management_fee_cny=0),
    )
    again = service.run_turn(session, None, QUERY, workspace_id=workspace)
    first = again.trace.result["items"][0]
    assert first["listing"]["monthly_rent_cny"] == 3100
    assert first["costs"]["monthly_known_total_cny"] == 3100
    assert (
        first["listing"]["confirmed_fields"]["monthly_management_fee_cny"]["value"] == 0
    )


@pytest.mark.parametrize(
    "tool", ["save_external_candidate", "update_workspace_preferences"]
)
def test_approval_proposal_rolls_back_if_turn_cannot_be_saved(
    client, external, monkeypatch, tool
):
    workspace, session = session_path(client, city="杭州", max_monthly_rent_cny=4000)
    if tool == "save_external_candidate":
        text = "搜索真实房源，保存第一套。"
        fake_model(monkeypatch, SEARCH, Decision(tool, {"listing_ref": "第一套"}))
    else:
        text = "记住我希望靠近地铁。"
        fake_model(monkeypatch, Decision(tool, {"preferences_text": "靠近地铁"}))

    def cannot_save(*args, **kwargs):
        raise RuntimeError("offline fixture turn save failure")

    monkeypatch.setattr(service, "save_turn", cannot_save)
    with pytest.raises(RuntimeError, match="fixture turn save failure"):
        service.run_turn(session, None, text, workspace_id=workspace)
    view = client.get(f"/api/workspaces/{workspace}/sessions/{session}").json()
    assert view["pending_action"] is None
    assert not listings.list_listings(workspace_id=workspace)
    profile = next(
        row for row in client.get("/api/workspaces").json() if row["id"] == workspace
    )
    assert profile["preferences_text"] == ""


@pytest.mark.parametrize(
    "code",
    [
        "source_disabled",
        "source_auth_required",
        "source_verification_required",
        "source_city_unsupported",
        "source_unavailable",
    ],
)
def test_external_provider_errors_block_without_claiming_empty_results(
    client, monkeypatch, code
):
    session = store.create_session()

    def blocked(*args, **kwargs):
        raise ListingSourceError(
            code, "来源暂时无法查询。", 503, setup_command="fixture"
        )

    monkeypatch.setattr(listing_sources.ListingSourceOrchestrator, "search", blocked)
    turn = service.run_turn(
        session.id, session.token, "帮我在杭州查安居客的真实房源，预算4000元。"
    )
    assert turn.trace.tool == SEARCH.name and turn.trace.status == "blocked"
    assert turn.trace.result == {"code": code, "setup_command": "fixture"}
    assert turn.reply == "来源暂时无法查询。"


def test_external_missing_city_or_budget_is_requested_before_calling_source(
    client, external
):
    session = store.create_session()
    turn = service.run_turn(session.id, session.token, "帮我网上找房。")
    assert turn.trace.status == "needs_input"
    assert turn.trace.result["missing_fields"] == ["city", "max_monthly_rent_cny"]
    assert not external[0]


def test_omitted_lease_defaults_only_for_platform_search(client, external):
    workspace, session = session_path(client, city="杭州", max_monthly_rent_cny=4000)

    local = service.run_turn(
        session, None, "只查工作区候选房源。", workspace_id=workspace
    )
    assert local.trace.result["missing_fields"] == ["lease_months"]
    assert not external[0]

    platform = service.run_turn(
        session, None, "帮我在安居客找房。", workspace_id=workspace
    )
    assert platform.trace.status == "ok"
    assert platform.trace.arguments["lease_months"] == 6
    assert "暂按 6 个月" in platform.reply
    assert (
        client.get(f"/api/workspaces/{workspace}/sessions/{session}").json()["facts"][
            "lease_months"
        ]
        is None
    )


def test_preview_only_import_requires_consent_and_keeps_risk_notes(client, monkeypatch):
    workspace, session = session_path(client, city="杭州")
    source = "中介原文：滨江一居，月租 3200 元，中介费 0 元。先核对，别保存。"
    review = NativeReply(
        "**滨江一居**月租 3200 元，中介费 0 元。押金和最短租期待核对。"
    )
    save = Decision("import_listing", PREVIEW | {"source_note": source})
    fake_model(monkeypatch, review, save, ANSWER, save)
    read = service.run_turn(session, None, source, workspace_id=workspace)
    assert read.trace.tool == "direct_reply" and not read.trace.steps
    assert all(term in read.reply for term in ("中介费 0 元", "押金", "最短租期"))
    assert "pending_action" not in read.trace.result
    assert not listings.list_listings(workspace_id=workspace)
    blocked = service.run_turn(session, None, "暂不导入。", workspace_id=workspace)
    assert blocked.trace.status == "blocked" and not listings.list_listings(
        workspace_id=workspace
    )
    proposal = service.run_turn(
        session, None, "核对好了，导入这个房源。", workspace_id=workspace
    )
    assert proposal.trace.status == "needs_input"
    assert not listings.list_listings(workspace_id=workspace)
    saved = approve_card(client, workspace, session, proposal)["result"]
    assert saved["risk_notes"] == PREVIEW["risk_notes"]
    [stored] = listings.list_listings(workspace_id=workspace)
    assert stored.id == saved["listing_id"]
    assert stored.source_note == source
    assert (stored.district, stored.monthly_management_fee_cny, stored.deposit_cny) == (
        "滨江",
        200,
        None,
    )


def test_declined_platform_save_is_blocked_without_an_approval(
    client, monkeypatch, external
):
    workspace, session = session_path(
        client, city="杭州", max_monthly_rent_cny=4000, lease_months=6
    )
    save = Decision("save_external_candidate", {"listing_ref": "第一套"}, "model")
    fake_model(monkeypatch, SEARCH, ANSWER, save, ANSWER)
    service.run_turn(session, None, QUERY, workspace_id=workspace)
    turn = service.run_turn(session, None, "第一套先别保存。", workspace_id=workspace)

    assert turn.trace.status == "blocked"
    assert turn.trace.result["code"] == "save_not_requested"
    assert not external[1]
    assert not listings.list_listings(workspace_id=workspace)
    assert (
        store.read_session(
            session, None, None, "model", workspace_id=workspace
        ).pending_action
        is None
    )


def test_preferences_persist_to_workspace_and_survive_new_session(client, monkeypatch):
    workspace, session = session_path(
        client, city="杭州", destination_address="原目的地"
    )
    first = Decision(
        "update_workspace_preferences",
        {"preferences_text": "靠近地铁", "destination_address": "杭州东站"},
    )
    second = Decision(
        "update_workspace_preferences", {"preferences_text": "靠近地铁，可养猫"}
    )
    fake_model(monkeypatch, first, ANSWER, second)
    turn = service.run_turn(
        session, None, "记住我希望靠近地铁，通勤去杭州东站。", workspace_id=workspace
    )
    assert turn.trace.status == "needs_input"
    approved = approve_card(client, workspace, session, turn)
    assert approved["result"] == {
        "workspace_id": workspace,
        **first.arguments,
    }
    new_session = create_session(client, workspace)["id"]
    turn = service.run_turn(
        new_session, None, "更新偏好，加上可养猫。", workspace_id=workspace
    )
    assert turn.trace.status == "needs_input"
    approved = approve_card(client, workspace, new_session, turn)
    assert approved["result"]["destination_address"] == "杭州东站"
    profile = next(
        row for row in client.get("/api/workspaces").json() if row["id"] == workspace
    )
    assert profile["preferences_text"] == "靠近地铁，可养猫"


@pytest.fixture
def anyio_backend():
    return "asyncio"


def decode_event(frame):
    kind, payload = frame.strip().splitlines()
    return kind.removeprefix("event: "), json.loads(payload.removeprefix("data: "))


@pytest.mark.anyio
async def test_live_sse_yields_each_step_before_durable_completion(
    client, external, monkeypatch
):
    workspace, session = session_path(client, city="杭州", max_monthly_rent_cny=4000)
    release = Event()

    def wait_for_client(*_):
        assert release.wait(5)
        return COMPARE

    fake_model(monkeypatch, SEARCH, wait_for_client, ANSWER)
    request = store.register_turn(
        session, None, "a" * 32, QUERY, workspace_id=workspace
    )
    progress = stream.start_turn(session, None, request, workspace_id=workspace)
    events = stream.stream_turn(session, request, progress)
    try:
        first_step = [
            decode_event(await asyncio.wait_for(anext(events), 4)) for _ in range(3)
        ]
        assert [(status["stage"], status["step"]) for kind, status in first_step] == [
            ("planning", 1),
            ("tool_started", 1),
            ("tool_finished", 1),
        ]
        assert all(kind == "progress" for kind, _ in first_step)
        assert store.turn_request_status(session, request.request_id).turn is None
    finally:
        release.set()
    remaining = [decode_event(frame) async for frame in events]
    assert [
        (status["stage"], status["step"])
        for kind, status in remaining
        if kind == "progress"
    ] == [
        ("planning", 2),
        ("tool_started", 2),
        ("tool_finished", 2),
        ("planning", 3),
    ]
    assert remaining[-1][0] == "completed"
    status = store.turn_request_status(session, request.request_id)
    replayed = [
        decode_event(frame) async for frame in stream.stream_turn(session, status)
    ]
    assert replayed == first_step + remaining[:-2] + remaining[-1:]
    assert len(external[0]) == 1


def test_attachment_validates_data_url_limits_and_attachment_only_prompt():
    attachment = TurnAttachment(
        mime_type="image/png",
        data_base64=f"data:image/png;base64,{IMAGE}",
        filename=" a.png ",
    )
    turn = TurnInput(attachments=[attachment])
    assert attachment.data_base64 == IMAGE and attachment.filename == "a.png"
    assert (
        turn.text == IMAGE_PROMPT
        and turn.display_text == IMAGE_PROMPT + "\n[附带 1 张图片：a.png]"
    )
    for value in (
        "!" * 24,
        f"data:image/jpeg;base64,{IMAGE}",
        "data:image/png;base64,YQ==",
        "A" * 5_500_001,
    ):
        with pytest.raises(ValidationError):
            TurnAttachment(mime_type="image/png", data_base64=value)
    # A size within the encoded limit can still exceed the decoded limit.
    too_big = base64.b64encode(b"x" * (MAX_IMAGE_BYTES + 1)).decode()
    assert len(too_big) < 5_500_000
    with pytest.raises(ValidationError):
        TurnAttachment(mime_type="image/png", data_base64=too_big)
    with pytest.raises(ValidationError):
        TurnInput(text="   ")
    with pytest.raises(ValidationError):
        TurnInput(attachments=[attachment] * 4)


@pytest.mark.parametrize("provider", ["responses", "openai", "anthropic"])
def test_provider_model_choice_receives_images_and_estimates_constant_size(
    provider, monkeypatch
):
    model = Model(config(provider))
    attachment = TurnAttachment(
        mime_type="image/webp", data_base64=base64.b64encode(b"x" * 1_000_000).decode()
    )
    review = "月租 3200 元，押金与最短租期待核对。"
    tools = allowed_tools(IMAGE_PROMPT, mode="model")
    messages = [
        {"role": "system", "content": "图片处理"},
        {"role": "user", "content": IMAGE_PROMPT},
    ]
    model_options = model.tool_options(tools)
    small = TurnAttachment(mime_type=attachment.mime_type, data_base64=IMAGE)
    estimated = model.estimate_tool_input(messages, model_options, [attachment] * 3)
    assert estimated == model.estimate_tool_input(messages, model_options, [small] * 3)
    assert (
        estimated >= estimate_input(model.input_fields(messages, model_options)) + 3600
    )
    assert estimated + model.config.output_tokens < model.config.context_tokens
    context = Context(
        facts=Facts(),
        pending=None,
        summary="",
        summarized_through=0,
        history=[],
        now=NOW,
    )
    _, metrics = prepare_messages(
        context,
        IMAGE_PROMPT,
        tools,
        model.config.context_tokens,
        model.config.output_tokens,
        model=model,
        attachments=[attachment] * 3,
    )
    assert metrics.estimated_input_tokens > estimated

    def gateway(request):
        body = json.loads(request.content)
        blocks = body["input" if provider == "responses" else "messages"][-1]["content"]
        text, *images = blocks
        assert text == {
            "type": "input_text" if provider == "responses" else "text",
            "text": IMAGE_PROMPT,
        }
        if provider == "responses":
            image = {
                "type": "input_image",
                "image_url": f"data:image/webp;base64,{attachment.data_base64}",
            }
        elif provider == "openai":
            image = {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/webp;base64,{attachment.data_base64}"
                },
            }
        else:
            image = {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/webp",
                    "data": attachment.data_base64,
                },
            }
        assert images == [image] * 3
        return provider_reply(provider, [], text=review)

    client_class = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kwargs: client_class(transport=httpx.MockTransport(gateway), **kwargs),
    )
    decision = model.choose(messages, tools, [attachment] * 3)
    assert decision == NativeReply(review)
    assert messages[-1]["content"] == IMAGE_PROMPT


@pytest.mark.parametrize("route", ["workspace_stream", "legacy_stream", "legacy_sync"])
def test_attachments_stay_in_memory_and_sql_persists_only_safe_display_text(
    client, offline_db, monkeypatch, route
):
    if route == "workspace_stream":
        workspace, session_id = session_path(client, city="杭州")
        endpoint = f"/api/workspaces/{workspace}/sessions/{session_id}/turns/stream"
        headers = {}
    else:
        session = store.create_session()
        session_id = session.id
        endpoint = f"/api/agent/sessions/{session_id}/turns"
        if route == "legacy_stream":
            endpoint += "/stream"
        headers = {"Authorization": f"Bearer {session.token}"}
    calls = fake_model(
        monkeypatch,
        NativeReply(f"月租 3200 元。data:image/png;base64,{IMAGE}"),
    )
    body = {
        "attachments": [
            {"mime_type": "image/png", "data_base64": IMAGE, "filename": "房源.png"}
        ]
    }
    if route.endswith("_stream"):
        body["request_id"] = "b" * 32
    result = client.post(endpoint, json=body, headers=headers)
    assert result.status_code in (200, 201)
    assert IMAGE not in result.text
    assert (
        calls[0][0][-1]["content"] == IMAGE_PROMPT
        and calls[0][2][0].data_base64 == IMAGE
    )
    assert len(calls) == 1
    assert "月租 3200 元" in result.text
    assert "pending_action" not in result.text
    with offline_db() as connection, connection.cursor() as cursor:
        cursor.execute(
            "SELECT user_text FROM agent_turns WHERE session_id = %s", (session_id,)
        )
        assert (
            cursor.fetchone()["user_text"]
            == IMAGE_PROMPT + "\n[附带 1 张图片：房源.png]"
        )
        cursor.execute(
            "SELECT user_text FROM agent_turn_requests WHERE session_id = %s",
            (session_id,),
        )
        row = cursor.fetchone()
        if route.endswith("_stream"):
            assert row["user_text"] == IMAGE_PROMPT + "\n[附带 1 张图片：房源.png]"
        cursor.execute("SELECT tool_run_json FROM agent_tool_runs")
        assert IMAGE not in cursor.fetchone()["tool_run_json"]
    invalid = client.post(
        endpoint, json=body | {"attachments": body["attachments"] * 4}, headers=headers
    )
    assert invalid.status_code == 422 and IMAGE not in invalid.text


def test_demo_viewing_waits_for_explicit_approval_of_save_and_viewing(
    client, external, monkeypatch
):
    workspace, session = session_path(
        client, city="杭州", max_monthly_rent_cny=4000, lease_months=6
    )
    fake_model(monkeypatch, SEARCH, ANSWER)
    first_turn = service.run_turn(
        session, None, "帮我找杭州真实房源", workspace_id=workspace
    )
    assert first_turn.trace.status == "ok"
    assert listings.list_listings(workspace_id=workspace) == []

    monkeypatch.setattr(service, "settings", lambda: config(mode="demo"))
    second_turn = service.run_turn(
        session,
        None,
        "安排第一套看房，2030-06-05 10:00 到 10:30",
        workspace_id=workspace,
    )
    assert second_turn.trace.status == "needs_input"
    assert second_turn.trace.tool == "manage_viewing"
    assert (
        second_turn.trace.result["pending_action"]["tool"] == "save_external_candidate"
    )
    assert "批准保存后" in second_turn.reply
    assert listings.list_listings(workspace_id=workspace) == []

    saved_turn = service.run_turn(session, None, "批准", workspace_id=workspace)
    [saved] = listings.list_listings(workspace_id=workspace)
    assert saved_turn.trace.result["listing_id"] == saved.id

    proposed = service.run_turn(
        session,
        None,
        "安排第一套看房，2030-06-05 10:00 到 10:30",
        workspace_id=workspace,
    )
    assert proposed.trace.result["pending_action"]["tool"] == "manage_viewing"
    assert viewings.get_schedule(workspace_id=workspace).appointments == []
    approved = service.run_turn(session, None, "批准", workspace_id=workspace)
    [appointment] = viewings.get_schedule(workspace_id=workspace).appointments
    assert approved.trace.result["appointment_id"] == appointment.id
    assert appointment.listing_id == saved.id


def test_compare_keeps_same_store_url_external_rooms_distinct_when_one_is_saved(
    client, monkeypatch
):
    workspace, session = session_path(
        client, city="杭州", max_monthly_rent_cny=4000, lease_months=6
    )
    shared_url = HttpUrl("https://www.iguanyu.com/hz/guanyudetail/87/336")
    room_a = external_offer("guanyu-a", "87:336:a", "guanyu", 939, address="杭州大江东")
    room_a = room_a.model_copy(
        update={
            "title": "冠寓·简约阳光单间B",
            "external_source": room_a.external_source.model_copy(
                update={"url": shared_url}
            ),
        }
    )
    room_b = external_offer(
        "guanyu-b", "87:336:b", "guanyu", 1070, address="杭州大江东"
    )
    room_b = room_b.model_copy(
        update={
            "title": "冠寓·舒适温馨单间B",
            "external_source": room_b.external_source.model_copy(
                update={"url": shared_url}
            ),
        }
    )
    listings.save_external_listing(room_a, workspace_id=workspace)

    def search(_orchestrator, _query):
        return listing_sources.ExternalSearchResult(
            matches=[room_a, room_b],
            pending_confirmation=[],
            empty_reason=None,
            source_statuses=[
                listing_sources.SourceStatus(
                    provider="guanyu", label="龙湖冠寓", status="ok", count=2
                )
            ],
        )

    monkeypatch.setattr(listing_sources.ListingSourceOrchestrator, "search", search)
    monkeypatch.setattr(service, "get_map_provider", DemoMap)
    fake_model(monkeypatch, SEARCH, COMPARE, ANSWER)
    turn = service.run_turn(session, None, QUERY, workspace_id=workspace)
    items = turn.trace.result["items"]
    assert [item["listing"]["title"] for item in items] == [
        "冠寓·简约阳光单间B",
        "冠寓·舒适温馨单间B",
    ]
    assert [item["listing"]["monthly_rent_cny"] for item in items] == [939, 1070]


@pytest.mark.parametrize("text", ["这两套似乎值得考虑。", "帮我选两三套加入候选呗。"])
def test_batch_save_reuses_candidates_and_discloses_beijing_snapshot_date(
    client, monkeypatch, text
):
    workspace, session = session_path(
        client, city="杭州", max_monthly_rent_cny=4000, lease_months=6
    )
    stale = external_offer(
        "stale",
        "anjuke-stale",
        "anjuke",
        3100,
        min_lease_months=3,
        source_note="挂牌原说明",
    )
    stale.external_source.queried_at = datetime(2026, 12, 1, 18, tzinfo=UTC)
    stale.snapshot_date = date(2026, 12, 1)
    live = external_offer("fresh", "beike-live", "beike", 3400, min_lease_months=6)
    monkeypatch.setattr(
        listing_sources.ListingSourceOrchestrator,
        "search",
        lambda *_args, **_kwargs: listing_sources.ExternalSearchResult(
            matches=[stale, live], pending_confirmation=[], empty_reason=None
        ),
    )

    def resolve(selection):
        if selection.reference == "beike-live":
            return live
        raise listing_sources.ListingSourceError(
            "source_offer_missing", "挂牌已不在本页", 404
        )

    monkeypatch.setattr(listing_sources, "resolve_external", resolve)
    save = Decision(
        "save_external_candidate",
        {
            "listing_ref": "第一套",
            "listing_refs": ["第一套", " anjuke-stale ", "第二套"],
        },
        "model",
    )
    fake_model(monkeypatch, SEARCH, ANSWER, save)
    service.run_turn(session, None, QUERY, workspace_id=workspace)
    turn = service.run_turn(session, None, text, workspace_id=workspace)
    assert turn.trace.status == "needs_input"
    preview = turn.trace.result["pending_action"]["preview"]
    assert preview["房源数量"] == 2 and len(preview["房源列表"]) == 2
    assert not listings.list_listings(workspace_id=workspace)
    result = approve_card(client, workspace, session, turn)["result"]
    assert result["saved_count"] == 2
    assert result["listing_ids"][0] == result["listing_id"]
    assert result["listings"][0] == result["listing"]
    saved = listings.list_listings(workspace_id=workspace)
    by_ref = {item.external_source.reference: item for item in saved}
    fallback = by_ref["anjuke-stale"]
    assert fallback.external_source.snapshot_fallback is True
    assert by_ref["beike-live"].external_source.snapshot_fallback is False
    assert result["snapshot_fallback_ids"] == [fallback.id]
    assert fallback.snapshot_date.isoformat() == "2026-12-01"
    disclosure = "按 2026-12-01 查询快照保存，实时核验未命中，在租状态待核实，联系前请先核实在租状态"
    assert fallback.source_note == f"挂牌原说明；{disclosure}"
    assert any(disclosure in record["source_note"] for record in result["listings"])
    fake_model(monkeypatch, save)
    proposed_again = service.run_turn(
        session, None, "把第一套和第二套都加入候选。", workspace_id=workspace
    )
    assert proposed_again.trace.status == "needs_input"
    repeated = approve_card(client, workspace, session, proposed_again)["result"]
    assert repeated["listing_ids"] == result["listing_ids"]
    assert len(listings.list_listings(workspace_id=workspace)) == 2


@pytest.mark.parametrize("text", ["第二套也有点意思。", "请把这两套加入候选。"])
def test_incomplete_snapshot_blocks_batch_without_saving_first_listing(
    client, monkeypatch, text
):
    workspace, session = session_path(client, city="杭州", max_monthly_rent_cny=4000)
    valid = external_offer("fresh", "anjuke-1", "anjuke", 3100, min_lease_months=3)
    incomplete = external_offer("incomplete", "beike-missing", "beike", 3400)
    monkeypatch.setattr(
        listing_sources.ListingSourceOrchestrator,
        "search",
        lambda *_args, **_kwargs: listing_sources.ExternalSearchResult(
            matches=[valid], pending_confirmation=[incomplete], empty_reason=None
        ),
    )

    def resolve(selection):
        if selection.reference == "anjuke-1":
            return valid
        raise listing_sources.ListingSourceError(
            "source_offer_missing", "实时核验未命中", 404
        )

    monkeypatch.setattr(listing_sources, "resolve_external", resolve)
    fake_model(
        monkeypatch,
        SEARCH,
        ANSWER,
        Decision("save_external_candidate", {"listing_refs": ["第一套", "第二套"]}),
        ANSWER,
    )
    service.run_turn(session, None, QUERY, workspace_id=workspace)
    with store.connect() as connection, connection.cursor() as cursor:
        row = store.authorized_session(cursor, session, None, workspace_id=workspace)
        facts = Facts.model_validate_json(row["facts_json"])
        facts.candidates[1].url = None
        cursor.execute(
            "UPDATE agent_sessions SET facts_json = %s WHERE id = %s",
            (facts.model_dump_json(), session),
        )
    turn = service.run_turn(session, None, text, workspace_id=workspace)
    assert turn.trace.status == "needs_input"
    rejected = approve_card(client, workspace, session, turn, status=404)
    assert rejected["detail"]["code"] == "source_offer_missing"
    assert listings.list_listings(workspace_id=workspace) == []


def test_question_about_saving_requires_a_pending_action(client, external, monkeypatch):
    workspace, session = session_path(client, city="杭州", max_monthly_rent_cny=4000)
    save = Decision("save_external_candidate", {"listing_ref": "第一套"}, "model")
    fake_model(monkeypatch, SEARCH, ANSWER, save, ANSWER)
    service.run_turn(session, None, QUERY, workspace_id=workspace)

    turn = service.run_turn(
        session, None, "如果我把第一套保存到候选，后面会怎样？", workspace_id=workspace
    )

    assert turn.trace.status == "needs_input"
    assert turn.trace.result["pending_action"]["status"] == "pending"
    assert not external[1] and not listings.list_listings(workspace_id=workspace)
