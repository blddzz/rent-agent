import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from threading import Barrier

import pytest
from fastapi.testclient import TestClient
from test_agent_phase2 import PREVIEW, SEARCH, config, fake_model
from test_agent_phase2 import external as external
from test_workspaces import create_session, create_workspace, legacy_proposal, stream

from app.agent import approvals, service, store
from app.agent.context import prepare_messages
from app.agent.policy import Decision, NativeReply, allowed_tools
from app.db import connect
from app.integrations import listing_sources
from app.integrations.listing_source_errors import ListingSourceError
from app.main import app
from app.rental import listings

MEMORY = {
    "content": "不接受隔断房和商水商电",
    "category": "dealbreaker",
    "pinned": True,
}
IMPORT = {key: value for key, value in PREVIEW.items() if key != "source_note"}
TOOLS_AND_MESSAGES = [
    ("save_external_candidate", {"listing_ref": "第一套"}, "第一套不错，想留作备选。"),
    ("import_listing", IMPORT, "中介发的这套西兴一居也可以纳入考虑。"),
    (
        "update_workspace_preferences",
        {"preferences_text": "室内采光好", "destination_address": "杭州东站"},
        "我现在主要在杭州东站办公，采光也挺重要。",
    ),
    ("record_workspace_memory", MEMORY, "今后也不考虑隔断房和商水商电。"),
]
EXPLICIT_WRITE_MESSAGES = [
    "请收藏并保存第一套平台房源。",
    "请把中介发的这套西兴一居补录为候选房源。",
    "请更新偏好：室内采光好，通勤到杭州东站。",
    "请帮我记住这条记忆：不接受隔断房和商水商电。",
]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RENT_DB_BACKEND", "sqlite")
    monkeypatch.setenv("RENT_DB_SQLITE_PATH", str(tmp_path / "hitl.sqlite"))
    monkeypatch.setenv("RENT_DB_AUTO_INIT", "true")
    monkeypatch.setenv("RENT_AGENT_MODE", "demo")
    with TestClient(app) as test_client:
        yield test_client


def checked(response, status=200):
    assert response.status_code == status, response.text
    assert response.headers["cache-control"] == "no-store"
    return response.json()


def new_session(client):
    workspace = create_workspace(client, city="杭州", max_monthly_rent_cny=4000)["id"]
    session = create_session(client, workspace)["id"]
    return workspace, session, f"/api/workspaces/{workspace}/sessions/{session}"


def memories_path(workspace):
    return f"/api/workspaces/{workspace}/memories"


def context_state(context, budget=20_000):
    text = "我接下来应该考虑哪些房源？"
    messages, metrics = prepare_messages(
        context, text, allowed_tools(text), budget, 650
    )
    return json.loads(messages[-2]["content"].removeprefix("结构化事实：")), metrics


def test_memory_crud_isolation_and_context(client):
    workspace, session, _ = new_session(client)
    other, other_session, _ = new_session(client)
    path = memories_path(workspace)
    assert checked(client.get(path)) == []
    first = checked(
        client.post(path, json=MEMORY | {"content": f"  {MEMORY['content']}\n"}), 201
    )
    assert first == {
        "id": first["id"],
        "workspace_id": workspace,
        "source_kind": "user",
        "created_at": first["created_at"],
        "updated_at": first["created_at"],
        **MEMORY,
    }
    assert datetime.fromisoformat(first["created_at"]).utcoffset().total_seconds() == 0
    second = checked(client.post(path, json={"content": "离地铁近"}), 201)
    assert [row["id"] for row in checked(client.get(path))] == [
        first["id"],
        second["id"],
    ]

    deduped = checked(client.post(path, json=MEMORY | {"category": "preference"}), 201)
    assert deduped["id"] == first["id"] and deduped["category"] == "preference"
    assert deduped["created_at"] == first["created_at"]
    assert deduped["updated_at"] >= first["updated_at"]
    second_path = f"{path}/{second['id']}"
    edited = checked(
        client.patch(second_path, json={"pinned": True, "content": "  步行到地铁站  "})
    )
    assert edited["content"] == "步行到地铁站"
    assert [row["id"] for row in checked(client.get(path))] == [
        second["id"],
        first["id"],
    ]
    assert (
        checked(client.patch(second_path, json={"content": MEMORY["content"]}), 409)[
            "detail"
        ]["code"]
        == "memory_content_conflict"
    )
    for invalid in ({}, {"pinned": None}, {"content": " "}, {"category": "invalid"}):
        checked(client.patch(second_path, json=invalid), 422)
    for content in (" ", "字" * 301):
        checked(client.post(path, json={"content": content}), 422)

    with store.load_for_turn(session, None, workspace_id=workspace) as (_, context, _):
        state, metrics = context_state(context)
        assert metrics.sql_queries == 3
        assert state["workspace"] == {
            "id": workspace,
            "destination_address": None,
            "preferences_text": "",
            "saved_listing_count": 0,
            "saved_listing_titles": [],
        }
        assert state["memories"] == [
            {"category": "decision", "content": "步行到地铁站"},
            {"category": "preference", "content": MEMORY["content"]},
        ]
    with store.load_for_turn(other_session, None, workspace_id=other) as (
        _,
        context,
        _,
    ):
        assert "memories" not in context_state(context)[0]
    assert checked(client.get(memories_path(other))) == []
    other_path = f"{memories_path(other)}/{second['id']}"
    for response in (
        client.patch(other_path, json={"pinned": False}),
        client.delete(other_path),
    ):
        assert checked(response, 404)["detail"]["code"] == "memory_not_found"
    assert (
        checked(client.get(memories_path("missing")), 404)["detail"]["code"]
        == "workspace_not_found"
    )
    assert checked(client.delete(second_path)) == {"deleted": True, "id": second["id"]}
    assert (
        checked(client.delete(second_path), 404)["detail"]["code"] == "memory_not_found"
    )


def test_memory_cap_deduplication_and_prompt_budget(client):
    workspace, session, _ = new_session(client)
    path = memories_path(workspace)
    first = checked(client.post(path, json=MEMORY), 201)
    for number in range(1, 30):
        checked(client.post(path, json={"content": "长记忆" * 98 + str(number)}), 201)
    assert (
        checked(client.post(path, json={"content": "第 31 条"}), 409)["detail"]["code"]
        == "memory_limit_reached"
    )
    assert checked(client.post(path, json=MEMORY), 201)["id"] == first["id"]
    with store.load_for_turn(session, None, workspace_id=workspace) as (_, context, _):
        state, metrics = context_state(context, budget=11_500)
        assert len(context.active_memories) == 30
        assert 0 < len(state["memories"]) < 30
        assert state["memories"][0]["content"] == MEMORY["content"]
        assert metrics.estimated_input_tokens + metrics.output_reserved <= 11_500


def propose(
    client,
    session_path,
    monkeypatch,
    tool,
    arguments,
    message,
    *,
    number=1,
    legacy=False,
):
    decisions = [Decision(tool, arguments, "model")]
    if tool == "save_external_candidate":
        decisions.insert(0, SEARCH)
    fake_model(monkeypatch, *decisions)
    if legacy:
        turn = legacy_proposal(session_path, message)
    else:
        kind, turn = stream(client, session_path, message, number=number)[-1]
        assert kind == "completed", turn
    assert turn["trace"]["tool"] == tool
    assert turn["trace"]["status"] == "needs_input"
    result = turn["trace"]["result"]["pending_action"]
    assert result["tool"] == tool and result["status"] == "pending"
    assert result["resolved_at"] is None and result["result"] is None
    assert checked(client.get(session_path))["pending_action"] == result
    return result


def business_state(client, workspace):
    profile = next(
        row for row in checked(client.get("/api/workspaces")) if row["id"] == workspace
    )
    return (
        listings.list_listings(workspace_id=workspace),
        profile["preferences_text"],
        profile["destination_address"],
        checked(client.get(memories_path(workspace))),
    )


@pytest.mark.parametrize(
    ("tool", "arguments", "message"),
    TOOLS_AND_MESSAGES
    + [
        (tool, arguments, message)
        for (tool, arguments, _), message in zip(
            TOOLS_AND_MESSAGES, EXPLICIT_WRITE_MESSAGES, strict=True
        )
    ],
)
@pytest.mark.parametrize("resolution", ["approve", "reject"])
def test_rest_write_lifecycle(
    client, external, monkeypatch, tool, arguments, message, resolution
):
    workspace, session, path = new_session(client)
    empty = ([], "", None, [])
    action = propose(client, path, monkeypatch, tool, arguments, message)
    assert action["workspace_id"] == workspace and action["session_id"] == session
    assert (
        set(action["preview"])
        == {
            "save_external_candidate": {"房源", "城市", "月租", "平台"},
            "import_listing": {"标题", "城市", "月租", "租期", "地址", "风险提示"},
            "update_workspace_preferences": {"通勤目的地", "偏好档案"},
            "record_workspace_memory": {"内容", "类别", "置顶"},
        }[tool]
    )
    assert business_state(client, workspace) == empty
    assert external[1] == []
    [summary] = checked(client.get(path.rsplit("/", 1)[0]))
    assert summary["has_pending"] is True
    assert (
        next(
            row
            for row in checked(client.get("/api/workspaces"))
            if row["id"] == workspace
        )["pending_count"]
        == 1
    )

    endpoint = f"{path}/approvals/{action['id']}"
    resolved = checked(client.post(f"{endpoint}/{resolution}"))
    assert (
        resolved["status"] == {"approve": "approved", "reject": "rejected"}[resolution]
    )
    assert resolved["id"] == action["id"] and resolved["preview"] == action["preview"]
    assert (
        resolved["created_at"] == action["created_at"]
        and resolved["resolved_at"] is not None
    )
    state = business_state(client, workspace)
    assert checked(client.post(f"{endpoint}/{resolution}")) == resolved
    assert business_state(client, workspace) == state
    view = checked(client.get(path))
    assert view["pending_action"] is None
    assert view["resolved_actions"] == [resolved]
    [turn] = view["turns"]
    assert turn["trace"]["result"]["pending_action"] == action
    assert not checked(client.get(path.rsplit("/", 1)[0]))[0]["has_pending"]
    assert (
        next(
            row
            for row in checked(client.get("/api/workspaces"))
            if row["id"] == workspace
        )["pending_count"]
        == 0
    )
    if resolution == "reject":
        assert resolved["result"] is None and state == empty and external[1] == []
        assert checked(client.post(f"{endpoint}/approve"), 409) == {
            "code": "action_already_rejected",
            "message": "该待审批操作已被拒绝。",
        }
        return

    assert checked(client.post(f"{endpoint}/reject"), 409) == {
        "code": "action_already_approved",
        "message": "该待审批操作已执行，无法拒绝。",
    }
    if tool in {"save_external_candidate", "import_listing"}:
        [record] = state[0]
        assert (
            view["facts"]["candidates"][0]["id"]
            == resolved["result"]["listing_id"]
            == record.id
        )
        if tool == "import_listing":
            assert record.source_note == message and record.source_kind == "agent"
            assert resolved["result"]["risk_notes"] == IMPORT["risk_notes"]
        else:
            [selection] = external[1]
            assert (selection.reference, selection.keyword) == ("anjuke-1", "西兴")
            assert record.external_source.reference == selection.reference
    elif tool == "update_workspace_preferences":
        assert state[1:3] == (
            arguments["preferences_text"],
            arguments["destination_address"],
        )
    else:
        [memory] = state[3]
        assert memory == resolved["result"]["memory"]
        assert (
            memory["source_kind"] == "agent"
            and {key: memory[key] for key in MEMORY} == MEMORY
        )


@pytest.mark.parametrize(
    ("tool", "arguments", "message", "code"),
    [
        (*TOOLS_AND_MESSAGES[0][:2], "第一套先别收藏。", "save_not_requested"),
        ("import_listing", IMPORT, "暂不补录这套房。", "import_not_requested"),
        (
            "update_workspace_preferences",
            {"preferences_text": "室内采光好"},
            "先别更新偏好。我的公司在杭州东站。",
            "preferences_update_not_requested",
        ),
        (
            "record_workspace_memory",
            MEMORY,
            "先别记住这条偏好。",
            "memory_not_requested",
        ),
    ],
)
def test_declined_model_write_never_creates_card_or_updates_workspace(
    client, external, monkeypatch, tool, arguments, message, code
):
    workspace, _, path = new_session(client)
    decisions = [Decision(tool, arguments, "model")]
    if tool == "save_external_candidate":
        decisions.insert(0, SEARCH)
    fake_model(monkeypatch, *decisions)

    event, turn = stream(client, path, message)[-1]

    assert event == "completed"
    assert turn["trace"]["tool"] == tool
    assert turn["trace"]["status"] == "blocked"
    assert turn["trace"]["result"]["code"] == code
    assert checked(client.get(path))["pending_action"] is None
    assert business_state(client, workspace) == ([], "", None, [])
    assert external[1] == []


def test_preferences_proposal_leaves_unlisted_destination_out_of_workspace(
    client, monkeypatch
):
    workspace, _, path = new_session(client)
    action = propose(
        client,
        path,
        monkeypatch,
        "update_workspace_preferences",
        {"preferences_text": "室内采光好"},
        "请更新偏好为室内采光好。我的公司在杭州东站。",
    )
    assert action["preview"]["通勤目的地"] is None
    assert business_state(client, workspace) == ([], "", None, [])

    checked(client.post(f"{path}/approvals/{action['id']}/approve"))
    assert business_state(client, workspace) == ([], "室内采光好", None, [])


def test_read_only_search_uses_current_conditions_without_saving_them(
    client, external, monkeypatch
):
    initial = {"city": "杭州", "max_monthly_rent_cny": 4000, "lease_months": 6}
    workspace = create_workspace(client, **initial, destination_address="杭州东站")[
        "id"
    ]
    session = create_session(client, workspace)["id"]
    path = f"/api/workspaces/{workspace}/sessions/{session}"
    filters = {"city": "上海", "max_monthly_rent_cny": 2500, "lease_months": 3}
    fake_model(
        monkeypatch,
        Decision("search_listings", {"scope": "workspace", **filters}, "model"),
    )

    event, turn = stream(
        client,
        path,
        "上海预算2500，租三个月，公司在上海站。先按这些条件查工作区。",
    )[-1]

    assert event == "completed"
    assert turn["trace"]["arguments"] == {"scope": "workspace", **filters}
    assert checked(client.get(path))["pending_action"] is None
    [profile] = [
        row for row in checked(client.get("/api/workspaces")) if row["id"] == workspace
    ]
    assert {key: profile[key] for key in filters} == initial
    assert profile["destination_address"] == "杭州东站"

    fake_model(monkeypatch, Decision("search_listings", {"scope": "platform"}, "model"))
    event, turn = stream(client, path, "按工作区条件查平台房源。", number=2)[-1]
    assert event == "completed" and turn["trace"]["status"] == "ok"
    assert external[0][0][0].model_dump() == initial
    assert turn["trace"]["arguments"]["destination_address"] == "杭州东站"


def test_temporary_budget_carries_between_tools_but_not_into_viewing_approval(
    client, external, monkeypatch
):
    workspace = create_workspace(
        client, city="杭州", max_monthly_rent_cny=4000, lease_months=6
    )["id"]
    session = create_session(client, workspace)["id"]
    path = f"/api/workspaces/{workspace}/sessions/{session}"
    response = client.post(
        "/api/listings",
        params={"workspace_id": workspace},
        json={
            "title": "西兴一居",
            "city": "杭州",
            "monthly_rent_cny": 3000,
            "min_lease_months": 3,
        },
    )
    assert response.status_code == 201, response.text
    record = response.json()
    fake_model(
        monkeypatch,
        Decision("search_listings", {"scope": "workspace"}, "model"),
        Decision(
            "manage_viewing",
            {
                "operation": "create",
                "listing_ref": "第一套",
                "slot": {
                    "starts_at": "2030-06-05T10:00:00+08:00",
                    "ends_at": "2030-06-05T10:30:00+08:00",
                },
            },
            "model",
        ),
    )
    turn = legacy_proposal(path, "安排第一套看房，2030-06-05 10:00 到 10:30")
    assert turn["trace"]["tool"] == "manage_viewing"
    proposal = checked(client.get(path))["pending_action"]
    assert proposal["preview"]["房源"] == record["title"]

    fake_model(
        monkeypatch,
        Decision(
            "search_listings",
            {"scope": "workspace", "max_monthly_rent_cny": 2500},
            "model",
        ),
        Decision(
            "search_listings",
            {"scope": "platform", "skip_district_priority": True},
            "model",
        ),
    )
    event, turn = stream(
        client, path, "这次临时按预算2500元查询工作区和平台房源。", number=2
    )[-1]
    assert event == "completed"
    local, platform = turn["trace"]["steps"]
    assert local["arguments"]["max_monthly_rent_cny"] == 2500
    assert platform["arguments"]["max_monthly_rent_cny"] == 2500
    assert external[0][0][0].max_monthly_rent_cny == 2500
    assert checked(client.get(path))["pending_action"] == proposal

    approved = checked(client.post(f"{path}/approvals/{proposal['id']}/approve"))
    assert approved["result"]["listing_id"] == record["id"]
    assert checked(client.get(path))["pending_action"] is None
    schedule = client.get("/api/viewings", params={"workspace_id": workspace}).json()
    assert [item["listing_id"] for item in schedule["appointments"]] == [record["id"]]


@pytest.mark.parametrize("resolution", ["approve", "reject", None])
def test_long_term_search_conditions_change_only_with_card_approval(
    client, monkeypatch, resolution
):
    workspace, _, path = new_session(client)
    changes = {
        "city": "上海",
        "max_monthly_rent_cny": 2500,
        "lease_months": 3,
        "destination_address": "上海站",
    }
    if resolution is None:
        fake_model(
            monkeypatch, Decision("update_workspace_preferences", changes, "model")
        )
        event, turn = stream(
            client, path, "上海预算2500，租三个月，通勤到上海站。先不要更新找房条件。"
        )[-1]
        assert event == "completed"
        assert turn["trace"]["result"]["code"] == "preferences_update_not_requested"
        assert checked(client.get(path))["pending_action"] is None
    else:
        action = propose(
            client,
            path,
            monkeypatch,
            "update_workspace_preferences",
            changes,
            "请把上海、预算2500、租三个月和通勤到上海站保存为工作区找房条件。",
        )
        assert action["preview"]["月租上限"] == 2500
        assert action["preview"]["计划租住月数"] == 3
        assert business_state(client, workspace) == ([], "", None, [])
        checked(client.post(f"{path}/approvals/{action['id']}/{resolution}"))

    profile = next(
        row for row in checked(client.get("/api/workspaces")) if row["id"] == workspace
    )
    assert {key: profile[key] for key in changes} == (
        changes
        if resolution == "approve"
        else {
            "city": "杭州",
            "max_monthly_rent_cny": 4000,
            "lease_months": None,
            "destination_address": None,
        }
    )
    if resolution == "approve":
        assert {
            key: checked(client.get(path))["facts"][key]
            for key in changes
            if key != "destination_address"
        } == {
            key: value for key, value in changes.items() if key != "destination_address"
        }


def test_existing_sessions_use_approved_workspace_conditions_after_rewind(
    client, monkeypatch
):
    initial = {"city": "杭州", "max_monthly_rent_cny": 4000, "lease_months": 6}
    updated = {"city": "上海", "max_monthly_rent_cny": 2500, "lease_months": 3}
    workspace = create_workspace(client, **initial)["id"]
    collection = f"/api/workspaces/{workspace}/sessions"
    approval_path = f"{collection}/{create_session(client, workspace)['id']}"
    search_path = f"{collection}/{create_session(client, workspace)['id']}"
    records = {}
    for title, city, rent, lease in (
        ("杭州一居", "杭州", 3000, 6),
        ("上海三月起租", "上海", 2400, 3),
        ("上海六月起租", "上海", 2400, 6),
        ("上海超预算", "上海", 3000, 3),
    ):
        response = client.post(
            "/api/listings",
            params={"workspace_id": workspace},
            json={
                "title": title,
                "city": city,
                "monthly_rent_cny": rent,
                "min_lease_months": lease,
            },
        )
        assert response.status_code == 201, response.text
        records[title] = response.json()["id"]

    fake_model(
        monkeypatch,
        Decision("search_listings", {"scope": "workspace"}, "model"),
        NativeReply("收到。"),
        NativeReply("收到。"),
    )
    event, turn = stream(client, search_path, "查工作区符合条件的房源。")[-1]
    assert event == "completed"
    assert turn["trace"]["arguments"] == {"scope": "workspace", **initial}
    assert turn["trace"]["result"]["ids"] == [records["杭州一居"]]
    event, rewind_target = stream(client, search_path, "先查到这里。", number=2)[-1]
    assert event == "completed"

    action = propose(
        client,
        approval_path,
        monkeypatch,
        "update_workspace_preferences",
        updated,
        "请把工作区改为上海，预算2500元，租三个月。",
    )
    approved = checked(client.post(f"{approval_path}/approvals/{action['id']}/approve"))
    assert approved["status"] == "approved"

    from test_agent_rewind import versioned_target

    restored = checked(
        client.post(
            f"{search_path}/rewind",
            json=versioned_target(client, search_path, rewind_target),
        )
    )["session"]
    assert restored == checked(client.get(search_path))
    assert [item["id"] for item in restored["facts"]["candidates"]] == [
        records["杭州一居"]
    ]
    assert {key: restored["facts"][key] for key in updated} == updated

    for path, number in ((search_path, 3), (approval_path, 2)):
        fake_model(
            monkeypatch, Decision("search_listings", {"scope": "workspace"}, "model")
        )
        event, turn = stream(client, path, "查工作区符合条件的房源。", number=number)[
            -1
        ]
        assert event == "completed"
        assert turn["trace"]["arguments"] == {"scope": "workspace", **updated}
        assert turn["trace"]["result"]["ids"] == [records["上海三月起租"]]


@pytest.mark.parametrize(
    ("city", "destination", "legacy_preview"),
    [("上海", None, False), ("上海", None, True), ("杭州市", "科创园", False)],
)
def test_city_only_approval_clears_destination_only_when_city_changes(
    client, monkeypatch, city, destination, legacy_preview
):
    workspace = create_workspace(
        client,
        city="杭州",
        max_monthly_rent_cny=4000,
        lease_months=6,
        destination_address="科创园",
    )["id"]
    session = create_session(client, workspace)["id"]
    path = f"/api/workspaces/{workspace}/sessions/{session}"
    action = propose(
        client,
        path,
        monkeypatch,
        "update_workspace_preferences",
        {"city": city},
        f"请把工作区的找房城市更新为{city}。",
    )
    if legacy_preview:
        with connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                "UPDATE agent_pending_actions SET preview_json = %s WHERE id = %s",
                (
                    json.dumps(action["preview"] | {"通勤目的地": None}),
                    action["id"],
                ),
            )
            connection.commit()
        action = checked(client.get(path))["pending_action"]
    assert business_state(client, workspace)[2] == "科创园"

    approved = checked(client.post(f"{path}/approvals/{action['id']}/approve"))
    assert approved["status"] == "approved"
    assert approved["preview"] == action["preview"]

    queries = []

    def search(_orchestrator, query):
        queries.append(query)
        return listing_sources.ExternalSearchResult()

    monkeypatch.setattr(listing_sources.ListingSourceOrchestrator, "search", search)
    fake_model(monkeypatch, Decision("search_listings", {"scope": "platform"}, "model"))
    event, turn = stream(client, path, "按工作区条件查平台房源。", number=2)[-1]
    assert event == "completed" and turn["trace"]["tool"] == "search_listings"
    assert turn["trace"]["arguments"]["scope"] == "platform"
    [query] = queries
    assert query.city == city
    assert query.destination_address == destination
    assert business_state(client, workspace)[2] == destination
    assert action["preview"]["通勤目的地"] == "切换城市时清空原通勤目的地"
    assert approved["result"]["destination_address"] == destination


@pytest.mark.parametrize("approve", [True, False])
def test_platform_viewing_waits_for_save_approval_then_proposes_viewing(
    client, external, monkeypatch, approve
):
    workspace, _, path = new_session(client)
    viewing = Decision(
        "manage_viewing",
        {
            "operation": "create",
            "listing_ref": "第一套",
            "slot": {
                "starts_at": "2030-06-05T10:00:00+08:00",
                "ends_at": "2030-06-05T10:30:00+08:00",
            },
        },
        "model",
    )

    def schedule():
        return checked(client.get("/api/viewings", params={"workspace_id": workspace}))

    def missing(selection):
        external[1].append(selection)
        raise ListingSourceError("source_offer_missing", "实时核验未命中", 404)

    monkeypatch.setattr(listing_sources, "resolve_external", missing)
    fake_model(
        monkeypatch,
        SEARCH,
        viewing,
        NativeReply("请核对这张卡片。"),
    )
    event, turn = stream(client, path, "帮我约第一套，6 月 5 日上午 10 点看房。")[-1]
    assert event == "completed"
    assert schedule() == {"candidates": [], "appointments": [], "drafts": []}
    assert external[1] == []
    action = turn["trace"]["result"]["pending_action"]
    assert action["tool"] == "save_external_candidate"
    assert "批准保存后" in turn["reply"] and "下一轮" in turn["reply"]
    assert checked(client.get(path))["pending"] is None

    resolution = "approve" if approve else "reject"
    resolved = checked(client.post(f"{path}/approvals/{action['id']}/{resolution}"))
    assert schedule()["drafts"] == []
    if not approve:
        assert schedule()["candidates"] == []
        assert external[1] == []
        return

    [saved] = resolved["result"]["listings"]
    assert resolved["result"]["snapshot_fallback_ids"] == [saved["id"]]
    assert saved["external_source"]["snapshot_fallback"] is True
    assert saved["snapshot_date"] == "2026-12-02"
    assert "在租状态待核实" in saved["source_note"]

    fake_model(
        monkeypatch,
        viewing,
        NativeReply("请核对待审批操作。"),
    )
    event, turn = stream(client, path, "继续安排刚才那套房的看房预约。", number=2)[-1]
    assert event == "completed"
    assert "2026-12-02" in turn["reply"] and "在租状态待核实" in turn["reply"]
    proposal = checked(client.get(path))["pending_action"]
    assert proposal["tool"] == "manage_viewing"
    assert proposal["preview"]["房源"] == saved["title"]
    assert schedule()["drafts"] == schedule()["appointments"] == []
    approved = checked(client.post(f"{path}/approvals/{proposal['id']}/approve"))
    assert approved["result"]["listing_id"] == saved["id"]
    assert schedule()["appointments"][0]["id"] == approved["result"]["appointment_id"]
    assert len(external[1]) == 1


def test_resolved_approvals_are_available_on_every_session_page(client, monkeypatch):
    workspace = create_workspace(client, city="杭州", max_monthly_rent_cny=4000)["id"]
    session = create_session(client, workspace)
    path = f"/api/workspaces/{workspace}/sessions/{session['id']}"
    legacy_path = f"/api/agent/sessions/{session['id']}"
    auth = {"Authorization": f"Bearer {session['token']}"}
    assert checked(client.get(path))["resolved_actions"] == []

    with monkeypatch.context() as model_stub:
        first = propose(client, path, model_stub, *TOOLS_AND_MESSAGES[1])
        approved = checked(client.post(f"{path}/approvals/{first['id']}/approve"))
        second = propose(client, path, model_stub, *TOOLS_AND_MESSAGES[3], number=2)
        rejected = checked(client.post(f"{path}/approvals/{second['id']}/reject"))

    for number in range(3, 32):
        event, turn = stream(client, path, f"谢谢 {number}", number)[-1]
        assert event == "completed", turn

    for session_path, headers in ((path, {}), (legacy_path, auth)):
        current = checked(client.get(session_path, headers=headers))
        assert current["before"] is not None
        assert current["pending_action"] is None
        assert current["resolved_actions"] == [approved, rejected]
        assert current["turns"][0]["trace"]["result"]["pending_action"] == second

        older = checked(
            client.get(
                session_path, headers=headers, params={"before": current["before"]}
            )
        )
        assert older["pending_action"] is None
        assert older["resolved_actions"] == [approved, rejected]
        [turn] = older["turns"]
        assert turn["trace"]["result"]["pending_action"] == first


@pytest.mark.parametrize(
    ("command", "status"),
    [
        ("批准", "approved"),
        ("同意", "approved"),
        ("确认执行", "approved"),
        ("拒绝", "rejected"),
        ("取消操作", "rejected"),
    ],
)
def test_demo_chat_resolves_approval_and_replays(client, monkeypatch, command, status):
    workspace, _, path = new_session(client)
    action = propose(client, path, monkeypatch, *TOOLS_AND_MESSAGES[1], legacy=True)
    monkeypatch.setattr(service, "settings", lambda: config(mode="demo"))
    events = stream(client, path, f"{command}。", number=2)
    reply = events[-1][1]
    assert events[-1][0] == "completed"
    assert reply["trace"]["result"]["pending_action"]["id"] == action["id"]
    assert reply["trace"]["result"]["pending_action"]["status"] == status
    assert checked(client.get(path))["pending_action"] is None
    assert stream(client, path, f"{command}。", number=2)[-1] == events[-1]
    assert len(listings.list_listings(workspace_id=workspace)) == int(
        status == "approved"
    )


def test_model_approval_resolves_only_the_card_selected_by_id(client, monkeypatch):
    workspace, _, path = new_session(client)
    first = propose(client, path, monkeypatch, *TOOLS_AND_MESSAGES[1], legacy=True)
    latest = propose(
        client, path, monkeypatch, *TOOLS_AND_MESSAGES[-1], number=2, legacy=True
    )
    event, turn = stream(client, path, "批准", number=3)[-1]
    assert event == "completed"
    assert turn["trace"]["result"]["code"] == "approval_card_required"
    assert checked(client.get(path))["pending_action"] == latest
    assert listings.list_listings(workspace_id=workspace) == []
    assert checked(client.get(memories_path(workspace))) == []

    endpoint = f"{path}/approvals/{first['id']}/approve"
    approved = checked(client.post(endpoint))
    assert approved["id"] == first["id"] and approved["status"] == "approved"
    assert checked(client.post(endpoint)) == approved
    assert checked(client.get(path))["pending_action"] == latest
    assert len(listings.list_listings(workspace_id=workspace)) == 1
    assert checked(client.get(memories_path(workspace))) == []


def test_can_compare_candidates_by_ordinal_through_twelve(client, monkeypatch):
    workspace, _, path = new_session(client)
    for number in range(1, 14):
        response = client.post(
            "/api/listings",
            params={"workspace_id": workspace},
            json={
                "title": f"看房样本 {number:02}",
                "city": "杭州",
                "monthly_rent_cny": 2000 + number,
                "min_lease_months": 3,
            },
        )
        assert response.status_code == 201, response.text
    fake_model(
        monkeypatch,
        Decision("search_listings", {"scope": "workspace", "lease_months": 6}, "model"),
    )
    event, search = stream(client, path, "查工作区符合条件的房源。")[-1]
    assert event == "completed"
    matches = search["trace"]["result"]["ids"]
    assert len(matches) == 13
    assert len(checked(client.get(path))["facts"]["candidates"]) == 12

    fake_model(
        monkeypatch,
        Decision(
            "compare_listings",
            {"listing_refs": ["第七套", "第十二套", "第12套"]},
            "model",
        ),
    )
    event, turn = stream(client, path, "比较第七套和第十二套的费用。", number=2)[-1]
    assert event == "completed"
    assert turn["trace"]["status"] == "ok"
    assert turn["trace"]["result"]["ids"] == [matches[6], matches[11]]


def test_model_chat_does_not_resolve_either_kind_of_approval_card(client, monkeypatch):
    workspace, _, path = new_session(client)
    action = propose(client, path, monkeypatch, *TOOLS_AND_MESSAGES[-1], legacy=True)
    record = listings.import_listing(
        listings.ListingInput(
            title="看房测试一居", city="杭州", monthly_rent_cny=3200, min_lease_months=3
        ),
        workspace_id=workspace,
    )
    fake_model(
        monkeypatch,
        Decision("search_listings", {"scope": "workspace", "lease_months": 6}, "model"),
        Decision(
            "manage_viewing",
            {
                "operation": "create",
                "listing_ref": record.id,
                "slot": {
                    "starts_at": "2030-06-05T10:00:00+08:00",
                    "ends_at": "2030-06-05T10:30:00+08:00",
                },
            },
            "model",
        ),
    )
    turn = legacy_proposal(path, "安排看房，2030-06-05 10:00 到 10:30")
    assert turn["trace"]["tool"] == "manage_viewing"
    proposal = checked(client.get(path))["pending_action"]
    assert (
        proposal["tool"] == "manage_viewing"
        and proposal["preview"]["房源"] == record.title
    )
    for number, command in ((3, "批准"), (4, "拒绝")):
        event, turn = stream(client, path, command, number=number)[-1]
        assert (
            event == "completed"
            and turn["trace"]["result"]["code"] == "approval_card_required"
        )
        view = checked(client.get(path))
        assert view["pending"] is None and view["pending_action"] == proposal
        assert not view["resolved_actions"]
    assert (
        checked(client.post(f"{path}/approvals/{action['id']}/reject"))["status"]
        == "rejected"
    )
    assert checked(client.get(memories_path(workspace))) == []


def test_action_ownership_and_workspace_cascade(client, monkeypatch):
    workspace, session, path = new_session(client)
    other, other_session, other_path = new_session(client)
    sibling = create_session(client, workspace)["id"]
    action = propose(client, path, monkeypatch, *TOOLS_AND_MESSAGES[-1])
    checked(client.post(memories_path(workspace), json=MEMORY), 201)
    checked(client.post(memories_path(other), json=MEMORY), 201)
    for bad_path in (
        f"/api/workspaces/{workspace}/sessions/{sibling}",
        other_path,
        f"/api/workspaces/{other}/sessions/{session}",
        f"/api/workspaces/{workspace}/sessions/{other_session}",
    ):
        for verb in ("approve", "reject"):
            checked(client.post(f"{bad_path}/approvals/{action['id']}/{verb}"), 404)
    assert checked(client.get(path))["pending_action"] == action
    checked(client.delete(f"/api/workspaces/{workspace}"))
    with connect() as connection, connection.cursor() as cursor:
        for table in ("workspace_memories", "agent_pending_actions"):
            cursor.execute(
                f"SELECT id FROM {table} WHERE workspace_id = %s", (workspace,)
            )
            assert not cursor.fetchall()
    assert len(checked(client.get(memories_path(other)))) == 1


def test_concurrent_approvals_execute_import_once(client, monkeypatch):
    workspace, _, path = new_session(client)
    action = propose(client, path, monkeypatch, *TOOLS_AND_MESSAGES[1])
    endpoint = f"{path}/approvals/{action['id']}/approve"
    barrier = Barrier(2)

    def approve():
        barrier.wait(timeout=5)
        return checked(client.post(endpoint))

    with ThreadPoolExecutor(max_workers=2) as workers:
        attempts = [workers.submit(approve) for _ in range(2)]
        first, second = [attempt.result(timeout=10) for attempt in attempts]
    assert first == second and first["status"] == "approved"
    assert len(listings.list_listings(workspace_id=workspace)) == 1


def test_approval_rolls_back_if_transaction_cannot_finalize(client, monkeypatch):
    workspace, _, path = new_session(client)
    action = propose(client, path, monkeypatch, *TOOLS_AND_MESSAGES[1], legacy=True)
    endpoint = f"{path}/approvals/{action['id']}/approve"
    original = approvals._action_view

    def fail_on_resolution(row):
        if row["status"] == "approved":
            raise RuntimeError("approval failure after business write")
        return original(row)

    with monkeypatch.context() as attempt:
        attempt.setattr(approvals, "_action_view", fail_on_resolution)
        with pytest.raises(RuntimeError, match="failure after business write"):
            client.post(endpoint)
    assert listings.list_listings(workspace_id=workspace) == []
    view = checked(client.get(path))
    assert view["pending_action"] == action and view["facts"]["candidates"] == []
    assert checked(client.post(endpoint))["status"] == "approved"


def test_direct_memory_command_requires_approval(client):
    workspace, _, path = new_session(client)
    event, turn = stream(client, path, f"写入决策记忆：{MEMORY['content']}。")[-1]
    assert event == "completed"
    assert turn["trace"]["tool"] == "record_workspace_memory"
    assert turn["trace"]["status"] == "needs_input"
    action = turn["trace"]["result"]["pending_action"]
    assert checked(client.get(path))["pending_action"] == action
    assert checked(client.get(memories_path(workspace))) == []
    assert (
        checked(client.post(f"{path}/approvals/{action['id']}/approve"))["status"]
        == "approved"
    )
    [memory] = checked(client.get(memories_path(workspace)))
    assert memory["source_kind"] == "agent" and memory["content"] == MEMORY["content"]


def test_quoted_memory_command_does_not_authorize_a_write(client, monkeypatch):
    workspace, _, path = new_session(client)
    action = propose(
        client,
        path,
        monkeypatch,
        "record_workspace_memory",
        MEMORY,
        "我看到有个功能叫‘写入决策记忆’。我一直不考虑隔断房。",
    )
    assert action["status"] == "pending"
    assert checked(client.get(memories_path(workspace))) == []
