import pytest
from test_hitl_and_memories import MEMORY, propose
from test_sqlite_backend import database_file as database_file
from test_sqlite_backend import sqlite_client as sqlite_client
from test_workspaces import create_session, create_workspace, stream

from app.agent import store
from app.agent.context import prepare_messages
from app.agent.models import DEFAULT_SESSION_TITLE, Facts, Pending
from app.agent.policy import allowed_tools
from app.db import connect
from app.init_db import initialize_database
from app.integrations import workspace_docs


@pytest.fixture
def client(sqlite_client):
    return sqlite_client


def checked(response, status=200):
    assert response.status_code == status, response.text
    return response.json()


def workspace_session(client):
    workspace = create_workspace(
        client, city="杭州", max_monthly_rent_cny=4000, lease_months=6
    )["id"]
    session = create_session(client, workspace)["id"]
    return workspace, session, f"/api/workspaces/{workspace}/sessions/{session}"


def send(client, path, text, number=1):
    event, turn = stream(client, path, text, number)[-1]
    assert event == "completed", turn
    return turn


def fetch(sql, params=()):
    with connect() as connection, connection.cursor() as cursor:
        cursor.execute(sql, params)
        return cursor.fetchall()


def session_state(session_id):
    [row] = fetch(
        "SELECT facts_json, pending_json, summary, summarized_through "
        "FROM agent_sessions WHERE id = %s",
        (session_id,),
    )
    return row


def test_rewind_restores_snapshot_and_preserves_committed_business_records(
    client, monkeypatch
):
    limit, output = 32_000, 1200
    monkeypatch.setenv("RENT_AGENT_CONTEXT_TOKENS", str(limit))
    monkeypatch.setenv("RENT_AGENT_OUTPUT_TOKENS", str(output))
    workspace_id, session_id, path = workspace_session(client)
    workspace_path = f"/api/workspaces/{workspace_id}"
    params = {"workspace_id": workspace_id}
    listing = checked(
        client.post(
            "/api/listings",
            params=params,
            json={
                "title": "滨江开间",
                "city": "杭州",
                "monthly_rent_cny": 3200,
                "min_lease_months": 3,
            },
        ),
        201,
    )
    send(client, path, "帮我找房")
    legacy = checked(
        client.post(
            "/api/viewings/drafts",
            params=params,
            json={
                "operation": "create",
                "listing_id": listing["id"],
                "slot": {
                    "starts_at": "2030-06-05T12:00:00+08:00",
                    "ends_at": "2030-06-05T12:30:00+08:00",
                },
            },
        ),
        201,
    )
    legacy_pending = Pending(
        draft_id=legacy["id"],
        operation="create",
        listing_id=listing["id"],
        listing_title=listing["title"],
        slot=legacy["slot"],
    ).model_dump(mode="json")
    with connect() as connection, connection.cursor() as cursor:
        cursor.execute(
            "UPDATE agent_sessions SET pending_json = %s WHERE id = %s",
            (store.encoded(legacy_pending), session_id),
        )
        connection.commit()
    from test_workspaces import legacy_proposal

    proposal = legacy_proposal(path, "安排第一套看房，2030-06-05 10:00 到 10:30")
    assert proposal["trace"]["tool"] == "manage_viewing"
    assert proposal["trace"]["status"] == "needs_input"
    history = [
        send(
            client,
            path,
            f"看房笔记 {number}。" + "沿街房源要确认关窗后的噪声。" * 48,
            number,
        )
        for number in range(3, 15)
    ]
    assert max(turn["metrics"]["summarized_turns"] for turn in history) > 1
    before_view = checked(client.get(path))
    before_state = session_state(session_id)
    assert before_view["pending"] == legacy_pending
    assert before_view["pending_action"]["tool"] == "manage_viewing"
    assert before_state["summary"]
    assert 0 < before_state["summarized_through"] < history[-1]["id"]

    text = "帮我在杭州找房，预算3500元。" + "谢谢。" * 250
    with store.load_for_turn(session_id, None, workspace_id=workspace_id) as (
        _,
        context,
        _,
    ):
        messages, uncompressed = prepare_messages(
            context, text, allowed_tools(text), 60_000, output
        )
        assert context.pending and context.pending.draft_id == legacy["id"]
        assert all(legacy["id"] not in message["content"] for message in messages)
    assert (
        (limit - output) * 85
        < uncompressed.estimated_input_tokens * 100
        <= (limit - output) * 100
    )

    target = send(client, path, text, 15)
    assert target["metrics"]["summarized_turns"] > 1
    compacted_state = session_state(session_id)
    assert compacted_state["summary"] != before_state["summary"]
    assert compacted_state["summarized_through"] > before_state["summarized_through"]
    search_facts = checked(client.get(path))["facts"]
    assert search_facts["max_monthly_rent_cny"] == 4000
    assert search_facts["temporary_search"]["max_monthly_rent_cny"] == 3500
    other_session = create_session(client, workspace_id)["id"]
    other_path = f"{workspace_path}/sessions/{other_session}"
    other_turn = send(client, other_path, "另一个会话里的消息")
    confirmed = send(client, path, "批准", 16)
    assert confirmed["trace"]["status"] == "ok"
    appointment_id = confirmed["trace"]["result"]["appointment_id"]
    viewing_action = confirmed["trace"]["result"]["pending_action"]
    assert checked(client.get(path))["pending"] == legacy_pending
    imported = send(client, path, "补录房源：西兴一居，杭州 3100 元，3 个月", 17)
    import_action_id = imported["trace"]["result"]["pending_action"]["id"]
    imported_action = checked(
        client.post(f"{path}/approvals/{import_action_id}/approve")
    )
    imported_id = imported_action["result"]["listing_id"]

    with monkeypatch.context() as model_stub:
        approved = propose(
            client,
            path,
            model_stub,
            "record_workspace_memory",
            MEMORY,
            MEMORY["content"],
            number=18,
        )
        approved = checked(client.post(f"{path}/approvals/{approved['id']}/approve"))
        rejected = propose(
            client,
            path,
            model_stub,
            "record_workspace_memory",
            {"content": "只考虑一楼"},
            "只考虑一楼。",
            number=19,
        )
        rejected = checked(client.post(f"{path}/approvals/{rejected['id']}/reject"))
        pending = propose(
            client,
            path,
            model_stub,
            "record_workspace_memory",
            {"content": "只看有电梯的房"},
            "只看有电梯的房。",
            number=20,
        )
        other_pending = propose(
            client,
            other_path,
            model_stub,
            "record_workspace_memory",
            {"content": "离学校近"},
            "离学校近。",
            number=2,
        )
    other_view = checked(client.get(other_path))
    assert other_view["resolved_actions"] == []
    review_view = checked(client.get(path))
    assert review_view["resolved_actions"] == [
        viewing_action,
        imported_action,
        approved,
        rejected,
    ]
    assert review_view["pending_action"] == pending
    monkeypatch.setattr(workspace_docs, "sync_workspace_index", lambda _: None)
    docs_path = f"{workspace_path}/documents"
    checked(
        client.post(
            f"{docs_path}/text",
            json={"title": "看房笔记", "content": "厨房采光好。", "doc_type": "note"},
        ),
        201,
    )
    listing_records = checked(client.get("/api/listings", params=params))
    assert {item["id"] for item in listing_records} == {listing["id"], imported_id}
    schedule = checked(client.get("/api/viewings", params=params))
    assert [item["id"] for item in schedule["appointments"]] == [appointment_id]
    memory_records = checked(client.get(f"{workspace_path}/memories"))
    assert [item["content"] for item in memory_records] == [MEMORY["content"]]
    document_records = checked(client.get(docs_path))
    [workspace_before] = fetch(
        "SELECT updated_at FROM workspaces WHERE id = %s", (workspace_id,)
    )

    rewind_target = {"turn_id": target["id"]}
    checked(client.post(f"{other_path}/rewind/preview", json=rewind_target), 404)
    impact = checked(client.post(f"{path}/rewind/preview", json=rewind_target))
    assert impact["messages"][0] == text
    assert len(impact["applied_changes"]) == 3
    assert str(MEMORY["content"]) in str(impact["applied_changes"])
    assert len(impact["invalidated_cards"]) == 1
    result = checked(
        client.post(
            f"{path}/rewind", json=rewind_target | {"version": impact["version"]}
        )
    )
    restored = result["session"]
    assert result == {
        "session": restored,
        "rewound_turn_id": target["id"],
        "removed_turns": 6,
        "restored_text": text,
        "had_snapshot": True,
    }
    assert restored == checked(client.get(path))
    assert restored == before_view | {
        "resolved_actions": [viewing_action, imported_action, approved, rejected],
        "pending_action": None,
        "updated_at": restored["updated_at"],
    }
    assert restored["updated_at"] > before_view["updated_at"]
    assert restored["mode"] == "demo"
    assert session_state(session_id) == before_state
    [workspace_after] = fetch(
        "SELECT updated_at FROM workspaces WHERE id = %s", (workspace_id,)
    )
    assert workspace_after["updated_at"] > workspace_before["updated_at"]

    kept_turn_ids = [turn["id"] for turn in restored["turns"]]
    for table in ("agent_turn_snapshots", "agent_tool_runs", "agent_turn_requests"):
        surviving_ids = [
            row["turn_id"]
            for row in fetch(f"SELECT turn_id FROM {table} ORDER BY turn_id")
        ]
        assert surviving_ids == [
            *kept_turn_ids,
            *(turn["id"] for turn in other_view["turns"]),
        ]
    assert checked(client.get(other_path)) == other_view
    assert {
        row["id"]: row["status"]
        for row in fetch("SELECT id, status FROM agent_pending_actions")
    } == {
        viewing_action["id"]: "approved",
        imported_action["id"]: "approved",
        approved["id"]: "approved",
        rejected["id"]: "rejected",
        other_pending["id"]: "pending",
    }
    assert (
        checked(client.post(f"{path}/approvals/{pending['id']}/approve"), 404)[
            "detail"
        ]["code"]
        == "action_not_found"
    )
    assert checked(client.get("/api/listings", params=params)) == listing_records
    assert checked(client.get("/api/viewings", params=params)) == schedule
    assert checked(client.get(f"{workspace_path}/memories")) == memory_records
    assert checked(client.get(docs_path)) == document_records

    replacement = send(client, path, "帮我在杭州找房，预算3800元", 15)
    assert replacement["id"] > other_turn["id"]
    continued = checked(client.get(path))
    assert continued["facts"]["max_monthly_rent_cny"] == 4000
    assert continued["facts"]["temporary_search"]["max_monthly_rent_cny"] == 3800
    assert continued["pending"] == before_view["pending"]
    assert [turn["id"] for turn in continued["turns"]] == [
        *kept_turn_ids,
        replacement["id"],
    ]


def versioned_target(client, path, turn):
    target = {"turn_id": turn["id"]}
    impact = checked(client.post(f"{path}/rewind/preview", json=target))
    return target | {"version": impact["version"]}


@pytest.mark.parametrize("custom_title", [None, "我的看房安排"])
def test_rewind_first_turn_resets_only_automatic_title(client, custom_title):
    _, session_id, path = workspace_session(client)
    text = "先去杭州看看能不能找到合适的房子，预算可以先按每个月 3900 元估算。"
    first = send(client, path, text)
    assert checked(client.get(path))["title"] == store.title_from_message(text)
    if custom_title:
        checked(client.patch(path, json={"title": custom_title}))

    result = checked(
        client.post(f"{path}/rewind", json=versioned_target(client, path, first))
    )
    assert result["restored_text"] == text and result["removed_turns"] == 1
    assert result["had_snapshot"] is True
    assert result["session"]["turns"] == []
    assert result["session"]["title"] == (custom_title or DEFAULT_SESSION_TITLE)
    assert result["session"]["summary"] == ""
    assert session_state(session_id)["summarized_through"] == 0
    replacement = "想找一个两居室"
    send(client, path, replacement)
    assert checked(client.get(path))["title"] == (custom_title or replacement)


def test_legacy_turn_uses_latest_workspace_baseline(client):
    workspace_id, session_id, path = workspace_session(client)
    first = send(client, path, "帮我在杭州找房，预算3100元")
    text = "帮我在杭州找房，预算3500元"
    second = send(client, path, text, 2)
    with connect() as connection, connection.cursor() as cursor:
        cursor.execute("DROP TABLE agent_turn_snapshots")
        cursor.execute(
            "UPDATE agent_sessions SET summary = '旧摘要', summarized_through = %s WHERE id = %s",
            (first["id"], session_id),
        )
        connection.commit()
    initialize_database()
    profile = {"city": "上海", "max_monthly_rent_cny": 4200, "lease_months": 12}
    checked(client.patch(f"/api/workspaces/{workspace_id}", json=profile))

    result = checked(
        client.post(f"{path}/rewind", json=versioned_target(client, path, second))
    )
    restored = result["session"]
    assert result["had_snapshot"] is False
    assert result["restored_text"] == text and result["removed_turns"] == 1
    assert restored["turns"] == [first]
    assert restored["facts"] == Facts.model_validate(profile).model_dump()
    assert restored["summary"] == "" and restored["pending"] is None
    assert session_state(session_id)["summarized_through"] == 0


@pytest.mark.parametrize("rewind_first", [False, True])
def test_rewind_caps_summary_cursor_at_last_retained_turn(client, rewind_first):
    _, session_id, path = workspace_session(client)
    first = send(client, path, "第一条消息")
    second = send(client, path, "第二条消息", 2)
    target = first if rewind_first else second
    with connect() as connection, connection.cursor() as cursor:
        cursor.execute(
            "UPDATE agent_turn_snapshots SET summary = '已有摘要', summarized_through = %s WHERE turn_id = %s",
            (second["id"], target["id"]),
        )
        connection.commit()

    result = checked(
        client.post(f"{path}/rewind", json=versioned_target(client, path, target))
    )
    assert result["session"]["summary"] == ("" if rewind_first else "已有摘要")
    assert session_state(session_id)["summarized_through"] == (
        0 if rewind_first else first["id"]
    )


def test_token_rewind_validates_auth_and_turn_ownership(client):
    credentials = checked(client.post("/api/agent/sessions"), 201)
    path = f"/api/agent/sessions/{credentials['id']}"
    headers = {"Authorization": f"Bearer {credentials['token']}"}
    _, _, other_path = workspace_session(client)
    other = send(client, other_path, "另一条会话的消息")
    text = "帮我在杭州找房，预算3800元"
    turn = checked(
        client.post(f"{path}/turns", json={"text": text}, headers=headers), 201
    )
    payload = {"turn_id": turn["id"]}
    for invalid_headers in ({}, {"Authorization": "Bearer invalid"}):
        response = client.post(f"{path}/rewind", json=payload, headers=invalid_headers)
        assert checked(response, 401)["detail"]["code"] == "session_unauthorized"
    for invalid_id in (other["id"], turn["id"] + 1, 2**70):
        response = client.post(
            f"{path}/rewind", json={"turn_id": invalid_id}, headers=headers
        )
        assert checked(response, 404)["detail"] == {
            "code": "turn_not_found",
            "message": "找不到要回退的历史消息。",
        }
    for invalid_payload in ({}, {"turn_id": 0}, payload | {"text": "改写"}):
        checked(
            client.post(f"{path}/rewind", json=invalid_payload, headers=headers), 422
        )

    checked(client.post(f"{path}/rewind/preview", json=payload), 401)
    impact = checked(
        client.post(f"{path}/rewind/preview", json=payload, headers=headers)
    )
    assert impact["restored_text"] == text
    result = checked(
        client.post(
            f"{path}/rewind",
            json=payload | {"version": impact["version"]},
            headers=headers,
        )
    )
    assert result["rewound_turn_id"] == turn["id"]
    assert result["restored_text"] == text and result["had_snapshot"] is True
    assert result["session"] == checked(client.get(path, headers=headers))
    assert result["session"]["turns"] == []
    assert result["session"]["facts"] == Facts().model_dump()
    assert checked(client.get(other_path))["turns"] == [other]


def test_rewind_rejects_registered_request_and_held_turn_lock(client):
    workspace_id, session_id, path = workspace_session(client)
    turn = send(client, path, "帮我找房")
    payload = {"turn_id": turn["id"]}
    impact = checked(client.post(f"{path}/rewind/preview", json=payload))
    with store.load_for_turn(session_id, None, workspace_id=workspace_id):
        response = client.post(
            f"{path}/rewind", json=payload | {"version": impact["version"]}
        )
        assert checked(response, 409)["detail"]["code"] == "turn_in_progress"
        response = client.post(f"{path}/rewind", json=payload)
        assert checked(response, 409)["detail"]["code"] == "turn_in_progress"

    store.register_turn(session_id, None, "a" * 32, "下一轮", workspace_id=workspace_id)
    response = client.post(f"{path}/rewind", json=payload)
    assert checked(response, 409)["detail"]["code"] == "turn_in_progress"
    view = checked(client.get(path))
    assert view["active_request"]["request_id"] == "a" * 32
    assert view["turns"] == [turn]


def test_rewind_rolls_back_deletes_if_response_build_fails(client, monkeypatch):
    _, session_id, path = workspace_session(client)
    turn = send(client, path, "帮我找房")
    before = checked(client.get(path))

    def fail(*_):
        raise RuntimeError("session response failed")

    with monkeypatch.context() as attempt:
        attempt.setattr(store, "_read_session_view", fail)
        with pytest.raises(RuntimeError, match="session response failed"):
            client.post(f"{path}/rewind", json=versioned_target(client, path, turn))
    assert checked(client.get(path)) == before
    assert fetch(
        "SELECT turn_id FROM agent_turn_snapshots WHERE session_id = %s", (session_id,)
    ) == [{"turn_id": turn["id"]}]
    removed = checked(
        client.post(f"{path}/rewind", json=versioned_target(client, path, turn))
    )
    assert removed["had_snapshot"] is True and removed["removed_turns"] == 1


def test_workspace_deletion_cleans_up_turn_snapshots(client, monkeypatch):
    workspace_id, session_id, path = workspace_session(client)
    turn = send(client, path, "帮我找房")
    assert fetch(
        "SELECT turn_id FROM agent_turn_snapshots WHERE session_id = %s", (session_id,)
    ) == [{"turn_id": turn["id"]}]
    monkeypatch.setattr(workspace_docs, "drop_workspace_index", lambda _: None)
    result = checked(client.delete(f"/api/workspaces/{workspace_id}"))
    assert result == {"deleted": True, "id": workspace_id}
    assert fetch("SELECT turn_id FROM agent_turn_snapshots") == []
    assert fetch("PRAGMA foreign_key_check") == []
