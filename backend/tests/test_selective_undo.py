from test_hitl_and_memories import checked, new_session, propose
from test_hitl_and_memories import client as client
from test_rewind_preview import confirm, preview

BUDGET = "max_monthly_rent_cny"


def approve(client, path, monkeypatch, amount, number=1):
    action = propose(
        client,
        path,
        monkeypatch,
        "update_workspace_preferences",
        {BUDGET: amount},
        f"请更新工作区长期预算为{amount}元。",
        number=number,
    )
    turn = checked(client.get(path))["turns"][-1]
    checked(client.post(f"{path}/approvals/{action['id']}/approve"))
    return {"turn_id": turn["id"]}, action["id"]


def test_budget_preview_and_default_keep(client, monkeypatch):
    _, _, path = new_session(client)
    target, key = approve(client, path, monkeypatch, 3200)
    impact = preview(client, path, target)
    [option] = impact["undo_options"]
    assert option["action_id"] == key
    assert option["before"] == option["restore"] == {BUDGET: 4000}
    assert option["after"] == {BUDGET: 3200}
    assert option["blocked_reason"] is None
    assert confirm(client, path, target, impact)["session"]["facts"][BUDGET] == 3200


def choose(client, path, target, impact, *keys):
    return confirm(client, path, target | {"undo_action_ids": list(keys)}, impact)


def test_contiguous_budget_undo_and_search(client, monkeypatch):
    from test_agent_phase2 import fake_model
    from test_workspaces import create_session, stream

    from app.agent.policy import Decision

    owner, _, path = new_session(client)
    other = f"/api/workspaces/{owner}/sessions/{create_session(client, owner)['id']}"
    target, first = approve(client, path, monkeypatch, 3200)
    _, last = approve(client, path, monkeypatch, 2800, 2)
    impact = preview(client, path, target)
    assert impact["undo_options"][1]["requires"] == [last]
    assert choose(client, path, target, impact, first) == {"preview": impact}
    result = choose(client, path, target, impact, last, first)
    assert result["session"]["facts"][BUDGET] == 4000
    assert checked(client.get(other))["facts"][BUDGET] == 4000
    assert len(result["session"]["resolved_actions"]) == 2
    fake_model(
        monkeypatch, Decision("search_listings", {"scope": "workspace"}, "model")
    )
    _, turn = stream(client, path, "查工作区符合条件的房源。", number=3)[-1]
    assert turn["trace"]["arguments"][BUDGET] == 4000


def remember(client, path, monkeypatch, number=1, pinned=True):
    from test_hitl_and_memories import MEMORY

    action = propose(
        client,
        path,
        monkeypatch,
        "record_workspace_memory",
        MEMORY | {"pinned": pinned},
        "请帮我记住这条记忆：不接受隔断房和商水商电。",
        number=number,
    )
    turn = checked(client.get(path))["turns"][-1]
    checked(client.post(f"{path}/approvals/{action['id']}/approve"))
    return {"turn_id": turn["id"]}, action["id"]


def test_memory_reuse_update_and_creation(client, monkeypatch):
    owner, _, path = new_session(client)
    url = f"/api/workspaces/{owner}/memories"
    target, key = remember(client, path, monkeypatch)
    saved = checked(client.get(url))
    _, update = remember(client, path, monkeypatch, 2, False)
    _, same = remember(client, path, monkeypatch, 3, False)
    impact = preview(client, path, target)
    reuse, change, create = impact["undo_options"]
    assert any("重复引用" in line for line in impact["applied_changes"])
    assert reuse["operation"] == "reuse" and reuse["blocked_reason"]
    assert change["operation"] == "update" and change["restore"] == saved[0]
    assert create["operation"] == "create" and create["requires"] == [update]
    assert choose(client, path, target, impact, same) == {"preview": impact}
    choose(client, path, target, impact, update)
    assert checked(client.get(url)) == saved
    assert checked(client.get(path))["turns"] == []
    assert key != same


def test_cross_session_and_manual_edits_force_repreview_even_if_value_returns(
    client, monkeypatch
):
    from test_workspaces import create_session

    owner, _, path = new_session(client)
    target, key = approve(client, path, monkeypatch, 3200)
    other = f"/api/workspaces/{owner}/sessions/{create_session(client, owner)['id']}"
    _, memory = remember(client, path, monkeypatch, 2)
    impact = preview(client, path, target)
    approve(client, other, monkeypatch, 3000)
    approve(client, other, monkeypatch, 3200, 2)
    updated = choose(client, path, target, impact, key)["preview"]
    assert "其他会话" in updated["undo_options"][1]["blocked_reason"]
    url = f"/api/workspaces/{owner}/memories"
    [saved] = checked(client.get(url))
    checked(client.patch(f"{url}/{saved['id']}", json={"pinned": False}))
    latest = choose(client, path, target, updated, memory)["preview"]
    assert latest["undo_options"][0]["blocked_reason"]
    assert choose(client, path, target, latest, memory) == {"preview": latest}
    assert checked(client.get(path))["turns"]
    assert checked(client.get(url))[0]["pinned"] is False


def test_manual_budget_edit_and_restore_is_protected(client, monkeypatch):
    owner, _, path = new_session(client)
    target, key = approve(client, path, monkeypatch, 3200)
    impact = preview(client, path, target)
    for value in (3000, 3200):
        checked(client.patch(f"/api/workspaces/{owner}", json={BUDGET: value}))
    changed = choose(client, path, target, impact, key)["preview"]
    assert "手动" in changed["undo_options"][0]["blocked_reason"]
    assert choose(client, path, target, changed, key) == {"preview": changed}
    assert confirm(client, path, target, changed)["session"]["facts"][BUDGET] == 3200


def test_commit_failure_rolls_back_then_retry_replays_without_reapplying(
    client, monkeypatch
):
    import pytest

    from app import db

    owner, _, path = new_session(client)
    target, key = approve(client, path, monkeypatch, 3200)
    _, memory = remember(client, path, monkeypatch, 2)
    impact = preview(client, path, target)
    url = f"/api/workspaces/{owner}/memories"
    saved = checked(client.get(url))
    original = checked(client.get(path))

    def fail(connection):
        raise RuntimeError("commit failed")

    with monkeypatch.context() as patch:
        patch.setattr(db.SqliteConnection, "commit", fail)
        with pytest.raises(RuntimeError, match="commit failed"):
            choose(client, path, target, impact, memory, key)
    assert checked(client.get(path)) == original
    assert checked(client.get(url)) == saved
    result = choose(client, path, target, impact, memory, key)
    assert checked(client.get(url)) == []
    assert result["session"] == checked(client.get(path))
    assert result["session"]["facts"][BUDGET] == 4000
    assert all(a["result"]["undone"] for a in result["session"]["resolved_actions"])
    checked(client.patch(f"/api/workspaces/{owner}", json={BUDGET: 3500}))
    replay = choose(client, path, target, impact, key, memory)
    assert replay["session"]["facts"][BUDGET] == 3500
    assert replay["removed_turns"] == result["removed_turns"]
    assert replay["replayed"] is True


def test_existing_manual_memory_restores_source_and_cut_excludes_earlier_budget(
    client, monkeypatch
):
    from test_hitl_and_memories import MEMORY

    owner, _, path = new_session(client)
    url = f"/api/workspaces/{owner}/memories"
    saved = checked(client.post(url, json=MEMORY | {"pinned": False}), 201)
    _, prior = approve(client, path, monkeypatch, 3000)
    target, key = remember(client, path, monkeypatch, 2)
    impact = preview(client, path, target)
    [item] = impact["undo_options"]
    assert item["current"]["source_kind"] == "agent"
    assert item["before"] == saved
    for invalid in ([prior], [key, key], ["fake"]):
        assert choose(client, path, target, impact, *invalid) == {"preview": impact}
    checked(
        client.post(f"{path}/rewind", json=target | {"undo_action_ids": [key]}), 422
    )
    result = choose(client, path, target, impact, key)
    assert result["session"]["facts"][BUDGET] == 3000
    assert checked(client.get(url)) == [saved]


def test_missing_before_image_never_authorizes_deleting_existing_memory(
    client, monkeypatch
):
    from test_hitl_and_memories import MEMORY

    from app.db import connect

    owner, _, path = new_session(client)
    url = f"/api/workspaces/{owner}/memories"
    checked(client.post(url, json=MEMORY | {"pinned": False}), 201)
    target, key = remember(client, path, monkeypatch)
    _, budget = approve(client, path, monkeypatch, 3000, 2)
    # Simulate an incomplete historical snapshot and a pre-upgrade approval.
    with connect() as connection, connection.cursor() as cursor:
        cursor.execute(
            "UPDATE workspace_changes SET before_json='{}' WHERE action_id=%s", (key,)
        )
        cursor.execute("DELETE FROM workspace_changes WHERE action_id=%s", (budget,))
        connection.commit()
    saved = checked(client.get(url))
    impact = preview(client, path, target)
    assert len(impact["undo_options"]) == 2
    assert all(
        o["operation"] == "unknown" and o["blocked_reason"]
        for o in impact["undo_options"]
    )
    assert choose(client, path, target, impact, key) == {"preview": impact}
    assert confirm(client, path, target, impact)["session"]["facts"][BUDGET] == 3000
    assert checked(client.get(url)) == saved
