from test_agent_viewing_tasks import task_view
from test_agent_viewings import add_appointment, schedule, use_demo_mode
from test_agent_viewings import client as client
from test_batch_approval import search
from test_rewind_preview import confirm, preview
from test_sqlite_backend import database_file as database_file
from test_workspaces import stream


def save(client, path, number=2, selected=("1", "2", "3")):
    stream(client, path, "保存这三套。", number=number)
    view = task_view(client, path, "waiting_approval")
    action = view["pending_action"]["id"]
    receipt = client.post(
        f"{path}/approvals/{action}/approve",
        json={"selected_ids": [f"source-{i}" for i in selected]},
    ).json()
    task_view(client, path, "completed")
    return {"turn_id": view["turns"][-1]["id"]}, receipt["result"][
        "created_listing_ids"
    ]


def test_partial_save_undo_rechecks_and_preserves_viewing(client, monkeypatch):
    owner, path, _ = search(client, monkeypatch)
    target, [a, b, c] = save(client, path)
    impact = preview(client, path, target)
    assert [o["listing_id"] for o in impact["undo_options"]] == [a, b, c]
    add_appointment(client, a, "09:00", "09:30", workspace_id=owner)
    assert (
        client.patch(f"/api/listings/{a}", json={"deposit_cny": 3300}).status_code
        == 200
    )
    before = schedule(client, owner)
    body = target | {"undo_listing_ids": [b, c]}
    fresh = confirm(client, path, body, impact)["preview"]
    reason = fresh["undo_options"][0]["blocked_reason"]
    assert "预约" in reason and "字段确认" in reason
    assert "preview" in confirm(
        client, path, target | {"undo_listing_ids": [a, b]}, fresh
    )
    assert schedule(client, owner) == before
    result = confirm(client, path, body, fresh)
    [action] = result["session"]["resolved_actions"]
    assert action["result"]["undone_listing_ids"] == [b, c]
    assert not action["result"]["undone"]
    assert client.get(path).json()["resolved_actions"] == [action]
    assert confirm(client, path, target | {"undo_listing_ids": [c, b]}, fresh)[
        "replayed"
    ]
    after = schedule(client, owner)
    assert after["appointments"] == before["appointments"]
    assert len(after["candidates"]) == 1
    [remaining] = client.get("/api/listings", params={"workspace_id": owner}).json()
    assert remaining["id"] == a and remaining["deposit_cny"] == 3300


def test_once_only_exclusion_filters_platform_and_workspace(client, monkeypatch):
    import json

    from test_agent_phase2 import fake_model

    from app.agent.policy import Decision

    owner, path, offers = search(client, monkeypatch)
    target, [a, b, c] = save(client, path)
    confirm(client, path, target, preview(client, path, target))
    offers["1"].id = "refreshed-platform-id"
    offers["2"].external_source.url = offers["1"].external_source.url
    for number, scope in enumerate(("external", "workspace"), 3):
        text = "在安居客找杭州3套房源"
        if scope == "workspace":
            calls = fake_model(
                monkeypatch,
                Decision("search_listings", {"scope": "workspace"}, "model"),
            )
            text = "查工作区符合条件的房源。"
        response = client.post(
            f"{path}/turns/stream",
            json={
                "request_id": f"{number:032x}",
                "text": text,
                "exclude_listing_ids": [a],
            },
        )
        assert response.status_code == 200, response.text
        result = json.loads(
            response.text.strip().splitlines()[-1].removeprefix("data: ")
        )["trace"]["result"]
        assert set(result["ids"]) == (
            {"source-2", "source-3"} if scope == "external" else {b, c}
        )
    assert len(schedule(client, owner)["candidates"]) == 3
    assert "仅本次排除" in str(calls[0][0])
    assert not client.get(f"/api/workspaces/{owner}/memories").json()
    fake_model(
        monkeypatch, Decision("search_listings", {"scope": "workspace"}, "model")
    )
    assert a in stream(client, path, text, number=5)[-1][1]["trace"]["result"]["ids"]
    use_demo_mode(monkeypatch)
    later = stream(client, path, "在安居客找杭州3套房源", number=6)[-1][1]
    assert "refreshed-platform-id" in later["trace"]["result"]["ids"]


def test_reused_and_unselected_are_not_creations(client, monkeypatch):
    owner, path, _ = search(client, monkeypatch)
    _, [a] = save(client, path, selected=("1",))
    stream(client, path, "在安居客找杭州3套房源", number=3)
    target, [b] = save(client, path, 4, ("1", "2"))
    impact = preview(client, path, target)
    assert [o["listing_id"] for o in impact["undo_options"]] == [b]
    assert "已有" in impact["applied_changes"][0]
    assert "西兴 3" not in impact["applied_changes"][0]
    assert "preview" in confirm(
        client, path, target | {"undo_listing_ids": [a]}, impact
    )
    confirm(client, path, target | {"undo_listing_ids": [b]}, impact)
    [remaining] = client.get("/api/listings", params={"workspace_id": owner}).json()
    assert remaining["id"] == a


def test_draft_status_changes_invalidate_even_a_blocked_preview(client, monkeypatch):
    from test_agent_viewings import draft, slot

    owner, path, _ = search(client, monkeypatch)
    target, [a, b, c] = save(client, path)
    pending = draft(
        client,
        operation="create",
        listing_id=a,
        slot=slot("09:00", "09:30"),
        workspace_id=owner,
    )
    impact = preview(client, path, target)
    assert "看房草稿" in impact["undo_options"][0]["blocked_reason"]
    assert (
        client.delete(
            f"/api/viewings/drafts/{pending['id']}", params={"workspace_id": owner}
        ).status_code
        == 200
    )
    assert "preview" in confirm(
        client, path, target | {"undo_listing_ids": [b, c]}, impact
    )
    assert len(schedule(client, owner)["candidates"]) == 3


def test_cross_session_refresh_and_identical_reimport_protect_original(
    client, monkeypatch
):
    from datetime import timedelta

    from test_agent_viewings import session_path

    owner, path, offers = search(client, monkeypatch)
    target, [a, b, c] = save(client, path)
    impact = preview(client, path, target)
    other = session_path(client, owner)
    assert client.delete(
        f"/api/listings/{b}", params={"workspace_id": owner}
    ).is_success
    offers["1"].external_source.queried_at += timedelta(days=1)
    stream(client, other, "在安居客找杭州3套房源")
    _, [recreated] = save(client, other, selected=("1", "2"))
    assert recreated == b
    fresh = confirm(client, path, target | {"undo_listing_ids": [a, b, c]}, impact)[
        "preview"
    ]
    first, second, third = fresh["undo_options"]
    assert "其他会话" in first["blocked_reason"]
    assert second["blocked_reason"] and not third["blocked_reason"]
    confirm(client, path, target | {"undo_listing_ids": [c]}, fresh)
    assert len(schedule(client, owner)["candidates"]) == 2


def test_only_reuse_has_no_removals(client, monkeypatch):
    owner, path, _ = search(client, monkeypatch)
    _, [a] = save(client, path, selected=("1",))
    stream(client, path, "在安居客找杭州3套房源", number=3)
    target, created = save(client, path, 4, ("1",))
    assert created == []
    impact = preview(client, path, target)
    assert not impact["undo_options"]
    assert not impact["applied_changes"]
    assert "preview" in confirm(
        client, path, target | {"undo_listing_ids": [a]}, impact
    )
    assert len(schedule(client, owner)["candidates"]) == 1


def test_failed_batch_has_no_removals(client, monkeypatch):
    from app.integrations import listing_sources

    owner, path, _ = search(client, monkeypatch, incomplete=("1", "2", "3"))

    def missing(selection):
        raise listing_sources.ListingSourceError(
            "source_offer_missing", "实时核验未命中", 404
        )

    monkeypatch.setattr(listing_sources, "resolve_external", missing)
    stream(client, path, "保存这三套。", number=2)
    view = task_view(client, path, "waiting_approval")
    action = view["pending_action"]["id"]
    assert (
        client.post(f"{path}/approvals/{action}/approve").json()["status"] == "failed"
    )
    task_view(client, path, "completed")
    impact = preview(client, path, {"turn_id": view["turns"][-1]["id"]})
    assert not impact["undo_options"] and not impact["applied_changes"]
    assert not schedule(client, owner)["candidates"]


def test_failed_commit_keeps_batch_history_and_selection(client, monkeypatch):
    import pytest

    from app import db

    owner, path, _ = search(client, monkeypatch)
    target, ids = save(client, path)
    impact = preview(client, path, target)
    before = client.get(path).json()

    def fail(connection):
        raise RuntimeError("commit failed")

    for invalid in ([ids[0]] * 2, ["unknown"]):
        assert "preview" in confirm(
            client, path, target | {"undo_listing_ids": invalid}, impact
        )
    assert "preview" in confirm(
        client,
        path,
        target | {"undo_action_ids": [impact["undo_options"][0]["action_id"]]},
        impact,
    )
    body = target | {"undo_listing_ids": ids}
    with monkeypatch.context() as patch:
        patch.setattr(db.SqliteConnection, "commit", fail)
        with pytest.raises(RuntimeError, match="commit failed"):
            confirm(client, path, body, impact)
    assert client.get(path).json() == before
    assert len(schedule(client, owner)["candidates"]) == 3
    result = confirm(client, path, body, impact)
    assert result["session"]["resolved_actions"][0]["result"]["undone"]
    assert not schedule(client, owner)["candidates"]
