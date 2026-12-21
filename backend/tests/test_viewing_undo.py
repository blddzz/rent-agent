from test_agent_viewings import listing, schedule, slot
from test_hitl_and_memories import checked, new_session, propose
from test_hitl_and_memories import client as client
from test_rewind_preview import preview
from test_selective_undo import choose


def change(client, path, monkeypatch, number, operation, ref, hour=None):
    args = {
        "operation": operation,
        "listing_ref" if operation == "create" else "appointment_id": ref,
    }
    if hour is not None:
        args["slot"] = slot(f"{hour:02}:00", f"{hour:02}:30")
    action = propose(
        client,
        path,
        monkeypatch,
        "manage_viewing",
        args,
        "请处理看房预约。",
        number=number,
    )
    turn = checked(client.get(path))["turns"][-1]
    key = action["id"]
    receipt = checked(client.post(f"{path}/approvals/{key}/approve"))
    return {"turn_id": turn["id"]}, key, receipt["result"]["appointment_id"]


def test_select_one_creation_and_replay(client, monkeypatch):
    owner, _, path = new_session(client)
    a, b, c = [listing(client, owner, title) for title in ("江边", "湖边", "公园")]
    change(client, path, monkeypatch, 1, "create", a, 9)
    target, key, appointment = change(client, path, monkeypatch, 2, "create", b, 11)
    _, last, _ = change(client, path, monkeypatch, 3, "create", c, 13)
    before = schedule(client, owner)["appointments"]
    impact = preview(client, path, target)
    latest, selected = impact["undo_options"]
    assert [latest["action_id"], selected["action_id"]] == [last, key]
    assert selected["after"] == selected["current"] == before[1]
    assert selected["before"] is selected["restore"] is None
    choose(client, path, target, impact, key)
    assert choose(client, path, target, impact, key)["replayed"]
    assert schedule(client, owner)["appointments"] == [
        before[0],
        before[1] | {"status": "cancelled", "revision": 2},
        before[2],
    ]
    view = checked(client.get(path))
    assert len(view["resolved_actions"]) == 3
    assert [
        a["result"]["appointment_id"]
        for a in view["resolved_actions"]
        if a["result"].get("undone")
    ] == [appointment]


def test_contiguous_changes_restore_then_rewind_again(client, monkeypatch):
    owner, _, path = new_session(client)
    home = listing(client, owner, "花园")
    start, create, key = change(client, path, monkeypatch, 1, "create", home, 9)
    [original] = schedule(client, owner)["appointments"]
    move, reschedule, _ = change(client, path, monkeypatch, 2, "reschedule", key, 11)
    [moved] = schedule(client, owner)["appointments"]
    _, cancel, _ = change(client, path, monkeypatch, 3, "cancel", key)
    impact = preview(client, path, start)
    cancelled, changed, created = impact["undo_options"]
    assert cancelled["operation"] == "cancel" and cancelled["restore"] == moved
    assert changed["operation"] == "reschedule" and changed["restore"] == original
    assert created["requires"] == [cancel, reschedule]
    assert choose(client, path, start, impact, create, cancel) == {"preview": impact}
    choose(client, path, move, preview(client, path, move), reschedule, cancel)
    assert schedule(client, owner)["appointments"] == [original | {"revision": 4}]
    choose(client, path, start, preview(client, path, start), create)
    assert schedule(client, owner)["appointments"][0]["status"] == "cancelled"


def test_joint_restore_checks_final_slots(client, monkeypatch):
    from test_agent_viewings import add_appointment

    owner, _, path = new_session(client)
    a = add_appointment(
        client, listing(client, owner, "花园"), "09:00", "09:30", workspace_id=owner
    )
    b = add_appointment(
        client, listing(client, owner, "湖边"), "11:00", "11:30", workspace_id=owner
    )
    original = schedule(client, owner)["appointments"]
    target, first, _ = change(client, path, monkeypatch, 1, "cancel", a)
    _, second, _ = change(client, path, monkeypatch, 2, "reschedule", b, 9)
    impact = preview(client, path, target)
    assert "重叠" in impact["undo_options"][1]["restore_warning"]
    before = schedule(client, owner)
    conflict = choose(client, path, target, impact, first)["preview"]
    assert "重叠" in conflict["selection_error"]
    assert schedule(client, owner) == before and checked(client.get(path))["turns"]
    choose(client, path, target, conflict, first, second)
    assert schedule(client, owner)["appointments"] == [
        a | {"revision": 3} for a in original
    ]


def test_stale_preview_buffer_and_off_market_protect_restoration(client, monkeypatch):
    from test_agent_viewings import add_appointment

    owner, _, path = new_session(client)
    home = listing(client, owner, "花园")
    a = add_appointment(client, home, "09:00", "09:30", workspace_id=owner)
    target, key, _ = change(client, path, monkeypatch, 1, "reschedule", a, 13)
    impact = preview(client, path, target)
    add_appointment(
        client, listing(client, owner, "湖边"), "09:40", "10:10", workspace_id=owner
    )
    fresh = choose(client, path, target, impact, key)["preview"]
    assert fresh["version"] != impact["version"]
    assert "路程缓冲" in fresh["undo_options"][0]["blocked_reason"]
    assert client.put(
        f"/api/viewings/listings/{home}/availability",
        params={"workspace_id": owner},
        json={"status": "off_market", "source_note": "演示已下架"},
    ).is_success
    before = schedule(client, owner)
    updated = choose(client, path, target, fresh, key)["preview"]
    assert "下架" in updated["undo_options"][0]["blocked_reason"]
    assert "preview" in choose(client, path, target, updated, key)
    assert schedule(client, owner) == before and checked(client.get(path))["turns"]


def test_two_cancellations_cannot_restore_into_same_slot(client, monkeypatch):
    from test_agent_viewings import add_appointment

    owner, _, path = new_session(client)
    a = add_appointment(
        client, listing(client, owner, "江边"), "09:00", "09:30", workspace_id=owner
    )
    target, first, _ = change(client, path, monkeypatch, 1, "cancel", a)
    b = add_appointment(
        client, listing(client, owner, "湖边"), "09:00", "09:30", workspace_id=owner
    )
    _, second, _ = change(client, path, monkeypatch, 2, "cancel", b)
    impact = preview(client, path, target)
    before = schedule(client, owner)
    view = checked(client.get(path))
    conflict = choose(client, path, target, impact, first, second)["preview"]
    assert "重叠" in conflict["selection_error"]
    assert schedule(client, owner) == before and checked(client.get(path)) == view
    choose(client, path, target, conflict, second)
    assert {i["id"]: i["status"] for i in schedule(client, owner)["appointments"]} == {
        a: "cancelled",
        b: "confirmed",
    }


def test_manual_and_other_session_changes_block_older_approval(client, monkeypatch):
    from test_agent_viewings import confirm, draft, session_path

    owner, _, path = new_session(client)
    target, first, a = change(
        client, path, monkeypatch, 1, "create", listing(client, owner, "江边"), 9
    )
    _, second, b = change(
        client, path, monkeypatch, 2, "create", listing(client, owner, "湖边"), 11
    )
    impact = preview(client, path, target)
    for hour in ("13", "09"):
        confirm(
            client,
            draft(
                client,
                operation="reschedule",
                appointment_id=a,
                slot=slot(hour + ":00", hour + ":30"),
                workspace_id=owner,
            )["id"],
            workspace_id=owner,
        )
    other = session_path(client, owner)
    change(client, other, monkeypatch, 1, "cancel", b)
    before = schedule(client, owner)
    fresh = choose(client, path, target, impact, first, second)["preview"]
    cross, manual = fresh["undo_options"]
    assert "其他会话" in cross["blocked_reason"] and "手动" in manual["blocked_reason"]
    assert "preview" in choose(client, path, target, fresh, first)
    assert "preview" in choose(client, path, target, fresh, second)
    assert schedule(client, owner) == before


def test_failed_rewind_then_remove_creation_despite_intermediate_overlap(
    client, monkeypatch
):
    import pytest
    from test_agent_viewings import add_appointment

    from app import db

    owner, _, path = new_session(client)
    target, first, a = change(
        client, path, monkeypatch, 1, "create", listing(client, owner, "江边"), 9
    )
    _, second, _ = change(client, path, monkeypatch, 2, "reschedule", a, 11)
    add_appointment(
        client, listing(client, owner, "湖边"), "09:00", "09:30", workspace_id=owner
    )
    impact = preview(client, path, target)
    before = schedule(client, owner)
    view = checked(client.get(path))

    def fail(connection):
        raise RuntimeError("commit failed")

    with monkeypatch.context() as patch:
        patch.setattr(db.SqliteConnection, "commit", fail)
        with pytest.raises(RuntimeError, match="commit failed"):
            choose(client, path, target, impact, first, second)
    assert schedule(client, owner) == before and checked(client.get(path)) == view
    assert preview(client, path, target) == impact
    choose(client, path, target, impact, first, second)
    assert choose(client, path, target, impact, second, first)["replayed"]
    assert schedule(client, owner)["appointments"] == [
        before["appointments"][0],
        before["appointments"][1] | {"revision": 3, "status": "cancelled"},
    ]


def test_same_task_revision_only_includes_changes_after_message(client, monkeypatch):
    from test_agent_viewing_tasks import TASK_TEXT, task_fixture, task_view
    from test_agent_viewings import use_demo_mode
    from test_viewing_task_revision import approve, revise_url
    from test_workspaces import stream

    use_demo_mode(monkeypatch)
    owner, path, titles, ids = task_fixture(client)
    stream(client, path, TASK_TEXT)
    first = task_view(client, path, "waiting_approval")["pending_action"]
    approve(client, path, first)
    second = task_view(client, path, "waiting_approval", after_action=first["id"])
    previous = second["pending_action"]["id"]
    data = {"pending_action_id": previous, "text": "全部改到 2035-06-10 下午。"}
    revision = checked(client.post(revise_url(path, second), json=data))
    target = {
        "turn_id": next(t["id"] for t in revision["turns"] if t["text"] == data["text"])
    }
    for _ in titles:
        action = task_view(client, path, "waiting_approval", after_action=previous)[
            "pending_action"
        ]
        approve(client, path, action)
        previous = action["id"]
    task_view(client, path, "completed")
    impact = preview(client, path, target)
    assert [o["listing_title"] for o in impact["undo_options"]] == titles[::-1]
    _, b, a = impact["undo_options"]
    assert a["operation"] == "reschedule" and a["before"]["listing_id"] == ids[0]
    before = schedule(client, owner)["appointments"]
    choose(client, path, target, impact, b["action_id"])
    assert schedule(client, owner)["appointments"] == [
        before[0],
        before[1] | {"status": "cancelled", "revision": 2},
        before[2],
    ]


def test_invalid_legacy_images_cannot_cancel_or_redirect_restore(client, monkeypatch):
    import json

    from app.db import connect

    owner, _, path = new_session(client)
    target, first, a = change(
        client, path, monkeypatch, 1, "create", listing(client, owner, "江边"), 9
    )
    _, second, _ = change(client, path, monkeypatch, 2, "reschedule", a, 11)
    # Simulate a legacy approval and a missing original mislabelled as creation.
    with connect() as connection, connection.cursor() as cursor:
        cursor.execute("DELETE FROM workspace_changes WHERE action_id=%s", (first,))
        cursor.execute(
            "UPDATE workspace_changes SET before_json=%s WHERE action_id=%s",
            (json.dumps({"created": True}), second),
        )
        connection.commit()
    before = schedule(client, owner)
    impact = preview(client, path, target)
    assert len(impact["undo_options"]) == 2
    assert all(o["blocked_reason"] for o in impact["undo_options"])
    assert "preview" in choose(client, path, target, impact, second)
    assert schedule(client, owner) == before
