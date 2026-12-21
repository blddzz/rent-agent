"""Session rewind through the V2 HTTP interface, using an isolated offline app."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier, Event
from time import monotonic, sleep

import httpx
from fastapi.testclient import TestClient

from tests.support.v2_test_app import create_offline_test_app
from tests.test_v2_sessions import _parse_sse_events, _run_loopback_server


def _app(tmp_path, scenario="slow-stream", dispatcher=None):
    app, _ = create_offline_test_app(
        scenario=scenario,
        delay_ms=0,
        db_path=tmp_path / "rewind.db",
        chroma_path=tmp_path / "vectors",
        dispatcher=dispatcher,
    )
    return app


def _session(client):
    base = "/api/workspaces/default/sessions"
    return f"{base}/{client.post(base).json()['id']}"


def _send(client, path, text, request_id, generation=0):
    return client.post(
        path + "/messages",
        json={
            "text": text,
            "client_request_id": request_id,
            "history_generation": generation,
        },
    )


def _preview(client, path, message_id, generation=0):
    return client.post(
        path + "/rewind/preview",
        json={"message_id": message_id, "history_generation": generation},
    )


def _confirm(client, path, preview, request_id="rewind"):
    return client.post(
        path + "/rewind",
        json={
            "message_id": preview["message_id"],
            "history_generation": preview["history_generation"],
            "preview_token": preview["preview_token"],
            "client_request_id": request_id,
        },
    )


def _approve(client, path, view, request_id="approve"):
    card = view["pending_approval"]
    return client.post(
        path + f"/approvals/{card['id']}/decision",
        json={
            "task_id": card["task_id"],
            "batch_message_id": card["trigger_message_id"],
            "history_generation": view["history_generation"],
            "client_request_id": request_id,
            "decision": "approve",
        },
    )


def _prompt(view):
    return next(m["id"] for m in view["messages"] if m["kind"] == "prompt")


def test_rewind_preserves_prior_history_and_retries_without_truncating_new_messages(
    tmp_path,
):
    runners = []
    with TestClient(_app(tmp_path, dispatcher=runners.append)) as client:
        path = _session(client)
        assert _send(client, path, "第一轮", "first").status_code == 202
        runners.pop()()
        second = _send(client, path, "第二轮", "second").json()
        runners.pop()()
        target = second["user_message"]["id"]
        preview_response = _preview(client, path, target)
        assert preview_response.status_code == 200, preview_response.text
        preview = preview_response.json()
        assert preview["effects"] == []
        confirmed = _confirm(client, path, preview)
        assert confirmed.status_code == 200, confirmed.text
        view = client.get(path).json()
        assert view["history_generation"] == 1
        assert all(message["id"] < target for message in view["messages"])
        assert _send(client, path, "新要求", "new", 1).status_code == 202
        runners.pop()()
        assert _confirm(client, path, preview).status_code == 200
        assert any(m["id"] > target for m in client.get(path).json()["messages"])
        assert _send(client, path, "第二轮", "second", 0).status_code == 409


def test_partial_success_and_second_rewind_keep_only_current_history_effects(tmp_path):
    runners = []
    with TestClient(_app(tmp_path, "listing-partial", runners.append)) as client:
        path = _session(client)
        _send(client, path, "[batch] 批量保存", "first")
        runners.pop()()
        waiting = client.get(path).json()
        target = _prompt(waiting)
        # Claiming an approval makes rewind unavailable until execution settles.
        assert _approve(client, path, waiting).status_code == 202
        blocked = _preview(client, path, target)
        assert blocked.status_code == 409
        assert blocked.json()["detail"]["code"] == "approval_executing"
        runners.pop()()
        preview = _preview(client, path, target).json()
        assert len(preview["effects"]) == 2
        assert all(e["detail"]["status"] == "saved" for e in preview["effects"])
        assert all(e["target"] == "candidates" for e in preview["effects"])
        assert _confirm(client, path, preview).status_code == 200
        after = client.get(path).json()
        assert after["messages"] == []
        assert after["pending_approval"] is None
        assert after["approval_history"][0]["status"] == "completed"
        assert client.get("/api/workspaces/default/candidates").json()["total"] == 2
        _send(client, path, "新请求", "second", 1)
        runners.pop()()
        new_target = _prompt(client.get(path).json())
        second = _preview(client, path, new_target, 1).json()
        assert second["effects"] == []
        assert _confirm(client, path, second, "rewind-again").status_code == 200
        assert _confirm(client, path, preview).status_code == 409
        assert len(client.get(path).json()["approval_history"]) == 1


def test_manual_appointment_after_preview_requires_new_confirmation(tmp_path):
    runners = []
    with TestClient(_app(tmp_path, dispatcher=runners.append)) as client:
        listing = client.post(
            "/api/workspaces/default/candidates",
            json={"title": "示例候选", "city": "杭州", "monthly_rent_cny": 3800},
        ).json()
        path = _session(client)
        _send(client, path, "看看房源", "first")
        runners.pop()()
        target = _prompt(client.get(path).json())
        preview = _preview(client, path, target).json()
        draft = client.post(
            "/api/viewings/drafts",
            json={
                "operation": "create",
                "listing_id": listing["id"],
                "slot": {
                    "starts_at": "2035-06-03T09:00:00+08:00",
                    "ends_at": "2035-06-03T10:00:00+08:00",
                    "travel_buffer_minutes": 30,
                },
            },
        )
        assert draft.status_code == 201, draft.text
        assert (
            client.post(
                f"/api/viewings/drafts/{draft.json()['id']}/confirm"
            ).status_code
            == 200
        )
        stale = _confirm(client, path, preview)
        assert stale.status_code == 409, stale.text
        assert stale.json()["detail"]["code"] == "rewind_preview_stale"
        assert client.get(path).json()["history_generation"] == 0
        refreshed = _preview(client, path, target).json()
        assert refreshed["effects"] == []  # The manual page owns this appointment.
        assert _confirm(client, path, refreshed).status_code == 200
        assert len(client.get("/api/viewings").json()["appointments"]) == 1


def test_concurrent_confirmation_and_stale_tail_do_not_remove_new_history(tmp_path):
    runners = []
    with TestClient(_app(tmp_path, dispatcher=runners.append)) as client:
        path = _session(client)
        _send(client, path, "第一轮", "one")
        runners.pop()()
        target = _prompt(client.get(path).json())
        old = _preview(client, path, target).json()
        _send(client, path, "另一页追加", "two")
        runners.pop()()
        assert _confirm(client, path, old).status_code == 409
        preview = _preview(client, path, target).json()
        barrier = Barrier(2)

        def confirm():
            barrier.wait(timeout=3)
            return _confirm(client, path, preview)

        with ThreadPoolExecutor(2) as pool:
            responses = list(pool.map(lambda _: confirm(), range(2)))
        assert [r.status_code for r in responses] == [200, 200]
        assert sorted(r.json()["deduplicated"] for r in responses) == [False, True]
        assert client.get(path).json()["history_generation"] == 1


def test_revision_anchor_keeps_task_prefix_and_cancels_old_approval(tmp_path):
    runners = []
    with TestClient(_app(tmp_path, "approvals", runners.append)) as client:
        path = _session(client)
        _send(client, path, "预算改为4000再搜索", "first")
        runners.pop()()
        waiting = client.get(path).json()
        card = waiting["pending_approval"]
        response = client.post(
            path + "/revise",
            json={
                "task_id": card["task_id"],
                "approval_id": card["id"],
                "history_generation": 0,
                "client_request_id": "revise",
                "text": "预算维持4500，只看滨江",
            },
        )
        assert response.status_code == 202
        runners.pop()()
        before = client.get(path).json()
        target = next(m["id"] for m in before["messages"] if m["kind"] == "revise")
        preview = _preview(client, path, target).json()
        assert preview["text"] == "预算维持4500，只看滨江"
        assert _confirm(client, path, preview).status_code == 200
        after = client.get(path).json()
        assert [m["id"] for m in after["messages"]] == [
            m["id"] for m in before["messages"] if m["id"] < target
        ]
        assert after["active_task"] is None and after["pending_approval"] is None
        assert after["approval_history"][0]["status"] == "cancelled"
        assert _send(client, path, "旧请求", "late", 0).status_code == 409


def test_steering_anchor_keeps_consumed_prefix_and_rejects_old_commands(tmp_path):
    runners = []
    with TestClient(_app(tmp_path, "task-commands", runners.append)) as client:
        path = _session(client)
        task = _send(client, path, "帮我找房", "start").json()["task"]
        for request_id, text in (("s1", "只看滨江"), ("s2", "按租金排序")):
            response = client.post(
                path + "/steering",
                json={
                    "task_id": task["id"],
                    "history_generation": 0,
                    "client_request_id": request_id,
                    "text": text,
                },
            )
            assert response.status_code == 202, response.text
        runners.pop()()
        before = client.get(path).json()
        anchors = [m for m in before["messages"] if m["kind"] == "steer"]
        assert len(anchors) == 2
        preview = _preview(client, path, anchors[1]["id"]).json()
        assert preview["text"] == "按租金排序"
        assert _confirm(client, path, preview).status_code == 200
        after = client.get(path).json()
        assert [m["id"] for m in after["messages"]] == [
            m["id"] for m in before["messages"] if m["id"] < anchors[1]["id"]
        ]
        assert [i["text"] for i in after["inbox_items"]] == ["只看滨江"]
        assert after["active_task"] is None
        late = client.post(
            path + "/steering",
            json={
                "task_id": task["id"],
                "history_generation": 0,
                "client_request_id": "s2",
                "text": "按租金排序",
            },
        )
        assert late.status_code == 409


def test_pending_approval_is_cancelled_and_late_decision_cannot_execute(tmp_path):
    runners = []
    with TestClient(_app(tmp_path, "approvals", runners.append)) as client:
        path = _session(client)
        _send(client, path, "预算改为4000再搜索", "start")
        runners.pop()()
        waiting = client.get(path).json()
        preview = _preview(client, path, _prompt(waiting)).json()
        assert preview["effects"] == []
        assert _confirm(client, path, preview).status_code == 200
        assert _approve(client, path, waiting).status_code == 409
        after = client.get(path).json()
        assert after["pending_approval"] is None
        assert after["approval_history"][0]["status"] == "cancelled"
        assert client.get("/api/workspaces").json()[0]["max_monthly_rent_cny"] == 4500
        assert not runners


def test_running_task_must_settle_before_rewind(tmp_path):
    runners = []
    with TestClient(_app(tmp_path, dispatcher=runners.append)) as client:
        path = _session(client)
        _send(client, path, "第一轮", "start")
        preview = _preview(client, path, _prompt(client.get(path).json())).json()
        with ThreadPoolExecutor(1) as pool:
            result = pool.submit(_confirm, client, path, preview)
            deadline = monotonic() + 2
            while monotonic() < deadline:
                task = client.get(path).json()["active_task"]
                if task and task["stop_requested"]:
                    break
                sleep(0.01)
            else:
                raise AssertionError("任务未收到停止请求")
            runners.pop()()
            response = result.result(timeout=4)
        assert response.status_code == 200, response.text
        assert client.get(path).json()["messages"] == []


def test_running_task_timeout_leaves_history_intact(tmp_path):
    runners = []
    with TestClient(_app(tmp_path, dispatcher=runners.append)) as client:
        path = _session(client)
        _send(client, path, "第一轮", "start")
        preview = _preview(client, path, _prompt(client.get(path).json())).json()
        response = _confirm(client, path, preview)
        assert response.status_code == 409
        assert response.json()["detail"]["code"] == "rewind_stop_timeout"
        view = client.get(path).json()
        assert view["history_generation"] == 0 and view["messages"]
        runners.pop()()
        refreshed = _preview(client, path, preview["message_id"]).json()
        assert _confirm(client, path, refreshed).status_code == 200


def test_concurrent_rewind_waits_for_running_task_and_deduplicates(tmp_path):
    runners = []
    barrier = Barrier(3)
    with TestClient(_app(tmp_path, dispatcher=runners.append)) as client:
        path = _session(client)
        _send(client, path, "第一轮", "start")
        preview = _preview(client, path, _prompt(client.get(path).json())).json()

        def confirm():
            barrier.wait(timeout=3)
            return _confirm(client, path, preview)

        with ThreadPoolExecutor(2) as pool:
            requests = [pool.submit(confirm) for _ in range(2)]
            barrier.wait(timeout=3)
            deadline = monotonic() + 2
            while monotonic() < deadline:
                task = client.get(path).json()["active_task"]
                if task and task["stop_requested"]:
                    break
                sleep(0.01)
            else:
                raise AssertionError("任务未收到停止请求")
            runners.pop()()
            responses = [request.result(timeout=3) for request in requests]
        assert [response.status_code for response in responses] == [200, 200]
        assert sorted(response.json()["deduplicated"] for response in responses) == [
            False,
            True,
        ]


def test_invalid_summary_is_removed_and_earlier_summary_remains(tmp_path):
    runners = []
    with TestClient(_app(tmp_path, dispatcher=runners.append)) as client:
        path = _session(client)
        _send(client, path, "第一轮", "first")
        runners.pop()()
        first = _prompt(client.get(path).json())
        second = _send(client, path, "第二轮", "second").json()["user_message"]["id"]
        runners.pop()()
        session_id = path.rsplit("/", 1)[1]
        # Only a persisted summary fixture; no compression implementation is invoked.
        with closing(sqlite3.connect(tmp_path / "rewind.db")) as conn:
            for anchor, summary in ((first, "保留摘要"), (second, "失效摘要")):
                conn.execute(
                    """INSERT INTO compactions
                    (session_id,first_kept_message_id,summary_text,created_at)
                    VALUES (?,?,?,CURRENT_TIMESTAMP)""",
                    (session_id, anchor, summary),
                )
            conn.commit()
        assert (
            client.get(path).json()["compaction_summary"]["summary_text"] == "失效摘要"
        )
        preview = _preview(client, path, second).json()
        assert _confirm(client, path, preview).status_code == 200
        after = client.get(path).json()
        assert after["compaction_summary"]["summary_text"] == "保留摘要"
        assert after["session"]["compaction_count"] == 1


def test_viewing_write_is_reported_and_never_undone(tmp_path):
    runners = []
    with TestClient(_app(tmp_path, "viewings", runners.append)) as client:
        path = _session(client)
        _send(
            client,
            path,
            "[看房新建] 标题=示例·滨江地铁精装一居 时间=2035-06-03T09:00:00+08:00",
            "start",
        )
        runners.pop()()
        waiting = client.get(path).json()
        assert waiting["pending_approval"]["tool_name"] == "manage_viewing"
        assert _approve(client, path, waiting).status_code == 202
        runners.pop()()
        preview = _preview(client, path, _prompt(waiting)).json()
        assert len(preview["effects"]) == 1
        assert preview["effects"][0]["target"] == "viewings"
        assert preview["effects"][0]["detail"]["appointment_id"]
        assert _confirm(client, path, preview).status_code == 200
        assert len(client.get("/api/viewings").json()["appointments"]) == 1


def test_import_preview_identifies_the_saved_candidate(tmp_path):
    runners = []
    with TestClient(_app(tmp_path, "listing-import", runners.append)) as client:
        path = _session(client)
        _send(client, path, "导入滨江示例房源", "start")
        runners.pop()()
        waiting = client.get(path).json()
        assert _approve(client, path, waiting).status_code == 202
        runners.pop()()
        preview = _preview(client, path, _prompt(waiting)).json()
        assert len(preview["effects"]) == 1
        assert preview["effects"][0]["title"] == "导入候选房源：示例·滨江手动导入一居"
        assert _confirm(client, path, preview).status_code == 200
        assert client.get("/api/workspaces/default/candidates").json()["total"] == 1


def test_resaving_unchanged_snapshot_is_not_reported_as_a_new_change(tmp_path):
    runners = []
    with TestClient(_app(tmp_path, "listing-save", runners.append)) as client:
        path = _session(client)
        _send(client, path, "[batch] 保存平台房源", "first")
        runners.pop()()
        waiting = client.get(path).json()
        snapshot = waiting["pending_approval"]["preview"]["items"][0]["snapshot_id"]
        assert _approve(client, path, waiting, "approve-first").status_code == 202
        runners.pop()()
        sent = _send(client, path, f"保存 snapshot_id: {snapshot}", "second").json()
        runners.pop()()
        waiting_again = client.get(path).json()
        assert waiting_again["pending_approval"]
        assert (
            _approve(client, path, waiting_again, "approve-second").status_code == 202
        )
        runners.pop()()
        preview = _preview(client, path, sent["user_message"]["id"]).json()
        assert preview["effects"] == []


def test_other_tab_receives_sync_required_and_refreshes(tmp_path):
    runners = []
    app = _app(tmp_path, dispatcher=runners.append)
    ready = Event()
    with (
        _run_loopback_server(app) as url,
        httpx.Client(base_url=url, trust_env=False, timeout=5) as client,
    ):
        path = _session(client)
        _send(client, path, "第一轮", "first")
        runners.pop()()
        snapshot = client.get(path).json()
        preview = _preview(client, path, _prompt(snapshot)).json()
        cursor = snapshot["event_cursor"]

        def listen():
            lines = []
            with client.stream(
                "GET",
                path + "/events",
                params={
                    "buffer_instance_id": cursor["buffer_instance_id"],
                    "after_seq": cursor["seq"],
                },
            ) as stream:
                assert stream.status_code == 200
                ready.set()
                for line in stream.iter_lines():
                    lines.append(line + "\n")
                    if line == "" and "event: sync_required" in "".join(lines):
                        return _parse_sse_events("".join(lines))
            raise AssertionError("未收到同步事件")

        with ThreadPoolExecutor(1) as pool:
            listening = pool.submit(listen)
            assert ready.wait(3)
            assert _confirm(client, path, preview).status_code == 200
            events = listening.result(timeout=5)
        assert events[-1]["event"] == "sync_required" and events[-1]["id"] is None
        assert events[-1]["data"]["history_generation"] == 1
        assert client.get(path).json()["messages"] == []
        assert _send(client, path, "旧页请求", "late", 0).status_code == 409


def test_interrupted_approval_can_be_rewound_after_restart(tmp_path):
    runners = []
    with TestClient(_app(tmp_path, "approvals", runners.append)) as client:
        path = _session(client)
        _send(client, path, "预算改为4000再搜索", "start")
        runners.pop()()
        waiting = client.get(path).json()
        assert _approve(client, path, waiting).status_code == 202
        assert runners  # Simulate exiting after claim and before the dispatched write.
    with TestClient(_app(tmp_path, "approvals")) as client:
        recovered = client.get(path).json()
        assert recovered["approval_history"][0]["status"] == "interrupted"
        preview = _preview(client, path, _prompt(recovered)).json()
        assert preview["effects"] == []
        assert _confirm(client, path, preview).status_code == 200
        assert _send(client, path, "继续找房", "new", 1).status_code == 202
