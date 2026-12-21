"""HTTP command tests for persistent steering, revision, and stop behavior (#69)."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

import httpx
import pytest
from fastapi.testclient import TestClient

from app.agent_core.events import SessionEventBus
from tests.support.v2_test_app import create_offline_test_app
from tests.test_v2_sessions import _run_loopback_server


def _wait_for(
    client: httpx.Client | TestClient,
    path: str,
    predicate,
    timeout: float = 5.0,
):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        view = client.get(path).json()
        if predicate(view):
            return view
        time.sleep(0.01)
    raise AssertionError(
        f"Timed out waiting for session state: {client.get(path).json()}"
    )


def test_offline_task_commands_apply_both_steering_requirements_in_order(tmp_path):
    runners = []
    app, _ = create_offline_test_app(
        scenario="task-commands",
        delay_ms=0,
        db_path=tmp_path / "ordered-steering.db",
        chroma_path=tmp_path / "chroma-ordered-steering",
        dispatcher=runners.append,
    )
    with (
        _run_loopback_server(app) as url,
        httpx.Client(base_url=url, trust_env=False) as client,
    ):
        base = "/api/workspaces/default/sessions"
        session_id = client.post(base).json()["id"]
        path = f"{base}/{session_id}"
        sent = client.post(
            path + "/messages",
            json={
                "text": "帮我找房",
                "history_generation": 0,
                "client_request_id": "start",
            },
        )
        assert sent.status_code == 202, sent.text
        task_id = sent.json()["task"]["id"]
        for request_id, text in (("first", "只看滨江"), ("second", "按租金排序")):
            response = client.post(
                path + "/steering",
                json={
                    "task_id": task_id,
                    "history_generation": 0,
                    "client_request_id": request_id,
                    "text": text,
                },
            )
            assert response.status_code == 202, response.text
        assert len(runners) == 1
        runners.pop()()
        done = _wait_for(client, path, lambda view: view["active_task"] is None)
        assert [item["text"] for item in done["inbox_items"]] == [
            "只看滨江",
            "按租金排序",
        ]
        assert [item["status"] for item in done["inbox_items"]] == [
            "consumed",
            "consumed",
        ]
        assert [
            "".join(block.get("text", "") for block in message["content"])
            for message in done["messages"]
            if message["kind"] == "steer"
        ] == ["只看滨江", "按租金排序"]
        result = next(
            message["details"]
            for message in done["messages"]
            if message["role"] == "tool_result"
            and message.get("details", {}).get("tool_name") == "search_listings"
        )
        effective = result["applied_criteria"]["effective"]
        assert effective["district"] == "滨江区"
        assert effective["sort_by"] == "rent_asc"
        assert [item["monthly_rent_cny"] for item in result["matches"]] == [3800, 4100]
        assert all("滨江" in item["district"] for item in result["matches"])
        final = done["messages"][-1]
        final_text = "".join(block.get("text", "") for block in final["content"])
        assert "滨江" in final_text and "租金升序" in final_text


def test_offline_task_commands_revise_and_stop_pending_cards(tmp_path):
    runners = []
    app, _ = create_offline_test_app(
        scenario="task-commands",
        delay_ms=0,
        db_path=tmp_path / "card-commands.db",
        chroma_path=tmp_path / "chroma-card-commands",
        dispatcher=runners.append,
    )
    with (
        _run_loopback_server(app) as url,
        httpx.Client(base_url=url, trust_env=False) as client,
    ):
        base = "/api/workspaces/default/sessions"

        def start_pending(request_id: str):
            session_id = client.post(base).json()["id"]
            path = f"{base}/{session_id}"
            sent = client.post(
                path + "/messages",
                json={
                    "text": "预算改为4000再搜索",
                    "history_generation": 0,
                    "client_request_id": request_id,
                },
            )
            assert sent.status_code == 202, sent.text
            runners.pop()()
            waiting = _wait_for(
                client, path, lambda view: view["pending_approval"] is not None
            )
            return path, sent.json()["task"]["id"], waiting["pending_approval"]

        path, task_id, card = start_pending("start-revise")
        common = {"task_id": task_id, "history_generation": 0}
        conflict = client.post(
            path + "/steering",
            json=common | {"client_request_id": "late", "text": "只看滨江"},
        )
        assert conflict.status_code == 409
        assert conflict.json()["detail"]["code"] == "approval_pending"
        revision = client.post(
            path + "/revise",
            json=common
            | {
                "approval_id": card["id"],
                "client_request_id": "revise-card",
                "text": "预算维持4500，只看滨江",
            },
        )
        assert revision.status_code == 202, revision.text
        runners.pop()()
        revised = _wait_for(client, path, lambda view: view["active_task"] is None)
        assert revised["approval_history"][0]["status"] == "cancelled"
        result = next(
            message["details"]
            for message in revised["messages"]
            if message["role"] == "tool_result"
            and message.get("details", {}).get("tool_name") == "search_listings"
            and "matches" in message["details"]
        )
        assert result["applied_criteria"]["effective"]["district"] == "滨江区"
        assert all("滨江" in item["district"] for item in result["matches"])
        assert client.get("/api/workspaces").json()[0]["max_monthly_rent_cny"] == 4500

        path, task_id, card = start_pending("start-stop")
        stopped = client.post(
            path + "/stop",
            json={
                "task_id": task_id,
                "history_generation": 0,
                "client_request_id": "stop-card",
            },
        )
        assert stopped.status_code == 202, stopped.text
        terminal = _wait_for(client, path, lambda view: view["active_task"] is None)
        assert (
            next(
                item
                for item in terminal["approval_history"]
                if item["id"] == card["id"]
            )["status"]
            == "cancelled"
        )
        assert client.get("/api/workspaces").json()[0]["max_monthly_rent_cny"] == 4500


def test_steering_is_persisted_in_order_deduplicated_and_consumed(tmp_path):
    app, _ = create_offline_test_app(
        scenario="slow-stream",
        delay_ms=80,
        db_path=tmp_path / "steering.db",
        chroma_path=tmp_path / "chroma",
    )
    with TestClient(app) as client:
        base = "/api/workspaces/default/sessions"
        session_id = client.post(base).json()["id"]
        path = f"{base}/{session_id}"
        prompt = client.post(
            path + "/messages",
            json={
                "client_request_id": "prompt-1",
                "history_generation": 0,
                "text": "帮我找房",
            },
        )
        assert prompt.status_code == 202
        task = prompt.json()["task"]
        _wait_for(client, path, lambda view: view["active_task"] is not None)

        first = {
            "task_id": task["id"],
            "history_generation": 0,
            "client_request_id": "steer-1",
            "text": "只看滨江",
        }
        accepted = client.post(path + "/steering", json=first)
        assert accepted.status_code == 202, accepted.text
        duplicate = client.post(path + "/steering", json=first)
        assert duplicate.status_code == 200, duplicate.text
        assert (
            duplicate.json()["inbox_item"]["id"] == accepted.json()["inbox_item"]["id"]
        )

        second = client.post(
            path + "/steering",
            json=first | {"client_request_id": "steer-2", "text": "按租金排序"},
        )
        assert second.status_code == 202, second.text
        queued = client.get(path).json()
        assert [
            item["text"] for item in queued["inbox_items"] if item["status"] == "queued"
        ] == [
            "只看滨江",
            "按租金排序",
        ]

        completed = _wait_for(client, path, lambda view: view["active_task"] is None)
        steer_messages = [
            message for message in completed["messages"] if message["kind"] == "steer"
        ]
        assert [
            "".join(block.get("text", "") for block in msg["content"])
            for msg in steer_messages
        ] == [
            "只看滨江",
            "按租金排序",
        ]
        inbox = [
            item for item in completed["inbox_items"] if item["task_id"] == task["id"]
        ]
        assert [item["status"] for item in inbox] == ["consumed", "consumed"]
        provider = app.state.test_model_provider
        user_texts = [
            block.text
            for message in provider.requests[-1].messages
            if message.role == "user"
            for block in message.content
            if hasattr(block, "text")
        ]
        assert user_texts[-2:] == ["只看滨江", "按租金排序"]


def test_steering_event_keeps_full_inbox_item_shape(tmp_path):
    app, _ = create_offline_test_app(
        scenario="slow-stream",
        delay_ms=150,
        db_path=tmp_path / "steering-events.db",
        chroma_path=tmp_path / "chroma-events",
    )
    with (
        _run_loopback_server(app) as url,
        httpx.Client(base_url=url, trust_env=False) as client,
    ):
        base = "/api/workspaces/default/sessions"
        session_id = client.post(base).json()["id"]
        path = f"{base}/{session_id}"
        prompt = client.post(
            path + "/messages",
            json={
                "client_request_id": "prompt-event",
                "history_generation": 0,
                "text": "帮我找房",
            },
        ).json()
        cursor = prompt["event_cursor"]
        item = {
            "task_id": prompt["task"]["id"],
            "history_generation": 0,
            "client_request_id": "steer-event",
            "text": "只看滨江",
        }
        response = client.post(path + "/steering", json=item)
        assert response.status_code == 202, response.text
        with client.stream(
            "GET",
            path + "/events",
            params={
                "buffer_instance_id": cursor["buffer_instance_id"],
                "after_seq": cursor["seq"],
            },
        ) as stream:
            for line in stream.iter_lines():
                if not line.startswith("data: "):
                    continue
                event = json.loads(line[6:])
                if event["type"] == "inbox.updated":
                    assert (
                        event["payload"]["inbox_item"] == response.json()["inbox_item"]
                    )
                    break
            else:
                pytest.fail("The inbox.updated SSE event was not emitted")


def test_revision_cancels_pending_approval_and_replans_original_task(tmp_path):
    app, _ = create_offline_test_app(
        scenario="approvals",
        delay_ms=5,
        db_path=tmp_path / "revision.db",
        chroma_path=tmp_path / "chroma-revision",
    )
    with TestClient(app) as client:
        base = "/api/workspaces/default/sessions"
        session_id = client.post(base).json()["id"]
        path = f"{base}/{session_id}"
        sent = client.post(
            path + "/messages",
            json={
                "client_request_id": "prompt-revision",
                "history_generation": 0,
                "text": "预算改为4000再搜索",
            },
        )
        assert sent.status_code == 202
        waiting = _wait_for(
            client, path, lambda view: view["pending_approval"] is not None
        )
        card = waiting["pending_approval"]
        response = client.post(
            path + "/revise",
            json={
                "task_id": sent.json()["task"]["id"],
                "approval_id": card["id"],
                "history_generation": 0,
                "client_request_id": "revise-1",
                "text": "预算维持4500，只看滨江",
            },
        )
        assert response.status_code == 202, response.text
        assert response.json()["approval"]["status"] == "cancelled"
        duplicate = client.post(
            path + "/revise",
            json={
                "task_id": sent.json()["task"]["id"],
                "approval_id": card["id"],
                "history_generation": 0,
                "client_request_id": "revise-1",
                "text": "预算维持4500，只看滨江",
            },
        )
        assert duplicate.status_code == 200
        assert duplicate.json()["deduplicated"] is True
        wrong_target = client.post(
            path + "/revise",
            json={
                "task_id": sent.json()["task"]["id"],
                "approval_id": "approval_other",
                "history_generation": 0,
                "client_request_id": "revise-1",
                "text": "预算维持4500，只看滨江",
            },
        )
        assert wrong_target.status_code == 409
        assert wrong_target.json()["detail"]["code"] == "request_id_conflict"
        cross_command = client.post(
            path + "/steering",
            json={
                "task_id": sent.json()["task"]["id"],
                "history_generation": 0,
                "client_request_id": "revise-1",
                "text": "预算维持4500，只看滨江",
            },
        )
        assert cross_command.status_code == 409
        assert cross_command.json()["detail"]["code"] == "request_id_conflict"
        completed = _wait_for(client, path, lambda view: view["active_task"] is None)
        assert completed["approval_history"][0]["status"] == "cancelled"
        assert any(
            message["kind"] == "revise"
            and "预算维持4500，只看滨江"
            in "".join(block.get("text", "") for block in message["content"])
            for message in completed["messages"]
        )


def test_stop_does_not_start_following_steps_and_cancels_queued_steering(tmp_path):
    queued_runners = []
    app, _ = create_offline_test_app(
        scenario="parallel-search",
        delay_ms=0,
        db_path=tmp_path / "stop.db",
        chroma_path=tmp_path / "chroma-stop",
        dispatcher=queued_runners.append,
    )
    with (
        _run_loopback_server(app) as url,
        httpx.Client(base_url=url, trust_env=False) as client,
    ):
        base = "/api/workspaces/default/sessions"
        session_id = client.post(base).json()["id"]
        path = f"{base}/{session_id}"
        sent = client.post(
            path + "/messages",
            json={
                "client_request_id": "prompt-stop",
                "history_generation": 0,
                "text": "帮我找房",
            },
        )
        assert sent.status_code == 202
        assert len(queued_runners) == 1
        task_id = sent.json()["task"]["id"]
        queued = client.post(
            path + "/steering",
            json={
                "task_id": task_id,
                "history_generation": 0,
                "client_request_id": "steer-before-stop",
                "text": "只看滨江",
            },
        )
        assert queued.status_code == 202
        stopped = client.post(
            path + "/stop",
            json={
                "task_id": task_id,
                "history_generation": 0,
                "client_request_id": "stop-1",
            },
        )
        assert stopped.status_code == 202, stopped.text
        assert stopped.json()["task"]["stop_requested"] is True
        queued_runners.pop()()
        terminal = _wait_for(client, path, lambda view: view["active_task"] is None)
        assert terminal["messages"] == [
            message for message in terminal["messages"] if message["kind"] != "steer"
        ]
        inbox = [item for item in terminal["inbox_items"] if item["task_id"] == task_id]
        assert [item["status"] for item in inbox] == ["cancelled"]
        assert not any(message["kind"] == "steer" for message in terminal["messages"])
        assert not any(
            message["role"] == "tool_result" for message in terminal["messages"]
        )
        assert app.state.test_model_provider.requests == []


def test_steering_is_rejected_during_approval_and_keeps_input_out_of_history(tmp_path):
    app, _ = create_offline_test_app(
        scenario="approvals",
        delay_ms=5,
        db_path=tmp_path / "approval-steering.db",
        chroma_path=tmp_path / "chroma-approval-steering",
    )
    with TestClient(app) as client:
        base = "/api/workspaces/default/sessions"
        session_id = client.post(base).json()["id"]
        path = f"{base}/{session_id}"
        sent = client.post(
            path + "/messages",
            json={
                "client_request_id": "prompt-conflict",
                "history_generation": 0,
                "text": "预算改为4000再搜索",
            },
        )
        waiting = _wait_for(
            client, path, lambda view: view["pending_approval"] is not None
        )
        response = client.post(
            path + "/steering",
            json={
                "task_id": sent.json()["task"]["id"],
                "history_generation": 0,
                "client_request_id": "late-steer",
                "text": "B 不约了",
            },
        )
        assert response.status_code == 409
        assert response.json()["detail"]["code"] == "approval_pending"
        assert "修改要求" in response.json()["detail"]["message"]
        assert not waiting["inbox_items"]
        latest = client.get(path).json()
        assert not any(
            item["client_request_id"] == "late-steer" for item in latest["inbox_items"]
        )
        assert not any(message["kind"] == "steer" for message in latest["messages"])


def test_approval_reject_and_revision_race_has_one_card_transition(tmp_path):
    app, _ = create_offline_test_app(
        scenario="approvals",
        delay_ms=5,
        db_path=tmp_path / "decision-race.db",
        chroma_path=tmp_path / "chroma-decision-race",
    )
    with (
        _run_loopback_server(app) as url,
        httpx.Client(base_url=url, trust_env=False, timeout=5) as client,
    ):
        base = "/api/workspaces/default/sessions"
        session_id = client.post(base).json()["id"]
        path = f"{base}/{session_id}"
        sent = client.post(
            path + "/messages",
            json={
                "client_request_id": "prompt-race",
                "history_generation": 0,
                "text": "预算改为4000再搜索",
            },
        )
        view = _wait_for(
            client, path, lambda value: value["pending_approval"] is not None
        )
        card = view["pending_approval"]
        common = {
            "task_id": sent.json()["task"]["id"],
            "batch_message_id": card["trigger_message_id"],
            "history_generation": 0,
        }
        barrier = Barrier(4)

        def decide(decision: str):
            barrier.wait(timeout=3)
            return client.post(
                path + f"/approvals/{card['id']}/decision",
                json=common
                | {"client_request_id": f"race-{decision}", "decision": decision},
            )

        def revise():
            barrier.wait(timeout=3)
            return client.post(
                path + "/revise",
                json={
                    "task_id": sent.json()["task"]["id"],
                    "approval_id": card["id"],
                    "history_generation": 0,
                    "client_request_id": "race-revise",
                    "text": "预算维持4500，只看滨江",
                },
            )

        def stop():
            barrier.wait(timeout=3)
            return client.post(
                path + "/stop",
                json={
                    "task_id": sent.json()["task"]["id"],
                    "history_generation": 0,
                    "client_request_id": "race-stop",
                },
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [
                pool.submit(decide, "approve"),
                pool.submit(decide, "reject"),
                pool.submit(revise),
                pool.submit(stop),
            ]
            responses = [future.result(timeout=4) for future in futures]

        assert all(response.status_code in (202, 409) for response in responses)
        assert sum(response.status_code == 202 for response in responses[:3]) <= 1
        final = _wait_for(client, path, lambda value: value["active_task"] is None)
        card_states = [
            item["status"]
            for item in final["approval_history"]
            if item["id"] == card["id"]
        ]
        assert card_states in (["completed"], ["rejected"], ["cancelled"])
        assert (
            len(
                [item for item in final["approval_history"] if item["id"] == card["id"]]
            )
            == 1
        )


def test_after_a_commits_steering_skips_b_before_its_approval_card(tmp_path):
    queued_runners = []
    dispatch_count = 0

    def dispatch(runner):
        nonlocal dispatch_count
        dispatch_count += 1
        if dispatch_count == 1:
            runner()
        else:
            queued_runners.append(runner)

    app, _ = create_offline_test_app(
        scenario="approvals",
        delay_ms=0,
        db_path=tmp_path / "a-then-cancel-b.db",
        chroma_path=tmp_path / "chroma-a-then-cancel-b",
        dispatcher=dispatch,
    )
    with TestClient(app) as client:
        base = "/api/workspaces/default/sessions"
        session_id = client.post(base).json()["id"]
        path = f"{base}/{session_id}"
        sent = client.post(
            path + "/messages",
            json={
                "client_request_id": "prompt-a-b",
                "history_generation": 0,
                "text": "[batch] 调预算再记忆",
            },
        )
        first = _wait_for(
            client, path, lambda view: view["pending_approval"] is not None
        )
        card = first["pending_approval"]
        approved = client.post(
            path + f"/approvals/{card['id']}/decision",
            json={
                "task_id": sent.json()["task"]["id"],
                "batch_message_id": card["trigger_message_id"],
                "history_generation": 0,
                "client_request_id": "approve-a",
                "decision": "approve",
            },
        )
        assert approved.status_code == 202
        assert len(queued_runners) == 1
        steer = client.post(
            path + "/steering",
            json={
                "task_id": sent.json()["task"]["id"],
                "history_generation": 0,
                "client_request_id": "cancel-b",
                "text": "A 后 B 不约了",
            },
        )
        assert steer.status_code == 202, steer.text
        queued_runners.pop()()
        done = _wait_for(client, path, lambda view: view["active_task"] is None)
        assert client.get("/api/workspaces").json()[0]["max_monthly_rent_cny"] == 4000
        assert client.get("/api/workspaces/default/memories").json() == []
        assert [item["status"] for item in done["approval_history"]] == ["completed"]
        assert [item["status"] for item in done["inbox_items"]] == ["consumed"]
        memory_result = next(
            message["details"]
            for message in done["messages"]
            if message["role"] == "tool_result"
            and message.get("details", {}).get("tool_name") == "record_workspace_memory"
        )
        assert memory_result["status"] == "skipped"
        assert "A 后 B 不约了" in [
            block["text"]
            for message in done["messages"]
            if message["role"] == "user" and message["kind"] == "steer"
            for block in message["content"]
            if block["type"] == "text"
        ]


def test_viewing_a_commits_then_steering_prevents_viewing_b(tmp_path, monkeypatch):
    app, _ = create_offline_test_app(
        scenario="viewings-flow",
        delay_ms=0,
        db_path=tmp_path / "viewing-a-b.db",
        chroma_path=tmp_path / "chroma-viewing-a-b",
    )
    with (
        _run_loopback_server(app) as url,
        httpx.Client(base_url=url, trust_env=False, timeout=8) as client,
    ):
        base = "/api/workspaces/default/sessions"
        session_id = client.post(base).json()["id"]
        path = f"{base}/{session_id}"

        def ask(text: str, request_id: str, *, needs_approval: bool = False):
            current = client.get(path).json()
            response = client.post(
                path + "/messages",
                json={
                    "text": text,
                    "history_generation": current["history_generation"],
                    "client_request_id": request_id,
                },
            )
            assert response.status_code == 202, response.text
            return _wait_for(
                client,
                path,
                lambda view: (
                    view["pending_approval"] is not None
                    if needs_approval
                    else view["active_task"] is None
                ),
            )

        searched = ask("请搜索杭州平台房源", "viewing-steer-search")
        search_result = next(
            message
            for message in searched["messages"]
            if message["role"] == "tool_result"
            and message.get("details", {}).get("scope") == "platform"
        )
        selected = search_result["details"]["matches"][:2]
        assert len(selected) == 2
        selection_text = "\n".join(
            f"{index}. {item['title']} snapshot_id: {item['snapshot_id']}"
            for index, item in enumerate(selected, start=1)
        )
        save = ask(
            f"请只保存以下已勾选的平台房源：\n{selection_text}",
            "viewing-steer-save",
            needs_approval=True,
        )
        save_card = save["pending_approval"]
        assert save_card["tool_name"] == "save_external_candidate"
        saved = client.post(
            path + f"/approvals/{save_card['id']}/decision",
            json={
                "task_id": save_card["task_id"],
                "batch_message_id": save_card["trigger_message_id"],
                "history_generation": save["history_generation"],
                "client_request_id": "viewing-steer-save-approve",
                "decision": "approve",
                "selected_snapshot_ids": [item["snapshot_id"] for item in selected],
            },
        )
        assert saved.status_code == 202, saved.text
        _wait_for(client, path, lambda view: view["active_task"] is None)
        candidates = client.get("/api/workspaces/default/candidates").json()["items"]
        ids_by_reference = {
            item["listing"]["external_source"]["reference"]: item["listing"]["id"]
            for item in candidates
            if item["listing"].get("external_source") is not None
        }
        listing_ids = [ids_by_reference[item["reference"]] for item in selected]

        batch = ask(
            f"[批量约看] listing_ids={listing_ids[0]},{listing_ids[1]} "
            "时间=2035-06-03T09:00:00+08:00",
            "viewing-steer-batch",
            needs_approval=True,
        )
        first_card = batch["pending_approval"]
        assert first_card["tool_name"] == "manage_viewing"
        assert first_card["preview"]["listing_id"] == listing_ids[0]

        write_committed = Event()
        continue_after_commit = Event()
        original_publish = SessionEventBus.publish

        def pause_after_first_viewing_commit(
            self, session, generation, event_type, payload
        ):
            event = original_publish(self, session, generation, event_type, payload)
            approval = payload.get("approval")
            if (
                event_type == "approval.updated"
                and isinstance(approval, dict)
                and approval.get("id") == first_card["id"]
                and approval.get("status") == "completed"
            ):
                write_committed.set()
                continue_after_commit.wait(timeout=6)
            return event

        monkeypatch.setattr(
            SessionEventBus, "publish", pause_after_first_viewing_commit
        )
        try:
            decision = client.post(
                path + f"/approvals/{first_card['id']}/decision",
                json={
                    "task_id": first_card["task_id"],
                    "batch_message_id": first_card["trigger_message_id"],
                    "history_generation": batch["history_generation"],
                    "client_request_id": "viewing-steer-approve-a",
                    "decision": "approve",
                },
            )
            assert decision.status_code == 202, decision.text
            assert write_committed.wait(timeout=5), "first viewing write did not commit"
            steering = client.post(
                path + "/steering",
                json={
                    "task_id": first_card["task_id"],
                    "history_generation": batch["history_generation"],
                    "client_request_id": "viewing-steer-cancel-b",
                    "text": "A 后 B 不约了",
                },
            )
            assert steering.status_code == 202, steering.text
        finally:
            continue_after_commit.set()

        done = _wait_for(client, path, lambda view: view["active_task"] is None)
        schedule = client.get(
            "/api/viewings", params={"workspace_id": "default"}
        ).json()
        assert [item["listing_id"] for item in schedule["appointments"]] == [
            listing_ids[0]
        ]
        viewing_cards = [
            item
            for item in done["approval_history"]
            if item["tool_name"] == "manage_viewing"
        ]
        assert [item["status"] for item in viewing_cards] == ["completed"]
        skipped_b = next(
            message["details"]
            for message in done["messages"]
            if message["role"] == "tool_result"
            and message.get("details", {}).get("tool_name") == "manage_viewing"
            and message.get("details", {}).get("call_index") == 1
        )
        assert skipped_b["status"] == "skipped"
        assert done["inbox_items"][-1]["status"] == "consumed"


def test_stop_during_approved_dispatch_keeps_committed_write_and_stops_followups(
    tmp_path,
):
    queued_runners = []
    dispatch_count = 0

    def dispatch(runner):
        nonlocal dispatch_count
        dispatch_count += 1
        if dispatch_count == 1:
            runner()
        else:
            queued_runners.append(runner)

    app, _ = create_offline_test_app(
        scenario="approvals",
        delay_ms=5,
        db_path=tmp_path / "stop-write.db",
        chroma_path=tmp_path / "chroma-stop-write",
        dispatcher=dispatch,
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        base = "/api/workspaces/default/sessions"
        session_id = client.post(base).json()["id"]
        path = f"{base}/{session_id}"
        sent = client.post(
            path + "/messages",
            json={
                "client_request_id": "prompt-stop-write",
                "history_generation": 0,
                "text": "预算改为4000再搜索",
            },
        )
        waiting = _wait_for(
            client, path, lambda view: view["pending_approval"] is not None
        )
        card = waiting["pending_approval"]
        approved = client.post(
            path + f"/approvals/{card['id']}/decision",
            json={
                "task_id": sent.json()["task"]["id"],
                "batch_message_id": card["trigger_message_id"],
                "history_generation": 0,
                "client_request_id": "approve-before-stop",
                "decision": "approve",
            },
        )
        assert approved.status_code == 202
        assert len(queued_runners) == 1
        stop = client.post(
            path + "/stop",
            json={
                "task_id": sent.json()["task"]["id"],
                "history_generation": 0,
                "client_request_id": "stop-after-claim",
            },
        )
        assert stop.status_code == 202
        assert stop.json()["task"]["stop_requested"] is True
        queued_runners.pop()()
        terminal = _wait_for(client, path, lambda view: view["active_task"] is None)
        assert terminal["approval_history"][0]["status"] == "completed"
        assert client.get("/api/workspaces").json()[0]["max_monthly_rent_cny"] == 4000
        assert terminal["active_task"] is None
        assert terminal["messages"][-1]["kind"] != "steer"


def test_stop_transaction_rolls_back_card_and_tool_receipts_on_failure(
    tmp_path, monkeypatch
):
    app, _ = create_offline_test_app(
        scenario="approvals",
        delay_ms=5,
        db_path=tmp_path / "stop-rollback.db",
        chroma_path=tmp_path / "chroma-stop-rollback",
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        base = "/api/workspaces/default/sessions"
        session_id = client.post(base).json()["id"]
        path = f"{base}/{session_id}"
        sent = client.post(
            path + "/messages",
            json={
                "client_request_id": "prompt-stop-rollback",
                "history_generation": 0,
                "text": "预算改为4000再搜索",
            },
        )
        waiting = _wait_for(
            client, path, lambda view: view["pending_approval"] is not None
        )
        before_count = len(waiting["messages"])
        from app.agent_core import storage

        def fail_receipt(*_args, **_kwargs):
            raise RuntimeError("injected stop receipt failure")

        with monkeypatch.context() as patcher:
            patcher.setattr(storage, "_insert_tool_result", fail_receipt)
            response = client.post(
                path + "/stop",
                json={
                    "task_id": sent.json()["task"]["id"],
                    "history_generation": 0,
                    "client_request_id": "stop-rollback",
                },
            )
        assert response.status_code == 500
        after = client.get(path).json()
        assert after["active_task"]["status"] == "waiting_approval"
        assert after["pending_approval"]["status"] == "pending"
        assert len(after["messages"]) == before_count
