"""V2 viewing approvals must use the real session HTTP and durable schedule."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from time import monotonic, sleep

from fastapi.testclient import TestClient

from app.llm import ModelRequest, ToolCallBlock, ToolResultBlock
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.vectors import V2VectorSettings
from app.v2_main import create_v2_app
from tests.support.offline_v2 import make_local_embedding_client
from tests.support.scripted_model import ScriptedModelProvider, ScriptedStep
from tests.support.v2_test_app import create_offline_test_app


def _viewing_provider(candidate_ids: list[str]) -> ScriptedModelProvider:
    def handler(request: ModelRequest, index: int) -> ScriptedStep:
        results = [
            block
            for message in request.messages
            if message.role == "tool"
            for block in message.content
            if isinstance(block, ToolResultBlock)
        ]
        if not results:
            return ScriptedStep(
                tool_calls=(
                    ToolCallBlock(
                        id=f"viewing_{index}",
                        name="manage_viewing",
                        arguments={
                            "operation": "create",
                            "listing_ref": candidate_ids[0],
                            "slot": {
                                "starts_at": "2035-06-03T09:00:00+08:00",
                                "ends_at": "2035-06-03T09:30:00+08:00",
                                "travel_buffer_minutes": 30,
                            },
                        },
                    ),
                ),
                stop_reason="tool_use",
            )
        return ScriptedStep(chunks=("已核对预约处理结果。",), stop_reason="stop")

    return ScriptedModelProvider(handler=handler)


def _wait_for_view(client: TestClient, path: str, predicate, timeout: float = 5.0):
    deadline = monotonic() + timeout
    while True:
        view = client.get(path).json()
        if predicate(view):
            return view
        assert monotonic() < deadline, view
        sleep(0.02)


def test_v2_manage_viewing_proposes_without_writing_then_approves(tmp_path):
    db = V2DatabaseSettings(
        _env_file=None, backend="sqlite", sqlite_path=str(tmp_path / "v2.db")
    )
    provider = _viewing_provider(candidate_ids := [])
    app = create_v2_app(
        db_settings=db,
        vector_settings=V2VectorSettings(
            _env_file=None, chroma_path=str(tmp_path / "chroma")
        ),
        model_provider=provider,
        embedding_client=make_local_embedding_client(),
        allow_online_embeddings=False,
    )

    with TestClient(app) as client:
        candidate_response = client.post(
            "/api/workspaces/default/candidates",
            json={
                "title": "离线示例候选 A",
                "city": "杭州",
                "district": "滨江区",
                "monthly_rent_cny": 3800,
                "min_lease_months": 6,
                "address": "滨江区示例路 1 号",
            },
        )
        assert candidate_response.status_code == 201, candidate_response.text
        listing_id = candidate_response.json()["id"]
        candidate_ids.append(listing_id)

        sessions = client.post("/api/workspaces/default/sessions")
        assert sessions.status_code == 201, sessions.text
        path = f"/api/workspaces/default/sessions/{sessions.json()['id']}"
        snapshot = client.get(path).json()
        cursor = snapshot["event_cursor"]
        sent = client.post(
            path + "/messages",
            json={
                "text": "搜索候选并为第一套安排周末看房",
                "history_generation": snapshot["history_generation"],
                "client_request_id": "viewing-proposal",
            },
        )
        assert sent.status_code == 202, sent.text

        # Replay the buffered real HTTP/SSE approval event from the captured cursor.
        pending_frame = ""
        with client.stream(
            "GET",
            path + "/events",
            params={
                "buffer_instance_id": cursor["buffer_instance_id"],
                "after_seq": cursor["seq"],
            },
        ) as stream:
            assert stream.status_code == 200
            frame_lines = []
            for line in stream.iter_lines():
                if line:
                    frame_lines.append(line)
                elif frame_lines:
                    frame = "\n".join(frame_lines)
                    if (
                        "event: approval.updated" in frame
                        and '"status":"pending"' in frame
                    ):
                        pending_frame = frame
                        break
                    frame_lines.clear()
        assert "manage_viewing" in pending_frame

        view = _wait_for_view(
            client,
            path,
            lambda current: current["pending_approval"] or not current["active_task"],
        )

        assert view["pending_approval"], {
            **view,
            "messages": [
                {key: message.get(key) for key in ("role", "content", "details")}
                for message in view["messages"]
            ],
        }
        card = view["pending_approval"]
        assert provider.call_count == 1
        assert card["tool_name"] == "manage_viewing"
        assert card["preview"]["operation_label"] == "新建"
        assert (
            card["preview"]["availability_status_label"] == "未知，来源尚未核实在租状态"
        )
        assert "不会联系房东或中介" in card["preview"]["time_impact"]
        schedule = client.get(
            "/api/viewings", params={"workspace_id": "default"}
        ).json()
        assert schedule["appointments"] == []
        assert schedule["drafts"] == []

        decision = client.post(
            path + f"/approvals/{card['id']}/decision",
            json={
                "task_id": card["task_id"],
                "batch_message_id": card["trigger_message_id"],
                "history_generation": view["history_generation"],
                "client_request_id": "viewing-approve",
                "decision": "approve",
            },
        )
        assert decision.status_code == 202, decision.text
        _wait_for_view(client, path, lambda current: not current["active_task"])

        schedule = client.get(
            "/api/viewings", params={"workspace_id": "default"}
        ).json()
        assert len(schedule["appointments"]) == 1
        assert schedule["appointments"][0]["listing_id"] == listing_id
        assert schedule["appointments"][0]["revision"] == 1
        assert schedule["drafts"] == []
        assert provider.call_count == 2


def test_viewing_proposal_and_approval_recheck_off_market_status(tmp_path):
    ids: list[str] = []
    provider = _viewing_provider(ids)
    db = V2DatabaseSettings(
        _env_file=None, backend="sqlite", sqlite_path=str(tmp_path / "availability.db")
    )
    app = create_v2_app(
        db_settings=db,
        vector_settings=V2VectorSettings(
            _env_file=None, chroma_path=str(tmp_path / "availability-chroma")
        ),
        model_provider=provider,
        embedding_client=make_local_embedding_client(),
        allow_online_embeddings=False,
    )
    with TestClient(app) as client:
        candidate = client.post(
            "/api/workspaces/default/candidates",
            json={
                "title": "下架状态复核候选",
                "city": "杭州",
                "monthly_rent_cny": 3800,
                "min_lease_months": 6,
            },
        )
        assert candidate.status_code == 201, candidate.text
        ids.append(candidate.json()["id"])
        session_id = client.post("/api/workspaces/default/sessions").json()["id"]
        path = f"/api/workspaces/default/sessions/{session_id}"
        initial = client.get(path).json()
        sent = client.post(
            path + "/messages",
            json={
                "text": "安排这套候选看房",
                "history_generation": initial["history_generation"],
                "client_request_id": "availability-proposal",
            },
        )
        assert sent.status_code == 202, sent.text
        proposed = _wait_for_view(
            client, path, lambda current: current["pending_approval"] is not None
        )
        card = proposed["pending_approval"]
        updated = client.put(
            f"/api/viewings/listings/{ids[0]}/availability",
            params={"workspace_id": "default"},
            json={"status": "off_market", "source_note": "来源已报告下架"},
        )
        assert updated.status_code == 200, updated.text
        approved = client.post(
            path + f"/approvals/{card['id']}/decision",
            json={
                "task_id": card["task_id"],
                "batch_message_id": card["trigger_message_id"],
                "history_generation": proposed["history_generation"],
                "client_request_id": "availability-approve",
                "decision": "approve",
            },
        )
        assert approved.status_code == 202, approved.text
        done = _wait_for_view(client, path, lambda current: not current["active_task"])
        assert done["approval_history"][0]["status"] == "failed"

        second_session_id = client.post("/api/workspaces/default/sessions").json()["id"]
        second_path = f"/api/workspaces/default/sessions/{second_session_id}"
        second_initial = client.get(second_path).json()
        retried = client.post(
            second_path + "/messages",
            json={
                "text": "安排这套候选看房",
                "history_generation": second_initial["history_generation"],
                "client_request_id": "availability-after-off-market",
            },
        )
        assert retried.status_code == 202, retried.text
        after_off_market = _wait_for_view(
            client, second_path, lambda current: not current["active_task"]
        )
        assert after_off_market["pending_approval"] is None
        schedule = client.get(
            "/api/viewings", params={"workspace_id": "default"}
        ).json()
        assert schedule["appointments"] == []
        assert provider.call_count == 4


def test_viewing_batch_rejection_keeps_first_and_resumes_model(tmp_path):
    ids: list[str] = []

    def handler(request: ModelRequest, index: int) -> ScriptedStep:
        if index == 0:
            return ScriptedStep(
                tool_calls=(
                    ToolCallBlock(
                        id="viewing_a",
                        name="manage_viewing",
                        arguments={
                            "operation": "create",
                            "listing_ref": ids[0],
                            "slot": {
                                "starts_at": "2035-06-03T09:00:00+08:00",
                                "ends_at": "2035-06-03T09:30:00+08:00",
                                "travel_buffer_minutes": 30,
                            },
                        },
                    ),
                    ToolCallBlock(
                        id="viewing_b",
                        name="manage_viewing",
                        arguments={
                            "operation": "create",
                            "listing_ref": ids[1],
                            "slot": {
                                "starts_at": "2035-06-03T11:00:00+08:00",
                                "ends_at": "2035-06-03T11:30:00+08:00",
                                "travel_buffer_minutes": 30,
                            },
                        },
                    ),
                    ToolCallBlock(
                        id="viewing_c",
                        name="manage_viewing",
                        arguments={
                            "operation": "create",
                            "listing_ref": ids[0],
                            "slot": {
                                "starts_at": "2035-06-03T13:00:00+08:00",
                                "ends_at": "2035-06-03T13:30:00+08:00",
                                "travel_buffer_minutes": 30,
                            },
                        },
                    ),
                ),
                stop_reason="tool_use",
            )
        if index == 1:
            assert any(
                block.name == "manage_viewing"
                and ("skipped" in block.content or "跳过" in block.content)
                for message in request.messages
                if message.role == "tool"
                for block in message.content
                if isinstance(block, ToolResultBlock)
            )
            return ScriptedStep(
                tool_calls=(
                    ToolCallBlock(
                        id="resume_list_viewings",
                        name="list_viewings",
                        arguments={},
                    ),
                ),
                stop_reason="tool_use",
            )
        return ScriptedStep(chunks=("我已核对剩余日程事项。",), stop_reason="stop")

    provider = ScriptedModelProvider(handler=handler)
    db = V2DatabaseSettings(
        _env_file=None, backend="sqlite", sqlite_path=str(tmp_path / "batch.db")
    )
    app = create_v2_app(
        db_settings=db,
        vector_settings=V2VectorSettings(
            _env_file=None, chroma_path=str(tmp_path / "chroma-batch")
        ),
        model_provider=provider,
        embedding_client=make_local_embedding_client(),
        allow_online_embeddings=False,
    )
    with TestClient(app) as client:
        for index in range(2):
            response = client.post(
                "/api/workspaces/default/candidates",
                json={
                    "title": f"离线候选 {index}",
                    "city": "杭州",
                    "monthly_rent_cny": 3800,
                    "min_lease_months": 6,
                },
            )
            assert response.status_code == 201, response.text
            ids.append(response.json()["id"])
        session_id = client.post("/api/workspaces/default/sessions").json()["id"]
        path = f"/api/workspaces/default/sessions/{session_id}"
        initial = client.get(path).json()
        sent = client.post(
            path + "/messages",
            json={
                "text": "按顺序为两套房安排看房，拒绝后继续核对剩余事项",
                "history_generation": initial["history_generation"],
                "client_request_id": "batch-viewings",
            },
        )
        assert sent.status_code == 202, sent.text
        first = _wait_for_view(
            client, path, lambda current: current["pending_approval"] is not None
        )

        def decide(view, decision, key):
            card = view["pending_approval"]
            return client.post(
                path + f"/approvals/{card['id']}/decision",
                json={
                    "task_id": card["task_id"],
                    "batch_message_id": card["trigger_message_id"],
                    "history_generation": view["history_generation"],
                    "client_request_id": key,
                    "decision": decision,
                },
            )

        assert first["pending_approval"]["preview"]["listing_id"] == ids[0]
        assert decide(first, "approve", "approve-a").status_code == 202
        second = _wait_for_view(
            client,
            path,
            lambda current: (
                current["pending_approval"] is not None
                and current["pending_approval"]["preview"]["listing_id"] == ids[1]
            ),
        )
        assert second["pending_approval"]["preview"]["listing_id"] == ids[1]
        assert decide(second, "reject", "reject-b").status_code == 202
        done = _wait_for_view(client, path, lambda current: not current["active_task"])
        assert [item["status"] for item in done["approval_history"]] == [
            "completed",
            "rejected",
        ]
        assert provider.call_count == 3
        schedule = client.get(
            "/api/viewings", params={"workspace_id": "default"}
        ).json()
        assert [item["listing_id"] for item in schedule["appointments"]] == [ids[0]]
        assert schedule["drafts"] == []


def test_manual_http_and_agent_approval_race_for_same_slot(tmp_path):
    ids: list[str] = []
    provider = _viewing_provider(ids)
    db = V2DatabaseSettings(
        _env_file=None, backend="sqlite", sqlite_path=str(tmp_path / "race.db")
    )
    app = create_v2_app(
        db_settings=db,
        vector_settings=V2VectorSettings(
            _env_file=None, chroma_path=str(tmp_path / "chroma-race")
        ),
        model_provider=provider,
        embedding_client=make_local_embedding_client(),
        allow_online_embeddings=False,
    )
    with TestClient(app) as client:
        candidate = client.post(
            "/api/workspaces/default/candidates",
            json={
                "title": "并发争抢候选",
                "city": "杭州",
                "monthly_rent_cny": 3800,
                "min_lease_months": 6,
            },
        )
        assert candidate.status_code == 201, candidate.text
        ids.append(candidate.json()["id"])
        session_id = client.post("/api/workspaces/default/sessions").json()["id"]
        path = f"/api/workspaces/default/sessions/{session_id}"
        initial = client.get(path).json()
        client.post(
            path + "/messages",
            json={
                "text": "安排这个候选看房",
                "history_generation": initial["history_generation"],
                "client_request_id": "race-proposal",
            },
        )
        view = _wait_for_view(
            client, path, lambda current: current["pending_approval"] is not None
        )
        second_session_id = client.post("/api/workspaces/default/sessions").json()["id"]
        second_path = f"/api/workspaces/default/sessions/{second_session_id}"
        second_initial = client.get(second_path).json()
        second_sent = client.post(
            second_path + "/messages",
            json={
                "text": "安排同一时段看房",
                "history_generation": second_initial["history_generation"],
                "client_request_id": "race-proposal-second-session",
            },
        )
        assert second_sent.status_code == 202, second_sent.text
        second_view = _wait_for_view(
            client,
            second_path,
            lambda current: current["pending_approval"] is not None,
        )
        manual = client.post(
            "/api/viewings/drafts",
            json={
                "operation": "create",
                "listing_id": ids[0],
                "slot": {
                    "starts_at": "2035-06-03T09:00:00+08:00",
                    "ends_at": "2035-06-03T09:30:00+08:00",
                    "travel_buffer_minutes": 30,
                },
            },
        )
        assert manual.status_code == 201, manual.text
        card = view["pending_approval"]
        payload = {
            "task_id": card["task_id"],
            "batch_message_id": card["trigger_message_id"],
            "history_generation": view["history_generation"],
            "client_request_id": "race-approve",
            "decision": "approve",
        }
        second_card = second_view["pending_approval"]
        second_payload = {
            "task_id": second_card["task_id"],
            "batch_message_id": second_card["trigger_message_id"],
            "history_generation": second_view["history_generation"],
            "client_request_id": "race-approve-second",
            "decision": "approve",
        }
        barrier = Barrier(3)

        def approve_agent():
            barrier.wait(timeout=3)
            return client.post(path + f"/approvals/{card['id']}/decision", json=payload)

        def confirm_page():
            barrier.wait(timeout=3)
            return client.post(f"/api/viewings/drafts/{manual.json()['id']}/confirm")

        def approve_second_agent():
            barrier.wait(timeout=3)
            return client.post(
                second_path + f"/approvals/{second_card['id']}/decision",
                json=second_payload,
            )

        with ThreadPoolExecutor(max_workers=3) as executor:
            agent_future = executor.submit(approve_agent)
            page_future = executor.submit(confirm_page)
            second_agent_future = executor.submit(approve_second_agent)
            agent_response = agent_future.result(timeout=5)
            page_response = page_future.result(timeout=5)
            second_agent_response = second_agent_future.result(timeout=5)
        assert agent_response.status_code in (202, 409)
        assert page_response.status_code in (200, 409)
        assert second_agent_response.status_code in (202, 409)
        done = _wait_for_view(client, path, lambda current: not current["active_task"])
        second_done = _wait_for_view(
            client, second_path, lambda current: not current["active_task"]
        )
        schedule = client.get(
            "/api/viewings", params={"workspace_id": "default"}
        ).json()
        assert len(schedule["appointments"]) == 1
        assert schedule["appointments"][0]["slot"]["starts_at"].startswith(
            "2035-06-03T01:00:00"
        )
        assert (
            len(
                [
                    item
                    for item in done["approval_history"]
                    if item["status"] == "completed"
                ]
            )
            <= 1
        )
        assert (
            len(
                [
                    item
                    for item in second_done["approval_history"]
                    if item["status"] == "completed"
                ]
            )
            <= 1
        )
        assert provider.call_count == 4


def test_reschedule_audit_failure_rolls_back_slot_and_revision(tmp_path):
    ids: list[str] = []
    appointment_ids: list[str] = []

    def handler(request: ModelRequest, index: int) -> ScriptedStep:
        latest_user_text = "".join(
            getattr(block, "text", "")
            for message in reversed(request.messages)
            if message.role == "user"
            for block in message.content
        )
        current_turn_has_viewing_result = False
        for message in reversed(request.messages):
            if message.role == "user":
                break
            if message.role == "tool" and any(
                isinstance(block, ToolResultBlock) and block.name == "manage_viewing"
                for block in message.content
            ):
                current_turn_has_viewing_result = True
        if index == 0:
            return ScriptedStep(
                tool_calls=(
                    ToolCallBlock(
                        id="create_before_fault",
                        name="manage_viewing",
                        arguments={
                            "operation": "create",
                            "listing_ref": ids[0],
                            "slot": {
                                "starts_at": "2035-06-03T09:00:00+08:00",
                                "ends_at": "2035-06-03T09:30:00+08:00",
                                "travel_buffer_minutes": 30,
                            },
                        },
                    ),
                ),
                stop_reason="tool_use",
            )
        if "改到明天" in latest_user_text and not current_turn_has_viewing_result:
            return ScriptedStep(
                tool_calls=(
                    ToolCallBlock(
                        id="reschedule_with_fault",
                        name="manage_viewing",
                        arguments={
                            "operation": "reschedule",
                            "appointment_id": appointment_ids[0],
                            "slot": {
                                "starts_at": "2035-06-04T10:00:00+08:00",
                                "ends_at": "2035-06-04T10:30:00+08:00",
                                "travel_buffer_minutes": 30,
                            },
                        },
                    ),
                ),
                stop_reason="tool_use",
            )
        return ScriptedStep(chunks=("已根据当前日程继续核对。",), stop_reason="stop")

    provider = ScriptedModelProvider(handler=handler)
    db_path = tmp_path / "reschedule-fault.db"
    app = create_v2_app(
        db_settings=V2DatabaseSettings(
            _env_file=None, backend="sqlite", sqlite_path=str(db_path)
        ),
        vector_settings=V2VectorSettings(
            _env_file=None, chroma_path=str(tmp_path / "chroma-reschedule-fault")
        ),
        model_provider=provider,
        embedding_client=make_local_embedding_client(),
        allow_online_embeddings=False,
    )
    with TestClient(app) as client:
        candidate = client.post(
            "/api/workspaces/default/candidates",
            json={
                "title": "改期回滚候选",
                "city": "杭州",
                "monthly_rent_cny": 3800,
                "min_lease_months": 6,
            },
        )
        assert candidate.status_code == 201, candidate.text
        ids.append(candidate.json()["id"])
        session_id = client.post("/api/workspaces/default/sessions").json()["id"]
        path = f"/api/workspaces/default/sessions/{session_id}"

        def ask(text: str, request_id: str):
            view = client.get(path).json()
            response = client.post(
                path + "/messages",
                json={
                    "text": text,
                    "history_generation": view["history_generation"],
                    "client_request_id": request_id,
                },
            )
            assert response.status_code == 202, response.text
            return _wait_for_view(
                client, path, lambda current: current["pending_approval"] is not None
            )

        def decide(view, request_id: str):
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

        first = ask("安排一次看房", "create-before-reschedule")
        assert decide(first, "create-approval").status_code == 202
        _wait_for_view(client, path, lambda current: not current["active_task"])
        schedule = client.get(
            "/api/viewings", params={"workspace_id": "default"}
        ).json()
        appointment = schedule["appointments"][0]
        appointment_ids.append(appointment["id"])
        old_slot = appointment["slot"]
        assert appointment["revision"] == 1

        with sqlite3.connect(db_path) as connection:
            connection.execute(
                """
                CREATE TRIGGER fail_applied_viewing_audit
                BEFORE INSERT ON viewing_drafts WHEN NEW.status='applied'
                BEGIN SELECT RAISE(ABORT, 'injected applied audit failure'); END
                """
            )

        proposed = ask("把看房改到明天", "reschedule-with-fault")
        assert proposed["pending_approval"]["preview"]["operation"] == "reschedule"
        assert decide(proposed, "reschedule-approval").status_code == 202
        after = _wait_for_view(client, path, lambda current: not current["active_task"])
        assert after["approval_history"][-1]["status"] == "failed"
        schedule = client.get(
            "/api/viewings", params={"workspace_id": "default"}
        ).json()
        assert len(schedule["appointments"]) == 1
        assert schedule["appointments"][0]["slot"] == old_slot
        assert schedule["appointments"][0]["revision"] == 1
        assert provider.call_count == 4


def test_approval_receipt_failure_rolls_back_appointment(tmp_path):
    ids: list[str] = []
    provider = _viewing_provider(ids)
    db_path = tmp_path / "receipt-fault.db"
    app = create_v2_app(
        db_settings=V2DatabaseSettings(
            _env_file=None, backend="sqlite", sqlite_path=str(db_path)
        ),
        vector_settings=V2VectorSettings(
            _env_file=None, chroma_path=str(tmp_path / "chroma-receipt-fault")
        ),
        model_provider=provider,
        embedding_client=make_local_embedding_client(),
        allow_online_embeddings=False,
    )
    with TestClient(app) as client:
        candidate = client.post(
            "/api/workspaces/default/candidates",
            json={
                "title": "回执失败候选",
                "city": "杭州",
                "monthly_rent_cny": 3800,
                "min_lease_months": 6,
            },
        )
        assert candidate.status_code == 201, candidate.text
        ids.append(candidate.json()["id"])
        session_id = client.post("/api/workspaces/default/sessions").json()["id"]
        path = f"/api/workspaces/default/sessions/{session_id}"
        initial = client.get(path).json()
        sent = client.post(
            path + "/messages",
            json={
                "text": "安排一次看房",
                "history_generation": initial["history_generation"],
                "client_request_id": "receipt-fault-proposal",
            },
        )
        assert sent.status_code == 202, sent.text
        proposed = _wait_for_view(
            client, path, lambda current: current["pending_approval"] is not None
        )
        card = proposed["pending_approval"]
        with sqlite3.connect(db_path) as connection:
            connection.execute(
                f"""
                CREATE TRIGGER fail_viewing_approval_receipt
                BEFORE UPDATE ON approvals
                WHEN NEW.id='{card["id"]}' AND NEW.status='completed'
                BEGIN SELECT RAISE(ABORT, 'injected receipt failure'); END
                """
            )
        response = client.post(
            path + f"/approvals/{card['id']}/decision",
            json={
                "task_id": card["task_id"],
                "batch_message_id": card["trigger_message_id"],
                "history_generation": proposed["history_generation"],
                "client_request_id": "receipt-fault-approve",
                "decision": "approve",
            },
        )
        assert response.status_code == 202, response.text
        done = _wait_for_view(client, path, lambda current: not current["active_task"])
        assert done["approval_history"][0]["status"] == "failed"
        schedule = client.get(
            "/api/viewings", params={"workspace_id": "default"}
        ).json()
        assert schedule["appointments"] == []
        assert provider.call_count == 2


def test_independent_viewings_drafts_work_without_model_and_stay_out_of_session(
    tmp_path,
):
    app, temp_dir = create_offline_test_app(
        scenario="viewings-unconfigured",
        delay_ms=0,
        db_path=tmp_path / "no-model-viewings.db",
        chroma_path=tmp_path / "no-model-chroma",
    )
    assert temp_dir is None
    with TestClient(app) as client:
        assert client.get("/api/v2/status").json()["model_configured"] is False
        schedule = client.get(
            "/api/viewings", params={"workspace_id": "default"}
        ).json()
        candidate = next(
            item
            for item in schedule["candidates"]
            if item["title"] == "示例·滨江地铁精装一居"
        )
        draft = client.post(
            "/api/viewings/drafts",
            json={
                "operation": "create",
                "listing_id": candidate["id"],
                "slot": {
                    "starts_at": "2036-06-03T09:00:00+08:00",
                    "ends_at": "2036-06-03T09:30:00+08:00",
                    "travel_buffer_minutes": 30,
                },
            },
        )
        assert draft.status_code == 201, draft.text
        session_id = client.post("/api/workspaces/default/sessions").json()["id"]
        session = client.get(f"/api/workspaces/default/sessions/{session_id}").json()
        assert session["messages"] == []
        updated_schedule = client.get(
            "/api/viewings", params={"workspace_id": "default"}
        ).json()
        assert [item["id"] for item in updated_schedule["drafts"]] == [
            draft.json()["id"]
        ]

        second_workspace = client.post(
            "/api/workspaces", json={"name": "独立日程隔离工作区"}
        )
        assert second_workspace.status_code == 201, second_workspace.text
        second_id = second_workspace.json()["id"]
        second_candidate = client.post(
            f"/api/workspaces/{second_id}/candidates",
            json={
                "title": "第二工作区候选",
                "city": "杭州",
                "monthly_rent_cny": 3800,
                "min_lease_months": 6,
            },
        )
        assert second_candidate.status_code == 201, second_candidate.text
        second_listing_id = second_candidate.json()["id"]
        scoped_draft = client.post(
            "/api/viewings/drafts",
            params={"workspace_id": second_id},
            json={
                "operation": "create",
                "listing_id": second_listing_id,
                "slot": {
                    "starts_at": "2036-06-03T10:00:00+08:00",
                    "ends_at": "2036-06-03T10:30:00+08:00",
                    "travel_buffer_minutes": 30,
                },
            },
        )
        assert scoped_draft.status_code == 201, scoped_draft.text
        wrong_scope = client.post(
            f"/api/viewings/drafts/{scoped_draft.json()['id']}/confirm",
            params={"workspace_id": "default"},
        )
        assert wrong_scope.status_code == 404
        confirmed_scoped_draft = client.post(
            f"/api/viewings/drafts/{scoped_draft.json()['id']}/confirm",
            params={"workspace_id": second_id},
        )
        assert confirmed_scoped_draft.status_code == 200
        second_schedule = client.get(
            "/api/viewings", params={"workspace_id": second_id}
        ).json()
        assert [item["listing_id"] for item in second_schedule["appointments"]] == [
            second_listing_id
        ]
        wrong_availability_scope = client.put(
            f"/api/viewings/listings/{second_listing_id}/availability",
            params={"workspace_id": "default"},
            json={"status": "off_market", "source_note": "离线隔离验证"},
        )
        assert wrong_availability_scope.status_code == 404


def test_offline_test_app_injects_price_change_and_preserves_confirmation(tmp_path):
    app, temp_dir = create_offline_test_app(
        scenario="viewings",
        delay_ms=0,
        db_path=tmp_path / "offline-candidates.db",
        chroma_path=tmp_path / "offline-chroma",
    )
    assert temp_dir is None
    with TestClient(app) as client:
        candidates = client.get("/api/workspaces/default/candidates").json()["items"]
        candidate = next(
            item
            for item in candidates
            if item["listing"]["external_source"]["reference"] == "sample_hz_xh_4200"
        )
        listing = candidate["listing"]
        listing_id = listing["id"]
        confirmed = client.post(
            f"/api/workspaces/default/candidates/{listing_id}/confirm",
            json={"monthly_rent_cny": 3500},
        )
        assert confirmed.status_code == 200, confirmed.text
        assert confirmed.json()["confirmed_fields"]["monthly_rent_cny"]["value"] == 3500
        injected = client.post(
            "/__test__/sources/guanyu/sample_hz_xh_4200/rent",
            json={"monthly_rent_cny": 4700},
        )
        assert injected.status_code == 200, injected.text
        refreshed = client.post(
            "/api/workspaces/default/candidates/refresh",
            json={"ids": [listing_id], "force": True},
        )
        assert refreshed.status_code == 200, refreshed.text
        item = next(
            item
            for item in refreshed.json()["items"]
            if item["listing"]["id"] == listing_id
        )
        assert (
            item["listing"]
            .get("confirmed_fields", {})
            .get("monthly_rent_cny", {})
            .get("value")
            == 3500
        ), item["listing"]
        assert item["listing"]["monthly_rent_cny"] == 3500
        assert item["listing"]["external_source"]["rent_to_cny"] == 4700
        assert item["listing"]["rent_quote_conflict"] is True
        comparison = client.post(
            "/api/workspaces/default/candidates/compare",
            json={"ids": [listing_id], "refresh": False},
        )
        assert comparison.status_code == 200, comparison.text
        compared = comparison.json()["items"][0]
        assert compared["listing"]["monthly_rent_cny"] == 3500
        assert compared["verification"]["quote_conflict"] is True


def test_offline_search_only_proposes_the_exact_selected_snapshot(tmp_path):
    app, temp_dir = create_offline_test_app(
        scenario="listing-save",
        delay_ms=0,
        db_path=tmp_path / "exact-snapshot.db",
        chroma_path=tmp_path / "exact-snapshot-chroma",
    )
    assert temp_dir is None
    with TestClient(app) as client:
        session_id = client.post("/api/workspaces/default/sessions").json()["id"]
        path = f"/api/workspaces/default/sessions/{session_id}"
        initial = client.get(path).json()
        first = client.post(
            path + "/messages",
            json={
                "text": "请搜索杭州可租房源",
                "history_generation": initial["history_generation"],
                "client_request_id": "search-for-selection",
            },
        )
        assert first.status_code == 202, first.text
        searched = _wait_for_view(
            client, path, lambda current: not current["active_task"]
        )
        assert searched["pending_approval"] is None
        result_message = next(
            message
            for message in searched["messages"]
            if message["role"] == "tool_result"
            and message.get("details", {}).get("scope") == "platform"
        )
        matches = result_message["details"]["matches"]
        assert len(matches) >= 2
        selected = matches[1]
        snapshot_id = selected["snapshot_id"]
        text = (
            "请帮我保存以下已勾选的平台房源快照（共 1 套）：\n"
            f"1. {selected['title']} snapshot_id: {snapshot_id}"
        )
        current = client.get(path).json()
        proposed_response = client.post(
            path + "/messages",
            json={
                "text": text,
                "history_generation": current["history_generation"],
                "client_request_id": "propose-exact-snapshot",
            },
        )
        assert proposed_response.status_code == 202, proposed_response.text
        proposed = _wait_for_view(
            client, path, lambda current: current["pending_approval"] is not None
        )
        card = proposed["pending_approval"]
        assert card["tool_name"] == "save_external_candidate"
        assert [item["snapshot_id"] for item in card["preview"]["items"]] == [
            snapshot_id
        ]
        decision = client.post(
            path + f"/approvals/{card['id']}/decision",
            json={
                "task_id": card["task_id"],
                "batch_message_id": card["trigger_message_id"],
                "history_generation": proposed["history_generation"],
                "client_request_id": "save-exact-snapshot",
                "decision": "approve",
                "selected_snapshot_ids": [snapshot_id],
            },
        )
        assert decision.status_code == 202, decision.text
        _wait_for_view(client, path, lambda current: not current["active_task"])
        candidates = client.get("/api/workspaces/default/candidates").json()["items"]
        saved = [
            item["listing"]
            for item in candidates
            if item["listing"].get("external_source") is not None
        ]
        assert len(saved) == 1
        assert saved[0]["external_source"]["reference"] == selected["reference"]


def test_offline_viewing_create_parses_title_before_time_field(tmp_path):
    app, temp_dir = create_offline_test_app(
        scenario="viewings",
        delay_ms=0,
        db_path=tmp_path / "viewing-title-boundary.db",
        chroma_path=tmp_path / "viewing-title-boundary-chroma",
    )
    assert temp_dir is None
    with TestClient(app) as client:
        candidates = client.get("/api/workspaces/default/candidates").json()["items"]
        selected = next(
            item["listing"]
            for item in candidates
            if item["listing"]["title"] == "示例·滨江地铁精装一居"
        )
        session_id = client.post("/api/workspaces/default/sessions").json()["id"]
        path = f"/api/workspaces/default/sessions/{session_id}"
        initial = client.get(path).json()
        response = client.post(
            path + "/messages",
            json={
                "text": "[看房新建] 标题=示例·滨江地铁精装一居 时间=2035-06-03T09:00:00+08:00",
                "history_generation": initial["history_generation"],
                "client_request_id": "viewing-title-boundary",
            },
        )
        assert response.status_code == 202, response.text
        proposed = _wait_for_view(
            client, path, lambda current: current["pending_approval"] is not None
        )
        preview = proposed["pending_approval"]["preview"]
        assert preview["listing_title"] == "示例·滨江地铁精装一居"
        assert preview["listing_id"] == selected["id"]


def test_offline_search_select_compare_and_approve_selected_viewing_only(tmp_path):
    app, temp_dir = create_offline_test_app(
        scenario="viewings-flow",
        delay_ms=0,
        db_path=tmp_path / "search-viewing-flow.db",
        chroma_path=tmp_path / "search-viewing-flow-chroma",
    )
    assert temp_dir is None
    with TestClient(app) as client:
        assert client.get("/api/workspaces/default/candidates").json()["items"] == []
        session_id = client.post("/api/workspaces/default/sessions").json()["id"]
        path = f"/api/workspaces/default/sessions/{session_id}"

        def ask(text: str, request_id: str):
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
            return _wait_for_view(
                client,
                path,
                lambda view: (
                    view["pending_approval"] is not None or not view["active_task"]
                ),
            )

        def decide(view, decision: str, request_id: str):
            card = view["pending_approval"]
            return client.post(
                path + f"/approvals/{card['id']}/decision",
                json={
                    "task_id": card["task_id"],
                    "batch_message_id": card["trigger_message_id"],
                    "history_generation": view["history_generation"],
                    "client_request_id": request_id,
                    "decision": decision,
                },
            )

        searched = ask("请搜索杭州平台房源", "flow-search")
        assert searched["pending_approval"] is None
        search_result = next(
            message
            for message in searched["messages"]
            if message["role"] == "tool_result"
            and message.get("details", {}).get("scope") == "platform"
        )
        matches = search_result["details"]["matches"]
        assert len(matches) >= 2
        selected = matches[:2]
        selected_snapshot_ids = [item["snapshot_id"] for item in selected]

        selection_text = "\n".join(
            f"{index}. {item['title']} snapshot_id: {item['snapshot_id']}"
            for index, item in enumerate(selected, start=1)
        )
        save_proposal = ask(
            f"请只保存以下已勾选的平台房源：\n{selection_text}",
            "flow-save-selected",
        )
        save_card = save_proposal["pending_approval"]
        assert save_card["tool_name"] == "save_external_candidate"
        assert [item["snapshot_id"] for item in save_card["preview"]["items"]] == (
            selected_snapshot_ids
        )
        saved_response = client.post(
            path + f"/approvals/{save_card['id']}/decision",
            json={
                "task_id": save_card["task_id"],
                "batch_message_id": save_card["trigger_message_id"],
                "history_generation": save_proposal["history_generation"],
                "client_request_id": "flow-save-approve",
                "decision": "approve",
                "selected_snapshot_ids": selected_snapshot_ids,
            },
        )
        assert saved_response.status_code == 202, saved_response.text
        saved_done = _wait_for_view(client, path, lambda view: not view["active_task"])
        candidates = client.get("/api/workspaces/default/candidates").json()["items"]
        saved_by_reference = {
            item["listing"]["external_source"]["reference"]: item["listing"]
            for item in candidates
            if item["listing"].get("external_source") is not None
        }
        assert len(saved_by_reference) == 2
        assert set(saved_by_reference) == {item["reference"] for item in selected}
        listing_ids = [saved_by_reference[item["reference"]]["id"] for item in selected]
        assert all(listing_ids)

        compared = ask(
            f"[比较候选] listing_ids={listing_ids[0]},{listing_ids[1]}",
            "flow-compare-saved",
        )
        comparison = next(
            message["details"]
            for message in compared["messages"]
            if message["role"] == "tool_result"
            and message.get("details", {}).get("scope") == "workspace"
        )
        assert comparison["total"] == 2
        assert {item["id"] for item in comparison["items"]} == set(listing_ids)

        batch = ask(
            f"[批量约看] listing_ids={listing_ids[0]},{listing_ids[1]} "
            "时间=2035-06-03T09:00:00+08:00",
            "flow-viewing-batch",
        )
        first_card = batch["pending_approval"]
        assert first_card["tool_name"] == "manage_viewing"
        assert first_card["preview"]["listing_id"] == listing_ids[0]
        first_decision = decide(batch, "approve", "flow-approve-first")
        assert first_decision.status_code == 202, first_decision.text
        second = _wait_for_view(
            client,
            path,
            lambda view: (
                view["pending_approval"] is not None
                and view["pending_approval"]["preview"]["listing_id"] == listing_ids[1]
            ),
        )
        second_card = second["pending_approval"]
        assert second_card["tool_name"] == "manage_viewing"
        assert second_card["preview"]["listing_id"] == listing_ids[1]
        second_decision = decide(second, "reject", "flow-reject-second")
        assert second_decision.status_code == 202, second_decision.text
        done = _wait_for_view(client, path, lambda view: not view["active_task"])
        assert [item["status"] for item in done["approval_history"][-2:]] == [
            "completed",
            "rejected",
        ]
        viewing_queries = [
            message
            for message in done["messages"]
            if message["role"] == "tool_result"
            and message.get("details", {}).get("tool_name") == "list_viewings"
        ]
        assert len(viewing_queries) == 1
        rejected_viewing = next(
            message
            for message in done["messages"]
            if message["role"] == "tool_result"
            and message.get("details", {}).get("tool_name") == "manage_viewing"
            and message.get("details", {}).get("status") == "rejected"
        )
        assert rejected_viewing["id"] < viewing_queries[0]["id"]
        assert viewing_queries[0]["details"]["call_index"] == 0
        assistant_texts = [
            "".join(
                block.get("text", "")
                for block in message["content"]
                if block.get("type") == "text"
            )
            for message in done["messages"]
            if message["role"] == "assistant"
        ]
        assert assistant_texts[-1].startswith("已核对当前看房日程：")
        assert "已达到单轮" not in assistant_texts[-1]
        assert "离线脚本综合核对" not in assistant_texts[-1]
        assert any(
            message["role"] == "tool_result"
            and message.get("details", {})
            .get("summary", "")
            .startswith("已确认看房预约")
            for message in done["messages"]
        )

        repeated = decide(batch, "approve", "flow-repeat-first-approval")
        assert repeated.status_code == 409, repeated.text
        assert repeated.json()["detail"]["code"] == "approval_conflict"
        schedule = client.get(
            "/api/viewings", params={"workspace_id": "default"}
        ).json()
        assert [item["listing_id"] for item in schedule["appointments"]] == [
            listing_ids[0]
        ]
        assert len(schedule["appointments"]) == 1
        assert schedule["appointments"][0]["revision"] == 1
        assert schedule["drafts"] == []
        assert len(saved_done["approval_history"]) == 1
