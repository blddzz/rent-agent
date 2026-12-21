import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from time import monotonic, sleep

import httpx
import pytest

from tests.support.v2_test_app import create_offline_test_app
from tests.test_v2_sessions import _run_loopback_server

WS = "/api/workspaces/default"
RENT = "max_monthly_rent_cny"


@pytest.fixture
def live(tmp_path):
    app, _ = create_offline_test_app(
        scenario="approvals",
        delay_ms=0,
        db_path=tmp_path / "approval.db",
        chroma_path=tmp_path / "chroma_v2",
    )
    with (
        _run_loopback_server(app) as url,
        httpx.Client(base_url=url, trust_env=False) as client,
    ):
        path = WS + "/sessions/" + client.post(WS + "/sessions").json()["id"]
        yield client, path


def wait_view(client, path, ready):
    deadline = monotonic() + 5
    while True:
        view = client.get(path).json()
        if ready(view):
            return view
        assert monotonic() < deadline, view
        sleep(0.02)


def send(client, path, text):
    view = client.get(path).json()
    response = client.post(
        path + "/messages",
        json={
            "text": text,
            "history_generation": view["history_generation"],
            "client_request_id": text,
        },
    )
    assert response.status_code == 202, response.text
    return wait_view(
        client, path, lambda v: v["pending_approval"] or not v["active_task"]
    )


def command(path, view, decision="approve"):
    card = view["pending_approval"]
    return path + "/approvals/" + card["id"] + "/decision", dict(
        task_id=card["task_id"],
        batch_message_id=card["trigger_message_id"],
        history_generation=view["history_generation"],
        client_request_id="click",
        decision=decision,
    )


def test_two_tabs_approve_once(live):
    client, path = live
    view = send(client, path, "预算改为4000再搜索")
    assert view["pending_approval"], view
    assert view["pending_approval"]["preview"] == {
        "before": {RENT: 4500},
        "after": {RENT: 4000},
    }
    url, data = command(path, view)
    barrier = Barrier(2)

    def approve(tab):
        barrier.wait(timeout=3)
        return client.post(url, json=data | {"client_request_id": tab})

    with ThreadPoolExecutor(2) as pool:
        responses = sorted(pool.map(approve, ["a", "b"]), key=lambda r: r.status_code)
    assert [r.status_code for r in responses] == [202, 409], [r.text for r in responses]
    assert responses[0].json()["status"] == "executing"
    assert responses[1].json()["detail"]["code"] == "approval_conflict"
    done = wait_view(client, path, lambda v: not v["active_task"])
    assert [c["status"] for c in done["approval_history"]] == ["completed"]
    assert client.get("/api/workspaces").json()[0][RENT] == 4000
    results = [m["details"] for m in done["messages"] if m["role"] == "tool_result"]
    assert len(results) == 2
    assert results[1]["applied_criteria"]["effective"][RENT] == 4000
    for request_id in ("a", "b"):
        assert (
            client.post(url, json=data | {"client_request_id": request_id}).status_code
            == 409
        )
    cursor = view["event_cursor"]
    with client.stream(
        "GET",
        path + "/events",
        params={"buffer_instance_id": cursor["buffer_instance_id"], "after_seq": 0},
    ) as stream:
        updates = []
        for line in stream.iter_lines():
            if line.startswith("data: "):
                event = json.loads(line[6:])
                if event["type"] == "approval.updated":
                    updates.append(event)
                    if len(updates) == 3:
                        break
    assert [e["payload"]["approval"]["status"] for e in updates] == [
        "pending",
        "executing",
        "completed",
    ]
    assert updates[0]["payload"]["approval"] == view["pending_approval"]
    assert updates[-1]["payload"]["approval"] == done["approval_history"][0]


def test_next_write_requires_own_decision(live):
    client, path = live
    first = send(client, path, "[batch] 调预算再记忆")
    url, data = command(path, first)
    assert client.post(url, json=data).status_code == 202
    second = wait_view(
        client,
        path,
        lambda v: (
            not v["active_task"]
            or (
                v["pending_approval"]
                and v["pending_approval"]["id"] != first["pending_approval"]["id"]
            )
        ),
    )
    assert second["pending_approval"]
    assert second["pending_approval"]["tool_name"] == "record_workspace_memory"
    assert client.get(WS + "/memories").json() == []
    assert client.post(url, json=data).status_code == 409
    url, data = command(path, second)
    assert (
        client.post(url, json=data | {"client_request_id": "second"}).status_code == 202
    )
    done = wait_view(client, path, lambda v: not v["active_task"])
    assert len(done["approval_history"]) == 2
    (saved,) = client.get(WS + "/memories").json()
    assert saved["source_kind"] == "agent"
    assert saved["content"] == second["pending_approval"]["preview"]["after"]["content"]


def test_reject_and_invalid_decisions(live):
    client, path = live
    view = send(client, path, "[budget]")
    url, data = command(path, view, "reject")
    other = client.post("/api/workspaces", json={"name": "第二工作区"}).json()["id"]
    assert (
        client.post(url.replace(WS, "/api/workspaces/" + other), json=data).status_code
        == 404
    )
    for change in (
        {"task_id": "wrong"},
        {"batch_message_id": 99},
        {"history_generation": 42},
    ):
        assert client.post(url, json=data | change).status_code == 409
    for change in (
        {"decision": "同意"},
        {"arguments": {}},
        {"history_generation": False},
    ):
        assert client.post(url, json=data | change).status_code == 422
    assert (
        client.post(
            path + "/messages",
            json={
                "text": "同意",
                "history_generation": 0,
                "client_request_id": "spoken",
            },
        ).status_code
        == 409
    )
    assert client.get(path).json()["pending_approval"] == view["pending_approval"]
    assert (
        next(w for w in client.get("/api/workspaces").json() if w["id"] == "default")[
            RENT
        ]
        == 4500
    )
    assert client.post(url, json=data).status_code == 202
    done = wait_view(client, path, lambda v: not v["active_task"])
    assert [
        m["details"]["status"] for m in done["messages"] if m["role"] == "tool_result"
    ] == ["rejected", "skipped"]
    assert client.post(url, json=data | {"decision": "approve"}).status_code == 409
    assert (
        next(w for w in client.get("/api/workspaces").json() if w["id"] == "default")[
            RENT
        ]
        == 4500
    )


@pytest.mark.parametrize(
    "stale", [True, False], ids=["facts-changed", "receipt-rollback"]
)
def test_failed_write_never_advances_batch(live, tmp_path, stale):
    client, path = live
    view = send(client, path, "[budget]")
    url, data = command(path, view)
    if stale:
        assert client.patch(WS, json={RENT: 4100}).status_code == 200
    else:
        with sqlite3.connect(tmp_path / "approval.db") as db:
            db.execute("""CREATE TRIGGER fail_receipt BEFORE UPDATE ON approvals
            WHEN NEW.status='completed' BEGIN SELECT RAISE(ABORT,'receipt failed'); END""")
    assert client.post(url, json=data).status_code == 202
    done = wait_view(client, path, lambda v: not v["active_task"])
    assert done["approval_history"][0]["status"] == "failed"
    assert [
        m["details"]["status"] for m in done["messages"] if m["role"] == "tool_result"
    ] == ["failed", "skipped"]
    assert client.get("/api/workspaces").json()[0][RENT] == (4100 if stale else 4500)
