import pytest
from test_agent_phase2 import external_offer
from test_agent_viewing_tasks import task_view
from test_agent_viewings import client as client
from test_agent_viewings import schedule, session_path, use_demo_mode
from test_sqlite_backend import database_file as database_file
from test_workspaces import create_workspace, stream

from app.agent import store
from app.agent.models import Facts
from app.integrations import listing_sources


def search(client, monkeypatch, count=3, incomplete=()):
    use_demo_mode(monkeypatch)
    workspace = create_workspace(
        client, city="杭州", max_monthly_rent_cny=4000, lease_months=6
    )["id"]
    path = session_path(client, workspace)
    offers = {
        str(i): external_offer(
            f"source-{i}", str(i), "anjuke", 3000 + i, min_lease_months=3
        )
        for i in range(1, count + 1)
    }
    monkeypatch.setattr(
        listing_sources.ListingSourceOrchestrator,
        "search",
        lambda *_: listing_sources.ExternalSearchResult(
            matches=list(offers.values()), pending_confirmation=[], empty_reason=None
        ),
    )
    monkeypatch.setattr(
        listing_sources,
        "resolve_external",
        lambda selection: offers[selection.reference],
    )
    assert stream(client, path, f"在安居客找杭州{count}套房源")[-1][0] == "completed"
    if incomplete:
        # Simulate a historical search that did not retain the platform URL.
        session = path.split("/")[-1]
        with store.connect() as connection, connection.cursor() as cursor:
            row = store.authorized_session(
                cursor, session, None, workspace_id=workspace
            )
            facts = Facts.model_validate_json(row["facts_json"])
            for entry in facts.candidates:
                if entry.reference in incomplete:
                    entry.url = None
            cursor.execute(
                "UPDATE agent_sessions SET facts_json = %s WHERE id = %s",
                (facts.model_dump_json(), session),
            )
            connection.commit()
    return workspace, path, offers


def test_approve_only_selected_and_resume_only_their_viewings(client, monkeypatch):
    workspace, path, _ = search(client, monkeypatch)
    stream(client, path, "保存第三套，第二套和第一套并安排周六看房。", number=2)
    card = task_view(client, path, "waiting_approval")["pending_action"]
    assert [o["id"] for o in card["save_options"] if o["selected"]] == [
        "source-3",
        "source-2",
        "source-1",
    ]
    url = f"{path}/approvals/{card['id']}/approve"
    for ids in ([], ["foreign"], ["source-1", "source-1"]):
        assert client.post(url, json={"selected_ids": ids}).status_code == 422
    assert schedule(client, workspace)["candidates"] == []
    ids = ["source-1", "source-3"]
    response = client.post(url, json={"selected_ids": ids})
    assert response.status_code == 200, response.text
    receipt = response.json()
    assert [x["title"] for x in receipt["result"]["listings"]] == ["西兴 3", "西兴 1"]
    assert client.post(url, json={"selected_ids": ids[::-1]}).json() == receipt
    assert client.post(url, json={"selected_ids": ["source-2"]}).status_code == 409
    for title, decision in [("西兴 3", "approve"), ("西兴 1", "reject")]:
        card = task_view(client, path, "waiting_approval", after_action=card["id"])[
            "pending_action"
        ]
        assert card["preview"]["房源"] == title
        assert (
            client.post(f"{path}/approvals/{card['id']}/{decision}").status_code == 200
        )
    final = task_view(client, path, "completed")
    assert final["resolved_actions"][0] == receipt
    assert len(final["resolved_actions"]) == 3
    assert [o["selected"] for o in receipt["save_options"]] == [True, False, True]
    assert "西兴 2，未勾选" in final["turns"][-1]["reply"]
    assert len(schedule(client, workspace)["appointments"]) == 1


def test_seven_offers_follow_request_order_across_cards(client, monkeypatch):
    workspace, path, _ = search(client, monkeypatch, 7)
    events = stream(
        client,
        path,
        "保存第七套、第一套、第二套、第三套、第四套、第五套、第六套。",
        number=2,
    )
    card = events[-1][1]["trace"]["result"]["pending_action"]
    assert [o["title"] for o in card["save_options"] if o["selected"]] == [
        f"西兴 {i}" for i in (7, 1, 2, 3, 4, 5)
    ]
    assert client.post(f"{path}/approvals/{card['id']}/reject").status_code == 200
    following = task_view(client, path, "waiting_approval", after_action=card["id"])[
        "pending_action"
    ]
    assert [o["title"] for o in following["save_options"] if o["selected"]] == [
        "西兴 6"
    ]
    assert (
        client.post(
            f"{path}/approvals/{following['id']}/approve",
            json={"selected_ids": ["source-6"]},
        ).status_code
        == 200
    )
    final = task_view(client, path, "completed")
    assert all(not o["selected"] for o in final["resolved_actions"][0]["save_options"])
    assert len(schedule(client, workspace)["candidates"]) == 1
    assert not schedule(client, workspace)["appointments"]


def test_model_suggestions_are_not_consent_or_viewing_requests(client, monkeypatch):
    from test_streaming_parallel_cancel import live_reply, model_gateway

    workspace, path, _ = search(client, monkeypatch)
    calls = [
        ("save_external_candidate", {"listing_refs": ["第三套", "第二套", "第一套"]}),
        ("save_external_candidate", {"listing_ref": "第三套"}),
    ]
    model_gateway(
        monkeypatch,
        "openai",
        calls,
        lambda _: live_reply("openai", text="", calls=calls),
    )
    stream(client, path, "只保存第一套，第二套和第三套我再考虑。", number=2)
    card = task_view(client, path, "waiting_approval")["pending_action"]
    assert [(o["title"], o["selected"]) for o in card["save_options"]] == [
        ("西兴 1", True),
        ("西兴 2", False),
        ("西兴 3", False),
    ]
    response = client.post(
        f"{path}/approvals/{card['id']}/approve", json={"selected_ids": ["source-1"]}
    )
    receipt = response.json()
    assert receipt["result"]["created_listing_ids"] == receipt["result"]["listing_ids"]
    assert receipt["result"]["existing_listing_ids"] == []
    assert receipt["result"]["unselected_ids"] == ["source-2", "source-3"]
    final = task_view(client, path, "completed")
    assert len(final["resolved_actions"]) == 1
    assert len(schedule(client, workspace)["candidates"]) == 1


def test_missing_snapshot_rechecks_remaining_selection_before_new_approval(
    client, monkeypatch
):
    workspace, path, offers = search(client, monkeypatch, 4, incomplete=("2",))
    seen = []

    def resolve(selection):
        seen.append(selection.reference)
        if selection.reference == "2":
            raise listing_sources.ListingSourceError(
                "source_offer_missing", "实时核验未命中", 404
            )
        return offers[selection.reference]

    monkeypatch.setattr(listing_sources, "resolve_external", resolve)
    stream(client, path, "保存这四套并安排下周六看房。", number=2)
    card = task_view(client, path, "waiting_approval")["pending_action"]
    url = f"{path}/approvals/{card['id']}/approve"
    body = {"selected_ids": ["source-1", "source-2", "source-3"]}
    failed = client.post(url, json=body).json()
    assert failed["status"] == "failed"
    assert (
        "西兴 2" in failed["result"]["message"]
        and "本批全部未保存" in failed["result"]["message"]
    )
    assert client.post(url, json=body).json() == failed
    view = task_view(client, path, "waiting_approval", after_action=card["id"])
    assert seen.count("1") == 2 and "3" in seen and "4" not in seen
    assert not schedule(client, workspace)["candidates"]
    fresh = view["pending_action"]
    assert [o["title"] for o in fresh["save_options"] if o["selected"]] == [
        "西兴 1",
        "西兴 3",
    ]
    assert "本批全部未保存" in view["turns"][-1]["reply"]
    assert client.post(f"{path}/approvals/{fresh['id']}/approve").status_code == 200
    for i in (1, 3):
        fresh = task_view(client, path, "waiting_approval", after_action=fresh["id"])[
            "pending_action"
        ]
        assert fresh["preview"]["房源"] == f"西兴 {i}"
        assert client.post(f"{path}/approvals/{fresh['id']}/reject").status_code == 200
    final = task_view(client, path, "completed")
    assert "西兴 4，未勾选" in final["turns"][-1]["reply"]
    assert len(schedule(client, workspace)["candidates"]) == 2


def test_no_explicit_choice_requires_selection_or_rejection(client, monkeypatch):
    from test_streaming_parallel_cancel import live_reply, model_gateway

    workspace, path, _ = search(client, monkeypatch, 6)
    calls = [
        (
            "save_external_candidate",
            {"listing_refs": [f"source-{i}" for i in range(6, 0, -1)]},
        )
    ]
    model_gateway(
        monkeypatch,
        "openai",
        calls,
        lambda _: live_reply("openai", text="", calls=calls),
    )
    stream(client, path, "这些房源我再考虑一下。", number=2)
    card = task_view(client, path, "waiting_approval")["pending_action"]
    assert [o["title"] for o in card["save_options"]] == [
        f"西兴 {i}" for i in range(1, 7)
    ]
    assert not any(o["selected"] for o in card["save_options"])
    url = f"{path}/approvals/{card['id']}"
    assert client.post(url + "/approve").status_code == 422
    assert client.post(url + "/reject").status_code == 200
    assert task_view(client, path, "completed")["pending_action"] is None
    assert not schedule(client, workspace)["candidates"]


def test_single_snapshot_disclosed_in_persisted_receipt(client, monkeypatch):
    workspace, path, _ = search(client, monkeypatch, 1)

    def missing(selection):
        raise listing_sources.ListingSourceError(
            "source_offer_missing", "实时核验未命中", 404
        )

    monkeypatch.setattr(listing_sources, "resolve_external", missing)
    stream(client, path, "保存第一套。", number=2)
    card = task_view(client, path, "waiting_approval")["pending_action"]
    assert len(card["save_options"]) == 1 and card["save_options"][0]["selected"]
    receipt = client.post(f"{path}/approvals/{card['id']}/approve").json()
    assert (
        receipt["result"]["snapshot_fallback_ids"] == receipt["result"]["listing_ids"]
    )
    final = task_view(client, path, "completed")
    assert final["resolved_actions"] == [receipt]
    assert "实时核验未命中" in receipt["result"]["listing"]["source_note"]
    assert len(schedule(client, workspace)["candidates"]) == 1


def test_no_eligible_selected_entries_finishes_without_empty_card(client, monkeypatch):
    workspace, path, _ = search(client, monkeypatch, incomplete=("1", "2"))

    def missing(selection):
        assert selection.reference != "3"
        raise listing_sources.ListingSourceError(
            "source_offer_missing", "实时核验未命中", 404
        )

    monkeypatch.setattr(listing_sources, "resolve_external", missing)
    stream(client, path, "保存这三套并安排周六看房。", number=2)
    card = task_view(client, path, "waiting_approval")["pending_action"]
    receipt = client.post(
        f"{path}/approvals/{card['id']}/approve",
        json={"selected_ids": ["source-1", "source-2"]},
    ).json()
    assert receipt["result"]["retry_ids"] == []
    final = task_view(client, path, "completed")
    assert final["pending_action"] is None
    reply = final["turns"][-1]["reply"]
    assert all(
        word in reply
        for word in ("《西兴 1》未完成", "《西兴 2》未完成", "西兴 3，未勾选")
    )
    assert reply.count("本批全部未保存") == 1
    assert not schedule(client, workspace)["candidates"]


@pytest.mark.parametrize("committed", [False, True])
def test_lost_commit_response_verifies_exact_selection(client, monkeypatch, committed):
    from sqlite3 import OperationalError

    from app import db

    workspace, path, _ = search(client, monkeypatch)
    stream(client, path, "保存这三套。", number=2)
    card = task_view(client, path, "waiting_approval")["pending_action"]
    original = db.SqliteConnection.commit
    lost = False

    def disconnect(connection):
        nonlocal lost
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT status FROM agent_pending_actions WHERE id = %s", (card["id"],)
            )
            approved = cursor.fetchone()["status"] == "approved"
        if approved and not lost:
            lost = True
            if committed:
                original(connection)
            raise OperationalError("offline fixture: connection lost")
        original(connection)

    monkeypatch.setattr(db.SqliteConnection, "commit", disconnect)
    url = f"{path}/approvals/{card['id']}/approve"
    body = {"selected_ids": ["source-1", "source-3"]}
    receipt = client.post(url, json=body).json()
    assert lost and receipt["result"]["selected_ids"] == body["selected_ids"]
    assert client.post(url, json=body).json() == receipt
    if committed:
        assert receipt["status"] == "approved"
        assert len(schedule(client, workspace)["candidates"]) == 2
    else:
        assert receipt["result"]["code"] == "approval_not_applied"
        fresh = task_view(client, path, "waiting_approval", after_action=card["id"])[
            "pending_action"
        ]
        assert [o["id"] for o in fresh["save_options"]] == body["selected_ids"]
        assert not schedule(client, workspace)["candidates"]
        assert client.post(f"{path}/approvals/{fresh['id']}/reject").status_code == 200
    assert task_view(client, path, "completed")["pending_action"] is None


def test_six_explicit_saves_in_one_card_and_no_viewing(client, monkeypatch):
    workspace, path, _ = search(client, monkeypatch, 6)
    stream(client, path, "保存前六套。", number=2)
    card = task_view(client, path, "waiting_approval")["pending_action"]
    ids = [f"source-{i}" for i in range(1, 7)]
    assert [o["id"] for o in card["save_options"] if o["selected"]] == ids
    url = f"{path}/approvals/{card['id']}/approve"
    assert client.post(url, json={"selected_ids": ids + ["extra"]}).status_code == 422
    receipt = client.post(url, json={"selected_ids": ids}).json()
    assert receipt["result"]["saved_count"] == 6
    final = task_view(client, path, "completed")
    assert final["resolved_actions"] == [receipt]
    assert len(schedule(client, workspace)["candidates"]) == 6
    assert not schedule(client, workspace)["appointments"]


@pytest.mark.parametrize("mode", ["demo", "model"])
def test_revise_save_selection_keeps_independent_memory(client, monkeypatch, mode):
    from test_streaming_parallel_cancel import live_reply, model_gateway

    workspace, path, _ = search(client, monkeypatch)
    if mode == "model":
        calls = iter(
            [
                [
                    (
                        "save_external_candidate",
                        {"listing_refs": ["source-1", "source-2"]},
                    ),
                    ("record_workspace_memory", {"content": "优先安静"}),
                ],
                [("save_external_candidate", {"listing_ref": "source-1"})],
            ]
        )
        model_gateway(
            monkeypatch, "openai", [], lambda _: live_reply("openai", calls=next(calls))
        )
    stream(client, path, "保存第一套和第二套；记住这条记忆：优先安静。", number=2)
    first = task_view(client, path, "waiting_approval")
    old = first["pending_action"]["id"]
    assert client.post(
        f"{path}/tasks/{first['task']['id']}/revise",
        json={"text": "只保存西兴 1", "pending_action_id": old},
    ).is_success
    revised = task_view(client, path, "waiting_approval", after_action=old)
    assert revised["task"]["id"] == first["task"]["id"]
    action = revised["pending_action"]
    assert [(o["title"], o["selected"]) for o in action["save_options"]] == [
        ("西兴 1", True)
    ]
    assert client.post(f"{path}/approvals/{old}/approve").status_code == 409
    assert schedule(client, workspace)["candidates"] == []
    assert client.post(
        f"{path}/approvals/{action['id']}/approve", json={"selected_ids": ["source-1"]}
    ).is_success
    memory = task_view(client, path, "waiting_approval", after_action=action["id"])[
        "pending_action"
    ]
    assert memory["tool"] == "record_workspace_memory"
    assert client.post(f"{path}/approvals/{memory['id']}/reject").is_success
    task_view(client, path, "completed")
    assert [i["title"] for i in schedule(client, workspace)["candidates"]] == ["西兴 1"]
