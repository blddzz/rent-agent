import asyncio
from collections.abc import AsyncIterator
from threading import Barrier, Event

import httpx
import pytest
from fastapi.testclient import TestClient
from test_agent_viewing_tasks import task_fixture, task_view
from test_agent_viewings import client as client
from test_agent_viewings import schedule, use_demo_mode
from test_sqlite_backend import database_file as database_file
from test_streaming_parallel_cancel import (
    MEDIA_TYPE,
    live_reply,
    model_gateway,
    streamed_reply,
)
from test_workspaces import create_workspace, stream

from app.agent.tool_registry import ReadContext
from app.integrations import knowledge, listing_sources
from app.integrations.listing_sources import ExternalSearchResult
from app.main import app
from evals.dialogue_fixtures import FixtureSources, _offer


def test_steering_receipt_preserves_complete_stream_and_same_task(client, monkeypatch):
    _, path, _, _ = task_fixture(client)
    release = Event()
    original = "这是第一条完整回复。"
    adjusted = "我会优先考虑采光。"

    class GatedReply(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            chunks = list(streamed_reply("openai", text=original))
            for chunk in chunks[:-2]:
                yield chunk
            assert await asyncio.to_thread(release.wait, 5)
            for chunk in chunks[-2:]:
                yield chunk

    def gateway(request):
        if "采光优先" in request.content.decode():
            return live_reply("openai", text=adjusted)
        return httpx.Response(200, stream=GatedReply(), headers=MEDIA_TYPE)

    model_gateway(monkeypatch, "openai", [], gateway)
    observed = {}

    async def observe_asgi(scope, receive, send_message):
        async def observe(message):
            await send_message(message)
            if (
                not message.get("body", b"").startswith(b"event: delta")
                or release.is_set()
            ):
                return
            try:
                session = await asyncio.to_thread(lambda: client.get(path).json())
                task_id = session["task"]["id"]
                data = {"request_id": "a" * 32, "text": "  采光优先。 "}
                response = await asyncio.to_thread(
                    client.post, f"{path}/tasks/{task_id}/steer", json=data
                )
                assert response.status_code == 200, response.text
                observed.update(response.json())
                retry = await asyncio.to_thread(
                    client.post, f"{path}/tasks/{task_id}/steer", json=data
                )
                assert retry.json() == observed
            finally:
                release.set()

        await app(scope, receive, observe)

    events = stream(TestClient(observe_asgi), path, "请给我一些租房建议。")
    assert observed["input"]["status"] == "pending"
    assert observed["input"]["text"] == "  采光优先。 "
    assert observed["task_status"] == "running"
    final = task_view(client, path, "completed")
    assert [turn["reply"] for turn in final["turns"]] == [original, adjusted]
    assert all(turn["task_id"] == final["task"]["id"] for turn in final["turns"])
    [steering] = final["task"]["inputs"]
    assert steering["status"] == "processed"
    assert steering["after_turn_id"] == final["turns"][0]["id"]
    assert events[-1] == ("completed", final["turns"][-1])


def test_demo_answer_continues_the_original_viewing_request_without_approving(
    client, monkeypatch
):
    use_demo_mode(monkeypatch)
    workspace, path, titles, _ = task_fixture(client)
    event, question = stream(client, path, f"帮我安排{titles[0]}看房。")[-1]
    assert event == "completed"
    waiting = task_view(client, path, "waiting_input")
    assert "开始和结束时间" in waiting["task"]["question"]
    assert waiting["pending_action"] is None
    task_id = waiting["task"]["id"]
    answer = {"request_id": "b" * 32, "text": "2035-06-05 14:00 到 14:30"}
    response = client.post(f"{path}/tasks/{task_id}/answer", json=answer)
    assert response.status_code == 200, response.text
    assert response.json()["input"]["after_turn_id"] == question["id"]
    resumed = task_view(client, path, "waiting_approval")
    card = resumed["pending_action"]
    assert card["preview"]["房源"] == titles[0]
    assert "14:00" in str(card["preview"])
    assert resumed["task"]["id"] == task_id
    assert resumed["task"]["can_revise"] is True
    assert resumed["task"]["inputs"][0]["status"] == "processed"
    revision = client.post(
        f"{path}/tasks/{task_id}/revise",
        json={"pending_action_id": "f" * 32, "text": "改到周日下午。"},
    )
    assert revision.status_code == 409
    assert client.get(path).json()["pending_action"]["id"] == card["id"]
    assert schedule(client, workspace)["appointments"] == []
    assert (
        client.post(f"{path}/tasks/{task_id}/answer", json=answer).json()["input"]["id"]
        == answer["request_id"]
    )
    revision = client.post(
        f"{path}/tasks/{task_id}/revise",
        json={"pending_action_id": card["id"], "text": "改到2035-06-06下午。"},
    )
    assert revision.is_success
    renewed = task_view(client, path, "waiting_approval", after_action=card["id"])[
        "pending_action"
    ]
    assert "2035-06-06" in renewed["preview"]["新时段"]
    assert client.post(f"{path}/approvals/{card['id']}/approve").status_code == 409
    assert schedule(client, workspace)["appointments"] == []
    assert client.post(f"{path}/approvals/{renewed['id']}/approve").status_code == 200
    task_view(client, path, "completed")
    assert len(schedule(client, workspace)["appointments"]) == 1


def test_late_steering_stays_with_the_reviewed_approval_and_is_replayed(
    client, monkeypatch
):
    use_demo_mode(monkeypatch)
    workspace, path, titles, _ = task_fixture(client)
    _, proposal = stream(
        client, path, f"安排 {titles[0]} 看房，2035-06-05 14:00 到 14:30"
    )[-1]
    waiting = task_view(client, path, "waiting_approval")
    task_id = proposal["task_id"]
    action_id = waiting["pending_action"]["id"]
    target = f"{path}/tasks/{task_id}/steer"
    late_text = " 迟到的修改原文。 "
    first = client.post(target, json={"request_id": "d" * 32, "text": late_text})
    assert first.status_code == 200, first.text
    assert first.json()["task_status"] == "waiting_approval"
    assert first.json()["input"]["status"] == "unapplied"
    assert first.json()["input"]["after_turn_id"] == proposal["id"]
    assert (
        client.post(
            target, json={"request_id": "d" * 32, "text": "改为另一条。"}
        ).status_code
        == 409
    )
    assert client.get(path).json()["pending_action"]["id"] == action_id
    assert client.post(f"{path}/approvals/{action_id}/reject").status_code == 200
    stream(client, path, "请查询看房日程。", number=2)
    replayed = client.get(path).json()
    assert replayed["task"]["id"] != task_id
    assert replayed["task_inputs"] == [first.json()["input"]]
    assert replayed["pending_action"] is None
    assert schedule(client, workspace)["appointments"] == []


@pytest.mark.parametrize(
    ("district_input", "last_budget_input", "expected_budget", "expected_titles"),
    [
        ("只看滨江区", "月租上限还是 4000 元", 4000, {"滨江小屋"}),
        ("只看滨江", "上限改回 4000", 4000, {"滨江小屋"}),
        ("只看滨江区的房源", "上限改回 4000", 4000, {"滨江小屋"}),
        ("只看滨江", "按原来的预算", 5000, {"滨江小屋", "滨江大屋"}),
    ],
)
def test_parallel_batch_uses_latest_steering_before_proposing_any_write(
    client,
    monkeypatch,
    district_input,
    last_budget_input,
    expected_budget,
    expected_titles,
):
    from test_agent_viewings import session_path, slot

    workspace = create_workspace(
        client, city="杭州", max_monthly_rent_cny=5000, lease_months=6
    )["id"]
    path = session_path(client, workspace)
    for district, rent, title in [
        ("滨江区", 3900, "滨江小屋"),
        ("滨江区", 4300, "滨江大屋"),
        ("西湖区", 3800, "西湖小屋"),
    ]:
        assert (
            client.post(
                "/api/listings",
                params={"workspace_id": workspace},
                json={
                    "title": title,
                    "city": "杭州",
                    "district": district,
                    "monthly_rent_cny": rent,
                    "min_lease_months": 3,
                },
            ).status_code
            == 201
        )
    both_running = Barrier(2, timeout=5)
    release = Event()
    texts = ["上限 4500", district_input, last_budget_input]
    search = ("search_listings", {"scope": "workspace"})

    def platform(self, query, **kwargs):
        both_running.wait()
        assert release.wait(5)
        return ExternalSearchResult(
            matches=[], pending_confirmation=[], source_statuses=[]
        )

    def retrieve(*args, **kwargs):
        both_running.wait()
        assert release.wait(5)
        return []

    monkeypatch.setattr(ReadContext, "search_external", platform)
    monkeypatch.setattr(knowledge, "retrieve_dual", retrieve)
    monkeypatch.setattr(
        knowledge,
        "generate",
        lambda *_: knowledge.Answer(
            answer="先核对合同。", citations=[], insufficient=True
        ),
    )

    def gateway(request):
        prompt = request.content.decode()
        if all(text in prompt for text in texts):
            if "effective_criteria" in prompt:
                return live_reply("openai", text="已按最新条件找到滨江小屋。")
            # Exercise backend hard checks even when the model passes an old budget.
            return live_reply(
                "openai",
                calls=[
                    (
                        "search_listings",
                        {"scope": "workspace", "max_monthly_rent_cny": 4500},
                    )
                ],
            )
        if "先核对合同" in prompt:
            return live_reply(
                "openai",
                calls=[
                    (
                        "manage_viewing",
                        {
                            "operation": "create",
                            "listing_ref": "西湖小屋",
                            "slot": slot("09:00", "09:30"),
                        },
                    )
                ],
            )
        return live_reply(
            "openai",
            text="已开始查找。",
            calls=[
                ("search_listings", {"scope": "platform"}),
                ("rental_knowledge", {"question": "租房合同怎么核对？"}),
            ],
        )

    model_gateway(monkeypatch, "openai", [search], gateway)
    receipts = []

    async def observe_asgi(scope, receive, send_message):
        async def observe(message):
            await send_message(message)
            if b'"stage":"parallel_started"' not in message.get("body", b""):
                return
            try:
                session = await asyncio.to_thread(lambda: client.get(path).json())
                assert session["pending_action"] is None
                for sequence, text in enumerate(texts, 1):
                    response = await asyncio.to_thread(
                        client.post,
                        f"{path}/tasks/{session['task']['id']}/steer",
                        json={"request_id": f"{100 + sequence:032x}", "text": text},
                    )
                    assert response.status_code == 200, response.text
                    receipts.append(response.json()["input"])
            finally:
                release.set()

        await app(scope, receive, observe)

    events = stream(
        TestClient(observe_asgi), path, "帮我查杭州平台房源，再核对租房合同。"
    )
    assert [item["status"] for item in receipts] == ["pending"] * 3
    assert [item["sequence"] for item in receipts] == [1, 2, 3]
    completed = task_view(client, path, "completed")
    assert completed["pending_action"] is None
    assert completed["resolved_actions"] == []
    first, adjusted = completed["turns"]
    assert [step["tool"] for step in first["trace"]["steps"]] == [
        "search_listings",
        "rental_knowledge",
    ]
    assert "已开始查找。" not in first["reply"]
    assert [item["status"] for item in completed["task"]["inputs"]] == ["processed"] * 3
    assert {
        entry["title"] for entry in adjusted["trace"]["result"]["matches"]
    } == expected_titles
    assert (
        adjusted["trace"]["result"]["effective_criteria"]["max_monthly_rent_cny"]
        == expected_budget
    )
    assert completed["facts"]["max_monthly_rent_cny"] == 5000
    assert [data["stage"] for kind, data in events if kind == "progress"].count(
        "reply_completed"
    ) == 1


def test_parallel_steering_reuses_eligible_workspace_and_platform_results(
    client, monkeypatch
):
    from test_agent_viewings import session_path

    workspace = create_workspace(
        client, city="杭州", max_monthly_rent_cny=5000, lease_months=6
    )["id"]
    path = session_path(client, workspace)
    for title, district, rent, lease in [
        ("滨江小屋", "滨江区", 3900, 3),
        ("滨江大屋", "滨江区", 4300, 3),
        ("西湖小屋", "西湖区", 3800, 3),
        ("滨江长租屋", "滨江区", 3800, 12),
        ("滨江租期待补全", "滨江区", 3800, None),
    ]:
        assert (
            client.post(
                "/api/listings",
                params={"workspace_id": workspace},
                json={
                    "title": title,
                    "city": "杭州",
                    "district": district,
                    "monthly_rent_cny": rent,
                    "min_lease_months": lease,
                },
            ).status_code
            == 201
        )

    fixtures = FixtureSources("normal", workspace, local=False)
    fixtures.offers = {
        row.id: row
        for row in (
            _offer("good", "平台滨江小屋", 3950, district="滨江"),
            _offer("high", "平台滨江大屋", 4300, district="滨江"),
            _offer("west", "平台西湖小屋", 3800, district="西湖"),
        )
    }
    release = Event()

    def platform(_, query):
        assert release.wait(5)
        return fixtures.search(query)

    monkeypatch.setattr(listing_sources.ListingSourceOrchestrator, "search", platform)
    updates = ("这次月租上限 4500 元", "只看滨江区", "上限改回 4000")
    search_calls = [
        ("search_listings", {"scope": "workspace"}),
        ("search_listings", {"scope": "platform"}),
    ]

    def gateway(request):
        prompt = request.content.decode()
        if "本轮工具调用及结果" in prompt:
            return live_reply("openai", text="已处理本批结果。")
        if all(update in prompt for update in updates):
            return live_reply(
                "openai",
                calls=[
                    (
                        "compare_listings",
                        {"listing_refs": ["滨江小屋", "平台滨江小屋"]},
                    )
                ],
            )
        return live_reply("openai", calls=search_calls)

    model_gateway(monkeypatch, "openai", search_calls, gateway)

    async def observe_asgi(scope, receive, send_message):
        async def observe(message):
            await send_message(message)
            if b'"stage":"parallel_started"' not in message.get("body", b""):
                return
            try:
                session = await asyncio.to_thread(lambda: client.get(path).json())
                for sequence, update in enumerate(updates, 1):
                    response = await asyncio.to_thread(
                        client.post,
                        f"{path}/tasks/{session['task']['id']}/steer",
                        json={"request_id": f"{200 + sequence:032x}", "text": update},
                    )
                    assert response.status_code == 200, response.text
                    assert response.json()["input"]["status"] == "pending"
            finally:
                release.set()

        await app(scope, receive, observe)

    stream(
        TestClient(observe_asgi),
        path,
        "同时查杭州工作区和平台房源，再比较其中符合条件的房源。",
    )
    final = task_view(client, path, "completed")
    first, resumed = final["turns"]
    assert first["metrics"]["parallel_steps"] == 2
    assert [step["tool"] for step in resumed["trace"]["steps"]] == ["compare_listings"]
    assert resumed["trace"]["status"] == "ok", resumed["trace"]["result"]
    found = resumed["trace"]["result"]["items"]
    assert [
        (row["listing"]["title"], row["listing"]["monthly_rent_cny"]) for row in found
    ] == [
        ("滨江小屋", 3900),
        ("平台滨江小屋", 3950),
    ]
    assert found[0]["listing"]["source_kind"] == "manual"
    assert (
        found[1]["listing"]["external_source"]["url"] == "https://listings.invalid/good"
    )
    assert {entry["title"] for entry in final["facts"]["candidates"]} == {
        "滨江小屋",
        "平台滨江小屋",
    }
    assert final["pending_action"] is None
    assert final["facts"]["max_monthly_rent_cny"] == 5000


def test_stop_discards_pending_steering_and_preserves_late_text(client, monkeypatch):
    workspace, path, _, _ = task_fixture(client)
    release = Event()

    class PausedStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            chunks = list(streamed_reply("openai", text="先为你查找资料。"))
            yield chunks[0]
            await asyncio.to_thread(release.wait, 4)
            for chunk in chunks[1:]:
                yield chunk

    model_gateway(
        monkeypatch,
        "openai",
        [],
        lambda _: httpx.Response(200, stream=PausedStream(), headers=MEDIA_TYPE),
    )
    observed = {}

    async def observe_asgi(scope, receive, send_message):
        async def observe(message):
            await send_message(message)
            if (
                not message.get("body", b"").startswith(b"event: delta")
                or release.is_set()
            ):
                return
            try:
                task_id = (await asyncio.to_thread(lambda: client.get(path).json()))[
                    "task"
                ]["id"]
                target = f"{path}/tasks/{task_id}"
                first = await asyncio.to_thread(
                    client.post,
                    f"{target}/steer",
                    json={"request_id": "c" * 32, "text": "先去约看。"},
                )
                assert first.json()["input"]["status"] == "pending"
                stopped = await asyncio.to_thread(client.post, f"{target}/stop")
                assert stopped.status_code == 200, stopped.text
                assert stopped.json()["task"]["status"] == "stopped"
                late = await asyncio.to_thread(
                    client.post,
                    f"{target}/steer",
                    json={"request_id": "d" * 32, "text": " 迟到，留作编辑。 "},
                )
                observed.update(late.json())
            finally:
                release.set()

        await app(scope, receive, observe)

    events = stream(TestClient(observe_asgi), path, "帮我先看看注意事项。")
    assert events[-1][0] == "cancelled"
    final = task_view(client, path, "stopped")
    assert observed["input"]["text"] == " 迟到，留作编辑。 "
    assert observed["task_status"] == "stopped"
    assert [item["status"] for item in final["task"]["inputs"]] == [
        "unapplied",
        "unapplied",
    ]
    assert [turn["text"] for turn in final["turns"]] == ["帮我先看看注意事项。"]
    assert schedule(client, workspace)["appointments"] == []


def test_model_question_waits_for_answer_without_streaming_control_marker(
    client, monkeypatch
):
    _, path, _, _ = task_fixture(client)
    question = "你希望上午看房，还是下午看房？"
    continuation = "已记下下午看房。"

    def gateway(request):
        if "下午两点以后" in request.content.decode():
            return live_reply("openai", text=continuation)
        return live_reply("openai", text=question + "\n[等待补答]")

    model_gateway(monkeypatch, "openai", [], gateway)
    events = stream(client, path, "帮我看看周六的安排。")
    assert "".join(data["text"] for name, data in events if name == "delta") == question
    waiting = task_view(client, path, "waiting_input")
    assert waiting["task"]["question"] == question
    target = f"{path}/tasks/{waiting['task']['id']}"
    answer = client.post(
        f"{target}/answer", json={"request_id": "f" * 32, "text": "下午两点以后"}
    )
    assert answer.status_code == 200, answer.text
    final = task_view(client, path, "completed")
    assert [turn["reply"] for turn in final["turns"]] == [question, continuation]


def test_demo_parallel_search_accepts_steering_at_its_batch_boundary(
    client, monkeypatch
):
    from test_agent_viewings import session_path

    use_demo_mode(monkeypatch)
    workspace = create_workspace(
        client, city="杭州", max_monthly_rent_cny=5000, lease_months=6
    )["id"]
    path = session_path(client, workspace)
    release = Event()

    def platform(self, query, **kwargs):
        assert release.wait(5)
        return ExternalSearchResult(
            matches=[], pending_confirmation=[], source_statuses=[]
        )

    monkeypatch.setattr(ReadContext, "search_external", platform)

    async def observe_asgi(scope, receive, send_message):
        async def observe(message):
            await send_message(message)
            if release.is_set() or b'"stage":"parallel_started"' not in message.get(
                "body", b""
            ):
                return
            try:
                session = await asyncio.to_thread(lambda: client.get(path).json())
                updates = ["这次月租上限 4500 元", "只看滨江区", "月租上限还是 4000 元"]
                for sequence, update in enumerate(updates, 1):
                    response = await asyncio.to_thread(
                        client.post,
                        f"{path}/tasks/{session['task']['id']}/steer",
                        json={"request_id": f"{sequence:032x}", "text": update},
                    )
                    assert response.status_code == 200, response.text
                    assert response.json()["input"]["status"] == "pending"
            finally:
                release.set()

        await app(scope, receive, observe)

    try:
        events = stream(
            TestClient(observe_asgi), path, "工作区房源和平台房源两边都查，帮我找房。"
        )
    finally:
        release.set()
    assert events[-1][0] == "completed"
    view = task_view(client, path, "completed")
    assert [turn["metrics"]["parallel_steps"] for turn in view["turns"]] == [2, 2]
    searches = [
        (
            step["arguments"]["scope"],
            step["arguments"]["max_monthly_rent_cny"],
            step["arguments"].get("keyword"),
        )
        for turn in view["turns"]
        for step in turn["trace"]["steps"]
    ]
    assert searches == [
        ("workspace", 5000, None),
        ("platform", 5000, None),
        ("workspace", 4000, None),
        ("platform", 4000, "滨江区"),
    ]
    assert [item["status"] for item in view["task"]["inputs"]] == ["processed"] * 3
    assert view["facts"]["max_monthly_rent_cny"] == 5000
