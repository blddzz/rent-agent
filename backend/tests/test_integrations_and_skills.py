import json
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import httpx
import pytest
from fastapi.testclient import TestClient
from test_agent_phase2 import fake_model

from app.agent.context import prepare_messages
from app.agent.models import ActiveSkill, Context, Facts
from app.agent.policy import TOOLS, NativeReply
from app.agent.store import load_for_turn
from app.db import connect
from app.integrations import maps
from app.main import app

PROBE_URL = "/api/system/mcp/amap/test"
AMAP_KEY = "test-amap-private-key"
VIEWING_SKILL_ID = "viewing_route"
VIEWING_SKILL_NAME = "看房路线与约看话术"
PRESET_IDS = [
    "contract_audit",
    "first_rent_checklist",
    "commute_first",
    VIEWING_SKILL_ID,
]
CUSTOM = {"name": "晚间看房", "instructions": "重点核对楼道照明和夜间噪声。"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RENT_DB_BACKEND", "sqlite")
    monkeypatch.setenv("RENT_DB_SQLITE_PATH", str(tmp_path / "skills.sqlite"))
    monkeypatch.setenv("RENT_DB_AUTO_INIT", "true")
    with TestClient(app) as client:
        yield client


def checked_json(response, status=200):
    assert response.status_code == status, response.text
    assert response.headers["cache-control"] == "no-store"
    return response.json()


def create_workspace(client, name="测试工作区", **profile):
    return checked_json(
        client.post("/api/workspaces", json={"name": name, **profile}), 201
    )["id"]


@pytest.mark.parametrize(
    ("provider", "key", "configured"),
    [("demo", AMAP_KEY, False), ("amap", "", False), ("amap", AMAP_KEY, True)],
)
def test_integration_inventory(client, monkeypatch, provider, key, configured):
    monkeypatch.setenv("RENT_MAP_PROVIDER", provider)
    monkeypatch.setenv("RENT_MAP_AMAP_KEY", key)

    def unexpected_network(*args, **kwargs):
        pytest.fail("Listing integrations must not open an MCP connection")

    monkeypatch.setattr(maps, "streamable_http_client", unexpected_network)
    response = client.get("/api/system/integrations")
    inventory = checked_json(response)
    assert AMAP_KEY not in response.text
    assert set(inventory) == {
        "builtin_tools",
        "mcp_servers",
        "rag_engine",
        "agent_config",
    }
    tools = {tool["name"]: tool for tool in inventory["builtin_tools"]}
    assert tools.keys() == TOOLS.keys()
    assert set(tools["search_listings"]) == {
        "name",
        "label",
        "category",
        "description",
        "read_only",
    }
    assert tools["search_listings"]["label"] == "筛选候选房源或查平台"
    assert {name for name, tool in tools.items() if tool["read_only"]} == {
        "search_listings",
        "compare_listings",
        "list_viewings",
        "rental_knowledge",
    }
    assert all(tool["label"] and tool["description"] for tool in tools.values())
    assert {tool["category"] for tool in tools.values()} == {
        "search",
        "comparison",
        "viewing",
        "knowledge",
        "workspace",
    }
    assert tools["manage_viewing"]["category"] == "viewing"
    assert tools["list_viewings"]["category"] == "viewing"
    assert tools["list_viewings"]["label"] == "查看工作区看房安排"
    assert tools["compare_listings"]["category"] == "comparison"
    assert tools["record_workspace_memory"]["label"] == "记录决策记忆"
    assert tools["record_workspace_memory"]["category"] == "workspace"
    assert inventory["mcp_servers"] == [
        {
            "id": "amap",
            "name": "高德地图 MCP",
            "transport": "streamable_http",
            "endpoint": "https://mcp.amap.com/mcp",
            "mode": provider,
            "configured": configured,
            "tools": ["maps_geo", "maps_direction_transit_integrated"],
            "description": "用于房源地址地理编码与公共交通单程通勤时长估算。",
        }
    ]


@pytest.mark.parametrize(
    ("provider", "key", "status", "message"),
    [
        (
            "demo",
            AMAP_KEY,
            "demo_fallback",
            "当前为本地演示通勤估算模式。如需启用高德地图 MCP，请在 backend/.env 设置 RENT_MAP_PROVIDER=amap 并填写 RENT_MAP_AMAP_KEY。",
        ),
        (
            "amap",
            None,
            "unconfigured",
            "已选择高德模式，但尚未配置 RENT_MAP_AMAP_KEY。",
        ),
        ("amap", "", "unconfigured", "已选择高德模式，但尚未配置 RENT_MAP_AMAP_KEY。"),
    ],
)
def test_amap_probe_without_network(
    client, monkeypatch, provider, key, status, message
):
    monkeypatch.setenv("RENT_MAP_PROVIDER", provider)
    if key is None:
        monkeypatch.delenv("RENT_MAP_AMAP_KEY", raising=False)
    else:
        monkeypatch.setenv("RENT_MAP_AMAP_KEY", key)

    def unexpected_network(*args, **kwargs):
        pytest.fail("Demo or unconfigured mode must not open an MCP connection")

    monkeypatch.setattr(maps, "streamable_http_client", unexpected_network)
    response = client.post(PROBE_URL)
    assert checked_json(response) == {
        "server_id": "amap",
        "status": status,
        "mode": provider,
        "latency_ms": 0,
        "discovered_tools": [],
        "message": message,
    }
    assert AMAP_KEY not in response.text


@pytest.mark.parametrize("fail", [False, True])
def test_amap_probe_streamable_http(client, monkeypatch, caplog, fail):
    monkeypatch.setenv("RENT_MAP_PROVIDER", "amap")
    monkeypatch.setenv("RENT_MAP_AMAP_KEY", AMAP_KEY)
    names = [f"maps_tool_{index:02}" for index in reversed(range(23))]
    methods = []

    def server(request):
        assert request.url.params["key"] == AMAP_KEY
        assert request.url.path == "/mcp"
        if request.method != "POST":
            return httpx.Response(405)
        rpc = json.loads(request.content)
        method = rpc["method"]
        methods.append(method)
        if fail:
            raise httpx.ConnectError(str(request.url), request=request)
        if method == "initialize":
            result = {
                "protocolVersion": rpc["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mock-amap", "version": "1"},
            }
        elif method == "notifications/initialized":
            return httpx.Response(202)
        else:
            assert method == "tools/list"
            result = {
                "tools": [
                    {"name": name, "inputSchema": {"type": "object"}}
                    for name in [*names, AMAP_KEY]
                ]
            }
        return httpx.Response(
            200, json={"jsonrpc": "2.0", "id": rpc["id"], "result": result}
        )

    transport = httpx.MockTransport(server)

    async def send_to_mock(_transport, request):
        assert request.extensions["timeout"] == dict.fromkeys(
            ("connect", "read", "write", "pool"), 6
        )
        return await transport.handle_async_request(request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send_to_mock)
    caplog.set_level(logging.DEBUG)
    response = client.post(PROBE_URL)
    probe = checked_json(response)
    assert set(probe) == {
        "server_id",
        "status",
        "mode",
        "latency_ms",
        "discovered_tools",
        "message",
    }
    assert probe["server_id"] == probe["mode"] == "amap"
    assert type(probe["latency_ms"]) is int and probe["latency_ms"] >= 0
    assert AMAP_KEY not in (response.text + caplog.text)
    if fail:
        assert methods == ["initialize"]
        assert probe["status"] == "error"
        assert probe["discovered_tools"] == []
        assert (
            probe["message"]
            == "高德地图 MCP 探测失败，请检查网络或高德 Web 服务 Key 配置。"
        )
    else:
        assert methods[0] == "initialize" and methods.count("tools/list") == 1
        assert probe["status"] == "ok"
        assert probe["discovered_tools"] == sorted(names)[:20]
        assert "23 个工具" in probe["message"]


def test_workspace_skill_crud_and_workspace_deletion(client):
    first = create_workspace(client, "甲")
    second = create_workspace(client, "乙")
    workspace_url = f"/api/workspaces/{first}"
    url = f"{workspace_url}/skills"
    initial = checked_json(client.get(url))
    assert [item["id"] for item in initial] == PRESET_IDS
    assert [item["category"] for item in initial] == [
        "contract",
        "screening",
        "commute",
        "viewing",
    ]
    assert [item["enabled"] for item in initial] == [True, True, False, True]
    assert initial[3]["name"] == VIEWING_SKILL_NAME
    assert all(item["workspace_id"] == first and item["is_builtin"] for item in initial)
    assert all(item["updated_at"].endswith("Z") for item in initial)
    with connect() as connection, connection.cursor() as cursor:
        cursor.execute("SELECT COUNT(*) AS total FROM workspace_skills")
        assert cursor.fetchone()["total"] == 0

    contract_url = f"{url}/contract_audit"
    edited = checked_json(
        client.patch(contract_url, json={"enabled": False, "name": "合同风险核对"})
    )
    assert edited["enabled"] is False and edited["name"] == "合同风险核对"
    assert edited["summary"] == initial[0]["summary"]
    assert checked_json(client.get(url))[0] == edited
    other = checked_json(client.get(f"/api/workspaces/{second}/skills"))[0]
    assert other["enabled"] is True and other["name"] == initial[0]["name"]
    assert checked_json(client.delete(contract_url), 409) == {
        "code": "builtin_skill_protected",
        "message": "内置技能模板不可删除，可通过开关停用。",
    }

    created = checked_json(client.post(url, json=CUSTOM), 201)
    newer = checked_json(client.post(url, json=CUSTOM | {"name": "其他"}), 201)
    custom_url = f"{url}/{created['id']}"
    assert created["summary"] == "" and created["category"] == "custom"
    assert created["enabled"] is True and created["is_builtin"] is False
    assert [skill["id"] for skill in checked_json(client.get(url))] == [
        *PRESET_IDS,
        newer["id"],
        created["id"],
    ]
    updated = checked_json(
        client.patch(
            custom_url,
            json={"category": "screening", "summary": "夜间情况", "enabled": False},
        )
    )
    assert updated == created | {
        "category": "screening",
        "summary": "夜间情况",
        "enabled": False,
        "updated_at": updated["updated_at"],
    }
    assert checked_json(client.delete(custom_url)) == {
        "deleted": True,
        "id": created["id"],
    }
    assert (
        checked_json(client.delete(custom_url), 404)["detail"]["code"]
        == "skill_not_found"
    )
    assert (
        checked_json(client.patch(custom_url, json={"enabled": True}), 404)["detail"][
            "code"
        ]
        == "skill_not_found"
    )

    checked_json(client.delete(workspace_url))
    with connect() as connection, connection.cursor() as cursor:
        cursor.execute(
            "SELECT * FROM workspace_skills WHERE workspace_id = %s", (first,)
        )
        assert cursor.fetchall() == []
    for response in (
        client.get(url),
        client.post(url, json=CUSTOM),
        client.patch(contract_url, json={"enabled": False}),
        client.delete(contract_url),
    ):
        assert checked_json(response, 404)["detail"]["code"] == "workspace_not_found"


def test_skill_validation_and_concurrent_custom_limit(client):
    url = f"/api/workspaces/{create_workspace(client)}/skills"
    for invalid in (
        {"name": ""},
        {"name": "名" * 81},
        {"summary": "简" * 201},
        {"instructions": ""},
        {"instructions": "查" * 1501},
        {"category": "unknown"},
        {"enabled": None},
        {"is_builtin": True},
    ):
        checked_json(client.post(url, json=CUSTOM | invalid), 422)
    for invalid_patch in ({}, {"enabled": None}, {"instructions": None}):
        checked_json(client.patch(f"{url}/commute_first", json=invalid_patch), 422)

    def create_custom(_):
        return client.post(url, json=CUSTOM)

    with ThreadPoolExecutor(max_workers=4) as workers:
        responses = list(workers.map(create_custom, range(22)))
    assert sum(response.status_code == 201 for response in responses) == 20
    for response in responses:
        if response.status_code != 201:
            assert (
                checked_json(response, 409)["detail"]["code"] == "skill_limit_reached"
            )
    assert len(checked_json(client.get(url))) == len(PRESET_IDS) + 20


def test_restore_builtin_viewing_skill_without_changing_saved_skills(client):
    url = f"/api/workspaces/{create_workspace(client)}/skills"
    contract = checked_json(
        client.patch(f"{url}/contract_audit", json={"enabled": False})
    )
    commute = checked_json(client.patch(f"{url}/commute_first", json={"enabled": True}))
    custom = checked_json(
        client.post(url, json=CUSTOM | {"category": "viewing", "enabled": False}),
        201,
    )
    initial = {skill["id"]: skill for skill in checked_json(client.get(url))}
    default = initial[VIEWING_SKILL_ID]
    assert default["enabled"] is True
    assert "查候选房源" in default["instructions"]
    assert "manage_viewing 创建待审批操作" in default["instructions"]
    assert initial[contract["id"]] == contract
    assert initial[commute["id"]] == commute
    assert initial[custom["id"]] == custom

    skill_url = f"{url}/{VIEWING_SKILL_ID}"
    edited = checked_json(
        client.patch(skill_url, json={"enabled": False, "instructions": "带纸笔记录。"})
    )
    assert edited["enabled"] is False
    assert edited["instructions"] == "带纸笔记录。"
    reset = {"reset_to_default": True}
    checked_json(client.patch(skill_url, json=reset | {"enabled": False}), 422)
    checked_json(client.patch(f"{url}/{custom['id']}", json=reset), 409)
    checked_json(client.patch(f"{url}/missing", json=reset), 404)
    assert checked_json(client.patch(skill_url, json=reset)) == default
    assert checked_json(client.patch(skill_url, json=reset)) == default
    assert {skill["id"]: skill for skill in checked_json(client.get(url))} == initial


def prompt_state(messages):
    return json.loads(messages[-2]["content"].removeprefix("结构化事实："))


def test_enabled_skills_appear_in_turn_context(client):
    workspace_id = create_workspace(client, destination_address="杭州东站")
    workspace_url = f"/api/workspaces/{workspace_id}"
    url = f"{workspace_url}/skills"
    checked_json(client.patch(f"{url}/contract_audit", json={"enabled": False}))
    commute = checked_json(client.patch(f"{url}/commute_first", json={"enabled": True}))
    checked_json(client.post(url, json=CUSTOM), 201)
    session_id = checked_json(client.post(f"{workspace_url}/sessions"), 201)["id"]

    with load_for_turn(session_id, None, workspace_id=workspace_id) as (_, context, _):
        messages, metrics = prepare_messages(context, "找房", TOOLS, 30_000, 650)
    state = prompt_state(messages)
    assert state["workspace"] == {
        "id": workspace_id,
        "destination_address": "杭州东站",
        "preferences_text": "",
        "saved_listing_count": 0,
        "saved_listing_titles": [],
    }
    assert [skill["name"] for skill in state["skills"]] == [
        "首租避坑核查",
        "通勤优先决策",
        VIEWING_SKILL_NAME,
        CUSTOM["name"],
    ]
    assert state["skills"][1]["instructions"] == commute["instructions"]
    assert state["skills"][3]["instructions"] == CUSTOM["instructions"]
    assert metrics.sql_queries == 3


def test_viewing_skill_toggle_changes_next_model_request(client, monkeypatch):
    workspace_url = f"/api/workspaces/{create_workspace(client)}"
    skills_url = f"{workspace_url}/skills"
    skill_url = f"{skills_url}/{VIEWING_SKILL_ID}"
    default = next(
        skill
        for skill in checked_json(client.get(skills_url))
        if skill["id"] == VIEWING_SKILL_ID
    )
    session = checked_json(client.post(f"{workspace_url}/sessions"), 201)
    turns_url = f"{workspace_url}/sessions/{session['id']}/turns/stream"
    answer = NativeReply("可以先按片区分批看房。")
    calls = fake_model(monkeypatch, answer, answer, answer)

    def send_turn(request_id):
        response = client.post(
            turns_url,
            json={"request_id": request_id, "text": "帮我分批安排看房，写段约看话术。"},
        )
        assert response.status_code == 200
        assert "event: completed" in response.text
        messages, _, _ = calls[-1]
        return {
            skill["name"]: skill["instructions"]
            for skill in prompt_state(messages)["skills"]
        }

    enabled = send_turn("a" * 32)
    assert enabled[VIEWING_SKILL_NAME] == default["instructions"]
    assert "list_viewings" in enabled[VIEWING_SKILL_NAME]

    checked_json(client.patch(skill_url, json={"enabled": False}))
    assert send_turn("b" * 32) == {
        name: instructions
        for name, instructions in enabled.items()
        if name != VIEWING_SKILL_NAME
    }

    checked_json(client.patch(skill_url, json={"enabled": True}))
    assert send_turn("c" * 32) == enabled


def test_optional_skills_shrink_to_fit_prompt_budget():
    context = Context(
        facts=Facts(),
        pending=None,
        history=[],
        summary="",
        summarized_through=0,
        now=datetime(2026, 12, 3, tzinfo=UTC),
    )
    messages, baseline = prepare_messages(context, "找房", {}, 30_000, 650)
    assert "skills" not in prompt_state(messages)
    context.active_skills = [
        ActiveSkill(id="long", name="详细技能", instructions="核查押金。" * 300)
    ]
    limit = baseline.estimated_input_tokens + 650 + 1000
    shortened, metrics = prepare_messages(context, "找房", {}, limit, 650)
    assert prompt_state(shortened)["skills"][0]["instructions"].endswith("…")
    assert metrics.estimated_input_tokens + 650 <= limit
    tight, _ = prepare_messages(
        context, "找房", {}, baseline.estimated_input_tokens + 650, 650
    )
    assert tight == messages
    assert len(context.active_skills[0].instructions) == 1500
