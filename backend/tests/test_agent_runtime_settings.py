import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from threading import Event

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from test_sqlite_backend import database_file as database_file
from test_streaming_parallel_cancel import create_session, provider_reply, send

from app.agent.models import ContextMetrics, Trace
from app.agent.runtime_settings import effective_agent_settings
from app.agent.tool_registry import ReadContext
from app.db import connect
from app.init_db import initialize_database
from app.integrations import model
from app.integrations.vector_store import Evidence
from app.main import app

CONFIG = "/api/system/agent-config"
INTEGRATIONS = "/api/system/integrations"
LOW = {"context_tokens": 6500, "output_tokens": 1200}
MAX = {"context_tokens": 1_000_000, "output_tokens": 16_384}
MODEL_KEY = "fake-private-model-key"
MODEL_URL = "https://private-model.test/v1"
MODEL_ENV_FILE = "unused-provider-fixture.env"


@pytest.fixture
def env_file(database_file, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / ".env"
    path.write_text(
        f"RENT_AGENT_CONTEXT_TOKENS=42000\nRENT_AGENT_OUTPUT_TOKENS=1600\n"
        f"RENT_AGENT_MODEL_NAME=fixture\nRENT_AGENT_MODEL_KEY={MODEL_KEY}\n"
        f"RENT_AGENT_MODEL_URL={MODEL_URL}\nRENT_AGENT_MODEL_ENV_FILE={MODEL_ENV_FILE}\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def client(env_file):
    initialize_database(seed_demo=False)
    with TestClient(app) as test_client:
        yield test_client


def read_view(response):
    assert response.status_code == 200, response.text
    assert response.headers["Cache-Control"] == "no-store"
    for sensitive in (
        "model_key",
        "model_url",
        "model_env_file",
        MODEL_KEY,
        MODEL_URL,
        MODEL_ENV_FILE,
    ):
        assert sensitive not in response.text
    return response.json()


def override_row():
    with connect() as connection, connection.cursor() as cursor:
        cursor.execute("SELECT * FROM agent_runtime_settings")
        return cursor.fetchone()


def test_agent_config_defaults_persistence_and_reset(client, env_file):
    original_env = env_file.read_bytes()
    defaults = read_view(client.get(CONFIG))
    assert defaults == {
        "mode": "demo",
        "model_provider": "responses",
        "model_name": "fixture",
        "context_tokens": 42_000,
        "output_tokens": 1_600,
        "input_budget_tokens": 40_400,
        "default_context_tokens": 42_000,
        "default_output_tokens": 1_600,
        "source": "env",
        "updated_at": None,
        "compaction_high_watermark_percent": 85,
        "compaction_low_watermark_percent": 55,
        "compaction_min_recent_turns": 4,
        "compaction_trigger_tokens": 34_340,
        "compaction_target_tokens": 22_220,
        "min_context_tokens": 6_500,
        "max_context_tokens": 1_000_000,
        "min_output_tokens": 120,
        "max_output_tokens": 16_384,
        "min_input_budget_tokens": 5_300,
    }
    assert read_view(client.get(INTEGRATIONS))["agent_config"] == defaults
    assert override_row() is None

    assert read_view(client.put(CONFIG, json=LOW))["input_budget_tokens"] == 5300
    before = datetime.now(UTC)
    override = read_view(client.put(CONFIG, json=MAX))
    updated_at = datetime.fromisoformat(override["updated_at"])
    assert before <= updated_at <= datetime.now(UTC)
    assert override == defaults | MAX | {
        "source": "override",
        "updated_at": override["updated_at"],
        "input_budget_tokens": 983_616,
        "compaction_trigger_tokens": 836_073,
        "compaction_target_tokens": 540_988,
    }
    assert override_row() == {
        "id": "default",
        **MAX,
        "updated_at": updated_at.replace(tzinfo=None),
    }
    config = effective_agent_settings()
    assert config is not model.settings()
    assert config.model_key.get_secret_value() == MODEL_KEY
    assert config.model_url == MODEL_URL
    assert model.settings().context_tokens == defaults["context_tokens"]

    model.settings.cache_clear()
    with TestClient(app) as reconnected:
        assert read_view(reconnected.get(CONFIG)) == override
        assert read_view(reconnected.get(INTEGRATIONS))["agent_config"] == override
        for _ in range(2):
            assert read_view(reconnected.delete(CONFIG)) == defaults
    assert override_row() is None
    assert env_file.read_bytes() == original_env


@pytest.mark.parametrize(
    ("context_tokens", "output_tokens", "error"),
    [
        (6499, 1200, "上下文预算须为 6500 至 1000000"),
        (1_000_001, 1200, "上下文预算须为 6500 至 1000000"),
        (6500, 119, "回复输出预留须为 120 至 16384"),
        (42_000, 16_385, "回复输出预留须为 120 至 16384"),
        (6500, 1201, "输入预算（上下文预算减去回复输出预留）至少需要 5300"),
    ],
)
def test_budget_validation_shared_between_settings_and_api(
    client, context_tokens, output_tokens, error
):
    payload = {"context_tokens": context_tokens, "output_tokens": output_tokens}
    with pytest.raises(ValidationError, match=error):
        model.AgentSettings(_env_file=None, **payload)

    for existing in (None, MAX):
        if existing is not None:
            read_view(client.put(CONFIG, json=existing))
        view = read_view(client.get(CONFIG))
        saved = override_row()
        response = client.put(CONFIG, json=payload)
        assert response.status_code == 422
        assert response.headers["Cache-Control"] == "no-store"
        assert error in response.json()["detail"][0]["msg"]
        assert override_row() == saved
        assert read_view(client.get(CONFIG)) == view


@pytest.mark.parametrize(
    "payload",
    [
        LOW | {"model_key": MODEL_KEY, "model_url": MODEL_URL},
        LOW | {"context_tokens": MODEL_KEY},
        LOW | {"output_tokens": "1200"},
        LOW | {"output_tokens": True},
        {"context_tokens": 32_000},
    ],
)
def test_rejected_body_is_not_echoed_or_persisted(client, payload):
    response = client.put(CONFIG, json=payload)
    assert response.status_code == 422
    assert response.headers["Cache-Control"] == "no-store"
    for sensitive in ("model_key", "model_url", MODEL_KEY, MODEL_URL):
        assert sensitive not in response.text
    for item in response.json()["detail"]:
        assert "context_tokens" not in item["msg"]
        assert "output_tokens" not in item["msg"]
    assert override_row() is None


def test_missing_table_falls_back_to_env(env_file):
    with TestClient(app) as client:
        assert read_view(client.get(CONFIG))["source"] == "env"
        assert read_view(client.get(INTEGRATIONS))["agent_config"]["source"] == "env"
        for response in (client.put(CONFIG, json=LOW), client.delete(CONFIG)):
            assert response.status_code == 503
            assert response.headers["Cache-Control"] == "no-store"
        for response in (client.get("/api/system/missing"), client.post(CONFIG)):
            assert response.headers["Cache-Control"] == "no-store"
    assert effective_agent_settings().context_tokens == 42_000


def test_partial_override_falls_back_after_environment_changes(client, env_file):
    with connect() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO agent_runtime_settings (id, context_tokens, updated_at)
            VALUES ('default', 8000, UTC_TIMESTAMP(6))
            """
        )
        connection.commit()
    view = read_view(client.get(CONFIG))
    assert (view["source"], view["context_tokens"], view["output_tokens"]) == (
        "override",
        8000,
        1600,
    )

    env_file.write_text(
        env_file.read_text(encoding="utf-8").replace("TOKENS=1600", "TOKENS=3000"),
        encoding="utf-8",
    )
    model.settings.cache_clear()

    view = read_view(client.get(CONFIG))
    assert view["source"] == "env"
    assert view["updated_at"] is None
    assert (view["context_tokens"], view["output_tokens"]) == (42_000, 3000)
    assert read_view(client.get(INTEGRATIONS))["agent_config"] == view
    assert override_row()["context_tokens"] == 8000
    assert effective_agent_settings().context_tokens == 42_000


def test_out_of_range_legacy_override_falls_back(client):
    with connect() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO agent_runtime_settings (id, context_tokens, output_tokens, updated_at)
            VALUES ('default', 1000001, 1200, UTC_TIMESTAMP(6))
            """
        )
        connection.commit()
    assert read_view(client.get(CONFIG))["source"] == "env"
    _, session = create_session(client)
    events = send(client, session, "你好")
    assert events[-1][0] == "completed"
    assert events[-1][1]["metrics"]["output_reserved"] == 1600


def test_demo_turn_compaction_uses_updated_budget_above_128k(client):
    session = client.post("/api/agent/sessions").json()
    metrics = ContextMetrics(
        load_ms=0, sql_queries=0, estimated_input_tokens=0, output_reserved=1200
    ).model_dump_json()
    trace = Trace(tool="ask_user", arguments={}).model_dump_json()
    history_turns = 38
    with connect() as connection, connection.cursor() as cursor:
        for index in range(history_turns):
            cursor.execute(
                """
                INSERT INTO agent_turns (session_id, user_text, assistant_text, mode, metrics_json)
                VALUES (%s, %s, '已记录。', 'demo', %s)
                """,
                (session["id"], f"第 {index} 轮：" + "核对房源" * 470, metrics),
            )
            cursor.execute(
                "INSERT INTO agent_tool_runs (turn_id, tool_run_json) VALUES (%s, %s)",
                (cursor.lastrowid, trace),
            )
        connection.commit()

    route = f"/api/agent/sessions/{session['id']}/turns"
    auth = {"Authorization": f"Bearer {session['token']}"}
    high = read_view(
        client.put(CONFIG, json={"context_tokens": 320_000, "output_tokens": 8000})
    )
    response = client.post(route, json={"text": "你好"}, headers=auth)
    assert response.status_code == 201, response.text
    turn = response.json()
    assert turn["mode"] == "demo"
    assert (
        128_000
        < turn["metrics"]["estimated_input_tokens"]
        < high["compaction_trigger_tokens"]
    )
    assert turn["metrics"]["summarized_turns"] == 0
    assert turn["metrics"]["output_reserved"] == 8000

    lower = read_view(
        client.put(CONFIG, json={"context_tokens": 210_000, "output_tokens": 6000})
    )
    response = client.post(route, json={"text": "你能帮我什么？"}, headers=auth)
    assert response.status_code == 201, response.text
    metrics = response.json()["metrics"]
    assert metrics["summarized_turns"] > 0
    assert metrics["estimated_input_tokens"] <= lower["compaction_target_tokens"]
    assert metrics["output_reserved"] == 6000
    with connect() as connection, connection.cursor() as cursor:
        cursor.execute(
            "SELECT COUNT(*) AS turn_count FROM agent_turns WHERE session_id = %s",
            (session["id"],),
        )
        assert cursor.fetchone()["turn_count"] == history_turns + 2


def test_streaming_turn_freezes_model_budget_for_evidence_and_followup(
    client, monkeypatch
):
    monkeypatch.setenv("RENT_AGENT_MODE", "model")
    model.settings.cache_clear()
    _, session = create_session(client)
    high_context, high_output = 300_000, 8000
    saved = read_view(
        client.put(
            CONFIG, json={"context_tokens": high_context, "output_tokens": high_output}
        )
    )
    assert saved["mode"] == "model"
    question = "租房合同应核对哪些条款？"
    hit = Evidence(
        id="fixture-evidence",
        title="离线证据",
        region="全国",
        effective=date(2024, 1, 1),
        article="示例条款",
        topics=["租房合同"],
        text="租赁条款" * 12_000,
    )
    monkeypatch.setattr(
        ReadContext, "retrieve_knowledge", lambda *args, **kwargs: [hit]
    )
    entered, release = Event(), Event()
    requests, checks = [], []
    original_check = model.Model.check_budget

    def check(planner, fields):
        checks.append((planner, model.estimate_input(fields)))
        return original_check(planner, fields)

    def gateway(request):
        body = json.loads(request.content)
        assert str(request.url) == MODEL_URL + "/responses"
        requests.append(body)
        if len(requests) == 1:
            entered.set()
            assert release.wait(10)
        if [tool["name"] for tool in body["tools"]] == [model.ANSWER_NAME]:
            calls = [
                (
                    model.ANSWER_NAME,
                    {
                        "answer": "请核对合同条款。",
                        "citations": [hit.id],
                        "insufficient": False,
                    },
                )
            ]
        elif any(
            "本轮工具调用及结果" in message["content"] for message in body["input"]
        ):
            return provider_reply(
                "responses",
                [],
                stream=body.get("stream", False),
                text="请查看检索结果。",
            )
        else:
            calls = [("rental_knowledge", {"question": question})]
        return provider_reply("responses", calls, stream=body.get("stream", False))

    sync_client, async_client = httpx.Client, httpx.AsyncClient
    transport = httpx.MockTransport(gateway)
    monkeypatch.setattr(model.Model, "check_budget", check)
    monkeypatch.setattr(
        model.httpx, "Client", lambda **kw: sync_client(transport=transport, **kw)
    )
    monkeypatch.setattr(
        model.httpx, "AsyncClient", lambda **kw: async_client(transport=transport, **kw)
    )

    low = {"context_tokens": 32_000, "output_tokens": 1200}
    with ThreadPoolExecutor(max_workers=1) as worker:
        running = worker.submit(send, client, session, question)
        try:
            assert entered.wait(10)
            assert read_view(client.put(CONFIG, json=low))["source"] == "override"
        finally:
            release.set()
        finished, first = running.result(timeout=10)[-1]
    assert finished == "completed"
    assert first["metrics"]["output_reserved"] == high_output
    assert first["trace"]["steps"][0]["result"]["citations"][0]["id"] == hit.id
    assert len(requests) == len(checks) == 3
    assert checks[1][1] > 128_000
    planner = checks[0][0]
    assert planner.config.context_tokens == high_context
    assert all(instance is planner for instance, _ in checks)
    assert [request["max_output_tokens"] for request in requests] == [high_output] * 3

    finished, next_turn = send(client, session, question, request_id="2".zfill(32))[-1]
    assert finished == "completed"
    assert next_turn["metrics"]["output_reserved"] == low["output_tokens"]
    assert next_turn["trace"]["steps"][0]["result"]["code"] == "model_unavailable"
    assert len(checks) == 6 and len(requests) == 5
    next_planner = checks[3][0]
    assert next_planner is not planner
    assert next_planner.config.context_tokens == low["context_tokens"]
    assert all(instance is next_planner for instance, _ in checks[3:])
    assert checks[4][1] == checks[1][1]
    assert [request["max_output_tokens"] for request in requests[3:]] == [
        low["output_tokens"]
    ] * 2
