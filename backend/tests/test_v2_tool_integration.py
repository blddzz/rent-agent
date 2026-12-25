"""Integration tests for real create_v2_app tool, knowledge, isolation, and SSE wiring."""

from __future__ import annotations

import asyncio
import json
import socket
import sqlite3
from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.agent_core import (
    SessionEventBus,
    ToolExecutionContext,
    ToolRegistry,
)
from app.db import use_database_settings
from app.integrations import embeddings, evidence_generator, vector_store
from app.llm import (
    ModelRequest,
    TextBlock,
    TokenUsage,
    ToolCallBlock,
    ToolResultBlock,
)
from app.rental import workspaces
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.db_init import initialize_v2_database
from app.rental_agent.knowledge import (
    NO_MODEL_SYNTHESIS_MESSAGE,
    V2KnowledgeService,
    build_rental_knowledge_tool,
    register_rental_knowledge_tool,
)
from app.rental_agent.model_config import V2ModelSettings
from app.rental_agent.vectors import V2VectorSettings
from app.v2_main import create_v2_app
from evals.grading import AS_OF
from tests.support.offline_v2 import (
    OfflineParallelPlatformSearch,
    make_local_embedding_client,
)
from tests.support.scripted_model import ScriptedModelProvider, ScriptedStep

BJ_CONTRACT = "北京星河合同：乙方需支付两个月租金作为押金，且退租前三十日通知。"
HZ_CONTRACT = "杭州云溪合同：物业费按每月三百元由乙方承担，押金一个月租金。"


@contextmanager
def _run_server(app):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            log_level="error",
            timeout_graceful_shutdown=2,
        )
    )
    thread = Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = monotonic() + 5.0
        while not server.started:
            if not thread.is_alive():
                raise RuntimeError("Server exited early")
            if monotonic() >= deadline:
                raise TimeoutError("Server did not start")
            sleep(0.01)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def _parse_sse(text: str) -> list[dict]:
    items: list[dict] = []
    for block in text.strip().split("\n\n"):
        if not block or block.startswith(":"):
            continue
        event_name = None
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[7:]
            elif line.startswith("data: "):
                data_lines.append(line[6:])
        if data_lines:
            items.append(
                {"event": event_name, "data": json.loads("\n".join(data_lines))}
            )
    return items


async def _run_turn(
    client: httpx.AsyncClient,
    base: str,
    ws_id: str,
    sess_id: str,
    req_id: str,
    text: str,
) -> tuple[list[dict], dict]:
    snap = (
        await client.get(f"{base}/api/workspaces/{ws_id}/sessions/{sess_id}")
    ).json()
    cursor = snap["event_cursor"]
    sent = await client.post(
        f"{base}/api/workspaces/{ws_id}/sessions/{sess_id}/messages",
        json={
            "client_request_id": req_id,
            "history_generation": snap["history_generation"],
            "text": text,
        },
    )
    assert sent.status_code == 202, sent.text
    task_id = sent.json()["task"]["id"]

    frames: list[dict] = []
    async with client.stream(
        "GET",
        f"{base}/api/workspaces/{ws_id}/sessions/{sess_id}/events",
        params={
            "buffer_instance_id": cursor["buffer_instance_id"],
            "after_seq": cursor["seq"],
        },
    ) as stream:
        buffer = ""
        async for chunk in stream.aiter_text():
            buffer += chunk
            while "\n\n" in buffer:
                block, buffer = buffer.split("\n\n", 1)
                parsed = _parse_sse(block + "\n\n")
                frames.extend(parsed)
                if any(
                    f["event"] == "task.updated"
                    and f["data"]["payload"]["task"]["id"] == task_id
                    and f["data"]["payload"]["task"]["status"]
                    in {"completed", "failed", "stopped", "interrupted"}
                    for f in parsed
                ):
                    final_snap = (
                        await client.get(
                            f"{base}/api/workspaces/{ws_id}/sessions/{sess_id}"
                        )
                    ).json()
                    return frames, final_snap
    raise AssertionError("SSE stream ended before task reached terminal state")


def _make_context(scope_id: str, *, call_id: str = "call_k1") -> ToolExecutionContext:
    return ToolExecutionContext(
        scope_id=scope_id,
        session_id=f"sess_{scope_id}",
        task_id=f"task_{scope_id}",
        history_generation=0,
        tool_call_id=call_id,
        call_index=0,
        step_number=1,
        cancel_event=Event(),
        report_progress=lambda _stage, _data: None,
    )


def _create_v1_trap_db(path: Path) -> None:
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(
            "CREATE TABLE agent_sessions (id TEXT PRIMARY KEY, summary TEXT NOT NULL)"
        )
        conn.commit()


def _collect_http_route_counts(routes) -> Counter[tuple[str, str]]:
    counts: Counter[tuple[str, str]] = Counter()
    for route in routes:
        nested = getattr(route, "original_router", None)
        if nested is not None:
            ctx = getattr(route, "include_context", None)
            prefix = getattr(ctx, "prefix", "") or ""
            for (method, path), count in _collect_http_route_counts(
                nested.routes
            ).items():
                counts[(method, f"{prefix}{path}")] += count
            continue
        path = getattr(route, "path", "")
        methods = getattr(route, "methods", set()) or set()
        for method in methods:
            if method in {"GET", "POST", "PATCH", "DELETE"}:
                counts[(method, path)] += 1
    return counts


def test_create_v2_app_mounts_knowledge_routers_without_duplicate_doc_routes(
    tmp_path,
):
    app = create_v2_app(
        db_settings=V2DatabaseSettings(
            _env_file=None, sqlite_path=str(tmp_path / "v2.db")
        ),
        vector_settings=V2VectorSettings(
            _env_file=None, chroma_path=str(tmp_path / "chroma_v2")
        ),
        model_provider=None,
        embedding_client=make_local_embedding_client(),
        allow_online_embeddings=False,
    )
    route_counts = _collect_http_route_counts(app.routes)

    expected_unique = [
        ("GET", "/api/workspaces/{workspace_id}/documents"),
        ("POST", "/api/workspaces/{workspace_id}/documents"),
        ("POST", "/api/workspaces/{workspace_id}/documents/text"),
        ("GET", "/api/workspaces/{workspace_id}/documents/{document_id}"),
        ("DELETE", "/api/workspaces/{workspace_id}/documents/{document_id}"),
        ("POST", "/api/workspaces/{workspace_id}/knowledge/search"),
        ("POST", "/api/workspaces/{workspace_id}/knowledge/answer"),
        ("GET", "/api/v2/knowledge/status"),
        ("POST", "/api/v2/knowledge/embedding/test"),
    ]
    for method, path in expected_unique:
        assert route_counts[(method, path)] == 1, (
            f"Duplicate or missing: {method} {path}"
        )


def test_rental_knowledge_tool_uses_context_scope_and_guards_db(tmp_path, monkeypatch):
    v1_db = tmp_path / "v1_trap.db"
    _create_v1_trap_db(v1_db)
    monkeypatch.setenv("RENT_DB_BACKEND", "sqlite")
    monkeypatch.setenv("RENT_DB_SQLITE_PATH", str(v1_db))
    monkeypatch.setenv("RENT_DB_AUTO_INIT", "false")

    v2_db = V2DatabaseSettings(_env_file=None, sqlite_path=str(tmp_path / "v2.db"))
    initialize_v2_database(v2_db)
    active_db = v2_db.to_database_settings()
    chroma_path = tmp_path / "chroma_v2"
    service = V2KnowledgeService(
        chroma_path=chroma_path,
        embedding_client=make_local_embedding_client(),
        model_provider=None,
        allow_online_embeddings=False,
        as_of_provider=lambda: AS_OF,
    )

    with use_database_settings(active_db, reject_v1=True):
        ws_bj = workspaces.create_workspace(
            workspaces.WorkspaceCreate(name="北京工作区", city="北京")
        ).id
        ws_hz = workspaces.create_workspace(
            workspaces.WorkspaceCreate(name="杭州工作区", city="杭州")
        ).id

    from app.rental import documents

    with use_database_settings(active_db, reject_v1=True):
        bj_doc = documents.import_text_document(
            ws_bj,
            "北京星河合同",
            "contract",
            BJ_CONTRACT,
            parser=service.document_parser(),
            index_port=service.document_index_port(),
        )
        hz_doc = documents.import_text_document(
            ws_hz,
            "杭州云溪合同",
            "contract",
            HZ_CONTRACT,
            parser=service.document_parser(),
            index_port=service.document_index_port(),
        )

    registry = ToolRegistry()
    spec = register_rental_knowledge_tool(
        registry,
        db_settings=active_db,
        service=service,
    )
    assert spec.name == "rental_knowledge"
    assert spec.read_only is True
    assert spec.contextual_handler is not None

    with pytest.raises(RuntimeError, match="ToolExecutionContext"):
        spec.invoke({"question": "押金怎么规定？"}, None)

    # Even with ambient env pointing to V1 trap DB, worker binds active_db(reject_v1=True) + ctx.scope_id.
    res_bj = spec.invoke(
        {"question": "比较我的合同押金和住房租赁企业押金规定"},
        _make_context(ws_bj),
    )
    assert res_bj.is_error is False
    assert res_bj.structured is not None
    assert res_bj.structured["region"] == "北京"
    assert res_bj.structured["workspace_id"] == ws_bj
    raw_bj_ids = res_bj.structured["retrieved_ids"]
    assert isinstance(raw_bj_ids, list)
    bj_ids = set(raw_bj_ids)
    assert f"{bj_doc.id}:c000" in bj_ids
    assert f"{hz_doc.id}:c000" not in bj_ids
    assert "beijing-36-deposit" in bj_ids
    assert NO_MODEL_SYNTHESIS_MESSAGE in res_bj.model_content

    res_hz = spec.invoke(
        {"question": "我的合同物业费和押金怎么约定？"},
        _make_context(ws_hz),
    )
    assert res_hz.is_error is False
    assert res_hz.structured is not None
    assert res_hz.structured["region"] == "杭州"
    assert res_hz.structured["workspace_id"] == ws_hz
    raw_hz_ids = res_hz.structured["retrieved_ids"]
    assert isinstance(raw_hz_ids, list)
    hz_ids = set(raw_hz_ids)
    assert f"{hz_doc.id}:c000" in hz_ids
    assert f"{bj_doc.id}:c000" not in hz_ids

    # Missing workspace returns structured error instead of falling back to another workspace.
    res_missing = spec.invoke(
        {"question": "押金"},
        _make_context("ws_does_not_exist"),
    )
    assert res_missing.is_error is True
    assert res_missing.structured == {"code": "workspace_not_found"}

    # Directly verify build_rental_knowledge_tool returns ToolSpec.with_context.
    built = build_rental_knowledge_tool(db_settings=active_db, service=service)
    assert built.contextual_handler is not None


def test_explicit_none_provider_and_default_startup_offline_safety(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    demo_spy = pytest.MonkeyPatch()
    demo_called = False

    def _forbid_demo(*_args, **_kwargs):
        nonlocal demo_called
        demo_called = True
        raise AssertionError("demo_answer must never be called")

    demo_spy.setattr(evidence_generator, "demo_answer", _forbid_demo)
    try:
        monkeypatch.setenv("RENT_AGENT_MODE", "demo")
        monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
        monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://api.example.invalid/v1")
        monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "remote-model")
        monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "sk-never-use-999")
        monkeypatch.setenv("SILICONFLOW_API_KEY", "sf-never-use-999")
        monkeypatch.setenv("RENT_RAG_EMBEDDING_PROVIDER", "siliconflow")
        embeddings.get_rag_settings.cache_clear()
        embeddings.get_embedding_client.cache_clear()

        v2_db = V2DatabaseSettings(_env_file=None, sqlite_path=str(tmp_path / "v2.db"))
        vec = V2VectorSettings(_env_file=None, chroma_path=str(tmp_path / "chroma_v2"))

        # Default startup (model_provider omitted) must perform zero network calls.
        with TestClient(
            create_v2_app(db_settings=v2_db, vector_settings=vec)
        ) as client:
            assert client.get("/api/v2/status").status_code == 200
            assert client.get("/api/v2/model-config").status_code == 200
            assert client.get("/api/v2/knowledge/status").status_code == 200

        # Explicit model_provider=None ignores env model/online embeddings while keeping local docs & search.
        app_none = create_v2_app(
            db_settings=v2_db,
            vector_settings=vec,
            model_provider=None,
        )
        with TestClient(app_none) as client:
            k_status = client.get("/api/v2/knowledge/status")
            assert k_status.status_code == 200
            assert k_status.json()["model_configured"] is False
            assert k_status.json()["model_config_hint"]

            probe = client.post("/api/v2/knowledge/embedding/test")
            assert probe.status_code == 200
            assert probe.json()["provider"] == "local"
            assert "sf-never-use-999" not in probe.text

            ws_bj = client.post(
                "/api/workspaces", json={"name": "北京区", "city": "北京"}
            ).json()["id"]
            doc = client.post(
                f"/api/workspaces/{ws_bj}/documents/text",
                json={
                    "title": "北京星河合同",
                    "doc_type": "contract",
                    "content": BJ_CONTRACT,
                },
            )
            assert doc.status_code == 201
            doc_id = doc.json()["id"]

            search = client.post(
                f"/api/workspaces/{ws_bj}/knowledge/search",
                json={"question": "比较合同押金和北京住房租赁企业押金规定"},
            )
            assert search.status_code == 200
            assert search.json()["synthesis_available"] is False
            assert search.json()["embedding_backend"] == "local"
            ids = {item["id"] for item in search.json()["evidence"]}
            assert f"{doc_id}:c000" in ids
            assert "beijing-36-deposit" in ids

            ans = client.post(
                f"/api/workspaces/{ws_bj}/knowledge/answer",
                json={"question": "比较合同押金和北京住房租赁企业押金规定"},
            )
            assert ans.status_code == 200
            ans_body = ans.json()
            assert ans_body["synthesis_available"] is False
            assert ans_body["synthesis_status"] == "model_not_configured"
            assert ans_body["answer"] is None
            assert ans_body["citations"] == []
            assert ans_body["message"] == NO_MODEL_SYNTHESIS_MESSAGE
            assert f"{doc_id}:c000" in {item["id"] for item in ans_body["evidence"]}

            session = client.post(f"/api/workspaces/{ws_bj}/sessions", json={}).json()
            blocked = client.post(
                f"/api/workspaces/{ws_bj}/sessions/{session['id']}/messages",
                json={
                    "client_request_id": "req_none",
                    "history_generation": 0,
                    "text": "查北京押金",
                },
            )
            assert blocked.status_code == 503
            assert blocked.json()["detail"]["code"] == "model_not_configured"

        assert demo_called is False
    finally:
        demo_spy.undo()


def _make_mock_siliconflow_client(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[embeddings.EmbeddingClient, list[str]]:
    calls: list[str] = []

    def transport_handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        payload = json.loads(request.content.decode("utf-8"))
        inputs = payload["input"]
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": idx, "embedding": [1.0, 0.0, 0.0, 0.0]}
                    for idx in range(len(inputs))
                ]
            },
        )

    client = embeddings.EmbeddingClient(
        embeddings.RagEmbeddingSettings(
            _env_file=None,
            embedding_provider="siliconflow",
            embedding_url="https://siliconflow.example.invalid/v1/embeddings",
            embedding_api_key=SecretStr("sf-sanitized-test-key"),
            rerank_enabled=False,
        )
    )
    monkeypatch.setattr(
        client,
        "_http_client",
        lambda: httpx.Client(transport=httpx.MockTransport(transport_handler)),
    )
    return client, calls


def test_v2_main_allow_online_embeddings_defaults_and_explicit_overrides(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RENT_RAG_EMBEDDING_PROVIDER", "siliconflow")
    monkeypatch.setenv("SILICONFLOW_API_KEY", "sf-never-use-999")
    embeddings.get_rag_settings.cache_clear()
    embeddings.get_embedding_client.cache_clear()

    probe_calls = 0
    original_probe = embeddings.EmbeddingClient.probe

    def spy_probe(self):
        nonlocal probe_calls
        probe_calls += 1
        return original_probe(self)

    monkeypatch.setattr(embeddings.EmbeddingClient, "probe", spy_probe)

    v2_db = V2DatabaseSettings(_env_file=None, sqlite_path=str(tmp_path / "v2.db"))
    vec = V2VectorSettings(_env_file=None, chroma_path=str(tmp_path / "chroma_v2"))

    # 1. Omitted model_provider (_UNSET) with actual model missing defaults to local & never probes.
    app_missing_model = create_v2_app(db_settings=v2_db, vector_settings=vec)
    with TestClient(app_missing_model) as client:
        assert client.get("/api/v2/status").json()["model_configured"] is False
        probe = client.post("/api/v2/knowledge/embedding/test")
        assert probe.status_code == 200
        assert probe.json()["status"] == "local_fallback"
        assert probe.json()["provider"] == "local"
        assert "sf-never-use-999" not in probe.text
        assert probe_calls == 0

        ws_id = client.post(
            "/api/workspaces", json={"name": "缺模型本地区", "city": "北京"}
        ).json()["id"]
        search = client.post(
            f"/api/workspaces/{ws_id}/knowledge/search",
            json={"question": "北京押金上限"},
        )
        assert search.status_code == 200
        assert search.json()["embedding_backend"] == "local"
        assert embeddings.get_embedding_client().last_error is None
        assert embeddings.get_embedding_client()._cooldown_until == 0.0

    # 2. Test-injected model_provider without explicit allow_online_embeddings stays local.
    injected_provider = ScriptedModelProvider(
        handler=lambda _req, _idx: ScriptedStep(chunks=("ok",), stop_reason="stop")
    )
    app_injected_default = create_v2_app(
        db_settings=v2_db,
        vector_settings=vec,
        model_provider=injected_provider,
    )
    with TestClient(app_injected_default) as client:
        probe = client.post("/api/v2/knowledge/embedding/test")
        assert probe.status_code == 200
        assert probe.json()["status"] == "local_fallback"
        assert probe.json()["provider"] == "local"
        assert probe_calls == 0
        search = client.post(
            f"/api/workspaces/{ws_id}/knowledge/search",
            json={"question": "北京押金上限"},
        )
        assert search.status_code == 200
        assert search.json()["embedding_backend"] == "local"
        assert embeddings.get_embedding_client().last_error is None

    # 3. Explicit allow_online_embeddings=True respects configured local or mocked online client.
    app_explicit_local = create_v2_app(
        db_settings=v2_db,
        vector_settings=vec,
        model_provider=injected_provider,
        embedding_client=make_local_embedding_client(),
        allow_online_embeddings=True,
    )
    with TestClient(app_explicit_local) as client:
        probe = client.post("/api/v2/knowledge/embedding/test")
        assert probe.status_code == 200
        assert probe.json()["status"] == "local_fallback"
        assert probe.json()["provider"] == "local"
        assert probe_calls == 1

    mock_sf_client, sf_calls = _make_mock_siliconflow_client(monkeypatch)
    app_explicit_online = create_v2_app(
        db_settings=v2_db,
        vector_settings=vec,
        model_provider=injected_provider,
        embedding_client=mock_sf_client,
        allow_online_embeddings=True,
    )
    with TestClient(app_explicit_online) as client:
        probe = client.post("/api/v2/knowledge/embedding/test")
        assert probe.status_code == 200
        assert probe.json()["status"] == "ok"
        assert probe.json()["provider"] == "siliconflow"
        assert len(sf_calls) == 1
        assert probe_calls == 2

    mock_sf_none, sf_none_calls = _make_mock_siliconflow_client(monkeypatch)
    app_none_explicit_online = create_v2_app(
        db_settings=v2_db,
        vector_settings=vec,
        model_provider=None,
        embedding_client=mock_sf_none,
        allow_online_embeddings=True,
    )
    with TestClient(app_none_explicit_online) as client:
        probe = client.post("/api/v2/knowledge/embedding/test")
        assert probe.status_code == 200
        assert probe.json()["status"] == "ok"
        assert probe.json()["provider"] == "siliconflow"
        assert len(sf_none_calls) == 1

    mock_sf_disabled, sf_disabled_calls = _make_mock_siliconflow_client(monkeypatch)
    app_explicit_false = create_v2_app(
        db_settings=v2_db,
        vector_settings=vec,
        model_provider=injected_provider,
        embedding_client=mock_sf_disabled,
        allow_online_embeddings=False,
    )
    with TestClient(app_explicit_false) as client:
        probe = client.post("/api/v2/knowledge/embedding/test")
        assert probe.status_code == 200
        assert probe.json()["status"] == "local_fallback"
        assert probe.json()["provider"] == "local"
        assert sf_disabled_calls == []

    # 4. Configuring chat alone does not opt into the legacy online vector service.
    mock_sf_prod, sf_prod_calls = _make_mock_siliconflow_client(monkeypatch)
    configured_model = V2ModelSettings(
        _env_file=None,
        model_provider="openai",
        model_url="https://api.example.invalid/v1",
        model_name="offline-check",
        model_key=SecretStr("sk-sanitized-test-key"),
    )
    monkeypatch.setattr(
        "app.rental_agent.knowledge.get_embedding_client", lambda: mock_sf_prod
    )
    chat_only = create_v2_app(
        db_settings=v2_db, vector_settings=vec, model_settings=configured_model
    )
    with TestClient(chat_only) as client:
        assert client.get("/api/v2/status").json()["model_configured"] is True
        engine = client.get("/api/v2/knowledge/status").json()["rag_engine"]
        assert engine["active_backend"] == engine["configured_provider"] == "local"
        assert engine["fallback_reason"] == "configured_local"
        assert engine["rerank_enabled"] is False
        before = probe_calls
        assert (
            client.post("/api/v2/knowledge/embedding/test").json()["provider"]
            == "local"
        )
        assert probe_calls == before
        search = client.post(
            f"/api/workspaces/{ws_id}/knowledge/search",
            json={"question": "北京押金上限"},
        )
        assert search.json()["embedding_backend"] == "local"
        assert sf_prod_calls == []

    # 5. Explicit injection of an online client remains supported.
    app_configured_prod = create_v2_app(
        db_settings=v2_db,
        vector_settings=vec,
        model_settings=configured_model,
        embedding_client=mock_sf_prod,
    )
    with TestClient(app_configured_prod) as client:
        assert client.get("/api/v2/status").json()["model_configured"] is True
        probe = client.post("/api/v2/knowledge/embedding/test")
        assert probe.status_code == 200
        assert probe.json()["status"] == "ok"
        assert probe.json()["provider"] == "siliconflow"
        assert len(sf_prod_calls) == 1


@pytest.mark.anyio
async def test_real_v2_app_multi_workspace_concurrent_http_sse_and_knowledge_isolation(
    tmp_path,
):
    v2_db = V2DatabaseSettings(_env_file=None, sqlite_path=str(tmp_path / "v2.db"))
    vec = V2VectorSettings(_env_file=None, chroma_path=str(tmp_path / "chroma_v2"))
    platform_search = OfflineParallelPlatformSearch(delay_seconds=0.08)
    observed_knowledge_requests: list[ModelRequest] = []
    observed_chat_requests: list[ModelRequest] = []

    def handler(request: ModelRequest, _index: int) -> ScriptedStep:
        # Independent knowledge evidence generation calls generate() with tools=() and cache_key=None.
        if not request.tools:
            assert request.cache_key is None
            observed_knowledge_requests.append(request)
            user_block = request.messages[1].content[0]
            assert isinstance(user_block, TextBlock)
            payload = json.loads(user_block.text)
            ev_ids = [item["id"] for item in payload["evidence"]]
            doc_ids = [eid for eid in ev_ids if eid.startswith("doc-")]
            official_ids = [eid for eid in ev_ids if not eid.startswith("doc-")]
            selected = (doc_ids[:1] + official_ids[:1]) or ev_ids[:1]
            reply = {
                "answer": f"已核对 {payload['region'] or '全国'} 资料，引用 {len(selected)} 条证据。",
                "citations": selected,
                "insufficient": not bool(selected),
            }
            return ScriptedStep(
                chunks=(json.dumps(reply, ensure_ascii=False),),
                stop_reason="stop",
            )

        observed_chat_requests.append(request)
        user_text = "".join(
            block.text
            for msg in reversed(request.messages)
            if msg.role == "user"
            for block in msg.content
            if isinstance(block, TextBlock)
        )
        has_tool_results = any(msg.role == "tool" for msg in request.messages)
        if not has_tool_results:
            if "并行搜索" in user_text:
                return ScriptedStep(
                    tool_calls=(
                        ToolCallBlock(
                            id="call_slow_xh",
                            name="search_listings",
                            arguments={"scope": "platform", "district": "西湖"},
                        ),
                        ToolCallBlock(
                            id="call_fast_bj",
                            name="search_listings",
                            arguments={"scope": "platform", "district": "滨江"},
                        ),
                    ),
                    stop_reason="tool_use",
                    usage=TokenUsage(
                        input_tokens=80, output_tokens=30, total_tokens=110
                    ),
                )
            return ScriptedStep(
                tool_calls=(
                    ToolCallBlock(
                        id=f"call_k_{'bj' if '北京' in user_text else 'hz'}",
                        name="rental_knowledge",
                        arguments={"question": user_text},
                    ),
                ),
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=70, output_tokens=20, total_tokens=90),
            )

        tool_blocks = [
            block
            for msg in request.messages
            if msg.role == "tool"
            for block in msg.content
            if isinstance(block, ToolResultBlock)
        ]
        order = ",".join(b.tool_call_id for b in tool_blocks)
        summary = f"工具已完成（调用序：{order}）：{tool_blocks[0].content[:80]}"
        return ScriptedStep(
            chunks=(summary,),
            stop_reason="stop",
            usage=TokenUsage(input_tokens=120, output_tokens=30, total_tokens=150),
        )

    provider = ScriptedModelProvider(handler=handler)
    app = create_v2_app(
        db_settings=v2_db,
        vector_settings=vec,
        model_provider=provider,
        platform_search=platform_search,
        embedding_client=make_local_embedding_client(),
        allow_online_embeddings=False,
        event_bus=SessionEventBus(max_buffer_size=512, max_subscriber_queue_size=512),
    )

    with _run_server(app) as base:
        async with httpx.AsyncClient(timeout=20.0) as client:
            ws_hz = (
                await client.post(
                    f"{base}/api/workspaces",
                    json={
                        "name": "杭州区",
                        "city": "杭州",
                        "max_monthly_rent_cny": 4500,
                        "lease_months": 6,
                    },
                )
            ).json()["id"]
            ws_bj = (
                await client.post(
                    f"{base}/api/workspaces",
                    json={
                        "name": "北京区",
                        "city": "北京",
                        "max_monthly_rent_cny": 5000,
                        "lease_months": 12,
                    },
                )
            ).json()["id"]

            hz_doc = (
                await client.post(
                    f"{base}/api/workspaces/{ws_hz}/documents/text",
                    json={
                        "title": "杭州云溪合同",
                        "doc_type": "contract",
                        "content": HZ_CONTRACT,
                    },
                )
            ).json()
            bj_doc = (
                await client.post(
                    f"{base}/api/workspaces/{ws_bj}/documents/text",
                    json={
                        "title": "北京星河合同",
                        "doc_type": "contract",
                        "content": BJ_CONTRACT,
                    },
                )
            ).json()

            # Direct HTTP knowledge answer verifies cache_key=None and workspace doc citations.
            ans_bj = (
                await client.post(
                    f"{base}/api/workspaces/{ws_bj}/knowledge/answer",
                    json={"question": "比较我的合同押金和北京住房租赁企业押金规定"},
                )
            ).json()
            assert ans_bj["synthesis_status"] == "generated"
            bj_cite_ids = {c["id"] for c in ans_bj["citations"]}
            assert f"{bj_doc['id']}:c000" in bj_cite_ids
            assert f"{hz_doc['id']}:c000" not in bj_cite_ids
            assert "beijing-36-deposit" in bj_cite_ids

            sess_hz_search = (
                await client.post(f"{base}/api/workspaces/{ws_hz}/sessions", json={})
            ).json()["id"]
            sess_hz_know = (
                await client.post(f"{base}/api/workspaces/{ws_hz}/sessions", json={})
            ).json()["id"]
            sess_bj_know = (
                await client.post(f"{base}/api/workspaces/{ws_bj}/sessions", json={})
            ).json()["id"]

            # Run 3 turns concurrently across two workspaces via real HTTP + SSE + SQLite.
            (
                (search_frames, search_snap),
                (hz_k_frames, hz_k_snap),
                (bj_k_frames, bj_k_snap),
            ) = await asyncio.gather(
                _run_turn(
                    client,
                    base,
                    ws_hz,
                    sess_hz_search,
                    "req_p_search",
                    "并行搜索西湖和滨江",
                ),
                _run_turn(
                    client,
                    base,
                    ws_hz,
                    sess_hz_know,
                    "req_k_hz",
                    "杭州合同物业费和押金怎么约定？",
                ),
                _run_turn(
                    client,
                    base,
                    ws_bj,
                    sess_bj_know,
                    "req_k_bj",
                    "北京合同押金和官方押金规定对比",
                ),
            )

            # Verify parallel-search progress events and out-of-order completion.
            progress_events = [
                f["data"]["payload"]
                for f in search_frames
                if f["event"] == "tool.progress"
            ]
            assert any(p["status"] == "progress" for p in progress_events)
            completed_events = [
                p for p in progress_events if p["status"] == "completed"
            ]
            assert [p["tool_call_id"] for p in completed_events] == [
                "call_fast_bj",
                "call_slow_xh",
            ]
            assert [p["completion_order"] for p in completed_events] == [1, 2]
            assert [p["call_index"] for p in completed_events] == [1, 0]

            # Model received tool results in original call order.
            final_search_msg = [
                m for m in search_snap["messages"] if m["role"] == "assistant"
            ][-1]
            assert "call_slow_xh,call_fast_bj" in final_search_msg["content"][0]["text"]

            # Check every initial and resumed request against its own prompt.
            marker = "【最新动态工作区】\n"
            cities = set()
            for req in observed_chat_requests:
                texts = [
                    block.text
                    for msg in req.messages
                    if msg.role == "user"
                    for block in msg.content
                    if isinstance(block, TextBlock)
                ]
                (dynamic,) = [text for text in texts if text.startswith(marker)]
                facts = json.loads(dynamic.removeprefix(marker))["长期条件"]
                expected = (
                    ("北京", 5000, 12) if "北京" in texts[-1] else ("杭州", 4500, 6)
                )
                assert texts.index(dynamic) < len(texts) - 1
                assert (
                    facts["city"],
                    facts["max_monthly_rent_cny"],
                    facts["lease_months"],
                ) == expected
                cities.add(facts["city"])
                assert {t.name for t in req.tools} == {
                    "search_listings",
                    "compare_listings",
                    "rental_knowledge",
                    "update_workspace_preferences",
                    "record_workspace_memory",
                    "save_external_candidate",
                    "import_listing",
                    "list_viewings",
                    "manage_viewing",
                }
            assert cities == {"杭州", "北京"}

            # Verify concurrent knowledge turns isolated workspace docs and cited cleanly.
            hz_tool_msg = [
                m for m in hz_k_snap["messages"] if m["role"] == "tool_result"
            ][0]
            bj_tool_msg = [
                m for m in bj_k_snap["messages"] if m["role"] == "tool_result"
            ][0]
            hz_ev_ids = {item["id"] for item in hz_tool_msg["details"]["evidence"]}
            bj_ev_ids = {item["id"] for item in bj_tool_msg["details"]["evidence"]}
            assert f"{hz_doc['id']}:c000" in hz_ev_ids
            assert f"{bj_doc['id']}:c000" not in hz_ev_ids
            assert f"{bj_doc['id']}:c000" in bj_ev_ids
            assert f"{hz_doc['id']}:c000" not in bj_ev_ids
            assert bj_tool_msg["details"]["synthesis_status"] == "generated"
            assert hz_tool_msg["details"]["synthesis_status"] == "generated"
            assert any(f["event"] == "tool.progress" for f in hz_k_frames)
            assert any(f["event"] == "tool.progress" for f in bj_k_frames)
            assert len(observed_knowledge_requests) >= 3
            assert all(req.cache_key is None for req in observed_knowledge_requests)

            # Verify SQLite persistence and chroma cleanup on workspace delete.
            with vector_store.index_client(str(tmp_path / "chroma_v2")) as chroma:
                names = {c.name for c in chroma.list_collections()}
                assert any(ws_hz in name for name in names)
                assert any(ws_bj in name for name in names)
            assert (
                await client.delete(f"{base}/api/workspaces/{ws_bj}")
            ).status_code == 200
            with vector_store.index_client(str(tmp_path / "chroma_v2")) as chroma:
                names_after = {c.name for c in chroma.list_collections()}
                assert not any(ws_bj in name for name in names_after)
                assert any(ws_hz in name for name in names_after)


@pytest.mark.anyio
async def test_v2_test_app_parallel_search_scenario_end_to_end():
    from tests.support.v2_test_app import create_offline_test_app

    app, temp_dir = create_offline_test_app(scenario="parallel-search", delay_ms=80)
    try:
        with _run_server(app) as base:
            async with httpx.AsyncClient(timeout=20.0) as client:
                wss = (await client.get(f"{base}/api/workspaces")).json()
                assert len(wss) >= 2
                ws_ids = [w["id"] for w in wss]
                assert "default" in ws_ids
                other_ws = next(w for w in wss if w["id"] != "default")

                # Documents & knowledge endpoints work offline with workspace isolation.
                default_docs = (
                    await client.get(f"{base}/api/workspaces/default/documents")
                ).json()
                other_docs = (
                    await client.get(
                        f"{base}/api/workspaces/{other_ws['id']}/documents"
                    )
                ).json()
                assert default_docs and other_docs
                assert {d["id"] for d in default_docs}.isdisjoint(
                    {d["id"] for d in other_docs}
                )
                ans = (
                    await client.post(
                        f"{base}/api/workspaces/{other_ws['id']}/knowledge/answer",
                        json={"question": "比较合同押金和北京住房租赁企业押金规定"},
                    )
                ).json()
                assert ans["synthesis_status"] == "generated"
                assert ans["citations"]

                # Parallel search emits real progress and completes out of order.
                sess_id = (
                    await client.post(
                        f"{base}/api/workspaces/default/sessions", json={}
                    )
                ).json()["id"]
                frames, final_snap = await _run_turn(
                    client, base, "default", sess_id, "req_ps_1", "并行查询房源"
                )
                progress = [
                    f["data"]["payload"]
                    for f in frames
                    if f["event"] == "tool.progress"
                ]
                assert any(p["status"] == "progress" for p in progress)
                completed = [p for p in progress if p["status"] == "completed"]
                assert len(completed) == 2
                assert completed[0]["call_index"] == 1
                assert completed[1]["call_index"] == 0
                assert completed[0]["completion_order"] == 1
                assert completed[1]["completion_order"] == 2
                assistant_reply = [
                    m for m in final_snap["messages"] if m["role"] == "assistant"
                ][-1]["content"][0]["text"]
                assert "西湖" in assistant_reply or "滨江" in assistant_reply

                # Trigger rental_knowledge via chat in the switched workspace.
                other_sess = (
                    await client.post(
                        f"{base}/api/workspaces/{other_ws['id']}/sessions", json={}
                    )
                ).json()["id"]
                k_frames, k_snap = await _run_turn(
                    client,
                    base,
                    other_ws["id"],
                    other_sess,
                    "req_ps_k1",
                    "[knowledge] 比较合同押金和北京住房租赁企业押金规定",
                )
                assert any(f["event"] == "tool.progress" for f in k_frames)
                k_tool = [m for m in k_snap["messages"] if m["role"] == "tool_result"][
                    0
                ]
                assert k_tool["details"]["synthesis_status"] == "generated"
                assert k_tool["details"]["citations"]

                # Confirm knowledge status reports local offline embedding backend.
                status = (await client.get(f"{base}/api/v2/knowledge/status")).json()
                assert status["model_configured"] is True
                assert status["rag_engine"]["active_backend"] == "local"
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()
