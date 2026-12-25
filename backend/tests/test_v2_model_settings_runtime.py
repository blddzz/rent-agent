"""Runtime wiring tests for V2 model preferences, startup chat latch, and dynamic vector switching."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Lock
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.db import BACKEND_DIR, use_database_settings
from app.integrations import embeddings, vector_store
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.knowledge import NO_MODEL_SYNTHESIS_MESSAGE
from app.rental_agent.model_config import RENTAL_MODEL_CONFIG_HINT, V2ModelSettings
from app.rental_agent.model_preferences import ModelPreferencesStore
from app.rental_agent.vectors import V2VectorSettings
from app.v2_main import create_v2_app

LOOPBACK_BASE_URL = "http://127.0.0.1:8081"
LOOPBACK_CLIENT = ("127.0.0.1", 1234)
WRITE_HEADERS = {"X-Rent-Settings": "1"}

FAKE_CHAT_A_URL = "https://chat-a.example.invalid/v1"
FAKE_CHAT_A_KEY = "fake-runtime-chat-a-111"
FAKE_CHAT_B_URL = "https://chat-b.example.invalid/v1"
FAKE_CHAT_B_KEY = "fake-runtime-chat-b-222"

FAKE_VEC_A_URL = "https://vec-a.example.invalid/v1/embeddings"
FAKE_RERANK_A_URL = "https://vec-a.example.invalid/v1/rerank"
FAKE_VEC_A_KEY = "fake-runtime-vec-a-333"

FAKE_VEC_B_URL = "https://vec-b.example.invalid/v1/embeddings"
FAKE_VEC_B_KEY = "fake-runtime-vec-b-444"

FAKE_LEGACY_OPENAI_KEY = "fake-legacy-openai-555"
FAKE_LEGACY_SF_KEY = "fake-legacy-sf-666"
FAKE_LEGACY_RAG_URL = "https://legacy-rag.example.invalid/v1/embeddings"

BJ_CONTRACT = "北京星河合同：乙方需支付两个月租金作为押金，且退租前三十日通知。"
ALL_SECRETS = (
    FAKE_CHAT_A_KEY,
    FAKE_CHAT_B_KEY,
    FAKE_VEC_A_KEY,
    FAKE_VEC_B_KEY,
    FAKE_LEGACY_OPENAI_KEY,
    FAKE_LEGACY_SF_KEY,
)


class _DisabledPlatformSearch:
    """Explicit offline stub ensuring runtime tests never touch real platforms."""

    def iter_search(self, _query: Any) -> Iterator[Any]:
        raise AssertionError("External platform search must remain disabled in tests")


class _MockNetworkRecorder:
    def __init__(self) -> None:
        self._lock = Lock()
        self.requests: list[tuple[str, str, str]] = []
        self.vec_a_status = 200
        self.vec_a_dim = 4
        self.vec_b_dim = 6
        self.rerank_status = 200
        self.trigger_next_knowledge = False
        self._knowledge_call_seq = 0
        self.error_echo_secret: str | None = None

    def record(self, request: httpx.Request) -> None:
        with self._lock:
            self.requests.append(
                (
                    str(request.url),
                    request.headers.get("authorization", ""),
                    request.content.decode("utf-8", errors="replace"),
                )
            )

    def urls(self) -> list[str]:
        with self._lock:
            return [item[0] for item in self.requests]

    def auths_for(self, url: str) -> list[str]:
        with self._lock:
            return [auth for req_url, auth, _ in self.requests if req_url == url]

    def count_for(self, url: str) -> int:
        with self._lock:
            return sum(1 for req_url, _, _ in self.requests if req_url == url)

    def handle(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if not url.startswith(
            (
                "https://chat-a.example.invalid/",
                "https://chat-b.example.invalid/",
                "https://vec-a.example.invalid/",
                "https://vec-b.example.invalid/",
            )
        ):
            raise AssertionError(f"Blocked unexpected outbound request: {url}")
        self.record(request)
        payload = json.loads(request.content.decode("utf-8"))

        if url == FAKE_VEC_A_URL:
            if self.vec_a_status != 200:
                body = {"error": f"upstream failed {self.error_echo_secret or ''}"}
                return httpx.Response(self.vec_a_status, json=body)
            inputs = payload["input"]
            dim = self.vec_a_dim
            vec = [1.0] + [0.0] * (dim - 1)
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": idx, "embedding": vec} for idx in range(len(inputs))
                    ]
                },
            )

        if url == FAKE_VEC_B_URL:
            inputs = payload["input"]
            dim = self.vec_b_dim
            vec = [0.0, 1.0] + [0.0] * (dim - 2)
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": idx, "embedding": vec} for idx in range(len(inputs))
                    ]
                },
            )

        if url == FAKE_RERANK_A_URL:
            if self.rerank_status != 200:
                return httpx.Response(
                    self.rerank_status, json={"error": "rerank unavailable"}
                )
            docs = payload["documents"]
            top_n = min(payload.get("top_n", len(docs)), len(docs))
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"index": idx, "relevance_score": 1.0 - idx * 0.1}
                        for idx in range(top_n)
                    ]
                },
            )

        if url.endswith("/chat/completions"):
            return self._handle_chat_completion(url, payload)

        raise AssertionError(f"Unhandled mock endpoint: {url}")

    def _handle_chat_completion(
        self, url: str, payload: dict[str, Any]
    ) -> httpx.Response:
        model_name = str(payload.get("model", ""))
        messages = payload.get("messages", [])
        is_stream = bool(payload.get("stream"))
        tools = payload.get("tools") or []
        label = "chat-a" if "chat-a" in url else "chat-b"

        if not tools:
            # Evidence synthesis path (non-streaming JSON answer).
            user_text = str(messages[-1].get("content", ""))
            data = json.loads(user_text)
            ev_ids = [item["id"] for item in data.get("evidence", [])]
            selected = ev_ids[:1]
            reply = json.dumps(
                {
                    "answer": f"来自 {label}({model_name}) 的综合回答。",
                    "citations": selected,
                    "insufficient": not bool(selected),
                },
                ensure_ascii=False,
            )
            if is_stream:
                sse = (
                    f"data: {json.dumps({'id': 'c1', 'model': model_name, 'choices': [{'index': 0, 'delta': {'content': reply}, 'finish_reason': 'stop'}]}, ensure_ascii=False)}\n\n"
                    "data: [DONE]\n\n"
                ).encode()
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream; charset=utf-8"},
                    content=sse,
                )
            return httpx.Response(
                200,
                json={
                    "id": "c1",
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": reply},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )

        should_call_knowledge = False
        call_id = ""
        with self._lock:
            if self.trigger_next_knowledge:
                self.trigger_next_knowledge = False
                self._knowledge_call_seq += 1
                call_id = f"call_rt_k{self._knowledge_call_seq}"
                should_call_knowledge = True
        if should_call_knowledge:
            args_json = json.dumps(
                {"question": "北京住房租赁企业押金上限"}, ensure_ascii=False
            )
            sse = (
                f"data: {json.dumps({'id': 'c1', 'model': model_name, 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'tool_calls': [{'index': 0, 'id': call_id, 'type': 'function', 'function': {'name': 'rental_knowledge', 'arguments': args_json}}]}, 'finish_reason': None}]}, ensure_ascii=False)}\n\n"
                f"data: {json.dumps({'id': 'c1', 'model': model_name, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}]})}\n\n"
                "data: [DONE]\n\n"
            ).encode()
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream; charset=utf-8"},
                content=sse,
            )

        final_text = f"回复自 {label}({model_name})"
        sse = (
            f"data: {json.dumps({'id': 'c1', 'model': model_name, 'choices': [{'index': 0, 'delta': {'content': final_text}, 'finish_reason': None}]}, ensure_ascii=False)}\n\n"
            f"data: {json.dumps({'id': 'c1', 'model': model_name, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}], 'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}})}\n\n"
            "data: [DONE]\n\n"
        ).encode()
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=sse,
        )


@pytest.fixture(autouse=True)
def _isolate_env_and_mock_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[_MockNetworkRecorder]:
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if name.startswith(
            (
                "RENT_AGENT_",
                "RENT_RAG_",
                "RENT_V2_",
            )
        ) or name in (
            "OPENAI_API_KEY",
            "OPENAI_BASE_URL",
            "OPENAI_MODEL",
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_BASE_URL",
            "ANTHROPIC_MODEL",
            "SILICONFLOW_API_KEY",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
        ):
            monkeypatch.delenv(name, raising=False)
    embeddings.get_rag_settings.cache_clear()
    embeddings.get_embedding_client.cache_clear()

    recorder = _MockNetworkRecorder()
    transport = httpx.MockTransport(recorder.handle)

    def _mock_handle(
        self: httpx.HTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        return transport.handle_request(request)

    async def _forbid_async(
        self: httpx.AsyncHTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        raise AssertionError(
            f"Blocked unexpected async outbound request: {request.url}"
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _mock_handle)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", _forbid_async)
    yield recorder


def _make_app(
    tmp_path: Path,
    store: ModelPreferencesStore,
    *,
    model_provider: Any = None,
    use_default_provider: bool = True,
    allow_online_embeddings: bool | None = None,
    embedding_client: embeddings.EmbeddingClient | None = None,
    model_settings: V2ModelSettings | None = None,
):
    kwargs: dict[str, Any] = {
        "db_settings": V2DatabaseSettings(
            _env_file=None, sqlite_path=str(tmp_path / "v2.db")
        ),
        "vector_settings": V2VectorSettings(
            _env_file=None, chroma_path=str(tmp_path / "chroma_v2")
        ),
        "model_preferences": store,
        "platform_search": _DisabledPlatformSearch(),
        "model_settings": model_settings or V2ModelSettings(_env_file=None),
    }
    if not use_default_provider:
        kwargs["model_provider"] = model_provider
    if allow_online_embeddings is not None:
        kwargs["allow_online_embeddings"] = allow_online_embeddings
    if embedding_client is not None:
        kwargs["embedding_client"] = embedding_client
    return create_v2_app(**kwargs)


def _client(app: Any) -> TestClient:
    return TestClient(app, base_url=LOOPBACK_BASE_URL, client=LOOPBACK_CLIENT)


def _chat_payload(
    *,
    url: str = FAKE_CHAT_A_URL,
    model: str = "model-a",
    api_key: str = FAKE_CHAT_A_KEY,
    provider: str = "openai",
) -> dict[str, object]:
    return {
        "enabled": True,
        "provider": provider,
        "url": url,
        "model": model,
        "api_key": api_key,
    }


def _vector_payload(
    *,
    url: str = FAKE_VEC_A_URL,
    model: str = "BAAI/bge-m3",
    api_key: str = FAKE_VEC_A_KEY,
    rerank_url: str | None = None,
    rerank_model: str | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "enabled": True,
        "url": url,
        "model": model,
        "api_key": api_key,
        "consent": True,
    }
    if rerank_url is not None:
        payload["rerank_url"] = rerank_url
    if rerank_model is not None:
        payload["rerank_model"] = rerank_model
    return payload


def _assert_no_secrets(response: httpx.Response, *extra: str) -> None:
    assert response.headers.get("cache-control") == "no-store"
    for secret in (*ALL_SECRETS, *extra):
        if secret:
            assert secret not in response.text
            for val in response.headers.values():
                assert secret not in val


def _wait_task_done(client: TestClient, ws_id: str, session_id: str) -> dict[str, Any]:
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        view = client.get(f"/api/workspaces/{ws_id}/sessions/{session_id}").json()
        if view["active_task"] is None:
            return view
        time.sleep(0.02)
    raise AssertionError("Timed out waiting for task completion")


def _seed_workspace_and_doc(client: TestClient, city: str = "北京") -> tuple[str, str]:
    ws_id = client.post(
        "/api/workspaces", json={"name": f"{city}测试区", "city": city}
    ).json()["id"]
    doc = client.post(
        f"/api/workspaces/{ws_id}/documents/text",
        json={"title": "测试合同", "doc_type": "contract", "content": BJ_CONTRACT},
    )
    assert doc.status_code == 201, doc.text
    return ws_id, doc.json()["id"]


def test_import_v2_main_does_not_read_real_env_and_wires_model_settings(
    tmp_path: Path,
) -> None:
    real_env = str((BACKEND_DIR / ".env").resolve())
    probe = "\n".join(
        [
            "import builtins, os",
            f"target = os.path.normcase({real_env!r})",
            "real_open = builtins.open",
            "real_os_open = os.open",
            "real_lstat = os.lstat",
            "def _check(p):",
            "    if isinstance(p, (str, os.PathLike)) and os.path.normcase(os.path.abspath(os.fspath(p))) == target:",
            "        raise AssertionError(f'Touched real .env on import: {p}')",
            "def _wrap_open(p, *a, **kw):",
            "    _check(p)",
            "    return real_open(p, *a, **kw)",
            "def _wrap_os_open(p, *a, **kw):",
            "    _check(p)",
            "    return real_os_open(p, *a, **kw)",
            "def _wrap_lstat(p, *a, **kw):",
            "    _check(p)",
            "    return real_lstat(p, *a, **kw)",
            "builtins.open = _wrap_open",
            "os.open = _wrap_os_open",
            "os.lstat = _wrap_lstat",
            "def _collect(routes, prefix=''):",
            "    out = set()",
            "    for r in routes:",
            "        nested = getattr(r, 'original_router', None)",
            "        if nested is not None:",
            "            ctx = getattr(r, 'include_context', None)",
            "            sub = getattr(ctx, 'prefix', '') or ''",
            "            out |= _collect(nested.routes, prefix + sub)",
            "            continue",
            "        path = getattr(r, 'path', '')",
            "        for method in (getattr(r, 'methods', None) or ()):",
            "            if method in ('GET', 'PUT'):",
            "                out.add((method, prefix + path))",
            "    return out",
            "import app.v2_main as m",
            "routes = _collect(m.app.routes)",
            "assert ('GET', '/api/v2/model-settings') in routes, routes",
            "assert ('PUT', '/api/v2/model-settings/{kind}') in routes, routes",
            "assert m.app.state.boot_id is None",
            "print('OK')",
        ]
    )
    # Run from tmp_path so chromadb's import-time Settings() does not touch backend/.env,
    # while still asserting our BACKEND_DIR/.env store wiring performs zero I/O on import.
    env = {**os.environ, "PYTHONPATH": str(BACKEND_DIR)}
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_four_chat_vector_combinations_and_legacy_env_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _isolate_env_and_mock_network: _MockNetworkRecorder,
) -> None:
    recorder = _isolate_env_and_mock_network
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_LEGACY_OPENAI_KEY)
    monkeypatch.setenv("SILICONFLOW_API_KEY", FAKE_LEGACY_SF_KEY)
    monkeypatch.setenv("RENT_RAG_EMBEDDING_PROVIDER", "siliconflow")
    monkeypatch.setenv("RENT_RAG_EMBEDDING_URL", FAKE_LEGACY_RAG_URL)
    embeddings.get_rag_settings.cache_clear()
    embeddings.get_embedding_client.cache_clear()

    # 1. chat=off, vector=off (even with legacy env credentials present)
    env_off_off = tmp_path / "off_off.env"
    store_off_off = ModelPreferencesStore(env_off_off)
    with _client(_make_app(tmp_path, store_off_off)) as client:
        ws_id, _ = _seed_workspace_and_doc(client)
        status = client.get("/api/v2/status")
        assert status.json()["model_configured"] is False
        assert status.json()["model_config_hint"] == RENTAL_MODEL_CONFIG_HINT
        assert "模型配置与评测报告" in status.json()["model_config_hint"]
        assert "重启后端" in status.json()["model_config_hint"]
        _assert_no_secrets(status)

        k_status = client.get("/api/v2/knowledge/status")
        assert k_status.json()["model_configured"] is False
        assert k_status.json()["rag_engine"]["active_backend"] == "local"
        _assert_no_secrets(k_status)

        probe = client.post("/api/v2/knowledge/embedding/test")
        assert probe.status_code == 200
        assert probe.json()["provider"] == "local"
        assert "SiliconFlow" not in probe.json()["message"]
        assert "RENT_RAG_EMBEDDING_PROVIDER" not in probe.json()["message"]
        assert "SILICONFLOW_API_KEY" not in probe.json()["message"]
        _assert_no_secrets(probe)

        search = client.post(
            f"/api/workspaces/{ws_id}/knowledge/search",
            json={"question": "北京押金上限"},
        )
        assert search.status_code == 200
        assert search.json()["embedding_backend"] == "local"
        assert search.json()["synthesis_available"] is False
        _assert_no_secrets(search)

        ans = client.post(
            f"/api/workspaces/{ws_id}/knowledge/answer",
            json={"question": "北京押金上限"},
        )
        assert ans.status_code == 200
        assert ans.json()["synthesis_status"] == "model_not_configured"
        assert ans.json()["message"] == NO_MODEL_SYNTHESIS_MESSAGE
        assert ans.json()["embedding_backend"] == "local"

        sess = client.post(f"/api/workspaces/{ws_id}/sessions", json={}).json()
        blocked = client.post(
            f"/api/workspaces/{ws_id}/sessions/{sess['id']}/messages",
            json={
                "client_request_id": "req_off",
                "history_generation": 0,
                "text": "hi",
            },
        )
        assert blocked.status_code == 503
        assert blocked.json()["detail"]["code"] == "model_not_configured"
        assert recorder.urls() == []

    # 2. chat=on, vector=off (legacy SiliconFlow/RAG env MUST NOT enable online vectors)
    env_on_off = tmp_path / "on_off.env"
    store_on_off = ModelPreferencesStore(env_on_off)
    store_on_off.save_chat(_chat_payload())
    with _client(_make_app(tmp_path, store_on_off)) as client:
        ws_id, _ = _seed_workspace_and_doc(client)
        assert client.get("/api/v2/status").json()["model_configured"] is True
        k_status = client.get("/api/v2/knowledge/status")
        assert k_status.json()["rag_engine"]["active_backend"] == "local"
        probe = client.post("/api/v2/knowledge/embedding/test")
        assert probe.json()["provider"] == "local"
        assert "SiliconFlow" not in probe.json()["message"]
        assert "RENT_RAG_EMBEDDING_PROVIDER" not in probe.json()["message"]

        ans = client.post(
            f"/api/workspaces/{ws_id}/knowledge/answer",
            json={"question": "北京押金上限"},
        )
        assert ans.status_code == 200
        assert ans.json()["synthesis_status"] == "generated"
        assert ans.json()["embedding_backend"] == "local"
        assert "chat-a(model-a)" in ans.json()["answer"]
        _assert_no_secrets(ans)
        assert FAKE_LEGACY_RAG_URL not in recorder.urls()
        assert recorder.count_for(f"{FAKE_CHAT_A_URL}/chat/completions") == 1
        assert recorder.auths_for(f"{FAKE_CHAT_A_URL}/chat/completions") == [
            f"Bearer {FAKE_CHAT_A_KEY}"
        ]
        assert all("vec-" not in url and "legacy" not in url for url in recorder.urls())

    # 3. chat=off, vector=on (with rerank) — MUST NOT call unconfigured chat as local-only
    recorder.requests.clear()
    env_off_on = tmp_path / "off_on.env"
    store_off_on = ModelPreferencesStore(env_off_on)
    store_off_on.save_vector(
        _vector_payload(rerank_url=FAKE_RERANK_A_URL, rerank_model="BAAI/bge-reranker")
    )
    with _client(_make_app(tmp_path, store_off_on)) as client:
        ws_id, _ = _seed_workspace_and_doc(client)
        assert client.get("/api/v2/status").json()["model_configured"] is False
        k_status = client.get("/api/v2/knowledge/status")
        assert k_status.json()["model_configured"] is False
        assert k_status.json()["rag_engine"]["active_backend"] == "siliconflow"
        assert k_status.json()["rag_engine"]["rerank_enabled"] is True

        probe = client.post("/api/v2/knowledge/embedding/test")
        assert probe.status_code == 200
        assert probe.json()["status"] == "ok"
        assert probe.json()["rerank_ok"] is True
        assert "SiliconFlow" not in probe.json()["message"]
        _assert_no_secrets(probe)
        assert recorder.count_for(FAKE_VEC_A_URL) == 1
        assert recorder.count_for(FAKE_RERANK_A_URL) == 1
        assert recorder.auths_for(FAKE_VEC_A_URL) == [f"Bearer {FAKE_VEC_A_KEY}"]

        ans = client.post(
            f"/api/workspaces/{ws_id}/knowledge/answer",
            json={"question": "北京押金上限"},
        )
        assert ans.status_code == 200
        body = ans.json()
        assert body["synthesis_available"] is False
        assert body["synthesis_status"] == "model_not_configured"
        assert body["embedding_backend"] == "siliconflow"
        assert "本地检索" not in (body["message"] or "")
        assert "在线向量" in (body["message"] or "")
        _assert_no_secrets(ans)
        assert all("chat-" not in url for url in recorder.urls())

    # 4. chat=on, vector=on
    recorder.requests.clear()
    env_on_on = tmp_path / "on_on.env"
    store_on_on = ModelPreferencesStore(env_on_on)
    store_on_on.save_chat(
        _chat_payload(url=FAKE_CHAT_B_URL, model="model-b", api_key=FAKE_CHAT_B_KEY)
    )
    store_on_on.save_vector(
        _vector_payload(rerank_url=FAKE_RERANK_A_URL, rerank_model="BAAI/bge-reranker")
    )
    with _client(_make_app(tmp_path, store_on_on)) as client:
        ws_id, _ = _seed_workspace_and_doc(client)
        ans = client.post(
            f"/api/workspaces/{ws_id}/knowledge/answer",
            json={"question": "北京押金上限"},
        )
        assert ans.status_code == 200
        assert ans.json()["synthesis_status"] == "generated"
        assert ans.json()["embedding_backend"] == "siliconflow"
        assert "chat-b(model-b)" in ans.json()["answer"]
        _assert_no_secrets(ans)
        assert recorder.count_for(FAKE_VEC_A_URL) >= 1
        assert recorder.count_for(f"{FAKE_CHAT_B_URL}/chat/completions") == 1
        assert recorder.auths_for(f"{FAKE_CHAT_B_URL}/chat/completions") == [
            f"Bearer {FAKE_CHAT_B_KEY}"
        ]


def test_chat_latched_at_startup_even_when_first_request_is_put(
    tmp_path: Path,
    _isolate_env_and_mock_network: _MockNetworkRecorder,
) -> None:
    recorder = _isolate_env_and_mock_network
    env_path = tmp_path / "chat_latch.env"
    store = ModelPreferencesStore(env_path)

    # First boot: chat is OFF; VERY FIRST request is PUT enabling chat A.
    with _client(_make_app(tmp_path, store)) as client:
        put_resp = client.put(
            "/api/v2/model-settings/chat",
            json=_chat_payload(),
            headers=WRITE_HEADERS,
        )
        assert put_resp.status_code == 200
        assert put_resp.json()["chat_enabled"] is True
        assert put_resp.json()["restart_required"] is True
        _assert_no_secrets(put_resp)

        # Active kernel MUST stay unconfigured until restart.
        assert client.get("/api/v2/status").json()["model_configured"] is False
        assert client.get("/api/v2/model-config").json()["model_configured"] is False
        sess = client.post("/api/workspaces/default/sessions", json={}).json()
        blocked = client.post(
            f"/api/workspaces/default/sessions/{sess['id']}/messages",
            json={
                "client_request_id": "req_latch",
                "history_generation": 0,
                "text": "你好",
            },
        )
        assert blocked.status_code == 503
        assert recorder.urls() == []

    # Second boot: chat A is now active; VERY FIRST request is PUT switching to chat B.
    store_boot2 = ModelPreferencesStore(env_path)
    with _client(_make_app(tmp_path, store_boot2)) as client:
        put_resp = client.put(
            "/api/v2/model-settings/chat",
            json=_chat_payload(
                url=FAKE_CHAT_B_URL, model="model-b", api_key=FAKE_CHAT_B_KEY
            ),
            headers=WRITE_HEADERS,
        )
        assert put_resp.status_code == 200
        assert put_resp.json()["restart_required"] is True
        _assert_no_secrets(put_resp)

        cfg = client.get("/api/v2/model-config")
        assert cfg.json()["model_name"] == "model-a"
        _assert_no_secrets(cfg)
        sess = client.post("/api/workspaces/default/sessions", json={}).json()
        sent = client.post(
            f"/api/workspaces/default/sessions/{sess['id']}/messages",
            json={
                "client_request_id": "req_a",
                "history_generation": 0,
                "text": "你好",
            },
        )
        assert sent.status_code == 202
        final_view = _wait_task_done(client, "default", sess["id"])
        assert "chat-a(model-a)" in final_view["messages"][-1]["content"][0]["text"]
        assert recorder.count_for(f"{FAKE_CHAT_B_URL}/chat/completions") == 0

    # Third boot: chat B is active; disabling takes effect only after restart.
    store_boot3 = ModelPreferencesStore(env_path)
    with _client(_make_app(tmp_path, store_boot3)) as client:
        assert client.get("/api/v2/model-settings").json()["restart_required"] is False
        assert client.get("/api/v2/model-config").json()["model_name"] == "model-b"
        off = client.put(
            "/api/v2/model-settings/chat",
            json={"enabled": False},
            headers=WRITE_HEADERS,
        )
        assert off.status_code == 200
        assert off.json()["chat_enabled"] is False
        assert off.json()["restart_required"] is True
        assert client.get("/api/v2/status").json()["model_configured"] is True

    store_boot4 = ModelPreferencesStore(env_path)
    with _client(_make_app(tmp_path, store_boot4)) as client:
        assert client.get("/api/v2/status").json()["model_configured"] is False
        assert client.get("/api/v2/model-settings").json()["restart_required"] is False


def test_vector_toggle_applies_immediately_after_kernel_and_tool_init_without_deadlock(
    tmp_path: Path,
    _isolate_env_and_mock_network: _MockNetworkRecorder,
) -> None:
    recorder = _isolate_env_and_mock_network
    env_path = tmp_path / "vec_live.env"
    ModelPreferencesStore(env_path).save_chat(_chat_payload())
    store = ModelPreferencesStore(env_path)

    with _client(_make_app(tmp_path, store)) as client:
        ws_id, _ = _seed_workspace_and_doc(client)
        # Fully initialize kernel, tool registry, and knowledge service while vector is OFF.
        assert client.get("/api/v2/status").json()["model_configured"] is True
        s0 = client.post(
            f"/api/workspaces/{ws_id}/knowledge/search",
            json={"question": "北京押金上限"},
        )
        assert s0.json()["embedding_backend"] == "local"
        sess = client.post(f"/api/workspaces/{ws_id}/sessions", json={}).json()
        recorder.trigger_next_knowledge = True
        sent0 = client.post(
            f"/api/workspaces/{ws_id}/sessions/{sess['id']}/messages",
            json={
                "client_request_id": "req_k_local",
                "history_generation": 0,
                "text": "查押金",
            },
        )
        assert sent0.status_code == 202
        snap0 = _wait_task_done(client, ws_id, sess["id"])
        tools0 = [m for m in snap0["messages"] if m["role"] == "tool_result"]
        assert len(tools0) == 1
        assert tools0[0]["details"]["embedding_backend"] == "local"
        assert recorder.count_for(FAKE_VEC_A_URL) == 0

        # Enable vector online live (without restart).
        on = client.put(
            "/api/v2/model-settings/vector",
            json=_vector_payload(
                rerank_url=FAKE_RERANK_A_URL, rerank_model="BAAI/bge-reranker"
            ),
            headers=WRITE_HEADERS,
        )
        assert on.status_code == 200
        assert on.json()["vector_enabled"] is True
        assert on.json()["restart_required"] is False
        _assert_no_secrets(on)

        assert (
            client.get("/api/v2/knowledge/status").json()["rag_engine"][
                "active_backend"
            ]
            == "siliconflow"
        )
        probe_on = client.post("/api/v2/knowledge/embedding/test")
        assert probe_on.json()["status"] == "ok"
        assert "SiliconFlow" not in probe_on.json()["message"]

        s1 = client.post(
            f"/api/workspaces/{ws_id}/knowledge/search",
            json={"question": "北京押金上限"},
        )
        assert s1.json()["embedding_backend"] == "siliconflow"

        # Already-initialized AgentKernel tool registry MUST immediately use online vector.
        recorder.trigger_next_knowledge = True
        sent1 = client.post(
            f"/api/workspaces/{ws_id}/sessions/{sess['id']}/messages",
            json={
                "client_request_id": "req_k_online",
                "history_generation": snap0["history_generation"],
                "text": "再查押金",
            },
        )
        assert sent1.status_code == 202
        snap1 = _wait_task_done(client, ws_id, sess["id"])
        tools1 = [m for m in snap1["messages"] if m["role"] == "tool_result"]
        assert len(tools1) == 2
        assert tools1[-1]["details"]["embedding_backend"] == "siliconflow"
        assert recorder.count_for(FAKE_VEC_A_URL) >= 3

        # Disable vector live; ZERO new outbound calls to vec-a or rerank-a across all paths.
        off = client.put(
            "/api/v2/model-settings/vector",
            json={"enabled": False},
            headers=WRITE_HEADERS,
        )
        assert off.status_code == 200
        assert off.json()["vector_enabled"] is False
        vec_count_after_off = recorder.count_for(FAKE_VEC_A_URL)
        rerank_count_after_off = recorder.count_for(FAKE_RERANK_A_URL)

        assert (
            client.get("/api/v2/knowledge/status").json()["rag_engine"][
                "active_backend"
            ]
            == "local"
        )
        probe_off = client.post("/api/v2/knowledge/embedding/test")
        assert probe_off.json()["provider"] == "local"
        assert "SiliconFlow" not in probe_off.json()["message"]
        assert "RENT_RAG_EMBEDDING_PROVIDER" not in probe_off.json()["message"]

        s2 = client.post(
            f"/api/workspaces/{ws_id}/knowledge/search",
            json={"question": "北京押金上限"},
        )
        assert s2.json()["embedding_backend"] == "local"

        a2 = client.post(
            f"/api/workspaces/{ws_id}/knowledge/answer",
            json={"question": "北京押金上限"},
        )
        assert a2.json()["embedding_backend"] == "local"

        recorder.trigger_next_knowledge = True
        sent2 = client.post(
            f"/api/workspaces/{ws_id}/sessions/{sess['id']}/messages",
            json={
                "client_request_id": "req_k_local_again",
                "history_generation": snap1["history_generation"],
                "text": "停用后再查押金",
            },
        )
        assert sent2.status_code == 202
        snap2 = _wait_task_done(client, ws_id, sess["id"])
        tools2 = [m for m in snap2["messages"] if m["role"] == "tool_result"]
        assert len(tools2) == 3
        assert tools2[-1]["details"]["embedding_backend"] == "local"

        assert recorder.count_for(FAKE_VEC_A_URL) == vec_count_after_off
        assert recorder.count_for(FAKE_RERANK_A_URL) == rerank_count_after_off

        # Concurrent toggle + status + search stress check (verifies no deadlock).
        def _toggle(idx: int) -> int:
            payload: dict[str, object] = (
                _vector_payload() if idx % 2 == 0 else {"enabled": False}
            )
            return client.put(
                "/api/v2/model-settings/vector",
                json=payload,
                headers=WRITE_HEADERS,
            ).status_code

        def _read(idx: int) -> int:
            if idx % 2 == 0:
                return client.get("/api/v2/knowledge/status").status_code
            return client.post(
                f"/api/workspaces/{ws_id}/knowledge/search",
                json={"question": "北京押金上限"},
            ).status_code

        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(_toggle, i) for i in range(6)] + [
                pool.submit(_read, i) for i in range(6)
            ]
            assert all(f.result(timeout=30) == 200 for f in futures)


def test_vector_endpoint_change_same_model_keeps_separate_indexes_and_cleans_v2_slug(
    tmp_path: Path,
    _isolate_env_and_mock_network: _MockNetworkRecorder,
) -> None:
    recorder = _isolate_env_and_mock_network
    env_path = tmp_path / "vec_endpoints.env"
    store = ModelPreferencesStore(env_path)
    chroma_dir = tmp_path / "chroma_v2"

    with _client(_make_app(tmp_path, store)) as client:
        ws_id, _ = _seed_workspace_and_doc(client)
        # Endpoint A with BAAI/bge-m3 (4 dims).
        assert (
            client.put(
                "/api/v2/model-settings/vector",
                json=_vector_payload(
                    url=FAKE_VEC_A_URL, model="BAAI/bge-m3", api_key=FAKE_VEC_A_KEY
                ),
                headers=WRITE_HEADERS,
            ).status_code
            == 200
        )
        r_a = client.post(
            f"/api/workspaces/{ws_id}/knowledge/search",
            json={"question": "北京押金上限"},
        )
        assert r_a.status_code == 200
        assert r_a.json()["embedding_backend"] == "siliconflow"

        with vector_store.index_client(str(chroma_dir)) as cc:
            names_a = sorted(c.name for c in cc.list_collections())

        # Endpoint B with IDENTICAL model name BAAI/bge-m3 (6 dims) and different key.
        assert (
            client.put(
                "/api/v2/model-settings/vector",
                json=_vector_payload(
                    url=FAKE_VEC_B_URL, model="BAAI/bge-m3", api_key=FAKE_VEC_B_KEY
                ),
                headers=WRITE_HEADERS,
            ).status_code
            == 200
        )
        r_b = client.post(
            f"/api/workspaces/{ws_id}/knowledge/search",
            json={"question": "北京押金上限"},
        )
        assert r_b.status_code == 200
        assert r_b.json()["embedding_backend"] == "siliconflow"
        assert recorder.auths_for(FAKE_VEC_B_URL) == [
            f"Bearer {FAKE_VEC_B_KEY}"
        ] * recorder.count_for(FAKE_VEC_B_URL)

        with vector_store.index_client(str(chroma_dir)) as cc:
            names_b = sorted(c.name for c in cc.list_collections())
            # Both endpoint A (4-dim) and endpoint B (6-dim) collections must coexist separately!
            online_rental = [n for n in names_b if n.startswith("rental-ep-")]
            online_ws = [n for n in names_b if n.startswith("ws-docs-ep-")]
            assert len(online_rental) == 2
            assert len(online_ws) == 2
            dims = sorted(
                cc.get_collection(n, embedding_function=None).metadata["dimensions"]
                for n in online_rental
            )
            assert dims == [4, 6]
        assert set(names_a).issubset(set(names_b))

        # Model starting with "v2-" must not break ws-docs-*-v2-{workspace_id} cleanup.
        assert (
            client.put(
                "/api/v2/model-settings/vector",
                json=_vector_payload(
                    url=FAKE_VEC_B_URL, model="v2-embed-demo", api_key=FAKE_VEC_B_KEY
                ),
                headers=WRITE_HEADERS,
            ).status_code
            == 200
        )
        assert (
            client.post(
                f"/api/workspaces/{ws_id}/knowledge/search",
                json={"question": "北京押金上限"},
            ).status_code
            == 200
        )
        with vector_store.index_client(str(chroma_dir)) as cc:
            ws_cols_before = [
                c.name for c in cc.list_collections() if c.name.startswith("ws-docs-")
            ]
            assert any("v_2-embed-demo" in n for n in ws_cols_before)
        assert client.delete(f"/api/workspaces/{ws_id}").status_code == 200
        with vector_store.index_client(str(chroma_dir)) as cc:
            ws_cols_after = [
                c.name
                for c in cc.list_collections()
                if c.name.startswith("ws-docs-") and c.name.endswith(ws_id)
            ]
            assert ws_cols_after == []


def test_online_vector_failure_fallback_and_secret_redaction(
    tmp_path: Path,
    _isolate_env_and_mock_network: _MockNetworkRecorder,
) -> None:
    recorder = _isolate_env_and_mock_network
    recorder.vec_a_status = 503
    recorder.error_echo_secret = FAKE_VEC_A_KEY
    env_path = tmp_path / "vec_fail.env"
    store = ModelPreferencesStore(env_path)
    store.save_vector(_vector_payload())

    with _client(_make_app(tmp_path, store)) as client:
        ws_id, _ = _seed_workspace_and_doc(client)
        probe = client.post("/api/v2/knowledge/embedding/test")
        assert probe.status_code == 200
        assert probe.json()["status"] == "error"
        assert "SiliconFlow" not in probe.json()["message"]
        assert "在线向量服务测试失败" in probe.json()["message"]
        _assert_no_secrets(probe)

        search = client.post(
            f"/api/workspaces/{ws_id}/knowledge/search",
            json={"question": "北京押金上限"},
        )
        assert search.status_code == 200
        assert search.json()["embedding_backend"] == "local"
        assert search.json()["evidence"]
        _assert_no_secrets(search)

        # Invalid PUT request body must never echo key.
        bad = client.put(
            "/api/v2/model-settings/vector",
            json={
                "enabled": True,
                "url": "http://evil.example/v1",
                "model": "m",
                "api_key": FAKE_VEC_B_KEY,
                "consent": True,
            },
            headers=WRITE_HEADERS,
        )
        assert bad.status_code == 422
        _assert_no_secrets(bad, "evil.example")


def test_v1_isolation_and_explicit_offline_injection_preserved(
    tmp_path: Path,
    _isolate_env_and_mock_network: _MockNetworkRecorder,
) -> None:
    recorder = _isolate_env_and_mock_network
    # 1. V1 EmbeddingClient default space key stays unchanged.
    v1_client = embeddings.EmbeddingClient(
        embeddings.RagEmbeddingSettings(
            _env_file=None,
            embedding_provider="siliconflow",
            embedding_url=FAKE_VEC_A_URL,
            embedding_model="BAAI/bge-m3",
            embedding_api_key=SecretStr(FAKE_VEC_A_KEY),
            rerank_enabled=False,
        )
    )
    _, space = v1_client.embed_texts(["测试"], allow_online=True)
    assert space == "sf-baai-bge-m3"
    _, ep_space = v1_client.with_endpoint_space().embed_texts(
        ["测试"], allow_online=True
    )
    assert ep_space.startswith("ep-baai-bge-m3-")
    assert ep_space != space

    # 2. Explicit model_provider=None and allow_online_embeddings=False override store.
    env_path = tmp_path / "override.env"
    store = ModelPreferencesStore(env_path)
    store.save_chat(_chat_payload())
    store.save_vector(_vector_payload())
    recorder.requests.clear()

    with _client(
        _make_app(
            tmp_path,
            store,
            use_default_provider=False,
            model_provider=None,
            allow_online_embeddings=False,
        )
    ) as client:
        assert client.get("/api/v2/status").json()["model_configured"] is False
        assert (
            client.post("/api/v2/knowledge/embedding/test").json()["provider"]
            == "local"
        )
        ws_id, _ = _seed_workspace_and_doc(client)
        assert (
            client.post(
                f"/api/workspaces/{ws_id}/knowledge/search",
                json={"question": "北京押金上限"},
            ).json()["embedding_backend"]
            == "local"
        )
        assert recorder.urls() == []

    # 3. V2 app refuses a V1 SQLite DB even when model_preferences is provided.
    v1_db = tmp_path / "v1_trap.db"
    with closing(sqlite3.connect(v1_db)) as conn:
        conn.execute(
            "CREATE TABLE agent_sessions (id TEXT PRIMARY KEY, summary TEXT NOT NULL)"
        )
        conn.commit()
    v1_app = create_v2_app(
        db_settings=V2DatabaseSettings(_env_file=None, sqlite_path=str(v1_db)),
        vector_settings=V2VectorSettings(
            _env_file=None, chroma_path=str(tmp_path / "chroma_v1_trap")
        ),
        model_preferences=store,
        platform_search=_DisabledPlatformSearch(),
    )
    with (
        use_database_settings(
            V2DatabaseSettings(
                _env_file=None, sqlite_path=str(tmp_path / "other.db")
            ).to_database_settings(),
            reject_v1=True,
        ),
        pytest.raises(Exception, match="V1"),
        _client(v1_app),
    ):
        pass
