"""Tests for V2 local model preferences store and HTTP router (isolated temp .env)."""

from __future__ import annotations

import json
import logging
import os
import stat
from collections.abc import Iterator
from pathlib import Path
from threading import Barrier, Thread
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.api.v2_model_settings import (
    MAX_SETTINGS_BODY_BYTES,
    SETTINGS_CUSTOM_HEADER,
    SETTINGS_CUSTOM_HEADER_VALUE,
    create_v2_model_settings_router,
)
from app.integrations.embeddings import EmbeddingClient
from app.rental_agent.model_config import V2ModelSettings
from app.rental_agent.model_preferences import (
    ModelPreferencesIOError,
    ModelPreferencesLinkError,
    ModelPreferencesStore,
)

FAKE_CHAT_KEY = "fake-chat-secret-999111"
FAKE_VECTOR_KEY = "fake-vector-secret-888222"
FAKE_LEGACY_KEY = "fake-legacy-secret-777333"
FAKE_SILICONFLOW_ENV_KEY = "fake-env-siliconflow-666444"
WRITE_HEADERS = {SETTINGS_CUSTOM_HEADER: SETTINGS_CUSTOM_HEADER_VALUE}
BASE_URL = "http://127.0.0.1:8081"


@pytest.fixture(autouse=True)
def _isolate_env_and_block_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if name.startswith(
            (
                "RENT_AGENT_",
                "RENT_RAG_",
                "RENT_V2_CHAT_",
                "RENT_V2_VECTOR_",
                "RENT_V2_RERANK_",
            )
        ) or name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "SILICONFLOW_API_KEY"):
            monkeypatch.delenv(name, raising=False)

    def _forbid_network(*_args: object, **_kwargs: object) -> None:
        raise AssertionError(
            "Outbound network call is forbidden in model settings tests"
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _forbid_network)
    monkeypatch.setattr(
        httpx.AsyncHTTPTransport, "handle_async_request", _forbid_network
    )
    yield


def _build_client(
    env_path: Path,
    *,
    base_url: str = BASE_URL,
    client: tuple[str, int] = ("127.0.0.1", 50000),
) -> tuple[TestClient, ModelPreferencesStore, list[EmbeddingClient]]:
    store = ModelPreferencesStore(env_path)
    switched_clients: list[EmbeddingClient] = []
    app = FastAPI()
    app.include_router(
        create_v2_model_settings_router(
            store,
            on_vector_updated=switched_clients.append,
        )
    )
    return TestClient(app, base_url=base_url, client=client), store, switched_clients


def _assert_no_store_and_redacted(response: httpx.Response, *secrets: str) -> None:
    assert response.headers.get("cache-control") == "no-store"
    assert response.headers.get("x-content-type-options") == "nosniff"
    body = response.text
    for secret in secrets:
        if secret:
            assert secret not in body
            for header_val in response.headers.values():
                assert secret not in header_val


def _valid_chat_payload(
    *,
    provider: str = "openai",
    url: str = "https://api.example.test/v1",
    model: str = "gpt-test-1",
    api_key: str = FAKE_CHAT_KEY,
) -> dict[str, object]:
    return {
        "enabled": True,
        "provider": provider,
        "url": url,
        "model": model,
        "api_key": api_key,
    }


def _valid_vector_payload(
    *,
    url: str = "https://vec.example.test/v1/embeddings",
    model: str = "BAAI/bge-m3",
    api_key: str = FAKE_VECTOR_KEY,
    consent: bool = True,
    rerank_url: str | None = None,
    rerank_model: str | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "enabled": True,
        "url": url,
        "model": model,
        "api_key": api_key,
        "consent": consent,
    }
    if rerank_url is not None:
        payload["rerank_url"] = rerank_url
    if rerank_model is not None:
        payload["rerank_model"] = rerank_model
    return payload


def test_default_status_missing_env_is_unset_and_local(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    client, store, switched = _build_client(env_path)

    resp = client.get("/api/v2/model-settings")
    assert resp.status_code == 200
    assert resp.json() == {
        "chat_enabled": None,
        "vector_enabled": False,
        "rerank_enabled": False,
        "restart_required": False,
    }
    _assert_no_store_and_redacted(resp)
    assert not env_path.exists()
    assert switched == []

    rag = store.build_rag_settings()
    assert rag.embedding_provider == "local"
    assert rag.embedding_api_key is None
    assert rag.rerank_enabled is False


def test_save_chat_preserves_other_lines_comments_crlf_and_sets_restart_required(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    env_path = tmp_path / ".env"
    original = (
        "# Top comment keep verbatim\r\n"
        "RENT_AGENT_MODE=demo\r\n"
        f"RENT_AGENT_MODEL_KEY='{FAKE_LEGACY_KEY}'\r\n"
        "\r\n"
        "export RENT_DB_NAME=rent_agent # inline comment\r\n"
        "MALFORMED_LINE_KEEP_ME\r\n"
        "RENT_V2_CHAT_API_KEY='stale-dup-1'\r\n"
        "RENT_V2_CHAT_API_KEY='stale-dup-2'\r\n"
        "# Tail comment without newline"
    )
    env_path.write_bytes(original.encode("utf-8"))
    client, store, _ = _build_client(env_path)

    with caplog.at_level(logging.DEBUG):
        resp = client.put(
            "/api/v2/model-settings/chat",
            json=_valid_chat_payload(provider="anthropic", model="claude-test-1"),
            headers=WRITE_HEADERS,
        )
    assert resp.status_code == 200
    assert resp.json() == {
        "chat_enabled": True,
        "vector_enabled": False,
        "rerank_enabled": False,
        "restart_required": True,
    }
    _assert_no_store_and_redacted(
        resp, FAKE_CHAT_KEY, FAKE_LEGACY_KEY, "api.example.test"
    )
    assert FAKE_CHAT_KEY not in caplog.text

    content = env_path.read_bytes().decode("utf-8")
    assert "# Top comment keep verbatim\r\n" in content
    assert "RENT_AGENT_MODE=demo\r\n" in content
    assert f"RENT_AGENT_MODEL_KEY='{FAKE_LEGACY_KEY}'\r\n" in content
    assert "export RENT_DB_NAME=rent_agent # inline comment\r\n" in content
    assert "MALFORMED_LINE_KEEP_ME\r\n" in content
    assert "# Tail comment without newline" in content
    assert "stale-dup-1" not in content
    assert "stale-dup-2" not in content
    assert content.count("RENT_V2_CHAT_API_KEY=") == 1

    # Applying chat overrides legacy base settings while keeping non-credential fields.
    base = V2ModelSettings(
        _env_file=None,
        model_provider="responses",
        model_url="https://legacy.example.test/v1",
        model_name="legacy-model",
        model_key=SecretStr(FAKE_LEGACY_KEY),
        model_supports_vision=False,
        model_timeout_seconds=33.0,
        local_trace=True,
        context_tokens=64000,
        output_tokens=2048,
    )
    applied = store.apply_chat_settings(base)
    assert applied.is_configured is True
    assert applied.model_provider == "anthropic"
    assert applied.resolved_base_url == "https://api.example.test/v1"
    assert applied.model_name == "claude-test-1"
    assert applied.resolved_api_key == FAKE_CHAT_KEY
    assert applied.model_supports_vision is False
    assert applied.model_timeout_seconds == 33.0
    assert applied.local_trace is True
    assert applied.context_tokens == 64000
    assert applied.output_tokens == 2048

    # Updating URL without supplying a new API key must fail and keep previous config.
    no_reuse = client.put(
        "/api/v2/model-settings/chat",
        json={
            "enabled": True,
            "provider": "anthropic",
            "url": "https://other-host.example.test/v1",
            "model": "claude-test-1",
        },
        headers=WRITE_HEADERS,
    )
    assert no_reuse.status_code == 422
    _assert_no_store_and_redacted(no_reuse, "other-host.example.test", FAKE_CHAT_KEY)
    assert (
        store.apply_chat_settings(base).resolved_base_url
        == "https://api.example.test/v1"
    )

    # A new store instance simulates restart: restart_required resets to False.
    restarted_store = ModelPreferencesStore(env_path)
    assert restarted_store.status().model_dump() == {
        "chat_enabled": True,
        "vector_enabled": False,
        "rerank_enabled": False,
        "restart_required": False,
    }


def test_chat_default_provider_is_responses_and_disable_overrides_legacy_env_file(
    tmp_path: Path,
) -> None:
    env_path = tmp_path / ".env"
    legacy_key_file = tmp_path / "legacy.env"
    legacy_key_file.write_text(
        f"OPENAI_API_KEY={FAKE_LEGACY_KEY}\nOPENAI_MODEL=legacy-gpt\n",
        encoding="utf-8",
    )
    base = V2ModelSettings(
        _env_file=None,
        model_provider="openai",
        model_url="https://legacy.example.test/v1",
        model_name="legacy-model",
        model_key=SecretStr(FAKE_LEGACY_KEY),
        model_env_file=str(legacy_key_file),
        context_tokens=48000,
        output_tokens=1500,
    )
    client, store, _ = _build_client(env_path)

    # Unset inherits base unchanged.
    assert store.apply_chat_settings(base) is base

    # Omitted provider defaults to responses.
    payload = {
        "enabled": True,
        "url": "http://127.0.0.1:11434/v1",
        "model": "local-model",
        "api_key": FAKE_CHAT_KEY,
    }
    resp = client.put(
        "/api/v2/model-settings/chat", json=payload, headers=WRITE_HEADERS
    )
    assert resp.status_code == 200
    assert store.apply_chat_settings(base).model_provider == "responses"

    # Explicit disable clears stored secret keys and blocks legacy fallback/model_env_file.
    disable_resp = client.put(
        "/api/v2/model-settings/chat",
        json={"enabled": False},
        headers=WRITE_HEADERS,
    )
    assert disable_resp.status_code == 200
    assert disable_resp.json() == {
        "chat_enabled": False,
        "vector_enabled": False,
        "rerank_enabled": False,
        "restart_required": True,
    }
    disk_text = env_path.read_text(encoding="utf-8")
    assert "RENT_V2_CHAT_ENABLED='false'" in disk_text
    assert FAKE_CHAT_KEY not in disk_text
    assert "RENT_V2_CHAT_URL=" not in disk_text
    assert "RENT_V2_CHAT_MODEL=" not in disk_text
    assert "RENT_V2_CHAT_API_KEY=" not in disk_text
    assert "RENT_V2_CHAT_PROVIDER=" not in disk_text

    disabled = store.apply_chat_settings(base)
    assert disabled.is_configured is False
    assert disabled.resolved_api_key == ""
    assert disabled.model_name == ""
    assert disabled.model_env_file is None
    assert disabled.to_provider_config() is None
    assert disabled.context_tokens == 48000
    assert disabled.output_tokens == 1500


def test_vector_save_rerank_group_replace_env_isolation_and_callback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SILICONFLOW_API_KEY", FAKE_SILICONFLOW_ENV_KEY)
    monkeypatch.setenv("RENT_RAG_EMBEDDING_PROVIDER", "siliconflow")
    monkeypatch.setenv(
        "RENT_RAG_EMBEDDING_URL", "https://should-not-leak.example/v1/embeddings"
    )
    monkeypatch.setenv("RENT_RAG_RERANK_ENABLED", "true")

    env_path = tmp_path / ".env"
    client, store, switched = _build_client(env_path)

    # Even with global SILICONFLOW_API_KEY & RENT_RAG_* set, store defaults to local.
    initial_rag = store.build_rag_settings()
    assert initial_rag.embedding_provider == "local"
    assert initial_rag.embedding_api_key is None
    assert initial_rag.rerank_enabled is False

    # Enable with same-origin rerank.
    resp = client.put(
        "/api/v2/model-settings/vector",
        json=_valid_vector_payload(
            url="https://vec.example.test:443/v1/embeddings",
            rerank_url="https://vec.example.test/v1/rerank",
            rerank_model="BAAI/bge-reranker-v2-m3",
        ),
        headers=WRITE_HEADERS,
    )
    assert resp.status_code == 200
    assert resp.json() == {
        "chat_enabled": None,
        "vector_enabled": True,
        "rerank_enabled": True,
        "restart_required": False,
    }
    _assert_no_store_and_redacted(resp, FAKE_VECTOR_KEY, FAKE_SILICONFLOW_ENV_KEY)
    assert len(switched) == 1
    first_info = switched[0].status_info()
    assert first_info.active_backend == "siliconflow"
    assert first_info.rerank_enabled is True
    assert first_info.rerank_model == "BAAI/bge-reranker-v2-m3"
    assert switched[0].settings.embedding_api_key is not None
    assert switched[0].settings.embedding_api_key.get_secret_value() == FAKE_VECTOR_KEY

    # Replace whole vector group without rerank -> clears old rerank keys.
    resp2 = client.put(
        "/api/v2/model-settings/vector",
        json=_valid_vector_payload(
            url="http://[::1]:8000/v1/embeddings",
            model="custom/embed-v2",
            api_key="fake-new-vec-key-123",
        ),
        headers=WRITE_HEADERS,
    )
    assert resp2.status_code == 200
    assert resp2.json() == {
        "chat_enabled": None,
        "vector_enabled": True,
        "rerank_enabled": False,
        "restart_required": False,
    }
    disk = env_path.read_text(encoding="utf-8")
    assert "RENT_V2_RERANK_URL=" not in disk
    assert "RENT_V2_RERANK_MODEL=" not in disk
    assert FAKE_VECTOR_KEY not in disk
    assert len(switched) == 2
    assert switched[1].settings.rerank_enabled is False
    assert switched[1].settings.embedding_url == "http://[::1]:8000/v1/embeddings"

    # Disable vector -> removes secrets and switches callback back to local.
    resp3 = client.put(
        "/api/v2/model-settings/vector",
        json={"enabled": False},
        headers=WRITE_HEADERS,
    )
    assert resp3.status_code == 200
    assert resp3.json() == {
        "chat_enabled": None,
        "vector_enabled": False,
        "rerank_enabled": False,
        "restart_required": False,
    }
    disk3 = env_path.read_text(encoding="utf-8")
    assert "RENT_V2_VECTOR_ENABLED='false'" in disk3
    assert "fake-new-vec-key-123" not in disk3
    assert len(switched) == 3
    off_info = switched[2].status_info()
    assert off_info.active_backend == "local"
    assert off_info.fallback_reason == "configured_local"
    assert off_info.rerank_enabled is False


def test_special_character_api_key_round_trips_without_interpolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEST_INTERP_VAR", "SHOULD_NOT_EXPAND")
    tricky_key = (
        r"""sk-a'b"c\d\'e$FOO${TEST_INTERP_VAR}#c;x=y!@%^&*()_+~ trailing""" + "\\"
    )
    env_path = tmp_path / ".env"
    client, store, switched = _build_client(env_path)

    resp_chat = client.put(
        "/api/v2/model-settings/chat",
        json=_valid_chat_payload(api_key=tricky_key),
        headers=WRITE_HEADERS,
    )
    assert resp_chat.status_code == 200
    _assert_no_store_and_redacted(resp_chat, tricky_key)

    resp_vec = client.put(
        "/api/v2/model-settings/vector",
        json=_valid_vector_payload(api_key=tricky_key),
        headers=WRITE_HEADERS,
    )
    assert resp_vec.status_code == 200
    _assert_no_store_and_redacted(resp_vec, tricky_key)

    base = V2ModelSettings(_env_file=None)
    assert store.apply_chat_settings(base).resolved_api_key == tricky_key
    assert switched[0].settings.embedding_api_key is not None
    assert switched[0].settings.embedding_api_key.get_secret_value() == tricky_key
    assert "SHOULD_NOT_EXPAND" not in env_path.read_text(encoding="utf-8")


def test_corrupted_env_entries_fail_closed_without_legacy_fallback(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text(
        "RENT_V2_CHAT_ENABLED='true'\n"
        "RENT_V2_CHAT_PROVIDER='openai'\n"
        "RENT_V2_CHAT_URL='http://evil.example.test/v1'\n"
        "RENT_V2_CHAT_MODEL='gpt-test'\n"
        f"RENT_V2_CHAT_API_KEY='{FAKE_CHAT_KEY}'\n"
        "RENT_V2_VECTOR_ENABLED='true'\n"
        "RENT_V2_VECTOR_CONSENT='false'\n"
        "RENT_V2_VECTOR_URL='https://vec.example.test/v1/embeddings'\n"
        "RENT_V2_VECTOR_MODEL='BAAI/bge-m3'\n"
        f"RENT_V2_VECTOR_API_KEY='{FAKE_VECTOR_KEY}'\n",
        encoding="utf-8",
    )
    base = V2ModelSettings(
        _env_file=None,
        model_provider="openai",
        model_url="https://legacy.example.test/v1",
        model_name="legacy-model",
        model_key=SecretStr(FAKE_LEGACY_KEY),
    )
    store = ModelPreferencesStore(env_path)
    with caplog.at_level(logging.WARNING):
        status = store.status()
        applied = store.apply_chat_settings(base)
        rag = store.build_rag_settings()

    assert status.chat_enabled is False
    assert status.vector_enabled is False
    assert status.rerank_enabled is False
    assert applied.is_configured is False
    assert applied.resolved_api_key == ""
    assert rag.embedding_provider == "local"
    assert rag.embedding_api_key is None
    assert FAKE_CHAT_KEY not in caplog.text
    assert FAKE_VECTOR_KEY not in caplog.text
    assert "evil.example.test" not in caplog.text


@pytest.mark.parametrize(
    ("kind", "payload", "expected_status", "secret_marker"),
    [
        ("other", {"enabled": False}, 404, "other"),
        (
            "chat",
            {"enabled": False, "url": "https://api.example.test/v1"},
            422,
            "api.example.test",
        ),
        ("chat", {"enabled": False, "api_key": FAKE_CHAT_KEY}, 422, FAKE_CHAT_KEY),
        ("vector", {"enabled": False, "consent": True}, 422, "consent"),
        (
            "chat",
            {
                "enabled": "true",
                "url": "https://api.example.test/v1",
                "model": "m",
                "api_key": FAKE_CHAT_KEY,
            },
            422,
            FAKE_CHAT_KEY,
        ),
        (
            "chat",
            {"enabled": True, "url": "https://api.example.test/v1", "model": "m"},
            422,
            "api.example.test",
        ),
        ("chat", _valid_chat_payload(api_key="   "), 422, "api.example.test"),
        ("chat", _valid_chat_payload(provider="gemini"), 422, FAKE_CHAT_KEY),
        (
            "chat",
            {**_valid_chat_payload(), "env_file": "D:/secret/.env"},
            422,
            "D:/secret/.env",
        ),
        ("chat", {**_valid_chat_payload(), "path": "../.env"}, 422, "../.env"),
        (
            "chat",
            {**_valid_chat_payload(), "context_tokens": 99999},
            422,
            FAKE_CHAT_KEY,
        ),
        ("chat", {**_valid_chat_payload(), "consent": True}, 422, FAKE_CHAT_KEY),
        (
            "vector",
            {**_valid_vector_payload(), "provider": "openai"},
            422,
            FAKE_VECTOR_KEY,
        ),
        ("vector", _valid_vector_payload(consent=False), 422, FAKE_VECTOR_KEY),
        (
            "vector",
            {k: v for k, v in _valid_vector_payload().items() if k != "consent"},
            422,
            FAKE_VECTOR_KEY,
        ),
        (
            "vector",
            _valid_vector_payload(rerank_url="https://vec.example.test/v1/rerank"),
            422,
            FAKE_VECTOR_KEY,
        ),
        (
            "vector",
            _valid_vector_payload(rerank_model="BAAI/bge-reranker-v2-m3"),
            422,
            FAKE_VECTOR_KEY,
        ),
        (
            "vector",
            _valid_vector_payload(
                url="https://vec.example.test/v1/embeddings",
                rerank_url="https://other.example.test/v1/rerank",
                rerank_model="BAAI/bge-reranker-v2-m3",
            ),
            422,
            "other.example.test",
        ),
        (
            "vector",
            _valid_vector_payload(
                url="http://localhost:8000/v1/embeddings",
                rerank_url="http://127.0.0.1:8000/v1/rerank",
                rerank_model="BAAI/bge-reranker-v2-m3",
            ),
            422,
            FAKE_VECTOR_KEY,
        ),
        (
            "vector",
            _valid_vector_payload(
                url="http://127.0.0.1:8000/v1/embeddings",
                rerank_url="http://127.0.0.1:8001/v1/rerank",
                rerank_model="BAAI/bge-reranker-v2-m3",
            ),
            422,
            FAKE_VECTOR_KEY,
        ),
        # URL safety checks
        (
            "chat",
            _valid_chat_payload(url="http://api.example.test/v1"),
            422,
            "api.example.test",
        ),
        (
            "chat",
            _valid_chat_payload(url="http://192.168.1.5:8000/v1"),
            422,
            "192.168.1.5",
        ),
        ("chat", _valid_chat_payload(url="http://0.0.0.0:8000/v1"), 422, "0.0.0.0"),
        (
            "chat",
            _valid_chat_payload(url="http://evil.localhost/v1"),
            422,
            "evil.localhost",
        ),
        ("chat", _valid_chat_payload(url="http://localhost./v1"), 422, "localhost."),
        (
            "chat",
            _valid_chat_payload(url="https://user:pass@api.example.test/v1"),
            422,
            "user:pass",
        ),
        (
            "chat",
            _valid_chat_payload(url="https://@api.example.test/v1"),
            422,
            "api.example.test",
        ),
        (
            "chat",
            _valid_chat_payload(url="https://api.example.test/v1?key=secret"),
            422,
            "key=secret",
        ),
        (
            "chat",
            _valid_chat_payload(url="https://api.example.test/v1?"),
            422,
            "api.example.test",
        ),
        (
            "chat",
            _valid_chat_payload(url="https://api.example.test/v1#frag"),
            422,
            "frag",
        ),
        (
            "chat",
            _valid_chat_payload(url="https://api.example.test/v1#"),
            422,
            "api.example.test",
        ),
        (
            "chat",
            _valid_chat_payload(url="https://api.example.test\\@127.0.0.1/v1"),
            422,
            "api.example.test",
        ),
        (
            "chat",
            _valid_chat_payload(url="https://api.example.test/v1\r\nX-Bad: 1"),
            422,
            "X-Bad",
        ),
        (
            "chat",
            _valid_chat_payload(url="https://api.example.test/v1/../secret"),
            422,
            "secret",
        ),
        (
            "chat",
            _valid_chat_payload(url="https://api.example.test:0/v1"),
            422,
            "api.example.test",
        ),
        (
            "chat",
            _valid_chat_payload(url="https://api.example.test:/v1"),
            422,
            "api.example.test",
        ),
        ("chat", _valid_chat_payload(url="ftp://api.example.test/v1"), 422, "ftp://"),
        # Model & key injection checks
        ("chat", _valid_chat_payload(model="bad model"), 422, "bad model"),
        ("chat", _valid_chat_payload(model="bad$model\nX=1"), 422, "bad$model"),
        ("chat", _valid_chat_payload(model="a" * 129), 422, "a" * 20),
        (
            "chat",
            _valid_chat_payload(api_key="sk-bad\nRENT_AGENT_MODE=evil"),
            422,
            "sk-bad",
        ),
        ("chat", _valid_chat_payload(api_key="sk-bad\r\nX-Injected: 1"), 422, "sk-bad"),
        ("chat", _valid_chat_payload(api_key="sk-bad\tkey"), 422, "sk-bad"),
        ("chat", _valid_chat_payload(api_key="sk-bad\x00key"), 422, "sk-bad"),
        ("chat", _valid_chat_payload(api_key="sk-中文密钥"), 422, "中文密钥"),
        ("chat", _valid_chat_payload(api_key="k" * 513), 422, "k" * 20),
    ],
)
def test_validation_rejects_and_never_echoes_raw_values(
    tmp_path: Path,
    kind: str,
    payload: dict[str, object],
    expected_status: int,
    secret_marker: str,
) -> None:
    env_path = tmp_path / ".env"
    client, _, switched = _build_client(env_path)
    resp = client.put(
        f"/api/v2/model-settings/{kind}",
        json=payload,
        headers=WRITE_HEADERS,
    )
    assert resp.status_code == expected_status
    _assert_no_store_and_redacted(resp, secret_marker, FAKE_CHAT_KEY, FAKE_VECTOR_KEY)
    assert not env_path.exists()
    assert switched == []


def test_size_limit_content_type_and_strict_json_parsing(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    client, _, _ = _build_client(env_path)

    # Wrong Content-Type
    resp_ct = client.put(
        "/api/v2/model-settings/chat",
        content=json.dumps({"enabled": False}),
        headers={**WRITE_HEADERS, "Content-Type": "text/plain"},
    )
    assert resp_ct.status_code == 415
    _assert_no_store_and_redacted(resp_ct)

    # Oversized body with Content-Length
    huge = json.dumps(
        {
            "enabled": True,
            "url": "https://a.test/v1",
            "model": "m",
            "api_key": "k" * (MAX_SETTINGS_BODY_BYTES + 100),
        }
    )
    resp_big = client.put(
        "/api/v2/model-settings/chat",
        content=huge,
        headers={**WRITE_HEADERS, "Content-Type": "application/json"},
    )
    assert resp_big.status_code == 413
    _assert_no_store_and_redacted(resp_big, "k" * 30)

    # Oversized streaming body without Content-Length
    def _gen():
        yield b'{"enabled":true,"api_key":"'
        for _ in range(40):
            yield b"z" * 512
        yield b'"}'

    resp_stream = client.put(
        "/api/v2/model-settings/chat",
        content=_gen(),
        headers={**WRITE_HEADERS, "Content-Type": "application/json"},
    )
    assert resp_stream.status_code == 413
    _assert_no_store_and_redacted(resp_stream, "z" * 30)

    # Duplicate JSON keys
    resp_dup = client.put(
        "/api/v2/model-settings/chat",
        content=f'{{"enabled": false, "enabled": true, "api_key": "{FAKE_CHAT_KEY}"}}',
        headers={**WRITE_HEADERS, "Content-Type": "application/json"},
    )
    assert resp_dup.status_code == 400
    _assert_no_store_and_redacted(resp_dup, FAKE_CHAT_KEY)

    # Non-standard NaN JSON constant
    resp_nan = client.put(
        "/api/v2/model-settings/chat",
        content='{"enabled": NaN}',
        headers={**WRITE_HEADERS, "Content-Type": "application/json"},
    )
    assert resp_nan.status_code == 400
    _assert_no_store_and_redacted(resp_nan, "NaN")

    # Non-object JSON
    resp_list = client.put(
        "/api/v2/model-settings/chat",
        content='[{"enabled": false}]',
        headers={**WRITE_HEADERS, "Content-Type": "application/json"},
    )
    assert resp_list.status_code == 422
    _assert_no_store_and_redacted(resp_list)


def test_host_origin_referer_fetch_metadata_and_custom_header_guards(
    tmp_path: Path,
) -> None:
    env_path = tmp_path / ".env"
    client, _, switched = _build_client(env_path)

    # Vite same-origin proxy (changeOrigin: false) succeeds.
    resp_vite = client.put(
        "/api/v2/model-settings/vector",
        json=_valid_vector_payload(),
        headers={
            "Host": "127.0.0.1:5173",
            "Origin": "http://127.0.0.1:5173",
            "Sec-Fetch-Site": "same-origin",
            **WRITE_HEADERS,
        },
    )
    assert resp_vite.status_code == 200
    assert len(switched) == 1

    # Vite proxy with changeOrigin: true also succeeds.
    resp_vite_co = client.get(
        "/api/v2/model-settings",
        headers={
            "Host": "127.0.0.1:8081",
            "Origin": "http://127.0.0.1:5173",
            "Sec-Fetch-Site": "same-origin",
        },
    )
    assert resp_vite_co.status_code == 200

    # Non-local Host rejected on both GET and PUT (including default testserver).
    for bad_host in (
        "testserver",
        "evil.example.com",
        "127.0.0.1.evil.example.com",
        "localhost.:8081",
        "0.0.0.0:8081",
        "192.168.1.2:8081",
    ):
        r_get = client.get("/api/v2/model-settings", headers={"Host": bad_host})
        assert r_get.status_code == 403
        _assert_no_store_and_redacted(r_get, bad_host)
        r_put = client.put(
            "/api/v2/model-settings/chat",
            json={"enabled": False},
            headers={"Host": bad_host, **WRITE_HEADERS},
        )
        assert r_put.status_code == 403
        _assert_no_store_and_redacted(r_put, bad_host)

    # Cross-origin Origin / null / wrong local port / bad Referer / cross-site Sec-Fetch-Site
    bad_header_sets = [
        {"Origin": "https://evil.example.com"},
        {"Origin": "null"},
        {"Origin": "http://127.0.0.1:9999"},
        {"Referer": "https://evil.example.com/settings"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Sec-Fetch-Site": "same-site"},
    ]
    for extra_headers in bad_header_sets:
        r = client.put(
            "/api/v2/model-settings/chat",
            json={"enabled": False},
            headers={**WRITE_HEADERS, **extra_headers},
        )
        assert r.status_code == 403
        _assert_no_store_and_redacted(r, "evil.example.com")

    # Missing or wrong custom header rejected on PUT.
    for hdr in ({}, {SETTINGS_CUSTOM_HEADER: "0"}, {SETTINGS_CUSTOM_HEADER: "true"}):
        r = client.put(
            "/api/v2/model-settings/chat",
            json={"enabled": False},
            headers=hdr,
        )
        assert r.status_code == 403
        _assert_no_store_and_redacted(r)


def test_save_rejects_file_that_would_be_too_large_to_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.rental_agent.model_preferences.MAX_SETTINGS_ENV_BYTES", 64)
    path = tmp_path / ".env"
    original = ("#" + "租" * 20 + "\n").encode()
    path.write_bytes(original)
    store = ModelPreferencesStore(path)
    with pytest.raises(ModelPreferencesIOError):
        store.save_chat({"enabled": False})
    assert path.read_bytes() == original
    assert store.status().chat_enabled is None
    assert not store.status().restart_required


def test_atomic_write_failure_leaves_original_file_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_path = tmp_path / ".env"
    original_bytes = b"# Keep intact\nRENT_AGENT_MODE=demo\n"
    env_path.write_bytes(original_bytes)
    client, store, switched = _build_client(env_path)

    def _fail_replace(
        _src: os.PathLike[str] | str, _dst: os.PathLike[str] | str
    ) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", _fail_replace)

    resp = client.put(
        "/api/v2/model-settings/vector",
        json=_valid_vector_payload(),
        headers=WRITE_HEADERS,
    )
    assert resp.status_code == 500
    _assert_no_store_and_redacted(
        resp, FAKE_VECTOR_KEY, str(env_path), "simulated replace failure"
    )
    assert env_path.read_bytes() == original_bytes
    assert list(tmp_path.glob("*.tmp")) == []
    assert switched == []
    assert store.status().restart_required is False

    # Chat failed write also keeps restart_required=False.
    with pytest.raises(ModelPreferencesIOError):
        store.save_chat(_valid_chat_payload())
    assert store.status().restart_required is False


def test_rejects_hardlink_symlink_and_reparse_point_targets(tmp_path: Path) -> None:
    secret_target = tmp_path / "secret.env"
    secret_target.write_text(f"OTHER_SECRET={FAKE_LEGACY_KEY}\n", encoding="utf-8")

    # Hardlink must always be rejected on both read and write (works without admin rights).
    hardlink_path = tmp_path / "hardlink.env"
    os.link(secret_target, hardlink_path)
    hard_client, hard_store, _ = _build_client(hardlink_path)
    with pytest.raises(ModelPreferencesLinkError):
        hard_store.status()
    resp = hard_client.put(
        "/api/v2/model-settings/chat",
        json=_valid_chat_payload(),
        headers=WRITE_HEADERS,
    )
    assert resp.status_code == 500
    _assert_no_store_and_redacted(resp, FAKE_LEGACY_KEY, FAKE_CHAT_KEY)
    assert (
        secret_target.read_text(encoding="utf-8") == f"OTHER_SECRET={FAKE_LEGACY_KEY}\n"
    )

    # Simulated Windows reparse point / symlink attribute check.
    reparsed_env = tmp_path / "reparsed.env"
    reparsed_env.write_text("RENT_AGENT_MODE=demo\n", encoding="utf-8")
    real_lstat = os.lstat

    def _fake_lstat(path: os.PathLike[str] | str):
        st = real_lstat(path)
        if Path(path) == reparsed_env:
            return SimpleNamespace(
                st_mode=st.st_mode,
                st_nlink=st.st_nlink,
                st_dev=st.st_dev,
                st_ino=st.st_ino,
                st_size=st.st_size,
                st_file_attributes=getattr(st, "st_file_attributes", 0)
                | getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400),
                st_reparse_tag=0,
            )
        return st

    with (
        patch("os.lstat", side_effect=_fake_lstat),
        pytest.raises(ModelPreferencesLinkError),
    ):
        ModelPreferencesStore(reparsed_env).status()

    # Best-effort real symlink check when OS privilege allows it.
    symlink_path = tmp_path / "symlink.env"
    try:
        os.symlink(secret_target, symlink_path)
    except OSError:
        return
    with pytest.raises(ModelPreferencesLinkError):
        ModelPreferencesStore(symlink_path).save_chat(_valid_chat_payload())
    assert FAKE_CHAT_KEY not in secret_target.read_text(encoding="utf-8")


def test_concurrent_store_writes_preserve_both_chat_and_vector(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text("# Keep comment\nRENT_AGENT_MODE=demo\n", encoding="utf-8")
    barrier = Barrier(2)
    errors: list[BaseException] = []

    def _write_chat() -> None:
        try:
            store = ModelPreferencesStore(env_path)
            barrier.wait()
            for idx in range(5):
                store.save_chat(_valid_chat_payload(model=f"gpt-r-{idx}"))
        except BaseException as exc:
            errors.append(exc)

    def _write_vector() -> None:
        try:
            store = ModelPreferencesStore(env_path)
            barrier.wait()
            for idx in range(5):
                store.save_vector(_valid_vector_payload(model=f"BAAI/bge-m3-{idx}"))
        except BaseException as exc:
            errors.append(exc)

    t1 = Thread(target=_write_chat)
    t2 = Thread(target=_write_vector)
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)

    assert not errors
    final_store = ModelPreferencesStore(env_path)
    status = final_store.status()
    assert status.chat_enabled is True
    assert status.vector_enabled is True
    text = env_path.read_text(encoding="utf-8")
    assert "# Keep comment\n" in text
    assert "RENT_AGENT_MODE=demo\n" in text
    assert "RENT_V2_CHAT_MODEL='gpt-r-4'" in text
    assert "RENT_V2_VECTOR_MODEL='BAAI/bge-m3-4'" in text
    assert list(tmp_path.glob("*.lock")) == []
    assert list(tmp_path.glob("*.tmp")) == []


def test_non_loopback_and_testclient_peers_rejected_even_with_local_host(
    tmp_path: Path,
) -> None:
    env_path = tmp_path / ".env"
    store = ModelPreferencesStore(env_path)
    switched: list[EmbeddingClient] = []
    app = FastAPI()
    app.include_router(
        create_v2_model_settings_router(store, on_vector_updated=switched.append)
    )

    for peer in (
        ("198.51.100.1", 1234),
        ("::ffff:198.51.100.1", 1234),
        ("0.0.0.0", 1234),
        ("::1%lo0", 1234),
        ("testclient", 50000),
    ):
        remote_client = TestClient(app, base_url=BASE_URL, client=peer)
        r_put = remote_client.put(
            "/api/v2/model-settings/chat",
            json=_valid_chat_payload(),
            headers={"Host": "127.0.0.1:8081", **WRITE_HEADERS},
        )
        assert r_put.status_code == 403, (
            f"expected 403 for peer={peer}, got {r_put.status_code}"
        )
        _assert_no_store_and_redacted(r_put, FAKE_CHAT_KEY, peer[0])
        r_get = remote_client.get(
            "/api/v2/model-settings",
            headers={"Host": "127.0.0.1:8081"},
        )
        assert r_get.status_code == 403, (
            f"expected 403 for peer={peer}, got {r_get.status_code}"
        )
        _assert_no_store_and_redacted(r_get, peer[0])

    # Explicit IPv6 loopback peer and Host succeed.
    v6_client = TestClient(app, base_url="http://[::1]:8081", client=("::1", 50000))
    r_v6 = v6_client.get("/api/v2/model-settings")
    assert r_v6.status_code == 200
    _assert_no_store_and_redacted(r_v6)

    assert not env_path.exists()
    assert switched == []


def test_missing_client_scope_and_non_blocking_async_put(tmp_path: Path) -> None:
    import asyncio
    from threading import Event

    env_path = tmp_path / ".env"
    store = ModelPreferencesStore(env_path)
    app = FastAPI()
    app.include_router(create_v2_model_settings_router(store))

    @app.get("/ping")
    async def ping() -> dict[str, bool]:
        return {"ok": True}

    async def _run() -> None:
        # Missing ASGI client scope must fail closed with 403.
        captured_status: list[int] = []

        async def _send(message: dict[str, object]) -> None:
            if message["type"] == "http.response.start":
                captured_status.append(int(str(message["status"])))

        async def _receive() -> dict[str, object]:
            return {"type": "http.request", "body": b"", "more_body": False}

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/api/v2/model-settings",
            "raw_path": b"/api/v2/model-settings",
            "query_string": b"",
            "headers": [(b"host", b"127.0.0.1:8081")],
            "client": None,
            "server": ("127.0.0.1", 8081),
        }
        await app(scope, _receive, _send)
        assert captured_status == [403]

        # Blocking save_chat must run off the event loop so concurrent async routes respond.
        entered = Event()
        release = Event()
        real_save_chat = store.save_chat

        def _slow_save_chat(raw_payload: object):
            entered.set()
            if not release.wait(timeout=2.0):
                raise TimeoutError("test release timed out")
            return real_save_chat(raw_payload)

        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
        with patch.object(store, "save_chat", side_effect=_slow_save_chat):
            async with httpx.AsyncClient(
                transport=transport, base_url=BASE_URL
            ) as client:
                put_task = asyncio.create_task(
                    client.put(
                        "/api/v2/model-settings/chat",
                        json=_valid_chat_payload(),
                        headers=WRITE_HEADERS,
                    )
                )
                try:
                    deadline = asyncio.get_running_loop().time() + 2.0
                    while not entered.is_set():
                        if put_task.done():
                            await put_task
                            raise AssertionError("put_task finished before entering")
                        if asyncio.get_running_loop().time() >= deadline:
                            raise TimeoutError("put_task did not enter save_chat")
                        await asyncio.sleep(0.01)
                    ping_resp = await asyncio.wait_for(client.get("/ping"), timeout=1.0)
                    assert ping_resp.status_code == 200
                finally:
                    release.set()
                put_resp = await asyncio.wait_for(put_task, timeout=2.0)
                assert put_resp.status_code == 200
                _assert_no_store_and_redacted(put_resp, FAKE_CHAT_KEY)

    asyncio.run(_run())
    assert list(tmp_path.glob("*.lock")) == []
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.parametrize(
    ("kind", "payload", "secret"),
    [
        ("chat", _valid_chat_payload(model=FAKE_CHAT_KEY), FAKE_CHAT_KEY),
        (
            "chat",
            _valid_chat_payload(model=f"prefix-{FAKE_CHAT_KEY}-suffix"),
            FAKE_CHAT_KEY,
        ),
        (
            "chat",
            _valid_chat_payload(url=f"https://api.example.test/{FAKE_CHAT_KEY}"),
            FAKE_CHAT_KEY,
        ),
        (
            "chat",
            _valid_chat_payload(
                url="https://MyCaseKey.example.test/v1", api_key="MyCaseKey"
            ),
            "MyCaseKey",
        ),
        (
            "chat",
            _valid_chat_payload(
                url="https://api.example.test:443/v1",
                api_key="https://api.example.test/v1",
            ),
            "https://api.example.test/v1",
        ),
        (
            "chat",
            _valid_chat_payload(
                url="https://api.example.test:443/v1",
                api_key="https://api.example.test:443/v1",
            ),
            "https://api.example.test:443/v1",
        ),
        ("vector", _valid_vector_payload(model=FAKE_VECTOR_KEY), FAKE_VECTOR_KEY),
        (
            "vector",
            _valid_vector_payload(url=f"https://{FAKE_VECTOR_KEY}.example.test/v1"),
            FAKE_VECTOR_KEY,
        ),
        (
            "vector",
            _valid_vector_payload(
                rerank_url="https://vec.example.test/v1/rerank",
                rerank_model=f"rerank-{FAKE_VECTOR_KEY}",
            ),
            FAKE_VECTOR_KEY,
        ),
        (
            "vector",
            _valid_vector_payload(
                rerank_url=f"https://vec.example.test/{FAKE_VECTOR_KEY}/rerank",
                rerank_model="BAAI/bge-reranker-v2-m3",
            ),
            FAKE_VECTOR_KEY,
        ),
    ],
)
def test_model_or_url_containing_api_key_is_rejected_without_echo(
    tmp_path: Path,
    kind: str,
    payload: dict[str, object],
    secret: str,
) -> None:
    env_path = tmp_path / ".env"
    client, _, switched = _build_client(env_path)
    resp = client.put(
        f"/api/v2/model-settings/{kind}",
        json=payload,
        headers=WRITE_HEADERS,
    )
    assert resp.status_code == 422
    _assert_no_store_and_redacted(resp, secret)
    assert not env_path.exists()
    assert switched == []


def test_stored_model_or_url_containing_api_key_fails_closed(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text(
        "RENT_V2_CHAT_ENABLED='true'\n"
        "RENT_V2_CHAT_PROVIDER='openai'\n"
        "RENT_V2_CHAT_URL='https://api.example.test/v1'\n"
        f"RENT_V2_CHAT_MODEL='m-{FAKE_CHAT_KEY}'\n"
        f"RENT_V2_CHAT_API_KEY='{FAKE_CHAT_KEY}'\n"
        "RENT_V2_VECTOR_ENABLED='true'\n"
        "RENT_V2_VECTOR_CONSENT='true'\n"
        "RENT_V2_VECTOR_URL='https://vec.example.test/v1/embeddings'\n"
        "RENT_V2_VECTOR_MODEL='BAAI/bge-m3'\n"
        f"RENT_V2_VECTOR_API_KEY='{FAKE_VECTOR_KEY}'\n"
        "RENT_V2_RERANK_URL='https://vec.example.test/v1/rerank'\n"
        f"RENT_V2_RERANK_MODEL='rk-{FAKE_VECTOR_KEY}'\n",
        encoding="utf-8",
    )
    base = V2ModelSettings(
        _env_file=None,
        model_provider="openai",
        model_url="https://legacy.example.test/v1",
        model_name="legacy-model",
        model_key=SecretStr(FAKE_LEGACY_KEY),
    )
    store = ModelPreferencesStore(env_path)
    status = store.status()
    assert status.chat_enabled is False
    assert status.vector_enabled is True
    assert status.rerank_enabled is False

    applied = store.apply_chat_settings(base)
    assert applied.is_configured is False
    assert FAKE_CHAT_KEY not in applied.model_name
    assert FAKE_CHAT_KEY not in applied.model_url

    rag = store.build_rag_settings()
    assert rag.rerank_enabled is False
    assert rag.rerank_model == ""
    assert rag.rerank_url == ""

    # Vector model itself containing the secret falls back to local completely.
    env_path.write_text(
        "RENT_V2_VECTOR_ENABLED='true'\n"
        "RENT_V2_VECTOR_CONSENT='true'\n"
        f"RENT_V2_VECTOR_URL='https://vec.example.test/{FAKE_VECTOR_KEY}'\n"
        "RENT_V2_VECTOR_MODEL='BAAI/bge-m3'\n"
        f"RENT_V2_VECTOR_API_KEY='{FAKE_VECTOR_KEY}'\n",
        encoding="utf-8",
    )
    assert store.status().vector_enabled is False
    assert store.build_rag_settings().embedding_provider == "local"
