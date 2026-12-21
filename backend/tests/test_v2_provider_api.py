import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import Any

from fastapi.testclient import TestClient

from app.api.v2_model import read_evaluation_reports
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.model_config import V2ModelSettings
from app.rental_agent.vectors import V2VectorSettings
from app.v2_main import create_v2_app


def _wait_terminal_task(client: TestClient, ws_id: str, session_id: str) -> dict:
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        view = client.get(f"/api/workspaces/{ws_id}/sessions/{session_id}").json()
        if view["active_task"] is None:
            return view
        time.sleep(0.02)
    raise AssertionError("Timed out waiting for background task to finish")


def test_explicit_none_provider_ignores_local_env_and_blocks_persistence(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    secret = "sk-must-never-leak-777"
    monkeypatch.setenv("RENT_AGENT_MODE", "model")
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "env-model")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", secret)

    app = create_v2_app(
        db_settings=V2DatabaseSettings(
            _env_file=None, sqlite_path=str(tmp_path / "v2.db")
        ),
        vector_settings=V2VectorSettings(
            _env_file=None, chroma_path=str(tmp_path / "chroma_v2")
        ),
        model_provider=None,
    )
    with TestClient(app) as client:
        status = client.get("/api/v2/status")
        assert status.status_code == 200
        assert status.headers["Cache-Control"] == "no-store"
        assert status.json()["model_configured"] is False
        assert status.json()["model_config_hint"]

        cfg = client.get("/api/v2/model-config")
        assert cfg.status_code == 200
        assert cfg.headers["Cache-Control"] == "no-store"
        assert cfg.json()["model_configured"] is False
        assert secret not in cfg.text
        assert "env-model" not in cfg.text

        session = client.post("/api/workspaces/default/sessions", json={}).json()
        resp = client.post(
            f"/api/workspaces/default/sessions/{session['id']}/messages",
            json={
                "client_request_id": "req_blocked_1",
                "history_generation": 0,
                "text": "帮我找房",
            },
        )
        assert resp.status_code == 503
        assert resp.json()["detail"]["code"] == "model_not_configured"
        view = client.get(f"/api/workspaces/default/sessions/{session['id']}").json()
        assert view["messages"] == []
        assert view["active_task"] is None


def test_omitted_provider_ignores_legacy_mode_and_requires_key(tmp_path, monkeypatch):
    # Explicitly isolate cwd and remove all model-config remnants from env.
    monkeypatch.chdir(tmp_path)
    for key in (
        "RENT_AGENT_MODEL_KEY",
        "RENT_AGENT_MODEL_URL",
        "RENT_AGENT_MODEL_ENV_FILE",
        "RENT_AGENT_MODEL_ENV_PREFIX",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "OPENAI_BASE_URL",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_MODEL",
        "ANTHROPIC_BASE_URL",
    ):
        monkeypatch.delenv(key, raising=False)
    # Even with RENT_AGENT_MODE=demo or model, missing key stays unconfigured.
    monkeypatch.setenv("RENT_AGENT_MODE", "demo")
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "openai")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "gpt-test")

    app = create_v2_app(
        db_settings=V2DatabaseSettings(
            _env_file=None, sqlite_path=str(tmp_path / "v2.db")
        ),
        vector_settings=V2VectorSettings(
            _env_file=None, chroma_path=str(tmp_path / "chroma_v2")
        ),
    )
    with TestClient(app) as client:
        assert client.get("/api/v2/status").json()["model_configured"] is False
        cfg = client.get("/api/v2/model-config").json()
        assert cfg["model_configured"] is False
        assert cfg["model_provider"] == "openai"
        assert cfg["model_name"] == "gpt-test"
        assert "mode" not in cfg
        session = client.post("/api/workspaces/default/sessions", json={}).json()
        resp = client.post(
            f"/api/workspaces/default/sessions/{session['id']}/messages",
            json={
                "client_request_id": "req_no_key",
                "history_generation": 0,
                "text": "帮我找房",
            },
        )
        assert resp.status_code == 503
        assert resp.json()["detail"]["code"] == "model_not_configured"
        assert (
            client.get(f"/api/workspaces/default/sessions/{session['id']}").json()[
                "messages"
            ]
            == []
        )


def test_omitted_provider_streams_through_loopback_and_hides_secrets(
    tmp_path, monkeypatch
):
    secret = "sk-loopback-secret-456"
    seen_auth: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("content-length", "0"))
            self.rfile.read(length)
            seen_auth.append(self.headers.get("authorization", ""))
            payload = (
                'data: {"id":"c1","model":"loop-m","choices":[{"index":0,"delta":{"content":"离线回放"},"finish_reason":null}]}\n\n'
                'data: {"id":"c1","model":"loop-m","choices":[{"index":0,"delta":{"content":"成功。"},"finish_reason":"stop"}],"usage":{"prompt_tokens":20,"completion_tokens":5,"total_tokens":25}}\n\n'
                "data: [DONE]\n\n"
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # RENT_AGENT_MODE=demo must be IGNORED when model is actually configured.
        monkeypatch.setenv("RENT_AGENT_MODE", "demo")
        model_settings = V2ModelSettings(
            _env_file=None,
            model_provider="openai",
            model_url=f"http://127.0.0.1:{server.server_port}/v1",
            model_name="loop-m",
            model_key=secret,  # type: ignore[arg-type]
        )
        app = create_v2_app(
            db_settings=V2DatabaseSettings(
                _env_file=None, sqlite_path=str(tmp_path / "v2.db")
            ),
            vector_settings=V2VectorSettings(
                _env_file=None, chroma_path=str(tmp_path / "chroma_v2")
            ),
            model_settings=model_settings,
        )
        with TestClient(app) as client:
            status = client.get("/api/v2/status").json()
            assert status["model_configured"] is True
            assert status["model_config_hint"] is None

            cfg_resp = client.get("/api/v2/model-config")
            assert cfg_resp.status_code == 200
            cfg = cfg_resp.json()
            assert cfg["model_configured"] is True
            assert cfg["model_provider"] == "openai"
            assert cfg["model_name"] == "loop-m"
            assert secret not in cfg_resp.text
            assert cfg["context_tokens"] == 128_000
            assert cfg["output_tokens"] == 4_096
            assert cfg["input_budget_tokens"] == 123_904

            session = client.post("/api/workspaces/default/sessions", json={}).json()
            sent = client.post(
                f"/api/workspaces/default/sessions/{session['id']}/messages",
                json={
                    "client_request_id": "req_ok_1",
                    "history_generation": 0,
                    "text": "你好",
                },
            )
            assert sent.status_code == 202
            final_view = _wait_terminal_task(client, "default", session["id"])
            assert seen_auth == [f"Bearer {secret}"]
            assistant_msgs = [
                m for m in final_view["messages"] if m["role"] == "assistant"
            ]
            assert len(assistant_msgs) == 1
            assert assistant_msgs[0]["content"] == [
                {"type": "text", "text": "离线回放成功。"}
            ]
            assert assistant_msgs[0]["usage"]["total_tokens"] == 25
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_evaluation_projects_only_known_counts_and_metadata(tmp_path):
    metadata = {
        "mode": "offline",
        "model": "no-model-offline",
        "case_version": "v2-rag-24",
        "corpus": "rules.json",
        "as_of": "2026-06-15",
        "split": "all",
        "online_embeddings": False,
    }
    count = {"passed": 3, "total": 5}
    answers = {"passed": 0, "total": 24, "evaluated": False}
    private = {"input": "private", "output": "private", "error": "private"}
    report = {
        **metadata,
        "api_key": "private",
        "tools": {
            "cases": [private],
            "summary": {
                "tool_choice": {**count, **private},
                "unknown": count,
                "schedule": {"passed": True, "total": 2},
                "parameters": {"passed": 1, "total": private},
            },
        },
        "rag": {
            "vector": {
                "cases": [private],
                "summary": {"answers": answers, "total_cases": 24, "error": private},
            },
            "filtered": {
                "summary": {
                    "dev_hit_at_5": {**count, "evaluated": private},
                    "inapplicable_retrieved": 7,
                    "dev_cases": private,
                }
            },
            "private": private,
        },
    }
    (tmp_path / "report.json").write_text(json.dumps(report), encoding="utf-8")
    assert read_evaluation_reports(tmp_path)["reports"] == [
        {
            **metadata,
            "tools": {"summary": {"tool_choice": count}},
            "rag": {
                "vector": {"summary": {"answers": answers, "total_cases": 24}},
                "filtered": {
                    "summary": {"dev_hit_at_5": count, "inapplicable_retrieved": 7}
                },
            },
        }
    ]


def test_evaluation_skips_invalid_reports_without_logging_private_data(
    tmp_path, caplog
):
    for i, value in enumerate(
        [
            [],
            None,
            {"suite": "offline", "passed": False},
            {"tools": {"summary": []}, "rag": {"vector": "private"}},
            {"mode": "model", "cases": ["private"]},
            {
                "suite": "offline",
                "passed": 3,
                "model": "sk-private-123456",
                "corpus": "/tmp/private",
                "case_version": "C:\\private",
                "as_of": "private",
                "split": ["private"],
                "cases": ["private"],
            },
        ]
    ):
        (tmp_path / f"{i}.json").write_text(json.dumps(value), encoding="utf-8")
    (tmp_path / "private.json").write_text("{private", encoding="utf-8")
    assert read_evaluation_reports(tmp_path)["reports"] == [
        {"suite": "offline", "passed": 3}
    ]
    assert "private" not in caplog.text
    assert str(tmp_path) not in caplog.text


def test_model_config_sanitizes_url_and_evaluation_endpoint(tmp_path):
    eval_dir = tmp_path / "eval_results"
    eval_dir.mkdir()
    (eval_dir / "01_sample.json").write_text(
        json.dumps({"suite": "offline", "passed": 3, "cases": [{"input": "private"}]}),
        encoding="utf-8",
    )
    fixture_env = tmp_path / "fixture.env"
    fixture_env.write_text(
        "OPENAI_MODEL=env-file-model\nOPENAI_BASE_URL=https://user:pw@gw.local/v1?api_key=abc#frag\nOPENAI_API_KEY=sk-fixture-999\n",
        encoding="utf-8",
    )
    settings = V2ModelSettings(
        _env_file=None,
        model_provider="responses",
        model_env_file=str(fixture_env),
    )
    app = create_v2_app(
        db_settings=V2DatabaseSettings(
            _env_file=None, sqlite_path=str(tmp_path / "v2.db")
        ),
        vector_settings=V2VectorSettings(
            _env_file=None, chroma_path=str(tmp_path / "chroma_v2")
        ),
        model_settings=settings,
        evaluation_results_dir=eval_dir,
    )
    with TestClient(app) as client:
        cfg = client.get("/api/v2/model-config")
        assert cfg.status_code == 200
        body = cfg.json()
        assert body["model_configured"] is True
        assert body["model_name"] == "env-file-model"
        assert body["model_url"] == "https://gw.local/v1"
        assert "sk-fixture-999" not in cfg.text
        assert "api_key=abc" not in cfg.text
        assert "user:pw" not in cfg.text
        assert "fixture.env" not in cfg.text

        ev = client.get("/api/v2/evaluation")
        assert ev.status_code == 200
        assert ev.headers["Cache-Control"] == "no-store"
        assert ev.json() == {"reports": [{"suite": "offline", "passed": 3}]}

    # Missing eval directory returns empty reports cleanly.
    empty_app = create_v2_app(
        db_settings=V2DatabaseSettings(
            _env_file=None, sqlite_path=str(tmp_path / "v2-empty.db")
        ),
        vector_settings=V2VectorSettings(
            _env_file=None, chroma_path=str(tmp_path / "chroma_v2_empty")
        ),
        model_provider=None,
        evaluation_results_dir=tmp_path / "missing_results",
    )
    with TestClient(empty_app) as client:
        ev = client.get("/api/v2/evaluation")
        assert ev.status_code == 200
        assert ev.json() == {"reports": []}


def test_model_config_handles_invalid_port_without_500(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for raw_url, expected in (
        ("https://user:pw@gw.local:99999/v1?api_key=abc#frag", ""),
        ("https://gw.local:abc/v1", ""),
        ("https://:8080/v1", ""),
        ("https://gw.local:8443/v1/", "https://gw.local:8443/v1"),
    ):
        settings = V2ModelSettings(
            _env_file=None,
            model_provider="openai",
            model_url=raw_url,
            model_name="m-port",
            model_key="sk-port-secret",  # type: ignore[arg-type]
        )
        app = create_v2_app(
            db_settings=V2DatabaseSettings(
                _env_file=None, sqlite_path=str(tmp_path / "v2-port.db")
            ),
            vector_settings=V2VectorSettings(
                _env_file=None, chroma_path=str(tmp_path / "chroma_v2_port")
            ),
            model_settings=settings,
        )
        with TestClient(app) as client:
            cfg = client.get("/api/v2/model-config")
            assert cfg.status_code == 200
            assert cfg.json()["model_url"] == expected
            assert "sk-port-secret" not in cfg.text
            assert "user:pw" not in cfg.text
            assert "api_key=abc" not in cfg.text


def test_v2_model_config_hint_and_knowledge_service_default_to_rental_hint(
    tmp_path, monkeypatch
):
    from app.agent_core import DEFAULT_MODEL_CONFIG_HINT
    from app.rental_agent.knowledge import V2KnowledgeService
    from app.rental_agent.model_config import (
        RENTAL_MODEL_CONFIG_HINT,
        build_v2_model_config_hint,
    )

    assert RENTAL_MODEL_CONFIG_HINT != DEFAULT_MODEL_CONFIG_HINT

    # Direct hint builder with None or already-present fields uses V2 rental hint, not generic kernel hint.
    assert build_v2_model_config_hint(None) == RENTAL_MODEL_CONFIG_HINT

    # Missing-field hint keeps listing exact missing env vars and rental scope note.
    monkeypatch.chdir(tmp_path)
    for key in (
        "RENT_AGENT_MODEL_KEY",
        "RENT_AGENT_MODEL_NAME",
        "RENT_AGENT_MODEL_URL",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "OPENAI_BASE_URL",
    ):
        monkeypatch.delenv(key, raising=False)
    missing_settings = V2ModelSettings(
        _env_file=None,
        model_provider="openai",
        model_name="",
        model_key=None,
    )
    missing_hint = build_v2_model_config_hint(missing_settings)
    assert "RENT_AGENT_MODEL_NAME" in missing_hint
    assert "RENT_AGENT_MODEL_KEY" in missing_hint
    assert "工作区、房源、日程、记忆、技能与文档功能不受影响。" in missing_hint

    configured_settings = V2ModelSettings(
        _env_file=None,
        model_provider="openai",
        model_url="https://api.openai.com/v1",
        model_name="gpt-test",
        model_key="sk-test",  # type: ignore[arg-type]
    )
    assert build_v2_model_config_hint(configured_settings) == RENTAL_MODEL_CONFIG_HINT

    # Direct V2KnowledgeService() defaults to V2 rental hint rather than generic kernel hint.
    service = V2KnowledgeService(
        vector_settings=V2VectorSettings(
            _env_file=None, chroma_path=str(tmp_path / "chroma_hint")
        ),
        allow_online_embeddings=False,
    )
    assert service.model_config_hint == RENTAL_MODEL_CONFIG_HINT
    assert service.status_info().model_config_hint == RENTAL_MODEL_CONFIG_HINT
    assert (
        service.answer("北京租房押金规定", "北京", hits_override=[]).model_config_hint
        == RENTAL_MODEL_CONFIG_HINT
    )
