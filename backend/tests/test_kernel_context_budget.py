import json

import httpx
import pytest

from app.agent_core import AgentKernel, ModelBudgetConfig
from app.agent_core.storage import initialize_kernel_database
from app.llm import ProviderName
from tests.support.llm_replay import (
    _anthropic_final_text_sse,
    _chat_final_text_sse,
    _make_provider,
    _responses_final_text_sse,
    _sse_response,
)
from tests.test_kernel_protocol_replay import _query_db, _sqlite_settings


@pytest.mark.parametrize("protocol", ["openai", "responses", "anthropic"])
def test_main_request_after_restart(tmp_path, protocol: ProviderName):
    settings = _sqlite_settings(tmp_path / "budget.db")
    initialize_kernel_database(settings)
    bodies = []

    def handler(request: httpx.Request):
        bodies.append(json.loads(request.content))
        frames = {
            "openai": _chat_final_text_sse,
            "responses": _responses_final_text_sse,
            "anthropic": _anthropic_final_text_sse,
        }
        return _sse_response(frames[protocol]("ok"))

    for i in range(2):
        kernel = AgentKernel(
            db_settings=settings,
            model_provider=_make_provider(protocol, handler),
            dispatcher=lambda run: run(),
            budget=ModelBudgetConfig(16000, 4000),
        )
        try:
            if i == 0:
                session = kernel.create_session("private-scope")
            kernel.submit_message(
                "private-scope",
                session.id,
                client_request_id=str(i),
                history_generation=0,
                text="private-text",
            )
            view = kernel.get_session_view("private-scope", session.id, limit=1)
            assert view.context_metrics.latest_input_tokens == 220
            assert view.context_metrics.input_budget_tokens == 12000
            assert "prefix_digest" not in view.model_dump_json()
            estimate = view.context_metrics.estimated_input_tokens
            assert estimate is not None
            if i:
                assert 220 < estimate < 350
            else:
                assert estimate < 100
        finally:
            kernel.shutdown()
    assert len(bodies) == 2
    if protocol == "anthropic":
        assert all("cache_control" in str(body) for body in bodies)
    else:
        key = bodies[0]["prompt_cache_key"]
        assert 0 < len(key) <= 64 and "private" not in key and session.id not in key
        assert bodies[1]["prompt_cache_key"] == key
        if protocol == "responses":
            assert all(body["store"] is False for body in bodies)
    meta = str(_query_db(settings, session.id).messages[-1]["meta_json"])
    assert "prefix_digest" in meta and "private-text" not in meta


def test_over_budget_never_sent(tmp_path):
    settings = _sqlite_settings(tmp_path / "budget.db")
    initialize_kernel_database(settings)
    calls = []

    def handler(request):
        calls.append(request)
        return _sse_response(_chat_final_text_sse("ok"))

    kernel = AgentKernel(
        db_settings=settings,
        model_provider=_make_provider("openai", handler),
        dispatcher=lambda run: run(),
        budget=ModelBudgetConfig(16000, 4000),
    )
    try:
        session = kernel.create_session("s")
        kernel.submit_message(
            "s",
            session.id,
            client_request_id="one",
            history_generation=0,
            text="大" * 6000,
        )
        assert not calls
        assert (
            _query_db(settings, session.id).tasks[-1]["error_code"]
            == "context_budget_exceeded"
        )
    finally:
        kernel.shutdown()
