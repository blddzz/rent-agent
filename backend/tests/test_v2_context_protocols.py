"""Capture the actual rental projections after provider normalization."""

import json
from dataclasses import replace
from datetime import UTC, datetime

import httpx
import pytest

from app.db import DatabaseSettings, use_database_settings
from app.llm import ModelMessage, ModelRequest, ProviderName, TextBlock
from app.rental import workspaces
from app.rental_agent.context import RentalContextPolicy
from tests.support.llm_replay import (
    _anthropic_final_text_sse,
    _chat_final_text_sse,
    _make_provider,
    _responses_final_text_sse,
    _sse_response,
)
from tests.test_v2_rental_context import _prompt, step
from tests.test_v2_rental_context import db as db


@pytest.mark.parametrize("protocol", ["openai", "responses", "anthropic"])
def test_context_on_wire(protocol: ProviderName, db: DatabaseSettings):
    captured: list[bytes] = []
    reply = {
        "openai": _chat_final_text_sse,
        "responses": _responses_final_text_sse,
        "anthropic": _anthropic_final_text_sse,
    }[protocol]

    def capture(request: httpx.Request):
        captured.append(request.content)
        return _sse_response(reply("完成"))

    provider = _make_provider(protocol, capture, base_url="https://context.invalid/v1")
    policy = RentalContextPolicy(
        db_settings=db, clock=lambda: datetime(2026, 1, 1, tzinfo=UTC)
    )
    old, current = _prompt(1), _prompt(3)
    answer = replace(
        old,
        id=2,
        role="assistant",
        kind="assistant",
        content=[{"type": "text", "text": "历史回复"}],
    )
    rows = [old, answer, current]
    key = "session_3a85d0f1"

    def send():
        parts = policy.assemble_parts("default", rows, valid_summary="已归档")
        list(provider.stream(ModelRequest(messages=parts.messages(), cache_key=key)))
        return json.loads(captured[-1])

    with use_database_settings(db, reject_v1=True):
        workspaces.update_workspace(
            "default", workspaces.WorkspaceUpdate(max_monthly_rent_cny=4500)
        )
        before = send()
        send()
        assert captured[0] == captured[1]
        workspaces.update_workspace(
            "default", workspaces.WorkspaceUpdate(max_monthly_rent_cny=4000)
        )
    resumed = send()
    rows.extend(step(current, 4))
    continued = send()
    assert (
        captured[0].replace(
            b'"max_monthly_rent_cny\\":4500', b'"max_monthly_rent_cny\\":4000'
        )
        == captured[2]
    )
    assert "4500" in str(before)
    for body in (resumed, continued):
        assert "4500" not in str(body) and "secret" not in str(body)
        dialogue = body["input" if protocol == "responses" else "messages"]
        wire = str(dialogue)
        assert str(body).count("北京时间") == wire.count("北京时间") == 1
        assert (
            wire.index("输入1")
            < wire.index("历史回复")
            < wire.index("北京时间")
            < wire.index("输入3")
        )
        assert "4000" in wire
        if protocol == "anthropic":
            assert "prompt_cache_key" not in body
            assert "已归档" in body["system"][1]["text"]
            assert [
                i for i, b in enumerate(body["system"]) if "cache_control" in b
            ] == [0]
            assert [
                i
                for i, m in enumerate(dialogue)
                for b in m["content"]
                if "cache_control" in b
            ] == [1, len(dialogue) - 1]
            assert dialogue[2]["content"][-1]["text"] == "输入3"
            assert "cache_control" not in dialogue[2]["content"][0]
        else:
            assert body["prompt_cache_key"] == key
            if protocol == "responses":
                assert body["store"] is False
                assert "已归档" in body["instructions"]
            else:
                assert "已归档" in dialogue[1]["content"]
    if protocol == "anthropic":
        calls, results = [m["content"] for m in continued["messages"][-2:]]
        assert [c["id"] for c in calls] == [r["tool_use_id"] for r in results]
        assert [r["content"] for r in results] == ["4", "5"]
        assert "cache_control" in results[-1]
        rows.remove(answer)
        merged = send()["messages"]
        assert [b["text"] for b in merged[0]["content"]][::2] == ["输入1", "输入3"]
        assert "cache_control" not in str(merged[0])
    elif protocol == "responses":
        calls, results = continued["input"][-4:-2], continued["input"][-2:]
        assert [c["call_id"] for c in calls] == [r["call_id"] for r in results]
        assert [r["output"] for r in results] == ["4", "5"]
    else:
        calls = continued["messages"][-3]["tool_calls"]
        results = continued["messages"][-2:]
        assert [c["id"] for c in calls] == [r["tool_call_id"] for r in results]
        assert [r["content"] for r in results] == ["4", "5"]
    for purpose in ("摘要", "提取证据"):
        independent = ModelMessage(role="user", content=(TextBlock(text=purpose),))
        list(provider.stream(ModelRequest(messages=(independent,))))
        assert b"prompt_cache_key" not in captured[-1]
        assert b"cache_control" not in captured[-1]
