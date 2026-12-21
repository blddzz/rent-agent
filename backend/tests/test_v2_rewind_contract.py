"""Contract tests for V2 rewind preview/effect OpenAPI schema and boundary validation."""

from pathlib import Path
from typing import cast, get_args

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.agent_core import AgentKernel
from app.agent_core.rewind import (
    RewindEffect as KernelRewindEffect,
)
from app.agent_core.rewind import (
    RewindPreview as KernelRewindPreview,
)
from app.api import v2_sessions
from app.rental_agent.approval_setup import RentalRewindEffect, RentalRewindTarget
from app.v2_main import V2NoStoreRoute, create_v2_app
from tests.support.v2_test_app import create_offline_test_app

_BASELINE_TARGETS = ["candidates", "viewings", "workspace", "memories"]
_PREVIEW_ROUTE = "/api/workspaces/{workspace_id}/sessions/{session_id}/rewind/preview"


class _StubRewindKernel:
    def __init__(self, preview: KernelRewindPreview) -> None:
        self._preview = preview

    def preview_rewind(
        self,
        workspace_id: str,
        session_id: str,
        message_id: int,
        history_generation: int,
    ) -> KernelRewindPreview:
        del workspace_id, session_id, message_id, history_generation
        return self._preview


def _build_stub_router_app(preview: KernelRewindPreview) -> FastAPI:
    stub = _StubRewindKernel(preview)
    app = FastAPI()
    app.include_router(
        v2_sessions.create_v2_sessions_router(
            lambda: cast(AgentKernel, stub),
            route_class=V2NoStoreRoute,
        )
    )
    return app


def test_v2_openapi_exposes_baseline_rewind_preview_and_effect_contract() -> None:
    spec = create_v2_app(model_provider=None).openapi()
    post_op = spec["paths"][_PREVIEW_ROUTE]["post"]
    response_schema = post_op["responses"]["200"]["content"]["application/json"][
        "schema"
    ]
    assert response_schema == {"$ref": "#/components/schemas/RewindPreview"}

    schemas = spec["components"]["schemas"]
    assert "RewindPreview" in schemas
    assert "RewindEffect" in schemas
    assert "RentalRewindEffect" not in schemas
    assert "RentalRewindPreview" not in schemas

    preview_schema = schemas["RewindPreview"]
    assert preview_schema["type"] == "object"
    assert preview_schema["required"] == [
        "message_id",
        "history_generation",
        "text",
        "has_attachments",
        "effects",
        "preview_token",
    ]
    preview_props = preview_schema["properties"]
    assert set(preview_props) == set(preview_schema["required"])
    assert preview_props["message_id"]["type"] == "integer"
    assert preview_props["history_generation"]["type"] == "integer"
    assert preview_props["text"]["type"] == "string"
    assert preview_props["has_attachments"]["type"] == "boolean"
    assert preview_props["effects"]["type"] == "array"
    assert preview_props["effects"]["items"] == {
        "$ref": "#/components/schemas/RewindEffect"
    }
    assert preview_props["preview_token"]["type"] == "string"

    effect_schema = schemas["RewindEffect"]
    assert effect_schema["type"] == "object"
    assert effect_schema["required"] == ["approval_id", "title", "target", "detail"]
    effect_props = effect_schema["properties"]
    assert set(effect_props) == set(effect_schema["required"])
    assert effect_props["approval_id"]["type"] == "string"
    assert effect_props["title"]["type"] == "string"
    assert effect_props["detail"]["type"] == "object"
    assert effect_props["target"]["type"] == "string"
    assert effect_props["target"]["enum"] == _BASELINE_TARGETS
    assert "minLength" not in effect_props["target"]
    assert preview_schema == {
        "properties": {
            "message_id": {"type": "integer", "title": "Message Id"},
            "history_generation": {"type": "integer", "title": "History Generation"},
            "text": {"type": "string", "title": "Text"},
            "has_attachments": {"type": "boolean", "title": "Has Attachments"},
            "effects": {
                "items": {"$ref": "#/components/schemas/RewindEffect"},
                "type": "array",
                "title": "Effects",
            },
            "preview_token": {"type": "string", "title": "Preview Token"},
        },
        "type": "object",
        "required": [
            "message_id",
            "history_generation",
            "text",
            "has_attachments",
            "effects",
            "preview_token",
        ],
        "title": "RewindPreview",
    }
    assert effect_schema == {
        "properties": {
            "approval_id": {"type": "string", "title": "Approval Id"},
            "title": {"type": "string", "title": "Title"},
            "target": {
                "type": "string",
                "enum": _BASELINE_TARGETS,
                "title": "Target",
            },
            "detail": {
                "additionalProperties": True,
                "type": "object",
                "title": "Detail",
            },
        },
        "type": "object",
        "required": ["approval_id", "title", "target", "detail"],
        "title": "RewindEffect",
    }


def test_v2_rewind_contract_reuses_rental_adapter_and_keeps_kernel_generic() -> None:
    assert list(get_args(RentalRewindTarget)) == _BASELINE_TARGETS
    assert issubclass(v2_sessions.RewindEffect, RentalRewindEffect)
    assert issubclass(v2_sessions.RewindPreview, KernelRewindPreview)
    assert get_args(v2_sessions.RewindEffect.model_fields["target"].annotation) == (
        get_args(RentalRewindTarget)
    )

    generic_effect = KernelRewindEffect(
        approval_id="ap_generic",
        title="通用领域变更",
        target="notes",
        detail={"item": 1},
    )
    generic_preview = KernelRewindPreview(
        message_id=1,
        history_generation=0,
        text="hello",
        has_attachments=False,
        effects=[generic_effect],
        preview_token="0" * 64,
    )
    assert generic_preview.effects[0].target == "notes"


def test_rewind_preview_api_serializes_valid_effects_and_rejects_invalid_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Real offline V2 app end-to-end serialization check.
    runners: list = []
    app, _ = create_offline_test_app(
        scenario="listing-partial",
        delay_ms=0,
        db_path=tmp_path / "rewind_contract.db",
        chroma_path=tmp_path / "vectors",
        dispatcher=runners.append,
    )
    with TestClient(app) as client:
        base = "/api/workspaces/default/sessions"
        session_id = client.post(base).json()["id"]
        path = f"{base}/{session_id}"
        assert (
            client.post(
                path + "/messages",
                json={
                    "text": "[batch] 批量保存",
                    "client_request_id": "req-1",
                    "history_generation": 0,
                },
            ).status_code
            == 202
        )
        runners.pop()()
        waiting = client.get(path).json()
        card = waiting["pending_approval"]
        assert (
            client.post(
                path + f"/approvals/{card['id']}/decision",
                json={
                    "task_id": card["task_id"],
                    "batch_message_id": card["trigger_message_id"],
                    "history_generation": waiting["history_generation"],
                    "client_request_id": "approve-1",
                    "decision": "approve",
                },
            ).status_code
            == 202
        )
        runners.pop()()
        prompt_id = next(m["id"] for m in waiting["messages"] if m["kind"] == "prompt")
        preview_resp = client.post(
            path + "/rewind/preview",
            json={"message_id": prompt_id, "history_generation": 0},
        )
        assert preview_resp.status_code == 200, preview_resp.text
        payload = preview_resp.json()
        validated = v2_sessions.RewindPreview.model_validate(payload)
        assert len(validated.effects) == 2
        assert all(effect.target == "candidates" for effect in validated.effects)

    # 2. Boundary validation accepts both RentalRewindEffect and valid KernelRewindEffect,
    #    and strictly rejects non-rental targets such as "notes".
    monkeypatch.setattr(v2_sessions, "_require_workspace_exists", lambda _ws: None)

    valid_preview = KernelRewindPreview(
        message_id=10,
        history_generation=0,
        text="合法边界",
        has_attachments=False,
        effects=[
            KernelRewindEffect(
                approval_id="ap_1",
                title="候选变更",
                target="candidates",
                detail={"id": "1"},
            ),
            RentalRewindEffect(
                approval_id="ap_2",
                title="看房变更",
                target="viewings",
                detail={"id": "2"},
            ),
        ],
        preview_token="a" * 64,
    )
    with TestClient(_build_stub_router_app(valid_preview)) as client:
        ok = client.post(
            "/api/workspaces/default/sessions/s1/rewind/preview",
            json={"message_id": 10, "history_generation": 0},
        )
        assert ok.status_code == 200, ok.text
        assert [item["target"] for item in ok.json()["effects"]] == [
            "candidates",
            "viewings",
        ]

    invalid_preview = KernelRewindPreview(
        message_id=11,
        history_generation=0,
        text="非法目标",
        has_attachments=False,
        effects=[
            KernelRewindEffect(
                approval_id="ap_bad",
                title="非租房领域目标",
                target="notes",
                detail={"note_id": "n1"},
            )
        ],
        preview_token="b" * 64,
    )
    invalid_app = _build_stub_router_app(invalid_preview)
    with TestClient(invalid_app, raise_server_exceptions=False) as client:
        rejected = client.post(
            "/api/workspaces/default/sessions/s1/rewind/preview",
            json={"message_id": 11, "history_generation": 0},
        )
        assert rejected.status_code == 500
    with (
        TestClient(invalid_app, raise_server_exceptions=True) as client,
        pytest.raises(ValidationError),
    ):
        client.post(
            "/api/workspaces/default/sessions/s1/rewind/preview",
            json={"message_id": 11, "history_generation": 0},
        )
