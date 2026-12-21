"""HTTP + SSE router for V2 workspace sessions (#62)."""

from collections.abc import Callable
from contextlib import contextmanager
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Path, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.concurrency import run_in_threadpool

from app.agent_core import (
    AgentKernel,
    ApprovalView,
    CreateSessionRequest,
    KernelCommandError,
    RenameSessionRequest,
    SendMessageRequest,
    SendMessageResponse,
    SessionSummary,
    SessionView,
)
from app.agent_core.commands import (
    RevisionCommand,
    SteeringCommand,
    SteeringReceipt,
    StopCommand,
    TaskCommandReceipt,
)
from app.agent_core.rewind import (
    RewindCommand,
    RewindReceipt,
    RewindTarget,
)
from app.agent_core.rewind import (
    RewindPreview as KernelRewindPreview,
)
from app.api.errors import translate_database_errors, translate_workspace_errors
from app.api.v2_session_events import (
    MAX_SESSION_KEEPALIVE_SECONDS,
    create_session_event_stream_response,
)
from app.db import connect
from app.rental import workspaces
from app.rental_agent import workspaces as v2_workspaces
from app.rental_agent.approval_setup import RentalRewindEffect

WorkspaceId = Annotated[str, Path(pattern=workspaces.WORKSPACE_ID_PATTERN)]
SessionId = Annotated[str, Path(pattern=r"^[A-Za-z0-9_-]{1,64}$")]


class ApprovalDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    task_id: str = Field(min_length=1, max_length=64)
    batch_message_id: int = Field(ge=1, le=2**63 - 1)
    history_generation: int = Field(ge=0, le=2**63 - 1)
    client_request_id: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)
    ]
    decision: Literal["approve", "reject"]
    selected_snapshot_ids: list[str] | None = None
    confirmed_fields: dict[str, object] | None = None


# Rental V2 API contracts narrow kernel rewind effects to RentalRewindTarget
# while preserving the public OpenAPI schema names RewindEffect / RewindPreview.
class RewindEffect(RentalRewindEffect):
    model_config = ConfigDict(from_attributes=True, frozen=True)


class RewindPreview(KernelRewindPreview):
    model_config = ConfigDict(from_attributes=True)

    effects: list[RewindEffect]  # ty: ignore[incompatible-attribute-override]


@contextmanager
def _session_errors():
    with (
        translate_workspace_errors(),
        translate_database_errors("会话数据库暂时不可用。"),
    ):
        try:
            yield
        except KernelCommandError as error:
            detail: dict[str, object] = {
                "code": error.code,
                "message": str(error),
                **error.extra,
            }
            raise HTTPException(status_code=error.status, detail=detail) from error


def _require_workspace_exists(workspace_id: str) -> None:
    with connect() as connection, connection.cursor() as cursor:
        workspaces.require_workspace(cursor, workspace_id)


def create_v2_sessions_router(
    get_kernel: Callable[[], AgentKernel],
    *,
    route_class: type[APIRoute],
    keepalive_seconds: float = MAX_SESSION_KEEPALIVE_SECONDS,
) -> APIRouter:
    router = APIRouter(
        prefix="/api/workspaces/{workspace_id}/sessions",
        route_class=route_class,
    )

    @router.get("")
    def list_sessions(workspace_id: WorkspaceId) -> list[SessionSummary]:
        with _session_errors():
            _require_workspace_exists(workspace_id)
            return get_kernel().list_sessions(workspace_id)

    @router.post("", status_code=201)
    def create_session(
        workspace_id: WorkspaceId,
        data: CreateSessionRequest | None = None,
    ) -> SessionSummary:
        with _session_errors():
            title = data.title if data is not None else ""
            return v2_workspaces.create_workspace_session(workspace_id, title=title)

    @router.get("/{session_id}")
    def read_session(
        workspace_id: WorkspaceId,
        session_id: SessionId,
        before_message_id: Annotated[int | None, Query(ge=1)] = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> SessionView:
        with _session_errors():
            _require_workspace_exists(workspace_id)
            return get_kernel().get_session_view(
                workspace_id,
                session_id,
                before_message_id=before_message_id,
                limit=limit,
            )

    @router.patch("/{session_id}")
    def rename_session(
        workspace_id: WorkspaceId,
        session_id: SessionId,
        data: RenameSessionRequest,
    ) -> SessionSummary:
        with _session_errors():
            _require_workspace_exists(workspace_id)
            return get_kernel().rename_session(workspace_id, session_id, data.title)

    @router.delete("/{session_id}")
    def archive_session(workspace_id: WorkspaceId, session_id: SessionId) -> dict:
        with _session_errors():
            _require_workspace_exists(workspace_id)
            get_kernel().archive_session(workspace_id, session_id)
        return {"deleted": True, "id": session_id}

    @router.post(
        "/{session_id}/messages",
        response_model=SendMessageResponse,
    )
    def send_message(
        workspace_id: WorkspaceId,
        session_id: SessionId,
        data: SendMessageRequest,
    ) -> JSONResponse:
        with _session_errors():
            _require_workspace_exists(workspace_id)
            result = get_kernel().submit_message(
                workspace_id,
                session_id,
                client_request_id=data.client_request_id,
                history_generation=data.history_generation,
                text=data.text,
                attachments=data.attachments,
            )
        return JSONResponse(
            status_code=200 if result.deduplicated else 202,
            content=result.model_dump(mode="json"),
        )

    @router.post("/{session_id}/approvals/{approval_id}/decision", status_code=202)
    def decide_approval(
        workspace_id: WorkspaceId,
        session_id: SessionId,
        approval_id: Annotated[str, Path(pattern=r"^[A-Za-z0-9_-]{1,64}$")],
        data: ApprovalDecision,
    ) -> ApprovalView:
        options: dict[str, object] = {}
        if "selected_snapshot_ids" in data.model_fields_set:
            options["selected_snapshot_ids"] = data.selected_snapshot_ids
        if data.confirmed_fields is not None:
            options["confirmed_fields"] = data.confirmed_fields
        with _session_errors():
            return get_kernel().decide_approval(
                workspace_id,
                session_id,
                approval_id=approval_id,
                task_id=data.task_id,
                batch_message_id=data.batch_message_id,
                history_generation=data.history_generation,
                client_request_id=data.client_request_id,
                decision=data.decision,
                decision_options=options or None,
            )

    @router.post("/{session_id}/steering", response_model=SteeringReceipt)
    def steer_task(
        workspace_id: WorkspaceId,
        session_id: SessionId,
        data: SteeringCommand,
    ) -> JSONResponse:
        with _session_errors():
            _require_workspace_exists(workspace_id)
            result = get_kernel().steer_task(
                workspace_id,
                session_id,
                task_id=data.task_id,
                history_generation=data.history_generation,
                client_request_id=data.client_request_id,
                text=data.text,
            )
        return JSONResponse(
            status_code=200 if result.deduplicated else 202,
            content=result.model_dump(mode="json"),
        )

    @router.post("/{session_id}/revise", response_model=TaskCommandReceipt)
    def revise_task(
        workspace_id: WorkspaceId,
        session_id: SessionId,
        data: RevisionCommand,
    ) -> JSONResponse:
        with _session_errors():
            _require_workspace_exists(workspace_id)
            result = get_kernel().revise_task(
                workspace_id,
                session_id,
                task_id=data.task_id,
                approval_id=data.approval_id,
                history_generation=data.history_generation,
                client_request_id=data.client_request_id,
                text=data.text,
            )
        return JSONResponse(
            status_code=200 if result.deduplicated else 202,
            content=result.model_dump(mode="json"),
        )

    @router.post("/{session_id}/stop", response_model=TaskCommandReceipt)
    def stop_task(
        workspace_id: WorkspaceId,
        session_id: SessionId,
        data: StopCommand,
    ) -> JSONResponse:
        with _session_errors():
            _require_workspace_exists(workspace_id)
            result = get_kernel().stop_task(
                workspace_id,
                session_id,
                task_id=data.task_id,
                history_generation=data.history_generation,
                client_request_id=data.client_request_id,
            )
        return JSONResponse(
            status_code=200 if result.deduplicated else 202,
            content=result.model_dump(mode="json"),
        )

    @router.post("/{session_id}/rewind/preview", response_model=RewindPreview)
    def preview_rewind(
        workspace_id: WorkspaceId, session_id: SessionId, data: RewindTarget
    ) -> RewindPreview:
        with _session_errors():
            _require_workspace_exists(workspace_id)
            preview = get_kernel().preview_rewind(
                workspace_id, session_id, data.message_id, data.history_generation
            )
            return RewindPreview.model_validate(preview)

    @router.post("/{session_id}/rewind", response_model=RewindReceipt)
    def rewind_session(
        workspace_id: WorkspaceId, session_id: SessionId, data: RewindCommand
    ) -> RewindReceipt:
        with _session_errors():
            _require_workspace_exists(workspace_id)
            return get_kernel().rewind_session(workspace_id, session_id, data)

    @router.get("/{session_id}/events")
    async def stream_session_events(
        request: Request,
        workspace_id: WorkspaceId,
        session_id: SessionId,
        buffer_instance_id: Annotated[str | None, Query()] = None,
        after_seq: Annotated[int | None, Query()] = None,
    ) -> StreamingResponse:
        def _load_stream_context() -> tuple[AgentKernel, SessionView]:
            with _session_errors():
                _require_workspace_exists(workspace_id)
                kernel = get_kernel()
                snapshot = kernel.get_session_view(workspace_id, session_id, limit=1)
                return kernel, snapshot

        kernel, snapshot = await run_in_threadpool(_load_stream_context)

        return create_session_event_stream_response(
            request,
            event_bus=kernel.event_bus,
            session_id=session_id,
            history_generation=snapshot.history_generation,
            buffer_instance_id=buffer_instance_id,
            after_seq=after_seq,
            keepalive_seconds=keepalive_seconds,
        )

    return router
