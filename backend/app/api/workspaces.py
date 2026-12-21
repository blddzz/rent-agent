from contextlib import contextmanager
from typing import Annotated, Literal

from fastapi import APIRouter, Path, Query, Request, Response
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel
from starlette.exceptions import HTTPException

from app.agent import rewind as history
from app.agent import store
from app.agent.errors import AgentError
from app.agent.models import (
    ContinueTaskInput,
    PendingActionView,
    ReviseTaskInput,
    RewindChanged,
    RewindPreview,
    RewindResult,
    RewindTurnInput,
    SaveSelection,
    SessionSummary,
    SessionView,
    StreamTurnInput,
    TaskInputBody,
    TaskInputReceipt,
    WorkspaceSessionCreate,
    WorkspaceSessionCreated,
    WorkspaceSessionUpdate,
)
from app.agent.service import (
    resolve_workspace_action,
    revise_viewing_task,
    stop_viewing_task,
)
from app.agent.stream import cancel_turn
from app.agent.task_inputs import accept_task_input, continue_task
from app.agent.workspace_compat import (
    delete_v1_workspace_agent_rows,
    load_v1_session_stats,
    protect_v1_preferences_changes,
)
from app.api.agent import (
    SessionId,
    begin_turn_stream,
    safe_turn_validation_error,
    session_errors,
)
from app.api.errors import translate_database_errors, translate_workspace_errors
from app.api.listings import translate_listing_errors
from app.api.viewings import translate_viewing_errors
from app.integrations import workspace_docs
from app.integrations.model import settings
from app.rental import workspaces

workspace_docs.register_default_ports()

WorkspaceId = Annotated[str, Path(pattern=workspaces.WORKSPACE_ID_PATTERN)]


class NoStoreRoute(APIRoute):
    @staticmethod
    def safe_validation_error(error: RequestValidationError) -> RequestValidationError:
        return safe_turn_validation_error(error)

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def route(request: Request) -> Response:
            try:
                response = await handler(request)
            except RequestValidationError as error:
                response = await request_validation_exception_handler(
                    request, self.safe_validation_error(error)
                )
            except HTTPException as error:
                error.headers = {**(error.headers or {}), "Cache-Control": "no-store"}
                raise
            response.headers.setdefault("Cache-Control", "no-store")
            return response

        return route


router = APIRouter(prefix="/api/workspaces", route_class=NoStoreRoute)


class Deleted(BaseModel):
    deleted: Literal[True] = True
    id: str


@contextmanager
def workspace_errors():
    with (
        translate_workspace_errors(),
        translate_database_errors("工作区数据库暂时不可用。"),
    ):
        yield


@router.get("")
def list_workspaces() -> list[workspaces.Workspace]:
    with workspace_errors():
        return workspaces.list_workspaces(session_stats=load_v1_session_stats)


@router.post("", status_code=201)
def create_workspace(data: workspaces.WorkspaceCreate) -> workspaces.Workspace:
    with workspace_errors():
        return workspaces.create_workspace(data, session_stats=load_v1_session_stats)


@router.patch("/{workspace_id}")
def update_workspace(
    workspace_id: WorkspaceId, data: workspaces.WorkspaceUpdate
) -> workspaces.Workspace:
    with workspace_errors():
        return workspaces.update_workspace(
            workspace_id,
            data,
            session_stats=load_v1_session_stats,
            on_manual_update=protect_v1_preferences_changes,
        )


@router.delete("/{workspace_id}")
def delete_workspace(workspace_id: WorkspaceId) -> Deleted:
    with workspace_errors():
        workspaces.delete_workspace(
            workspace_id,
            before_workspace_delete=delete_v1_workspace_agent_rows,
        )
    return Deleted(id=workspace_id)


@router.get("/{workspace_id}/sessions")
def list_sessions(workspace_id: WorkspaceId) -> list[SessionSummary]:
    with session_errors():
        return store.list_workspace_sessions(workspace_id, settings().mode)


@router.post("/{workspace_id}/sessions", status_code=201)
def create_session(
    workspace_id: WorkspaceId, data: WorkspaceSessionCreate | None = None
) -> WorkspaceSessionCreated:
    with session_errors():
        return store.create_workspace_session(
            workspace_id, data.title if data else None
        )


@router.get("/{workspace_id}/sessions/{session_id}")
def read_session(
    workspace_id: WorkspaceId,
    session_id: SessionId,
    before: Annotated[int | None, Query(ge=1)] = None,
) -> SessionView:
    with session_errors():
        return store.read_session(
            session_id, None, before, settings().mode, workspace_id=workspace_id
        )


@router.patch("/{workspace_id}/sessions/{session_id}")
def rename_session(
    workspace_id: WorkspaceId, session_id: SessionId, data: WorkspaceSessionUpdate
) -> SessionSummary:
    with session_errors():
        return store.rename_workspace_session(
            workspace_id, session_id, data.title, settings().mode
        )


@router.post("/{workspace_id}/sessions/{session_id}/rewind/preview")
def preview_rewind_session(
    workspace_id: WorkspaceId, session_id: SessionId, data: RewindTurnInput
) -> RewindPreview:
    with session_errors():
        return history.preview(session_id, None, data, workspace_id=workspace_id)


@router.post("/{workspace_id}/sessions/{session_id}/rewind")
def rewind_session(
    workspace_id: WorkspaceId, session_id: SessionId, data: RewindTurnInput
) -> RewindResult | RewindChanged:
    with session_errors():
        return history.confirm(
            session_id, None, data, settings().mode, workspace_id=workspace_id
        )


@router.delete("/{workspace_id}/sessions/{session_id}")
def archive_session(workspace_id: WorkspaceId, session_id: SessionId) -> Deleted:
    with session_errors():
        store.archive_workspace_session(workspace_id, session_id)
    return Deleted(id=session_id)


def _resolve_action(
    workspace_id: str,
    session_id: str,
    action_id: str,
    *,
    approve: bool,
    selection: SaveSelection | None = None,
) -> PendingActionView | JSONResponse:
    with session_errors(), translate_listing_errors(), translate_viewing_errors():
        try:
            return resolve_workspace_action(
                workspace_id,
                session_id,
                action_id,
                approve=approve,
                selected_ids=selection.selected_ids if selection else None,
            )
        except AgentError as error:
            if error.code not in {
                "action_already_approved",
                "action_already_rejected",
                "action_selection_conflict",
            }:
                raise
            return JSONResponse(
                status_code=error.status,
                content={"code": error.code, "message": str(error)},
            )


@router.post(
    "/{workspace_id}/sessions/{session_id}/approvals/{action_id}/approve",
    response_model=PendingActionView,
)
def approve_action(
    workspace_id: WorkspaceId,
    session_id: SessionId,
    action_id: str,
    selection: SaveSelection | None = None,
) -> PendingActionView | JSONResponse:
    return _resolve_action(
        workspace_id, session_id, action_id, approve=True, selection=selection
    )


@router.post(
    "/{workspace_id}/sessions/{session_id}/approvals/{action_id}/reject",
    response_model=PendingActionView,
)
def reject_action(
    workspace_id: WorkspaceId, session_id: SessionId, action_id: str
) -> PendingActionView | JSONResponse:
    return _resolve_action(workspace_id, session_id, action_id, approve=False)


@router.post("/{workspace_id}/sessions/{session_id}/tasks/{task_id}/stop")
def stop_task(
    workspace_id: WorkspaceId, session_id: SessionId, task_id: SessionId
) -> SessionView:
    with session_errors():
        return stop_viewing_task(workspace_id, session_id, task_id)


@router.post("/{workspace_id}/sessions/{session_id}/tasks/{task_id}/revise")
def revise_task(
    workspace_id: WorkspaceId,
    session_id: SessionId,
    task_id: SessionId,
    data: ReviseTaskInput,
) -> SessionView:
    with session_errors():
        return revise_viewing_task(workspace_id, session_id, task_id, data)


@router.post("/{workspace_id}/sessions/{session_id}/turns/stream")
def send_turn_stream(
    workspace_id: WorkspaceId, session_id: SessionId, data: StreamTurnInput
) -> StreamingResponse:
    return begin_turn_stream(session_id, None, data, workspace_id=workspace_id)


@router.post("/{workspace_id}/sessions/{session_id}/tasks/{task_id}/continue")
def continue_session_task(
    workspace_id: WorkspaceId,
    session_id: SessionId,
    task_id: SessionId,
    data: ContinueTaskInput,
) -> SessionView:
    with session_errors():
        continue_task(workspace_id, session_id, task_id, data.after_turn_id)
        return read_session(workspace_id, session_id)


@router.post("/{workspace_id}/sessions/{session_id}/tasks/{task_id}/steer")
def steer_task(
    workspace_id: WorkspaceId,
    session_id: SessionId,
    task_id: SessionId,
    data: TaskInputBody,
) -> TaskInputReceipt:
    with session_errors():
        return accept_task_input(workspace_id, session_id, task_id, "steer", data)


@router.post("/{workspace_id}/sessions/{session_id}/tasks/{task_id}/answer")
def answer_task(
    workspace_id: WorkspaceId,
    session_id: SessionId,
    task_id: SessionId,
    data: TaskInputBody,
) -> TaskInputReceipt:
    with session_errors():
        return accept_task_input(workspace_id, session_id, task_id, "answer", data)


@router.post("/{workspace_id}/sessions/{session_id}/turns/{request_id}/cancel")
def cancel_session_turn(
    workspace_id: WorkspaceId, session_id: SessionId, request_id: str
) -> dict:
    with session_errors():
        store.require_workspace_session(workspace_id, session_id)
        return cancel_turn(session_id, request_id)
