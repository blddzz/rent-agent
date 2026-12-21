import json
from contextlib import contextmanager
from pathlib import Path as FilePath
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, Response
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import StreamingResponse
from fastapi.routing import APIRoute
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.agent import rewind as history
from app.agent import service
from app.agent.models import (
    Credentials,
    RewindChanged,
    RewindPreview,
    RewindResult,
    RewindTurnInput,
    SessionView,
    StreamTurnInput,
    Turn,
    TurnInput,
    TurnRequest,
)
from app.agent.service import run_turn
from app.agent.store import (
    AgentError,
    create_session,
    read_session,
    register_turn,
)
from app.agent.stream import TurnProgress, start_turn, stream_turn
from app.api.errors import translate_database_errors, translate_workspace_errors
from app.integrations.model import settings


def safe_turn_validation_error(error: RequestValidationError) -> RequestValidationError:
    if not isinstance(error.body, dict) or "attachments" not in error.body:
        return error
    return RequestValidationError(
        [
            {key: value for key, value in detail.items() if key != "input"}
            for detail in error.errors()
        ]
    )


class AgentRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def route(request: Request) -> Response:
            try:
                return await handler(request)
            except RequestValidationError as error:
                return await request_validation_exception_handler(
                    request, safe_turn_validation_error(error)
                )

        return route


router = APIRouter(prefix="/api/agent", route_class=AgentRoute)
bearer = HTTPBearer(auto_error=False)
SessionId = Annotated[str, Path(pattern=r"^[a-f0-9]{32}$")]


def require_token(
    auth: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> str:
    if auth is None or len(auth.credentials) > 100:
        raise HTTPException(
            status_code=401,
            detail={"code": "session_unauthorized", "message": "请提供会话凭据。"},
        )
    return auth.credentials


Token = Annotated[str, Depends(require_token)]


@contextmanager
def session_errors():
    try:
        with (
            translate_workspace_errors(),
            translate_database_errors("会话数据库暂时不可用。"),
        ):
            yield
    except AgentError as error:
        raise HTTPException(
            status_code=error.status, detail={"code": error.code, "message": str(error)}
        ) from error


@router.post("/sessions", status_code=201)
def new_session(response: Response) -> Credentials:
    response.headers["Cache-Control"] = "no-store"
    with session_errors():
        return create_session()


@router.get("/sessions/{session_id}")
def session(
    session_id: SessionId,
    token: Token,
    response: Response,
    before: Annotated[int | None, Query(ge=1)] = None,
) -> SessionView:
    response.headers["Cache-Control"] = "no-store"
    with session_errors():
        return read_session(session_id, token, before, settings().mode)


@router.post("/sessions/{session_id}/turns", status_code=201)
def send_turn(
    session_id: SessionId, token: Token, data: TurnInput, response: Response
) -> Turn:
    response.headers["Cache-Control"] = "no-store"
    with session_errors():
        if data.attachments or data.exclude_listing_ids:
            return run_turn(
                session_id,
                token,
                data.text,
                attachments=data.attachments,
                exclude_listing_ids=data.exclude_listing_ids,
            )
        return run_turn(session_id, token, data.text)


@router.post("/sessions/{session_id}/rewind/preview")
def preview_rewind(
    session_id: SessionId, token: Token, data: RewindTurnInput, response: Response
) -> RewindPreview:
    response.headers["Cache-Control"] = "no-store"
    with session_errors():
        return history.preview(session_id, token, data)


@router.post("/sessions/{session_id}/rewind")
def rewind(
    session_id: SessionId, token: Token, data: RewindTurnInput, response: Response
) -> RewindResult | RewindChanged:
    response.headers["Cache-Control"] = "no-store"
    with session_errors():
        return history.confirm(session_id, token, data, settings().mode)


@router.post("/sessions/{session_id}/turns/stream")
def send_turn_stream(session_id: SessionId, token: Token, data: StreamTurnInput):
    return begin_turn_stream(session_id, token, data)


def begin_turn_stream(
    session_id: str,
    token: str | None,
    data: StreamTurnInput,
    *,
    workspace_id: str | None = None,
) -> StreamingResponse:
    # Registration and dispatch run in the same synchronous handler. The SSE
    # subscriber may disappear at any point without abandoning a committed request.
    with session_errors():
        request = register_turn(
            session_id,
            token,
            data.request_id,
            data.display_text,
            exclude_listing_ids=data.exclude_listing_ids,
            workspace_id=workspace_id,
            **(
                {"task_mode": service.settings().mode}
                if workspace_id is not None
                else {}
            ),
        )
    progress = None
    if request.status == "running":
        progress = start_turn(
            session_id,
            token,
            request,
            workspace_id=workspace_id,
            exclude_listing_ids=data.exclude_listing_ids,
            text=data.text if data.attachments else None,
            attachments=data.attachments,
        )
    return session_stream_response(session_id, request, progress)


def session_stream_response(
    session_id: str, request: TurnRequest, progress: TurnProgress | None = None
) -> StreamingResponse:
    return StreamingResponse(
        stream_turn(session_id, request, progress),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"},
    )


@router.get("/evaluation")
def evaluation(response: Response) -> dict:
    response.headers["Cache-Control"] = "no-store"
    directory = FilePath(__file__).resolve().parents[2] / "evals" / "results"
    return {
        "reports": [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(directory.glob("*.json"))
        ]
    }
