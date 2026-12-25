"""Test-only FastAPI assembly wiring #64 search tools without touching app/v2_main.py."""

from contextlib import asynccontextmanager, contextmanager
from threading import Lock
from typing import Annotated

from fastapi import APIRouter, FastAPI, Path, Request, Response
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Receive, Scope, Send

from app.agent_core import AgentKernel, ModelBudgetConfig, SessionEventBus, ToolRegistry
from app.api import listings, viewings
from app.api.errors import translate_database_errors, translate_workspace_errors
from app.api.v2_sessions import create_v2_sessions_router
from app.db import (
    DatabaseSettings,
    LegacyDatabaseError,
    sqlite_database_path,
    use_database_settings,
)
from app.llm import ModelProvider
from app.rental import workspaces
from app.rental_agent import workspaces as v2_workspaces
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.db_init import initialize_v2_database, reconcile_v2_startup
from app.rental_agent.search import (
    PlatformSearchPort,
    RentalSearchContextPolicy,
    register_search_tools,
)

WorkspaceId = Annotated[str, Path(pattern=workspaces.WORKSPACE_ID_PATTERN)]


class _NoStoreRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def route(request: Request) -> Response:
            try:
                response = await handler(request)
            except RequestValidationError as error:
                safe = RequestValidationError(
                    [
                        {key: value for key, value in item.items() if key != "input"}
                        for item in error.errors()
                    ]
                )
                response = await request_validation_exception_handler(request, safe)
            except StarletteHTTPException as error:
                error.headers = {**(error.headers or {}), "Cache-Control": "no-store"}
                raise
            response.headers.setdefault("Cache-Control", "no-store")
            return response

        return route


@contextmanager
def _workspace_errors():
    with (
        translate_workspace_errors(),
        translate_database_errors("工作区数据库暂时不可用。"),
    ):
        yield


def create_search_test_app(
    *,
    db_settings: V2DatabaseSettings,
    model_provider: ModelProvider | None,
    platform_search: PlatformSearchPort,
    event_bus: SessionEventBus | None = None,
    budget: ModelBudgetConfig | None = None,
    keepalive_seconds: float = 15.0,
) -> FastAPI:
    state: dict = {}
    kernel_lock = Lock()
    app_event_bus = event_bus or SessionEventBus(
        max_buffer_size=512, max_subscriber_queue_size=512
    )

    def _active_db() -> DatabaseSettings:
        return db_settings.to_database_settings()

    def _active_kernel() -> AgentKernel:
        kernel: AgentKernel | None = state.get("kernel")
        if kernel is not None:
            return kernel
        with kernel_lock:
            kernel = state.get("kernel")
            if kernel is None:
                active_db = _active_db()
                registry = ToolRegistry()
                register_search_tools(
                    registry,
                    db_settings=active_db,
                    platform_search=platform_search,
                )
                kernel = AgentKernel(
                    db_settings=active_db,
                    model_provider=model_provider,
                    event_bus=app_event_bus,
                    budget=budget,
                    tool_registry=registry,
                    context_policy=RentalSearchContextPolicy(db_settings=active_db),
                )
                state["kernel"] = kernel
            return kernel

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        active_db = _active_db()
        with use_database_settings(active_db, reject_v1=True):
            if active_db.backend == "sqlite":
                if active_db.auto_init:
                    await run_in_threadpool(initialize_v2_database, db_settings)
                if sqlite_database_path(active_db).is_file():
                    await run_in_threadpool(reconcile_v2_startup, db_settings)
            else:
                await run_in_threadpool(reconcile_v2_startup, db_settings)
        try:
            yield
        finally:
            with kernel_lock:
                kernel: AgentKernel | None = state.pop("kernel", None)
            if kernel is not None:
                await run_in_threadpool(kernel.shutdown)

    class _DynamicDbMiddleware:
        def __init__(self, app: ASGIApp) -> None:
            self.app = app

        async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
            if scope["type"] not in ("http", "websocket"):
                await self.app(scope, receive, send)
                return
            with use_database_settings(_active_db(), reject_v1=True):
                await self.app(scope, receive, send)

    app = FastAPI(title="V2 Search Test App", lifespan=lifespan)
    app.add_middleware(_DynamicDbMiddleware)

    @app.exception_handler(LegacyDatabaseError)
    async def handle_legacy_database_error(
        _: Request, error: LegacyDatabaseError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            headers={"Cache-Control": "no-store"},
            content={
                "detail": {
                    "code": error.code,
                    "message": str(error),
                    "markers": list(error.markers),
                }
            },
        )

    ws_router = APIRouter(prefix="/api/workspaces", route_class=_NoStoreRoute)

    @ws_router.get("")
    def list_workspaces() -> list[workspaces.Workspace]:
        with _workspace_errors():
            return v2_workspaces.list_workspaces()

    @ws_router.post("", status_code=201)
    def create_workspace(data: workspaces.WorkspaceCreate) -> workspaces.Workspace:
        with _workspace_errors():
            return v2_workspaces.create_workspace(data)

    @ws_router.patch("/{workspace_id}")
    def update_workspace(
        workspace_id: WorkspaceId, data: workspaces.WorkspaceUpdate
    ) -> workspaces.Workspace:
        with _workspace_errors():
            return v2_workspaces.update_workspace(workspace_id, data)

    app.include_router(ws_router)
    app.include_router(
        create_v2_sessions_router(
            _active_kernel,
            route_class=_NoStoreRoute,
            keepalive_seconds=keepalive_seconds,
        )
    )
    app.include_router(listings.shared_router)
    app.include_router(viewings.router)
    return app
