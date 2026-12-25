"""Default rent-agent service. The legacy V1 service remains in app.main."""

import asyncio
import logging
import math
from contextlib import asynccontextmanager, contextmanager, suppress
from pathlib import Path as FilePath
from threading import Condition, Lock, Thread
from typing import Annotated, Literal, Protocol
from uuid import uuid4

from fastapi import (
    APIRouter,
    FastAPI,
    Path,
    Request,
    Response,
)
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.agent_core import (
    AgentKernel,
    Dispatcher,
    ModelBudgetConfig,
    SessionEventBus,
    WritePolicy,
)
from app.agent_core.recovery import RecoveryReport
from app.api import listings, viewings
from app.api.errors import translate_database_errors, translate_workspace_errors
from app.api.v2_candidates import create_candidate_router
from app.api.v2_knowledge import create_v2_knowledge_routers
from app.api.v2_model import create_v2_model_router
from app.api.v2_model_settings import create_v2_model_settings_router
from app.api.v2_sessions import create_v2_sessions_router
from app.db import (
    BACKEND_DIR,
    DatabaseSettings,
    LegacyDatabaseError,
    assert_not_v1_sqlite,
    sqlite_database_path,
    use_database_settings,
)
from app.integrations.embeddings import EmbeddingClient
from app.llm import ModelProvider
from app.rental import memories, skills, workspaces
from app.rental.candidate_facts import CandidateFactsService
from app.rental_agent import workspaces as v2_workspaces
from app.rental_agent.approval_setup import (
    RENTAL_APPROVAL_REQUIRED_MESSAGE,
    build_write_policy,
)
from app.rental_agent.candidate_setup import create_candidate_service
from app.rental_agent.compaction import build_v2_compactor
from app.rental_agent.config import V2DatabaseSettings, get_v2_database_settings
from app.rental_agent.db_init import initialize_v2_database, reconcile_v2_startup
from app.rental_agent.instance_recovery import (
    DEFAULT_LEASE_KEEPALIVE_SECONDS,
    InstanceLease,
    InstanceLeaseLostError,
    InstanceLockError,
    acquire_instance_lease,
    reconcile_v2_recovery,
)
from app.rental_agent.knowledge import V2KnowledgeService
from app.rental_agent.model_config import (
    RENTAL_MODEL_CONFIG_HINT,
    V2ModelConfigView,
    V2ModelSettings,
    build_v2_model_config_hint,
    build_v2_model_config_view,
    build_v2_model_provider,
)
from app.rental_agent.model_preferences import ModelPreferencesStore
from app.rental_agent.search import PlatformSearchPort
from app.rental_agent.tool_setup import (
    build_v2_context_policy,
    build_v2_tool_registry,
)
from app.rental_agent.vectors import (
    V2VectorSettings,
    get_v2_vector_settings,
    resolve_v2_chroma_path,
)

logger = logging.getLogger(__name__)
WorkspaceId = Annotated[str, Path(pattern=workspaces.WORKSPACE_ID_PATTERN)]


class V2NoStoreRoute(APIRoute):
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


class Deleted(BaseModel):
    deleted: Literal[True] = True
    id: str


class V2MigrationView(BaseModel):
    version: int
    name: str
    applied_at: str


class V2Status(BaseModel):
    engine: Literal["v2"] = "v2"
    db_backend: Literal["sqlite", "mysql"]
    db_target: str
    chroma_dir: str
    migrations: list[V2MigrationView]
    model_configured: bool = False
    model_config_hint: str | None = RENTAL_MODEL_CONFIG_HINT


@contextmanager
def _workspace_errors():
    with (
        translate_workspace_errors(),
        translate_database_errors("工作区数据库暂时不可用。"),
    ):
        yield


def _memories_router() -> APIRouter:
    router = APIRouter(
        prefix="/api/workspaces/{workspace_id}/memories", route_class=V2NoStoreRoute
    )

    @router.get("")
    def list_memories(workspace_id: WorkspaceId) -> list[memories.WorkspaceMemory]:
        with _workspace_errors():
            return memories.list_memories(workspace_id)

    @router.post("", status_code=201)
    def create_memory(
        workspace_id: WorkspaceId, data: memories.WorkspaceMemoryCreate
    ) -> memories.WorkspaceMemory:
        with _workspace_errors():
            return memories.create_memory(workspace_id, data)

    @router.patch("/{memory_id}")
    def update_memory(
        workspace_id: WorkspaceId, memory_id: str, data: memories.WorkspaceMemoryUpdate
    ) -> memories.WorkspaceMemory:
        with _workspace_errors():
            return memories.update_memory(workspace_id, memory_id, data)

    @router.delete("/{memory_id}")
    def delete_memory(workspace_id: WorkspaceId, memory_id: str) -> Deleted:
        with _workspace_errors():
            memories.delete_memory(workspace_id, memory_id)
        return Deleted(id=memory_id)

    return router


def _skills_router() -> APIRouter:
    router = APIRouter(
        prefix="/api/workspaces/{workspace_id}/skills", route_class=V2NoStoreRoute
    )

    @router.get("")
    def list_skills(workspace_id: WorkspaceId) -> list[skills.WorkspaceSkill]:
        with _workspace_errors():
            return skills.list_skills(workspace_id)

    @router.post("", status_code=201)
    def create_skill(
        workspace_id: WorkspaceId, data: skills.WorkspaceSkillCreate
    ) -> skills.WorkspaceSkill:
        with _workspace_errors():
            return skills.create_skill(workspace_id, data)

    @router.patch("/{skill_id}")
    def update_skill(
        workspace_id: WorkspaceId, skill_id: str, data: skills.WorkspaceSkillUpdate
    ) -> skills.WorkspaceSkill:
        with _workspace_errors():
            return skills.update_skill(workspace_id, skill_id, data)

    @router.delete("/{skill_id}", response_model=Deleted)
    def delete_skill(
        workspace_id: WorkspaceId, skill_id: str
    ) -> Deleted | JSONResponse:
        with _workspace_errors():
            try:
                skills.delete_skill(workspace_id, skill_id)
            except workspaces.WorkspaceError as error:
                if error.code != "builtin_skill_protected":
                    raise
                return JSONResponse(
                    status_code=error.status,
                    content={"code": error.code, "message": str(error)},
                )
        return Deleted(id=skill_id)

    return router


class _UnsetType:
    pass


class _Shutdownable(Protocol):
    def shutdown(self) -> None: ...


class InstanceShuttingDownError(RuntimeError):
    code = "instance_shutting_down"

    def __init__(self) -> None:
        super().__init__("服务正在关闭，请稍后重试。")


_UNSET = _UnsetType()


class _EmbeddingClientSlot:
    """Thread-safe active embedding client holder with leaf locking (store._lock -> slot._lock)."""

    def __init__(
        self,
        store: ModelPreferencesStore,
        *,
        initial: EmbeddingClient | None = None,
    ) -> None:
        self._store = store
        self._initial = initial
        self._lock = Lock()
        self._client: EmbeddingClient | None = initial

    def get(self) -> EmbeddingClient:
        with self._lock:
            if self._client is not None:
                return self._client
        # Read store outside self._lock so store callbacks never invert lock ordering.
        built = self._store.build_embedding_client().with_endpoint_space()
        with self._lock:
            if self._client is None:
                self._client = built
            return self._client

    def replace(self, client: EmbeddingClient) -> None:
        prepared = client.with_endpoint_space()
        with self._lock:
            self._client = prepared

    def reset(self) -> None:
        with self._lock:
            self._client = self._initial


def _reset_lifespan_state(state: dict) -> None:
    for key in (
        "instance_lease",
        "boot_id",
        "recovery_report",
        "startup_chat_settings",
        "model_bundle",
        "model_settings",
        "knowledge_service",
    ):
        state.pop(key, None)
    state["events_shutdown_event"] = None
    state["events_loop"] = None
    state["kernel_stopper"] = None
    state["kernel_shutdown_started"] = False
    state["kernel_shutdown_error"] = None
    state["lifespan_token"] = None
    state["lifespan_active"] = False
    state["shutting_down"] = False
    state["lease_lost"] = False


async def _latch_startup_preferences(
    *,
    model_preferences: ModelPreferencesStore,
    model_provider: ModelProvider | None | _UnsetType,
    model_settings: V2ModelSettings | None,
    embedding_slot: _EmbeddingClientSlot | None,
    drain_cond: Condition,
    state: dict,
) -> None:
    # Latch chat settings at startup so a first-request PUT never switches
    # the active model before restart; initialize vector slot before yield.
    if isinstance(model_provider, _UnsetType):
        base_chat = model_settings if model_settings is not None else V2ModelSettings()
        latched_chat = await run_in_threadpool(
            model_preferences.apply_chat_settings, base_chat
        )
        with drain_cond:
            state["startup_chat_settings"] = latched_chat
    if embedding_slot is not None:
        await run_in_threadpool(embedding_slot.get)


def _resolve_v2_model_bundle(
    *,
    model_provider: ModelProvider | None | _UnsetType,
    model_settings: V2ModelSettings | None,
    model_preferences: ModelPreferencesStore | None,
    startup_chat_settings: V2ModelSettings | None,
    budget: ModelBudgetConfig | None,
    active_db: DatabaseSettings,
    chroma_path: FilePath,
    evaluation_results_dir: FilePath | None,
) -> tuple[ModelProvider | None, V2ModelSettings | None, ModelBudgetConfig, str]:
    # Distinguish omitted (production assembly) from explicit None / explicit provider
    # so offline tests never accidentally read local env vars or .env files.
    if model_provider is None:
        active_settings = model_settings
        active_budget = (
            budget
            if budget is not None
            else (
                active_settings.to_budget_config()
                if active_settings is not None
                else ModelBudgetConfig()
            )
        )
        hint = build_v2_model_config_hint(active_settings)
        return None, active_settings, active_budget, hint

    if not isinstance(model_provider, _UnsetType):
        active_settings = model_settings
        active_budget = (
            budget
            if budget is not None
            else (
                active_settings.to_budget_config()
                if active_settings is not None
                else ModelBudgetConfig()
            )
        )
        return (
            model_provider,
            active_settings,
            active_budget,
            RENTAL_MODEL_CONFIG_HINT,
        )

    if model_preferences is not None:
        active_settings = (
            startup_chat_settings
            if startup_chat_settings is not None
            else model_preferences.apply_chat_settings(
                model_settings if model_settings is not None else V2ModelSettings()
            )
        )
        hint = RENTAL_MODEL_CONFIG_HINT
    else:
        active_settings = (
            model_settings if model_settings is not None else V2ModelSettings()
        )
        hint = build_v2_model_config_hint(active_settings)
    active_budget = budget if budget is not None else active_settings.to_budget_config()
    protected: tuple[FilePath, ...] = (chroma_path,)
    if active_db.backend == "sqlite":
        protected = (sqlite_database_path(active_db), *protected)
    if evaluation_results_dir is not None:
        protected = (*protected, evaluation_results_dir)
    provider = build_v2_model_provider(active_settings, protected_paths=protected)
    return provider, active_settings, active_budget, hint


def create_v2_app(
    *,
    db_settings: V2DatabaseSettings | None = None,
    vector_settings: V2VectorSettings | None = None,
    model_provider: ModelProvider | None | _UnsetType = _UNSET,
    model_settings: V2ModelSettings | None = None,
    model_preferences: ModelPreferencesStore | None = None,
    platform_search: PlatformSearchPort | None = None,
    candidate_service: CandidateFactsService | None = None,
    embedding_client: EmbeddingClient | None = None,
    allow_online_embeddings: bool | None = None,
    dispatcher: Dispatcher | None = None,
    write_policy: WritePolicy | None = None,
    event_bus: SessionEventBus | None = None,
    budget: ModelBudgetConfig | None = None,
    evaluation_results_dir: FilePath | None = None,
    keepalive_seconds: float = 15.0,
    lease_keepalive_seconds: float = DEFAULT_LEASE_KEEPALIVE_SECONDS,
    boot_id: str | None = None,
) -> FastAPI:
    if not math.isfinite(lease_keepalive_seconds) or lease_keepalive_seconds <= 0:
        raise ValueError("lease_keepalive_seconds must be a finite positive number")
    state: dict = {
        "lifespan_active": False,
        "lifespan_token": None,
        "shutting_down": False,
        "lease_lost": False,
        "events_shutdown_event": None,
        "events_loop": None,
        "in_flight_http": 0,
        "kernel_shutdown_started": False,
        "kernel_stopper": None,
        "kernel_shutdown_error": None,
        "in_flight_tasks": set(),
    }
    kernel_lock = Lock()
    drain_cond = Condition(kernel_lock)
    candidate_lock = Lock()
    app_event_bus = event_bus or SessionEventBus()
    embedding_slot = (
        _EmbeddingClientSlot(model_preferences, initial=embedding_client)
        if model_preferences is not None
        else None
    )

    def _active_v2_db() -> V2DatabaseSettings:
        return db_settings if db_settings is not None else get_v2_database_settings()

    def _active_db() -> DatabaseSettings:
        return _active_v2_db().to_database_settings()

    def _active_candidates() -> CandidateFactsService:
        nonlocal candidate_service
        with candidate_lock:
            if candidate_service is None:
                candidate_service = create_candidate_service(_active_db())
            return candidate_service

    def _active_vector_settings() -> V2VectorSettings:
        if "vector_settings" not in state:
            state["vector_settings"] = (
                vector_settings
                if vector_settings is not None
                else get_v2_vector_settings()
            )
        return state["vector_settings"]

    def _active_chroma():
        if "chroma_path" not in state:
            state["chroma_path"] = resolve_v2_chroma_path(_active_vector_settings())
        return state["chroma_path"]

    def _active_allow_online_embeddings(
        resolved_provider: ModelProvider | None,
    ) -> bool | None:
        if model_preferences is not None:
            return False if allow_online_embeddings is False else None
        if allow_online_embeddings is not None:
            return allow_online_embeddings
        # Configuring chat alone never opts into legacy global RAG env settings;
        # only an explicitly injected embedding_client remains enabled by default.
        return (
            isinstance(model_provider, _UnsetType)
            and resolved_provider is not None
            and embedding_client is not None
        )

    def _get_model_bundle_unlocked() -> tuple[
        ModelProvider | None, V2ModelSettings | None, ModelBudgetConfig, str
    ]:
        if "model_bundle" not in state:
            bundle = _resolve_v2_model_bundle(
                model_provider=model_provider,
                model_settings=model_settings,
                model_preferences=model_preferences,
                startup_chat_settings=state.get("startup_chat_settings"),
                budget=budget,
                active_db=_active_db(),
                chroma_path=_active_chroma(),
                evaluation_results_dir=evaluation_results_dir,
            )
            state["model_bundle"] = bundle
            state["model_settings"] = bundle[1]
            if (
                model_preferences is not None
                and isinstance(model_provider, _UnsetType)
                and "startup_chat_settings" not in state
            ):
                state["startup_chat_settings"] = bundle[1]
        return state["model_bundle"]

    def _get_knowledge_service_unlocked() -> V2KnowledgeService:
        service: V2KnowledgeService | None = state.get("knowledge_service")
        if service is None:
            resolved_provider, _, _, hint = _get_model_bundle_unlocked()
            active_vec = _active_vector_settings()
            chroma_path = _active_chroma()
            service = V2KnowledgeService(
                vector_settings=active_vec,
                chroma_path=chroma_path,
                embedding_client=None
                if embedding_slot is not None
                else embedding_client,
                embedding_client_provider=(
                    embedding_slot.get if embedding_slot is not None else None
                ),
                model_provider=resolved_provider,
                allow_online_embeddings=_active_allow_online_embeddings(
                    resolved_provider
                ),
                model_config_hint=hint,
            )
            state["knowledge_service"] = service
        return service

    def _active_knowledge_service() -> V2KnowledgeService:
        service: V2KnowledgeService | None = state.get("knowledge_service")
        if service is not None:
            return service
        with kernel_lock:
            return _get_knowledge_service_unlocked()

    def _active_kernel() -> AgentKernel:
        with kernel_lock:
            if state.get("lease_lost"):
                raise InstanceLeaseLostError()
            if state.get("shutting_down"):
                raise InstanceShuttingDownError()
            kernel: AgentKernel | None = state.get("kernel")
            if kernel is not None:
                return kernel
            active_db = _active_db()
            resolved_provider, _, active_budget, hint = _get_model_bundle_unlocked()
            knowledge_service = _get_knowledge_service_unlocked()
            registry = build_v2_tool_registry(
                db_settings=active_db,
                knowledge_service=knowledge_service,
                platform_search=platform_search,
                candidate_service=_active_candidates(),
                allow_online_embeddings=_active_allow_online_embeddings(
                    resolved_provider
                ),
            )
            context_policy = build_v2_context_policy(db_settings=active_db)
            compactor = (
                build_v2_compactor(
                    db_settings=active_db,
                    model_provider=resolved_provider,
                    context_policy=context_policy,
                    tool_registry=registry,
                    event_bus=app_event_bus,
                )
                if resolved_provider is not None
                else None
            )
            active_boot_id: str | None = state.get("boot_id")
            kernel = AgentKernel(
                db_settings=active_db,
                model_provider=resolved_provider,
                event_bus=app_event_bus,
                boot_id=active_boot_id,
                budget=active_budget,
                model_config_hint=hint,
                approval_required_message=RENTAL_APPROVAL_REQUIRED_MESSAGE,
                tool_registry=registry,
                write_policy=(
                    write_policy if write_policy is not None else build_write_policy()
                ),
                context_policy=context_policy,
                budget_compactor=compactor,
                context_recovery_policy=compactor,
                dispatcher=dispatcher,
            )
            state["kernel"] = kernel
            return kernel

    def _model_config_view() -> V2ModelConfigView:
        kernel = _active_kernel()
        chroma_path = _active_chroma()
        active_settings: V2ModelSettings | None = state.get("model_settings")
        return build_v2_model_config_view(
            settings=active_settings,
            model_configured=kernel.model_configured,
            model_config_hint=kernel.model_config_hint,
            budget=kernel.budget,
            chroma_dir=chroma_path.name,
        )

    def _run_kernel_shutdown(kernel: _Shutdownable) -> None:
        try:
            kernel.shutdown()
        except BaseException as error:
            with drain_cond:
                state["kernel_shutdown_error"] = error

    def _ensure_kernel_stopping_unlocked() -> Thread | None:
        kernel: _Shutdownable | None = state.pop("kernel", None)
        if kernel is not None and not state.get("kernel_shutdown_started"):
            state["kernel_shutdown_started"] = True
            stopper = Thread(
                target=_run_kernel_shutdown,
                args=(kernel,),
                name="v2-kernel-shutdown",
                daemon=True,
            )
            state["kernel_stopper"] = stopper
            stopper.start()
        return state.get("kernel_stopper")

    def _handle_lease_lost(_lost_lease: InstanceLease, token: object) -> None:
        with drain_cond:
            if state.get("lifespan_token") is not token:
                return
            state["lease_lost"] = True
            state["shutting_down"] = True
            events_shutdown_event: asyncio.Event | None = state.get(
                "events_shutdown_event"
            )
            events_loop: asyncio.AbstractEventLoop | None = state.get("events_loop")
            _ensure_kernel_stopping_unlocked()
        if events_shutdown_event is not None and events_loop is not None:
            with suppress(RuntimeError):
                events_loop.call_soon_threadsafe(events_shutdown_event.set)

    async def _send_unavailable(
        scope: Scope, receive: Receive, send: Send, *, lease_lost: bool
    ) -> None:
        error: InstanceLeaseLostError | InstanceShuttingDownError = (
            InstanceLeaseLostError() if lease_lost else InstanceShuttingDownError()
        )
        response = JSONResponse(
            status_code=503,
            headers={"Cache-Control": "no-store"},
            content={
                "detail": {
                    "code": error.code,
                    "message": str(error),
                }
            },
        )
        await response(scope, receive, send)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        token = object()
        events_shutdown_event = asyncio.Event()
        events_loop = asyncio.get_running_loop()
        with drain_cond:
            if state.get("lifespan_active"):
                raise InstanceLockError(
                    "app",
                    message="当前应用实例已启动，禁止重复进入生命周期。",
                )
            state["lifespan_active"] = True
            state["lifespan_token"] = token
            state["shutting_down"] = False
            state["lease_lost"] = False
            state["events_shutdown_event"] = events_shutdown_event
            state["events_loop"] = events_loop
            state["kernel_shutdown_started"] = False
            state["kernel_stopper"] = None
            state["kernel_shutdown_error"] = None
            state["instance_lease"] = None
        lease: InstanceLease | None = None
        startup_boot_id = (
            boot_id.strip()
            if boot_id and boot_id.strip()
            else f"boot_{uuid4().hex[:12]}"
        )
        try:
            active_v2 = _active_v2_db()
            active_db = active_v2.to_database_settings()
            _active_chroma()
            with use_database_settings(active_db, reject_v1=True):
                # Read-only V1 detection MUST happen before creating/acquiring any sidecar lock.
                if active_db.backend == "sqlite":
                    sqlite_path = sqlite_database_path(active_db)
                    if sqlite_path.is_file():
                        await run_in_threadpool(assert_not_v1_sqlite, sqlite_path)
                # Acquire single-instance DB ownership BEFORE init, migration checks, or recovery.
                lease = await run_in_threadpool(
                    acquire_instance_lease,
                    active_v2,
                    keepalive_seconds=lease_keepalive_seconds,
                    on_lost=lambda lost: _handle_lease_lost(lost, token),
                )
                with drain_cond:
                    state["instance_lease"] = lease
                    if state.get("lease_lost") or lease.lost:
                        raise InstanceLeaseLostError(target=lease.target)
                if active_db.backend == "sqlite":
                    if active_db.auto_init:
                        await run_in_threadpool(initialize_v2_database, active_v2)
                    if sqlite_database_path(active_db).is_file():
                        await run_in_threadpool(reconcile_v2_startup, active_v2)
                        if not await run_in_threadpool(lease.verify_ownership):
                            raise InstanceLeaseLostError(target=lease.target)
                        report = await run_in_threadpool(
                            reconcile_v2_recovery,
                            active_v2,
                            boot_id=startup_boot_id,
                        )
                    else:
                        report = RecoveryReport(boot_id=startup_boot_id)
                else:
                    await run_in_threadpool(reconcile_v2_startup, active_v2)
                    if not await run_in_threadpool(lease.verify_ownership):
                        raise InstanceLeaseLostError(target=lease.target)
                    report = await run_in_threadpool(
                        reconcile_v2_recovery,
                        active_v2,
                        boot_id=startup_boot_id,
                    )
                if lease.lost:
                    raise InstanceLeaseLostError(target=lease.target)
            if model_preferences is not None:
                await _latch_startup_preferences(
                    model_preferences=model_preferences,
                    model_provider=model_provider,
                    model_settings=model_settings,
                    embedding_slot=embedding_slot,
                    drain_cond=drain_cond,
                    state=state,
                )
            with drain_cond:
                if state.get("lease_lost") or lease.lost:
                    raise InstanceLeaseLostError(target=lease.target)
                state["boot_id"] = startup_boot_id
                state["recovery_report"] = report
            app_instance.state.boot_id = startup_boot_id
            app_instance.state.recovery_report = report
        except BaseException:
            if lease is not None:
                await run_in_threadpool(lease.release)
            with drain_cond:
                _reset_lifespan_state(state)
            if embedding_slot is not None:
                embedding_slot.reset()
            raise
        try:
            yield
        finally:
            loop = asyncio.get_running_loop()
            done_event = asyncio.Event()
            shutdown_result: dict[str, BaseException | None] = {"error": None}
            with drain_cond:
                state["shutting_down"] = True
                events_shutdown_event = state.get("events_shutdown_event")
                active_lease: InstanceLease | None = state.get("instance_lease")
                if state.get("lease_lost"):
                    _ensure_kernel_stopping_unlocked()
            if events_shutdown_event is not None:
                events_shutdown_event.set()

            def _shutdown_worker() -> None:
                shutdown_error: BaseException | None = None
                can_release = False
                try:
                    # Wait on a dedicated thread (never AnyIO's shared threadpool) until EVERY
                    # tracked HTTP request finishes AND kernel.shutdown() completes cleanly.
                    # Never release DB ownership on a fixed timeout while work may still write.
                    with drain_cond:
                        drain_cond.wait_for(lambda: state["in_flight_http"] == 0)
                        stopper = _ensure_kernel_stopping_unlocked()
                    if stopper is not None:
                        stopper.join()
                    with drain_cond:
                        shutdown_error = state.get("kernel_shutdown_error")
                    if shutdown_error is None:
                        can_release = True
                except BaseException as error:
                    shutdown_error = error
                finally:
                    if can_release:
                        try:
                            if active_lease is not None:
                                active_lease.release()
                        except BaseException as error:
                            if shutdown_error is None:
                                shutdown_error = error
                        finally:
                            reset_embedding_slot = False
                            with drain_cond:
                                if state.get("lifespan_token") is token:
                                    _reset_lifespan_state(state)
                                    reset_embedding_slot = True
                            if reset_embedding_slot and embedding_slot is not None:
                                embedding_slot.reset()
                            app_instance.state.boot_id = None
                    if shutdown_error is not None:
                        shutdown_result["error"] = shutdown_error
                    with suppress(RuntimeError):
                        loop.call_soon_threadsafe(done_event.set)

            # Even if lifespan awaiting done_event is cancelled (e.g. CancelledError),
            # _shutdown_worker keeps holding active_lease until all in-flight requests
            # and kernel workers actually unwind (or the process exits).
            Thread(
                target=_shutdown_worker,
                name="v2-instance-shutdown",
                daemon=True,
            ).start()
            await done_event.wait()
            if shutdown_result["error"] is not None:
                raise shutdown_result["error"]

    class DynamicV2DatabaseMiddleware:
        def __init__(self, app: ASGIApp) -> None:
            self.app = app

        async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
            scope_type = scope["type"]
            if scope_type not in ("http", "websocket"):
                await self.app(scope, receive, send)
                return
            if scope_type == "websocket":
                with drain_cond:
                    blocked = bool(
                        state.get("lease_lost") or state.get("shutting_down")
                    )
                if blocked:
                    await send({"type": "websocket.close", "code": 1013})
                    return
                await self.app(scope, receive, send)
                return

            is_sse_events = str(scope.get("path", "")).endswith("/events")
            is_mutating = str(scope.get("method", "GET")).upper() not in {
                "GET",
                "HEAD",
                "OPTIONS",
            }
            reject_lost: bool | None = None
            active_lease: InstanceLease | None = None
            active_events_shutdown_event: asyncio.Event | None = None
            with drain_cond:
                if state.get("lease_lost"):
                    reject_lost = True
                elif state.get("shutting_down"):
                    reject_lost = False
                else:
                    state["in_flight_http"] += 1
                    active_lease = state.get("instance_lease")
                    active_events_shutdown_event = state.get("events_shutdown_event")
            if reject_lost is not None:
                await _send_unavailable(scope, receive, send, lease_lost=reject_lost)
                return

            released = False

            def _release_tracking() -> None:
                nonlocal released
                if released:
                    return
                released = True
                with drain_cond:
                    state["in_flight_http"] -= 1
                    if state["in_flight_http"] == 0:
                        drain_cond.notify_all()

            async def _send_sse(message: Message) -> None:
                if message.get("type") == "http.response.start":
                    # DB snapshot loading completes before headers are sent; release tracking so
                    # long-lived in-memory SSE streams do not block graceful shutdown.
                    _release_tracking()
                await send(message)

            if is_sse_events:
                try:
                    scope["v2_events_shutdown_event"] = active_events_shutdown_event
                    with use_database_settings(_active_db(), reject_v1=True):
                        await self.app(scope, receive, _send_sse)
                finally:
                    _release_tracking()
                return

            # Shield non-SSE HTTP requests from raw asyncio.Task.cancel(): AnyIO's
            # CancelScope(shield=True) inside run_in_threadpool does NOT block raw
            # asyncio task cancellation, which would otherwise drop in_flight_http
            # to 0 while a sync worker thread is still writing to the database.
            disconnected = False
            active_receive: asyncio.Task[Message] | None = None

            async def _wrapped_receive() -> Message:
                nonlocal active_receive
                if disconnected:
                    return {"type": "http.disconnect"}

                async def _receive_once() -> Message:
                    return await receive()

                recv_task = asyncio.create_task(_receive_once())
                active_receive = recv_task
                try:
                    return await recv_task
                except asyncio.CancelledError:
                    if disconnected:
                        return {"type": "http.disconnect"}
                    raise
                finally:
                    if active_receive is recv_task:
                        active_receive = None

            async def _wrapped_send(message: Message) -> None:
                if disconnected:
                    return
                await send(message)

            async def _run_guarded_http() -> None:
                try:
                    if disconnected:
                        return
                    if (
                        is_mutating
                        and active_lease is not None
                        and active_lease.backend == "mysql"
                    ):
                        alive = await run_in_threadpool(active_lease.verify_ownership)
                        if not alive:
                            await _send_unavailable(
                                scope, _wrapped_receive, _wrapped_send, lease_lost=True
                            )
                            return
                        recheck_lost: bool | None = None
                        with drain_cond:
                            if state.get("lease_lost"):
                                recheck_lost = True
                            elif state.get("shutting_down"):
                                recheck_lost = False
                        if recheck_lost is not None:
                            await _send_unavailable(
                                scope,
                                _wrapped_receive,
                                _wrapped_send,
                                lease_lost=recheck_lost,
                            )
                            return
                    if disconnected:
                        return
                    with use_database_settings(_active_db(), reject_v1=True):
                        await self.app(scope, _wrapped_receive, _wrapped_send)
                except asyncio.CancelledError:
                    if not disconnected:
                        raise
                except Exception:
                    if not disconnected:
                        raise
                    logger.debug(
                        "Detached cancelled HTTP request ended with exception",
                        exc_info=True,
                    )
                finally:
                    _release_tracking()

            inner_task = asyncio.create_task(_run_guarded_http())
            in_flight_tasks: set[asyncio.Task[None]] = state["in_flight_tasks"]
            in_flight_tasks.add(inner_task)
            inner_task.add_done_callback(in_flight_tasks.discard)
            try:
                await asyncio.shield(inner_task)
            except asyncio.CancelledError:
                disconnected = True
                if active_receive is not None and not active_receive.done():
                    active_receive.cancel()
                raise

    v2_app = FastAPI(title="租房 Agent V2", lifespan=lifespan)
    v2_app.state.is_v2_app = True
    v2_app.state.boot_id = None
    v2_app.state.recovery_report = None
    v2_app.add_middleware(DynamicV2DatabaseMiddleware)

    @v2_app.exception_handler(InstanceLeaseLostError)
    async def handle_lease_lost_error(
        _: Request, error: InstanceLeaseLostError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            headers={"Cache-Control": "no-store"},
            content={
                "detail": {
                    "code": error.code,
                    "message": str(error),
                }
            },
        )

    @v2_app.exception_handler(InstanceShuttingDownError)
    async def handle_shutting_down_error(
        _: Request, error: InstanceShuttingDownError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            headers={"Cache-Control": "no-store"},
            content={
                "detail": {
                    "code": error.code,
                    "message": str(error),
                }
            },
        )

    @v2_app.exception_handler(LegacyDatabaseError)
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

    status_router = APIRouter(prefix="/api/v2", route_class=V2NoStoreRoute)

    @status_router.get("/status")
    def v2_status() -> V2Status:
        active_v2 = _active_v2_db()
        active_db = active_v2.to_database_settings()
        chroma_path = _active_chroma()
        with _workspace_errors():
            migrations = reconcile_v2_startup(active_v2)
        target = (
            sqlite_database_path(active_db).name
            if active_db.backend == "sqlite"
            else active_db.name
        )
        kernel = _active_kernel()
        return V2Status(
            db_backend=active_db.backend,
            db_target=target,
            chroma_dir=chroma_path.name,
            migrations=[
                V2MigrationView(
                    version=int(row["version"]),
                    name=row["name"],
                    applied_at=str(row["applied_at"]),
                )
                for row in migrations
            ],
            model_configured=kernel.model_configured,
            model_config_hint=kernel.model_config_hint,
        )

    # Resolve vector path lazily inside handlers so importing app.v2_main has no side effects.
    ws_router = APIRouter(prefix="/api/workspaces", route_class=V2NoStoreRoute)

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

    @ws_router.delete("/{workspace_id}")
    def delete_workspace(workspace_id: WorkspaceId) -> Deleted:
        with _workspace_errors():
            v2_workspaces.delete_workspace(workspace_id, chroma_path=_active_chroma())
        return Deleted(id=workspace_id)

    docs_router, knowledge_router, knowledge_status_router = (
        create_v2_knowledge_routers(
            _active_knowledge_service,
            route_class=V2NoStoreRoute,
        )
    )

    v2_app.include_router(status_router)
    v2_app.include_router(knowledge_status_router)
    v2_app.include_router(
        create_v2_model_router(
            _model_config_view,
            route_class=V2NoStoreRoute,
            evaluation_results_dir=evaluation_results_dir,
        )
    )
    if model_preferences is not None and embedding_slot is not None:
        v2_app.include_router(
            create_v2_model_settings_router(
                model_preferences,
                on_vector_updated=embedding_slot.replace,
            )
        )
    v2_app.include_router(ws_router)
    v2_app.include_router(
        create_candidate_router(_active_candidates, route_class=V2NoStoreRoute)
    )
    v2_app.include_router(
        create_v2_sessions_router(
            _active_kernel,
            route_class=V2NoStoreRoute,
            keepalive_seconds=keepalive_seconds,
        )
    )
    v2_app.include_router(_memories_router())
    v2_app.include_router(_skills_router())
    v2_app.include_router(docs_router)
    v2_app.include_router(knowledge_router)
    v2_app.include_router(listings.shared_router)
    v2_app.include_router(viewings.router)
    return v2_app


app = create_v2_app(model_preferences=ModelPreferencesStore(BACKEND_DIR / ".env"))
