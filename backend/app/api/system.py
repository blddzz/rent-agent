from typing import Literal

from fastapi import APIRouter, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.agent.runtime_settings import (
    AgentConfigUpdate,
    AgentConfigView,
    read_agent_config,
    reset_agent_config,
    save_agent_config,
)
from app.agent.tool_registry import TOOL_REGISTRY, ToolCategory
from app.api.errors import translate_database_errors
from app.db import get_database_settings
from app.integrations import listing_sources, model
from app.integrations.cache import get_external_cache
from app.integrations.embeddings import (
    RagEngineInfo,
    RagProbeResult,
    get_embedding_client,
)
from app.integrations.maps import (
    AMAP_ENDPOINT,
    AMAP_TOOLS,
    AmapProbeResult,
    MapSettings,
    probe_amap_mcp,
)
from app.rental.listings import ExternalProvider

_SYSTEM_PREFIX = "/api/system"


class SystemNoStoreMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not scope["path"].startswith(
            _SYSTEM_PREFIX + "/"
        ):
            await self.app(scope, receive, send)
            return

        async def send_no_store(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["Cache-Control"] = "no-store"
            await send(message)

        await self.app(scope, receive, send_no_store)


class SystemRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def route(request: Request) -> Response:
            try:
                return await handler(request)
            except RequestValidationError as error:
                details = []
                for issue in error.errors():
                    kind = issue["type"]
                    location = issue["loc"]
                    message = issue["msg"]
                    if kind == "extra_forbidden":
                        location = location[:-1]
                        message = "请求体包含未支持的字段。"
                    elif kind == "missing":
                        message = "缺少必填字段。"
                    elif kind in (
                        "json_invalid",
                        "model_attributes_type",
                        "model_type",
                    ):
                        message = "请求体须为有效的 JSON 对象。"
                    details.append({"type": kind, "loc": location, "msg": message})
                return JSONResponse(status_code=422, content={"detail": details})

        return route


router = APIRouter(prefix=_SYSTEM_PREFIX, route_class=SystemRoute)


class SystemStatus(BaseModel):
    db_backend: Literal["sqlite", "mysql"]
    cache_backend: Literal["memory", "redis"]
    agent_mode: Literal["demo", "model"]
    map_provider: Literal["demo", "amap"]
    listing_providers: list[ExternalProvider]


class BuiltinTool(BaseModel):
    name: str
    label: str
    category: ToolCategory
    description: str
    read_only: bool


class McpServer(BaseModel):
    id: str
    name: str
    transport: Literal["streamable_http"]
    endpoint: str
    mode: Literal["amap", "demo"]
    configured: bool
    tools: list[str]
    description: str


class SystemIntegrations(BaseModel):
    builtin_tools: list[BuiltinTool]
    mcp_servers: list[McpServer]
    rag_engine: RagEngineInfo
    agent_config: AgentConfigView


class McpProbe(AmapProbeResult):
    server_id: Literal["amap"] = "amap"


@router.get("/status")
def system_status() -> SystemStatus:
    return SystemStatus(
        db_backend=get_database_settings().backend,
        cache_backend=get_external_cache().backend,
        agent_mode=model.settings().mode,
        map_provider=MapSettings().provider,
        listing_providers=listing_sources.settings().enabled_providers(),
    )


@router.get("/integrations")
def system_integrations() -> SystemIntegrations:
    settings = MapSettings()
    agent_config = get_agent_config()
    return SystemIntegrations(
        builtin_tools=[
            BuiltinTool(
                name=spec.name,
                label=spec.label,
                category=spec.category,
                description=spec.description,
                read_only=spec.read_only,
            )
            for spec in TOOL_REGISTRY.values()
        ],
        mcp_servers=[
            McpServer(
                id="amap",
                name="高德地图 MCP",
                transport="streamable_http",
                endpoint=AMAP_ENDPOINT,
                mode=settings.provider,
                configured=settings.amap_configured,
                tools=list(AMAP_TOOLS),
                description="用于房源地址地理编码与公共交通单程通勤时长估算。",
            )
        ],
        rag_engine=get_embedding_client().status_info(),
        agent_config=agent_config,
    )


@router.get("/agent-config")
def get_agent_config() -> AgentConfigView:
    with translate_database_errors("暂时无法读取 Agent 配置。"):
        return read_agent_config()


@router.put("/agent-config")
def put_agent_config(data: AgentConfigUpdate) -> AgentConfigView:
    with translate_database_errors("暂时无法保存 Agent 配置。"):
        return save_agent_config(data)


@router.delete("/agent-config")
def delete_agent_config() -> AgentConfigView:
    with translate_database_errors("暂时无法重置 Agent 配置。"):
        return reset_agent_config()


@router.post("/mcp/amap/test")
async def test_amap_mcp() -> McpProbe:
    result = await probe_amap_mcp()
    return McpProbe(**result.model_dump())


@router.post("/rag/embedding/test")
def test_rag_embedding() -> RagProbeResult:
    return get_embedding_client().probe()
