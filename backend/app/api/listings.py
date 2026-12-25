import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, Response
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import StreamingResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel

from app.api.errors import translate_database_errors, translate_workspace_errors
from app.integrations import listing_sources, source_auth
from app.integrations.browser_sources import BrowserProvider
from app.integrations.maps import get_map_provider
from app.rental import comparison, listings
from app.rental.commute import MapProvider, MapResolveRequest, MapResolveResult
from app.rental.workspaces import DEFAULT_WORKSPACE, WORKSPACE_ID_PATTERN

_shared_routes = APIRouter()
shared_router = APIRouter(prefix="/api")
router = APIRouter(prefix="/api")
WorkspaceQuery = Annotated[str, Query(pattern=WORKSPACE_ID_PATTERN)]


def _sse(event: str, data: BaseModel | dict) -> str:
    payload = (
        data.model_dump_json()
        if isinstance(data, BaseModel)
        else json.dumps(data, ensure_ascii=False)
    )
    return f"event: {event}\ndata: {payload}\n\n"


def _sse_error(error: listing_sources.ListingSourceError) -> str:
    return _sse(
        "error",
        {
            "code": error.code,
            "message": str(error),
            "status": error.status,
            "setup_command": error.setup_command,
        },
    )


def _event_stream(events: Iterator[str]) -> StreamingResponse:
    return StreamingResponse(
        events,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"},
    )


class _SearchStreamRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def route(request: Request) -> Response:
            try:
                return await handler(request)
            except RequestValidationError as error:
                fields = list(
                    dict.fromkeys(str(item["loc"][1]) for item in error.errors())
                )
                invalid_query = listing_sources.ListingSourceError(
                    "invalid_request",
                    f"搜索参数无效，请检查 {'、'.join(fields)}。",
                    422,
                )
                return _event_stream(iter((_sse_error(invalid_query),)))

        return route


class _AuthRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def route(request: Request) -> Response:
            try:
                response = await handler(request)
            except RequestValidationError as error:
                response = await request_validation_exception_handler(request, error)
            except HTTPException as error:
                error.headers = {**(error.headers or {}), "Cache-Control": "no-store"}
                raise
            response.headers["Cache-Control"] = "no-store"
            return response

        return route


_stream_router = APIRouter(route_class=_SearchStreamRoute)
_auth_router = APIRouter(prefix="/listings/external/auth", route_class=_AuthRoute)


@contextmanager
def translate_listing_errors():
    try:
        with (
            translate_workspace_errors(),
            translate_database_errors("房源数据库暂时不可用。"),
        ):
            yield
    except listings.ListingNotFound as error:
        raise HTTPException(
            status_code=404,
            detail={
                "code": "listing_not_found",
                "message": "找不到所选房源。",
                "listing_ids": error.listing_ids,
            },
        ) from error
    except listing_sources.ListingSourceError as error:
        detail = {"code": error.code, "message": str(error)}
        if error.setup_command:
            detail["setup_command"] = error.setup_command
        raise HTTPException(
            status_code=error.status,
            detail=detail,
        ) from error


@_shared_routes.get("/listings")
def get_listings(
    response: Response, workspace_id: WorkspaceQuery = DEFAULT_WORKSPACE
) -> list[listings.Listing]:
    response.headers["Cache-Control"] = "no-store"
    with translate_listing_errors():
        if workspace_id == DEFAULT_WORKSPACE:
            return listings.list_listings()
        return listings.list_listings(workspace_id=workspace_id)


@_shared_routes.get("/listings/search")
def search_listings(
    filters: Annotated[listings.ListingFilters, Depends()],
    response: Response,
    workspace_id: WorkspaceQuery = DEFAULT_WORKSPACE,
) -> listings.ListingSearchResult:
    response.headers["Cache-Control"] = "no-store"
    with translate_listing_errors():
        return listings.search_listings(filters, workspace_id=workspace_id)


@_shared_routes.post("/listings", status_code=201)
def create_listing(
    data: listings.ListingInput, workspace_id: WorkspaceQuery = DEFAULT_WORKSPACE
) -> listings.Listing:
    with translate_listing_errors():
        return listings.import_listing(data, workspace_id=workspace_id)


@_shared_routes.get("/listings/external/search")
def external_listings(
    query: Annotated[listing_sources.ExternalSearchQuery, Query()], response: Response
) -> listing_sources.ExternalSearchResult:
    response.headers["Cache-Control"] = "no-store"
    with translate_listing_errors():
        return listing_sources.get_listing_source_orchestrator().search(query)


def _search_events(query: listing_sources.ExternalSearchQuery) -> Iterator[str]:
    try:
        orchestrator = listing_sources.get_listing_source_orchestrator()
        for event in orchestrator.iter_search(query):
            if isinstance(event, listing_sources.ExternalSearchStarted):
                yield _sse("started", event.model_dump(exclude_unset=True))
            elif isinstance(event, listing_sources.ExternalSourceResult):
                yield _sse("source", event)
            else:
                yield _sse("completed", event)
    except listing_sources.ListingSourceError as error:
        yield _sse_error(error)


@_stream_router.get(
    "/listings/external/search/stream", response_class=StreamingResponse
)
def external_listings_stream(
    query: Annotated[listing_sources.ExternalSearchQuery, Query()],
) -> StreamingResponse:
    return _event_stream(_search_events(query))


class AuthStart(BaseModel):
    provider: BrowserProvider
    city: listings.ShortText


class AuthDisconnect(BaseModel):
    provider: BrowserProvider
    city: listings.ShortText
    disconnected: bool


@_auth_router.post("/start", status_code=201)
def start_external_auth(data: AuthStart) -> source_auth.AuthSessionStatus:
    with translate_listing_errors():
        return source_auth.start_auth_session(data.provider, data.city)


@_auth_router.get("/{session_id}")
def get_external_auth(session_id: str) -> source_auth.AuthSessionStatus:
    with translate_listing_errors():
        return source_auth.get_auth_session(session_id)


@_auth_router.post("/{session_id}/cancel")
def cancel_external_auth(session_id: str) -> source_auth.AuthSessionStatus:
    with translate_listing_errors():
        return source_auth.cancel_auth_session(session_id)


@_auth_router.delete("/{provider}")
def disconnect_external_auth(
    provider: BrowserProvider, city: Annotated[listings.ShortText, Query()]
) -> AuthDisconnect:
    with translate_listing_errors():
        return AuthDisconnect(
            provider=provider,
            city=city,
            disconnected=source_auth.disconnect_source(provider, city),
        )


_shared_routes.include_router(_stream_router)
_shared_routes.include_router(_auth_router)


@_shared_routes.get("/listings/external/sources")
def external_listing_sources(
    response: Response, city: Annotated[listings.ShortText | None, Query()] = None
) -> listing_sources.ExternalSources:
    response.headers["Cache-Control"] = "no-store"
    return listing_sources.external_sources(city)


@_shared_routes.post("/listings/external/save", status_code=201)
def add_external_listing(
    data: listing_sources.ExternalSave,
    request: Request,
    workspace_id: Annotated[str | None, Query(pattern=WORKSPACE_ID_PATTERN)] = None,
) -> listings.Listing:
    with translate_listing_errors():
        return listings.save_external_listing(
            listing_sources.resolve_external(data),
            workspace_id=workspace_id or data.workspace_id,
            reset_verification=bool(getattr(request.app.state, "is_v2_app", False)),
        )


@router.post("/listings/compare")
async def compare_listings(
    data: comparison.ComparisonRequest,
    provider: Annotated[MapProvider, Depends(get_map_provider)],
    response: Response,
) -> comparison.ComparisonResult:
    response.headers["Cache-Control"] = "no-store"
    with translate_listing_errors():
        return await comparison.compare_listings(data, provider)


@_shared_routes.post("/listings/map/resolve")
async def resolve_listings_map(
    data: MapResolveRequest,
    provider: Annotated[MapProvider, Depends(get_map_provider)],
    response: Response,
) -> MapResolveResult:
    response.headers["Cache-Control"] = "no-store"
    return await provider.resolve_map(data.items, data.destination)


@_shared_routes.post("/listings/demo/seed")
def seed_demo_listings_endpoint(
    response: Response,
    workspace_id: WorkspaceQuery = DEFAULT_WORKSPACE,
) -> list[listings.Listing]:
    response.headers["Cache-Control"] = "no-store"
    with translate_listing_errors():
        return listings.seed_demo_for_workspace(workspace_id=workspace_id)


shared_router.include_router(_shared_routes)
router.include_router(_shared_routes)


# Legacy V1-only routes without mandatory workspace scoping; V2 mounts shared_router instead.
@router.patch("/listings/{listing_id}")
def correct_listing(
    listing_id: Annotated[str, Path(min_length=1, max_length=32)],
    data: listings.ListingCorrection,
    response: Response,
) -> listings.Listing:
    response.headers["Cache-Control"] = "no-store"
    with translate_listing_errors():
        return listings.confirm_listing_fields(listing_id, data)


@router.delete("/listings/{listing_id}")
def remove_listing(
    listing_id: Annotated[str, Path(min_length=1, max_length=32)],
    response: Response,
    workspace_id: Annotated[str | None, Query(pattern=WORKSPACE_ID_PATTERN)] = None,
) -> dict[str, object]:
    response.headers["Cache-Control"] = "no-store"
    with translate_listing_errors():
        return listings.delete_listing(listing_id, workspace_id=workspace_id)
