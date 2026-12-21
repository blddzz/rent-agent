"""Workspace-scoped candidate endpoints; local reads never contact a source."""

from collections.abc import Callable
from typing import Annotated

from fastapi import APIRouter, Path, Query
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field

from app.api.listings import translate_listing_errors
from app.db import connect, use_database_settings
from app.rental import listings, workspaces
from app.rental.candidate_facts import (
    CandidateCriteriaOverrides,
    CandidateFactsService,
    CandidatePage,
)

WorkspaceId = Annotated[str, Path(pattern=workspaces.WORKSPACE_ID_PATTERN)]
ListingId = Annotated[str, Path(min_length=1, max_length=32)]
Page = Annotated[int, Query(ge=1)]
PageSize = Annotated[int, Query(ge=1, le=100)]


class RefreshCandidates(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ids: list[str] | None = None
    force: bool = False


class CompareCandidates(RefreshCandidates):
    page: int = Field(default=1, ge=1)
    page_size: int = Field(default=50, ge=1, le=100)
    overrides: CandidateCriteriaOverrides | None = None
    refresh: bool = True


def create_candidate_router(
    get_service: Callable[[], CandidateFactsService], *, route_class: type[APIRoute]
) -> APIRouter:
    router = APIRouter(
        prefix="/api/workspaces/{workspace_id}/candidates", route_class=route_class
    )

    @router.get("")
    def local(
        workspace_id: WorkspaceId, page: Page = 1, page_size: PageSize = 50
    ) -> CandidatePage:
        with translate_listing_errors():
            return get_service().local(workspace_id, page=page, page_size=page_size)

    @router.post("", status_code=201)
    def create(
        workspace_id: WorkspaceId, data: listings.ListingInput
    ) -> listings.Listing:
        with translate_listing_errors():
            service = get_service()
            with use_database_settings(service.db, reject_v1=True):
                # Check workspace identity even when the submitted listing is manual.
                with connect() as conn, conn.cursor() as cur:
                    workspaces.require_workspace(cur, workspace_id)
                return listings.import_listing(data, workspace_id=workspace_id)

    @router.post("/refresh")
    def refresh(workspace_id: WorkspaceId, data: RefreshCandidates) -> CandidatePage:
        with translate_listing_errors():
            return get_service().refresh(workspace_id, data.ids, force=data.force)

    @router.post("/compare")
    def compare(workspace_id: WorkspaceId, data: CompareCandidates) -> CandidatePage:
        with translate_listing_errors():
            return get_service().compare(
                workspace_id,
                data.ids,
                page=data.page,
                page_size=data.page_size,
                force=data.force,
                overrides=data.overrides,
                refresh=data.refresh,
            )

    @router.post("/{listing_id}/confirm")
    def confirm(
        workspace_id: WorkspaceId,
        listing_id: ListingId,
        data: listings.ListingCorrection,
    ) -> listings.Listing:
        with translate_listing_errors():
            service = get_service()
            with use_database_settings(service.db, reject_v1=True):
                return listings.confirm_listing_fields(
                    listing_id, data, workspace_id=workspace_id
                )

    @router.delete("/{listing_id}")
    def delete(workspace_id: WorkspaceId, listing_id: ListingId) -> dict[str, object]:
        with translate_listing_errors():
            service = get_service()
            with use_database_settings(service.db, reject_v1=True):
                return listings.delete_listing(listing_id, workspace_id=workspace_id)

    return router
