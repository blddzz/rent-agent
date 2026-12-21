from contextlib import contextmanager
from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Query, Response

from app.api.errors import translate_database_errors
from app.rental import viewings
from app.rental.workspaces import DEFAULT_WORKSPACE, WORKSPACE_ID_PATTERN

router = APIRouter(prefix="/api/viewings")
PathId = Annotated[str, Path(min_length=1, max_length=32)]


@contextmanager
def translate_viewing_errors():
    try:
        with translate_database_errors("看房日程数据库暂时不可用。"):
            yield
    except viewings.ViewingError as error:
        raise HTTPException(status_code=error.status, detail=error.detail) from error


@router.get("")
def schedule(
    response: Response,
    workspace_id: Annotated[
        str, Query(pattern=WORKSPACE_ID_PATTERN)
    ] = DEFAULT_WORKSPACE,
) -> viewings.Schedule:
    response.headers["Cache-Control"] = "no-store"
    with translate_viewing_errors():
        return viewings.get_schedule(workspace_id=workspace_id)


@router.post("/drafts", status_code=201)
def draft(
    request: viewings.DraftRequest,
    workspace_id: Annotated[
        str, Query(pattern=WORKSPACE_ID_PATTERN)
    ] = DEFAULT_WORKSPACE,
) -> viewings.Draft:
    with translate_viewing_errors():
        return viewings.create_draft(request, workspace_id=workspace_id)


@router.post("/drafts/{draft_id}/confirm")
def confirm(
    draft_id: PathId,
    workspace_id: Annotated[
        str, Query(pattern=WORKSPACE_ID_PATTERN)
    ] = DEFAULT_WORKSPACE,
) -> viewings.Draft:
    with translate_viewing_errors():
        return viewings.confirm_draft(draft_id, workspace_id=workspace_id)


@router.delete("/drafts/{draft_id}")
def discard(
    draft_id: PathId,
    workspace_id: Annotated[
        str, Query(pattern=WORKSPACE_ID_PATTERN)
    ] = DEFAULT_WORKSPACE,
) -> viewings.Draft:
    with translate_viewing_errors():
        return viewings.discard_draft(draft_id, workspace_id=workspace_id)


@router.put("/listings/{listing_id}/availability")
def availability(
    listing_id: PathId,
    data: viewings.ListingAvailabilityInput,
    workspace_id: Annotated[
        str, Query(pattern=WORKSPACE_ID_PATTERN)
    ] = DEFAULT_WORKSPACE,
) -> viewings.ListingAvailability:
    with translate_viewing_errors():
        return viewings.record_availability(listing_id, data, workspace_id=workspace_id)
