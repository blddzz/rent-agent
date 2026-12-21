from fastapi import APIRouter

from app.api.workspaces import Deleted, NoStoreRoute, WorkspaceId, workspace_errors
from app.rental.memories import (
    WorkspaceMemory,
    WorkspaceMemoryCreate,
    WorkspaceMemoryUpdate,
    create_memory,
    delete_memory,
    list_memories,
    update_memory,
)

router = APIRouter(
    prefix="/api/workspaces/{workspace_id}/memories", route_class=NoStoreRoute
)


@router.get("")
def list_workspace_memories(workspace_id: WorkspaceId) -> list[WorkspaceMemory]:
    with workspace_errors():
        return list_memories(workspace_id)


@router.post("", status_code=201)
def create_workspace_memory(
    workspace_id: WorkspaceId, data: WorkspaceMemoryCreate
) -> WorkspaceMemory:
    with workspace_errors():
        return create_memory(workspace_id, data)


@router.patch("/{memory_id}")
def edit_workspace_memory(
    workspace_id: WorkspaceId, memory_id: str, data: WorkspaceMemoryUpdate
) -> WorkspaceMemory:
    with workspace_errors():
        return update_memory(workspace_id, memory_id, data)


@router.delete("/{memory_id}")
def delete_workspace_memory(workspace_id: WorkspaceId, memory_id: str) -> Deleted:
    with workspace_errors():
        delete_memory(workspace_id, memory_id)
    return Deleted(id=memory_id)
