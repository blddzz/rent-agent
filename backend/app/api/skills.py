from contextlib import contextmanager

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.api.errors import translate_database_errors, translate_workspace_errors
from app.api.workspaces import Deleted, NoStoreRoute, WorkspaceId
from app.rental import skills
from app.rental.skills import WorkspaceSkill, WorkspaceSkillCreate, WorkspaceSkillUpdate
from app.rental.workspaces import WorkspaceError

router = APIRouter(
    prefix="/api/workspaces/{workspace_id}/skills", route_class=NoStoreRoute
)


@contextmanager
def skill_errors():
    with (
        translate_workspace_errors(),
        translate_database_errors("工作区技能数据库暂时不可用。"),
    ):
        yield


@router.get("")
def list_skills(workspace_id: WorkspaceId) -> list[WorkspaceSkill]:
    with skill_errors():
        return skills.list_skills(workspace_id)


@router.post("", status_code=201)
def create_skill(
    workspace_id: WorkspaceId, data: WorkspaceSkillCreate
) -> WorkspaceSkill:
    with skill_errors():
        return skills.create_skill(workspace_id, data)


@router.patch("/{skill_id}")
def update_skill(
    workspace_id: WorkspaceId, skill_id: str, data: WorkspaceSkillUpdate
) -> WorkspaceSkill:
    with skill_errors():
        return skills.update_skill(workspace_id, skill_id, data)


@router.delete("/{skill_id}", response_model=Deleted)
def delete_skill(workspace_id: WorkspaceId, skill_id: str) -> Deleted | JSONResponse:
    with skill_errors():
        try:
            skills.delete_skill(workspace_id, skill_id)
        except WorkspaceError as error:
            if error.code != "builtin_skill_protected":
                raise
            return JSONResponse(
                status_code=error.status,
                content={"code": error.code, "message": str(error)},
            )
    return Deleted(id=skill_id)
