from datetime import UTC, datetime
from typing import Annotated, Literal, Self
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from app.db import connect
from app.rental.workspaces import WorkspaceError, require_workspace

SkillCategory = Literal["contract", "screening", "commute", "viewing", "custom"]
SkillName = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)
]
SkillSummary = Annotated[str, Field(max_length=200)]
SkillInstructions = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1500)
]
MAX_CUSTOM_SKILLS = 20


class WorkspaceSkillCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: SkillName
    summary: SkillSummary = ""
    category: SkillCategory = "custom"
    instructions: SkillInstructions
    enabled: bool = True


class WorkspaceSkillUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool | None = None
    name: SkillName | None = None
    summary: SkillSummary | None = None
    category: SkillCategory | None = None
    instructions: SkillInstructions | None = None
    reset_to_default: Literal[True] | None = None

    @field_validator("*")
    @classmethod
    def reject_explicit_null(cls, value):
        if value is None:
            raise ValueError("该字段不能为 null")
        return value

    @model_validator(mode="after")
    def require_change(self) -> Self:
        if not self.model_fields_set:
            raise ValueError("至少提交一个要更新的字段")
        if self.reset_to_default and len(self.model_fields_set) != 1:
            raise ValueError("恢复默认时请单独提交 reset_to_default")
        return self


class WorkspaceSkill(BaseModel):
    id: str
    workspace_id: str
    name: str
    summary: str
    category: SkillCategory
    instructions: str
    enabled: bool
    is_builtin: bool
    updated_at: datetime


BUILTIN_SKILLS = {
    "contract_audit": WorkspaceSkillCreate(
        name="合同霸王条款审查",
        summary="对照工作区合同与当地租房法规，标出押金、违约与退租风险条款",
        category="contract",
        instructions="当用户询问租赁合同、补充协议或押金/退租条款时，优先调用 rental_knowledge 同时检索工作区上传文档与当地官方法规，逐条指出高风险条款、法规依据与建议修改话术。",
    ),
    "first_rent_checklist": WorkspaceSkillCreate(
        name="首租避坑核查",
        summary="提取或分析房源时重点核对水电性质、押付、隐性费用与最短租期",
        category="screening",
        instructions="提取截图/中介原文或分析候选房源时，重点核查民水民电/商水商电、押付方式、管理费/服务费、隔断与二房东风险及最短租期；信息缺失时给出待向房东核实的简明清单。",
    ),
    "commute_first": WorkspaceSkillCreate(
        name="通勤优先决策",
        summary="找房与对比时优先测算到工作区目的地的单程通勤时间并按综合体验排序",
        category="commute",
        instructions="当工作区已设置通勤目的地时，找房或比较候选优先串联 compare_listings 测算单程公交通勤时长，并结合月租与已知月费用给出通勤优先的排序建议。",
        enabled=False,
    ),
    "viewing_route": WorkspaceSkillCreate(
        name="看房路线与约看话术",
        summary="结合候选房源和已有看房安排，按片区分批规划路线并起草约看及缺项核实话术",
        category="viewing",
        instructions=(
            "规划看房时用 search_listings（scope=workspace）查候选房源，用 list_viewings 核对看房预约和在租状态，避开已下架房源。"
            "按需用 compare_listings 核对费用与通勤，按片区和地址顺路分批，避开已约时段并预留路程缓冲，明示估算。"
            "逐套拟可复制的约看话术，向房东或中介确认时段、在租状态和缺项（如物业费、中介费、水电性质）。遵循已知费用口径，缺项不编造、不按零计。"
            "话术由用户自行发送。明确要求新建、改期或取消看房预约时，用 manage_viewing 创建待审批操作，批准后生效。"
        ),
    ),
}


def initialize_skills(cursor) -> None:
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS workspace_skills (
            workspace_id VARCHAR(32) NOT NULL,
            skill_id VARCHAR(48) NOT NULL,
            name VARCHAR(80) NOT NULL,
            summary VARCHAR(200) NOT NULL,
            category VARCHAR(32) NOT NULL DEFAULT 'custom',
            instructions TEXT NOT NULL,
            enabled TINYINT(1) NOT NULL DEFAULT 1,
            is_builtin TINYINT(1) NOT NULL DEFAULT 0,
            created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
            updated_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
            PRIMARY KEY (workspace_id, skill_id),
            INDEX workspace_skills_order (workspace_id, is_builtin, updated_at)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)


def _preset_fields(skill_id: str) -> dict:
    return BUILTIN_SKILLS[skill_id].model_dump() | {
        "skill_id": skill_id,
        "is_builtin": True,
    }


def _ordered_skills(rows: list[dict]) -> list[dict]:
    by_id = {row["skill_id"]: row for row in rows}
    presets = [
        by_id.pop(skill_id) if skill_id in by_id else _preset_fields(skill_id)
        for skill_id in BUILTIN_SKILLS
    ]
    return presets + list(by_id.values())


def enabled_skill_fields(rows: list[dict]) -> list[dict]:
    return [row for row in _ordered_skills(rows) if row["enabled"]]


def _workspace_skill(workspace: dict, row: dict) -> WorkspaceSkill:
    return WorkspaceSkill(
        id=row["skill_id"],
        workspace_id=workspace["id"],
        name=row["name"],
        summary=row["summary"],
        category=row["category"],
        instructions=row["instructions"],
        enabled=row["enabled"],
        is_builtin=row["is_builtin"],
        updated_at=row.get("updated_at", workspace["created_at"]).replace(tzinfo=UTC),
    )


def list_skills(workspace_id: str) -> list[WorkspaceSkill]:
    with connect() as connection, connection.cursor() as cursor:
        workspace = require_workspace(cursor, workspace_id)
        cursor.execute(
            """
            SELECT * FROM workspace_skills WHERE workspace_id = %s
            ORDER BY updated_at DESC, skill_id DESC
            """,
            (workspace_id,),
        )
        return [
            _workspace_skill(workspace, row)
            for row in _ordered_skills(cursor.fetchall())
        ]


def _read_skill(cursor, workspace_id: str, skill_id: str) -> dict | None:
    cursor.execute(
        "SELECT * FROM workspace_skills WHERE workspace_id = %s AND skill_id = %s",
        (workspace_id, skill_id),
    )
    row = cursor.fetchone()
    return row if row and row["skill_id"] == skill_id else None


def _insert_skill(cursor, workspace_id: str, values: dict) -> None:
    cursor.execute(
        """
        INSERT INTO workspace_skills (
            workspace_id, skill_id, name, summary, category, instructions,
            enabled, is_builtin, created_at, updated_at
        ) VALUES (
            %(workspace_id)s, %(skill_id)s, %(name)s, %(summary)s, %(category)s,
            %(instructions)s, %(enabled)s, %(is_builtin)s, UTC_TIMESTAMP(6), UTC_TIMESTAMP(6)
        )
        """,
        values | {"workspace_id": workspace_id},
    )


def _skill_not_found() -> WorkspaceError:
    return WorkspaceError("skill_not_found", "找不到该技能。", 404)


def _delete_skill_row(cursor, workspace_id: str, skill_id: str) -> None:
    cursor.execute(
        "DELETE FROM workspace_skills WHERE workspace_id = %s AND skill_id = %s",
        (workspace_id, skill_id),
    )


def create_skill(workspace_id: str, data: WorkspaceSkillCreate) -> WorkspaceSkill:
    skill_id = uuid4().hex
    with connect() as connection, connection.cursor() as cursor:
        # Serialize skill writes and workspace deletion through the parent row.
        workspace = require_workspace(cursor, workspace_id, lock="update")
        cursor.execute(
            "SELECT COUNT(*) AS total FROM workspace_skills WHERE workspace_id = %s AND is_builtin = 0",
            (workspace_id,),
        )
        if cursor.fetchone()["total"] >= MAX_CUSTOM_SKILLS:
            raise WorkspaceError(
                "skill_limit_reached", "每个工作区最多可创建 20 个自定义技能。", 409
            )
        _insert_skill(
            cursor,
            workspace_id,
            data.model_dump() | {"skill_id": skill_id, "is_builtin": False},
        )
        row = _read_skill(cursor, workspace_id, skill_id)
        assert row is not None  # The insert above holds the workspace write lock.
        skill = _workspace_skill(workspace, row)
        connection.commit()
    return skill


def update_skill(
    workspace_id: str, skill_id: str, data: WorkspaceSkillUpdate
) -> WorkspaceSkill:
    with connect() as connection, connection.cursor() as cursor:
        workspace = require_workspace(cursor, workspace_id, lock="update")
        existing = _read_skill(cursor, workspace_id, skill_id)
        if data.reset_to_default:
            if skill_id not in BUILTIN_SKILLS:
                if existing:
                    raise WorkspaceError(
                        "skill_has_no_default", "自定义技能没有内置默认值。", 409
                    )
                raise _skill_not_found()
            _delete_skill_row(cursor, workspace_id, skill_id)
            skill = _workspace_skill(workspace, _preset_fields(skill_id))
            connection.commit()
            return skill

        values = data.model_dump(exclude_unset=True)
        if existing:
            fields = ", ".join(f"{field} = %({field})s" for field in values)
            cursor.execute(
                f"""
                UPDATE workspace_skills SET {fields}, updated_at = UTC_TIMESTAMP(6)
                WHERE workspace_id = %(workspace_id)s AND skill_id = %(skill_id)s
                """,
                values | {"workspace_id": workspace_id, "skill_id": skill_id},
            )
        elif skill_id in BUILTIN_SKILLS:
            _insert_skill(cursor, workspace_id, _preset_fields(skill_id) | values)
        else:
            raise _skill_not_found()
        row = _read_skill(cursor, workspace_id, skill_id)
        assert (
            row is not None
        )  # The update or insert above holds the workspace write lock.
        skill = _workspace_skill(workspace, row)
        connection.commit()
    return skill


def delete_skill(workspace_id: str, skill_id: str) -> None:
    with connect() as connection, connection.cursor() as cursor:
        require_workspace(cursor, workspace_id, lock="update")
        if skill_id in BUILTIN_SKILLS:
            raise WorkspaceError(
                "builtin_skill_protected", "内置技能模板不可删除，可通过开关停用。", 409
            )
        if _read_skill(cursor, workspace_id, skill_id) is None:
            raise _skill_not_found()
        _delete_skill_row(cursor, workspace_id, skill_id)
        connection.commit()
