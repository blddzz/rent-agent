"""Public command request and receipt models for an active V2 task."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.agent_core.models import ApprovalView, InboxItemView, TaskView

CommandRequestId = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)
]
TaskId = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)
]


class SteeringCommand(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    task_id: TaskId
    history_generation: int = Field(ge=0, le=2**63 - 1)
    client_request_id: CommandRequestId
    text: str = Field(min_length=1, max_length=16_000)


class RevisionCommand(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    task_id: TaskId
    approval_id: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)
    ]
    history_generation: int = Field(ge=0, le=2**63 - 1)
    client_request_id: CommandRequestId
    text: str = Field(min_length=1, max_length=16_000)


class StopCommand(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    task_id: TaskId
    history_generation: int = Field(ge=0, le=2**63 - 1)
    client_request_id: CommandRequestId


class SteeringReceipt(BaseModel):
    model_config = ConfigDict(frozen=True)

    accepted: Literal[True] = True
    deduplicated: bool
    task: TaskView
    inbox_item: InboxItemView


class TaskCommandReceipt(BaseModel):
    model_config = ConfigDict(frozen=True)

    accepted: Literal[True] = True
    deduplicated: bool = False
    task: TaskView
    approval: ApprovalView | None = None
    inbox_item: InboxItemView | None = None
