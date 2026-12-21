"""Public contracts for rewinding conversation history."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.agent_core.commands import CommandRequestId


class RewindTarget(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    message_id: int = Field(ge=1, le=2**63 - 1)
    history_generation: int = Field(ge=0, le=2**63 - 1)


class RewindCommand(RewindTarget):
    preview_token: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
    client_request_id: CommandRequestId


class RewindEffect(BaseModel):
    model_config = ConfigDict(frozen=True)

    approval_id: str
    title: str
    target: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    detail: dict[str, object]


class RewindPreview(BaseModel):
    message_id: int
    history_generation: int
    text: str
    has_attachments: bool
    effects: list[RewindEffect]
    preview_token: str


class RewindReceipt(BaseModel):
    message_id: int
    history_generation: int
    deduplicated: bool
