import base64
import re
from collections.abc import Sequence
from datetime import date, datetime
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from app.agent.search_criteria import (
    DealbreakerConfirmation,
    SearchScope,
    TemporarySearchCriteria,
)
from app.rental.commute import CommuteStatus, CoordPrecision
from app.rental.documents import WorkspaceDocumentSummary
from app.rental.listings import (
    ExternalProvider,
    ListingMatchTier,
    workspace_external_id,
)
from app.rental.viewings import ViewingSlot
from app.rental.workspaces import DEFAULT_WORKSPACE

DecisionSource = Literal["rule", "model", "model_retry", "read_only_fallback"]
DEFAULT_SESSION_TITLE = "新对话"
SESSION_CANDIDATE_LIMIT = 12
SessionTitle = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)
]


class Candidate(BaseModel):
    id: str
    title: str
    city: str
    monthly_rent_cny: int
    provider: ExternalProvider | None = None
    reference: str | None = None
    url: str | None = None
    photo_url: str | None = None
    source_name: str | None = None
    source_note: str | None = None
    snapshot_fallback: bool = False
    district: str | None = None
    layout: str | None = None
    area_sqm: int | None = None
    address: str | None = None
    keyword: str | None = None
    matched_keyword: str | None = None
    match_tier: ListingMatchTier | None = None
    match_district: str | None = None
    distance_meters: int | None = None
    transit_duration_seconds: int | None = None
    commute_status: CommuteStatus | None = None
    coord_precision: CoordPrecision | None = None
    rent_from_cny: int | None = None
    rent_to_cny: int | None = None
    min_lease_months: int | None = None
    queried_at: datetime | None = None
    snapshot_date: date | None = None
    monthly_management_fee_cny: int | None = None
    agency_fee_cny: int | None = None
    deposit_cny: int | None = None

    @property
    def search_key(self) -> str | tuple[ExternalProvider, str, str]:
        if self.provider and self.reference and self.url:
            return self.provider, self.reference, self.url
        return self.id

    def workspace_listing_id(self, workspace_id: str) -> str:
        key = self.search_key
        if workspace_id != DEFAULT_WORKSPACE and isinstance(key, tuple):
            return workspace_external_id(workspace_id, *key)
        return self.id

    @property
    def has_matched_keyword(self) -> bool:
        # A city fallback has a known, empty keyword. Old session snapshots
        # without search provenance continue to use the original query keyword.
        return self.matched_keyword is not None or self.match_tier == "city_fallback"


SEARCH_FIELDS = {
    "city": "城市",
    "max_monthly_rent_cny": "月租上限",
    "lease_months": "计划租住月数",
}


class Facts(BaseModel):
    city: str | None = None
    max_monthly_rent_cny: int | None = None
    lease_months: int | None = None
    candidates: list[Candidate] = Field(default_factory=list)
    appointment_id: str | None = None
    last_confirmed_draft_id: str | None = None
    temporary_search: TemporarySearchCriteria | None = None
    search_clarification: str | None = None
    search_scopes: list[SearchScope] = Field(default_factory=list)
    dealbreaker_confirmation: DealbreakerConfirmation | None = None
    relaxed_dealbreakers: dict[str, str] = Field(default_factory=dict)

    def session_json(self) -> str:
        return self.model_dump_json(exclude=set(SEARCH_FIELDS))


class Pending(BaseModel):
    draft_id: str
    operation: Literal["create", "reschedule"]
    listing_id: str
    listing_title: str
    slot: ViewingSlot


ApprovalTool = Literal[
    "manage_viewing",
    "save_external_candidate",
    "import_listing",
    "update_workspace_preferences",
    "record_workspace_memory",
]


class SaveSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    selected_ids: list[str] = Field(min_length=1, max_length=6)


class SaveOption(BaseModel):
    id: str
    title: str
    monthly_rent_cny: int
    selected: bool


class PendingActionView(BaseModel):
    save_options: list[SaveOption] = Field(default_factory=list)
    id: str
    session_id: str
    workspace_id: str
    tool: ApprovalTool
    title: str
    summary: str
    preview: dict
    status: Literal["pending", "verifying", "approved", "rejected", "expired", "failed"]
    result: dict | None
    created_at: datetime
    resolved_at: datetime | None


class TraceStep(BaseModel):
    tool: str
    arguments: dict = Field(default_factory=dict)
    decision_source: DecisionSource | None = None
    status: Literal["ok", "needs_input", "blocked", "error"] = "ok"
    result: dict = Field(default_factory=dict)
    summary: str = ""
    duration_ms: int | None = None
    parallel_group: int | None = None


class Trace(BaseModel):
    tool: str
    arguments: dict
    decision_source: DecisionSource | None = None
    status: Literal["ok", "needs_input", "blocked", "error"] = "ok"
    result: dict = Field(default_factory=dict)
    steps: list[TraceStep] = Field(default_factory=list)


class ContextMetrics(BaseModel):
    load_ms: float
    sql_queries: int
    estimated_input_tokens: int
    output_reserved: int
    context_budget_tokens: int | None = None
    trimmed_tools: int = 0
    summarized_turns: int = 0
    total_duration_ms: int | None = None
    actual_input_tokens: int | None = None
    peak_input_tokens: int | None = None
    actual_output_tokens: int | None = None
    actual_total_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    parallel_steps: int = 0


class Turn(BaseModel):
    id: int
    text: str
    reply: str
    mode: Literal["demo", "model"]
    trace: Trace
    metrics: ContextMetrics
    task_id: str | None = None


TaskStatus = Literal[
    "running",
    "waiting_approval",
    "waiting_input",
    "waiting_continue",
    "verifying",
    "completed",
    "stopped",
]
TaskInputKind = Literal["steer", "answer"]


class ContinueTaskInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    after_turn_id: Annotated[int, Field(gt=0, strict=True)]


class TaskInputBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
    text: Annotated[str, Field(min_length=1, max_length=8000)]

    @model_validator(mode="after")
    def require_text(self) -> Self:
        if not self.text.strip():
            raise ValueError("请输入补充内容。")
        return self


class TaskInput(BaseModel):
    id: str
    task_id: str
    kind: TaskInputKind
    text: str
    status: Literal["pending", "processed", "unapplied"]
    sequence: int
    after_turn_id: int | None = None


class TaskInputReceipt(BaseModel):
    input: TaskInput
    task_status: TaskStatus


class TaskView(BaseModel):
    id: str
    status: TaskStatus
    pending_action_id: str | None = None
    question: str | None = None
    continue_after_turn_id: int | None = None
    inputs: list[TaskInput] = Field(default_factory=list)
    stop_requested: bool = False
    can_revise: bool = False


class ReviseTaskInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pending_action_id: Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{32}$")]
    text: Annotated[str, StringConstraints(min_length=1, max_length=2000)]

    @field_validator("text")
    @classmethod
    def require_revision_text(cls, text: str) -> str:
        if not text.strip():
            raise ValueError("请填写修改要求。")
        return text


class ActiveTurn(BaseModel):
    request_id: str
    text: str
    tool: str | None = None


class TurnRequest(ActiveTurn):
    status: Literal["running", "completed", "failed"]
    task_id: str | None = None
    turn: Turn | None = None
    error_code: str | None = None
    error_message: str | None = None


class SessionView(BaseModel):
    id: str
    facts: Facts
    pending: Pending | None
    pending_action: PendingActionView | None = None
    resolved_actions: list[PendingActionView] = Field(default_factory=list)
    summary: str
    turns: list[Turn]
    before: int | None = None
    mode: Literal["demo", "model"]
    active_request: ActiveTurn | None = None
    task: TaskView | None = None
    task_inputs: list[TaskInput] = Field(default_factory=list)
    workspace_id: str = DEFAULT_WORKSPACE
    title: str = DEFAULT_SESSION_TITLE
    updated_at: datetime | None = None


class RewindTurnInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_id: Annotated[int, Field(ge=1)] | None = None
    input_id: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")] | None = None
    request_id: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")] | None = None
    version: str | None = None
    undo_listing_ids: list[str] = Field(default_factory=list)
    undo_action_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def one_target(self) -> Self:
        if (self.undo_action_ids or self.undo_listing_ids) and not self.version:
            raise ValueError("撤销前请先预览。")
        if (
            sum(v is not None for v in (self.turn_id, self.input_id, self.request_id))
            != 1
        ):
            raise ValueError("请选择一条用户消息。")
        return self


class UndoOption(BaseModel):
    listing_id: str | None = None
    action_id: str
    tool: ApprovalTool
    operation: Literal["create", "update", "reuse", "unknown", "reschedule", "cancel"]
    current: dict | None
    before: dict | None
    after: dict | None
    restore: dict | None
    blocked_reason: str | None = None
    restore_warning: str | None = Field(default=None, exclude_if=lambda v: v is None)
    listing_title: str | None = Field(default=None, exclude_if=lambda v: v is None)
    requires: list[str] = Field(default_factory=list)


class RewindPreview(BaseModel):
    selection_error: str | None = Field(default=None, exclude_if=lambda v: v is None)
    undo_options: list[UndoOption]
    version: str
    restored_text: str
    messages: list[str]
    invalidated_cards: list[str]
    applied_changes: list[str]
    verifying: bool


class RewindChanged(BaseModel):
    preview: RewindPreview


class RewindResult(BaseModel):
    replayed: bool = Field(default=False, exclude_if=lambda value: not value)
    session: SessionView
    rewound_turn_id: int
    removed_turns: int
    restored_text: str
    had_snapshot: bool


class SessionSummary(BaseModel):
    id: str
    workspace_id: str
    title: str
    mode: Literal["demo", "model"]
    turn_count: int
    has_pending: bool
    last_message_preview: str | None = None
    updated_at: datetime


class WorkspaceSessionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: SessionTitle | None = None


class WorkspaceSessionUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: SessionTitle


class Credentials(BaseModel):
    id: str
    token: str


class WorkspaceSessionCreated(Credentials):
    workspace_id: str
    title: str


IMAGE_PROMPT = "请识别图片中的房源信息，提取租金、户型、地址、费用和潜在风险点。"
MAX_IMAGE_BYTES = 4_000_000
IMAGE_MESSAGE_MARKER = "with_images"
# Internal message metadata, removed before serialization.
PROMPT_BOUNDARY_MARKER = "prompt_boundary"
INTERNAL_MESSAGE_MARKERS = frozenset({IMAGE_MESSAGE_MARKER, PROMPT_BOUNDARY_MARKER})
# history_tail is optional; dynamic_tail immediately precedes the user input.
# Use the latest step_observation as the stable step-prefix end.
PromptBoundary = Literal[
    "static_prefix", "history_tail", "dynamic_tail", "step_observation"
]


def strip_internal_message_markers(message: dict) -> dict:
    return {
        key: value
        for key, value in message.items()
        if key not in INTERNAL_MESSAGE_MARKERS
    }


class TurnAttachment(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    mime_type: Literal["image/jpeg", "image/png", "image/webp"]
    data_base64: Annotated[str, Field(min_length=16, max_length=5_500_000, repr=False)]
    filename: (
        Annotated[
            str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)
        ]
        | None
    ) = None

    @model_validator(mode="after")
    def validate_image_data(self) -> Self:
        data = self.data_base64.strip()
        if data.startswith(f"data:{self.mime_type};base64,"):
            data = data.split(",", 1)[1]
        if len(data) < 16:
            raise ValueError("图片须为有效的 Base64。")
        try:
            decoded = base64.b64decode(data, validate=True)
        except ValueError:
            raise ValueError(
                "图片须为有效的 Base64，且与声明的媒体类型一致。"
            ) from None
        if not decoded or len(decoded) > MAX_IMAGE_BYTES:
            raise ValueError("每张图片最多 4 MB。")
        self.data_base64 = data
        return self


def without_image_data(value: str, attachments: Sequence[TurnAttachment]) -> str:
    for attachment in attachments:
        value = value.replace(
            f"data:{attachment.mime_type};base64,{attachment.data_base64}", "[图片数据]"
        ).replace(attachment.data_base64, "[图片数据]")
    return value


def display_turn_text(text: str, attachments: Sequence[TurnAttachment]) -> str:
    if not attachments:
        return text
    names = []
    for attachment in attachments:
        if attachment.filename:
            filename = without_image_data(attachment.filename, attachments)
            names.append(" ".join(re.split(r"[/\\]", filename)[-1].split()))
    suffix = "：" + "、".join(filter(None, names)) if any(names) else ""
    return f"{without_image_data(text, attachments)}\n[附带 {len(attachments)} 张图片{suffix}]"


class TurnInput(BaseModel):
    exclude_listing_ids: list[str] = Field(default_factory=list, max_length=100)
    model_config = ConfigDict(extra="forbid")
    text: Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)] = ""
    attachments: list[TurnAttachment] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def require_content(self) -> Self:
        if not self.text:
            if not self.attachments:
                raise ValueError("请提供消息或图片。")
            self.text = IMAGE_PROMPT
        return self

    @property
    def display_text(self) -> str:
        return display_turn_text(self.text, self.attachments)


class StreamTurnInput(TurnInput):
    request_id: Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{32}$")]


class ActiveSkill(BaseModel):
    id: str
    name: str
    instructions: str


class ActiveMemory(BaseModel):
    id: str
    category: str
    content: str


class TurnSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True)

    facts_json: str
    pending_json: str | None = None
    summary: str = ""
    summarized_through: int = 0


class Context(BaseModel):
    excluded_candidates: list[Candidate] = Field(default_factory=list, exclude=True)

    task_district: str | None = None
    resume_state: dict = Field(default_factory=dict, exclude=True)
    task_inputs: list[TaskInput] = Field(default_factory=list)
    facts: Facts
    pending: Pending | None
    summary: str
    summarized_through: int
    history: list[Turn]
    now: datetime
    workspace_id: str = DEFAULT_WORKSPACE
    destination_address: str | None = None
    preferences_text: str = ""
    saved_listing_titles: dict[str, str] = Field(default_factory=dict, exclude=True)
    workspace_documents: list[WorkspaceDocumentSummary] = Field(default_factory=list)
    active_skills: list[ActiveSkill] = Field(default_factory=list)
    active_memories: list[ActiveMemory] = Field(default_factory=list)
    load_sql_queries: int = 2
    before_snapshot: TurnSnapshot | None = Field(default=None, exclude=True, repr=False)
    workspace_conditions: dict[str, str | int | None] = Field(
        default_factory=dict, exclude=True, repr=False
    )
    locked_search_fields: set[str] = Field(
        default_factory=set, exclude=True, repr=False
    )

    # Storefront URLs may be shared by different rooms.
    def excluded(self, entry: Candidate) -> bool:
        return any(
            entry.id == other.id
            or (
                entry.provider
                and entry.provider == other.provider
                and entry.reference
                and entry.reference == other.reference
            )
            for other in self.excluded_candidates
        )

    def effective_search_preferences(self) -> str:
        temporary = self.facts.temporary_search
        if temporary and temporary.preferences_text is not None:
            return temporary.preferences_text
        return "；".join(
            dict.fromkeys(
                text
                for text in (
                    self.preferences_text,
                    *(
                        memory.content
                        for memory in self.active_memories
                        if memory.category == "preference"
                    ),
                )
                if text
            )
        )

    def effective_search_criteria(self) -> dict:
        return self.facts.model_dump(include=set(SEARCH_FIELDS)) | {
            "destination_address": self.destination_address,
            "preferences_text": self.effective_search_preferences(),
        }
