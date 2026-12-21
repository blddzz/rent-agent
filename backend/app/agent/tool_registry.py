from __future__ import annotations

import asyncio
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from functools import partial
from itertools import batched
from math import inf
from typing import TYPE_CHECKING, Annotated, Literal, Protocol, Self, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from app.agent.errors import AgentError
from app.agent.models import (
    SEARCH_FIELDS,
    SESSION_CANDIDATE_LIMIT,
    ApprovalTool,
    Candidate,
    Context,
    Facts,
    PendingActionView,
    Trace,
)
from app.agent.search_criteria import (
    SHORTEST_COMMUTE,
    active_dealbreakers,
    lease_number,
)
from app.db import TransactionCursor
from app.integrations import listing_sources
from app.integrations.maps import MAX_TRANSIT_ITEMS, get_map_provider, resolve_map_sync
from app.integrations.sources.base import keyword_matches, normalize_search_keyword
from app.rental import comparison, listings, memories, viewings, workspaces
from app.rental.commute import (
    MapListingInput,
    MapListingPoint,
    MapProvider,
    MapResolveResult,
    Place,
)
from app.rental.districts import normalize_district
from app.rental.external_search import district_listing_order
from app.rental.listings import (
    ExternalProvider,
    ListingDetails,
    Months,
    Rent,
    ShortText,
)
from app.rental.memories import WorkspaceMemoryCreate
from app.rental.search_preferences import (
    excluded_terms,
    matches_any_term,
    prefer_listings,
)
from app.rental.viewings import ViewingSlot

if TYPE_CHECKING:
    from app.integrations.knowledge import Evidence
    from app.integrations.model import Model


BEIJING = timezone(timedelta(hours=8))
ToolCategory = Literal["search", "comparison", "viewing", "knowledge", "workspace"]
ViewingRequest = viewings.CreateDraft | viewings.RescheduleDraft | viewings.CancelDraft


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Search(Args):
    scope: Literal["workspace", "platform"]
    city: ShortText | None = None
    max_monthly_rent_cny: Rent | None = None
    lease_months: Months | None = None
    keyword: ShortText | None = None
    providers: list[ExternalProvider] | None = None
    destination_address: ShortText | None = None
    target_district: ShortText | None = None
    skip_district_priority: bool = False
    dealbreaker_exceptions: list[ShortText] | None = Field(default=None, max_length=30)

    @field_validator(
        "keyword",
        "providers",
        "destination_address",
        "target_district",
        "skip_district_priority",
    )
    @classmethod
    def platform_only(
        cls, value: str | list[ExternalProvider] | bool | None, info: ValidationInfo
    ) -> str | list[ExternalProvider] | bool | None:
        if info.data.get("scope") == "workspace" and value is not False:
            raise ValueError("仅平台找房可使用此参数")
        return value


class Import(ListingDetails):
    monthly_rent_cny: Rent
    min_lease_months: Months | None = None
    risk_notes: list[str] = Field(default_factory=list, max_length=6)
    source_note: (
        Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)] | None
    ) = None


class SaveExternalCandidate(Args):
    listing_ref: ShortText | None = None
    listing_refs: list[ShortText] | None = None

    @property
    def references(self) -> list[str]:
        single = [self.listing_ref] if self.listing_ref is not None else []
        return list(dict.fromkeys([*single, *(self.listing_refs or [])]))

    @model_validator(mode="after")
    def validate_references(self) -> Self:
        if not 1 <= len(self.references) <= 6:
            raise ValueError("请通过 listing_ref 或 listing_refs 指定 1 至 6 套房源")
        return self


class UpdatePreferences(Args):
    preferences_text: workspaces.Preferences | None = None
    destination_address: workspaces.Destination | None = None
    city: workspaces.City | None = None
    max_monthly_rent_cny: workspaces.MonthlyRent | None = None
    lease_months: workspaces.LeaseMonths | None = None

    @model_validator(mode="after")
    def require_change(self) -> Self:
        if not self.model_dump(exclude_none=True):
            raise ValueError("至少提交一个要更新的字段")
        return self


class Compare(Args):
    listing_refs: list[ShortText] = Field(min_length=1, max_length=6)
    destination: Place | None = None


class ManageViewing(Args):
    operation: viewings.Operation
    listing_ref: ShortText | None = None
    appointment_id: viewings.RecordId | None = None
    slot: ViewingSlot | None = None

    @model_validator(mode="after")
    def require_operation_arguments(self) -> Self:
        if self.operation == "create":
            if self.listing_ref is None:
                raise ValueError("新建看房须指定 listing_ref")
            if "appointment_id" in self.model_fields_set:
                raise ValueError("新建看房不可传入 appointment_id")
        if self.operation == "cancel":
            if "slot" in self.model_fields_set:
                raise ValueError("取消看房不可传入 slot")
        elif self.slot is None:
            raise ValueError("新建看房或改期须指定 slot")
        return self


class Knowledge(Args):
    question: str = Field(min_length=1, max_length=2000)
    region: ShortText | None = None


VIEWING_WORDS = ("看房", "改期", "预约", "取消")
VIEWING_SAVE_GUIDANCE = "批准保存后，请在下一轮继续安排这套房的看房。"

SAVE_WORDS = ("补录", "导入", "加入候选", "保存", "收藏", "加到候选", "放进候选")
BROKER_TEXT = re.compile(r"中介(?:原文|消息)\s*[:：]")
QUOTED_BROKER_TEXT = re.compile(r'^\s*(?:“([^”]*)”|「([^」]*)」|"([^"]*)")', re.S)
MEMORY_WORDS = ("记住这条记忆", "写入决策记忆")
PREFERENCE_WORDS = (
    "记住",
    "记下",
    "记一下",
    "记录偏好",
    "更新偏好",
    "修改偏好",
    "设置偏好",
    "更新我的偏好",
    "修改我的偏好",
    "清空偏好",
)
CONDITION_UPDATE_WORDS = (
    "更新找房条件",
    "修改找房条件",
    "保存找房条件",
    "保存工作区找房条件",
    "更新长期条件",
    "修改长期条件",
    "保存长期条件",
)
COMMUTE_DESTINATION_PATTERN = (
    r"通勤\s*(?:到|去|目的地\s*(?:是|[:：]))\s*([^，,。！？?!]+)"
)
WORKPLACE_PATTERNS = (
    COMMUTE_DESTINATION_PATTERN,
    r"(?:公司|单位|办公(?:室|地|地点)?|上班(?:地|地点|的地方)?)\s*(?:在|是|位于|调到|搬到|换到|迁到|[:：])\s*([^，,。！？?!；;\n]{2,40})",
    r"在\s*([^，,。！？?!\n]{2,36}?)\s*(?:上班|工作|办公)",
)
CITIES = (
    "北京",
    "上海",
    "杭州",
    "深圳",
    "广州",
    "成都",
    "南京",
    "苏州",
    "天津",
    "重庆",
    "武汉",
    "西安",
)
CHANGED_CITY_NOTICE = "城市已变更，新通勤地待补充。"


def extract_workplace_destination(text: str) -> str | None:
    """Extract a workplace/commute destination mentioned naturally by the user."""
    for pattern in WORKPLACE_PATTERNS:
        match = re.search(pattern, text)
        if not match:
            continue
        raw = match[1].strip(" \t\n，,。；;：:")
        raw = re.sub(r"(?:附近|周边|旁边|一带|那边|这边)$", "", raw).strip()
        if 2 <= len(raw) <= 60 and raw not in {
            "这里",
            "那里",
            "公司",
            "单位",
            "市区",
            "市中心",
        }:
            return raw
    return None


def pending_district_search(context: Context) -> dict:
    for turn in reversed(context.history):
        trace = turn.trace
        platform_searches = [
            step
            for step in [trace, *reversed(trace.steps)]
            if step.tool == "search_external_listings"
            or (
                step.tool == "search_listings"
                and step.arguments.get("scope") == "platform"
            )
        ]
        if not platform_searches:
            continue
        for step in [trace, *platform_searches]:
            if "destination_district" in step.result.get("missing", ()):
                return step.result["search_args"]
        break
    return {}


def district_confirmation_reply(text: str, city: str) -> str | None:
    label = text.strip(" \t\n。！？!?")
    label = re.sub(
        r"^(?:(?:公司|单位|通勤目的地)(?:所在区)?\s*)?(?:在|是|位于)\s*", "", label
    )
    return normalize_district(city, label)


def workplace_for_turn(text: str, context: Context) -> str | None:
    pending = pending_district_search(context)
    if pending and district_confirmation_reply(text, pending["city"]):
        return None
    return extract_workplace_destination(text)


def declined_action(text: str, words: tuple[str, ...]) -> bool:
    pattern = "|".join(map(re.escape, words))
    return bool(
        re.search(
            rf"(?:不必|不用|不要|(?<!分)别|无需|暂不|先不|不)\s*(?:分别\s*)?(?:{pattern})",
            text,
        )
    )


def requested_action(text: str, words: tuple[str, ...]) -> bool:
    return any(word in text for word in words) and not declined_action(text, words)


def broker_source(text: str) -> tuple[str, str] | None:
    if not (label := BROKER_TEXT.search(text)):
        return None
    request, source = text[: label.start()], text[label.end() :]
    # Without closing quotes, all text after the label is treated as source material.
    if quote := QUOTED_BROKER_TEXT.match(source):
        request += "\n" + source[quote.end() :]
        source = next(part for part in quote.groups() if part is not None)
    return request, source


def requested_save(text: str) -> bool:
    if declined_action(text, SAVE_WORDS) or re.search(
        r"待审批(?:操作|卡)?|(?:批准|审批)(?:后|再)(?:执行|保存)", text
    ):
        return False
    return any(
        requested_action(sentence, SAVE_WORDS)
        and not re.search(
            r"如果|假如|假设|比如|例如|怎么保存|如何保存|能否保存", sentence
        )
        for sentence in re.split(r"[。！？!?；;\n]", text)
    )


def memory_command(text: str) -> re.Match[str] | None:
    return re.match(rf"\s*(?:请\s*)?(?:帮我\s*)?(?:{'|'.join(MEMORY_WORDS)})", text)


EMPTY_REASONS = {
    "no_city_matches": "该城市暂无候选。",
    "over_budget": "该城市暂无预算内候选。",
    "lease_too_short": "预算内房源的最短租期均超过计划租期。",
    "lease_unconfirmed": "预算内暂无已知满足租期的候选。",
}
FEE_LABELS: dict[comparison.FeeField, str] = {
    "monthly_management_fee_cny": "管理费",
    "agency_fee_cny": "中介费",
    "deposit_cny": "押金",
}


class ReadContext:
    """Workspace-scoped services for tools that can run without a turn transaction."""

    __slots__ = ("workspace_id", "_map_provider_factory")

    def __init__(
        self,
        workspace_id: str,
        *,
        map_provider_factory: Callable[[], MapProvider] | None = None,
    ):
        self.workspace_id = workspace_id
        self._map_provider_factory = map_provider_factory

    def search(self, filters: listings.ListingFilters) -> listings.ListingSearchResult:
        return listings.search_listings(filters, workspace_id=self.workspace_id)

    def search_external(
        self, query: listing_sources.ExternalSearchQuery
    ) -> listing_sources.ExternalSearchResult:
        return listing_sources.get_listing_source_orchestrator().search(query)

    def get_listings(self, ids: Sequence[str]) -> list[listings.Listing]:
        return listings.list_listings(ids, workspace_id=self.workspace_id)

    def schedule(self) -> viewings.Schedule:
        return viewings.get_schedule(workspace_id=self.workspace_id)

    def resolve_map(
        self, items: Sequence[listings.Listing], destination: Place | None
    ) -> MapResolveResult | None:
        if not items:
            return None
        payload = [
            MapListingInput(
                id=record.id,
                title=record.title,
                city=record.city,
                district=record.district,
                address=record.address,
                monthly_rent_cny=record.monthly_rent_cny,
                source_name=record.source_name,
            )
            for record in items
        ]
        try:
            return resolve_map_sync(payload, destination, provider=self._map_provider())
        except Exception:
            return None

    def compare(
        self,
        data: comparison.ComparisonRequest,
        external_candidates: Sequence[Candidate] = (),
        *,
        now: datetime | None = None,
    ) -> comparison.ComparisonResult:
        scoped_ids = {
            entry.id: entry.workspace_listing_id(self.workspace_id)
            for entry in external_candidates
        }
        stored = {
            record.id: record
            for record in self.get_listings(
                list(dict.fromkeys([*data.listing_ids, *scoped_ids.values()]))
            )
        }
        for entry in external_candidates:
            if entry.id in stored:
                continue
            saved = stored.get(scoped_ids.get(entry.id))
            # The trace keeps the IDs shown in search while using workspace confirmations.
            stored[entry.id] = (
                saved.model_copy(update={"id": entry.id})
                if saved is not None
                else comparison_snapshot(entry, now)
            )
        records = [
            stored[listing_id]
            for listing_id in data.listing_ids
            if listing_id in stored
        ]
        return asyncio.run(
            comparison.compare_records(data, self._map_provider(), records)
        )

    def _map_provider(self) -> MapProvider:
        return (self._map_provider_factory or get_map_provider)()

    def retrieve_knowledge(
        self, question: str, region: str | None, day: date, *, telemetry: dict
    ) -> list[Evidence]:
        # The model integration consumes the tool schemas from this registry.
        from app.integrations import knowledge

        return knowledge.retrieve_dual(
            question, region, day, workspace_id=self.workspace_id, telemetry=telemetry
        )


class WriteContext(ReadContext):
    """Use the cursor of the already-locked turn or approval transaction."""

    __slots__ = ("cursor", "proposal")

    def __init__(
        self,
        cursor: TransactionCursor,
        workspace_id: str,
        *,
        map_provider_factory: Callable[[], MapProvider] | None = None,
    ):
        if cursor is None or getattr(cursor, "connection", None) is None:
            raise TypeError("WriteContext requires a transaction cursor")
        super().__init__(workspace_id, map_provider_factory=map_provider_factory)
        self.cursor = cursor
        self.proposal: ApprovalRequest | None = None

    def search(self, filters: listings.ListingFilters) -> listings.ListingSearchResult:
        records = listings.read_listings(
            self.cursor, None, workspace_id=self.workspace_id
        )
        return listings.filter_listings(records, filters)

    def get_listings(self, ids: Sequence[str]) -> list[listings.Listing]:
        if not ids:
            return []
        return listings.read_listings(self.cursor, ids, workspace_id=self.workspace_id)

    def locked_listings(self, ids: Sequence[str]) -> list[listings.Listing]:
        return listings.read_listings(
            self.cursor, ids, workspace_id=self.workspace_id, lock=True
        )

    def workspace(self, *, lock: Literal["update"] | None = None) -> dict:
        return workspaces.require_workspace(self.cursor, self.workspace_id, lock=lock)

    def latest_pending(self, session_id: str) -> PendingActionView | None:
        from app.agent.approvals import latest_pending

        return latest_pending(self.cursor, self.workspace_id, session_id)

    def resolve_chat_action(
        self,
        session_id: str,
        action_id: str,
        *,
        approve: bool,
        execute: Callable[[ApprovalTool, dict], dict],
    ) -> PendingActionView:
        from app.agent.approvals import resolve_action

        self.cursor.execute("SAVEPOINT resolve_chat_action")
        try:
            return resolve_action(
                self.cursor,
                self.workspace_id,
                session_id,
                action_id,
                approve=approve,
                execute=execute,
            )
        except Exception:
            self.cursor.execute("ROLLBACK TO SAVEPOINT resolve_chat_action")
            raise

    def schedule(self) -> viewings.Schedule:
        return viewings.read_schedule(self.cursor, workspace_id=self.workspace_id)

    def save_external(
        self, selection: listing_sources.ExternalSave | listings.Listing
    ) -> listings.Listing:
        return listings.save_external_listing(
            listing_sources.resolve_external(selection)
            if isinstance(selection, listing_sources.ExternalSave)
            else selection,
            workspace_id=self.workspace_id,
            transaction=self.cursor,
        )

    def save_external_batch(
        self, records: Sequence[listings.Listing]
    ) -> list[listings.Listing]:
        # Keep the savepoint inside the turn transaction. Releasing an outermost
        # SQLite savepoint would commit before the caller can roll back the turn.
        self.cursor.execute("SAVEPOINT save_external_batch")
        try:
            return [self.save_external(record) for record in records]
        except Exception:
            self.cursor.execute("ROLLBACK TO SAVEPOINT save_external_batch")
            raise

    def update_preferences(
        self, data: workspaces.WorkspaceUpdate
    ) -> workspaces.Workspace:
        return workspaces.update_workspace(
            self.workspace_id, data, transaction=self.cursor
        )

    def import_record(self, data: listings.ListingInput) -> listings.Listing:
        return listings.import_listing(
            data,
            source="agent",
            transaction=self.cursor,
            workspace_id=self.workspace_id,
        )

    def record_memory(self, data: WorkspaceMemoryCreate) -> memories.WorkspaceMemory:
        return memories.create_memory(
            self.workspace_id, data, source_kind="agent", transaction=self.cursor
        )

    def latest_viewing_appointment_id(self) -> str | None:
        return viewings.latest_confirmed_appointment_id(
            self.cursor, workspace_id=self.workspace_id
        )

    def prepare_viewing(
        self, request: ViewingRequest
    ) -> tuple[viewings.ViewingChange, viewings.Appointment | None]:
        workspace = self.workspace(lock="update")
        return viewings.prepare_approval_change(
            self.cursor,
            request,
            workspace_id=self.workspace_id,
            max_monthly_rent_cny=workspace["max_monthly_rent_cny"],
        )

    def execute_viewing(
        self, change: viewings.ViewingChange, max_monthly_rent_cny: int | None
    ) -> viewings.Draft:
        return viewings.execute_change(
            self.cursor,
            change,
            workspace_id=self.workspace_id,
            max_monthly_rent_cny=max_monthly_rent_cny,
        )

    def create_pending_action(
        self, session_id: str, tool: ApprovalTool, request: ApprovalRequest
    ) -> PendingActionView:
        from app.agent.approvals import create_action

        self.proposal = request
        return create_action(
            self.cursor,
            self.workspace_id,
            session_id,
            tool,
            title=request.title,
            summary=request.summary,
            arguments=request.arguments,
            preview=request.preview,
        )


class FixtureAccess(Protocol):
    """The in-memory services used by the offline tool evaluations."""

    def search(
        self, filters: listings.ListingFilters
    ) -> listings.ListingSearchResult: ...
    def get_listings(self, ids: Sequence[str]) -> list[listings.Listing]: ...
    def schedule(self) -> viewings.Schedule: ...
    def compare(
        self, data: comparison.ComparisonRequest
    ) -> comparison.ComparisonResult: ...
    def import_record(self, data: listings.ListingInput) -> listings.Listing: ...
    def latest_viewing_appointment_id(self) -> str | None: ...
    def prepare_viewing(
        self, request: ViewingRequest
    ) -> tuple[viewings.ViewingChange, viewings.Appointment | None]: ...
    def execute_viewing(
        self, change: viewings.ViewingChange, max_monthly_rent_cny: int | None
    ) -> viewings.Draft: ...
    def create_pending_action(
        self, session_id: str, tool: ApprovalTool, request: ApprovalRequest
    ) -> PendingActionView: ...


ToolAccess = ReadContext | FixtureAccess
WriteAccess = WriteContext | FixtureAccess


def require_write_access(access: ToolAccess) -> WriteAccess:
    if isinstance(access, ReadContext) and not isinstance(access, WriteContext):
        raise AgentError("tool_not_allowed", "当前消息没有授权此操作。")
    return access


def require_transaction(access: ToolAccess) -> WriteContext:
    if not isinstance(access, WriteContext):
        raise AgentError("tool_not_allowed", "当前消息没有授权此操作。")
    return access


@dataclass(frozen=True, slots=True)
class ToolCall:
    name: str
    text: str
    context: Context
    access: ToolAccess
    trace: Trace
    model: Model | None = None
    source_text: str | None = None
    session_id: str | None = None
    task_step: bool = False


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    title: str
    summary: str
    arguments: dict
    preview: dict
    approval_tool: ApprovalTool | None = None


@dataclass(frozen=True, slots=True)
class ApprovalSpec[ArgsT: BaseModel]:
    keywords: tuple[str, ...]
    declined_code: str
    prepare: Callable[[ArgsT, ToolCall], ApprovalRequest]
    execute: Callable[[dict, Facts, WriteAccess], tuple[str, dict]]
    explicit_command: Callable[[str], object] | None = None
    sync_context: Callable[[Context, dict], None] | None = None
    approval_required: bool = False

    def explicitly_requested(self, text: str) -> bool:
        if self.explicit_command is not None:
            return bool(self.explicit_command(text))
        return requested_action(text, self.keywords)


def candidate(record: listings.Listing, *, keyword: str | None = None) -> Candidate:
    entry = Candidate(
        id=record.id,
        title=record.title,
        city=record.city,
        district=record.district,
        monthly_rent_cny=record.monthly_rent_cny,
        min_lease_months=record.min_lease_months,
        monthly_management_fee_cny=record.monthly_management_fee_cny,
        agency_fee_cny=record.agency_fee_cny,
        deposit_cny=record.deposit_cny,
    )
    source = record.external_source
    if source is None:
        return entry
    return entry.model_copy(
        update=record.model_dump(
            include={
                "source_name",
                "source_note",
                "layout",
                "area_sqm",
                "address",
                "min_lease_months",
                "snapshot_date",
            }
        )
        | source.model_dump(include=set(Candidate.model_fields) - {"url", "photo_url"})
        | {
            "url": str(source.url) if source.url else None,
            "photo_url": str(source.photo_url) if source.photo_url else None,
            "keyword": keyword,
        }
    )


def _saved_candidate(record: listings.Listing, previous: Candidate) -> Candidate:
    return candidate(record, keyword=previous.keyword).model_copy(
        update=previous.model_dump(
            include={"match_tier", "match_district", "matched_keyword"}
        )
    )


def comparison_snapshot(
    entry: Candidate, now: datetime | None, *, fallback: bool = False
) -> listings.Listing:
    timestamp = entry.queried_at or now or datetime.now(BEIJING)
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=BEIJING)
    snapshot_date = entry.snapshot_date or timestamp.astimezone(BEIJING).date()
    source_note = entry.source_note
    source = None
    if entry.queried_at is not None:
        fields = entry.model_dump(include=set(listings.ExternalSource.model_fields))
        fields["queried_at"] = timestamp
        if fallback:
            fields.update(
                rent_from_cny=entry.rent_from_cny or entry.monthly_rent_cny,
                rent_to_cny=entry.rent_to_cny or entry.monthly_rent_cny,
                snapshot_fallback=True,
            )
            disclosure = listings.snapshot_fallback_note(snapshot_date)
            note = source_note or ""
            if disclosure not in note:
                source_note = "；".join(
                    filter(
                        None, (note[: 499 - len(disclosure)].rstrip("； "), disclosure)
                    )
                )
        source = listings.ExternalSource.model_validate(fields)
    source_name = entry.source_name
    if not source_name:
        assert entry.provider is not None
        source_name = listing_sources.LABELS[entry.provider]
    return listings.Listing(
        **entry.model_dump(include=set(listings.ListingDetails.model_fields) | {"id"}),
        source_kind="external",
        source_name=source_name,
        snapshot_date=snapshot_date,
        source_note=source_note,
        external_source=source,
    )


def _external_fallback_snapshot(entry: Candidate) -> listings.Listing | None:
    if not (entry.provider and entry.reference and entry.url and entry.queried_at):
        return None
    try:
        return comparison_snapshot(entry, None, fallback=True)
    except ValidationError:
        return None


def resolve_candidate(
    ref: str, context: Context, *, external_only: bool = False
) -> Candidate:
    index = LISTING_ORDINALS.get(ref)
    if index is not None and index < len(context.facts.candidates):
        entry = context.facts.candidates[index]
        if external_only:
            _require_platform_listing(entry)
        return entry
    matches = [
        record
        for record in context.facts.candidates
        if ref in (record.id, record.title, record.reference)
        and (not external_only or (record.provider and record.reference))
    ]
    if len(matches) == 1:
        return matches[0]
    raise AgentError(
        "listing_reference_unresolved",
        "请先筛选或补录，再使用结果中的名称或序号指定房源。",
    )


LISTING_ORDINALS = {
    f"第{value}套": index
    for index, name in enumerate((*"一二三四五六七八九十", "十一", "十二"))
    for value in (name, index + 1)
}
LISTING_ORDINAL_PATTERN = re.compile("|".join(LISTING_ORDINALS))


def requested_platform_entries(text: str, context: Context) -> list[Candidate]:
    entries = [entry for entry in context.facts.candidates if entry.provider]
    aliases = {
        value
        for entry in entries
        for value in (entry.title, entry.id, entry.reference)
        if value and not value.isdecimal()
    }
    pattern = "|".join(
        [
            *map(re.escape, sorted(aliases, key=len, reverse=True)),
            LISTING_ORDINAL_PATTERN.pattern,
        ]
    )
    text = re.sub(r"[,，]?(?:想|打算)?留作备选", "保存", text)
    # A comma can separate references in the same list or start an unrelated request.
    clauses = []
    for sentence in re.split(r"[。！？!?；;\n]", text):
        parts = re.split(r"[,，]", sentence)
        for i, part in enumerate(parts):
            if requested_save(part):
                clauses.append(part)
            elif i and requested_save(parts[0]):
                refs = re.split(r"并|然后", part, maxsplit=1)[0]
                if re.fullmatch(r"[、和及与\s]*", re.sub(pattern, "", refs)):
                    clauses.append(refs)
    text = "。".join(clauses)
    chosen: dict[str, Candidate] = {}
    for match in re.finditer(pattern, text):
        try:
            entry = resolve_candidate(match[0], context, external_only=True)
        except AgentError:
            continue
        chosen[entry.id] = entry
    if not chosen and requested_save(text):
        if re.search("全部|全都|都保存|都加入|所有|这几套", text):
            return entries
        if count := re.search(r"(前|这)([0-9一二两三四五六七八九十]+)套", text):
            size = lease_number(count[2])
            if count[1] == "前" or size == len(entries):
                return entries[:size]
    return list(chosen.values())


def display_slot(slot: viewings.ViewingSlot) -> str:
    start = slot.starts_at.astimezone(BEIJING)
    end = slot.ends_at.astimezone(BEIJING)
    weekdays = "一二三四五六日"
    start_label = f"{start:%Y-%m-%d}（周{weekdays[start.weekday()]}）{start:%H:%M}"
    end_label = f"{end:%H:%M}"
    if start.date() != end.date():
        end_label = f"{end:%Y-%m-%d}（周{weekdays[end.weekday()]}）{end_label}"
    return f"{start_label}–{end_label}"


def _missing_commute_reason(status: str) -> str:
    return {
        "not_requested": "未指定目的地",
        "missing_origin": "缺少房源地址",
        "service_unavailable": "地图服务暂不可用",
    }.get(status, "未查到可用通勤路线")


def _format_distance_note(point: MapListingPoint) -> str:
    parts: list[str] = []
    if point.straight_distance_meters is not None:
        km = point.straight_distance_meters / 1000
        prefix = "距公司示意约" if point.source == "demo" else "距公司直线约"
        parts.append(
            f"{prefix} {km:.1f} km"
            if km >= 1
            else f"{prefix} {point.straight_distance_meters} m"
        )
    if point.duration_seconds is not None:
        minutes = (point.duration_seconds + 59) // 60
        label = "演示估算公交" if point.source == "demo" else "高德预计公交"
        parts.append(f"{label} {minutes} 分钟")
    elif point.commute_status != "not_requested":
        parts.append(f"{_missing_commute_reason(point.commute_status)}，公交时长未知")
    return "，".join(parts)


def destination_for_city(
    context: Context, city: str, *, requested: Place | None = None, stated: bool = False
) -> tuple[Place | None, bool]:
    workspace_city = context.workspace_conditions.get("city")
    old_city = str(workspace_city or "").removesuffix("市")
    target_city = city.removesuffix("市")
    changed = bool(old_city and old_city != target_city)
    old_address = context.workspace_conditions.get("destination_address")
    address = requested.address if requested else context.destination_address
    if not address:
        return None, changed
    address_city = next(
        (
            name
            for name in (*CITIES, old_city)
            if name and (address.startswith(name) or f"{name}市" in address)
        ),
        None,
    )
    if (
        (requested is not None and requested.city.removesuffix("市") != target_city)
        or (address_city is not None and address_city != target_city)
        or (
            changed
            and (
                address == old_address
                or (
                    not stated
                    and address_city is None
                    and address != context.destination_address
                )
            )
        )
    ):
        return None, True
    return Place(city=city, address=address), False


def require_read_services(access: ToolAccess) -> ReadContext:
    if not isinstance(access, ReadContext):
        raise AgentError("tool_not_allowed", "当前消息没有授权此操作。")
    return access


def _search_filters(args: Search, call: ToolCall) -> dict:
    if detected := workplace_for_turn(call.text, call.context):
        call.context.destination_address = detected
    facts = call.context.facts
    for field in SEARCH_FIELDS:
        value = getattr(args, field)
        if value is not None and field not in call.context.locked_search_fields:
            setattr(facts, field, value)
    return {field: getattr(facts, field) for field in SEARCH_FIELDS}


def _unknown_cost_note(costs: comparison.Costs) -> str:
    notes = []
    if "monthly_management_fee_cny" in costs.unknown_fields:
        notes.append("管理费未提供（不可按 0 元或无管理费估算）")
    other_fields = [
        FEE_LABELS[field]
        for field in costs.unknown_fields
        if field != "monthly_management_fee_cny"
    ]
    if other_fields:
        notes.append("、".join(other_fields) + "未提供（不可按 0 元估算）")
    return "；".join(notes)


def _search(args: Search, call: ToolCall) -> str:
    if args.scope == "platform":
        return _search_platform(args, call)
    return _search_workspace(args, call)


def missing_search_fields(scope: str, filters: dict) -> tuple[str, ...]:
    required = (
        SEARCH_FIELDS if scope == "workspace" else ("city", "max_monthly_rent_cny")
    )
    return tuple(field for field in required if filters[field] is None)


def _apply_dealbreakers(
    records: list[listings.Listing], context: Context
) -> list[listings.Listing]:
    terms = tuple(
        term
        for content in active_dealbreakers(context).values()
        for term in excluded_terms(content)
    )
    return [
        record
        for record in records
        if not matches_any_term(record, terms)
        and (not context.excluded_candidates or not context.excluded(candidate(record)))
    ]


def _within_task_district(
    records: list[listings.Listing], context: Context
) -> list[listings.Listing]:
    if context.task_district is None:
        return records
    return [
        record
        for record in records
        if normalize_district(record.city, record.district or "")
        == context.task_district
    ]


def _search_workspace(args: Search, call: ToolCall) -> str:
    context, trace, access = call.context, call.trace, call.access
    filters = _search_filters(args, call)
    trace.arguments = {"scope": args.scope, **filters}
    if missing := missing_search_fields(args.scope, filters):
        trace.status = "needs_input"
        trace.result = {"missing_fields": list(missing)}
        return "请补充" + "、".join(SEARCH_FIELDS[field] for field in missing) + "。"
    result = access.search(listings.ListingFilters.model_validate(filters))
    effective = context.effective_search_criteria()
    matches = prefer_listings(
        _within_task_district(_apply_dealbreakers(result.matches, context), context),
        context.effective_search_preferences(),
    )
    pending = _within_task_district(
        _apply_dealbreakers(result.pending_confirmation, context), context
    )
    limit = SESSION_CANDIDATE_LIMIT if call.model is not None else 6
    visible = matches[:limit]
    context.facts.candidates = [candidate(record) for record in visible]
    destination, changed_city = destination_for_city(context, filters["city"])
    map_result = (
        access.resolve_map(visible, destination)
        if visible and destination and isinstance(access, ReadContext)
        else None
    )
    map_by_id = {pt.id: pt for pt in map_result.items} if map_result else {}
    trace.result = {
        "ids": [record.id for record in matches],
        "pending_ids": [record.id for record in pending],
        "code": result.empty_reason,
        "effective_criteria": effective
        | {"destination_address": destination.address if destination else None},
        "matches": [
            record.model_dump(include={"id", "title", "city", "monthly_rent_cny"})
            for record in matches
        ],
        **(
            {"map_context": map_result.model_dump(mode="json")}
            if map_result is not None
            else {}
        ),
    }
    header = f"{filters['city']} · 月租不超过 {filters['max_monthly_rent_cny']} 元 · 租住 {filters['lease_months']} 个月"
    if destination:
        header += f" · 公司/通勤地：{destination.address}"
    lines = [header]
    if changed_city:
        lines.append(CHANGED_CITY_NOTICE)
    if matches:
        for index, record in enumerate(visible, 1):
            dist_note = (
                _format_distance_note(map_by_id[record.id])
                if record.id in map_by_id
                else ""
            )
            suffix = f"（{dist_note}）" if dist_note else ""
            fees = _unknown_cost_note(comparison.calculate_costs(record))
            lines.append(
                f"{index}. {record.title}，{record.monthly_rent_cny} 元/月"
                + ("（官网报价上限）" if record.uses_source_range else "")
                + suffix
                + (f"，{fees}。" if fees else "")
            )
        if len(matches) > len(context.facts.candidates):
            lines.append(f"共 {len(matches)} 套，当前列出前 {limit} 套供对话引用。")
    else:
        lines.append(EMPTY_REASONS.get(result.empty_reason, "暂无符合条件的房源。"))
    if pending:
        lines.append("租期待确认：" + "、".join(record.title for record in pending[:6]))
    return "\n".join(lines)


def _location_terms(text: str | None, city: str) -> set[str]:
    if not text:
        return set()
    text = text.casefold()
    terms = set(text.split())
    if district := re.match(
        rf"^(?:{re.escape(city.casefold().removesuffix('市'))}市?)?([^\s]{{2,4}}?[区县])\s*(.*)$",
        text,
    ):
        terms.update(part for part in district.groups() if part)
    return terms | {term[:-1] for term in terms if len(term) > 2 and term[-1] in "区县"}


def _commute_order(point: MapListingPoint | None) -> tuple[float, float]:
    if point is None:
        return inf, inf
    distance = point.straight_distance_meters
    if distance is None:
        distance = point.transit_distance_meters
    if point.source == "demo" and point.precision == "district_approx":
        distance = None
    duration = point.duration_seconds
    return (
        distance if distance is not None else inf,
        duration if duration is not None else inf,
    )


def _legacy_platform_order(
    pool: list[listings.Listing],
    query: listing_sources.ExternalSearchQuery,
    destination: Place | None,
    access: ReadContext,
    *,
    preferences: str,
) -> tuple[list[listings.Listing], MapResolveResult | None, bool]:
    keyword_terms = _location_terms(query.keyword, query.city)
    destination_terms = _location_terms(
        destination.address if destination else None, query.city
    )
    relevance = {
        record.id: (
            sum(keyword_matches(record, term) for term in keyword_terms),
            sum(keyword_matches(record, term) for term in destination_terms),
        )
        for record in pool
    }
    records = sorted(
        pool,
        key=lambda record: (
            *(-score for score in relevance[record.id]),
            record.monthly_rent_cny,
            record.id,
        ),
    )
    records = prefer_listings(records, preferences)[
        : MAX_TRANSIT_ITEMS if destination else query.target_count
    ]
    map_result = (
        access.resolve_map(records, destination) if records and destination else None
    )
    map_by_id = {pt.id: pt for pt in map_result.items} if map_result else {}
    if destination:
        records.sort(
            key=lambda record: (
                -relevance[record.id][0],
                *_commute_order(map_by_id.get(record.id)),
                -relevance[record.id][1],
                record.monthly_rent_cny,
                record.id,
            )
        )
    records = prefer_listings(records, preferences)[: query.target_count]
    keyword_fallback = bool(
        records
        and keyword_terms
        and not any(relevance[record.id][0] for record in records)
    )
    return records, map_result, keyword_fallback


_DISTRICT_SORT_LABELS = {
    "distance_commute": "核心通勤圈优先，有测算数据时按距离或通勤测算排序",
    "district_then_rent": "核心通勤圈按公司所在区、邻近区顺序和月租排序",
    "rent": "按月租从低到高排序",
}
_TIER_LABELS: dict[listings.ListingMatchTier, str] = {
    "keyword_direct": "关键词直达",
    "company_district": "公司同区",
    "adjacent_district": "邻近区",
    "city_fallback": "同城兜底",
}


def _district_summary(
    scope: listing_sources.DistrictSearch, records: list[listings.Listing]
) -> str:
    details = []
    if scope.mode == "citywide_override":
        details.append("已按要求全城找房")
    elif scope.mode == "cross_district_keyword":
        details.append("已按指定的跨区关键词检索")
    elif scope.mode == "keyword_direct":
        details.append("已按指定关键词检索")
    if scope.effective_districts:
        company, *neighbors = scope.effective_districts
        details.append(f"已检索公司所在区（{company}）")
        if neighbors:
            details.append("已补查邻近区（" + "、".join(neighbors) + "）")
    if scope.used_city_fallback:
        details.append("已补查同城房源，兜底房源排在最后")
    tiers = Counter(
        record.external_source.match_tier
        for record in records
        if record.external_source
    )
    counts = [
        f"{label} {tiers[tier]} 套"
        for tier, label in _TIER_LABELS.items()
        if tiers[tier]
    ]
    if counts:
        details.append("本次展示 " + "、".join(counts))
    details.append(_DISTRICT_SORT_LABELS[scope.sort_basis])
    return "，".join(details) + "。"


def _search_platform(args: Search, call: ToolCall) -> str:
    context, trace, access = (
        call.context,
        call.trace,
        require_read_services(call.access),
    )
    filters = _search_filters(args, call)
    if missing := missing_search_fields(args.scope, filters):
        trace.status = "needs_input"
        trace.result = {"missing_fields": list(missing)}
        return "请补充" + "、".join(SEARCH_FIELDS[field] for field in missing) + "。"
    city = filters["city"]
    pending = (
        pending_district_search(context)
        if args.target_district or args.skip_district_priority
        else {}
    )
    if pending and pending["city"].removesuffix("市") != city.removesuffix("市"):
        pending = {}
    address = (
        args.destination_address
        or workplace_for_turn(call.text, context)
        or pending.get("destination_address")
    )
    requested = Place(city=city, address=address) if address else None
    destination, changed_city = destination_for_city(
        context, city, requested=requested, stated=True
    )
    assumed_lease = filters["lease_months"] is None
    count = re.search(r"(?<!第)([0-9一二两三四五六七八九十]+)\s*套", call.text)
    target = (
        min(SESSION_CANDIDATE_LIMIT, max(6, lease_number(count[1]))) if count else 6
    )
    query = listing_sources.ExternalSearchQuery(
        city=city,
        max_monthly_rent_cny=filters["max_monthly_rent_cny"],
        lease_months=filters["lease_months"] or 6,
        providers=args.providers
        if args.providers is not None
        else pending.get("providers"),
        keyword=normalize_search_keyword(context.task_district or args.keyword),
        destination_address=destination.address if destination else None,
        target_district=(
            normalize_district(city, args.target_district) or args.target_district
        )
        if args.target_district
        else None,
        skip_district_priority=args.skip_district_priority,
        target_count=target,
    )
    search_args = query.model_dump(
        mode="json", exclude={"refresh", "page", "effective_districts"}
    )
    trace.arguments = {"scope": args.scope, **search_args}
    result = access.search_external(query)
    scope = result.district_search
    trace.result = {
        "search_args": search_args,
        "effective_criteria": context.effective_search_criteria()
        | {
            "destination_address": query.destination_address,
            "lease_months": query.lease_months,
        },
        "source_statuses": [
            source.model_dump(mode="json") for source in result.source_statuses
        ],
        "code": result.empty_reason,
        "keyword": query.keyword,
    }
    if scope is not None:
        trace.result["district_search"] = scope.model_dump(mode="json")
        if scope.mode == "district_confirmation_required":
            trace.status = "needs_input"
            trace.result.update(
                external_matches=[], ids=[], missing=["destination_district"]
            )
            return (
                f"暂时无法确定通勤目的地「{scope.destination_address}」所在的行政区。"
                "请告诉我所在区，或回复「全城找房」或「跳过分区」直接查全城。"
            )

    pool = _within_task_district(
        _apply_dealbreakers(result.matches + result.pending_confirmation, context),
        context,
    )
    keyword_fallback = False
    preferences = context.effective_search_preferences()
    if scope is None:
        records, map_result, keyword_fallback = _legacy_platform_order(
            pool,
            query,
            destination,
            access,
            preferences=preferences,
        )
    else:
        if scope.sort_basis == "rent":
            pool.sort(key=lambda record: (record.monthly_rent_cny, record.id))
        else:
            sort_key, _ = district_listing_order(pool, scope.effective_districts)
            pool.sort(key=sort_key)
        records = prefer_listings(pool, preferences)[: query.target_count]
        map_result = result.map_context
        if (
            map_result is None
            and records
            and destination
            and scope.mode != "district_priority"
        ):
            map_result = access.resolve_map(records, destination)
    context.facts.candidates = [
        candidate(record, keyword=query.keyword) for record in records
    ]
    map_by_id = {pt.id: pt for pt in map_result.items} if map_result else {}
    trace.result |= {
        "external_matches": [record.model_dump(mode="json") for record in records],
        "pending_ids": [
            record.id for record in records if record.min_lease_months is None
        ],
        "ids": [record.id for record in records],
        **({"keyword_fallback": True} if keyword_fallback else {}),
        **(
            {
                "map_context": map_result.model_copy(
                    update={
                        "items": [
                            map_by_id[record.id]
                            for record in records
                            if record.id in map_by_id
                        ]
                    }
                ).model_dump(mode="json")
            }
            if map_result is not None
            else {}
        ),
    }
    header = (
        f"{query.city} · 月租不超过 {query.max_monthly_rent_cny} 元 · "
        f"{'暂按' if assumed_lease else '租住'} {query.lease_months} 个月"
    )
    if destination:
        header += f" · 公司/通勤地：{destination.address}"
    lines = [header]
    if changed_city:
        lines.append(CHANGED_CITY_NOTICE)
    if scope is not None:
        lines.append(_district_summary(scope, records))
    elif keyword_fallback:
        has_commute_data = any(
            _commute_order(map_by_id.get(record.id)) != (inf, inf) for record in records
        )
        order = "按通勤和价格排序" if has_commute_data else "按价格排序"
        lines.append(f"未在目标关键词附近直接命中，以下展示同城预算内房源（{order}）。")
    for index, record in enumerate(records, 1):
        rent_note = "（报价上限）" if record.uses_source_range else ""
        lease_note = "，租期待确认" if record.min_lease_months is None else ""
        dist_note = (
            _format_distance_note(map_by_id[record.id])
            if record.id in map_by_id
            else ""
        )
        dist_suffix = f"，{dist_note}" if dist_note else ""
        lines.append(
            f"{index}. {record.title}，{record.monthly_rent_cny} 元/月{rent_note}，{record.source_name}{lease_note}{dist_suffix}。"
        )
    if not records:
        lines.append(EMPTY_REASONS.get(result.empty_reason, "暂无符合条件的真实房源。"))
    if unavailable := [
        status.label for status in result.source_statuses if status.status != "ok"
    ]:
        lines.append("以下来源未能完成查询：" + "、".join(unavailable) + "。")
    return "\n".join(lines)


def _require_platform_listing(entry: Candidate) -> tuple[ExternalProvider, str]:
    if not entry.provider or not entry.reference:
        raise AgentError(
            "external_listing_required", "请选择真实平台查询结果中的一套房源。"
        )
    return entry.provider, entry.reference


def _external_selection(
    entry: Candidate, facts: Facts, workspace_id: str
) -> listing_sources.ExternalSave:
    provider, reference = _require_platform_listing(entry)
    effective = facts.model_dump(include=set(SEARCH_FIELDS))
    if facts.temporary_search is not None:
        effective.update(
            facts.temporary_search.model_dump(
                include=set(SEARCH_FIELDS), exclude_none=True
            )
        )
    city = effective["city"]
    if city and city != entry.city:
        raise AgentError(
            "listing_city_changed", "当前找房城市已变更，请重新查询后保存。"
        )
    selection = listing_sources.ExternalSave(
        provider=provider,
        reference=reference,
        city=city or entry.city,
        max_monthly_rent_cny=effective["max_monthly_rent_cny"]
        or entry.monthly_rent_cny,
        lease_months=effective["lease_months"] or 6,
        keyword=entry.keyword,
        workspace_id=workspace_id,
        refresh=True,
    )
    if entry.has_matched_keyword:
        selection.matched_keyword = entry.matched_keyword
    return selection


class BatchSaveFailure(AgentError):
    def __init__(
        self,
        error: AgentError | listing_sources.ListingSourceError,
        failures: dict[str, str],
        retry_ids: list[str],
    ):
        super().__init__(
            error.code, "本批全部未保存。" + "；".join(failures.values()), error.status
        )
        self.retry_ids = retry_ids
        self.failures = failures


def _resolve_save_batch(
    entries: list[Candidate], facts: Facts, workspace_id: str
) -> list[listings.Listing]:
    def resolve(entry: Candidate) -> listings.Listing:
        return listing_sources.resolve_external_with_fallback(
            _external_selection(entry, facts, workspace_id),
            partial(_external_fallback_snapshot, entry),
        )

    resolved = []
    for entry in entries:
        try:
            resolved.append(resolve(entry))
        except (listing_sources.ListingSourceError, AgentError) as error:
            failures = {entry.id: f"《{entry.title}》未完成：{error}"}
            retry_ids = []
            for other in entries:
                if other.id == entry.id:
                    continue
                try:
                    resolve(other)
                except (listing_sources.ListingSourceError, AgentError) as unavailable:
                    failures[other.id] = f"《{other.title}》未完成：{unavailable}"
                else:
                    retry_ids.append(other.id)
            raise BatchSaveFailure(error, failures, retry_ids) from error
    return resolved


def _write_save_external(
    arguments: dict, facts: Facts, access: WriteAccess
) -> tuple[str, dict]:
    access = require_transaction(access)
    # Approvals created before batch save stored a single Candidate at the root.
    entries = [
        Candidate.model_validate(entry)
        for entry in arguments.get("entries", [arguments])
    ]
    resolved = _resolve_save_batch(entries, facts, access.workspace_id)
    scoped_ids = [
        candidate(record).workspace_listing_id(access.workspace_id)
        for record in resolved
    ]
    existing = {record.id: record for record in access.locked_listings(scoped_ids)}
    records = access.save_external_batch(resolved)
    replacements = {
        entry.id: _saved_candidate(record, entry)
        for entry, record in zip(entries, records, strict=True)
    }
    current = [replacements.get(entry.id, entry) for entry in facts.candidates]
    existing_ids = {item.id for item in current}
    missing = [entry for entry in replacements.values() if entry.id not in existing_ids]
    facts.candidates = list(
        {entry.id: entry for entry in [*missing, *current]}.values()
    )[:SESSION_CANDIDATE_LIMIT]

    saved = list({record.id: record for record in records}.values())
    serialized = [record.model_dump(mode="json") for record in saved]
    descriptions = []
    fallback_ids = []
    for record in saved:
        description = f"{record.title}，{record.monthly_rent_cny} 元/月，来源为{record.source_name}"
        if record.external_source and record.external_source.snapshot_fallback:
            description += (
                f"（{listings.snapshot_fallback_note(record.snapshot_date)}）"
            )
            fallback_ids.append(record.id)
        descriptions.append(description)
    return (
        f"已保存 {len(saved)} 套房源到候选：\n" + "\n".join(descriptions),
        {
            "listing_id": saved[0].id,
            "listing": serialized[0],
            "listing_ids": [record.id for record in saved],
            "listings": serialized,
            "saved_count": len(saved),
            "created_listing_ids": [
                record.id for record in saved if record.id not in existing
            ],
            "updated_listing_ids": [
                record.id
                for record in saved
                if record.id in existing and existing[record.id] != record
            ],
            "existing_listing_ids": [
                record.id for record in saved if record.id in existing
            ],
            "snapshot_fallback_ids": fallback_ids,
        },
    )


def _write_import_listing(
    arguments: dict, facts: Facts, access: WriteAccess
) -> tuple[str, dict]:
    record = access.import_record(
        listings.ListingInput.model_validate(arguments["listing"])
    )
    facts.candidates = [candidate(record), *facts.candidates][:SESSION_CANDIDATE_LIMIT]
    return (
        f"已补录 {record.title}，{record.city}，{record.monthly_rent_cny} 元/月。来源标为对话提取。",
        {
            "listing_id": record.id,
            "listing": record.model_dump(mode="json"),
            "risk_notes": arguments["risk_notes"],
        },
    )


def _write_update_preferences(
    arguments: dict, facts: Facts, access: WriteAccess
) -> tuple[str, dict]:
    access = require_transaction(access)
    updated = access.update_preferences(
        workspaces.WorkspaceUpdate.model_validate(arguments)
    )
    conditions = {
        field: getattr(updated, field) for field in SEARCH_FIELDS if field in arguments
    }
    for field, value in conditions.items():
        setattr(facts, field, value)
    return "已更新当前工作区的找房偏好。", {
        "workspace_id": updated.id,
        "preferences_text": updated.preferences_text,
        "destination_address": updated.destination_address,
        **conditions,
    }


def _sync_preferences(context: Context, result: dict) -> None:
    context.preferences_text = result["preferences_text"]
    context.destination_address = result["destination_address"]


def _sync_saved_listings(context: Context, result: dict) -> None:
    for record in result.get("listings") or [result["listing"]]:
        context.saved_listing_titles[record["id"]] = record["title"]


def _write_memory(
    arguments: dict, _facts: Facts, access: WriteAccess
) -> tuple[str, dict]:
    memory = require_transaction(access).record_memory(
        memories.WorkspaceMemoryCreate.model_validate(arguments)
    )
    return "已记录当前工作区的决策记忆。", {"memory": memory.model_dump(mode="json")}


def _prepare_save_external(
    args: SaveExternalCandidate, call: ToolCall
) -> ApprovalRequest:
    context = call.context
    selected: dict[
        str | tuple[ExternalProvider, str, str], tuple[Candidate, ExternalProvider]
    ] = {}
    for ref in args.references:
        entry = resolve_candidate(ref, context, external_only=True)
        selection = _external_selection(entry, context.facts, context.workspace_id)
        selected.setdefault(entry.search_key, (entry, selection.provider))
    entries = [entry for entry, _ in selected.values()]
    title = "保存平台房源到候选"
    if len(entries) == 1:
        [(entry, provider)] = selected.values()
        summary = f"将《{entry.title}》保存到当前工作区候选列表"
        preview = {
            "房源": entry.title,
            "城市": entry.city,
            "月租": entry.monthly_rent_cny,
            "平台": listing_sources.LABELS[provider],
        }
    else:
        summary = f"将 {len(entries)} 套平台房源保存到当前工作区候选列表"
        preview = {
            "房源数量": len(entries),
            "房源列表": [
                f"{entry.title}（{entry.monthly_rent_cny} 元/月）" for entry in entries
            ],
            "城市": "、".join(dict.fromkeys(entry.city for entry in entries)),
            "平台": "、".join(
                dict.fromkeys(
                    listing_sources.LABELS[provider]
                    for _, provider in selected.values()
                )
            ),
        }
    requested_ids = {e.id for e in requested_platform_entries(call.text, context)}
    if call.name == "manage_viewing":
        # The single viewing prerequisite already identifies its requested listing.
        requested_ids = {entries[0].id}
    arguments = {
        "entries": [entry.model_dump(mode="json") for entry in entries],
        "initial_ids": [entry.id for entry in entries if entry.id in requested_ids],
    }
    return ApprovalRequest(title, summary, arguments, preview)


def _prepare_import_listing(args: Import, call: ToolCall) -> ApprovalRequest:
    title = "补录房源到候选"
    summary = f"将《{args.title}》补录到当前工作区候选列表"
    record = listings.ListingInput(
        **args.model_dump(exclude={"risk_notes", "source_note"}),
        source_note=(args.source_note or call.source_text or call.text)[:500],
    )
    arguments = {
        "listing": record.model_dump(mode="json"),
        "risk_notes": args.risk_notes,
    }
    preview = {
        "标题": args.title,
        "城市": args.city,
        "月租": args.monthly_rent_cny,
        "租期": args.min_lease_months,
        "地址": args.address,
        "风险提示": args.risk_notes,
    }
    return ApprovalRequest(title, summary, arguments, preview)


CITY_CHANGE_DESTINATION_PREVIEW = "切换城市时清空原通勤目的地"


def _prepare_update_preferences(
    args: UpdatePreferences, _call: ToolCall
) -> ApprovalRequest:
    title = "更新工作区找房偏好"
    summary = "更新当前工作区所列的找房条件与偏好"
    arguments = args.model_dump(mode="json", exclude_none=True)
    destination = args.destination_address
    if args.city is not None and destination is None:
        destination = CITY_CHANGE_DESTINATION_PREVIEW
    preview = {
        "通勤目的地": destination,
        "偏好档案": args.preferences_text,
        **{
            label: arguments[field]
            for field, label in SEARCH_FIELDS.items()
            if field in arguments
        },
    }
    return ApprovalRequest(title, summary, arguments, preview)


def _prepare_memory(args: WorkspaceMemoryCreate, _call: ToolCall) -> ApprovalRequest:
    title = "记录工作区决策记忆"
    summary = "将这条记忆写入当前工作区，供后续对话参考"
    arguments = args.model_dump(mode="json")
    preview = {"内容": args.content, "类别": args.category, "置顶": args.pinned}
    return ApprovalRequest(title, summary, arguments, preview)


def _compare(args: Compare, call: ToolCall) -> str:
    context, trace, access = call.context, call.trace, call.access
    shortest = bool(SHORTEST_COMMUTE.search(call.text))
    facts = context.facts
    entries = (
        {
            entry.id: entry
            for entry in facts.candidates
            if entry.city == facts.city
            and entry.min_lease_months is not None
            and (
                facts.lease_months is None
                or entry.min_lease_months <= facts.lease_months
            )
            and (
                facts.max_monthly_rent_cny is None
                or entry.monthly_rent_cny <= facts.max_monthly_rent_cny
            )
        }
        if shortest
        else {
            entry.id: entry
            for entry in (resolve_candidate(ref, context) for ref in args.listing_refs)
        }
    )
    if not entries:
        trace.status = "needs_input"
        trace.result = {"missing_fields": ["listing_refs"]}
        return "本次找房暂无可比较的合格结果，请先按当前条件重新找房。"
    destination = None
    changed_city = False
    if args.destination is not None or "通勤" in call.text:
        stated_destination = extract_workplace_destination(call.text)
        if stated_destination:
            context.destination_address = stated_destination
        for city in dict.fromkeys(entry.city for entry in entries.values()):
            destination, changed_city = destination_for_city(
                context, city, requested=None if shortest else args.destination
            )
            if (
                changed_city
                and args.destination
                and args.destination.address != stated_destination
            ):
                current, _ = destination_for_city(context, city)
                if current:
                    destination, changed_city = current, False
            if destination is None:
                break
        if destination is None and not changed_city:
            trace.status = "needs_input"
            trace.result = {"missing_fields": ["destination"]}
            return "请告诉我通勤目的地。"
    ids = list(entries)
    items = []
    for group in batched(ids, 6):
        data = comparison.ComparisonRequest(
            listing_ids=list(group), destination=destination
        )
        external_candidates = [entries[key] for key in group if entries[key].provider]
        results = (
            access.compare(data, external_candidates, now=context.now)
            if external_candidates and isinstance(access, ReadContext)
            else access.compare(data)
        )
        items.extend(results.items)
    if shortest:
        if all(getattr(facts, field) is not None for field in SEARCH_FIELDS):
            eligible = listings.filter_listings(
                [item.listing for item in items],
                listings.ListingFilters.model_validate(
                    facts.model_dump(include=set(SEARCH_FIELDS))
                ),
            ).matches
            eligible_ids = {
                record.id for record in _apply_dealbreakers(eligible, context)
            }
            items = [item for item in items if item.listing.id in eligible_ids]
        items.sort(
            key=lambda item: (
                item.commute.duration_seconds
                if item.commute.duration_seconds is not None
                else inf
            )
        )
    trace.arguments = {
        "listing_ids": ids,
        "destination": destination.model_dump(mode="json") if destination else None,
    }
    trace.result = comparison.ComparisonResult(
        destination=destination, items=items
    ).model_dump(mode="json") | {
        "ids": [item.listing.id for item in items],
    }
    if shortest:
        trace.result["effective_criteria"] = context.effective_search_criteria()
    lines = [CHANGED_CITY_NOTICE] if changed_city else []
    if not items:
        lines.append("房源条件已变化，请按当前找房条件重新查询后再比较。")
    elif shortest and items[0].commute.duration_seconds is not None:
        lines.append(f"按已取得的通勤测算，{items[0].listing.title}耗时最短。")
    for item in items:
        commute = item.commute
        if commute.duration_seconds is not None:
            duration = (commute.duration_seconds + 59) // 60
            travel = f"{'演示估算' if commute.source == 'demo' else '高德预计'} {duration} 分钟"
        else:
            travel = _missing_commute_reason(commute.status)
        basis = "（按报价上限估算）" if item.listing.uses_source_range else ""
        fees = _unknown_cost_note(item.costs)
        lines.append(
            f"{item.listing.title}：每月已知 {item.costs.monthly_known_total_cny} 元，首月已知 {item.costs.first_month_known_outlay_cny} 元{basis}。通勤：{travel}。"
            + (f"{fees}。" if fees else "")
        )
    return "\n".join(lines)


def _list_viewings(_args: Args, call: ToolCall) -> str:
    schedule = call.access.schedule()
    schedule.appointments = [
        appointment
        for appointment in schedule.appointments
        if appointment.status == "confirmed"
    ]
    call.trace.result = schedule.model_dump(mode="json")
    return (
        f"已确认看房预约 {len(schedule.appointments)} 场，"
        f"待确认看房草稿 {len(schedule.drafts)} 份，"
        f"候选房源 {len(schedule.candidates)} 套。"
    )


VIEWING_LABELS = {"create": "新建", "reschedule": "改期", "cancel": "取消"}


def _viewing_listing(
    ref: str, context: Context, access: WriteAccess
) -> tuple[listings.Listing | None, Candidate | None]:
    try:
        target = resolve_candidate(ref, context)
    except AgentError:
        ids = [
            key for key, title in context.saved_listing_titles.items() if title == ref
        ]
        if len(ids) > 1:
            raise AgentError(
                "listing_reference_ambiguous", "有多个同名候选房源，请指定房源编号。"
            ) from None
        records = access.get_listings([ref, *ids])
        if records:
            return records[0], None
        raise
    ids = list(
        dict.fromkeys((target.id, target.workspace_listing_id(context.workspace_id)))
    )
    existing = {item.id: item for item in access.get_listings(ids)}
    return next((existing[item] for item in ids if item in existing), None), target


def _prepare_viewing(args: ManageViewing, call: ToolCall) -> ApprovalRequest:
    context = call.context
    access = require_write_access(call.access)
    call.trace.arguments = args.model_dump(mode="json", exclude_none=True)
    request: ViewingRequest
    record = None
    if args.operation == "create":
        assert args.listing_ref is not None and args.slot is not None
        record, target = _viewing_listing(args.listing_ref, context, access)
        if (
            record is None
            and target is not None
            and target.provider
            and target.reference
        ):
            if declined_action(call.text, SAVE_WORDS):
                raise AgentError("save_not_requested", "已按你的要求暂缓保存平台房源。")
            save = _prepare_save_external(
                SaveExternalCandidate(listing_ref=args.listing_ref), call
            )
            return replace(save, approval_tool="save_external_candidate")
        assert record is not None or target is not None
        request = viewings.CreateDraft(
            operation="create",
            listing_id=record.id if record else cast(Candidate, target).id,
            slot=args.slot,
        )
    else:
        appointment_id = args.appointment_id
        if appointment_id is None:
            appointment_id = (
                _appointment_for_listing(
                    args.listing_ref,
                    context,
                    access.schedule(),
                    VIEWING_LABELS[args.operation],
                )
                if args.listing_ref is not None
                else access.latest_viewing_appointment_id()
            )
        if appointment_id is None:
            raise AgentError("appointment_required", "当前工作区没有已确认的看房预约。")
        if args.operation == "cancel":
            request = viewings.CancelDraft(
                operation="cancel", appointment_id=appointment_id
            )
        else:
            assert args.slot is not None
            request = viewings.RescheduleDraft(
                operation="reschedule", appointment_id=appointment_id, slot=args.slot
            )

    change, original = access.prepare_viewing(request)
    if record is None:
        [record] = access.get_listings([change.listing_id])
    snapshot_note = None
    if record.external_source and record.external_source.snapshot_fallback:
        current = next(
            (
                item.availability
                for item in access.schedule().candidates
                if item.id == record.id
            ),
            None,
        )
        if current is None:
            snapshot_note = listings.snapshot_fallback_note(record.snapshot_date)
            call.trace.result["listings"] = [record.model_dump(mode="json")]
            call.trace.result["snapshot_fallback_ids"] = [record.id]
    label = VIEWING_LABELS[change.operation]
    preview: dict = {"操作类型": label, "房源": record.title}
    if original is not None:
        preview["原时段"] = display_slot(original.slot)
    if change.slot is not None:
        preview["新时段"] = display_slot(change.slot)
        preview["路程缓冲"] = f"{change.slot.travel_buffer_minutes} 分钟"
    elif original is not None:
        preview["路程缓冲"] = f"{original.slot.travel_buffer_minutes} 分钟"
    preview["时间影响"] = {
        "create": "在本地日程新增该时段",
        "reschedule": "在本地日程释放原时段并改用新时段",
        "cancel": "在本地日程取消原时段",
    }[change.operation] + "。不会联系房东或中介。"
    if snapshot_note:
        preview["在租状态"] = snapshot_note
    slot_label = preview.get("新时段") or preview["原时段"]
    return ApprovalRequest(
        f"{label}看房预约",
        f"{label}《{record.title}》的看房预约（{slot_label}）",
        change.model_dump(mode="json"),
        preview,
    )


def _write_viewing(
    arguments: dict, facts: Facts, access: WriteAccess
) -> tuple[str, dict]:
    change = viewings.ViewingChange.model_validate(arguments)
    applied = access.execute_viewing(change, facts.max_monthly_rent_cny)
    facts.appointment_id = applied.result_appointment_id
    label = VIEWING_LABELS[change.operation]
    [record] = access.get_listings([applied.listing_id])
    return f"已{label}《{record.title}》的看房预约，{display_slot(applied.slot)}。", {
        "operation": applied.operation,
        "listing_title": record.title,
        "listing_id": applied.listing_id,
        "appointment_id": applied.result_appointment_id,
        "slot": applied.slot.model_dump(mode="json"),
    }


def _appointment_for_listing(
    ref: str, context: Context, schedule: viewings.Schedule, action: str
) -> str:
    listing_ids = {item.id for item in schedule.candidates}
    listing_id = ref
    if listing_id not in listing_ids:
        matches = [item.id for item in schedule.candidates if item.title == ref]
        if len(matches) > 1:
            raise AgentError(
                "listing_reference_ambiguous",
                f"有多个同名候选房源，请明确要{action}的看房预约。",
            )
        if matches:
            listing_id = matches[0]
        else:
            try:
                entry = resolve_candidate(ref, context)
            except AgentError as error:
                raise AgentError(
                    "listing_reference_unresolved",
                    "找不到对应的候选房源，请核对房源名称或看房场次。",
                ) from error
            listing_id = entry.id
            if listing_id not in listing_ids:
                listing_id = entry.workspace_listing_id(context.workspace_id)
    appointments = [
        item
        for item in schedule.appointments
        if item.listing_id == listing_id and item.status == "confirmed"
    ]
    if not appointments:
        raise AgentError("appointment_not_found", "该候选房源没有已确认的看房预约。")
    if len(appointments) > 1:
        slots = "；".join(display_slot(item.slot) for item in appointments)
        raise AgentError(
            "appointment_ambiguous",
            f"该候选房源有多场已确认的看房预约，请指定要{action}的场次：{slots}。",
        )
    return appointments[0].id


def _knowledge(args: Knowledge, call: ToolCall) -> str:
    from app.integrations import knowledge

    context, trace = call.context, call.trace
    access = (
        call.access
        if isinstance(call.access, ReadContext)
        else ReadContext(context.workspace_id)
    )
    day = context.now.astimezone(BEIJING).date()
    region = args.region or context.facts.city
    telemetry = {}
    hits = access.retrieve_knowledge(
        args.question,
        region,
        day,
        telemetry=telemetry,
    )
    trace.result = {"retrieved_ids": [item.id for item in hits], **telemetry}
    answer = knowledge.generate(args.question, region, day, hits, call.model)
    trace.result |= {
        "citations": [
            item.model_dump(mode="json", exclude={"topics", "text"})
            for item in hits
            if item.id in answer.citations
        ],
        "insufficient": answer.insufficient,
    }
    return answer.answer


def _approval_handler(args: BaseModel, call: ToolCall) -> str:
    from app.agent.approvals import apply_approval

    return apply_approval(cast(ApprovalTool, call.name), args, call)


def _source_status_preview(result: dict) -> dict:
    return {
        "source_statuses": [
            _pick(source, ("label", "status", "count", "stale", "message"))
            for source in result["source_statuses"]
        ]
    }


def _comparison_preview(result: dict) -> dict:
    return {
        "items": [
            {
                "id": item["listing"]["id"],
                "costs": item["costs"],
                "commute": {
                    key: item["commute"].get(key)
                    for key in ("status", "source", "duration_seconds")
                },
            }
            for item in result["items"]
        ]
    }


def _pick(result: dict, keys: tuple[str, ...]) -> dict:
    return {key: result[key] for key in keys if key in result}


@dataclass(frozen=True, slots=True)
class ObservationProjector:
    # The persisted trace can merge results from several tools. Keep the same
    # ordered projection fields when compressing those historical traces.
    preview_keys: tuple[str, ...] = (
        "code",
        "ids",
        "pending_ids",
        "draft_id",
        "appointment_id",
        "listing_id",
        "listing_ids",
        "snapshot_fallback_ids",
        "slot",
        "citations",
    )
    observation_keys: tuple[str, ...] = (
        "code",
        "ids",
        "pending_ids",
        "missing_fields",
        "missing",
        "risk_notes",
        "citations",
        "destination",
        "listing_ids",
        "snapshot_fallback_ids",
        "saved_count",
    )
    details: tuple[tuple[str, Callable[[dict], dict]], ...] = ()

    def preview(self, result: dict) -> dict:
        return _pick(result, self.preview_keys)

    def observation(self, result: dict) -> dict:
        compact = _pick(result, self.observation_keys)
        for key, project in self.details:
            if key in result:
                compact.update(project(result))
        return compact


_SOURCE_STATUS_DETAIL = ("source_statuses", _source_status_preview)
_COMPARISON_DETAIL = ("items", _comparison_preview)
_SCHEDULE_FIELDS = ("appointments", "drafts", "candidates")
DEFAULT_PROJECTOR = ObservationProjector(
    details=(_SOURCE_STATUS_DETAIL, _COMPARISON_DETAIL)
)


@dataclass(frozen=True, slots=True)
class ToolSpec[ArgsT: BaseModel]:
    name: str
    label: str
    category: ToolCategory
    description: str
    arguments: type[ArgsT]
    handler: Callable[[ArgsT, ToolCall], str]
    read_only: bool = False
    chainable: bool = False
    approval: ApprovalSpec[ArgsT] | None = None
    observation_projector: ObservationProjector = DEFAULT_PROJECTOR

    def dispatch(self, args: ArgsT, call: ToolCall) -> str:
        if not self.read_only:
            require_write_access(call.access)
        return self.handler(args, call)


TOOL_REGISTRY: dict[str, ToolSpec] = {
    spec.name: spec
    for spec in (
        ToolSpec(
            "search_listings",
            "筛选候选房源或查平台",
            "search",
            "按城市和月租上限找房。scope=workspace 筛选工作区候选房源，必须有计划租期。"
            "scope=platform 实时查平台房源，未提供计划租期时暂按 6 个月。"
            "仅查平台时可指定来源、关键词、通勤目的地、补充的行政区或全城找房。"
            "如果本次找房要求需要放宽工作区硬性雷区，dealbreaker_exceptions 传相应记忆 ID，等待用户明确确认。",
            Search,
            _search,
            read_only=True,
            chainable=True,
            observation_projector=ObservationProjector(
                details=(_SOURCE_STATUS_DETAIL,)
            ),
        ),
        ToolSpec(
            "save_external_candidate",
            "保存平台房源",
            "search",
            "为保存平台房源到工作区创建待审批操作。单套用 listing_ref，多套用 listing_refs（2 至 6 套）；用序号、ID、平台编号或名称。",
            SaveExternalCandidate,
            _approval_handler,
            approval=ApprovalSpec(
                SAVE_WORDS,
                "save_not_requested",
                _prepare_save_external,
                _write_save_external,
                explicit_command=requested_save,
                sync_context=_sync_saved_listings,
            ),
        ),
        ToolSpec(
            "import_listing",
            "导入候选房源",
            "search",
            "用户要求补录文本或图片房源且已有标题、城市、月租时，创建待审批操作。"
            "押金、中介费、管理费、最短租期、地址等可选字段未知时省略。",
            Import,
            _approval_handler,
            approval=ApprovalSpec(
                SAVE_WORDS,
                "import_not_requested",
                _prepare_import_listing,
                _write_import_listing,
                approval_required=True,
                sync_context=_sync_saved_listings,
            ),
        ),
        ToolSpec(
            "compare_listings",
            "比较费用与通勤",
            "comparison",
            "并排比较房源与可选通勤。用此前结果中的房源 ID、名称或‘第一套’。用户要求通勤但缺目的地时先询问。",
            Compare,
            _compare,
            read_only=True,
            chainable=True,
            observation_projector=ObservationProjector(details=(_COMPARISON_DETAIL,)),
        ),
        ToolSpec(
            "list_viewings",
            "查看工作区看房安排",
            "viewing",
            "读取当前工作区全部已确认看房预约、待确认看房草稿及候选房源的在租状态。没有来源记录时在租状态未知。",
            Args,
            _list_viewings,
            read_only=True,
            chainable=True,
            observation_projector=ObservationProjector(
                observation_keys=_SCHEDULE_FIELDS
            ),
        ),
        ToolSpec(
            "manage_viewing",
            "管理看房预约",
            "viewing",
            "为新建、改期或取消看房预约创建待审批操作。create 须指定房源引用和时段，"
            "reschedule 须指定新时段，cancel 省略时段。改期或取消时先按预约编号，再按房源引用，"
            "均省略则使用最近确认的预约。时段使用带 +08:00 的 ISO 起止时间。未保存的平台房源先发起保存审批。",
            ManageViewing,
            _approval_handler,
            approval=ApprovalSpec(
                VIEWING_WORDS,
                "viewing_not_requested",
                _prepare_viewing,
                _write_viewing,
                approval_required=True,
            ),
        ),
        ToolSpec(
            "rental_knowledge",
            "检索租房法规与资料",
            "knowledge",
            "检索工作区上传的合同、条款与笔记、租房法规或常识。保留完整问题；明确地区时填写地区。",
            Knowledge,
            _knowledge,
            read_only=True,
            chainable=True,
        ),
        ToolSpec(
            "update_workspace_preferences",
            "更新找房偏好",
            "workspace",
            "审批长期找房条件变更。仅填写要更新的城市、预算、租期、通勤目的地或找房偏好。",
            UpdatePreferences,
            _approval_handler,
            approval=ApprovalSpec(
                (*PREFERENCE_WORDS, *CONDITION_UPDATE_WORDS),
                "preferences_update_not_requested",
                _prepare_update_preferences,
                _write_update_preferences,
                sync_context=_sync_preferences,
                approval_required=True,
            ),
        ),
        ToolSpec(
            "record_workspace_memory",
            "记录决策记忆",
            "workspace",
            "为记录用户表达的长期雷区、偏好、决定或个人情况创建待审批操作。不要重复已有记忆。",
            WorkspaceMemoryCreate,
            _approval_handler,
            approval=ApprovalSpec(
                (*MEMORY_WORDS, "记住", "记录决策记忆"),
                "memory_not_requested",
                _prepare_memory,
                _write_memory,
                explicit_command=memory_command,
                approval_required=True,
            ),
        ),
    )
}

READ_ONLY_TOOLS = frozenset(
    spec.name for spec in TOOL_REGISTRY.values() if spec.read_only
)


def projector_for(name: str) -> ObservationProjector:
    spec = TOOL_REGISTRY.get(name)
    return spec.observation_projector if spec else DEFAULT_PROJECTOR
