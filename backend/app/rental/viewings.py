from collections.abc import Generator, Sequence
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal, Self
from uuid import uuid4

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from app.db import TransactionCursor, connect
from app.rental import listings
from app.rental.workspaces import DEFAULT_WORKSPACE

RecordId = Annotated[str, StringConstraints(min_length=1, max_length=32)]
Operation = Literal["create", "reschedule", "cancel"]
DraftStatus = Literal["pending", "applied", "discarded"]


class ViewingSlot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    starts_at: AwareDatetime
    ends_at: AwareDatetime
    travel_buffer_minutes: int = Field(default=30, strict=True, ge=1, le=1440)

    @field_validator("starts_at", "ends_at")
    @classmethod
    def normalize_utc(cls, value: datetime) -> datetime:
        try:
            utc = value.astimezone(UTC)
        except OverflowError:
            raise ValueError("时间超出支持范围") from None
        if utc.year < 1000:
            raise ValueError("时间超出支持范围")
        return utc

    @model_validator(mode="after")
    def check_interval(self) -> Self:
        if self.ends_at <= self.starts_at:
            raise ValueError("结束时间必须晚于开始时间")
        return self


class Appointment(BaseModel):
    id: str
    listing_id: str
    slot: ViewingSlot
    status: Literal["confirmed", "cancelled"]
    revision: int


class Draft(BaseModel):
    id: str
    operation: Operation
    listing_id: str
    appointment_id: str | None
    appointment_revision: int | None
    slot: ViewingSlot
    status: DraftStatus
    result_appointment_id: str | None


class CreateDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operation: Literal["create"]
    listing_id: RecordId
    slot: ViewingSlot


class RescheduleDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operation: Literal["reschedule"]
    appointment_id: RecordId
    slot: ViewingSlot


class CancelDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operation: Literal["cancel"]
    appointment_id: RecordId


DraftRequest = Annotated[
    CreateDraft | RescheduleDraft | CancelDraft, Field(discriminator="operation")
]


class ViewingChange(BaseModel):
    operation: Operation
    listing_id: RecordId
    appointment_id: RecordId | None
    appointment_revision: int | None
    slot: ViewingSlot | None

    @model_validator(mode="after")
    def check_operation(self) -> Self:
        needs_appointment = self.operation != "create"
        if (self.appointment_id is not None) != needs_appointment or (
            self.appointment_revision is not None
        ) != needs_appointment:
            raise ValueError("仅改期和取消需要原预约编号及修订版本")
        if (self.slot is not None) != (self.operation != "cancel"):
            raise ValueError("仅新建和改期需要新的看房时段")
        return self


class ListingAvailabilityInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["available", "off_market"]
    source_note: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)
    ]


class ListingAvailability(ListingAvailabilityInput):
    reported_at: datetime


class ViewingCandidate(BaseModel):
    id: str
    title: str
    city: str
    availability: ListingAvailability | None


class Schedule(BaseModel):
    candidates: list[ViewingCandidate]
    appointments: list[Appointment]
    drafts: list[Draft]


class ViewingError(Exception):
    def __init__(
        self, code: str, message: str, *, status: int = 409, **details: str | int
    ):
        super().__init__(message)
        self.status = status
        self.detail = {"code": code, "message": message, **details}


def check_slot(
    listing_id: str, slot: ViewingSlot, confirmed: Sequence[Appointment]
) -> None:
    for other in confirmed:
        if slot.starts_at < other.slot.ends_at and other.slot.starts_at < slot.ends_at:
            raise ViewingError(
                "viewing_overlap",
                "所选时段与已确认看房时间重叠。",
                conflicting_appointment_id=other.id,
            )

    closest = None
    for other in confirmed:
        if other.listing_id == listing_id:
            continue
        gap = max(
            slot.starts_at - other.slot.ends_at, other.slot.starts_at - slot.ends_at
        )
        required = max(slot.travel_buffer_minutes, other.slot.travel_buffer_minutes)
        if gap < timedelta(minutes=required) and (closest is None or gap < closest[0]):
            closest = (gap, other, required)
    if closest is not None:
        gap, other, required = closest
        minutes = gap // timedelta(minutes=1)
        raise ViewingError(
            "insufficient_travel_buffer",
            f"与另一套房的看房仅相隔 {minutes} 分钟，至少需要 {required} 分钟路程缓冲。",
            conflicting_appointment_id=other.id,
            available_minutes=minutes,
            required_minutes=required,
        )


APPOINTMENTS_SQL = (
    "SELECT a.* FROM viewing_appointments a JOIN listings l ON l.id = a.listing_id"
)
DRAFTS_SQL = "SELECT d.* FROM viewing_drafts d JOIN listings l ON l.id = d.listing_id"


def read_slot(row: dict) -> ViewingSlot:
    return ViewingSlot(
        starts_at=row["starts_at"].replace(tzinfo=UTC),
        ends_at=row["ends_at"].replace(tzinfo=UTC),
        travel_buffer_minutes=row["travel_buffer_minutes"],
    )


def read_appointment(row: dict) -> Appointment:
    return Appointment(
        id=row["id"],
        listing_id=row["listing_id"],
        slot=read_slot(row),
        status=row["status"],
        revision=row["revision"],
    )


def read_draft(row: dict) -> Draft:
    return Draft(
        id=row["id"],
        operation=row["operation"],
        listing_id=row["listing_id"],
        appointment_id=row["appointment_id"],
        appointment_revision=row["appointment_revision"],
        slot=read_slot(row),
        status=row["status"],
        result_appointment_id=row["result_appointment_id"],
    )


def read_availability(row: dict) -> ListingAvailability:
    return ListingAvailability(
        status=row["availability_status"],
        source_note=row["source_note"],
        reported_at=row["reported_at"].replace(tzinfo=UTC),
    )


def get_schedule(*, workspace_id: str = DEFAULT_WORKSPACE) -> Schedule:
    with connect() as connection, connection.cursor() as cursor:
        return read_schedule(cursor, workspace_id=workspace_id)


def read_schedule(cursor: TransactionCursor, *, workspace_id: str) -> Schedule:
    cursor.execute(
        """
        SELECT l.id, l.title, l.city, a.availability_status, a.source_note, a.reported_at
        FROM listings l LEFT JOIN viewing_listing_availability a ON a.listing_id = l.id
        WHERE l.workspace_id = %s
        ORDER BY l.city, l.title, l.id
        """,
        (workspace_id,),
    )
    candidates = [
        ViewingCandidate(
            id=row["id"],
            title=row["title"],
            city=row["city"],
            availability=read_availability(row) if row["availability_status"] else None,
        )
        for row in cursor.fetchall()
    ]
    cursor.execute(
        APPOINTMENTS_SQL + " WHERE l.workspace_id = %s ORDER BY a.starts_at, a.id",
        (workspace_id,),
    )
    appointments = [read_appointment(row) for row in cursor.fetchall()]
    cursor.execute(
        DRAFTS_SQL
        + " WHERE l.workspace_id = %s AND d.status = 'pending' ORDER BY d.created_at, d.id",
        (workspace_id,),
    )
    drafts = [read_draft(row) for row in cursor.fetchall()]
    return Schedule(candidates=candidates, appointments=appointments, drafts=drafts)


@contextmanager
def schedule_write() -> Generator[TransactionCursor]:
    with connect() as connection, connection.cursor() as cursor:
        lock_schedule(cursor)
        yield cursor
        connection.commit()


def lock_schedule(cursor: TransactionCursor) -> None:
    # Each validation and write sees the preceding transaction for this calendar.
    cursor.execute("SELECT id FROM viewing_schedule_guard WHERE id = 1 FOR UPDATE")
    if cursor.fetchone() is None:
        raise ViewingError(
            "schedule_unavailable", "请先初始化看房日程数据库。", status=503
        )


def lookup_listing(
    cursor: TransactionCursor,
    listing_id: str,
    *,
    workspace_id: str | None = None,
    lock: bool = False,
) -> dict:
    cursor.execute(
        """
        SELECT l.id, l.workspace_id, a.availability_status FROM listings l
        LEFT JOIN viewing_listing_availability a ON a.listing_id = l.id
        WHERE l.id = %s
    """
        + (" FOR UPDATE" if lock else ""),
        (listing_id,),
    )
    row = cursor.fetchone()
    if row is None or (
        workspace_id is not None and row["workspace_id"] != workspace_id
    ):
        raise ViewingError("listing_not_found", "找不到该房源。", status=404)
    return row


def lookup_appointment(
    cursor: TransactionCursor,
    appointment_id: str,
    *,
    workspace_id: str | None = None,
    lock: bool = False,
) -> Appointment:
    scope = " AND l.workspace_id = %s" if workspace_id is not None else ""
    params = (
        (appointment_id, workspace_id)
        if workspace_id is not None
        else (appointment_id,)
    )
    cursor.execute(
        APPOINTMENTS_SQL + " WHERE a.id = %s" + scope + (" FOR UPDATE" if lock else ""),
        params,
    )
    row = cursor.fetchone()
    if row is None:
        raise ViewingError("appointment_not_found", "找不到该看房预约。", status=404)
    return read_appointment(row)


def latest_confirmed_appointment_id(
    cursor: TransactionCursor, *, workspace_id: str
) -> str | None:
    cursor.execute(
        """
        SELECT a.id, MAX(d.applied_at) AS last_confirmation
        FROM viewing_appointments a JOIN listings l ON l.id = a.listing_id
        LEFT JOIN viewing_drafts d ON d.result_appointment_id = a.id AND d.status = 'applied'
        WHERE l.workspace_id = %s AND a.status = 'confirmed'
        GROUP BY a.id
        ORDER BY last_confirmation DESC LIMIT 2
        """,
        (workspace_id,),
    )
    rows = cursor.fetchall()
    # Pre-migration confirmations have no timestamp. Creation and viewing times
    # cannot establish confirmation order.
    if len(rows) == 2 and rows[0]["last_confirmation"] == rows[1]["last_confirmation"]:
        raise ViewingError(
            "appointment_confirmation_order_unknown",
            "无法确定最近一次确认的是哪场看房预约，请指定要操作的场次。",
        )
    return rows[0]["id"] if rows else None


def lookup_draft(
    cursor: TransactionCursor, draft_id: str, *, workspace_id: str | None = None
) -> Draft:
    scope = " AND l.workspace_id = %s" if workspace_id is not None else ""
    params = (draft_id, workspace_id) if workspace_id is not None else (draft_id,)
    cursor.execute(DRAFTS_SQL + " WHERE d.id = %s" + scope, params)
    row = cursor.fetchone()
    if row is None:
        raise ViewingError("viewing_draft_not_found", "找不到该看房草稿。", status=404)
    return read_draft(row)


def require_available_listing(
    cursor: TransactionCursor,
    listing_id: str,
    *,
    workspace_id: str | None = None,
    lock: bool = False,
) -> dict:
    listing = lookup_listing(cursor, listing_id, workspace_id=workspace_id, lock=lock)
    check_availability(listing["availability_status"])
    return listing


def check_availability(status: str | None) -> None:
    if status == "off_market":
        raise ViewingError("listing_off_market", "该房源已标记下架，无法执行看房变更。")


def require_available_slot(
    cursor: TransactionCursor,
    listing_id: str,
    slot: ViewingSlot,
    exclude: str | None,
    *,
    workspace_id: str | None = None,
    lock: bool = False,
) -> str:
    listing = require_available_listing(
        cursor, listing_id, workspace_id=workspace_id, lock=lock
    )
    cursor.execute(
        APPOINTMENTS_SQL
        + " WHERE l.workspace_id = %s AND a.status = 'confirmed' ORDER BY a.starts_at, a.id"
        + (" FOR UPDATE" if lock else ""),
        (listing["workspace_id"],),
    )
    confirmed = [
        read_appointment(row) for row in cursor.fetchall() if row["id"] != exclude
    ]
    check_slot(listing["id"], slot, confirmed)
    return listing["id"]


def slot_values(slot: ViewingSlot) -> tuple[datetime, datetime, int]:
    return (
        slot.starts_at.replace(tzinfo=None),
        slot.ends_at.replace(tzinfo=None),
        slot.travel_buffer_minutes,
    )


def prepare_change(
    cursor: TransactionCursor, request: DraftRequest, *, workspace_id: str | None
) -> tuple[ViewingChange, Appointment | None]:
    original = None
    if isinstance(request, CreateDraft):
        listing_id = request.listing_id
    else:
        original = lookup_appointment(
            cursor, request.appointment_id, workspace_id=workspace_id
        )
        if original.status != "confirmed":
            raise ViewingError("appointment_not_confirmed", "该预约已取消。")
        listing_id = original.listing_id

    slot = None if isinstance(request, CancelDraft) else request.slot
    appointment_id = original.id if original else None
    if slot is not None:
        listing_id = require_available_slot(
            cursor, listing_id, slot, appointment_id, workspace_id=workspace_id
        )
    return ViewingChange(
        operation=request.operation,
        listing_id=listing_id,
        appointment_id=appointment_id,
        appointment_revision=original.revision if original else None,
        slot=slot,
    ), original


def prepare_approval_change(
    cursor: TransactionCursor,
    request: DraftRequest,
    *,
    workspace_id: str,
    max_monthly_rent_cny: int | None,
) -> tuple[ViewingChange, Appointment | None]:
    change, original = prepare_change(cursor, request, workspace_id=workspace_id)
    if max_monthly_rent_cny is not None:
        [record] = listings.read_listings(
            cursor, [change.listing_id], workspace_id=workspace_id
        )
        require_viewing_budget(record.monthly_rent_cny, max_monthly_rent_cny)
    return change, original


def require_viewing_budget(monthly_rent: int, max_monthly_rent_cny: int) -> None:
    if monthly_rent > max_monthly_rent_cny:
        raise ViewingError(
            "pending_exceeds_budget",
            "该房源已超过当前月租预算，请核对预算后再处理看房预约。",
        )


def execute_change(
    cursor: TransactionCursor,
    change: ViewingChange,
    *,
    workspace_id: str,
    max_monthly_rent_cny: int | None,
) -> Draft:
    lock_schedule(cursor)
    original = None
    if change.appointment_id is not None:
        try:
            original = lookup_appointment(
                cursor, change.appointment_id, workspace_id=workspace_id, lock=True
            )
        except ViewingError as error:
            raise ViewingError(
                "stale_viewing_draft", "原预约已不存在，请重新核对日程。"
            ) from error
        if original.status != "confirmed":
            raise ViewingError("appointment_not_confirmed", "该预约已取消。")
        if (
            original.revision != change.appointment_revision
            or original.listing_id != change.listing_id
        ):
            raise ViewingError(
                "stale_viewing_draft", "原预约已变动，请按当前日程重新提交待审批操作。"
            )

    slot = change.slot
    try:
        if slot is None:
            assert original is not None
            lookup_listing(
                cursor, change.listing_id, workspace_id=workspace_id, lock=True
            )
            slot = original.slot
        else:
            require_available_slot(
                cursor,
                change.listing_id,
                slot,
                change.appointment_id,
                workspace_id=workspace_id,
                lock=True,
            )
    except ViewingError as error:
        if error.status == 404:
            raise ViewingError("listing_not_found", "该房源已移出工作区。") from error
        raise
    if max_monthly_rent_cny is not None:
        [record] = listings.read_listings(
            cursor, [change.listing_id], workspace_id=workspace_id, lock=True
        )
        require_viewing_budget(record.monthly_rent_cny, max_monthly_rent_cny)

    audit_id = uuid4().hex
    result_id = change.appointment_id or audit_id
    apply_appointment(cursor, change.operation, change.listing_id, slot, result_id)
    cursor.execute(
        """
        INSERT INTO viewing_drafts
            (id, operation, listing_id, appointment_id, appointment_revision,
             starts_at, ends_at, travel_buffer_minutes, status, result_appointment_id, applied_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'applied', %s, UTC_TIMESTAMP(6))
        """,
        (
            audit_id,
            change.operation,
            change.listing_id,
            change.appointment_id,
            change.appointment_revision,
            *slot_values(slot),
            result_id,
        ),
    )
    return lookup_draft(cursor, audit_id, workspace_id=workspace_id)


def require_no_pending_overlap(
    cursor: TransactionCursor, listing_id: str, slot: ViewingSlot
) -> None:
    starts_at, ends_at, _ = slot_values(slot)
    cursor.execute(
        """
        SELECT d.id FROM viewing_drafts d JOIN listings l ON l.id = d.listing_id
        WHERE l.workspace_id = (SELECT workspace_id FROM listings WHERE id = %s)
            AND d.operation = 'create' AND d.status = 'pending'
            AND d.starts_at < %s AND d.ends_at > %s
        ORDER BY d.starts_at, d.id LIMIT 1
        """,
        (listing_id, ends_at, starts_at),
    )
    if conflict := cursor.fetchone():
        raise ViewingError(
            "viewing_overlap",
            "所选时段与待确认的看房草稿重叠。",
            conflicting_draft_id=conflict["id"],
        )


def create_draft(
    request: DraftRequest,
    transaction: TransactionCursor | None = None,
    *,
    workspace_id: str | None = None,
) -> Draft:
    scope = {} if workspace_id is None else {"workspace_id": workspace_id}
    with (
        schedule_write() if transaction is None else nullcontext(transaction)
    ) as cursor:
        change, original = prepare_change(cursor, request, workspace_id=workspace_id)
        slot = (
            change.slot
            if change.slot is not None
            else original.slot
            if original
            else None
        )
        assert slot is not None
        if isinstance(request, CreateDraft):
            require_no_pending_overlap(cursor, change.listing_id, slot)
        draft_id = uuid4().hex
        cursor.execute(
            """
            INSERT INTO viewing_drafts
                (id, operation, listing_id, appointment_id, appointment_revision,
                 starts_at, ends_at, travel_buffer_minutes)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """,
            (
                draft_id,
                change.operation,
                change.listing_id,
                change.appointment_id,
                change.appointment_revision,
                *slot_values(slot),
            ),
        )
        return lookup_draft(cursor, draft_id, **scope)


def require_draft_operation(operation: Operation, expected: Operation | None) -> None:
    if expected is not None and operation != expected:
        action = {"create": "新约", "reschedule": "改期", "cancel": "取消"}[expected]
        raise ViewingError(
            "viewing_confirmation_mismatch",
            f"没有可确认的{action}草稿。请核对草稿类型后再确认。",
        )


def apply_appointment(
    cursor: TransactionCursor,
    operation: Operation,
    listing_id: str,
    slot: ViewingSlot,
    result_id: str,
) -> None:
    if operation == "create":
        cursor.execute(
            """
            INSERT INTO viewing_appointments (id, listing_id, starts_at, ends_at, travel_buffer_minutes)
            VALUES (%s, %s, %s, %s, %s)
        """,
            (result_id, listing_id, *slot_values(slot)),
        )
    elif operation == "reschedule":
        cursor.execute(
            """
            UPDATE viewing_appointments SET status = 'confirmed', starts_at = %s, ends_at = %s,
                travel_buffer_minutes = %s, revision = revision + 1 WHERE id = %s
        """,
            (*slot_values(slot), result_id),
        )
    else:
        cursor.execute(
            "UPDATE viewing_appointments SET status = 'cancelled', revision = revision + 1 WHERE id = %s",
            (result_id,),
        )


def confirm_draft(
    draft_id: str,
    transaction: TransactionCursor | None = None,
    *,
    expected_operation: Operation | None = None,
    workspace_id: str | None = None,
) -> Draft:
    scope = {} if workspace_id is None else {"workspace_id": workspace_id}
    with (
        schedule_write() if transaction is None else nullcontext(transaction)
    ) as cursor:
        draft = lookup_draft(cursor, draft_id, **scope)
        require_draft_operation(draft.operation, expected_operation)
        if draft.status == "applied":
            return draft
        if draft.status != "pending":
            raise ViewingError("viewing_draft_closed", "该草稿已作废。")

        if draft.appointment_id is not None:
            original = lookup_appointment(
                cursor, draft.appointment_id, workspace_id=workspace_id
            )
            if (
                original.status != "confirmed"
                or original.revision != draft.appointment_revision
            ):
                raise ViewingError(
                    "stale_viewing_draft", "原预约已变动，请按当前日程重新生成草稿。"
                )

        result_id = draft.appointment_id or draft.id
        if draft.operation != "cancel":
            require_available_slot(
                cursor,
                draft.listing_id,
                draft.slot,
                draft.appointment_id,
                workspace_id=workspace_id,
            )
        apply_appointment(
            cursor, draft.operation, draft.listing_id, draft.slot, result_id
        )

        cursor.execute(
            """
            UPDATE viewing_drafts SET status = 'applied', result_appointment_id = %s,
                applied_at = UTC_TIMESTAMP(6) WHERE id = %s
            """,
            (result_id, draft_id),
        )
        return lookup_draft(cursor, draft_id, **scope)


def discard_draft(
    draft_id: str,
    transaction: TransactionCursor | None = None,
    *,
    workspace_id: str | None = None,
) -> Draft:
    scope = {} if workspace_id is None else {"workspace_id": workspace_id}
    with (
        schedule_write() if transaction is None else nullcontext(transaction)
    ) as cursor:
        draft = lookup_draft(cursor, draft_id, **scope)
        if draft.status == "applied":
            raise ViewingError(
                "viewing_draft_closed", "该草稿已生效，可以另建改期或取消草稿。"
            )
        if draft.status == "pending":
            cursor.execute(
                "UPDATE viewing_drafts SET status = 'discarded' WHERE id = %s",
                (draft_id,),
            )
        return lookup_draft(cursor, draft_id, **scope)


def record_availability(
    listing_id: str,
    data: ListingAvailabilityInput,
    *,
    workspace_id: str | None = None,
) -> ListingAvailability:
    with schedule_write() as cursor:
        lookup_listing(cursor, listing_id, workspace_id=workspace_id)
        cursor.execute(
            """
            INSERT INTO viewing_listing_availability (listing_id, availability_status, source_note, reported_at)
            VALUES (%s, %s, %s, UTC_TIMESTAMP(6)) AS incoming
            ON DUPLICATE KEY UPDATE availability_status = incoming.availability_status,
                source_note = incoming.source_note, reported_at = incoming.reported_at
        """,
            (listing_id, data.status, data.source_note),
        )
        cursor.execute(
            "SELECT availability_status, source_note, reported_at FROM viewing_listing_availability WHERE listing_id = %s",
            (listing_id,),
        )
        return read_availability(cursor.fetchone())


def check_restorations(
    schedule: Schedule, targets: dict[str, Appointment | None]
) -> None:
    """Remove all affected appointments before validating their final slots together."""
    remaining = [
        a
        for a in schedule.appointments
        if a.status == "confirmed" and a.id not in targets
    ]
    candidates = {c.id: c for c in schedule.candidates}
    for original in targets.values():
        if original is None:
            continue
        candidate = candidates[original.listing_id]
        try:
            check_availability(
                candidate.availability.status if candidate.availability else None
            )
            check_slot(original.listing_id, original.slot, remaining)
        except ViewingError as error:
            raise ViewingError(
                str(error.detail["code"]),
                f"《{candidate.title}》无法恢复原时段，{error}",
                conflicting_appointment_id=str(
                    error.detail.get("conflicting_appointment_id", "")
                ),
            ) from error
        remaining.append(original)
