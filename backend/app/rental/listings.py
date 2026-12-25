import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import contextmanager, nullcontext
from datetime import UTC, date, datetime
from typing import Annotated, Literal
from uuid import NAMESPACE_URL, uuid4, uuid5

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    StringConstraints,
    computed_field,
    field_validator,
    model_validator,
)

from app.db import TransactionCursor, connect
from app.rental.commute import CommuteStatus
from app.rental.field_types import Address as Address
from app.rental.field_types import ShortText as ShortText
from app.rental.workspaces import DEFAULT_WORKSPACE, workspace_not_found

Rent = Annotated[int, Field(gt=0, le=4_294_967_295)]
Months = Annotated[int, Field(gt=0, le=65_535)]
Fee = Annotated[int, Field(strict=True, ge=0, le=4_294_967_295)]
ConfirmableField = Literal[
    "monthly_rent_cny",
    "min_lease_months",
    "address",
    "monthly_management_fee_cny",
    "agency_fee_cny",
    "deposit_cny",
]
FieldValue = str | int | None
ExternalProvider = Literal["guanyu", "fang", "wellcee", "anjuke", "beike", "lianjia"]
ListingMatchTier = Literal[
    "keyword_direct", "company_district", "adjacent_district", "city_fallback"
]
EmptyReason = Literal[
    "no_city_matches", "over_budget", "lease_unconfirmed", "lease_too_short"
]


class ComparisonFields(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_lease_months: Annotated[Months, Field(strict=True)] | None = None
    address: Address | None = None
    monthly_management_fee_cny: Fee | None = None
    agency_fee_cny: Fee | None = None
    deposit_cny: Fee | None = None


class ListingDetails(ComparisonFields):
    title: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)
    ]
    city: ShortText
    monthly_rent_cny: Annotated[Rent, Field(strict=True)]
    district: ShortText | None = None
    layout: ShortText | None = None
    area_sqm: Annotated[int, Field(strict=True, gt=0, le=65_535)] | None = None


class ListingInput(ListingDetails):
    source_note: Annotated[str, Field(max_length=500)] | None = None


class ListingCorrection(ComparisonFields):
    monthly_rent_cny: Annotated[Rent, Field(strict=True)] | None = None

    @field_validator("monthly_rent_cny")
    @classmethod
    def require_rent_value(cls, value: int | None) -> int:
        if value is None:
            raise ValueError("月租必须填写")
        return value

    @model_validator(mode="after")
    def require_changed_field(self):
        if not self.model_fields_set:
            raise ValueError("至少提交一个要确认的字段")
        return self


class FieldConfirmation(BaseModel):
    source_value: FieldValue
    value: FieldValue
    confirmed_at: datetime


def _missing_external_search_metadata(value: object) -> bool:
    return value is None


class ExternalSource(BaseModel):
    provider: ExternalProvider
    reference: str
    url: HttpUrl
    queried_at: datetime
    rent_from_cny: Rent
    rent_to_cny: Rent
    photo_url: HttpUrl | None = None
    floor: str | None = None
    tags: list[str] = Field(default_factory=list)
    snapshot_fallback: bool = False
    match_tier: ListingMatchTier | None = Field(
        default=None, exclude_if=_missing_external_search_metadata
    )
    match_district: ShortText | None = Field(
        default=None, exclude_if=_missing_external_search_metadata
    )
    matched_keyword: ShortText | None = Field(
        default=None, exclude_if=_missing_external_search_metadata
    )
    distance_meters: int | None = Field(
        default=None, ge=0, exclude_if=_missing_external_search_metadata
    )
    transit_duration_seconds: int | None = Field(
        default=None, ge=0, exclude_if=_missing_external_search_metadata
    )
    commute_status: CommuteStatus | None = Field(
        default=None, exclude_if=_missing_external_search_metadata
    )
    coord_precision: Literal["exact", "district_approx"] | None = Field(
        default=None, exclude_if=_missing_external_search_metadata
    )


def snapshot_fallback_note(snapshot_date: date) -> str:
    return f"按 {snapshot_date:%Y-%m-%d} 查询快照保存，实时核验未命中，在租状态待核实，联系前请先核实在租状态"


class Listing(ListingInput):
    id: str
    source_kind: Literal["demo", "manual", "agent", "external"]
    source_name: str
    snapshot_date: date
    confirmed_fields: dict[ConfirmableField, FieldConfirmation] = Field(
        default_factory=dict
    )
    external_source: ExternalSource | None = None

    @computed_field
    @property
    def rent_quote_conflict(self) -> bool:
        source = self.external_source
        return (
            source is not None
            and "monthly_rent_cny" in self.confirmed_fields
            and not source.rent_from_cny <= self.monthly_rent_cny <= source.rent_to_cny
        )

    @property
    def uses_source_range(self) -> bool:
        return (
            self.external_source is not None
            and self.external_source.rent_from_cny < self.external_source.rent_to_cny
            and "monthly_rent_cny" not in self.confirmed_fields
        )


def confirmation_conflicts(
    listing: Listing,
) -> dict[str, dict[str, FieldValue]]:
    """Compare current source fields with explicit confirmations."""
    if listing.external_source is None:
        return {}
    return {
        field: {
            "source_value": confirmation.source_value,
            "confirmed_value": confirmation.value,
        }
        for field, confirmation in listing.confirmed_fields.items()
        if confirmation.source_value is not None
        and confirmation.value is not None
        and confirmation.source_value != confirmation.value
        and (field != "monthly_rent_cny" or listing.rent_quote_conflict)
    }


class ListingFilters(BaseModel):
    city: ShortText
    max_monthly_rent_cny: Rent
    lease_months: Months


class ListingSearchResult(BaseModel):
    matches: list[Listing]
    pending_confirmation: list[Listing]
    empty_reason: EmptyReason | None


class ListingNotFound(Exception):
    def __init__(self, listing_ids: list[str]) -> None:
        self.listing_ids = listing_ids


class RecoverableListingSaveError(RuntimeError):
    """Per-item business error that rolls back only the item's savepoint."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def compute_snapshot_id(workspace_id: str, snapshot: Mapping[str, object]) -> str:
    """Compute canonical SHA256 over workspace_id and full serialized platform snapshot."""
    payload = {
        "workspace_id": workspace_id,
        "snapshot": snapshot,
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class _ImplicitDefaultWorkspace(str):
    """Preserve unscoped ID lookups for callers that omit the workspace."""


_IMPLICIT_DEFAULT = _ImplicitDefaultWorkspace(DEFAULT_WORKSPACE)


def list_listings(
    listing_ids: Sequence[str] | None = None,
    *,
    workspace_id: str | None = _IMPLICIT_DEFAULT,
) -> list[Listing]:
    if listing_ids is not None and not listing_ids:
        return []
    if listing_ids is not None and workspace_id is _IMPLICIT_DEFAULT:
        workspace_id = None
    with connect() as connection, connection.cursor() as cursor:
        return read_listings(cursor, listing_ids, workspace_id=workspace_id)


def read_listings(
    cursor: TransactionCursor,
    listing_ids: Sequence[str] | None,
    *,
    workspace_id: str | None = None,
    lock: bool = False,
) -> list[Listing]:
    conditions = []
    params = []
    if listing_ids is not None:
        if not listing_ids:
            return []
        placeholders = ", ".join(["%s"] * len(listing_ids))
        conditions.append(f"l.id IN ({placeholders})")
        params.extend(listing_ids)
    else:
        workspace_id = workspace_id or DEFAULT_WORKSPACE
    if workspace_id is not None:
        conditions.append("l.workspace_id = %s")
        params.append(workspace_id)
    where = "WHERE " + " AND ".join(conditions) if conditions else ""
    cursor.execute(
        f"""
        SELECT l.id, l.title, l.city, l.district, l.layout, l.area_sqm, l.monthly_rent_cny,
               l.min_lease_months, l.address, l.monthly_management_fee_cny, l.agency_fee_cny,
               l.deposit_cny, l.source_kind, l.source_name, l.source_note, l.snapshot_date,
               c.field_name, c.value_json, c.confirmed_at, e.metadata_json AS external_json
        FROM listings AS l
        LEFT JOIN listing_field_confirmations AS c ON c.listing_id = l.id
        LEFT JOIN listing_external_sources AS e ON e.listing_id = l.id
        {where}
        ORDER BY l.source_kind = 'demo', l.snapshot_date DESC, l.id
        {"FOR UPDATE" if lock else ""}
        """,
        tuple(params),
    )
    source_rows = {}
    confirmations = defaultdict(dict)
    for row in cursor.fetchall():
        field = row.pop("field_name")
        stored_value = row.pop("value_json")
        confirmed_at = row.pop("confirmed_at")
        external = row.pop("external_json", None)
        if external is not None:
            row["external_source"] = ExternalSource.model_validate_json(external)
        listing_id = row["id"]
        source_rows[listing_id] = row
        if field is not None:
            confirmations[listing_id][field] = FieldConfirmation(
                source_value=row[field],
                value=json.loads(stored_value),
                confirmed_at=confirmed_at.replace(tzinfo=UTC),
            )

    listings = []
    for listing_id, row in source_rows.items():
        confirmed_fields = confirmations[listing_id]
        effective = {
            field: confirmation.value
            for field, confirmation in confirmed_fields.items()
        }
        listings.append(
            Listing.model_validate(
                row | effective | {"confirmed_fields": confirmed_fields}
            )
        )
    return listings


def read_external_sources(
    cursor: TransactionCursor,
    *,
    workspace_id: str,
) -> list[ExternalSource]:
    """Read validated external source metadata for one workspace without full listing rows."""
    cursor.execute(
        """
        SELECT e.metadata_json
        FROM listings AS l
        JOIN listing_external_sources AS e ON e.listing_id = l.id
        WHERE l.workspace_id = %s
        """,
        (workspace_id,),
    )
    return [
        ExternalSource.model_validate_json(row["metadata_json"])
        for row in cursor.fetchall()
    ]


def search_listings(
    filters: ListingFilters, *, workspace_id: str = DEFAULT_WORKSPACE
) -> ListingSearchResult:
    records = (
        list_listings()
        if workspace_id == DEFAULT_WORKSPACE
        else list_listings(workspace_id=workspace_id)
    )
    return filter_listings(records, filters)


def filter_listings(
    records: list[Listing], filters: ListingFilters
) -> ListingSearchResult:
    city_matches = [listing for listing in records if listing.city == filters.city]
    within_budget = [
        listing
        for listing in city_matches
        if listing.monthly_rent_cny <= filters.max_monthly_rent_cny
    ]
    matches = [
        listing
        for listing in within_budget
        if listing.min_lease_months is not None
        and listing.min_lease_months <= filters.lease_months
    ]
    pending = [listing for listing in within_budget if listing.min_lease_months is None]

    reason: EmptyReason | None = None
    if not city_matches:
        reason = "no_city_matches"
    elif not within_budget:
        reason = "over_budget"
    elif not matches:
        reason = "lease_unconfirmed" if pending else "lease_too_short"
    return ListingSearchResult(
        matches=matches, pending_confirmation=pending, empty_reason=reason
    )


@contextmanager
def listing_write():
    with connect() as connection, connection.cursor() as cursor:
        yield cursor
        connection.commit()


def insert_listing(
    cursor, listing: Listing, *, workspace_id: str, reuse: bool = False
) -> None:
    statement = """
            INSERT INTO listings (
                id, title, city, district, layout, area_sqm, monthly_rent_cny,
                min_lease_months, address, monthly_management_fee_cny, agency_fee_cny,
                deposit_cny, source_kind, source_name, source_note, snapshot_date, workspace_id
            )
            SELECT
                %(id)s, %(title)s, %(city)s, %(district)s, %(layout)s, %(area_sqm)s,
                %(monthly_rent_cny)s, %(min_lease_months)s, %(address)s,
                %(monthly_management_fee_cny)s, %(agency_fee_cny)s, %(deposit_cny)s, %(source_kind)s,
                %(source_name)s, %(source_note)s, %(snapshot_date)s, w.id
            FROM workspaces w
            WHERE w.id = %(workspace_id)s AND CAST(w.id AS BINARY) = %(workspace_id)s
            FOR SHARE
    """
    if reuse:
        statement += " ON DUPLICATE KEY UPDATE id = listings.id"
    cursor.execute(
        statement,
        listing.model_dump(
            exclude={"confirmed_fields", "external_source", "rent_quote_conflict"}
        )
        | {"workspace_id": workspace_id},
    )
    if not reuse and cursor.rowcount == 0:
        raise workspace_not_found()


def workspace_external_id(
    workspace_id: str, provider: ExternalProvider, reference: str, url: str
) -> str:
    return uuid5(NAMESPACE_URL, f"{workspace_id}:{provider}:{reference}:{url}").hex


def save_external_listing(
    listing: Listing,
    *,
    workspace_id: str = DEFAULT_WORKSPACE,
    transaction: TransactionCursor | None = None,
    reset_verification: bool = False,
) -> Listing:
    source = listing.external_source
    assert listing.source_kind == "external" and source is not None
    if workspace_id != DEFAULT_WORKSPACE:
        listing = listing.model_copy(
            update={
                "id": workspace_external_id(
                    workspace_id, source.provider, source.reference, str(source.url)
                )
            }
        )
    with listing_write() if transaction is None else nullcontext(transaction) as cursor:
        # Lock the candidate before updating its source so confirmations and reimports serialize.
        insert_listing(cursor, listing, workspace_id=workspace_id, reuse=True)
        cursor.execute(
            """
            SELECT e.metadata_json FROM listings l
            LEFT JOIN listing_external_sources e ON e.listing_id = l.id
            WHERE l.id = %s AND l.workspace_id = %s FOR UPDATE
            """,
            (listing.id, workspace_id),
        )
        previous = cursor.fetchone()
        if previous is None:
            raise workspace_not_found()
        metadata = previous["metadata_json"]
        old_source = ExternalSource.model_validate_json(metadata) if metadata else None
        if (
            old_source is None
            or source.queried_at > old_source.queried_at
            or (
                source.queried_at == old_source.queried_at
                and old_source.snapshot_fallback
                and not source.snapshot_fallback
            )
        ):
            cursor.execute(
                """
                UPDATE listings SET monthly_rent_cny = %s, snapshot_date = %s WHERE id = %s
                """,
                (source.rent_to_cny, listing.snapshot_date, listing.id),
            )
            if source.snapshot_fallback or (
                old_source and old_source.snapshot_fallback
            ):
                cursor.execute(
                    "UPDATE listings SET source_note = %s WHERE id = %s",
                    (listing.source_note, listing.id),
                )
            cursor.execute(
                """
                INSERT INTO listing_external_sources (listing_id, metadata_json)
                VALUES (%s, %s) AS incoming
                ON DUPLICATE KEY UPDATE metadata_json = incoming.metadata_json
                """,
                (listing.id, source.model_dump_json()),
            )
            if reset_verification:
                cursor.execute(
                    """
                    INSERT INTO candidate_verifications
                        (listing_id,request_id,status,checked_at)
                    VALUES (%s,%s,'snapshot',NULL) AS incoming
                    ON DUPLICATE KEY UPDATE request_id=incoming.request_id,
                        status='snapshot', checked_at=NULL
                    """,
                    (listing.id, uuid4().hex),
                )
        return read_listings(cursor, (listing.id,), workspace_id=workspace_id)[0]


def import_listing(
    data: ListingInput,
    *,
    source: Literal["manual", "agent"] = "manual",
    transaction: TransactionCursor | None = None,
    workspace_id: str = DEFAULT_WORKSPACE,
) -> Listing:
    listing = Listing(
        **data.model_dump(),
        id=uuid4().hex,
        source_kind=source,
        source_name="对话提取" if source == "agent" else "用户手动录入",
        snapshot_date=datetime.now(UTC).date(),
    )
    with listing_write() if transaction is None else nullcontext(transaction) as cursor:
        insert_listing(cursor, listing, workspace_id=workspace_id)
    return listing


def confirm_listing_fields(
    listing_id: str,
    correction: ListingCorrection,
    *,
    workspace_id: str | None = None,
    transaction: TransactionCursor | None = None,
) -> Listing:
    values = correction.model_dump(exclude_unset=True)
    with listing_write() if transaction is None else nullcontext(transaction) as cursor:
        if workspace_id is None:
            cursor.execute(
                "SELECT id FROM listings WHERE id = %s FOR UPDATE", (listing_id,)
            )
        else:
            cursor.execute(
                "SELECT id FROM listings WHERE id = %s AND workspace_id = %s FOR UPDATE",
                (listing_id, workspace_id),
            )
        if cursor.fetchone() is None:
            raise ListingNotFound([listing_id])

        cursor.executemany(
            """
            INSERT INTO listing_field_confirmations (listing_id, field_name, value_json, confirmed_at)
            VALUES (%s, %s, %s, UTC_TIMESTAMP(6)) AS incoming
            ON DUPLICATE KEY UPDATE value_json = incoming.value_json, confirmed_at = incoming.confirmed_at
            """,
            [
                (listing_id, field, json.dumps(value, ensure_ascii=False))
                for field, value in values.items()
            ],
        )
        return read_listings(cursor, (listing_id,), workspace_id=workspace_id)[0]


def delete_listing(
    listing_id: str, *, workspace_id: str | None = None
) -> dict[str, object]:
    with listing_write() as cursor:
        if workspace_id is None:
            cursor.execute(
                "SELECT id FROM listings WHERE id = %s FOR UPDATE", (listing_id,)
            )
        else:
            cursor.execute(
                "SELECT id FROM listings WHERE id = %s AND workspace_id = %s FOR UPDATE",
                (listing_id, workspace_id),
            )
        if cursor.fetchone() is None:
            raise ListingNotFound([listing_id])

        cursor.execute(
            """
            DELETE FROM viewing_drafts
            WHERE listing_id = %s
               OR appointment_id IN (SELECT id FROM viewing_appointments WHERE listing_id = %s)
               OR result_appointment_id IN (SELECT id FROM viewing_appointments WHERE listing_id = %s)
            """,
            (listing_id, listing_id, listing_id),
        )
        cursor.execute(
            "DELETE FROM viewing_appointments WHERE listing_id = %s", (listing_id,)
        )
        cursor.execute(
            "DELETE FROM viewing_listing_availability WHERE listing_id = %s",
            (listing_id,),
        )
        cursor.execute(
            "DELETE FROM listing_field_confirmations WHERE listing_id = %s",
            (listing_id,),
        )
        cursor.execute(
            "DELETE FROM listing_external_sources WHERE listing_id = %s",
            (listing_id,),
        )
        cursor.execute("DELETE FROM listings WHERE id = %s", (listing_id,))
    return {"deleted": True, "id": listing_id}


def seed_demo_for_workspace(workspace_id: str = DEFAULT_WORKSPACE) -> list[Listing]:
    from app.init_db import seed_demo_listings

    with listing_write() as cursor:
        cursor.execute(
            "SELECT id FROM workspaces WHERE id = %s AND CAST(id AS BINARY) = %s FOR SHARE",
            (workspace_id, workspace_id),
        )
        if cursor.fetchone() is None:
            raise workspace_not_found()
        seed_demo_listings(cursor, workspace_id=workspace_id)
        return read_listings(cursor, None, workspace_id=workspace_id)
