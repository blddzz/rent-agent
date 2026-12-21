"""Workspace candidate facts, source verification and comparison.

Source IO runs outside transactions. A per-row request token prevents a late
response from updating a deleted, replaced or subsequently refreshed candidate.
"""

from __future__ import annotations

import asyncio
import json
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from datetime import UTC, datetime
from threading import Lock
from time import monotonic
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.db import (
    DatabaseSettings,
    SqliteConnection,
    TransactionCursor,
    connect,
    use_database_settings,
)
from app.rental import listings, memories, viewings, workspaces
from app.rental.commute import Commute, MapProvider, Place
from app.rental.comparison import Costs, calculate_costs
from app.rental.search_service import (
    SearchCriteria,
    evaluate_listings_search,
    read_workspace_availability_map,
)

VerificationStatus = Literal[
    "snapshot",
    "local_only",
    "verified",
    "timeout",
    "not_found",
    "off_market",
    "unavailable",
]
FactStatus = Literal["verified", "timeout", "not_found", "off_market", "unavailable"]
Classification = Literal["qualified", "incomplete", "excluded", "criteria_missing"]
DEFAULT_TTL: dict[listings.ExternalProvider, float] = {
    "guanyu": 60,
    "fang": 90,
    "wellcee": 90,
    "anjuke": 120,
    "beike": 120,
    "lianjia": 120,
}


class VerificationFact(BaseModel):
    status: FactStatus
    listing: listings.Listing | None = None
    observed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class Verification(BaseModel):
    status: VerificationStatus
    checked_at: datetime | None = None
    quote_conflict: bool = False
    snapshot_freshness: Literal["fresh", "stale", "historical", "unknown"] = "unknown"
    field_conflicts: dict[str, dict[str, listings.FieldValue]] = Field(
        default_factory=dict
    )


class CandidateItem(BaseModel):
    listing: listings.Listing
    verification: Verification
    classification: Classification
    reasons: list[str]
    costs: Costs
    commute: dict[str, object]


class CandidatePage(BaseModel):
    items: list[CandidateItem]
    total: int
    qualified_count: int
    incomplete_count: int
    excluded_count: int
    page: int
    page_size: int
    stats_scope: Literal["full_workspace", "full_selection"] = "full_workspace"
    display_scope: Literal["all", "page"]
    cheapest_qualified: CandidateItem | None = None
    cheapest_pending: CandidateItem | None = None


type FetchFact = Callable[[listings.Listing], VerificationFact]
type Identity = tuple[str, str, str, str, str, str]


class CandidateCriteriaOverrides(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    city: str | None = None
    max_monthly_rent_cny: int | None = Field(default=None, gt=0)
    lease_months: int | None = Field(default=None, gt=0)
    district: str | None = None
    district_max_rent_overrides: dict[str, int] | None = None
    exclude_ids: list[str] = Field(default_factory=list)
    destination_address: str | None = None

    @field_validator("district_max_rent_overrides")
    @classmethod
    def validate_district_budgets(cls, value: dict[str, int] | None):
        if value and any(
            not district.strip() or budget <= 0 for district, budget in value.items()
        ):
            raise ValueError("行政区预算必须大于零且行政区不能为空")
        return value


def source_identity(record: listings.Listing) -> tuple[str, str, str] | None:
    source = record.external_source
    if source is None:
        return None
    return source.provider, source.reference, str(source.url)


def _cache_identity(workspace: str, record: listings.Listing) -> Identity | None:
    source = record.external_source
    identity = source_identity(record)
    if source is None or identity is None:
        return None
    snapshot = record.model_dump(
        mode="json",
        exclude={
            "id",
            "source_kind",
            "source_name",
            "monthly_rent_cny",
            "min_lease_months",
            "address",
            "monthly_management_fee_cny",
            "agency_fee_cny",
            "deposit_cny",
            "confirmed_fields",
            "rent_quote_conflict",
        },
    )
    snapshot["monthly_rent_cny"] = source.rent_to_cny
    for field in (
        "min_lease_months",
        "address",
        "monthly_management_fee_cny",
        "agency_fee_cny",
        "deposit_cny",
    ):
        confirmation = record.confirmed_fields.get(field)
        snapshot[field] = (
            confirmation.source_value
            if confirmation is not None
            else getattr(record, field)
        )
    return (
        workspace,
        record.city,
        *identity,
        json.dumps(snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
    )


def _fact_is_stale_for_snapshot(
    record: listings.Listing, fact: VerificationFact
) -> bool:
    source = record.external_source
    if source is None:
        return False
    requested_at = _as_utc(source.queried_at)
    if _as_utc(fact.observed_at) < requested_at:
        return True
    if fact.status == "verified":
        fresh_source = fact.listing.external_source if fact.listing else None
        return fresh_source is None or _as_utc(fresh_source.queried_at) < requested_at
    return False


class SourceFactCache:
    """Share source work between page and tool; forced calls join existing work."""

    def __init__(
        self,
        fetch: FetchFact,
        ttl_by_provider: Mapping[listings.ExternalProvider, float] | None = None,
    ) -> None:
        self._fetch = fetch
        self._ttl = DEFAULT_TTL if ttl_by_provider is None else ttl_by_provider
        self._lock = Lock()
        self._entries: OrderedDict[Identity, tuple[float, VerificationFact]] = (
            OrderedDict()
        )
        self._flights: dict[Identity, Future[VerificationFact]] = {}

    def freshness(
        self, record: listings.Listing
    ) -> Literal["fresh", "stale", "historical", "unknown"]:
        if record.source_kind == "demo":
            return "historical"
        source = record.external_source
        if source is None:
            return "unknown"
        age = (datetime.now(UTC) - _as_utc(source.queried_at)).total_seconds()
        if age >= self._ttl.get(source.provider, 0):
            return "stale"
        return "historical" if source.snapshot_fallback else "fresh"

    def get(
        self, workspace: str, record: listings.Listing, *, force: bool
    ) -> VerificationFact:
        key = _cache_identity(workspace, record)
        if key is None:
            return VerificationFact(status="unavailable")
        provider = record.external_source
        assert provider is not None
        identity = source_identity(record)
        assert identity is not None
        with self._lock:
            flight = self._flights.get(key)
            if flight is None:
                cached = self._entries.get(key)
                if not force and cached is not None and cached[0] > monotonic():
                    if not _fact_is_stale_for_snapshot(record, cached[1]):
                        self._entries.move_to_end(key)
                        return cached[1].model_copy(deep=True)
                    del self._entries[key]
                flight = Future()
                self._flights[key] = flight
                owner = True
            else:
                owner = False
        if not owner:
            return flight.result().model_copy(deep=True)
        try:
            fact = self._fetch(record)
            if fact.status == "verified" and (
                fact.listing is None
                or source_identity(fact.listing) != identity
                or fact.listing.city != record.city
                or fact.listing.external_source is None
                or fact.listing.external_source.snapshot_fallback
            ):
                fact = VerificationFact(status="unavailable")
            stale = _fact_is_stale_for_snapshot(record, fact)
            with self._lock:
                if not stale:
                    ttl = max(0, self._ttl.get(provider.provider, 0))
                    keys = [key]
                    if fact.status == "verified" and fact.listing is not None:
                        fresh_key = _cache_identity(workspace, fact.listing)
                        if fresh_key is not None and fresh_key not in keys:
                            keys.append(fresh_key)
                    for cache_key in keys:
                        self._entries[cache_key] = (
                            monotonic() + ttl,
                            fact.model_copy(deep=True),
                        )
                        self._entries.move_to_end(cache_key)
                    while len(self._entries) > 1024:
                        self._entries.popitem(last=False)
                flight.set_result(fact)
                self._flights.pop(key, None)
            return fact.model_copy(deep=True)
        except BaseException as error:
            with self._lock:
                flight.set_exception(error)
                self._flights.pop(key, None)
            raise


def _as_utc(value: datetime | str) -> datetime:
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _write_source(
    cursor: TransactionCursor, current: listings.Listing, fresh: listings.Listing
) -> None:
    old, new = current.external_source, fresh.external_source
    assert old is not None and new is not None
    if _as_utc(new.queried_at) < _as_utc(old.queried_at):
        return
    # Write source fields only. User confirmations remain in their own table.
    cursor.execute(
        """
        UPDATE listings SET title=%s, city=%s, district=%s, layout=%s, area_sqm=%s,
            monthly_rent_cny=%s, min_lease_months=%s, address=%s,
            monthly_management_fee_cny=%s, agency_fee_cny=%s, deposit_cny=%s,
            snapshot_date=%s, source_note=%s WHERE id=%s
    """,
        (
            fresh.title,
            fresh.city,
            fresh.district,
            fresh.layout,
            fresh.area_sqm,
            new.rent_to_cny,
            fresh.min_lease_months,
            fresh.address,
            fresh.monthly_management_fee_cny,
            fresh.agency_fee_cny,
            fresh.deposit_cny,
            fresh.snapshot_date,
            fresh.source_note,
            current.id,
        ),
    )
    cursor.execute(
        "UPDATE listing_external_sources SET metadata_json=%s WHERE listing_id=%s",
        (new.model_dump_json(), current.id),
    )


class CandidateFactsService:
    def __init__(
        self,
        db: DatabaseSettings,
        fetch: FetchFact,
        *,
        map_provider: MapProvider | None = None,
        ttl_by_provider: Mapping[listings.ExternalProvider, float] | None = None,
    ) -> None:
        self.db = db
        self.cache = SourceFactCache(fetch, ttl_by_provider)
        self.map_provider = map_provider
        self._refresh_lock = Lock()
        self._refresh_flights: dict[tuple[str, str, Identity | None], Future[None]] = {}

    def _read(
        self, workspace: str
    ) -> tuple[
        workspaces.Workspace,
        list[listings.Listing],
        dict[str, Verification],
        dict[str, str],
        list[str],
    ]:
        with (
            use_database_settings(self.db, reject_v1=True),
            connect() as conn,
            conn.cursor() as cur,
        ):
            try:
                if isinstance(conn, SqliteConnection):
                    if not conn.in_transaction:
                        conn.execute("BEGIN")
                else:
                    cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
                    cur.execute("START TRANSACTION WITH CONSISTENT SNAPSHOT")
                row = workspaces.require_workspace(cur, workspace)
                ws = workspaces.row_to_workspace(
                    row | {"session_count": 0, "listing_count": 0, "pending_count": 0}
                )
                records = listings.read_listings(cur, None, workspace_id=workspace)
                availability = read_workspace_availability_map(cur, workspace)
                dealbreakers = [
                    m.content
                    for m in memories._read_memories(cur, workspace)
                    if m.category == "dealbreaker"
                ]
                cur.execute(
                    """
                    SELECT v.listing_id, v.status, v.checked_at FROM candidate_verifications v
                    JOIN listings l ON l.id=v.listing_id WHERE l.workspace_id=%s
                """,
                    (workspace,),
                )
                states = {
                    row["listing_id"]: Verification(
                        status=row["status"],
                        checked_at=_as_utc(row["checked_at"])
                        if row["checked_at"]
                        else None,
                    )
                    for row in cur.fetchall()
                }
                return ws, records, states, availability, dealbreakers
            finally:
                conn.rollback()

    def _begin(
        self,
        workspace: str,
        listing_id: str,
        *,
        expected_source: listings.ExternalSource | None = None,
    ) -> tuple[str, listings.Listing] | None:
        with (
            use_database_settings(self.db, reject_v1=True),
            listings.listing_write() as cur,
        ):
            cur.execute(
                "SELECT id FROM listings WHERE id=%s AND workspace_id=%s FOR UPDATE",
                (listing_id, workspace),
            )
            if cur.fetchone() is None:
                return None
            record = listings.read_listings(cur, [listing_id], workspace_id=workspace)[
                0
            ]
            if (
                record.external_source is None
                or record.external_source != expected_source
            ):
                return None
            token = uuid4().hex
            cur.execute(
                """
                INSERT INTO candidate_verifications (listing_id,request_id,status,checked_at)
                VALUES (%s,%s,'snapshot',NULL) AS incoming
                ON DUPLICATE KEY UPDATE request_id=incoming.request_id
            """,
                (listing_id, token),
            )
            return token, record

    def _finish(
        self,
        workspace: str,
        token: str,
        record: listings.Listing,
        fact: VerificationFact,
    ) -> None:
        with (
            use_database_settings(self.db, reject_v1=True),
            listings.listing_write() as cur,
        ):
            if fact.status == "off_market":
                viewings.lock_schedule(cur)
            cur.execute(
                "SELECT id FROM listings WHERE id=%s AND workspace_id=%s FOR UPDATE",
                (record.id, workspace),
            )
            if cur.fetchone() is None:
                return
            cur.execute(
                "SELECT request_id FROM candidate_verifications WHERE listing_id=%s",
                (record.id,),
            )
            row = cur.fetchone()
            if row is None or row["request_id"] != token:
                return
            current = listings.read_listings(cur, [record.id], workspace_id=workspace)[
                0
            ]
            if source_identity(current) != source_identity(record):
                return
            if current.external_source != record.external_source:
                # A reimport changed the source while this request was in flight.
                return
            if _fact_is_stale_for_snapshot(current, fact):
                return
            if (
                fact.status == "off_market"
                and current.external_source is not None
                and _as_utc(current.external_source.queried_at)
                > _as_utc(fact.observed_at)
            ):
                return
            if fact.status == "verified" and fact.listing is not None:
                if (
                    current.external_source is not None
                    and fact.listing.external_source is not None
                    and _as_utc(current.external_source.queried_at)
                    > _as_utc(fact.listing.external_source.queried_at)
                ):
                    return
                _write_source(cur, current, fact.listing)
            if fact.status == "off_market":
                cur.execute(
                    "SELECT reported_at FROM viewing_listing_availability WHERE listing_id=%s",
                    (record.id,),
                )
                prior = cur.fetchone()
                if prior is None or _as_utc(prior["reported_at"]) < _as_utc(
                    fact.observed_at
                ):
                    cur.execute(
                        """
                        INSERT INTO viewing_listing_availability
                            (listing_id,availability_status,source_note,reported_at)
                        VALUES (%s,'off_market',%s,%s) AS incoming
                        ON DUPLICATE KEY UPDATE availability_status=incoming.availability_status,
                            source_note=incoming.source_note, reported_at=incoming.reported_at
                    """,
                        (
                            record.id,
                            f"{record.source_name}明确报告下架",
                            fact.observed_at.replace(tzinfo=None),
                        ),
                    )
            cur.execute(
                "UPDATE candidate_verifications SET status=%s, checked_at=%s WHERE listing_id=%s",
                (
                    fact.status,
                    _as_utc(fact.observed_at).replace(tzinfo=None),
                    record.id,
                ),
            )

    def refresh(
        self, workspace: str, ids: Sequence[str] | None = None, *, force: bool = False
    ) -> CandidatePage:
        _, records, _, _, _ = self._read(workspace)
        allowed = {record.id for record in records}
        if ids is not None and not set(ids) <= allowed:
            raise listings.ListingNotFound(sorted(set(ids) - allowed))
        records_by_id = {record.id: record for record in records}
        target_ids = (
            list(dict.fromkeys(ids)) if ids is not None else [r.id for r in records]
        )
        targets = [records_by_id[listing_id] for listing_id in target_ids]

        def run(record: listings.Listing) -> None:
            listing_id = record.id
            key = (workspace, listing_id, _cache_identity(workspace, record))
            with self._refresh_lock:
                flight = self._refresh_flights.get(key)
                if flight is None:
                    flight = Future()
                    self._refresh_flights[key] = flight
                    owner = True
                else:
                    owner = False
            if not owner:
                flight.result()
                return
            try:
                self._refresh_candidate(
                    workspace,
                    listing_id,
                    expected_source=record.external_source,
                    force=force,
                )
                flight.set_result(None)
            except BaseException as error:
                flight.set_exception(error)
                raise
            finally:
                with self._refresh_lock:
                    if self._refresh_flights.get(key) is flight:
                        self._refresh_flights.pop(key, None)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(run, targets))
        return self.local(workspace)

    def _refresh_candidate(
        self,
        workspace: str,
        listing_id: str,
        *,
        expected_source: listings.ExternalSource | None,
        force: bool,
    ) -> None:
        begun = self._begin(workspace, listing_id, expected_source=expected_source)
        if begun is None:
            return
        token, record = begun
        fact = self.cache.get(workspace, record, force=force)
        self._finish(workspace, token, record, fact)

    def local(
        self, workspace: str, *, page: int = 1, page_size: int = 50
    ) -> CandidatePage:
        return self._project(workspace, page=page, page_size=page_size, commute=False)

    def compare(
        self,
        workspace: str,
        ids: Sequence[str] | None = None,
        *,
        page: int = 1,
        page_size: int = 50,
        force: bool = False,
        refresh: bool = True,
        overrides: CandidateCriteriaOverrides | None = None,
    ) -> CandidatePage:
        if refresh:
            self.refresh(workspace, ids, force=force)
        return self._project(
            workspace,
            ids=ids,
            page=page,
            page_size=page_size,
            commute=True,
            overrides=overrides,
        )

    def compare_external(
        self,
        workspace: str,
        records: Sequence[listings.Listing],
        *,
        page: int = 1,
        page_size: int = 50,
        force: bool = False,
        overrides: CandidateCriteriaOverrides | None = None,
    ) -> CandidatePage:
        refreshed: list[listings.Listing] = []
        states: dict[str, Verification] = {}
        availability: dict[str, str] = {}
        with ThreadPoolExecutor(max_workers=4) as pool:
            facts = list(
                pool.map(lambda r: self.cache.get(workspace, r, force=force), records)
            )
        for record, fact in zip(records, facts, strict=True):
            if _fact_is_stale_for_snapshot(record, fact):
                states[record.id] = Verification(status="snapshot")
                refreshed.append(record)
                continue
            if fact.status == "verified" and fact.listing is not None:
                record = fact.listing.model_copy(update={"id": record.id})
            if fact.status == "off_market":
                availability[record.id] = "off_market"
            states[record.id] = Verification(
                status=fact.status, checked_at=fact.observed_at
            )
            refreshed.append(record)
        return self._project(
            workspace,
            page=page,
            page_size=page_size,
            commute=True,
            overrides=overrides,
            external=(refreshed, states, availability),
        )

    def _project(
        self,
        workspace: str,
        *,
        ids: Sequence[str] | None = None,
        page: int,
        page_size: int,
        commute: bool,
        overrides: CandidateCriteriaOverrides | None = None,
        external: tuple[list[listings.Listing], dict[str, Verification], dict[str, str]]
        | None = None,
    ) -> CandidatePage:
        ws, records, states, availability, dealbreakers = self._read(workspace)
        if external is not None:
            records, states, availability = external
        if ids is not None:
            requested = set(ids)
            missing = requested - {r.id for r in records}
            if missing:
                raise listings.ListingNotFound(sorted(missing))
            records = [r for r in records if r.id in requested]
        overrides = overrides or CandidateCriteriaOverrides()
        city = overrides.city or ws.city
        budget = overrides.max_monthly_rent_cny or ws.max_monthly_rent_cny
        lease = overrides.lease_months or ws.lease_months
        criteria = None
        if city and budget and lease:
            criteria = SearchCriteria(
                city,
                budget,
                lease,
                district=overrides.district,
                district_max_rent_overrides=overrides.district_max_rent_overrides,
                exclude_ids=overrides.exclude_ids,
            )
        evaluated = (
            evaluate_listings_search(
                records,
                criteria,
                availability_map=availability,
                dealbreakers=dealbreakers,
                page_size=max(1, len(records)),
            )
            if criteria
            else None
        )
        qualified = (
            {str(i["id"]) for i in evaluated.all_matches} if evaluated else set()
        )
        pending = {str(i["id"]) for i in evaluated.all_pending} if evaluated else set()
        reasons = (
            {
                str(i["id"]): [
                    str(r["detail"])
                    for r in reasons_list
                    if isinstance(r, dict) and "detail" in r
                ]
                for i in evaluated.excluded
                if isinstance(reasons_list := i.get("exclusion_reasons"), list)
            }
            if evaluated
            else {}
        )
        if evaluated:
            missing_labels = {"district": "行政区", "min_lease_months": "最短租期"}
            for item in evaluated.all_pending:
                missing = item.get("missing_fields")
                if isinstance(missing, list):
                    reasons[str(item["id"])] = [
                        f"缺少{missing_labels.get(str(field), str(field))}，请核实"
                        for field in missing
                    ]
        address = overrides.destination_address or ws.destination_address
        destination = Place(city=city, address=address) if city and address else None
        origins = {
            r.id: Place(city=r.city, address=r.address) for r in records if r.address
        }
        estimates = {}
        if commute and self.map_provider and destination and origins:
            with suppress(TimeoutError, OSError):
                estimates = asyncio.run(
                    self.map_provider.transit(set(origins.values()), destination)
                )
        items: list[CandidateItem] = []
        for record in records:
            state = states.get(record.id) or Verification(
                status="snapshot"
                if record.source_kind in ("external", "demo")
                else "local_only"
            )
            state = state.model_copy(
                update={
                    "quote_conflict": record.rent_quote_conflict,
                    "field_conflicts": listings.confirmation_conflicts(record),
                    "snapshot_freshness": self.cache.freshness(record),
                }
            )
            if not commute or destination is None:
                trip = Commute(status="not_requested")
            elif record.id not in origins:
                trip = Commute(status="missing_origin")
            else:
                trip = estimates.get(
                    origins[record.id], Commute(status="service_unavailable")
                )
            items.append(
                CandidateItem(
                    listing=record,
                    verification=state,
                    classification=(
                        "criteria_missing"
                        if evaluated is None
                        else "qualified"
                        if record.id in qualified
                        else "incomplete"
                        if record.id in pending
                        else "excluded"
                    ),
                    reasons=reasons.get(record.id, [])
                    if evaluated
                    else ["请先设置工作区城市、预算和租期"],
                    costs=calculate_costs(record),
                    commute=trip.model_dump() | {"distance_meters": None},
                )
            )

        def cheapest(ids: set[str]) -> CandidateItem | None:
            return min(
                (i for i in items if i.listing.id in ids),
                key=lambda i: (i.listing.monthly_rent_cny, i.listing.id),
                default=None,
            )

        page, page_size = max(1, page), max(1, page_size)
        return CandidatePage(
            items=items[(page - 1) * page_size : page * page_size],
            total=len(items),
            qualified_count=len(qualified),
            incomplete_count=len(pending),
            excluded_count=len(evaluated.excluded) if evaluated else 0,
            page=page,
            page_size=page_size,
            stats_scope="full_selection"
            if ids is not None or external is not None
            else "full_workspace",
            display_scope="page" if len(items) > page_size or page > 1 else "all",
            cheapest_qualified=cheapest(qualified),
            cheapest_pending=cheapest(pending),
        )
