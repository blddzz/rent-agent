"""Offline contracts for candidate verification and full workspace comparison."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from datetime import UTC, date, datetime, timedelta
from threading import Barrier, Event, Lock

import pytest
from pydantic import HttpUrl

from app.db import use_database_settings
from app.rental import listings, workspaces
from app.rental.candidate_facts import CandidateFactsService, VerificationFact
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.db_init import initialize_v2_database


def offer(n: int, rent: int = 3500, lease: int | None = 6) -> listings.Listing:
    now = datetime(2026, 12, 1, tzinfo=UTC)
    return listings.Listing(
        id=f"offer{n}",
        title=f"离线房源{n}",
        city="杭州",
        district="滨江区",
        monthly_rent_cny=rent,
        min_lease_months=lease,
        source_kind="external",
        source_name="离线来源",
        snapshot_date=date(2026, 12, 1),
        external_source=listings.ExternalSource(
            provider="guanyu",
            reference=f"ref{n}",
            url=HttpUrl(f"https://example.invalid/offer/{n}"),
            queried_at=now,
            rent_from_cny=rent,
            rent_to_cny=rent,
            snapshot_fallback=True,
        ),
    )


@pytest.fixture
def database(tmp_path):
    config = V2DatabaseSettings(_env_file=None, sqlite_path=str(tmp_path / "facts.db"))
    initialize_v2_database(config)
    settings = config.to_database_settings()
    with use_database_settings(settings, reject_v1=True):
        workspaces.update_workspace(
            "default",
            workspaces.WorkspaceUpdate(
                city="杭州",
                max_monthly_rent_cny=3600,
                lease_months=6,
            ),
        )
        yield settings


def test_saved_snapshot_refresh_rechecks_budget_and_preserves_confirmations(database):
    saved = listings.save_external_listing(offer(1))
    confirmed = listings.save_external_listing(offer(2))
    listings.confirm_listing_fields(
        confirmed.id,
        listings.ListingCorrection(monthly_rent_cny=3500, min_lease_months=6),
        workspace_id="default",
    )

    def fetch(item):
        fresh = item.model_copy(deep=True)
        fresh.monthly_rent_cny = 3800
        fresh.min_lease_months = 12
        fresh.external_source.rent_from_cny = 3800
        fresh.external_source.rent_to_cny = 3800
        fresh.external_source.queried_at += timedelta(days=1)
        fresh.external_source.snapshot_fallback = False
        fresh.snapshot_date = date(2026, 12, 2)
        return VerificationFact(status="verified", listing=fresh)

    service = CandidateFactsService(database, fetch)
    local = service.local("default")
    assert len(local.items) == 2
    result = service.refresh("default", [saved.id, confirmed.id], force=True)
    by_id = {item.listing.id: item for item in result.items}
    assert by_id[saved.id].listing.monthly_rent_cny == 3800
    assert by_id[saved.id].classification == "excluded"
    assert by_id[confirmed.id].listing.monthly_rent_cny == 3500
    assert by_id[confirmed.id].listing.rent_quote_conflict
    assert by_id[confirmed.id].listing.min_lease_months == 6
    assert by_id[confirmed.id].verification.field_conflicts["min_lease_months"] == {
        "source_value": 12,
        "confirmed_value": 6,
    }
    assert by_id[confirmed.id].classification != "qualified"
    assert len(listings.list_listings(workspace_id="default")) == 2


def test_snapshot_freshness_is_independent_of_last_attempt(database):
    record = offer(8)
    assert record.external_source is not None
    record.external_source.queried_at = datetime.now(UTC) - timedelta(days=1)
    saved = listings.save_external_listing(record)
    service = CandidateFactsService(
        database,
        lambda _: VerificationFact(status="timeout"),
        ttl_by_provider={"guanyu": 60},
    )
    result = service.refresh("default", [saved.id], force=True).items[0]
    assert result.verification.status == "timeout"
    assert result.verification.snapshot_freshness == "stale"


def test_full_scope_comparison_and_missing_evidence(database):
    workspaces.update_workspace(
        "default", workspaces.WorkspaceUpdate(destination_address="示例园区")
    )
    for n in range(30):
        # Lowest qualified is older than the latest 20; an even cheaper item lacks lease.
        listings.save_external_listing(
            offer(
                n, 3200 if n == 0 else 3000 if n == 1 else 3500, None if n == 1 else 6
            )
        )
    service = CandidateFactsService(
        database, lambda item: VerificationFact(status="not_found")
    )
    result = service.compare("default", page=2, page_size=10)
    assert result.total == 30
    assert result.cheapest_qualified is not None
    assert result.cheapest_pending is not None
    assert result.cheapest_qualified.listing.monthly_rent_cny == 3200
    assert result.cheapest_pending.listing.monthly_rent_cny == 3000
    assert "最短租期" in "；".join(result.cheapest_pending.reasons)
    assert len(result.items) == 10
    assert result.stats_scope == "full_workspace" and result.display_scope == "page"
    item = result.cheapest_qualified
    assert item.costs.unknown_fields == [
        "monthly_management_fee_cny",
        "agency_fee_cny",
        "deposit_cny",
    ]
    assert item.commute["status"] == "missing_origin"
    assert item.commute["distance_meters"] is None


@pytest.mark.parametrize(
    "status", ["timeout", "not_found", "off_market", "unavailable"]
)
def test_verification_outcomes_do_not_invent_availability(database, status):
    saved = listings.save_external_listing(offer(3))
    service = CandidateFactsService(
        database, lambda item: VerificationFact(status=status)
    )
    item = service.refresh("default", [saved.id], force=True).items[0]
    assert item.verification.status == status
    assert (item.classification == "excluded") == (status == "off_market")
    assert item.listing.external_source is not None
    assert item.listing.external_source.snapshot_fallback


def test_inflight_confirmation_and_deletion_do_not_resurrect(database):
    saved = listings.save_external_listing(offer(4))
    started, release = Event(), Event()

    def fetch(item):
        started.set()
        assert release.wait(5)
        fresh = item.model_copy(deep=True)
        fresh.external_source.queried_at += timedelta(days=1)
        fresh.external_source.rent_from_cny = 3800
        fresh.external_source.rent_to_cny = 3800
        fresh.monthly_rent_cny = 3800
        return VerificationFact(status="verified", listing=fresh)

    service = CandidateFactsService(database, fetch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        future = pool.submit(service.refresh, "default", [saved.id], force=True)
        assert started.wait(5)
        listings.confirm_listing_fields(
            saved.id,
            listings.ListingCorrection(monthly_rent_cny=3450),
            workspace_id="default",
        )
        listings.delete_listing(saved.id, workspace_id="default")
        replacement = listings.save_external_listing(offer(4))
        release.set()
        future.result(5)
    assert (
        listings.list_listings([replacement.id], workspace_id="default")[
            0
        ].monthly_rent_cny
        == 3500
    )


def test_late_failure_does_not_replace_reimported_source_state(database):
    saved = listings.save_external_listing(offer(9))
    started, release = Event(), Event()

    def fetch(_):
        started.set()
        assert release.wait(5)
        return VerificationFact(status="off_market")

    service = CandidateFactsService(database, fetch)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(service.refresh, "default", [saved.id], force=True)
        assert started.wait(5)
        newer = offer(9, 3800)
        assert newer.external_source is not None
        newer.external_source.queried_at += timedelta(days=1)
        newer.external_source.rent_from_cny = 3800
        newer.external_source.rent_to_cny = 3800
        newer.external_source.snapshot_fallback = False
        listings.save_external_listing(newer)
        release.set()
        result = future.result(5).items[0]
    assert result.listing.monthly_rent_cny == 3800
    assert result.verification.status != "off_market"
    assert result.classification != "excluded" or "下架" not in "；".join(
        result.reasons
    )


def test_reimported_candidate_resets_verification_and_uses_new_snapshot_cache(
    database,
):
    saved = listings.save_external_listing(offer(14))
    calls = []

    def fetch(item):
        calls.append(item.monthly_rent_cny)
        if len(calls) == 1:
            fresh = item.model_copy(deep=True)
            fresh.monthly_rent_cny = 3800
            fresh.external_source.rent_from_cny = 3800
            fresh.external_source.rent_to_cny = 3800
            fresh.external_source.queried_at += timedelta(days=1)
            fresh.external_source.snapshot_fallback = False
            return VerificationFact(
                status="verified",
                listing=fresh,
                observed_at=fresh.external_source.queried_at,
            )
        assert item.external_source is not None
        return VerificationFact(
            status="not_found",
            observed_at=item.external_source.queried_at + timedelta(seconds=1),
        )

    service = CandidateFactsService(database, fetch)
    verified = service.refresh("default", [saved.id], force=True).items[0]
    assert verified.verification.status == "verified"

    listings.confirm_listing_fields(
        saved.id,
        listings.ListingCorrection(monthly_rent_cny=3450),
        workspace_id="default",
    )
    newer = offer(14, rent=3300)
    assert newer.external_source is not None
    newer.external_source.queried_at += timedelta(days=2)
    newer.external_source.snapshot_fallback = False
    reimported = listings.save_external_listing(newer, reset_verification=True)
    local = service.local("default").items[0]
    assert local.verification.status == "snapshot"
    assert local.verification.checked_at is None
    assert local.listing.monthly_rent_cny == 3450
    assert local.listing.confirmed_fields["monthly_rent_cny"].source_value == 3300
    assert reimported.external_source == newer.external_source

    refreshed = service.refresh("default", [saved.id]).items[0]
    assert calls == [3500, 3450]
    assert refreshed.verification.status == "not_found"
    assert refreshed.listing.monthly_rent_cny == 3450
    assert refreshed.listing.confirmed_fields["monthly_rent_cny"].value == 3450


@pytest.mark.parametrize(
    "cached_status", ["verified", "timeout", "not_found", "off_market"]
)
def test_external_comparison_cache_does_not_cross_source_snapshots(
    database, cached_status
):
    old = offer(15)
    calls = []

    def fetch(item):
        calls.append(item.monthly_rent_cny)
        assert item.external_source is not None
        if len(calls) == 1:
            if cached_status == "verified":
                fresh = item.model_copy(deep=True)
                fresh.monthly_rent_cny = 3800
                fresh.external_source.rent_from_cny = 3800
                fresh.external_source.rent_to_cny = 3800
                fresh.external_source.snapshot_fallback = False
                return VerificationFact(
                    status="verified",
                    listing=fresh,
                    observed_at=item.external_source.queried_at,
                )
            return VerificationFact(
                status=cached_status,
                observed_at=item.external_source.queried_at,
            )
        fresh = item.model_copy(deep=True)
        fresh.external_source.snapshot_fallback = False
        return VerificationFact(
            status="verified",
            listing=fresh,
            observed_at=item.external_source.queried_at,
        )

    service = CandidateFactsService(database, fetch)
    first = service.compare_external("default", [old]).items[0]
    assert first.verification.status == cached_status

    updated = offer(15, rent=3300)
    result = service.compare_external("default", [updated]).items[0]
    assert calls == [3500, 3300]
    assert result.verification.status == "verified"
    assert result.listing.monthly_rent_cny == 3300


def test_shared_cache_coalesces_forced_and_normal_requests(database):
    saved = listings.save_external_listing(offer(5))
    started, release = Event(), Event()
    calls = []

    def fetch(item):
        calls.append(item.id)
        started.set()
        assert release.wait(5)
        return VerificationFact(status="not_found")

    service = CandidateFactsService(database, fetch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(service.refresh, "default", [saved.id], force=True)
        assert started.wait(5)
        second = pool.submit(service.refresh, "default", [saved.id], force=False)
        release.set()
        first.result(5)
        second.result(5)
    service.compare("default")
    assert len(calls) == 1


def test_refresh_and_compare_wait_for_shared_candidate_commit(database, monkeypatch):
    saved = listings.save_external_listing(offer(12))
    fetch_started, release_fetch = Event(), Event()
    finish_waiting, release_finish = Event(), Event()
    joined, stale_finish_returned = Event(), Event()
    token_lock = Lock()
    tokens = []
    calls = []

    from concurrent.futures import Future

    class WaitingFuture(Future):
        def result(self, *args, **kwargs):
            joined.set()
            return super().result(*args, **kwargs)

    monkeypatch.setattr("app.rental.candidate_facts.Future", WaitingFuture)

    def fetch(item):
        calls.append(item.id)
        fetch_started.set()
        assert release_fetch.wait(5)
        fresh = item.model_copy(deep=True)
        fresh.monthly_rent_cny = 3800
        fresh.external_source.rent_from_cny = 3800
        fresh.external_source.rent_to_cny = 3800
        fresh.external_source.queried_at += timedelta(days=1)
        fresh.external_source.snapshot_fallback = False
        return VerificationFact(status="verified", listing=fresh)

    service = CandidateFactsService(database, fetch)
    real_begin, real_finish, real_local = service._begin, service._finish, service.local

    def capture_begin(workspace, listing_id, *, expected_source=None):
        begun = real_begin(workspace, listing_id, expected_source=expected_source)
        if begun is not None:
            with token_lock:
                tokens.append(begun[0])
        return begun

    def gate_latest_finish(workspace, token, record, fact):
        with token_lock:
            latest = tokens[-1]
            multiple_begins = len(tokens) > 1
        if token == latest:
            finish_waiting.set()
            if multiple_begins:
                assert stale_finish_returned.wait(5)
            assert release_finish.wait(5)
        real_finish(workspace, token, record, fact)
        if token != latest:
            stale_finish_returned.set()

    stale_page_returned = Event()

    def capture_local(workspace, **kwargs):
        page = real_local(workspace, **kwargs)
        if any(item.listing.monthly_rent_cny == 3500 for item in page.items):
            stale_page_returned.set()
        return page

    monkeypatch.setattr(service, "_begin", capture_begin)
    monkeypatch.setattr(service, "_finish", gate_latest_finish)
    monkeypatch.setattr(service, "local", capture_local)

    with ThreadPoolExecutor(max_workers=3) as pool:
        refresh_result = pool.submit(service.refresh, "default", [saved.id], force=True)
        try:
            assert fetch_started.wait(5)
            compare_result = pool.submit(
                service.compare, "default", [saved.id], force=True
            )
            assert joined.wait(5)

            # Source IO must not retain a candidate or database write lock.
            other_save = pool.submit(
                copy_context().run, listings.save_external_listing, offer(13)
            )
            other = other_save.result(5)
            assert other.monthly_rent_cny == 3500
            assert listings.list_listings([other.id], workspace_id="default")

            release_fetch.set()
            assert finish_waiting.wait(5)
            with token_lock:
                multiple_begins = len(tokens) > 1
            if multiple_begins:
                assert stale_finish_returned.wait(5)
                assert stale_page_returned.wait(5)
                assert refresh_result.done() or compare_result.done()
                early_pages = [
                    future.result(1)
                    for future in (refresh_result, compare_result)
                    if future.done()
                ]
                assert any(
                    item.listing.monthly_rent_cny == 3500
                    for page in early_pages
                    for item in page.items
                )
            else:
                assert not refresh_result.done() and not compare_result.done()
        finally:
            release_fetch.set()
            release_finish.set()

        refreshed = refresh_result.result(5).items[0]
        compared = compare_result.result(5).items[0]

    assert calls == [saved.id]
    assert refreshed.listing.monthly_rent_cny == 3800
    assert refreshed.classification == "excluded"
    assert compared.listing.monthly_rent_cny == 3800
    assert compared.classification == "excluded"


def test_external_comparison_verifies_independent_sources_concurrently(database):
    barrier = Barrier(2)

    def fetch(_):
        barrier.wait(timeout=5)
        return VerificationFact(status="not_found")

    service = CandidateFactsService(database, fetch)
    result = service.compare_external("default", [offer(10), offer(11)])
    assert result.total == 2
    assert all(item.verification.status == "not_found" for item in result.items)


def test_force_joins_inflight_and_source_identity_is_checked(database, monkeypatch):
    from concurrent.futures import Future

    joined, started, release = Event(), Event(), Event()

    class WaitingFuture(Future):
        def result(self, *args, **kwargs):
            joined.set()
            return super().result(*args, **kwargs)

    monkeypatch.setattr("app.rental.candidate_facts.Future", WaitingFuture)
    saved = listings.save_external_listing(offer(6))
    calls = []

    def fetch(item):
        calls.append(item.id)
        started.set()
        assert release.wait(5)
        wrong = item.model_copy(deep=True)
        wrong.external_source.reference = "different"
        wrong.external_source.snapshot_fallback = False
        return VerificationFact(status="verified", listing=wrong)

    service = CandidateFactsService(database, fetch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(service.refresh, "default", [saved.id], force=True)
        assert started.wait(5)
        second = pool.submit(service.refresh, "default", [saved.id], force=True)
        assert joined.wait(5)
        release.set()
        first.result(5)
        second.result(5)
    assert calls == [saved.id]
    assert service.local("default").items[0].verification.status == "unavailable"
    source = service.local("default").items[0].listing.external_source
    assert source is not None and source.reference == "ref6"


def test_commute_estimates_only_for_real_origins(database):
    from app.integrations.maps import DemoMap
    from app.rental.commute import Commute

    workspaces.update_workspace(
        "default", workspaces.WorkspaceUpdate(destination_address="示例园区")
    )
    addressed = offer(7)
    addressed.address = "示例路 7 号"
    listings.save_external_listing(addressed)
    listings.save_external_listing(offer(8))
    seen = []

    class Map(DemoMap):
        async def transit(self, origins, destination):
            seen.extend(origins)
            return {
                origin: Commute(
                    status="estimated", source="amap", duration_seconds=1800
                )
                for origin in origins
            }

    service = CandidateFactsService(
        database, lambda item: VerificationFact(status="not_found"), map_provider=Map()
    )
    result = service.compare("default", refresh=False)
    by_id = {item.listing.id: item for item in result.items}
    assert len(seen) == 1 and seen[0].address == "示例路 7 号"
    assert by_id["offer7"].commute["status"] == "estimated"
    assert by_id["offer7"].commute["duration_seconds"] == 1800
    assert by_id["offer8"].commute["status"] == "missing_origin"
    assert by_id["offer8"].commute["distance_meters"] is None
