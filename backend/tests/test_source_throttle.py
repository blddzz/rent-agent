import os
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from app.integrations import (
    browser_sources,
    listing_sources,
    source_throttle,
)
from app.integrations.cache import CachedRooms, ExternalListingCache
from app.integrations.listing_source_errors import ListingSourceError
from app.integrations.sources import DEFAULT_ADAPTERS
from app.integrations.sources.fang import FangAdapter
from app.rental.listings import ListingFilters


@pytest.fixture
def clock():
    class Clock:
        def __init__(self):
            self.now = 100.0
            self.sleeps = []

        def sleep(self, seconds):
            self.sleeps.append(seconds)
            self.now += seconds

    return Clock()


def test_pacing_does_not_block_another_provider_during_sleep(clock):
    def sleep(seconds):
        throttle.pace("beike", 1.5)
        clock.sleep(seconds)

    throttle = source_throttle.SourceThrottle(monotonic=lambda: clock.now, sleep=sleep)
    throttle.pace("fang", 1.5)
    throttle.pace("fang", 1.5)
    throttle.pace("beike", 1.5)
    throttle.pace("fang", 0)
    assert clock.sleeps == [1.5]


def test_cooldown_preserves_error_details_and_expires(clock):
    throttle = source_throttle.SourceThrottle(monotonic=lambda: clock.now)
    original = ListingSourceError(
        "source_verification_required", "需要验证。", 503, setup_command="manual-setup"
    )
    throttle.record_failure("anjuke", original, 45)
    throttle.record_failure(
        "beike", ListingSourceError("source_auth_required", "未登录", 401), 45
    )
    throttle.record_failure(
        "fang", ListingSourceError("source_unavailable", "离线", 502), 0
    )
    assert throttle.check_cooldown("beike") is None
    assert throttle.check_cooldown("fang") is None
    failure = throttle.check_cooldown("anjuke")
    assert failure is not original
    assert (failure.code, failure.status, failure.setup_command) == (
        original.code,
        original.status,
        original.setup_command,
    )
    assert str(original) in str(failure) and "45 秒" in str(failure)
    clock.now += 44.9
    assert "1 秒" in str(throttle.check_cooldown("anjuke"))
    clock.now += 0.1
    assert throttle.check_cooldown("anjuke") is None


@pytest.mark.parametrize("provider", ["fang", "anjuke"])
def test_cache_cooldown_and_manual_refresh_at_search_entry(provider, clock, tmp_path):
    config = listing_sources.ListingSourceSettings(
        _env_file=None,
        provider=provider,
        cookie_dir=str(tmp_path / "cookies"),
        profile_dir=str(tmp_path / "profiles"),
        min_interval_seconds=1.5,
        cooldown_seconds=45,
    )
    cache = ExternalListingCache()
    scheduled = []
    throttle = source_throttle.SourceThrottle(
        monotonic=lambda: clock.now, sleep=clock.sleep
    )
    filters = ListingFilters(city="杭州", max_monthly_rent_cny=3500, lease_months=6)
    starts = []
    upstream = None
    error = ListingSourceError("source_unavailable", "来源暂不可用。", 502)

    def response():
        starts.append(clock.now)
        if upstream:
            raise upstream
        return CachedRooms(fetched_at=datetime.now(UTC), listings=[])

    def fetch_browser(url, *, profile_dir, before_navigation, **kwargs):
        before_navigation()
        assert profile_dir == tmp_path / "profiles" / provider
        response()
        return url, "<main>暂无房源</main>"

    class FixtureFang(FangAdapter):
        def fetch_listings(self, city, url):
            return response()

    search = listing_sources.ListingSourceOrchestrator(
        adapters={"fang": FixtureFang()} if provider == "fang" else DEFAULT_ADAPTERS,
        settings_provider=lambda: config,
        cache=cache,
        throttle=throttle,
        submit_revalidation=scheduled.append,
        browser_fetch=fetch_browser,
    )

    assert search.search_external(filters).cache_status == "live"
    assert search.search_external(filters).cache_status == "hit"
    assert starts == [100.0] and not clock.sleeps
    code = browser_sources.CITY_CODES[filters.city]
    key = "r3500:" if provider == "fang" else ""
    old = cache.get_provider_listings(provider, code, key)
    stale = old.model_copy(
        update={
            "fetched_at": datetime.now(UTC) - timedelta(seconds=cache.ttl_seconds + 1)
        }
    )
    cache.set_provider_listings(provider, code, key, stale)

    upstream = error
    with pytest.raises(ListingSourceError, match="来源暂不可用") as first:
        search.search_external(filters, keyword="a")
    assert first.value is error
    for keyword in ("a", "b"):
        with pytest.raises(ListingSourceError, match="45 秒"):
            search.search_external(filters, keyword=keyword)
    result = search.search_external(filters)
    assert result.cache_status == "hit"
    assert result.source_statuses[0].stale and not result.revalidating
    assert not scheduled
    assert starts == [100.0, 101.5] and clock.sleeps == [1.5]

    clock.now += 5
    with pytest.raises(ListingSourceError, match="来源暂不可用"):
        search.search_external(filters, keyword="b", refresh=True)
    assert len(starts) == 3
    with pytest.raises(ListingSourceError, match="45 秒"):
        search.search_external(filters, keyword="b")
    upstream = None
    assert (
        search.search_external(filters, keyword="b", refresh=True).cache_status
        == "live"
    )
    assert throttle.check_cooldown(provider) is None
    assert search.search_external(filters, keyword="c").cache_status == "live"
    assert starts == [100.0, 101.5, 106.5, 108.0, 109.5]


def test_new_cookie_export_clears_an_existing_backend_cooldown(clock, tmp_path):
    config = listing_sources.ListingSourceSettings(
        _env_file=None, provider="anjuke", cookie_dir=str(tmp_path)
    )
    timestamp = 10_000_000_000
    throttle = source_throttle.SourceThrottle(
        monotonic=lambda: clock.now, time_ns=lambda: timestamp
    )
    calls = []

    def fetch(url, *, before_navigation, **kwargs):
        before_navigation()
        calls.append(url)
        return url, "<main>暂无房源</main>"

    search = listing_sources.ListingSourceOrchestrator(
        settings_provider=lambda: config,
        cache=ExternalListingCache(),
        throttle=throttle,
        browser_fetch=fetch,
    )
    filters = ListingFilters(city="杭州", max_monthly_rent_cny=3500, lease_months=6)

    # A separate CLI process writes another city's cookies without sharing throttle state.
    cli = browser_sources.PlatformConnectionManager(
        throttle=source_throttle.SourceThrottle()
    )
    cookie = cli.cookie_path(config.cookie_dir, "anjuke", "sh")
    credentials = [{"domain": ".anjuke.com", "name": "session", "value": "fixture"}]
    cli.save_cookies(cookie, credentials)
    os.utime(cookie, ns=(timestamp - 1, timestamp - 1))
    throttle.record_failure(
        "anjuke", ListingSourceError("source_unavailable", "离线", 502), 45
    )
    with pytest.raises(ListingSourceError, match="冷却"):
        search.search_external(filters)
    assert calls == []

    cli.save_cookies(cookie, credentials)
    assert cookie.stat().st_mtime_ns > timestamp
    assert search.search_external(filters).source_statuses[0].status == "ok"
    assert len(calls) == 1
    assert throttle.check_cooldown("anjuke") is None


@pytest.mark.parametrize("setting", ["min_interval_seconds", "cooldown_seconds"])
def test_duration_settings_reject_invalid_values(setting):
    for value in (-0.5, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            listing_sources.ListingSourceSettings(_env_file=None, **{setting: value})
