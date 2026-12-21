from contextlib import nullcontext
from datetime import UTC, datetime
from typing import cast

import httpx
from pydantic import HttpUrl

from app.integrations.cache import CachedListings
from app.integrations.listing_source_errors import ListingSourceError
from app.integrations.sources.base import AdapterContext
from app.integrations.sources.fang import FangAdapter
from app.integrations.sources.guanyu import (
    GuanyuAdapter,
    guanyu_detail_url,
    source_page,
)
from app.rental_agent import candidate_setup
from tests.test_v2_candidate_facts import offer


def test_identity_lookup_precedes_budget_and_checks_url(monkeypatch):
    original = offer(12)
    assert original.external_source is not None
    original.external_source.provider = "fang"
    original.external_source.matched_keyword = "旧商圈"
    fresh = original.model_copy(deep=True)
    assert fresh.external_source is not None
    fresh.monthly_rent_cny = 3800
    fresh.external_source.rent_from_cny = 3800
    fresh.external_source.rent_to_cny = 3800
    fresh.external_source.snapshot_fallback = False
    wrong = fresh.model_copy(deep=True)
    assert wrong.external_source is not None

    wrong.external_source.url = HttpUrl("https://example.invalid/other")
    requests = []
    adapter = FangAdapter()

    def load(request, context, cache, **kwargs):
        requests.append(request)
        return CachedListings(
            fetched_at=datetime.now(UTC),
            listings=[wrong] if request.page == 1 else [fresh],
        ), False

    class Context:
        def get_cache(self):
            return None

    monkeypatch.setattr(adapter, "_load", load)
    result = adapter.lookup_identity(original, context=cast(AdapterContext, Context()))
    assert result is not None
    assert result.monthly_rent_cny == 3800
    assert [r.page for r in requests] == [1, 2]
    assert requests[0].filters.max_monthly_rent_cny > 3800
    assert requests[0].keyword is None


def test_timeout_and_missing_do_not_mean_off_market(monkeypatch):
    class Source:
        error = None

        def lookup_candidate(self, record):
            if self.error:
                raise self.error
            return None

    source = Source()
    monkeypatch.setattr(
        candidate_setup, "get_listing_source_orchestrator", lambda: source
    )
    assert candidate_setup.fetch_candidate_fact(offer(1)).status == "not_found"
    try:
        try:
            raise httpx.ReadTimeout("offline")
        except httpx.ReadTimeout as error:
            raise ListingSourceError("source_unavailable", "离线", 502) from error
    except ListingSourceError as error:
        source.error = error
    assert candidate_setup.fetch_candidate_fact(offer(1)).status == "timeout"
    source.error = ListingSourceError("source_unavailable", "离线", 502)
    assert candidate_setup.fetch_candidate_fact(offer(1)).status == "unavailable"
    source.error = ListingSourceError("source_offer_off_market", "来源明确下架", 409)
    assert candidate_setup.fetch_candidate_fact(offer(1)).status == "off_market"


def test_guanyu_timeout_survives_source_error_translation():
    def timeout(request):
        raise httpx.ReadTimeout("offline", request=request)

    with httpx.Client(transport=httpx.MockTransport(timeout)) as client:
        try:
            source_page(client, "https://example.invalid/project")
        except ListingSourceError as error:
            assert candidate_setup._is_timeout(error)
        else:
            raise AssertionError("expected a source error")


def test_only_explicit_gone_at_verified_project_is_off_market():
    def gone(request):
        return httpx.Response(410, request=request)

    with httpx.Client(transport=httpx.MockTransport(gone)) as client:
        try:
            source_page(
                client, "https://example.invalid/project", verified_project=True
            )
        except ListingSourceError as error:
            assert error.code == "source_offer_off_market"
        else:
            raise AssertionError("expected a source error")
        try:
            source_page(client, "https://example.invalid/list")
        except ListingSourceError as error:
            assert error.code == "source_unavailable"


def test_guanyu_verifies_project_identity_before_reporting_removal():
    record = offer(1)
    assert record.external_source is not None
    record.external_source.reference = "123.456"
    record.external_source.url = HttpUrl(guanyu_detail_url("杭州") + "123")

    class Context:
        def lock(self, _url):
            return nullcontext()

        def outbound_fetch(self, *_args, **_kwargs):
            return nullcontext()

    adapter = GuanyuAdapter(
        transport=httpx.MockTransport(lambda request: httpx.Response(410))
    )
    try:
        adapter.lookup_identity(record, context=cast(AdapterContext, Context()))
    except ListingSourceError as error:
        assert error.code == "source_offer_off_market"
    else:
        raise AssertionError("expected explicit removal")
    record.external_source.url = HttpUrl("https://example.invalid/other")
    try:
        adapter.lookup_identity(record, context=cast(AdapterContext, Context()))
    except ListingSourceError as error:
        assert error.code == "source_unavailable"
    else:
        raise AssertionError("expected identity mismatch")
