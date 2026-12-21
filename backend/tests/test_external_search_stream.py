import json
from datetime import UTC, datetime
from threading import Event
from urllib.parse import urlencode

import pytest
from fastapi.testclient import TestClient

from app.integrations import listing_sources as source
from app.integrations.maps import MAX_TRANSIT_ITEMS, DemoMap
from app.integrations.platform_connection import CITY_CODES
from app.integrations.sources.base import SourceMetadata
from app.main import app
from app.rental.commute import (
    Coordinates,
    MapDestinationPoint,
    MapListingPoint,
    MapResolveResult,
)
from app.rental.listings import ExternalSource, Listing

SEARCH = "/api/listings/external/search"
FILTERS = {"city": "杭州", "max_monthly_rent_cny": 3000, "lease_months": 6}
FETCHED = datetime(2026, 1, 1, 8, tzinfo=UTC)


def _events(body):
    events = []
    for frame in body.removesuffix("\n\n").split("\n\n"):
        event, data = frame.splitlines()
        assert event.startswith("event: ") and data.startswith("data: ")
        events.append(
            (event.removeprefix("event: "), json.loads(data.removeprefix("data: ")))
        )
    return events


def _listing(identifier, rent, lease):
    return Listing(
        id=identifier,
        title=identifier,
        city="杭州",
        monthly_rent_cny=rent,
        min_lease_months=lease,
        source_kind="external",
        source_name="fixture",
        snapshot_date=FETCHED.date(),
    )


class FixtureAdapter(SourceMetadata):
    city_codes = CITY_CODES

    def __init__(self, provider, fetch, fetch_page):
        self.provider = provider
        self.label = source.LABELS[provider]
        self.fetch = fetch
        self.fetch_page = fetch_page

    def fetch_snapshot(self, filters, *, refresh, keyword, page, context):
        if self.fetch_page:
            return self.fetch_page(keyword, page)
        return self.fetch(self.provider, filters, refresh, keyword)


def install_orchestrator(
    monkeypatch, providers, fetch=None, *, fetch_page=None, map_provider=None
):
    config = source.ListingSourceSettings(
        _env_file=None, provider=",".join(providers) or "disabled"
    )
    orchestrator = source.ListingSourceOrchestrator(
        adapters={
            provider: FixtureAdapter(provider, fetch, fetch_page)
            for provider in providers
        },
        settings_provider=lambda: config,
        map_provider=map_provider or DemoMap(),
    )
    monkeypatch.setattr(source, "get_listing_source_orchestrator", lambda: orchestrator)
    return orchestrator


def test_unresolved_destination_requires_district_in_http_and_sse(monkeypatch):
    calls = []

    def unexpected_fetch(*args):
        calls.append(args)
        return source.ProviderSnapshot([])

    install_orchestrator(monkeypatch, ["guanyu"], unexpected_fetch)
    with TestClient(app) as client:
        params = FILTERS | {"destination_address": "无名办公点甲乙"}
        regular = client.get(SEARCH, params=params)
        stream = client.get(f"{SEARCH}/stream", params=params)

    assert regular.status_code == 200, regular.text
    result = regular.json()
    assert result["district_search"]["mode"] == "district_confirmation_required"
    assert "上城区" in result["district_search"]["available_districts"]
    assert "浦东新区" not in result["district_search"]["available_districts"]
    assert result["matches"] == result["pending_confirmation"] == []
    events = _events(stream.text)
    assert [name for name, _ in events] == ["started", "completed"]
    assert events[-1][1] == result
    assert not calls


@pytest.mark.parametrize("use_override", [False, True])
def test_citywide_override_and_legacy_search_keep_citywide_rent_order(
    monkeypatch, use_override
):
    calls = []

    def fetch(keyword, page):
        calls.append((keyword, page))
        return source.ProviderSnapshot(
            [_offer("costly", 2800, 6), _offer("cheap", 900, 6)]
        )

    install_orchestrator(monkeypatch, ["guanyu"], fetch_page=fetch)
    params = FILTERS
    if use_override:
        params = params | {
            "skip_district_priority": True,
            "destination_address": "无名办公点甲乙",
        }
    with TestClient(app) as client:
        response = client.get(SEARCH, params=params)
        stream = client.get(f"{SEARCH}/stream", params=params)

    assert response.status_code == 200, response.text
    result = response.json()
    assert _events(stream.text)[-1] == ("completed", result)
    assert calls == [(None, 1)] * 2
    assert [item["id"] for item in result["matches"]] == ["cheap", "costly"]
    if use_override:
        assert result["district_search"]["mode"] == "citywide_override"
        assert result["district_search"]["sort_basis"] == "rent"
        assert not result["district_search"]["used_city_fallback"]
    else:
        assert "district_search" not in result
        assert all(
            "match_tier" not in item["external_source"] for item in result["matches"]
        )


def _offer(identifier, rent, lease, district=None):
    listing = _listing(identifier, rent, lease)
    listing.district = district
    listing.external_source = ExternalSource(
        provider="guanyu",
        reference=identifier,
        url=f"https://www.iguanyu.com/{identifier}",
        queried_at=FETCHED,
        rent_from_cny=rent,
        rent_to_cny=rent,
    )
    return listing


@pytest.mark.parametrize(
    ("mode", "destination", "search_params"),
    [
        ("citywide_override", "杭州东站", {"skip_district_priority": True}),
        ("cross_district_keyword", "杭州东站", {"keyword": "滨江"}),
        ("keyword_direct", "无名办公点甲乙", {"keyword": "滨江"}),
    ],
)
@pytest.mark.parametrize("precision", ["exact", "district_approx"])
def test_direct_search_adds_bounded_map_snapshots_to_http_and_completed_sse(
    monkeypatch, mode, destination, search_params, precision
):
    batches = []

    class OfflineMap(DemoMap):
        async def resolve_map(self, items, place):
            assert place.address == destination
            batches.append([item.id for item in items])
            return MapResolveResult(
                mode="amap",
                destination=MapDestinationPoint(
                    **place.model_dump(), precision=precision
                ),
                items=[
                    MapListingPoint(
                        **item.model_dump(),
                        precision="exact",
                        straight_distance_meters=1200,
                        transit_distance_meters=1500,
                        duration_seconds=600,
                        commute_status="estimated",
                        source="amap",
                    )
                    for item in items
                ],
            )

    offers = [
        _offer(f"offer-{index}", 2000 + index, 6 if index else None, "滨江区")
        for index in range(MAX_TRANSIT_ITEMS + 2)
    ]
    install_orchestrator(
        monkeypatch,
        ["guanyu"],
        fetch_page=lambda *_: source.ProviderSnapshot(list(reversed(offers))),
        map_provider=OfflineMap(),
    )
    params = FILTERS | {"destination_address": destination} | search_params
    with TestClient(app) as client:
        response = client.get(SEARCH, params=params)
        stream = client.get(f"{SEARCH}/stream", params=params)

    assert response.status_code == stream.status_code == 200
    result = response.json()
    assert _events(stream.text)[-1] == ("completed", result)
    assert result["district_search"]["mode"] == mode
    assert result["district_search"]["sort_basis"] == "rent"
    assert [item["id"] for item in result["matches"]] == [
        offer.id for offer in offers[1:]
    ]
    assert batches == [[offer.id for offer in offers[:MAX_TRANSIT_ITEMS]]] * 2
    [pending] = result["pending_confirmation"]
    ordered = [pending, *result["matches"]]
    for index, item in enumerate(ordered):
        metrics = item["external_source"]
        if index < MAX_TRANSIT_ITEMS:
            assert metrics["coord_precision"] == "exact"
        else:
            assert "coord_precision" not in metrics
        if precision == "exact" and index < MAX_TRANSIT_ITEMS:
            assert metrics["distance_meters"] == 1200
            assert metrics["transit_duration_seconds"] == 600
            assert metrics["commute_status"] == "estimated"
        else:
            assert "distance_meters" not in metrics
            assert "transit_duration_seconds" not in metrics
            assert "commute_status" not in metrics


@pytest.mark.parametrize("target_count", [3, 12])
def test_broad_search_counts_unique_valid_offers_and_exhausts_neighbors_before_city(
    monkeypatch, target_count
):
    calls = []
    company = _offer("company", 2900, 6)
    offers = {
        "上城区": [company, _offer("over_budget", 3500, 6)],
        "西湖区": [company, _offer("pending", 2000, None)],
        "滨江区": [_offer("wrong_lease", 1000, 12)],
        "拱墅区": [_offer("third", 1200, 6)],
        None: [_offer("city", 800, 6)],
    }

    def search(provider, filters, refresh, keyword):
        calls.append(keyword)
        return source.ProviderSnapshot(offers.get(keyword, []))

    install_orchestrator(monkeypatch, ["guanyu"], search)
    params = FILTERS | {
        "destination_address": "杭州东站",
        "target_count": target_count,
    }
    with TestClient(app) as client:
        regular = client.get(SEARCH, params=params)
        assert regular.status_code == 200, regular.text
        result = regular.json()
        stream = client.get(f"{SEARCH}/stream", params=params)

    districts = ["上城区", "西湖区", "滨江区", "拱墅区"]
    if target_count == 12:
        districts += ["萧山区", "临平区", "钱塘区"]
    fallback = target_count == 12
    assert calls == (districts + ([None] if fallback else [])) * 2
    assert result["district_search"] == {
        "mode": "district_priority",
        "destination_address": "杭州东站",
        "company_district": "上城区",
        "adjacent_districts": districts[1:],
        "used_city_fallback": fallback,
        "sort_basis": "district_then_rent",
        "available_districts": [],
        "effective_districts": districts,
    }
    assert [item["id"] for item in result["matches"]] == [
        "company",
        "third",
        *(["city"] if fallback else []),
    ]
    assert result["matches"][0]["external_source"]["match_tier"] == "company_district"
    assert result["matches"][1]["external_source"]["match_tier"] == "adjacent_district"
    assert (
        result["pending_confirmation"][0]["external_source"]["matched_keyword"]
        == "西湖区"
    )
    if fallback:
        assert result["matches"][-1]["external_source"]["match_tier"] == "city_fallback"
    events = _events(stream.text)
    assert [name for name, _ in events] == ["started", "source", "completed"]
    assert events[1][1]["district_search"] == result["district_search"]
    assert events[-1][1] == result


@pytest.mark.parametrize(
    ("keyword", "direct_count", "expected_mode", "expected_queries"),
    [
        ("杭州东站", 1, "district_priority", ["杭州东站", "上城区", "西湖区"]),
        ("杭州东站", 3, "keyword_direct", ["杭州东站"]),
        ("西兴地铁站", 1, "cross_district_keyword", ["西兴地铁站"]),
        ("滨江", 1, "cross_district_keyword", ["滨江"]),
    ],
)
def test_keyword_intent_preserves_direct_hits_and_protects_explicit_cross_district(
    monkeypatch, keyword, direct_count, expected_mode, expected_queries
):
    calls = []
    direct = [_offer(f"direct-{index}", 2800, 6) for index in range(direct_count)]

    def search(provider, filters, refresh, actual_keyword):
        calls.append(actual_keyword)
        records = {
            keyword: direct,
            "上城区": direct[:1] + [_offer("company", 2400, 6)],
            "西湖区": [_offer("adjacent", 2000, 6)],
        }
        return source.ProviderSnapshot(records[actual_keyword])

    install_orchestrator(monkeypatch, ["guanyu"], search)
    params = FILTERS | {
        "destination_address": "上城区杭州东站",
        "keyword": keyword,
        "target_count": 3,
    }
    with TestClient(app) as client:
        response = client.get(SEARCH, params=params)
        stream = client.get(f"{SEARCH}/stream", params=params)

    assert response.status_code == 200, response.text
    result = response.json()
    assert calls == expected_queries * 2
    assert result["district_search"]["mode"] == expected_mode
    assert result["district_search"]["company_district"] == "上城区"
    assert [item["id"] for item in result["matches"][:direct_count]] == [
        item.id for item in direct
    ]
    for item in result["matches"][:direct_count]:
        assert item["external_source"]["match_tier"] == "keyword_direct"
        assert item["external_source"]["matched_keyword"] == keyword
    assert _events(stream.text)[-1] == ("completed", result)


@pytest.mark.parametrize("pass_explicit_scope", [True, False])
def test_next_page_uses_already_active_districts_even_when_company_fills_it(
    monkeypatch, pass_explicit_scope
):
    calls = []
    shared = _offer("shared", 2900, 6)
    offers = {
        ("上城区", 1): [shared],
        ("西湖区", 1): [_offer("west-first", 2600, 6)],
        ("上城区", 2): [shared, _offer("company-next", 2800, 6)],
        ("西湖区", 2): [shared, _offer("west-next", 2700, 6)],
    }

    def fetch(keyword, page):
        calls.append((keyword, page))
        return source.ProviderSnapshot(offers.get((keyword, page), []))

    install_orchestrator(monkeypatch, ["guanyu"], fetch_page=fetch)
    params = FILTERS | {"target_district": "上城", "target_count": 2}
    with TestClient(app) as client:
        first = client.get(SEARCH, params=params).json()
        districts = first["district_search"]["effective_districts"]
        assert districts == ["上城区", "西湖区"]
        calls.clear()
        next_params = params | {"page": 2}
        if pass_explicit_scope:
            next_params["effective_districts"] = districts
        response = client.get(SEARCH, params=next_params)
        stream = client.get(f"{SEARCH}/stream", params=next_params)

    assert response.status_code == 200, response.text
    result = response.json()
    assert _events(stream.text)[-1] == ("completed", result)
    assert result["district_search"]["effective_districts"] == districts
    assert [keyword for keyword, page in calls if page == 2] == districts * 2
    if pass_explicit_scope:
        assert all(page == 2 for _, page in calls)
    assert [item["id"] for item in result["matches"]].count("shared") == 1
    assert result["matches"][-1]["id"] == "west-next"
    assert result["matches"][-1]["external_source"]["matched_keyword"] == "西湖区"


@pytest.mark.parametrize("metric", ["coordinates", "commute", "approximate"])
def test_core_commute_sort_uses_real_metrics_and_keeps_fallback_last(
    monkeypatch, metric
):
    class OfflineMap(DemoMap):
        async def resolve_map(self, items, destination):
            coords = {"company": 120.20, "neighbor": 120.17, "fallback": 120.16}
            duration = {"company": 1600, "neighbor": 600, "fallback": 60}
            return MapResolveResult(
                mode="amap" if metric != "approximate" else "demo",
                destination=MapDestinationPoint(
                    city=destination.city,
                    address=destination.address,
                    coords=Coordinates(lng=120.16, lat=30.25),
                    precision="district_approx" if metric == "approximate" else "exact",
                ),
                items=[
                    MapListingPoint(
                        id=item.id,
                        title=item.title,
                        city=item.city,
                        coords=Coordinates(lng=coords[item.id], lat=30.25),
                        precision="district_approx"
                        if metric == "approximate"
                        else "exact",
                        commute_status="estimated"
                        if metric != "coordinates"
                        else "route_not_found",
                        duration_seconds=duration[item.id]
                        if metric != "coordinates"
                        else None,
                    )
                    for item in items
                ],
            )

    offers = {
        "上城区": [_offer("company", 2900, 6, "上城区")],
        "西湖区": [_offer("neighbor", 2500, 6, "西湖区")],
        None: [_offer("fallback", 1000, 6, "余杭区")],
    }
    install_orchestrator(
        monkeypatch,
        ["guanyu"],
        fetch_page=lambda keyword, _: source.ProviderSnapshot(offers.get(keyword, [])),
        map_provider=OfflineMap(),
    )
    with TestClient(app) as client:
        params = FILTERS | {"destination_address": "杭州东站"}
        regular = client.get(SEARCH, params=params)
        stream = client.get(f"{SEARCH}/stream", params=params)
    result = regular.json()
    assert _events(stream.text)[-1] == ("completed", result)
    assert result["district_search"]["used_city_fallback"] is True
    matches = result["matches"]
    metrics = matches[0]["external_source"]
    if metric == "approximate":
        assert [item["id"] for item in matches] == ["company", "neighbor", "fallback"]
        assert result["district_search"]["sort_basis"] == "district_then_rent"
        assert metrics["coord_precision"] == "district_approx"
        assert "distance_meters" not in metrics
        assert "transit_duration_seconds" not in metrics
    else:
        assert [item["id"] for item in matches] == ["neighbor", "company", "fallback"]
        assert result["district_search"]["sort_basis"] == "distance_commute"
        assert metrics["coord_precision"] == "exact"
        assert 900 < metrics["distance_meters"] < 1000
        assert metrics.get("transit_duration_seconds") == (
            600 if metric == "commute" else None
        )


def test_map_enrichment_batch_is_bounded_across_districts(monkeypatch):
    batches = []

    class OfflineMap(DemoMap):
        async def resolve_map(self, items, destination):
            batches.append(items)
            return MapResolveResult(mode="amap")

    offers = {
        "上城区": [_offer(f"company-{i}", 2500, 6) for i in range(11)],
        "西湖区": [_offer("neighbor", 2500, 6)],
    }
    search = install_orchestrator(
        monkeypatch,
        ["guanyu"],
        fetch_page=lambda keyword, _: source.ProviderSnapshot(offers.get(keyword, [])),
        map_provider=OfflineMap(),
    )
    result = search.search(
        source.ExternalSearchQuery(**FILTERS, destination_address="杭州东站")
    )
    assert len(result.matches) == 12
    (batch,) = batches
    assert len(batch) <= 8
    assert "neighbor" in {item.id for item in batch}


@pytest.mark.anyio
async def test_fast_source_is_sent_before_an_earlier_requested_slow_source(monkeypatch):
    fast_sent = Event()

    def search(provider, filters, refresh, keyword):
        assert refresh and keyword == "西湖" and filters.model_dump() == FILTERS
        if provider == "anjuke":
            assert fast_sent.wait(5), "fast provider event was buffered"
            return source.ProviderSnapshot([_listing("anjuke", 1000, 6)])
        assert provider == "guanyu"
        return source.ProviderSnapshot(
            [
                _listing("guanyu", 2000, 3),
                _listing("expensive", 4000, None),
                _listing("unknown", 2100, None),
            ],
            stale=True,
            revalidating=True,
            updated_at=FETCHED,
        )

    install_orchestrator(monkeypatch, ["anjuke", "guanyu"], search)
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": f"{SEARCH}/stream",
        "query_string": urlencode(
            FILTERS
            | {"providers": "anjuke,guanyu", "keyword": " 西湖 ", "refresh": "true"}
        ).encode(),
        "headers": [],
    }
    headers = {}
    events = []

    async def send(message):
        if message["type"] == "http.response.start":
            assert message["status"] == 200
            headers.update(message["headers"])
        elif message.get("body"):
            (frame,) = _events(message["body"].decode())
            events.append(frame)
            if frame[0] == "source" and frame[1]["provider"] == "guanyu":
                fast_sent.set()

    async def receive():
        return {"type": "http.request"}

    await app(scope, receive, send)

    assert headers[b"content-type"].startswith(b"text/event-stream")
    assert headers[b"cache-control"] == b"no-store, no-transform"
    assert headers[b"x-accel-buffering"] == b"no"
    assert [event for event, _ in events] == [
        "started",
        "source",
        "source",
        "completed",
    ]
    assert events[0][1] == {
        "city": "杭州",
        "providers": ["anjuke", "guanyu"],
        "keyword": "西湖",
    }
    fast, slow, merged = [payload for _, payload in events[1:]]
    assert [fast["provider"], slow["provider"]] == ["guanyu", "anjuke"]
    assert [item["id"] for item in fast["matches"]] == ["guanyu"]
    assert [item["id"] for item in fast["pending_confirmation"]] == ["unknown"]
    assert fast["status"]["stale"] and fast["status"]["revalidating"]
    assert datetime.fromisoformat(fast["status"]["updated_at"]) == FETCHED
    assert [item["id"] for item in merged["matches"]] == ["anjuke", "guanyu"]
    assert [item["provider"] for item in merged["source_statuses"]] == [
        "anjuke",
        "guanyu",
    ]
    assert merged["revalidating"]


@pytest.mark.parametrize("all_failed", [False, True])
def test_stream_reports_provider_failures_and_matches_json_result(
    monkeypatch, all_failed
):
    setup = "uv run --locked python -m app.integrations.setup_cookies --provider beike --city 杭州"

    def search(provider, filters, refresh, keyword):
        if provider == "beike":
            raise source.ListingSourceError(
                "source_auth_required", "请登录。", 401, setup_command=setup
            )
        if all_failed:
            raise source.ListingSourceError("source_unavailable", "暂不可用。", 502)
        return source.ProviderSnapshot(
            [_listing("anjuke", 2000, 6)], updated_at=FETCHED
        )

    install_orchestrator(monkeypatch, ["anjuke", "beike"], search)
    params = FILTERS | {"providers": ["anjuke", "beike"]}
    with TestClient(app) as client:
        response = client.get(f"{SEARCH}/stream", params=params)
        regular = client.get(SEARCH, params=params)

    assert response.status_code == 200
    events = _events(response.text)
    assert [event for event, _ in events[:3]] == ["started", "source", "source"]
    result = {payload["provider"]: payload for _, payload in events[1:3]}
    assert result["beike"]["status"]["setup_command"] == setup
    assert result["beike"]["status"]["status"] == "auth_required"
    assert result["beike"]["partial"] and not result["beike"]["matches"]
    if all_failed:
        assert events[3] == (
            "error",
            {
                "code": "source_auth_required",
                "message": "请登录。",
                "status": 401,
                "setup_command": setup,
            },
        )
        assert regular.status_code == 401
    else:
        assert events[3] == ("completed", regular.json())
        assert events[3][1]["partial"] and not events[3][1]["revalidating"]


@pytest.mark.parametrize(
    ("lower_code", "higher_code", "higher_status"),
    [
        ("source_auth_required", "source_verification_required", 503),
        ("source_unavailable", "source_auth_required", 401),
        ("source_city_unsupported", "source_unavailable", 502),
        ("source_disabled", "source_city_unsupported", 422),
    ],
)
def test_all_failed_stream_chooses_the_highest_priority_error(
    monkeypatch, lower_code, higher_code, higher_status
):
    def search(provider, filters, refresh, keyword):
        if provider == "anjuke":
            raise source.ListingSourceError(lower_code, "first source", 503)
        raise source.ListingSourceError(higher_code, "second source", higher_status)

    install_orchestrator(monkeypatch, ["anjuke", "guanyu"], search)
    params = FILTERS | {"providers": ["anjuke", "guanyu"]}
    with TestClient(app) as client:
        streamed = client.get(f"{SEARCH}/stream", params=params)
        regular = client.get(SEARCH, params=params)

    assert streamed.status_code == 200
    events = _events(streamed.text)
    assert [name for name, _ in events] == ["started", "source", "source", "error"]
    assert events[-1][1] == {
        "code": higher_code,
        "message": "second source",
        "status": higher_status,
        "setup_command": None,
    }
    assert regular.status_code == higher_status
    assert regular.json()["detail"]["code"] == higher_code


@pytest.mark.parametrize(
    ("query", "code", "status"),
    [
        (FILTERS, "source_disabled", 503),
        ({}, "invalid_request", 422),
        (FILTERS | {"providers": "unknown"}, "invalid_request", 422),
    ],
)
def test_stream_validation_and_disabled_errors_use_sse(
    monkeypatch, query, code, status
):
    install_orchestrator(monkeypatch, [])
    with TestClient(app) as client:
        response = client.get(f"{SEARCH}/stream", params=query)
    assert response.status_code == 200
    assert response.headers["Content-Type"].startswith("text/event-stream")
    ((event, error),) = _events(response.text)
    assert event == "error"
    assert error == {
        "code": code,
        "status": status,
        "message": error["message"],
        "setup_command": None,
    }
    assert error["message"]
