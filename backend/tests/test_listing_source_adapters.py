import json
from contextlib import nullcontext
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from urllib.parse import quote
from uuid import NAMESPACE_URL, uuid5

import httpx
import pytest

from app.integrations import listing_sources as source
from app.integrations.cache import (
    CachedListings,
    ExternalListingCache,
    MemoryCacheStore,
)
from app.integrations.listing_source_errors import ListingSourceError
from app.integrations.sources import BROWSER_ADAPTERS, DEFAULT_ADAPTERS
from app.integrations.sources.base import (
    AdapterContext,
    BrowserConnection,
    DistrictPriority,
    OfferSelection,
)
from app.integrations.sources.fang import FangAdapter
from app.integrations.sources.guanyu import (
    PROJECT_LIMIT,
    CachedProjects,
    GuanyuAdapter,
    guanyu_detail_url,
    guanyu_list_url,
)
from app.integrations.sources.lianjia import LianjiaAdapter
from app.integrations.sources.wellcee import WellceeAdapter
from app.rental.listings import ListingFilters

NOW = datetime(2026, 12, 1, tzinfo=UTC)
FILTERS = ListingFilters(city="苏州", max_monthly_rent_cny=3500, lease_months=6)
KEYWORD = "园区 / 近地铁"

FANG_CARD = """
<dl class="list">
  <p class="title"><a href="/suzhou/chuzu/test2.htm">园区住房</a></p>
  <p class="font15">1室1厅 40㎡</p>
  <div class="moreInfo"><span class="price">2300元/月</span></div>
</dl>
"""
WELLCEE_CARD = """
<a href="/rent-apartment/1001"><strong>2200 RMB/月</strong><span>工业园区</span>
<span>Near Metro</span></a>
"""
ANJUKE_CARD = """
<div class="zu-itemmod">
  <h3><a href="/fangyuan/12345.htm">安居客房源</a></h3>
  <div class="price">2400元/月</div><div class="details-item">1室1厅 42㎡</div>
</div>
"""
LIANJIA_CARD = """
<div class="content__list--item">
  <p class="content__list--item--title"><a href="/zufang/R123.html">园区一居</a></p>
  <p class="content__list--item--des"><a>虎丘区</a><a>狮山</a> / 40㎡ / 1室1厅</p>
  <span class="content__list--item-price">2200元/月</span>
</div>
"""


@pytest.fixture
def cache():
    return ExternalListingCache()


@pytest.fixture
def context(tmp_path, cache):
    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected browser call")

    def browser_load(provider, url, read, load, *, manual_retry):
        hit = read()
        return (hit, True) if hit is not None else (load(), False)

    return AdapterContext(
        get_cache=lambda: cache,
        lock=lambda _: nullcontext(),
        outbound_fetch=lambda *args, **kwargs: nullcontext(lambda: None),
        cache_hit=lambda *args: (False, False),
        cooldown=lambda _: None,
        browser_load=browser_load,
        connections=BrowserConnection(
            cookie_dir=str(tmp_path),
            profile_dir=None,
            require_available=lambda *_: None,
            fetch_page=unexpected,
        ),
    )


def test_default_registry_order_and_policies():
    assert list(DEFAULT_ADAPTERS) == [
        "guanyu",
        "fang",
        "wellcee",
        "anjuke",
        "beike",
        "lianjia",
    ]
    assert [
        name for name, adapter in DEFAULT_ADAPTERS.items() if adapter.requires_cookie
    ] == ["beike"]
    assert [
        name for name, adapter in DEFAULT_ADAPTERS.items() if adapter.auth_supported
    ] == ["anjuke", "beike", "lianjia"]
    assert {
        name: adapter.city_codes["苏州"] for name, adapter in DEFAULT_ADAPTERS.items()
    } == {
        "guanyu": "sz1",
        "fang": "suzhou",
        "wellcee": "suzhou",
        "anjuke": "su",
        "beike": "su",
        "lianjia": "su",
    }
    assert all(
        set(adapter.supported_cities) == set(DEFAULT_ADAPTERS["fang"].supported_cities)
        for adapter in DEFAULT_ADAPTERS.values()
    )
    assert DEFAULT_ADAPTERS["guanyu"].pagination == "project_batches"
    assert DEFAULT_ADAPTERS["wellcee"].pagination == "first_page"
    assert (
        DEFAULT_ADAPTERS["guanyu"].keyword_strategy
        == DEFAULT_ADAPTERS["wellcee"].keyword_strategy
        == "client"
    )
    assert all(
        DEFAULT_ADAPTERS[provider].pagination
        == DEFAULT_ADAPTERS[provider].keyword_strategy
        == "server"
        for provider in ("fang", "anjuke", "beike", "lianjia")
    )


@pytest.mark.parametrize(
    ("provider", "raw_key", "suffix"),
    [
        ("fang", f"r3500:{KEYWORD}", ":p2"),
        ("wellcee", "", ""),
        ("anjuke", KEYWORD, ":p2"),
        ("beike", KEYWORD, ":p2"),
        ("lianjia", KEYWORD, ":p2"),
    ],
)
def test_adapter_cache_keys_match_existing_provider_keys(provider, raw_key, suffix):
    adapter = DEFAULT_ADAPTERS[provider]
    key = adapter.build_cache_key(FILTERS, keyword=KEYWORD, page=2)
    assert (
        key
        == f"rent_agent:{provider}:listings:su:{sha256(raw_key.encode()).hexdigest()}{suffix}"
    )


def test_fang_builds_server_query_and_resolves_latest_cached_offer(context, cache):
    calls = []

    def handle(request):
        calls.append(str(request.url))
        return httpx.Response(200, text=FANG_CARD)

    adapter = FangAdapter(transport=httpx.MockTransport(handle))
    snapshot = adapter.fetch_snapshot(FILTERS, keyword=KEYWORD, page=2, context=context)
    expected = (
        f"https://zu.fang.com/suzhou/house/c20-d23500-i32-kw{quote(KEYWORD, safe='')}/"
    )
    assert calls == [expected]
    [listing] = snapshot.records
    assert listing.external_source.reference == "test2"
    detail = "https://zu.fang.com/suzhou/chuzu/test2.htm"
    assert str(listing.external_source.url) == detail
    assert listing.id == uuid5(NAMESPACE_URL, f"fang:{detail}").hex

    # An older cached page must lose even when it is the selected page.
    cache.set_provider_listings(
        "fang",
        "su",
        f"r3500:{KEYWORD}",
        CachedListings(
            fetched_at=listing.external_source.queried_at - timedelta(seconds=1),
            listings=[listing.model_copy(update={"title": "旧报价"})],
        ),
        page=3,
    )
    selection = OfferSelection(
        **FILTERS.model_dump(),
        provider="fang",
        reference="test2",
        keyword=KEYWORD,
        page=3,
    )
    assert adapter.resolve_offer(selection, context=context) == listing
    assert calls == [expected]


@pytest.mark.parametrize("matched_keyword", ["工业园区", None])
def test_resolve_external_uses_matched_keyword_and_page_instead_of_original_input(
    cache, matched_keyword
):
    calls = []

    def handle(request):
        calls.append(request.url.path)
        return httpx.Response(200, text=FANG_CARD)

    adapter = FangAdapter(transport=httpx.MockTransport(handle))
    config = source.ListingSourceSettings(provider="fang", _env_file=None)
    search = source.ListingSourceOrchestrator(
        adapters={"fang": adapter},
        cache=cache,
        settings_provider=lambda: config,
    )
    selection = source.ExternalSave(
        **FILTERS.model_dump(),
        provider="fang",
        reference="test2",
        keyword=KEYWORD,
        matched_keyword=matched_keyword,
        page=2,
        refresh=True,
    )
    listing = search.resolve_external(selection)
    (path,) = calls
    assert "-i32" in path
    if matched_keyword is None:
        assert "-kw" not in path
    else:
        assert path.endswith(f"-kw{matched_keyword}/")
    assert listing.external_source.matched_keyword == matched_keyword

    calls.clear()
    assert (
        search.resolve_external(selection.model_copy(update={"refresh": False}))
        == listing
    )
    assert not calls


def test_fang_rejects_redirect_outside_listing_location(context):
    def handle(request):
        if request.url.host == "zu.fang.com":
            return httpx.Response(
                302, headers={"Location": "https://safe.fang.com/verify"}
            )
        return httpx.Response(200, text=FANG_CARD)

    adapter = FangAdapter(transport=httpx.MockTransport(handle))
    with pytest.raises(ListingSourceError) as error:
        adapter.fetch_snapshot(FILTERS, context=context)
    assert (error.value.code, error.value.status) == ("source_unavailable", 502)


def test_wellcee_filters_locally_and_only_fetches_page_one(context):
    calls = []

    def handle(request):
        calls.append(str(request.url))
        return httpx.Response(200, text=WELLCEE_CARD)

    adapter = WellceeAdapter(transport=httpx.MockTransport(handle))
    assert adapter.fetch_snapshot(FILTERS, page=2, context=context).records == []
    assert not calls
    [listing] = adapter.fetch_snapshot(
        FILTERS, keyword="nEaR mEtRo", context=context
    ).records
    assert listing.external_source.reference == "1001"
    assert listing.monthly_rent_cny == 2200
    missed = adapter.fetch_snapshot(FILTERS, keyword="西湖", context=context)
    assert missed.records == [] and missed.cache_status == "hit"
    assert calls == ["https://www.wellcee.com/rent-apartment/suzhou/list"]


@pytest.mark.parametrize(
    ("provider", "listing_url", "html", "reference"),
    [
        (
            "anjuke",
            "https://su.zu.anjuke.com/fangyuan/p3/?q={keyword}",
            ANJUKE_CARD,
            "12345",
        ),
        ("beike", "https://su.ke.com/zufang/pg3rs{keyword}/", LIANJIA_CARD, "R123"),
        (
            "lianjia",
            "https://su.lianjia.com/zufang/pg3rs{keyword}/",
            LIANJIA_CARD,
            "R123",
        ),
    ],
)
def test_browser_adapters_query_server_and_parse_their_cards(
    provider, listing_url, html, reference, context, tmp_path
):
    calls = []

    def fetch(url, **options):
        calls.append((url, options["cookie_file"]))
        return url, html

    connections = replace(context.connections, fetch_page=fetch)
    context = replace(context, connections=connections)
    if provider == "beike":
        # A connection saved in Shanghai is reused for Suzhou.
        cross_city = tmp_path / "beike_sh.json"
        cross_city.write_text(
            '[{"name":"fixture","value":"fixture","domain":".ke.com"}]',
            encoding="utf-8",
        )
    result = BROWSER_ADAPTERS[provider].fetch_snapshot(
        FILTERS, keyword=KEYWORD, page=3, context=context
    )
    [listing] = result.records
    assert listing.external_source.reference == reference
    assert listing.external_source.provider == provider
    [(url, cookie_file)] = calls
    assert url == listing_url.format(keyword=quote(KEYWORD, safe=""))
    assert cookie_file.name == (
        "beike_sh.json" if provider == "beike" else f"{provider}_su.json"
    )


@pytest.mark.parametrize("html", ["<p>请先登录</p>", "<p>请完成安全验证</p>"])
@pytest.mark.parametrize(
    ("provider", "code", "status"),
    [
        ("anjuke", "source_verification_required", 503),
        ("beike", "source_auth_required", 401),
        ("lianjia", "source_auth_required", 401),
    ],
)
def test_browser_wall_codes(provider, code, status, html):
    adapter = BROWSER_ADAPTERS[provider]
    url = adapter.rental_url("su")
    with pytest.raises(ListingSourceError) as error:
        adapter.parse_html(html, city="苏州", page_url=url, queried_at=NOW)
    assert (error.value.code, error.value.status) == (code, status)


def test_beike_without_cookie_fails_before_using_browser(context):
    def require_available(*_):
        pytest.fail(
            "Missing credentials should be detected before checking browser availability"
        )

    context = replace(
        context,
        connections=replace(context.connections, require_available=require_available),
    )
    with pytest.raises(ListingSourceError) as error:
        BROWSER_ADAPTERS["beike"].fetch_snapshot(FILTERS, context=context)
    assert (error.value.code, error.value.status) == ("source_auth_required", 401)


@pytest.mark.parametrize("status", [200, 403, 429, None])
def test_lianjia_http_fast_path_falls_back_except_on_rate_limit(status, context):
    calls = []

    def handle(request):
        calls.append("http")
        assert request.headers.get("Cookie") is None
        if status is None:
            raise httpx.ConnectError("fixture", request=request)
        return httpx.Response(status, text=LIANJIA_CARD)

    def fetch(url, **options):
        calls.append("browser")
        return url, LIANJIA_CARD

    adapter = LianjiaAdapter(transport=httpx.MockTransport(handle))
    assert adapter.authorization_url("su") == "https://su.lianjia.com/zufang/pg2/"
    context = replace(
        context, connections=replace(context.connections, fetch_page=fetch)
    )
    if status == 429:
        with pytest.raises(ListingSourceError) as error:
            adapter.fetch_snapshot(FILTERS, context=context)
        assert (error.value.code, error.value.status) == ("source_unavailable", 502)
    else:
        [listing] = adapter.fetch_snapshot(FILTERS, context=context).records
        assert listing.external_source.reference == "R123"
    assert calls == (["http"] if status in (200, 429) else ["http", "browser"])


def test_lianjia_uses_existing_profile_without_anonymous_http(context, tmp_path):
    profile_root = tmp_path / "local"
    (profile_root / "lianjia").mkdir(parents=True)

    def handle(request):
        pytest.fail("An existing profile should skip anonymous HTTP")

    adapter = LianjiaAdapter(transport=httpx.MockTransport(handle))
    connections = replace(
        context.connections,
        profile_dir=str(profile_root),
        fetch_page=lambda url, **_: (url, LIANJIA_CARD),
    )
    context = replace(context, connections=connections)
    assert len(adapter.fetch_snapshot(FILTERS, context=context).records) == 1


def test_guanyu_batches_keywords_and_preserves_legacy_cache_keys(context):
    assert guanyu_list_url("苏州") == "https://www.iguanyu.com/sz1/houselist"
    assert guanyu_detail_url("苏州") == "https://www.iguanyu.com/sz1/guanyudetail/78/"
    stored = MemoryCacheStore()
    cache = ExternalListingCache(stored, ttl_seconds=300)
    context = replace(context, get_cache=lambda: cache)
    calls = []
    last_project = PROJECT_LIMIT + 1
    price = "¥1,900-2,500"

    def handle(request):
        calls.append(request.url.path)
        if request.url.path == "/sz1/houselist":
            data = {
                "projectList": [
                    {"itemId": str(i), "minPriceNum": 1900}
                    for i in range(1, last_project + 1)
                ]
            }
        else:
            project = request.url.path.rsplit("/", 1)[-1]
            title = "目标门店" if int(project) == last_project else "冠寓门店"
            data = {
                "params": {"cityAbbr": "sz1"},
                "data": {"itemId": project, "itemName": title, "district": "工业园区"},
                "dataProduction": {
                    "layoutList": [
                        {
                            "layoutId": "12",
                            "roomType": "单间",
                            "priceUnit": "/月",
                            "minPrice": price,
                            "imgOss": "https://other.test/prod/room.png",
                            "imgUrl": "https://goyoo-assets.longfor.com/prod/room.png",
                        }
                    ]
                },
            }
        payload = {"error": None, "serverRendered": True, "data": [data]}
        return httpx.Response(
            200, text=f"<script>window.__NUXT__={json.dumps(payload)}</script>"
        )

    adapter = GuanyuAdapter(transport=httpx.MockTransport(handle))
    first = adapter.fetch_snapshot(FILTERS, keyword="目标", context=context)
    assert not first.records and first.partial and first.has_more
    assert "最多查询 8 家门店" in first.message and "可继续加载下一页" in first.message
    assert len(calls) == PROJECT_LIMIT + 1
    second = adapter.fetch_snapshot(FILTERS, keyword="目标", page=2, context=context)
    [listing] = second.records
    assert not second.has_more
    assert listing.monthly_rent_cny == 2500
    assert (
        str(listing.external_source.photo_url)
        == "https://goyoo-assets.longfor.com/prod/room.png"
    )
    project_key = f"rent_agent:guanyu:project:sz1:{last_project}"
    projects_key = adapter.build_cache_key(FILTERS, keyword="目标", page=2)
    assert projects_key == "rent_agent:guanyu:projects:sz1"
    assert set(json.loads(stored.get(projects_key))) == {"fetched_at", "bookable"}
    assert set(json.loads(stored.get(project_key))) == {"fetched_at", "listings"}
    assert (
        cache.get_json(projects_key, CachedProjects).bookable[str(last_project)] == 1900
    )
    assert cache.get_many_json([project_key], CachedListings)[project_key].listings == [
        listing
    ]

    calls.clear()
    assert (
        adapter.fetch_snapshot(
            FILTERS, keyword="目标", page=2, context=context
        ).cache_status
        == "hit"
    )
    assert calls == []
    price = "¥2,200-2,600"
    selection = OfferSelection(
        **FILTERS.model_dump(), reference=f"{last_project}.12", page=2
    )
    assert adapter.resolve_offer(selection, context=context).monthly_rent_cny == 2600
    assert calls == [f"/sz1/guanyudetail/78/{last_project}"]
    assert (
        cache.get_json(project_key, CachedListings).listings[0].monthly_rent_cny == 2600
    )
    with pytest.raises(ValueError, match="冠寓房型编号无效"):
        adapter.resolve_offer(
            selection.model_copy(update={"reference": "invalid"}), context=context
        )


def test_guanyu_prioritizes_district_name_address_and_store_clues(context):
    opened = []
    projects = [
        {"itemId": str(index), "minPriceNum": 1000 + index}
        for index in range(1, PROJECT_LIMIT + 1)
    ] + [
        {"itemId": "11", "minPriceNum": 3200, "districtName": "西湖"},
        {"itemId": "12", "minPriceNum": 3300, "addr": "杭州市滨江区测试路1号"},
        {"itemId": "13", "minPriceNum": 3000, "itemName": "西湖区测试门店"},
        {"itemId": "14", "minPriceNum": 2800, "district": "上城区"},
    ]

    def handle(request):
        if request.url.path == "/hz/houselist":
            data = {"projectList": projects}
        else:
            project = request.url.path.rsplit("/", 1)[-1]
            opened.append(project)
            data = {
                "params": {"cityAbbr": "hz"},
                "data": {"itemId": project, "itemName": "测试门店"},
                "dataProduction": {
                    "layoutList": [
                        {
                            "layoutId": "12",
                            "roomType": "单间",
                            "priceUnit": "/月",
                            "minPrice": "¥3200",
                        }
                    ]
                },
            }
        payload = {"error": None, "serverRendered": True, "data": [data]}
        return httpx.Response(
            200, text=f"<script>window.__NUXT__={json.dumps(payload)}</script>"
        )

    query = FILTERS.model_copy(update={"city": "杭州"})
    adapter = GuanyuAdapter(transport=httpx.MockTransport(handle))
    scoped = replace(
        context, district_priority=DistrictPriority("西湖区", ("滨江区", "上城区"))
    )
    first = adapter.fetch_snapshot(query, context=scoped)
    assert set(opened) == {"11", "12", "13", "14", "1", "2", "3", "4"}
    assert [listing.external_source.reference for listing in first.records][:4] == [
        "13.12",
        "11.12",
        "12.12",
        "14.12",
    ]

    opened.clear()
    second = adapter.fetch_snapshot(query, keyword="西湖区", context=scoped)
    assert not opened
    assert {listing.external_source.reference for listing in second.records} == {
        "11.12",
        "13.12",
    }
