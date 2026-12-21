from datetime import UTC, datetime, timedelta
from hashlib import sha256

import httpx
import pytest

from app.agent.models import Context, Facts
from app.agent.policy import demo_decision
from app.integrations import browser_sources
from app.integrations import http_sources as http
from app.integrations import listing_sources as source
from app.integrations.cache import CachedRooms, ExternalListingCache
from app.integrations.source_throttle import SourceThrottle
from app.integrations.sources.fang import FangAdapter
from app.integrations.sources.wellcee import WellceeAdapter
from app.rental.listings import ListingFilters

NOW = datetime(2026, 12, 4, tzinfo=UTC)
FANG_REF = "3_265207213_1"
WELLCEE_REF = "1796396293214547"
FANG_URL = "https://zu.fang.com/hz/"
WELLCEE_URL = "https://www.wellcee.com/rent-apartment/hangzhou/list"


def fang_card(price="3,000", reference=FANG_REF, *, href=None, photo=None):
    href = href or f"/hz/chuzu/{reference}.htm"
    photo = (
        photo
        or """
      <img data-original="//img.soufunimg.com/secondhouse/image/loading100_75.gif"
           data-src="//pic.soufunimg.com/listings/room.jpg?size=large"
           src="//pic.fang.com/default/250-182.png">
    """
    )
    return f"""
      <dl class="list">
        <dt class="img"><a href="{href}">{photo}</a></dt>
        <p class="title"><a href="{href}">仁恒滨江园整租</a></p>
        <p class="font15">整租 | 2室 1厅 1卫 | 62.5㎡ | 中楼层（共18层）</p>
        <p class="gray6"><a>上城</a><a>紫阳</a><a>仁恒滨江园</a></p>
        <div class="moreInfo"><span class="price">{price}</span> 元/月</div>
        <span class="note subInfor">距4号线甬江路站约520米。</span>
        <span class="note"> 南北通透 </span><span class="note">拎包入住</span>
        <span class="note">精装修</span><span class="note">精装修</span>
        <span class="note">35</span><span class="note">好</span>
        <span class="note">此标签超过了允许的最大长度</span>
        <span class="note">近地铁</span><span class="note">可做饭</span>
        <span class="note">朝南</span><span class="note">采光好</span>
      </dl>
    """


def wellcee_card(
    price="1,200 RMB/月",
    reference=WELLCEE_REF,
    *,
    address="西湖 定山家园-东区",
    href=None,
    photo=None,
):
    href = href or f"/rent-apartment/{reference}"
    photo = photo or '<img src="https://hp.wellcee.com/20261204/room.jpg?w=500">'
    return f"""
      <a href="{href}">
        <img src="https://upp.wellcee.com/user.jpg">
        <img src="https://hp.wellcee.com/portrait.jpg?imageView2/1/w/300/h/300">
        <img src="data:image/svg+xml;base64,AAA">
        <img src="https://hp.wellcee.com.example.test/room.jpg">
        {photo}
        <span>y</span><span>学生</span><p>最后登录 <time>2026-12-04</time></p>
        <span>NEW</span><span>0</span>
        <p>{price}</p><p>{address}</p>
        <span>近地铁</span><span>独立卫浴</span><span>转租</span><span>独立卫浴</span>
        <span>NEW</span><span>Renew</span><span>最后登录</span><span>2026-12-04</span>
        <span>20</span><span>隔音好</span><span>押一付一</span><span>市井烟火气</span>
        <span>Sun-Filled</span>
      </a>
    """


@pytest.fixture
def filters():
    return ListingFilters(city="杭州", max_monthly_rent_cny=3500, lease_months=6)


@pytest.fixture
def remote():
    config = source.ListingSourceSettings(_env_file=None, provider="fang,wellcee")
    cache = ExternalListingCache()
    pages, calls = {}, []

    def handle(request):
        assert request.headers["Accept-Language"] == "zh-CN,zh;q=0.9"
        assert "Chrome/" in request.headers["User-Agent"]
        assert "Cookie" not in request.headers
        url = str(request.url)
        calls.append(url)
        response = pages[url]
        return (
            response
            if isinstance(response, httpx.Response)
            else httpx.Response(200, text=response)
        )

    search = source.ListingSourceOrchestrator(
        adapters={
            "fang": FangAdapter(transport=httpx.MockTransport(handle)),
            "wellcee": WellceeAdapter(transport=httpx.MockTransport(handle)),
        },
        cache=cache,
        throttle=SourceThrottle(),
        settings_provider=lambda: config,
    )
    return pages, calls, cache, search


def test_urls_and_city_support(remote):
    *_, search = remote
    assert (
        http.FANG_CITIES.keys()
        == http.WELLCEE_CITIES.keys()
        == browser_sources.CITY_CODES.keys()
    )
    assert http.fang_url("杭州", max_monthly_rent_cny=999_999) == FANG_URL
    assert http.fang_url("武汉", max_monthly_rent_cny=999_999, page=5) == (
        "https://zu.fang.com/wuhan/house/i35/"
    )
    assert http.fang_url(
        "苏州", max_monthly_rent_cny=3500, page=2, keyword="西湖/地铁"
    ) == (
        "https://zu.fang.com/suzhou/house/c20-d23500-i32-kw%E8%A5%BF%E6%B9%96%2F%E5%9C%B0%E9%93%81/"
    )
    assert http.wellcee_url("杭州") == WELLCEE_URL
    assert (
        http.wellcee_url("西安") == "https://www.wellcee.com/rent-apartment/xian/list"
    )
    for provider in ("fang", "wellcee"):
        for city in browser_sources.CITY_CODES:
            search.require_source(city, provider)
        with pytest.raises(source.ListingSourceError, match="暂不支持") as error:
            search.require_source("宁波", provider)
        assert error.value.code == "source_city_unsupported"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("帮我查杭州房天下和搜房", ["fang"]),
        ("用 wellcee 找房", ["wellcee"]),
        ("在 Wellcee 和唯心所寓找房", ["wellcee"]),
        ("在房天下和 Wellcee 找房", ["fang", "wellcee"]),
    ],
)
def test_agent_recognizes_new_source_names(text, expected):
    context = Context(
        facts=Facts(city="杭州", max_monthly_rent_cny=4000),
        pending=None,
        summary="",
        summarized_through=0,
        history=[],
        now=NOW,
    )
    decision = demo_decision(text, context)
    assert decision.name == "search_listings"
    assert decision.arguments["scope"] == "platform"
    assert decision.arguments["providers"] == expected


def test_fang_parses_specs_tags_and_provenance():
    html = fang_card() + fang_card(
        href=f"https://hz.zu.fang.com/chuzu/{FANG_REF}.htm?track=3"
    )
    [row] = http.parse_fang_html(html, city="杭州", page_url=FANG_URL, queried_at=NOW)
    assert (row.title, row.district, row.address) == (
        "仁恒滨江园整租",
        "上城",
        "上城 · 紫阳 · 仁恒滨江园",
    )
    assert (row.layout, row.area_sqm, row.monthly_rent_cny) == ("2室1厅1卫", 63, 3000)
    assert row.min_lease_months is None
    assert "距4号线甬江路站约520米。" in row.source_note
    assert row.external_source.model_dump(mode="json") == {
        "provider": "fang",
        "reference": FANG_REF,
        "url": f"{FANG_URL}chuzu/{FANG_REF}.htm",
        "queried_at": "2026-12-04T00:00:00Z",
        "rent_from_cny": 3000,
        "rent_to_cny": 3000,
        "photo_url": "https://pic.soufunimg.com/listings/room.jpg?size=large",
        "floor": "中楼层（共18层）",
        "tags": ["南北通透", "拎包入住", "精装修", "近地铁", "可做饭", "朝南"],
        "snapshot_fallback": False,
    }


def test_fang_rejects_other_cities_lookalike_hosts_and_bad_prices():
    html = fang_card(href="/sh/chuzu/3_123_1.htm")
    html += fang_card(href="https://sh.zu.fang.com/chuzu/3_124_1.htm")
    html += fang_card(href="https://zu.fang.com/chuzu/3_125_1.htm")
    html += fang_card(href="https://fang.com.example.test/hz/chuzu/3_126_1.htm")
    html += fang_card("299", "3_127_1") + fang_card("500001", "3_128_1")
    html += fang_card(
        "500,000",
        href="//hz.zu.fang.com/chuzu/opaque",
        photo='<img src="//pic.fang.com/default/250-182.png">',
    ).replace(
        'href="//hz.zu.fang.com/chuzu/opaque">仁恒滨江园整租',
        'href="/nj/chuzu/invalid.htm">仁恒滨江园整租',
    )
    [row] = http.parse_fang_html(html, city="杭州", page_url=FANG_URL, queried_at=NOW)
    assert row.monthly_rent_cny == 500_000
    assert str(row.external_source.url) == f"{FANG_URL}chuzu/opaque"
    assert row.external_source.reference == sha256(b"/hz/chuzu/opaque").hexdigest()[:24]
    assert row.external_source.photo_url is None


def test_wellcee_uses_location_as_title_and_selects_only_listing_photos():
    html = wellcee_card(href=f"/en/rent-apartment/{WELLCEE_REF}") + wellcee_card()
    html += wellcee_card(href="https://other.test/rent-apartment/100")
    html += wellcee_card(href="/rent-apartment/100?next=1")
    html += wellcee_card("299 RMB/月", "200") + wellcee_card("500001 RMB/M", "300")
    html += wellcee_card(
        "500,000 RMB/M",
        "400",
        address="Xihu 留下",
        photo='<img data-src="//cdn.wellcee.com/qnimg/house.jpg">',
    )
    first, second = http.parse_wellcee_html(
        html, city="杭州", page_url=WELLCEE_URL, queried_at=NOW
    )
    assert (first.title, first.district, first.address) == (
        "西湖 定山家园-东区 · 近地铁 · 独立卫浴",
        "西湖",
        "西湖 定山家园-东区",
    )
    assert first.monthly_rent_cny == 1200 and first.min_lease_months is None
    assert first.external_source.model_dump(mode="json") == {
        "provider": "wellcee",
        "reference": WELLCEE_REF,
        "url": f"https://www.wellcee.com/rent-apartment/{WELLCEE_REF}",
        "queried_at": "2026-12-04T00:00:00Z",
        "rent_from_cny": 1200,
        "rent_to_cny": 1200,
        "photo_url": "https://hp.wellcee.com/20261204/room.jpg?w=500",
        "floor": None,
        "tags": ["近地铁", "独立卫浴", "转租", "隔音好", "押一付一", "市井烟火气"],
        "snapshot_fallback": False,
    }
    assert (second.monthly_rent_cny, second.district) == (500_000, "Xihu")
    assert (
        str(second.external_source.photo_url)
        == "https://cdn.wellcee.com/qnimg/house.jpg"
    )
    [no_image] = http.parse_wellcee_html(
        wellcee_card(photo='<img src="https://hp.wellcee.com/placeholder.jpg">'),
        city="杭州",
        page_url=WELLCEE_URL,
        queried_at=NOW,
    )
    assert no_image.external_source.photo_url is None


def test_fang_budget_keyword_and_page_have_separate_cache_keys(remote, filters):
    pages, calls, cache, search = remote
    queries = [
        (3500, "仁恒", 1),
        (3500, "仁恒", 2),
        (3200, "仁恒", 1),
        (3500, "紫阳", 1),
    ]
    for rent, keyword, page in queries:
        url = http.fang_url(
            "杭州", max_monthly_rent_cny=rent, page=page, keyword=keyword
        )
        pages[url] = (
            fang_card("3000")
            + fang_card("3400", "3_76543_1")
            + fang_card("3600", "3_76544_1")
        )
        active = filters.model_copy(update={"max_monthly_rent_cny": rent})
        result = search.search_external(
            active, providers=["fang"], keyword=keyword, page=page
        )
        assert result.cache_status == "live"
        assert [row.monthly_rent_cny for row in result.pending_confirmation] == (
            [3000, 3400] if rent == 3500 else [3000]
        )
        assert cache.get_provider_listings(
            "fang", "hz", f"r{rent}:{keyword}", page=page
        )
        again = search.search_external(
            active, providers=["fang"], keyword=keyword, page=page
        )
        assert again.cache_status == "hit"
    assert calls == list(pages)


def test_wellcee_filters_keywords_and_budget_from_one_cached_first_page(
    remote, filters
):
    pages, calls, cache, search = remote
    pages[WELLCEE_URL] = wellcee_card(address="Xihu 定山家园") + wellcee_card(
        "3700 RMB/M", "88888", address="Xihu 另一个小区"
    )
    xihu = search.search_external(filters, providers=["wellcee"], keyword="xIHU")
    assert [row.monthly_rent_cny for row in xihu.pending_confirmation] == [1200]
    by_tag = search.search_external(filters, providers=["wellcee"], keyword="押一付一")
    assert by_tag.pending_confirmation == xihu.pending_confirmation
    assert by_tag.cache_status == "hit"
    unmatched = search.search_external(filters, providers=["wellcee"], keyword="无匹配")
    assert not unmatched.pending_confirmation
    next_page = search.search_external(
        filters, providers=["wellcee"], page=2, refresh=True
    )
    assert not next_page.pending_confirmation and not next_page.partial
    assert calls == [WELLCEE_URL]
    assert len(cache.get_provider_listings("wellcee", "hz", "").listings) == 2
    assert cache.get_provider_listings("wellcee", "hz", "xIHU") is None
    assert cache.get_provider_listings("wellcee", "hz", "", page=2) is None


def test_fang_excludes_recommendations_on_an_empty_search(remote, filters):
    pages, _, _, search = remote
    url = http.fang_url("杭州", max_monthly_rent_cny=3500)
    pages[url] = (
        "<p>很抱歉，没有找到相符的房源，您可能对以下房源感兴趣。</p>" + fang_card()
    )
    result = search.search_external(filters, providers=["fang"])
    assert result.source_statuses[0].status == "ok"
    assert not result.pending_confirmation and not result.partial


def test_fang_redirect_to_verification_is_unavailable(remote, filters):
    pages, _, cache, search = remote
    url = http.fang_url("杭州", max_monthly_rent_cny=3500)
    verification = "https://check.3g.fang.com/check.html"
    pages[url] = httpx.Response(302, headers={"Location": verification})
    pages[verification] = "<title>安全验证</title>"
    with pytest.raises(source.ListingSourceError) as error:
        search.search_external(filters, providers=["fang"])
    assert error.value.code == "source_unavailable"
    assert cache.get_provider_listings("fang", "hz", "r3500:") is None


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(403, text="Denied"),
        httpx.Response(200, text="<title>安全验证</title>"),
        httpx.Response(
            302, headers={"Location": WELLCEE_URL.replace("hangzhou", "shanghai")}
        ),
    ],
)
def test_wellcee_distinguishes_an_unavailable_source_from_empty_results(
    remote, filters, response
):
    pages, _, _, search = remote
    pages[WELLCEE_URL] = response
    pages[WELLCEE_URL.replace("hangzhou", "shanghai")] = wellcee_card()
    with pytest.raises(source.ListingSourceError) as error:
        search.search_external(filters, providers=["wellcee"])
    assert error.value.code == "source_unavailable"


def test_wellcee_accepts_localized_empty_list_after_redirect(remote, filters):
    pages, calls, _, search = remote
    localized_url = WELLCEE_URL.replace(".com/", ".com/en/")
    pages[WELLCEE_URL] = httpx.Response(302, headers={"Location": localized_url})
    pages[localized_url] = "<main>No listings found</main>"
    result = search.search_external(filters, providers=["wellcee"])
    assert result.source_statuses[0].status == "ok"
    assert result.empty_reason == "no_city_matches"
    assert calls == [WELLCEE_URL, localized_url]


def test_fang_resolve_finds_newest_cached_offer_then_rechecks_the_selected_page(
    remote, filters
):
    pages, calls, cache, search = remote
    older = http.parse_fang_html(
        fang_card("3000"), city="杭州", page_url=FANG_URL, queried_at=NOW
    )
    newer = http.parse_fang_html(
        fang_card("3300"), city="杭州", page_url=FANG_URL, queried_at=NOW
    )
    cache.set_provider_listings(
        "fang", "hz", "r3500:仁恒", CachedRooms(fetched_at=NOW, listings=older), page=2
    )
    cache.set_provider_listings(
        "fang",
        "hz",
        "r3500:仁恒",
        CachedRooms(fetched_at=NOW + timedelta(seconds=1), listings=newer),
        page=5,
    )
    cache.set_provider_listings(
        "fang",
        "hz",
        "r4500:仁恒",
        CachedRooms(fetched_at=NOW + timedelta(seconds=2), listings=older),
        page=5,
    )
    selection = source.ExternalSave(
        **filters.model_dump(),
        provider="fang",
        reference=FANG_REF,
        keyword="仁恒",
        page=2,
    )
    assert search.resolve_external(selection).monthly_rent_cny == 3300
    assert not calls

    url = http.fang_url("杭州", max_monthly_rent_cny=3500, page=2, keyword="仁恒")
    pages[url] = fang_card("3900")
    with pytest.raises(source.ListingSourceError) as changed:
        search.resolve_external(selection.model_copy(update={"refresh": True}))
    assert changed.value.code == "source_offer_changed"
    assert calls == [url]

    missing_ref = "3_90000_1"
    pages[url] = fang_card("2900", missing_ref)
    missing = selection.model_copy(update={"reference": missing_ref})
    assert search.resolve_external(missing).external_source.reference == missing_ref
    assert calls == [url, url]


def test_fang_resolve_rejects_cached_offer_with_incompatible_lease(remote, filters):
    _, calls, cache, search = remote
    [listing] = http.parse_fang_html(
        fang_card(), city="杭州", page_url=FANG_URL, queried_at=NOW
    )
    cache.set_provider_listings(
        "fang",
        "hz",
        "r3500:",
        CachedRooms(
            fetched_at=NOW,
            listings=[listing.model_copy(update={"min_lease_months": 12})],
        ),
    )
    selection = source.ExternalSave(
        **filters.model_dump(), provider="fang", reference=FANG_REF
    )
    with pytest.raises(source.ListingSourceError) as changed:
        search.resolve_external(selection)
    assert changed.value.code == "source_offer_changed"
    assert not calls


def test_wellcee_resolve_shares_cache_across_keywords_and_rechecks_budget(
    remote, filters
):
    pages, calls, _, search = remote
    pages[WELLCEE_URL] = wellcee_card()
    search.search_external(filters, providers=["wellcee"], keyword="定山家园")
    selection = source.ExternalSave(
        **filters.model_dump(),
        provider="wellcee",
        reference=WELLCEE_REF,
        keyword="近地铁",
    )
    listing = search.resolve_external(selection)
    assert listing.monthly_rent_cny == 1200
    assert calls == [WELLCEE_URL]

    pages[WELLCEE_URL] = wellcee_card("3,600 RMB/月")
    with pytest.raises(source.ListingSourceError) as changed:
        search.resolve_external(selection.model_copy(update={"refresh": True}))
    assert changed.value.code == "source_offer_changed"
    pages[WELLCEE_URL] = wellcee_card("3000 RMB/月", "123456")
    with pytest.raises(source.ListingSourceError) as missing:
        search.resolve_external(selection.model_copy(update={"reference": "77777"}))
    assert missing.value.code == "source_offer_missing"
    assert calls == [WELLCEE_URL] * 3
