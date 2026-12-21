import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit
from uuid import NAMESPACE_URL, uuid5

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError
from redis.exceptions import ConnectionError as RedisConnectionError

from app.integrations import browser_sources as browser
from app.integrations import listing_sources as source
from app.integrations import setup_cookies, source_throttle
from app.integrations.cache import CachedRooms, ExternalListingCache
from app.integrations.platform_connection import (
    apply_cookies,
    build_chromium_options,
)
from app.integrations.sources.lianjia import LianjiaAdapter
from app.main import app
from app.rental.listings import ListingFilters

NOW = datetime(2026, 12, 2, tzinfo=UTC)
ANJUKE_URL = "https://hz.zu.anjuke.com/"
BEIKE_URL = "https://hz.ke.com/zufang/"
ANJUKE_ID = "54321"
BEIKE_ID = "HZ54321"
BEIKE_COOKIE = {"domain": ".ke.com", "name": "test_session", "value": "fixture"}


def anjuke_card(rent="2,800", reference=ANJUKE_ID):
    return f"""
    <article class="zu-itemmod" link="http://hz.zu.anjuke.com/fangyuan/{reference}?tracking=123">
      <h3>滨江花园好房</h3>
      <div class="details-item"><span>2室1厅</span><span>52.5㎡</span></div>
      <div class="details-item"><address>滨江区 滨盛路1号</address></div>
      <span class="price"><b>{rent}</b> 元/月</span>
      <img data-src="//pic.ajkimg.com/room.jpg" src="https://elsewhere.test/placeholder.jpg">
    </article>
    """.strip()


def beike_card(rent="2100", reference=BEIKE_ID):
    return f"""
    <div class="content__list--item">
      <a href="/zufang/{reference}.html?track=9"><img
        data-src="https://pic.ljcdn.com.example.test/spoof.jpg"
        src="https://image.ljcdn.com/room.jpg?size=small"></a>
      <p class="content__list--item--title"><a href="/zufang/{reference}.html">西湖两居</a></p>
      <p class="content__list--item--des">
        <a>西湖</a>-<a>古荡</a>-<a>西湖公寓</a> / 62㎡ / 南 / 2室1厅1卫
      </p>
      <span class="content__list--item-price"><em>{rent}</em> 元/月</span>
    </div>
    """.strip()


@pytest.fixture
def filters():
    return ListingFilters(city="杭州", max_monthly_rent_cny=3500, lease_months=6)


@pytest.mark.parametrize("override", [None, "false"])
def test_background_browser_is_headless_by_default(monkeypatch, override):
    monkeypatch.delenv("RENT_LISTING_SOURCE_HEADLESS", raising=False)
    if override is not None:
        monkeypatch.setenv("RENT_LISTING_SOURCE_HEADLESS", override)
    assert source.ListingSourceSettings(_env_file=None).headless is (override is None)


@pytest.fixture
def browser_config(tmp_path):
    config = source.ListingSourceSettings(
        _env_file=None, provider="anjuke,beike", cookie_dir=str(tmp_path), headless=True
    )
    return config


def make_search(config, *, cache=None, throttle=None, **options):
    throttle = throttle or source_throttle.SourceThrottle()
    return source.ListingSourceOrchestrator(
        settings_provider=lambda: config,
        cache=cache if cache is not None else ExternalListingCache(),
        throttle=throttle,
        **options,
    )


@pytest.fixture
def local_sources(browser_config, cached_sources):
    beike_cookie = browser.cookie_path(browser_config.cookie_dir, "beike", "hz")
    beike_cookie.write_text(json.dumps([BEIKE_COOKIE]), encoding="utf-8")
    pages = {"anjuke": anjuke_card(), "beike": beike_card()}
    calls = []

    def fetch(url, *, provider, city, cookie_file, before_navigation, profile_dir):
        before_navigation()
        assert city in ("杭州", "上海")
        assert cookie_file.name == f"{provider}_hz.json"
        assert profile_dir == Path(browser_config.cookie_dir) / "profiles" / provider
        calls.append((provider, url))
        return url, pages[provider]

    search = make_search(browser_config, cache=cached_sources[1], browser_fetch=fetch)
    return pages, calls, search


@pytest.fixture
def cached_sources():
    class FakeRedis:
        def __init__(self):
            self.data = {}
            self.offline = False

        def get(self, key):
            if self.offline:
                raise RedisConnectionError("offline")
            return self.data.get(key)

        def set(self, key, value, *, ex):
            if self.offline:
                raise RedisConnectionError("offline")
            assert ex == 71
            self.data[key] = value

    redis = FakeRedis()
    cache = ExternalListingCache(redis, ttl_seconds=71)
    return redis, cache


@pytest.mark.parametrize(
    ("address", "district"),
    [
        ("华门世家 西湖 - 文三路 - 文三路383号", "西湖"),
        ("五一新村 拱墅 - 湖墅 - 湖墅南路284-288号", "拱墅"),
        ("西湖区 - 文三路 - 文三路383号", "西湖区"),
    ],
)
def test_anjuke_parses_district_from_hyphenated_addresses(address, district):
    html = anjuke_card().replace("滨江区 滨盛路1号", address)
    (listing,) = browser.parse_anjuke_html(
        html, city="杭州", page_url=ANJUKE_URL, queried_at=NOW
    )
    assert listing.district == district and listing.address == address


def test_parse_anjuke_keeps_provenance_and_deduplicates():
    html = anjuke_card() + anjuke_card().replace("tracking=123", "tracking=456")
    html += anjuke_card("100", "555") + anjuke_card("2500-5500", "556")
    html += anjuke_card("3400", "557").replace(
        "hz.zu.anjuke.com", "hz.zu.anjuke.com.example.test"
    )
    [row] = browser.parse_anjuke_html(
        html, city="杭州", page_url=ANJUKE_URL, queried_at=NOW
    )
    detail = f"{ANJUKE_URL}fangyuan/{ANJUKE_ID}"
    assert row.id == uuid5(NAMESPACE_URL, f"anjuke:{detail}").hex
    assert (row.source_kind, row.source_name, row.title) == (
        "external",
        "安居客",
        "滨江花园好房",
    )
    assert (row.district, row.address, row.layout, row.area_sqm) == (
        "滨江区",
        "滨江区 滨盛路1号",
        "2室1厅",
        53,
    )
    assert row.monthly_rent_cny == 2800 and row.min_lease_months is None
    assert row.external_source.model_dump(mode="json") == {
        "provider": "anjuke",
        "reference": ANJUKE_ID,
        "url": detail,
        "queried_at": "2026-12-02T00:00:00Z",
        "rent_from_cny": 2800,
        "rent_to_cny": 2800,
        "photo_url": "https://pic.ajkimg.com/room.jpg",
        "floor": None,
        "tags": [],
        "snapshot_fallback": False,
    }


def test_parse_beike_picks_detail_link_and_checks_photo_host():
    [row] = browser.parse_beike_html(
        beike_card() * 2, city="杭州", page_url=BEIKE_URL, queried_at=NOW
    )
    detail = f"{BEIKE_URL}{BEIKE_ID}.html"
    assert row.id == uuid5(NAMESPACE_URL, f"beike:{detail}").hex
    assert (row.source_name, row.title, row.district, row.address) == (
        "贝壳找房",
        "西湖两居",
        "西湖",
        "西湖 · 古荡 · 西湖公寓",
    )
    assert (row.layout, row.area_sqm, row.monthly_rent_cny) == ("2室1厅1卫", 62, 2100)
    assert row.min_lease_months is None
    assert row.external_source.reference == BEIKE_ID
    assert row.external_source.rent_from_cny == row.external_source.rent_to_cny == 2100
    assert row.external_source.queried_at == NOW
    assert str(row.external_source.url) == detail
    assert (
        str(row.external_source.photo_url)
        == "https://image.ljcdn.com/room.jpg?size=small"
    )


def test_anjuke_url_and_photo_fallback():
    html = """
    <div class="zu-itemmod" link="javascript:void(0)">
      <a href="/fangyuan/known-flat-1a">测试房源</a><b class="price">3500</b>
      <div class="details-item">上城区 清泰街</div>
      <img data-src="http://p.ajkimg.com/insecure.jpg" lazy_src="//p.58cdn.com.cn/r.jpg">
    </div>
    """
    [row] = browser.parse_anjuke_html(
        html, city="杭州", page_url=ANJUKE_URL, queried_at=NOW
    )
    assert (
        row.external_source.reference
        == sha256(b"/fangyuan/known-flat-1a").hexdigest()[:24]
    )
    assert row.address == "上城区 清泰街"
    assert str(row.external_source.photo_url) == "https://p.58cdn.com.cn/r.jpg"


@pytest.mark.parametrize(
    ("parser", "url", "html", "error_code", "http_status"),
    [
        (
            browser.parse_anjuke_html,
            ANJUKE_URL,
            "<h1>请完成滑块验证</h1>",
            "source_verification_required",
            503,
        ),
        (
            browser.parse_anjuke_html,
            ANJUKE_URL,
            "<h1>请登录后查看</h1>",
            "source_verification_required",
            503,
        ),
        (
            browser.parse_beike_html,
            BEIKE_URL,
            "登录已过期，请重新登录",
            "source_auth_required",
            401,
        ),
        (
            browser.parse_beike_html,
            "https://hz.ke.com/captcha/",
            "",
            "source_auth_required",
            401,
        ),
        (
            browser.parse_anjuke_html,
            ANJUKE_URL,
            '<iframe src="/captcha/embedded"></iframe>',
            "source_verification_required",
            503,
        ),
    ],
)
def test_access_walls_require_manual_setup(parser, url, html, error_code, http_status):
    with pytest.raises(source.ListingSourceError) as exc:
        parser(html, city="杭州", page_url=url, queried_at=NOW)
    assert (exc.value.code, exc.value.status) == (error_code, http_status)
    assert "--city 杭州" in exc.value.setup_command
    assert "手动登录" in str(exc.value)


def test_active_cards_and_empty_pages_are_distinct():
    rows = browser.parse_beike_html(
        "<header>请登录</header>" + beike_card(),
        city="杭州",
        page_url=BEIKE_URL,
        queried_at=NOW,
    )
    assert len(rows) == 1
    assert (
        browser.parse_beike_html(
            "没有找到相关房源", city="杭州", page_url=BEIKE_URL, queried_at=NOW
        )
        == []
    )


def test_missing_beike_cookie_fails_before_browser(browser_config, filters):
    def unexpected(*args, **kwargs):
        pytest.fail("Beike without a cookie must never launch a browser")

    manager = browser.PlatformConnectionManager(page_factory=unexpected)
    search = make_search(browser_config, connections=manager)
    with pytest.raises(source.ListingSourceError) as exc:
        search.search_external(filters, providers=["beike"])
    assert exc.value.code == "source_auth_required"
    assert exc.value.setup_command.endswith("--provider beike --city 杭州")


def test_browser_fetch_stops_at_wall_and_closes(tmp_path):
    cookie = tmp_path / "beike_hz.json"
    allowed = BEIKE_COOKIE
    cookie.write_text(
        json.dumps(
            [allowed, {"domain": "ke.com.fake.test", "name": "bad", "value": "fixture"}]
        ),
        encoding="utf-8",
    )
    actions = []
    page = SimpleNamespace(
        url="https://hz.ke.com/captcha/",
        html="<h1>安全验证</h1>",
        browser=SimpleNamespace(
            set=SimpleNamespace(cookies=lambda items: actions.append(items))
        ),
        get=lambda url, **kwargs: actions.append((url, kwargs)),
    )

    page.cookies = lambda **kwargs: []
    page.quit = lambda **kwargs: actions.append("closed")

    def launch(_data_dir, *, headless, persistent):
        actions.append(headless)
        return page

    manager = browser.PlatformConnectionManager(page_factory=launch)
    with pytest.raises(source.ListingSourceError) as exc:
        browser.fetch_browser_page(
            BEIKE_URL,
            provider="beike",
            city="杭州",
            cookie_file=cookie,
            headless=True,
            connections=manager,
        )
    assert exc.value.code == "source_auth_required"
    assert "需要安全验证" in str(exc.value)
    assert actions == [
        True,
        [allowed],
        (BEIKE_URL, {"retry": 0, "timeout": 10}),
        "closed",
    ]


@pytest.fixture
def pooled_pages():
    pages = []
    launches = []

    def launch(data_dir, *, headless, persistent=False):
        page = pages[len(launches)]
        page.persistent = persistent
        page.data_dir = Path(data_dir)
        page.headless = headless
        page.data_dir.mkdir(parents=True, exist_ok=True)
        launches.append(page)
        return page

    manager = browser.PlatformConnectionManager(page_factory=launch)
    yield pages, launches, manager
    manager.close()


class PooledPage:
    def __init__(self, *, html=None):
        self.url = "about:blank"
        self.html = html or anjuke_card()
        self.calls = []
        self.closed = False
        self.native_cookies = []
        self.set = SimpleNamespace(cookies=SimpleNamespace(clear=self.clear_cookies))
        self.browser = SimpleNamespace(set=SimpleNamespace(cookies=self.seed_cookies))

    def cookies(self, *, all_domains, all_info):
        assert all_domains and all_info
        return self.native_cookies

    def seed_cookies(self, cookies):
        self.calls.append("seed_cookies")
        self.native_cookies.extend(cookies)

    def clear_cookies(self):
        self.calls.append("clear_cookies")

    def get(self, url, *, retry, timeout):
        assert (retry, timeout) == (0, 10)
        self.calls.append(url)
        self.url = url

    def run_js(self, script):
        assert "localStorage.clear()" in script and "sessionStorage.clear()" in script
        self.calls.append("clear_storage")

    def quit(self, *, force, del_data):
        assert not force
        assert del_data is not self.persistent
        self.closed = True


def test_pool_discards_failed_page_and_rebuilds_without_deleting_profile(
    tmp_path, pooled_pages
):
    pages, launches, manager = pooled_pages
    failed, healthy = PooledPage(), PooledPage()
    failed.url = ANJUKE_URL  # A failed get can leave a valid-looking page in place.
    pages.extend([failed, healthy])

    failed.get = lambda url, **kwargs: False

    options = dict(
        provider="anjuke",
        city="杭州",
        cookie_file=tmp_path / "missing",
        headless=True,
        connections=manager,
    )
    with pytest.raises(source.ListingSourceError) as exc:
        browser.fetch_browser_page(ANJUKE_URL, **options)
    assert exc.value.code == "source_unavailable"
    assert failed.closed
    assert failed.data_dir == tmp_path / "profiles" / "anjuke"
    assert failed.data_dir.is_dir()
    assert browser.fetch_browser_page(ANJUKE_URL, **options) == (
        ANJUKE_URL,
        healthy.html,
    )
    assert browser.fetch_browser_page(ANJUKE_URL, **options) == (
        ANJUKE_URL,
        healthy.html,
    )
    assert launches == [failed, healthy]
    assert healthy.calls == [ANJUKE_URL, ANJUKE_URL]


def test_pool_shutdown_prevents_new_browser_while_closing(tmp_path, pooled_pages):
    pages, launches, manager = pooled_pages
    page = PooledPage()
    pages.append(page)
    options = dict(
        provider="anjuke",
        city="杭州",
        cookie_file=tmp_path / "missing",
        headless=True,
        connections=manager,
    )
    browser.fetch_browser_page(ANJUKE_URL, **options)
    closing, release = Event(), Event()

    def quit_page(*, force, del_data):
        closing.set()
        release.wait(3)
        PooledPage.quit(page, force=force, del_data=del_data)

    page.quit = quit_page
    with ThreadPoolExecutor(max_workers=2) as pool:
        shutdown = pool.submit(manager.close)
        try:
            assert closing.wait(3)
            with pytest.raises(source.ListingSourceError) as unavailable:
                manager.require_fetch_browser("anjuke", "杭州")
            assert unavailable.value.code == "source_unavailable"
            fetch = pool.submit(browser.fetch_browser_page, ANJUKE_URL, **options)
        finally:
            release.set()
        shutdown.result(3)
        with pytest.raises(source.ListingSourceError) as exc:
            fetch.result(3)
    assert exc.value.code == "source_unavailable"
    assert page.closed and launches == [page]
    assert page.data_dir.is_dir()


@pytest.mark.parametrize("existing_cookie", [False, True])
def test_persistent_pool_only_seeds_missing_platform_cookies(
    tmp_path, pooled_pages, existing_cookie
):
    pages, _, manager = pooled_pages
    page = PooledPage(html=beike_card())
    pages.append(page)
    page.native_cookies = [
        {"domain": ".example.test", "name": "foreign", "value": "ok"}
    ]
    native_cookie = BEIKE_COOKIE | {"value": "native"}
    if existing_cookie:
        page.native_cookies.append(native_cookie)
    path = tmp_path / "beike_hz.json"
    path.write_text(json.dumps([BEIKE_COOKIE]), encoding="utf-8")
    for _ in range(2):
        assert browser.fetch_browser_page(
            BEIKE_URL,
            provider="beike",
            city="杭州",
            cookie_file=path,
            headless=True,
            connections=manager,
        ) == (BEIKE_URL, page.html)
    assert page.calls == (
        [BEIKE_URL, BEIKE_URL]
        if existing_cookie
        else ["seed_cookies", BEIKE_URL, BEIKE_URL]
    )
    assert page.native_cookies[-1] == (
        native_cookie if existing_cookie else BEIKE_COOKIE
    )
    assert page.native_cookies[0]["name"] == "foreign"


def test_pool_replaces_only_the_provider_with_new_headless_or_profile(
    tmp_path, pooled_pages
):
    pages, launches, manager = pooled_pages
    first, other, visible, relocated = (PooledPage() for _ in range(4))
    other.html = beike_card(reference="LJ54321")
    pages.extend([first, other, visible, relocated])
    options = dict(
        provider="anjuke",
        city="杭州",
        cookie_file=tmp_path / "missing",
        connections=manager,
    )
    lianjia = browser.rental_url("lianjia", "hz")
    browser.fetch_browser_page(ANJUKE_URL, headless=True, **options)
    browser.fetch_browser_page(
        lianjia, headless=True, **(options | {"provider": "lianjia"})
    )
    browser.fetch_browser_page(ANJUKE_URL, headless=False, **options)
    assert first.closed and not visible.closed and not other.closed
    assert visible.data_dir == first.data_dir and not visible.headless

    custom = tmp_path / "custom" / "anjuke"
    browser.fetch_browser_page(
        ANJUKE_URL, headless=False, profile_dir=custom, **options
    )
    assert visible.closed and not other.closed
    assert relocated.data_dir == custom
    assert launches == [first, other, visible, relocated]
    manager.close_provider_browser("anjuke")
    assert relocated.closed and custom.is_dir() and first.data_dir.is_dir()
    assert not other.closed


def test_interactive_browser_releases_pool_and_blocks_fetch_until_closed(
    tmp_path, pooled_pages
):
    pages, launches, manager = pooled_pages
    pooled, interactive, after = (PooledPage() for _ in range(3))
    pages.extend([pooled, interactive, after])
    options = dict(
        provider="anjuke",
        city="杭州",
        cookie_file=tmp_path / "missing",
        headless=True,
        connections=manager,
    )
    browser.fetch_browser_page(ANJUKE_URL, **options)
    with (
        pytest.raises(RuntimeError, match="manual session interrupted"),
        manager.interactive_browser_page("anjuke", profile_dir=pooled.data_dir) as page,
    ):
        assert pooled.closed and page is interactive and not page.headless
        assert page.data_dir == pooled.data_dir
        with pytest.raises(browser.BrowserAuthInProgress) as error:
            browser.fetch_browser_page(ANJUKE_URL, **options)
        assert error.value.code == "source_verification_required"
        assert launches == [pooled, interactive]
        raise RuntimeError("manual session interrupted")
    assert interactive.closed
    assert browser.fetch_browser_page(ANJUKE_URL, **options) == (ANJUKE_URL, after.html)
    assert after.data_dir == pooled.data_dir


def test_fetch_fails_fast_when_another_process_owns_profile(tmp_path, pooled_pages):
    _, launches, manager = pooled_pages
    profile = browser.profile_path(tmp_path, "anjuke")
    with browser.profile_lease(profile), pytest.raises(browser.BrowserAuthInProgress):
        browser.fetch_browser_page(
            ANJUKE_URL,
            provider="anjuke",
            city="杭州",
            cookie_file=tmp_path / "missing",
            headless=True,
            profile_dir=profile,
            connections=manager,
        )
    assert not launches


def test_browser_paces_navigation_after_profile_launch(browser_config, filters):
    page = PooledPage()
    browser_config.min_interval_seconds = 1.5
    now = [100.0]
    requests = []

    def launch(data_dir, *, headless, persistent):
        now[0] += 3
        page.persistent = persistent
        return page

    def sleep(seconds):
        now[0] += seconds

    def get(url, **kwargs):
        requests.append(now[0])
        PooledPage.get(page, url, **kwargs)

    page.get = get
    manager = browser.PlatformConnectionManager(page_factory=launch)
    throttle = source_throttle.SourceThrottle(monotonic=lambda: now[0], sleep=sleep)
    search = make_search(browser_config, connections=manager, throttle=throttle)
    try:
        for keyword in ("西溪", "西湖"):
            search.search_external(filters, providers=["anjuke"], keyword=keyword)
        assert requests == [103.0, 104.5]
    finally:
        manager.close()


@pytest.mark.parametrize(
    ("warmup_result", "warmup_url", "valid"),
    [
        (False, "https://hz.ke.com/", False),
        (None, "https://sh.ke.com/", False),
        (None, "https://hz.ke.com/", True),
    ],
)
def test_cookie_warmup_checks_navigation_before_writing(
    warmup_result, warmup_url, valid
):
    page = PooledPage(html=beike_card())
    writes = []

    def fail_browser_set(cookies):
        raise RuntimeError("browser-level cookie setting is unavailable")

    def get(url, **kwargs):
        PooledPage.get(page, url, **kwargs)
        if url == "https://hz.ke.com/":
            page.url = warmup_url
            return warmup_result

    page.browser = SimpleNamespace(set=SimpleNamespace(cookies=fail_browser_set))

    class CookieSetter:
        clear = page.clear_cookies

        def __call__(self, cookies):
            writes.append(cookies)

    page.set.cookies = CookieSetter()
    page.get = get
    options = dict(provider="beike", url=BEIKE_URL, pooled=True)
    if valid:
        apply_cookies(page, [BEIKE_COOKIE], **options)
        assert writes == [[BEIKE_COOKIE]]
    else:
        with pytest.raises(RuntimeError, match="Cookie origin navigation failed"):
            apply_cookies(page, [BEIKE_COOKIE], **options)
        assert not writes
    assert page.calls == ["clear_cookies", "https://hz.ke.com/"]


@pytest.mark.parametrize(
    ("provider", "final_url", "valid"),
    [
        ("anjuke", f"{ANJUKE_URL}fangyuan/", False),
        ("anjuke", f"{ANJUKE_URL}fangyuan/p20/", False),
        ("anjuke", f"{ANJUKE_URL}fangyuan/p2/", True),
        ("beike", f"{BEIKE_URL}pg20rsx/", False),
        ("beike", "https://hz.zu.ke.com/zufang/pg2rsx/", True),
        ("lianjia", "https://hz.lianjia.com/zufang/?next=/zufang/pg2/", False),
        ("lianjia", "https://hz.lianjia.com/zufang/pg2/", True),
    ],
)
def test_fetch_checks_final_page_number(tmp_path, provider, final_url, valid):
    path = tmp_path / "cookies.json"
    if provider == "beike":
        path.write_text(json.dumps([BEIKE_COOKIE]), encoding="utf-8")
    html = anjuke_card() if provider == "anjuke" else beike_card()
    page = SimpleNamespace(
        url=final_url,
        html=html,
        browser=SimpleNamespace(set=SimpleNamespace(cookies=lambda items: None)),
        get=lambda url, **kwargs: None,
    )

    page.cookies = lambda **kwargs: []
    page.quit = lambda **kwargs: None
    manager = browser.PlatformConnectionManager(
        page_factory=lambda *a, **kw: page, monotonic=iter([0, 4]).__next__
    )
    url = browser.rental_url(provider, "hz", page=2, keyword="x")
    options = dict(
        provider=provider,
        city="杭州",
        cookie_file=path,
        headless=True,
        connections=manager,
    )
    if valid:
        assert browser.fetch_browser_page(url, **options) == (final_url, html)
    else:
        with pytest.raises(source.ListingSourceError) as exc:
            browser.fetch_browser_page(url, **options)
        assert exc.value.code == "source_unavailable"
    manager.close()


@pytest.mark.parametrize("city", ["hz", "杭州"])
def test_setup_cli_waits_for_user_and_writes_only_platform_cookies(
    city, browser_config, monkeypatch, capsys
):
    actions = []
    page = SimpleNamespace(
        url=BEIKE_URL,
        html=beike_card(),
        cookies=lambda **kwargs: [
            BEIKE_COOKIE,
            {"domain": "example.test", "name": "other", "value": "fixture"},
        ],
        get=lambda url, **kwargs: actions.append(url),
    )

    def launch(data_dir, *, headless, persistent):
        assert persistent and not headless
        assert Path(data_dir) == Path(browser_config.profile_dir) / "beike"
        return page

    page.quit = lambda **kwargs: None

    browser_config.profile_dir = str(Path(browser_config.cookie_dir) / "custom")
    source_throttle.record_failure(
        "beike", source.ListingSourceError("source_unavailable", "离线", 502), 45
    )
    manager = browser.PlatformConnectionManager(
        page_factory=launch, settings=lambda: browser_config
    )
    monkeypatch.setattr(browser, "connection_manager", manager)
    monkeypatch.setattr("builtins.input", lambda _: actions.append("enter"))
    monkeypatch.setattr(
        "sys.argv", ["setup_cookies", "--provider", "beike", "--city", city]
    )
    assert setup_cookies.main() == 0
    assert actions == [BEIKE_URL, "enter"]
    path = browser.cookie_path(browser_config.cookie_dir, "beike", "hz")
    assert json.loads(path.read_text(encoding="utf-8")) == [BEIKE_COOKIE]
    assert "已保存 1 个 Cookie" in capsys.readouterr().out
    assert source_throttle.check_cooldown("beike") is None


@pytest.mark.parametrize(
    ("final_url", "expected"),
    [
        ("https://hz.lianjia.com/zufang/", 1),
        ("https://nb.lianjia.com/zufang/pg2/", 1),
        ("https://hz.lianjia.com/zufang/pg2/", 0),
    ],
)
def test_lianjia_setup_cli_saves_only_from_city_page_two(
    final_url, expected, browser_config, monkeypatch
):
    calls = []
    cookie = BEIKE_COOKIE | {"domain": ".lianjia.com"}
    page = SimpleNamespace(
        url=final_url,
        html=beike_card(),
        cookies=lambda **kwargs: [cookie],
        get=lambda url, **kwargs: calls.append(url),
    )

    def launch(data_dir, *, headless, persistent):
        assert persistent and not headless
        return page

    page.quit = lambda **kwargs: None
    manager = browser.PlatformConnectionManager(
        page_factory=launch, settings=lambda: browser_config
    )
    monkeypatch.setattr(browser, "connection_manager", manager)
    monkeypatch.setattr("builtins.input", lambda _: None)
    monkeypatch.setattr(
        "sys.argv", ["setup_cookies", "--provider", "lianjia", "--city", "hz"]
    )
    assert setup_cookies.main() == expected
    assert calls == ["https://hz.lianjia.com/zufang/pg2/"]
    path = browser.cookie_path(browser_config.cookie_dir, "lianjia", "hz")
    if expected == 0:
        assert json.loads(path.read_text(encoding="utf-8")) == [cookie]
    else:
        assert not path.exists()


def test_merge_is_sorted_and_filters_hard_constraints(local_sources, filters):
    pages, _, search = local_sources
    pages["anjuke"] += anjuke_card("5200", "910")
    result = search.search_external(filters)
    assert not result.matches and result.empty_reason == "lease_unconfirmed"
    assert [row.monthly_rent_cny for row in result.pending_confirmation] == [2100, 2800]
    assert [
        (row.provider, row.count, row.status) for row in result.source_statuses
    ] == [("anjuke", 1, "ok"), ("beike", 1, "ok")]
    assert not result.partial
    assert (
        search.search_external(
            filters.model_copy(update={"max_monthly_rent_cny": 2000})
        ).empty_reason
        == "over_budget"
    )


def test_partial_and_all_failures_are_distinct(local_sources, filters):
    pages, _, search = local_sources
    pages["beike"] = "<p>请登录后浏览租房信息</p>"
    result = search.search_external(filters)
    assert result.partial
    assert [item.status for item in result.source_statuses] == ["ok", "auth_required"]
    assert "setup_cookies" in result.source_statuses[1].message
    pages["anjuke"] = "人机验证"
    with pytest.raises(source.ListingSourceError) as exc:
        search.search_external(filters, refresh=True)
    assert exc.value.code == "source_verification_required"


def test_anjuke_normalizes_keyword_before_navigation_and_reuses_cache(
    local_sources, filters
):
    _, calls, search = local_sources
    search.search_external(
        filters, providers=["anjuke"], keyword=" 滨江区　 滨盛路  周边附近 "
    )
    hit = search.search_external(filters, providers=["anjuke"], keyword="滨江区 滨盛路")

    assert parse_qs(urlsplit(calls[0][1]).query) == {"q": ["滨江区 滨盛路"]}
    assert len(calls) == 1 and hit.cache_status == "hit"


def test_browser_cache_separates_keyword_and_provider_and_refreshes(
    cached_sources, local_sources, filters, caplog
):
    redis, _ = cached_sources
    pages, calls, search = local_sources
    keyword = "西湖/西溪"
    initial = search.search_external(filters, keyword=keyword)
    assert initial.cache_status == "live"
    assert set(redis.data) == {
        f"rent_agent:{provider}:listings:hz:{sha256(keyword.encode()).hexdigest()}"
        for provider in ("anjuke", "beike")
    }
    hit = search.search_external(filters, keyword=keyword)
    assert hit.cache_status == "hit" and hit.cached_at
    assert hit.pending_confirmation == initial.pending_confirmation and len(calls) == 2
    pages["anjuke"] = anjuke_card("2350")
    refreshed = search.search_external(
        filters, keyword=keyword, refresh=True, providers=["anjuke"]
    )
    assert refreshed.pending_confirmation[0].monthly_rent_cny == 2350
    assert (
        search.search_external(filters, keyword=keyword)
        .pending_confirmation[-1]
        .monthly_rent_cny
        == 2350
    )
    assert len(calls) == 3
    assert search.search_external(filters, providers=["anjuke"]).cache_status == "live"
    redis.offline = True
    assert (
        search.search_external(
            filters, keyword=keyword, providers=["beike"]
        ).cache_status
        == "live"
    )
    assert "External listing cache GET failed" in caplog.text
    assert "External listing cache SET failed" in caplog.text


def test_stale_browser_hit_returns_while_single_revalidation_is_blocked(
    browser_config, cached_sources, filters
):
    _, cache = cached_sources
    old = datetime.now(UTC) - timedelta(seconds=100)
    cached = browser.parse_anjuke_html(
        anjuke_card(), city="杭州", page_url=ANJUKE_URL, queried_at=old
    )
    cache.set_provider_listings(
        "anjuke", "hz", "西湖", CachedRooms(fetched_at=old, listings=cached)
    )
    live_started, allow_live = Event(), Event()
    live_calls, workers = [], []

    def fetch(url, *, before_navigation, **kwargs):
        before_navigation()
        live_calls.append(url)
        live_started.set()
        assert allow_live.wait(5)
        return url, anjuke_card(rent="2,400")

    def dispatch(task):
        worker = Thread(target=task, daemon=True)
        workers.append(worker)
        worker.start()

    search = make_search(
        browser_config, cache=cache, browser_fetch=fetch, submit_revalidation=dispatch
    )
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            tasks = [
                pool.submit(
                    search.search_external,
                    filters,
                    providers=["anjuke"],
                    keyword="西湖",
                )
                for _ in range(3)
            ]
            try:
                assert live_started.wait(3)
                for task in tasks:
                    stale = task.result(timeout=3)
                    (status,) = stale.source_statuses
                    assert (
                        status.cache_status == "hit"
                        and status.stale
                        and status.revalidating
                    )
                    assert stale.revalidating and status.updated_at == old
                    assert stale.pending_confirmation[0].monthly_rent_cny == 2800
                assert len(live_calls) == len(workers) == 1
            finally:
                allow_live.set()
    finally:
        for worker in workers:
            worker.join(timeout=3)
            assert not worker.is_alive()

    fresh = search.search_external(filters, providers=["anjuke"], keyword="西湖")
    (status,) = fresh.source_statuses
    assert status.cache_status == "hit" and not status.stale and not status.revalidating
    assert status.updated_at > old and not fresh.revalidating
    assert fresh.pending_confirmation[0].monthly_rent_cny == 2400


@pytest.mark.parametrize(
    ("provider", "reference"), [("anjuke", ANJUKE_ID), ("beike", BEIKE_ID)]
)
def test_resolve_browser_listing_uses_snapshot_or_live_and_rechecks_budget(
    provider, reference, cached_sources, local_sources, filters
):
    _, cache = cached_sources
    pages, calls, search = local_sources
    keyword = "西湖"
    selection = source.ExternalSave(
        **filters.model_dump(), provider=provider, reference=reference, keyword=keyword
    )
    first = search.resolve_external(selection)
    assert first.external_source.provider == provider and len(calls) == 1
    assert search.resolve_external(selection) == first and len(calls) == 1
    with pytest.raises(source.ListingSourceError) as exc:
        search.resolve_external(
            selection.model_copy(update={"max_monthly_rent_cny": 1000})
        )
    assert (exc.value.code, exc.value.status) == ("source_offer_changed", 409)
    other_reference = "12346"
    card = anjuke_card if provider == "anjuke" else beike_card
    pages[provider] = card("2300", other_reference)
    second = search.resolve_external(
        selection.model_copy(update={"reference": other_reference})
    )
    assert second.external_source.reference == other_reference and len(calls) == 2
    assert cache.get_provider_listings(provider, "hz", keyword).listings == [second]
    with pytest.raises(source.ListingSourceError) as exc:
        search.resolve_external(selection)
    assert (exc.value.code, exc.value.status) == ("source_offer_missing", 404)


def test_concurrent_browser_searches_share_the_live_fetch_without_redis(
    browser_config, filters
):
    first_started = Event()
    second_read = Event()
    calls = []

    class ObservedCache(ExternalListingCache):
        def get_json(self, key, model):
            entry = super().get_json(key, model)
            if first_started.is_set():
                assert entry is None
                second_read.set()
            return entry

    def fetch(url, *, before_navigation, **kwargs):
        before_navigation()
        calls.append(url)
        first_started.set()
        assert second_read.wait(timeout=5)
        return url, anjuke_card()

    search = make_search(browser_config, cache=ObservedCache(), browser_fetch=fetch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(search.search_external, filters, providers=["anjuke"])
        assert first_started.wait(timeout=5)
        second = pool.submit(search.search_external, filters, providers=["anjuke"])
        assert first.result(timeout=5) == second.result(timeout=5)
    assert len(calls) == 1


def test_validates_config_and_references(filters):
    assert source.ListingSourceSettings(
        provider="beike, anjuke,beike"
    ).enabled_providers() == ["beike", "anjuke"]
    assert source.ListingSourceSettings(provider="all").enabled_providers() == [
        "guanyu",
        "fang",
        "wellcee",
        "anjuke",
        "beike",
        "lianjia",
    ]
    with pytest.raises(ValidationError):
        source.ListingSourceSettings(provider="anjuke,unknown")
    for provider, reference in [
        ("anjuke", "../10"),
        ("beike", "x" * 65),
        ("guanyu", "HZ123"),
    ]:
        with pytest.raises(ValidationError):
            source.ExternalSave(
                **filters.model_dump(), provider=provider, reference=reference
            )


@pytest.mark.anyio
async def test_sources_metadata_and_repeated_or_comma_separated_providers(
    browser_config, local_sources, filters, monkeypatch
):
    _, calls, search = local_sources
    monkeypatch.setattr(source, "get_listing_source_orchestrator", lambda: search)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        base = "/api/listings/external"
        meta = await client.get(f"{base}/sources", params={"city": "杭州"})
        assert meta.status_code == 200
        assert meta.headers["Cache-Control"] == "no-store"
        data = meta.json()
        assert data["enabled_providers"] == ["anjuke", "beike"]
        assert "武汉" in data["supported_cities"]
        rows = {item["provider"]: item for item in data["sources"]}
        assert list(rows) == ["guanyu", "fang", "wellcee", "anjuke", "beike", "lianjia"]
        for provider, label in (("fang", "房天下"), ("wellcee", "Wellcee")):
            assert rows[provider] == {
                "provider": provider,
                "label": label,
                "enabled": False,
                "supports_city": True,
                "requires_cookie": False,
                "cookie_ready": True,
                "setup_command": None,
            }
        assert rows["beike"]["requires_cookie"] and rows["beike"]["cookie_ready"]
        assert rows["beike"]["setup_command"].endswith("--provider beike --city 杭州")
        assert not rows["anjuke"]["requires_cookie"] and not rows["guanyu"]["enabled"]
        invalid_city = await client.get(f"{base}/sources", params={"city": "宁波"})
        assert not any(row["supports_city"] for row in invalid_city.json()["sources"])

        for providers in ("beike,anjuke", ["beike", "anjuke"]):
            results = await client.get(
                f"{base}/search",
                params=filters.model_dump()
                | {"providers": providers, "keyword": " 西湖/干道 "},
            )
            assert results.status_code == 200
            assert [item["provider"] for item in results.json()["source_statuses"]] == [
                "beike",
                "anjuke",
            ]
        bad_query = await client.get(
            f"{base}/search", params=filters.model_dump() | {"providers": "unknown"}
        )
        assert bad_query.status_code == 422
        # Saved Beike cookie from Hangzhou is automatically reused in Shanghai.
        shared_cookie_search = await client.get(
            f"{base}/search",
            params=filters.model_dump() | {"city": "上海", "providers": "beike"},
        )
        assert shared_cookie_search.status_code == 200
        browser.cookie_path(browser_config.cookie_dir, "beike", "hz").unlink()
        unauthorized = await client.get(
            f"{base}/search",
            params=filters.model_dump() | {"city": "上海", "providers": "beike"},
        )
        assert unauthorized.status_code == 401
        assert unauthorized.json()["detail"]["setup_command"].endswith("--city 上海")
    assert len(calls) == 3
    urls = [url for _, url in calls]
    assert f"{ANJUKE_URL}fangyuan/?q=%E8%A5%BF%E6%B9%96%2F%E5%B9%B2%E9%81%93" in urls
    assert f"{BEIKE_URL}rs%E8%A5%BF%E6%B9%96%2F%E5%B9%B2%E9%81%93/" in urls


def test_empty_results_with_login_chrome_and_sso_redirect_urls():
    empty_with_chrome = (
        "<header>请登录 账号登录 验证码</header>"
        "<main><div>没有找到相关房源</div></main>"
        "<footer>扫码登录</footer>"
    )
    assert (
        browser.parse_anjuke_html(
            empty_with_chrome, city="杭州", page_url=ANJUKE_URL, queried_at=NOW
        )
        == []
    )
    assert (
        browser.parse_beike_html(
            empty_with_chrome, city="杭州", page_url=BEIKE_URL, queried_at=NOW
        )
        == []
    )

    for parser, redirect_url, code in [
        (
            browser.parse_beike_html,
            "https://clogin.ke.com/login",
            "source_auth_required",
        ),
        (
            browser.parse_anjuke_html,
            "https://passport.58.com/login",
            "source_verification_required",
        ),
    ]:
        with pytest.raises(source.ListingSourceError) as exc:
            parser("<html></html>", city="杭州", page_url=redirect_url, queried_at=NOW)
        assert exc.value.code == code


def test_anjuke_rejects_non_listing_fallback_links():
    bad_cards = """
    <article class="zu-itemmod">
      <h3>滨江区租房</h3>
      <a href="/fangyuan/binjiang">滨江</a>
      <a href="/fangyuan/p2">下一页</a>
      <a href="/community/view/12345">小区</a>
      <span class="price">2800 元/月</span>
    </article>
    """
    assert (
        browser.parse_anjuke_html(
            bad_cards, city="杭州", page_url=ANJUKE_URL, queried_at=NOW
        )
        == []
    )


def test_browser_fetch_waits_for_async_cards_despite_header_login_text(tmp_path):
    snapshots = [
        "<header>请登录</header><div class='loading'>加载中</div>",
        "<header>请登录</header>" + anjuke_card(),
    ]

    class DelayedPage:
        url = ANJUKE_URL
        browser = SimpleNamespace(set=SimpleNamespace(cookies=lambda items: None))

        def __init__(self):
            self.reads = 0

        def get(self, url, **kwargs):
            self.url = url

        @property
        def html(self):
            index = min(self.reads, len(snapshots) - 1)
            self.reads += 1
            return snapshots[index]

    delayed = DelayedPage()

    delayed.quit = lambda **kwargs: None
    manager = browser.PlatformConnectionManager(
        page_factory=lambda *a, **kw: delayed, sleep=lambda _: None
    )
    final_url, html = browser.fetch_browser_page(
        ANJUKE_URL,
        provider="anjuke",
        city="杭州",
        cookie_file=tmp_path / "anjuke_hz.json",
        headless=True,
        connections=manager,
    )
    manager.close()
    assert final_url == ANJUKE_URL
    assert delayed.reads == 2
    assert (
        len(
            browser.parse_anjuke_html(
                html, city="杭州", page_url=final_url, queried_at=NOW
            )
        )
        == 1
    )


def test_partial_status_includes_setup_command_and_save_refresh_bypasses_cache(
    browser_config, local_sources, filters
):
    _, _, search = local_sources
    browser.cookie_path(browser_config.cookie_dir, "beike", "hz").unlink()
    result = search.search_external(filters)
    statuses = {item.provider: item for item in result.source_statuses}
    assert statuses["anjuke"].status == "ok"
    assert statuses["beike"].status == "auth_required"
    assert statuses["beike"].setup_command == browser.setup_command("beike", "杭州")


def test_resolve_external_with_refresh_refetches_browser_offer(
    cached_sources, local_sources, filters
):
    pages, calls, search = local_sources
    first = search.search_external(filters, providers=["anjuke"])
    assert first.pending_confirmation[0].monthly_rent_cny == 2800
    assert len(calls) == 1

    pages["anjuke"] = anjuke_card("2500")
    cached_save = search.resolve_external(
        source.ExternalSave(
            **filters.model_dump(), provider="anjuke", reference=ANJUKE_ID
        )
    )
    assert cached_save.monthly_rent_cny == 2800
    assert len(calls) == 1

    refreshed_save = search.resolve_external(
        source.ExternalSave(
            **filters.model_dump(),
            provider="anjuke",
            reference=ANJUKE_ID,
            refresh=True,
        )
    )
    assert refreshed_save.monthly_rent_cny == 2500
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("headless", "expected_load_mode", "expected_page_load"),
    [(True, "eager", 10), (False, "normal", 30)],
)
def test_browser_page_uses_normal_load_mode_for_interactive_sessions(
    monkeypatch, headless, expected_load_mode, expected_page_load
):
    captured = {}

    class FakePage:
        def __init__(self, options):
            captured["options"] = options
            self.browser = SimpleNamespace(
                process_id=None,
                _is_exists=False,
                _driver=SimpleNamespace(run=self.close, stop=lambda: None),
                _all_drivers={},
            )
            self.closed = False

        def close(self, command, *, _timeout):
            assert command == "Browser.close"
            self.closed = True

    monkeypatch.setattr("DrissionPage.ChromiumPage", FakePage)

    with browser.browser_page(headless=headless) as page:
        assert isinstance(page, FakePage)
        options = captured["options"]
        profile = Path(options.user_data_path)
        assert profile.is_dir()

    assert page.closed and not profile.exists()
    assert options.is_headless is headless
    assert options.load_mode == expected_load_mode
    assert options.timeouts["page_load"] == expected_page_load
    assert "--disable-blink-features=AutomationControlled" in options.arguments


def test_persistent_chromium_options_keep_custom_data_directory(monkeypatch, tmp_path):
    class FakeOptions:
        def __init__(self, *, read_file):
            assert not read_file

        def set_local_port(self, port):
            assert isinstance(port, int) and port > 0

        def set_user_data_path(self, path):
            self.path = Path(path)

        def headless(self, headless):
            assert headless

        def set_argument(self, *_):
            pass

        def set_timeouts(self, **_):
            pass

        def set_load_mode(self, _):
            pass

    monkeypatch.setitem(
        sys.modules, "DrissionPage", SimpleNamespace(ChromiumOptions=FakeOptions)
    )
    path = tmp_path / "profiles" / "beike"
    options = build_chromium_options(str(path), headless=True, persistent=True)
    assert options.path == path and path.is_dir()


def test_beike_fetch_accepts_zu_ke_com_redirect(tmp_path):
    cookie = tmp_path / "beike_hz.json"
    cookie.write_text(json.dumps([BEIKE_COOKIE]), encoding="utf-8")
    page = SimpleNamespace(
        url="https://hz.zu.ke.com/zufang/",
        html=beike_card(),
        browser=SimpleNamespace(set=SimpleNamespace(cookies=lambda items: None)),
        get=lambda url, **kwargs: None,
    )

    page.cookies = lambda **kwargs: []
    page.quit = lambda **kwargs: None
    manager = browser.PlatformConnectionManager(page_factory=lambda *a, **kw: page)
    final_url, html = browser.fetch_browser_page(
        BEIKE_URL,
        provider="beike",
        city="杭州",
        cookie_file=cookie,
        headless=True,
        connections=manager,
    )
    manager.close()
    assert final_url == "https://hz.zu.ke.com/zufang/"
    assert (
        len(
            browser.parse_beike_html(
                html, city="杭州", page_url=final_url, queried_at=NOW
            )
        )
        == 1
    )


def test_parse_lianjia_extracts_floor_tags_and_skips_placeholder_photo():
    lianjia_url = "https://hz.lianjia.com/zufang/"
    html = """
    <div class="content__list--item">
      <a class="content__list--item--aside" href="/zufang/HZ2087413515508776960.html">
        <img
          data-src="https://image1.ljcdn.com/lease-image/house/demo.jpg"
          src="https://s1.ljcdn.com/matrix_pc/dist/pc/src/resource/default/250-182.png?_v=1"
        />
      </a>
      <div class="content__list--item--main">
        <p class="content__list--item--title">
          <a href="/zufang/HZ2087413515508776960.html">整租·滨江科技园 2室1厅 南</a>
        </p>
        <p class="content__list--item--des">
          <a href="/zufang/binjiang/">滨江区</a>-<a href="/zufang/changhe/">长河</a>-<a href="/zufang/c1/">滨江科技园</a>
          <i>/</i> 68.5㎡ <i>/</i> 南 <i>/</i> 2室1厅1卫
          <span class="hide"><i>/</i> 高楼层 （23层）</span>
        </p>
        <p class="content__list--item--bottom oneline">
          <i>近地铁</i><i>精装</i><i>押一付一</i><i>随时看房</i><i>近地铁</i><i>单间</i>
        </p>
        <span class="content__list--item-price"><em>3200</em> 元/月</span>
      </div>
    </div>
    """
    [row] = browser.parse_lianjia_html(
        html, city="杭州", page_url=lianjia_url, queried_at=NOW
    )
    assert row.source_name == "链家"
    assert row.district == "滨江区"
    assert row.layout == "2室1厅1卫"
    assert row.area_sqm == 69
    assert row.monthly_rent_cny == 3200
    assert row.external_source.provider == "lianjia"
    assert row.external_source.reference == "HZ2087413515508776960"
    assert row.external_source.floor == "高楼层（23层）"
    assert row.external_source.tags == [
        "近地铁",
        "精装",
        "押一付一",
        "随时看房",
        "单间",
    ]
    assert (
        str(row.external_source.photo_url)
        == "https://image1.ljcdn.com/lease-image/house/demo.jpg"
    )


@pytest.mark.parametrize(
    ("description", "floor"),
    [
        ("中层(共18层)", "中层(共18层)"),
        ("7层(共18层)", "7层(共18层)"),
        ("7层（共18层）", "7层（共18层）"),
        ("总共18层", None),
    ],
)
def test_parse_anjuke_extracts_floor_and_tags(description, floor):
    html = f"""
    <article class="zu-itemmod" link="https://hz.zu.anjuke.com/fangyuan/998877">
      <h3>西湖精装一居</h3>
      <div class="details-item"><span>1室1厅</span><span>42㎡</span><span>{description}</span></div>
      <div class="details-item"><address>西湖区 文三路88号</address></div>
      <div class="cls-irrelevant">户型亮点</div>
      <p class="details-item bot-tag"><span>整租</span><span>1室1厅</span><span>建面42㎡</span></p>
      <div class="item-condition"><span>近地铁</span><span>3100元/月</span><span>5元/天</span></div>
      <span class="tag">民水民电</span>
      <span class="price"><b>3100</b> 元/月</span>
    </article>
    """
    [row] = browser.parse_anjuke_html(
        html, city="杭州", page_url=ANJUKE_URL, queried_at=NOW
    )
    assert row.external_source.floor == floor
    assert row.external_source.tags == ["整租", "近地铁", "民水民电"]


@pytest.mark.parametrize("real_image", [False, True])
def test_photo_falls_back_past_placeholders_in_every_attribute(real_image):
    placeholder = "https://image.ljcdn.com/resource/default/250-182.png?size=small"
    src = "https://image.ljcdn.com/room.jpg" if real_image else placeholder
    html = beike_card().replace(
        '<img\n        data-src="https://pic.ljcdn.com.example.test/spoof.jpg"\n'
        '        src="https://image.ljcdn.com/room.jpg?size=small">',
        f'<img data-src="{placeholder}" lazy_src="{placeholder}" src="{src}">',
    )
    [row] = browser.parse_beike_html(
        html, city="杭州", page_url=BEIKE_URL, queried_at=NOW
    )
    photo = row.external_source.photo_url
    assert (str(photo) if photo else None) == (src if real_image else None)


@pytest.mark.parametrize(
    ("provider", "city", "page_url", "allowed", "foreign"),
    [
        ("anjuke", "杭州", ANJUKE_URL, "hz.zu.anjuke.com", "nb.zu.anjuke.com"),
        ("beike", "杭州", BEIKE_URL, "hz.zu.ke.com", "nb.ke.com"),
        (
            "lianjia",
            "杭州",
            "https://hz.lianjia.com/zufang/",
            "hz.lianjia.com",
            "nb.lianjia.com",
        ),
        (
            "lianjia",
            "宁波",
            "https://nb.lianjia.com/zufang/",
            "nb.lianjia.com",
            "hz.lianjia.com",
        ),
    ],
)
def test_parser_accepts_only_detail_hosts_from_current_city(
    provider, city, page_url, allowed, foreign
):
    def card(host, reference):
        if provider == "anjuke":
            return anjuke_card(reference=reference).replace("hz.zu.anjuke.com", host)
        return beike_card(reference=reference).replace(
            'href="/zufang/', f'href="https://{host}/zufang/'
        )

    [listing] = browser.parse_provider_html(
        provider,
        card(foreign, "12345") + card(allowed, "12346"),
        city=city,
        page_url=page_url,
        queried_at=NOW,
    )
    assert listing.city == city
    assert listing.external_source.url.host == allowed
    assert listing.external_source.reference == "12346"


def test_rental_urls_support_pagination_and_lianjia():
    assert browser.rental_url("lianjia", "hz") == "https://hz.lianjia.com/zufang/"
    assert (
        browser.rental_url("lianjia", "hz", page=2)
        == "https://hz.lianjia.com/zufang/pg2/"
    )
    assert (
        browser.rental_url("lianjia", "hz", page=2, keyword="西湖")
        == "https://hz.lianjia.com/zufang/pg2rs%E8%A5%BF%E6%B9%96/"
    )
    assert (
        browser.rental_url("anjuke", "hz", page=2, keyword="西湖")
        == "https://hz.zu.anjuke.com/fangyuan/p2/?q=%E8%A5%BF%E6%B9%96"
    )
    assert (
        browser.rental_url("beike", "sh", page=3, keyword="张江")
        == "https://sh.ke.com/zufang/pg3rs%E5%BC%A0%E6%B1%9F/"
    )


def test_pagination_caches_separate_pages_and_resolves_page2_save(tmp_path, filters):
    config = source.ListingSourceSettings(
        _env_file=None, provider="lianjia", cookie_dir=str(tmp_path), headless=True
    )
    cache = ExternalListingCache()

    page1_html = beike_card("2400", "LJ1001").replace("ke.com", "lianjia.com")
    page2_html = beike_card("2600", "LJ2002").replace("ke.com", "lianjia.com")
    calls = []

    def fake_fetch(url, *, before_navigation, **kwargs):
        before_navigation()
        calls.append(url)
        return url, page2_html if "/pg2/" in url else page1_html

    def anonymous_http(request):
        return httpx.Response(403)

    search = make_search(
        config,
        cache=cache,
        browser_fetch=fake_fetch,
        adapters={
            "lianjia": LianjiaAdapter(transport=httpx.MockTransport(anonymous_http))
        },
    )

    res1 = search.search_external(filters, providers=["lianjia"], page=1)
    res2 = search.search_external(filters, providers=["lianjia"], page=2)
    assert [row.external_source.reference for row in res1.pending_confirmation] == [
        "LJ1001"
    ]
    assert [row.external_source.reference for row in res2.pending_confirmation] == [
        "LJ2002"
    ]
    assert len(calls) == 2

    # Saving an offer loaded on page 2 hits the cached page 2 without re-fetching.
    saved = search.resolve_external(
        source.ExternalSave(
            **filters.model_dump(), provider="lianjia", reference="LJ2002", page=1
        )
    )
    assert saved.external_source.reference == "LJ2002"
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("tied", "rent", "lease"),
    [(False, "4100", None), (False, "3100", 12), (True, "4100", None)],
)
def test_save_prioritizes_newest_matching_snapshot_and_requested_page_on_ties(
    cached_sources, local_sources, filters, tied, rent, lease
):
    _, cache = cached_sources
    _, calls, search = local_sources
    for page, price, min_lease, fetched_at in (
        (2, "2900", None, NOW),
        (5, rent, lease, NOW if tied else NOW + timedelta(seconds=1)),
    ):
        [listing] = browser.parse_anjuke_html(
            anjuke_card(price),
            city="杭州",
            page_url=ANJUKE_URL,
            queried_at=fetched_at,
        )
        cache.set_provider_listings(
            "anjuke",
            "hz",
            "",
            CachedRooms(
                fetched_at=fetched_at,
                listings=[listing.model_copy(update={"min_lease_months": min_lease})],
            ),
            page=page,
        )
    selection = source.ExternalSave(
        **filters.model_dump(),
        provider="anjuke",
        reference=ANJUKE_ID,
        page=2,
    )
    if tied:
        assert search.resolve_external(selection).monthly_rent_cny == 2900
        selection = selection.model_copy(update={"page": 5})
    with pytest.raises(source.ListingSourceError) as exc:
        search.resolve_external(selection)
    assert exc.value.code == "source_offer_changed"
    assert not calls


@pytest.mark.parametrize("refresh", [False, True])
def test_save_fetches_the_selected_page_on_cache_miss_or_refresh(
    cached_sources, local_sources, filters, refresh
):
    pages, calls, search = local_sources
    if refresh:
        search.search_external(filters, providers=["anjuke"], page=1)
        calls.clear()
    pages["anjuke"] = anjuke_card("4300")
    with pytest.raises(source.ListingSourceError) as exc:
        search.resolve_external(
            source.ExternalSave(
                **filters.model_dump(),
                provider="anjuke",
                reference=ANJUKE_ID,
                page=3,
                refresh=refresh,
            )
        )
    assert exc.value.code == "source_offer_changed"
    assert calls == [("anjuke", f"{ANJUKE_URL}fangyuan/p3/")]


def test_lianjia_allows_direct_first_page_without_cookie_and_detects_login_wall(
    tmp_path,
):
    missing_cookie = tmp_path / "lianjia_hz.json"
    assert browser.read_platform_cookies("lianjia", "杭州", missing_cookie) == []
    with pytest.raises(source.ListingSourceError) as exc:
        browser.parse_lianjia_html(
            "<title>登录</title>",
            city="杭州",
            page_url="https://clogin.lianjia.com/login?service=x",
            queried_at=NOW,
        )
    assert (exc.value.code, exc.value.status) == ("source_auth_required", 401)
    assert "--provider lianjia --city 杭州" in exc.value.setup_command


@pytest.mark.parametrize(
    ("scenario", "http_called", "browser_called"),
    [
        ("success", True, False),
        ("network_error", True, True),
        ("status_error", True, True),
        ("rate_limit", True, False),
        ("wrong_host", True, True),
        ("wall", True, True),
        ("empty", True, True),
        ("saved_cookie", False, True),
        ("keyword", False, True),
        ("page_two", False, True),
        ("existing_profile", False, True),
    ],
)
def test_lianjia_http_fast_path_and_fallback(
    scenario, http_called, browser_called, tmp_path, filters
):
    config = source.ListingSourceSettings(
        _env_file=None, provider="lianjia", cookie_dir=str(tmp_path), headless=True
    )
    cache = ExternalListingCache()
    if scenario == "saved_cookie":
        browser.cookie_path(config.cookie_dir, "lianjia", "hz").touch()

    if scenario == "existing_profile":
        browser.profile_path(tmp_path, "lianjia").mkdir(parents=True)

    http_calls, browser_calls = [], []
    cards = beike_card(reference="LJ2002")
    canonical = browser.rental_url("lianjia", "hz")

    def handle(request):
        url = str(request.url)
        http_calls.append(url)
        assert request.headers.get("Cookie") is None
        if scenario == "network_error":
            raise httpx.ConnectError("fixture", request=request)
        if scenario == "status_error":
            return httpx.Response(403)
        if scenario == "rate_limit":
            return httpx.Response(429)
        if scenario == "wrong_host" and url == canonical:
            return httpx.Response(
                302, headers={"Location": "https://sh.lianjia.com/zufang/"}
            )
        if scenario == "wall":
            return httpx.Response(200, text="<title>账号登录</title>")
        if scenario == "empty":
            return httpx.Response(200, text="<p>暂无房源</p>")
        return httpx.Response(200, text=cards)

    def browser_fetch(url, *, before_navigation, **kwargs):
        before_navigation()
        browser_calls.append(url)
        return url, cards

    search = make_search(
        config,
        cache=cache,
        browser_fetch=browser_fetch,
        adapters={"lianjia": LianjiaAdapter(transport=httpx.MockTransport(handle))},
    )
    page = 2 if scenario == "page_two" else 1
    keyword = "西湖" if scenario == "keyword" else None
    if scenario == "rate_limit":
        with pytest.raises(source.ListingSourceError, match="限制请求频率"):
            search.search_external(filters, page=page, keyword=keyword)
        with pytest.raises(source.ListingSourceError, match="冷却"):
            search.search_external(filters, page=page, keyword=keyword)
        assert http_calls == [canonical] and not browser_calls
        return
    result = search.search_external(filters, page=page, keyword=keyword)
    assert result.pending_confirmation[0].external_source.reference == "LJ2002"
    assert bool(http_calls) is http_called
    assert bool(browser_calls) is browser_called
    if http_called:
        assert http_calls[0] == canonical
    if browser_called:
        assert browser_calls == [
            browser.rental_url("lianjia", "hz", page=page, keyword=keyword)
        ]
    cached = search.search_external(filters, page=page, keyword=keyword)
    assert cached.cache_status == "hit"
