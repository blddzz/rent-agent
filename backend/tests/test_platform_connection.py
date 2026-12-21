import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from urllib.parse import urlsplit

import DrissionPage
import pytest
from bs4 import BeautifulSoup
from DrissionPage.errors import PageDisconnectedError
from filelock import Timeout

from app.integrations import (
    browser_sources,
    html_parsing,
    setup_cookies,
    source_throttle,
)
from app.integrations.listing_source_errors import (
    BrowserAuthInProgress,
    ListingSourceError,
)
from app.integrations.listing_sources import ListingSourceSettings
from app.integrations.platform_connection import (
    PlatformConnectionManager,
    authorization_url,
    profile_lease,
)

CITY = "杭州"
BEIKE_COOKIE = {"domain": ".ke.com", "name": "session", "value": "fixture"}
LIANJIA_COOKIE = BEIKE_COOKIE | {"domain": ".lianjia.com"}
FOREIGN_COOKIE = BEIKE_COOKIE | {"domain": ".lianjia.com.example.test"}
LISTINGS = """
<div class="content__list--item">
  <p class="content__list--item--title"><a href="/zufang/HZ123.html">测试房源</a></p>
  <span class="content__list--item-price">2,500 元/月</span>
</div>
"""


class FakePage:
    def __init__(self, states=()):
        self.states = iter(states)
        self.current = ("about:blank", "", [])
        self.navigations = []
        self.closed = False
        self.cookie_reads = 0

    def get(self, url, *, retry, timeout):
        assert (retry, timeout) == (0, 10)
        self.navigations.append(url)

    @property
    def url(self):
        self.current = next(self.states, self.current)
        return self.current[0]

    @property
    def html(self):
        return self.current[1]

    def cookies(self, *, all_domains, all_info):
        assert all_domains and all_info
        self.cookie_reads += 1
        return self.current[2]

    def quit(self, *, force, del_data):
        assert not force and not del_data
        self.closed = True


class FakeClock:
    now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def make_manager(tmp_path):
    managers = []

    def make(*pages, clock=None):
        launches = []
        sequence = iter(pages)
        config = SimpleNamespace(cookie_dir=str(tmp_path), profile_dir=None)

        def factory(data_dir, *, headless, persistent):
            assert persistent
            Path(data_dir).mkdir(exist_ok=True)
            launches.append((Path(data_dir), headless))
            return next(sequence)

        dependencies = {}
        if clock is not None:
            dependencies = {"monotonic": clock.monotonic, "sleep": clock.sleep}
        manager = PlatformConnectionManager(
            page_factory=factory, settings=lambda: config, **dependencies
        )
        managers.append(manager)
        return manager, launches

    yield make
    for manager in managers:
        manager.close()


def test_pool_reuses_rebuilds_and_releases_profile(tmp_path, make_manager):
    first, rebuilt = FakePage(), FakePage()
    manager, launches = make_manager(first, rebuilt)
    profile = manager.profile_path(tmp_path, "beike")

    def fetch():
        return manager.acquire_fetch_page(
            "beike", CITY, headless=True, profile_dir=profile
        )

    with fetch() as (page, _):
        assert page is first
    with pytest.raises(RuntimeError, match="browser closed"), fetch() as (page, _):
        assert page is first
        raise RuntimeError("browser closed")

    assert first.closed
    with fetch() as (page, _):
        assert page is rebuilt
    assert launches == [(profile, True), (profile, True)]

    manager.close()
    assert rebuilt.closed and profile.is_dir()
    with profile_lease(profile):
        assert list(profile.iterdir()) == []


@pytest.fixture
def chromium_lifecycle(tmp_path, monkeypatch):
    actions, launches = [], []
    plan = SimpleNamespace(stubborn=False, disconnected=False, mismatched_switch=None)
    processes = {}
    cfg = ListingSourceSettings(_env_file=None, cookie_dir=str(tmp_path))
    url = authorization_url("beike", "hz")

    class Process:
        def __init__(self, pid, args=(), descendants=()):
            self.pid, self.args, self.descendants = pid, args, descendants
            self.running = True

        def is_running(self):
            return self.running

        def cmdline(self):
            actions.append(("inspect", self.pid))
            return self.args

        def children(self, *, recursive):
            assert recursive
            return self.descendants

    user_browser = Process(700, ["msedge.exe", "--remote-debugging-port=9222"])
    processes[user_browser.pid] = user_browser

    def launch(options):
        profile = Path(options.user_data_path)
        assert not any(
            previous.profile == profile and previous.process.running
            for previous in launches
        ), "a previous browser still holds the profile"
        root_pid = 100 + 10 * len(launches)
        child = Process(root_pid + 1)
        host, port = options.address.split(":")
        assert host == "127.0.0.1" and int(port) > 0
        root_port = f"{port}0" if plan.mismatched_switch == "port" else port
        root_profile = (
            profile.with_name(f"{profile.name}-other")
            if plan.mismatched_switch == "profile"
            else profile
        )
        root = Process(
            root_pid,
            [
                "msedge.exe",
                f"--remote-debugging-port={root_port}",
                f"--user-data-dir={root_profile}",
            ],
            [child],
        )
        processes.update({root.pid: root, child.pid: child})

        def cdp(command, *, _timeout):
            assert command == "Browser.close"
            actions.append(("close", root.pid))
            if plan.disconnected:
                raise PageDisconnectedError

        def stop():
            actions.append(("stop", root.pid))

        page = FakePage([(url, LISTINGS, [BEIKE_COOKIE])])
        seeded = []
        page.browser = SimpleNamespace(
            process_id=root.pid,
            _is_exists=False,
            _driver=SimpleNamespace(run=cdp, stop=stop),
            _all_drivers={},
            set=SimpleNamespace(cookies=seeded.extend),
        )
        page.quit = lambda **_: pytest.fail("used DrissionPage's default quit")
        launches.append(
            SimpleNamespace(
                process=root,
                profile=profile,
                headless=options.is_headless,
                seeded=seeded,
            )
        )
        return page

    def wait(processes, *, timeout):
        actions.append(("wait", timeout, {process.pid for process in processes}))
        with pytest.raises(Timeout), profile_lease(launches[-1].profile):
            pytest.fail("lease released before browser exit")
        if not plan.stubborn:
            for process in processes:
                process.running = False
        return [process for process in processes if process.running]

    def terminate(process):
        actions.append(("kill", process.pid))
        process.running = False

    monkeypatch.setattr(DrissionPage, "ChromiumPage", launch)
    return SimpleNamespace(
        actions=actions,
        launches=launches,
        user_browser=user_browser,
        plan=plan,
        config=cfg,
        lifecycle=SimpleNamespace(
            query=processes.__getitem__, wait=wait, terminate=terminate
        ),
    )


@pytest.mark.parametrize("stubborn", [False, True])
def test_browser_handoff_waits_for_only_the_owned_process_tree(
    chromium_lifecycle, stubborn
):
    fake = chromium_lifecycle
    fake.plan.stubborn = stubborn
    fake.plan.disconnected = stubborn
    manager = PlatformConnectionManager(
        settings=lambda: fake.config, process_lifecycle=fake.lifecycle
    )
    profile = manager.profile_path(fake.config.cookie_dir, "beike")

    def verify():
        return manager.verify_and_save_cookies(
            "beike",
            "hz",
            parse_html=browser_sources.parse_provider_html,
            on_waiting=lambda: None,
        )

    result = verify()
    assert [item for item in fake.actions if item[0] != "inspect"] == [
        ("close", 100),
        ("stop", 100),
        ("wait", 4.0, {100, 101}),
        *(
            [("kill", 100), ("kill", 101), ("wait", 4.0, {100, 101})]
            if stubborn
            else []
        ),
    ]
    assert fake.actions.index(("inspect", 100)) < fake.actions.index(("close", 100))
    assert result is not None
    with profile_lease(profile):
        assert manager.load_cookies("beike", CITY, result.cookie_file) == [BEIKE_COOKIE]

    fake.plan.disconnected = False
    url = authorization_url("beike", "hz")
    assert browser_sources.fetch_browser_page(
        url,
        provider="beike",
        city=CITY,
        headless=fake.config.headless,
        profile_dir=profile,
        cookie_file=result.cookie_file,
        connections=manager,
    ) == (url, LISTINGS)
    assert fake.launches[1].seeded == [BEIKE_COOKIE]
    assert verify() is not None  # Replaces the pool before taking the same lease.
    assert [launch.headless for launch in fake.launches] == [False, True, False]
    assert [item[1] for item in fake.actions if item[0] == "close"] == [100, 110, 120]
    assert [item[1] for item in fake.actions if item[0] == "kill"] == (
        [100, 101, 110, 111, 120, 121] if stubborn else []
    )
    assert all(not launch.process.running for launch in fake.launches)
    assert fake.user_browser.running
    with profile_lease(profile):
        assert profile.is_dir()
    manager.close()


@pytest.mark.parametrize("mismatched_switch", ["port", "profile"])
def test_shutdown_does_not_force_terminate_an_unverified_pid(
    chromium_lifecycle, mismatched_switch
):
    fake = chromium_lifecycle
    fake.plan.stubborn = True
    fake.plan.mismatched_switch = mismatched_switch
    manager = PlatformConnectionManager(process_lifecycle=fake.lifecycle)
    profile = manager.profile_path(fake.config.cookie_dir, "beike")

    with manager.interactive_browser_page("beike", profile_dir=profile):
        pass

    assert fake.actions[-2:] == [("close", 100), ("stop", 100)]
    assert fake.launches[0].process.running
    assert all(item[0] in {"inspect", "close", "stop"} for item in fake.actions)
    with profile_lease(profile):
        pass


@pytest.mark.parametrize("stubborn", [False, True])
def test_setup_cli_saves_before_graceful_or_forced_shutdown(
    chromium_lifecycle, monkeypatch, capsys, stubborn
):
    fake = chromium_lifecycle
    fake.plan.stubborn = stubborn
    throttle = source_throttle.SourceThrottle()
    throttle.record_failure(
        "beike", ListingSourceError("source_unavailable", "离线", 502), 45
    )
    manager = PlatformConnectionManager(
        settings=lambda: fake.config,
        process_lifecycle=fake.lifecycle,
        throttle=throttle,
    )
    cookie_file = manager.cookie_path(fake.config.cookie_dir, "beike", "hz")
    original_launch = DrissionPage.ChromiumPage

    def launch(options):
        page = original_launch(options)
        driver = page.browser._driver
        graceful_close = driver.run

        def check_saved(command, *, _timeout):
            assert manager.load_cookies("beike", CITY, cookie_file) == [BEIKE_COOKIE]
            assert throttle.check_cooldown("beike") is None
            graceful_close(command, _timeout=_timeout)

        driver.run = check_saved
        return page

    monkeypatch.setattr(DrissionPage, "ChromiumPage", launch)
    monkeypatch.setattr(browser_sources, "connection_manager", manager)
    monkeypatch.setattr(
        "sys.argv", ["setup_cookies", "--provider", "beike", "--city", CITY]
    )
    monkeypatch.setattr("builtins.input", lambda _: "")

    assert setup_cookies.main() == 0
    assert "已保存 1 个 Cookie" in capsys.readouterr().out
    assert not fake.launches[0].headless and not fake.launches[0].process.running
    assert [item[1] for item in fake.actions if item[0] == "kill"] == (
        [100, 101] if stubborn else []
    )
    with profile_lease(fake.launches[0].profile):
        pass


@pytest.mark.parametrize("action", ["authorize", "disconnect"])
def test_pool_shutdown_failure_blocks_profile_handoff(
    tmp_path, make_manager, monkeypatch, caplog, action
):
    pooled, interactive = FakePage(), FakePage()
    manager, launches = make_manager(pooled, interactive)
    profile = manager.profile_path(tmp_path, "beike")
    cookie_file = manager.cookie_path(str(tmp_path), "beike", "hz")
    manager.save_cookies(cookie_file, [BEIKE_COOKIE])
    fetch = dict(headless=True, profile_dir=profile)
    with manager.acquire_fetch_page("beike", CITY, **fetch):
        marker = profile / "keep.txt"
        marker.touch()

    def handoff():
        if action == "disconnect":
            assert manager.disconnect_platform("beike", "hz")
        else:
            with manager.interactive_browser_page("beike", profile_dir=profile) as page:
                assert page is interactive

    def fail_quit(*, force, del_data):
        assert not force and not del_data
        raise RuntimeError("quit failed before Chromium exited")

    with monkeypatch.context() as patch:
        patch.setattr(pooled, "quit", fail_quit)
        with pytest.raises(RuntimeError, match="before Chromium exited"):
            handoff()
        assert launches == [(profile, True)]
        assert marker.exists() and cookie_file.exists()
        with pytest.raises(Timeout), profile_lease(profile):
            pytest.fail("the profile lease was released after a failed shutdown")
        with (
            pytest.raises(RuntimeError, match="before Chromium exited"),
            manager.acquire_fetch_page("beike", CITY, **fetch),
        ):
            pytest.fail("a failed shutdown left the pooled page available for use")
    assert "Pooled browser shutdown failed for beike (RuntimeError)" in caplog.text

    handoff()
    assert pooled.closed
    if action == "disconnect":
        assert not profile.exists() and not cookie_file.exists()
    else:
        assert launches == [(profile, True), (profile, False)]
    with profile_lease(profile):
        assert not manager.is_disconnecting("beike")


@pytest.mark.parametrize("error", [PageDisconnectedError, ProcessLookupError])
def test_pool_shutdown_allows_already_closed_browser(
    tmp_path, make_manager, monkeypatch, error
):
    pooled = FakePage()
    manager, _ = make_manager(pooled)
    profile = manager.profile_path(tmp_path, "beike")
    with manager.acquire_fetch_page("beike", CITY, headless=True, profile_dir=profile):
        pass

    def already_closed(*, force, del_data):
        assert not force and not del_data
        raise error

    monkeypatch.setattr(pooled, "quit", already_closed)
    assert manager.disconnect_platform("beike", "hz")
    assert not profile.exists()


def test_interactive_reservation_blocks_fetch_without_cooling_down(
    tmp_path, make_manager
):
    interactive = FakePage()
    manager, _ = make_manager(interactive)
    other_manager, launches = make_manager()
    profile = manager.profile_path(tmp_path, "anjuke")

    with (
        pytest.raises(RuntimeError, match="verification window closed"),
        manager.interactive_browser_page("anjuke", profile_dir=profile),
    ):
        for candidate in (manager, other_manager):
            with (
                pytest.raises(BrowserAuthInProgress) as blocked,
                candidate.acquire_fetch_page(
                    "anjuke", CITY, headless=True, profile_dir=profile
                ),
            ):
                pytest.fail("fetch acquired an occupied profile")
            source_throttle.record_failure("anjuke", blocked.value, 45)
            assert source_throttle.check_cooldown("anjuke") is None
        raise RuntimeError("verification window closed")

    assert interactive.closed and not launches
    manager.require_fetch_browser("anjuke", CITY)
    with profile_lease(profile):
        assert profile.is_dir()


def test_fetch_reads_cookie_under_profile_lease_before_launch(
    tmp_path, make_manager, monkeypatch
):
    manager, launches = make_manager()
    profile = manager.profile_path(tmp_path, "beike")
    cookie_file = manager.cookie_path(str(tmp_path), "beike", "hz")
    load = manager.load_cookies

    def load_with_lease(provider, city, path):
        with pytest.raises(Timeout), profile_lease(profile):
            pytest.fail("the fetch had not reserved its profile before reading cookies")
        return load(provider, city, path)

    monkeypatch.setattr(manager, "load_cookies", load_with_lease)
    with (
        pytest.raises(ListingSourceError) as error,
        manager.acquire_fetch_page(
            "beike", CITY, headless=True, profile_dir=profile, cookie_file=cookie_file
        ),
    ):
        pytest.fail("Beike cannot launch after its cookie is removed")
    assert error.value.code == "source_auth_required" and not launches
    with profile_lease(profile):
        assert not profile.exists()


@pytest.mark.parametrize("polling", [False, True])
def test_authorization_checks_target_page_then_saves_only_platform_cookies(
    polling, tmp_path, make_manager
):
    url = authorization_url("lianjia", "hz")
    good = (url, LISTINGS, [LIANJIA_COOKIE, FOREIGN_COOKIE])
    states = (
        [
            ("https://hz.lianjia.com/zufang/", LISTINGS, [LIANJIA_COOKIE]),
            (url, "<main>暂无房源</main>", [LIANJIA_COOKIE]),
            (url, LISTINGS, [FOREIGN_COOKIE]),
            good,
        ]
        if polling
        else [good]
    )
    page, clock = FakePage(states), FakeClock()
    manager, launches = make_manager(page, clock=clock)
    source_throttle.record_failure(
        "lianjia", ListingSourceError("source_unavailable", "离线", 502), 45
    )

    def on_waiting():
        assert page.navigations == [url] and page.cookie_reads == 0

    result = manager.verify_and_save_cookies(
        "lianjia",
        "hz",
        parse_html=browser_sources.parse_provider_html,
        on_waiting=on_waiting,
        timeout=10 if polling else None,
    )
    assert result is not None
    assert result.cookie_count == 1
    assert result.cookie_file == tmp_path / "lianjia_hz.json"
    assert json.loads(result.cookie_file.read_text(encoding="utf-8")) == [
        LIANJIA_COOKIE
    ]
    assert page.closed and launches == [(tmp_path / "profiles" / "lianjia", False)]
    assert clock.now == (3 if polling else 0)
    assert page.cookie_reads == (2 if polling else 1)
    assert source_throttle.check_cooldown("lianjia") is None


def test_disconnect_cancels_authorization_and_removes_cross_city_credentials(
    tmp_path, make_manager
):
    page = FakePage()
    manager, _ = make_manager(page)
    profile = manager.profile_path(tmp_path, "beike")
    waiting = Event()
    source_throttle.record_failure(
        "beike", ListingSourceError("source_unavailable", "离线", 502), 45
    )

    for city in ("sh", "bj"):
        manager.save_cookies(
            manager.cookie_path(str(tmp_path), "beike", city), [BEIKE_COOKIE]
        )
    unrelated = manager.cookie_path(str(tmp_path), "lianjia", "hz")
    manager.save_cookies(unrelated, [LIANJIA_COOKIE])
    primary = manager.cookie_path(str(tmp_path), "beike", "hz")
    assert manager.resolve_cookie_file(str(tmp_path), "beike", "hz") != primary

    with ThreadPoolExecutor(max_workers=1) as executor:
        authorization = executor.submit(
            manager.verify_and_save_cookies,
            "beike",
            "hz",
            parse_html=browser_sources.parse_provider_html,
            on_waiting=waiting.set,
            timeout=5,
        )
        assert waiting.wait(3) and profile.is_dir()
        assert manager.disconnect_platform("beike", "hz")
        assert authorization.result(timeout=3) is None

    assert page.closed and not profile.exists()
    assert unrelated.exists() and not list(tmp_path.glob("beike_*.json"))
    assert manager.resolve_cookie_file(str(tmp_path), "beike", "hz") == primary
    assert source_throttle.check_cooldown("beike") is None
    assert not manager.disconnect_platform("beike", "hz")


def test_disconnect_rejects_path_traversal(tmp_path, make_manager):
    manager, _ = make_manager()
    marker = tmp_path / "keep.json"
    marker.touch()
    for provider, code in (("../other", "hz"), ("beike", "../keep")):
        with pytest.raises(ValueError):
            manager.disconnect_platform(provider, code)
    assert marker.exists()


@pytest.mark.parametrize("provider", ["anjuke", "beike", "lianjia"])
@pytest.mark.parametrize("target_kind", ["symlink", "outside_parent"])
def test_unsafe_cookie_is_skipped_for_primary_fallback_and_load(
    tmp_path, make_manager, monkeypatch, provider, target_kind
):
    manager, _ = make_manager()
    cookie_dir = tmp_path
    primary = manager.cookie_path(str(cookie_dir), provider, "hz")
    other_city = manager.cookie_path(str(cookie_dir), provider, "sh")
    domain = {"anjuke": ".anjuke.com", "beike": ".ke.com", "lianjia": ".lianjia.com"}
    cookies = [BEIKE_COOKIE | {"domain": domain[provider]}]
    external = tmp_path / "unrelated" / "external.json"
    for path in (external, primary, other_city):
        manager.save_cookies(path, cookies)

    # Simulate an unsafe file without requiring Windows symlink privileges.
    if target_kind == "symlink":
        is_symlink = Path.is_symlink
        monkeypatch.setattr(
            Path, "is_symlink", lambda path: path == primary or is_symlink(path)
        )
    else:
        resolve = Path.resolve

        def resolve_path(path, *args, **kwargs):
            return external if path == primary else resolve(path, *args, **kwargs)

        monkeypatch.setattr(Path, "resolve", resolve_path)

    read_text = Path.read_text

    def read(path, *args, **kwargs):
        assert path not in (primary, external)
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    assert manager.resolve_cookie_file(str(cookie_dir), provider, "hz") == other_city
    assert manager.load_cookies(provider, CITY, other_city) == cookies
    assert manager.disconnect_platform(provider, "sh")
    assert not other_city.exists() and primary.exists() and external.exists()
    assert manager.resolve_cookie_file(str(cookie_dir), provider, "bj") != primary
    if provider == "beike":
        with pytest.raises(ListingSourceError) as error:
            manager.load_cookies(provider, CITY, primary)
        assert error.value.code == "source_auth_required"
    else:
        assert manager.load_cookies(provider, CITY, primary) == []


def test_disconnect_checks_profile_target_before_deleting(
    tmp_path, make_manager, monkeypatch
):
    manager, _ = make_manager()
    external = tmp_path / "unrelated-profile"
    external.mkdir()
    marker = external / "keep.txt"
    marker.touch()
    profile = manager.profile_path(tmp_path, "beike")
    profile.parent.mkdir()
    try:
        profile.symlink_to(external, target_is_directory=True)
    except OSError:
        # Windows can restrict symlink creation. Simulate resolving a junction instead.
        original_resolve = Path.resolve

        def resolve(path, *args, **kwargs):
            if path == profile:
                return external
            return original_resolve(path, *args, **kwargs)

        monkeypatch.setattr(Path, "resolve", resolve)

    with pytest.raises(ListingSourceError, match="路径无效"):
        manager.disconnect_platform("beike", "hz")
    assert marker.exists()


@pytest.mark.parametrize(
    ("price", "expected"),
    [
        ("2,500 元/月", 2500),
        ("300 元/月", 300),
        ("299 元/月", None),
        ("4500 元/月起", None),
        ("4500-5000 元/月", None),
        ("4500.50 元/月", None),
        ("4500 元/年", None),
    ],
)
def test_parse_rent_uses_only_single_monthly_amount(price, expected):
    tag = BeautifulSoup(f"<span>{price}</span>", "html.parser").span
    assert html_parsing.parse_rent(tag) == expected


def test_html_fields_ignore_navigation_and_recognize_placeholders():
    html = BeautifulSoup(
        '<header>请登录</header><main class="details" data-city="杭州">'
        "2 室 1 厅 · 68.5 平米 · 高楼层（ 23 层 ）</main>",
        "html.parser",
    )
    body = html_parsing.content_text(html)
    assert body == html_parsing.clean_text(html.main)
    assert html_parsing.attribute(html.main, "data-city") == CITY
    assert html_parsing.attribute(html.main, "class") is None
    assert html_parsing.LAYOUT.search(body)[0] == "2 室 1 厅"
    assert html_parsing.AREA.search(body)[1] == "68.5"
    assert html_parsing.extract_floor(body) == "高楼层（23层）"
    assert html_parsing.extract_floor("总共23层") is None
    image = html_parsing.safe_url(
        "/default/250-182.png?size=small",
        "https://images.ljcdn.com/",
        ("ljcdn.com",),
        photo=True,
    )
    assert html_parsing.PLACEHOLDER_IMAGE.search(urlsplit(image).path)
    assert html_parsing.TAG_NOISE.fullmatch("68.5㎡")
    assert html_parsing.EMPTY_RESULTS.search("暂时没有相关房源")


@pytest.mark.parametrize(
    "url",
    [
        "https://ljcdn.com.example.test/picture.png",
        "https://name@images.ljcdn.com/picture.png",
        "https://images.ljcdn.com:8080/picture.png",
        "http://images.ljcdn.com/picture.png",
        "https://images.ljcdn.com/bad path.png",
    ],
)
def test_photo_urls_must_be_https_and_within_a_trusted_domain(url):
    assert html_parsing.within_domain("images.ljcdn.com", "ljcdn.com")
    assert not html_parsing.within_domain("ljcdn.com.example.test", "ljcdn.com")
    assert (
        html_parsing.safe_url(
            url, "https://images.ljcdn.com", ("ljcdn.com",), photo=True
        )
        is None
    )
