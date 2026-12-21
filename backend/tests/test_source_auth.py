import json
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace

import pytest
from DrissionPage.errors import PageDisconnectedError
from fastapi.testclient import TestClient

from app.integrations import browser_sources as browser
from app.integrations import listing_sources, source_auth, source_throttle
from app.integrations.listing_source_errors import ListingSourceError
from app.main import app

AUTH = "/api/listings/external/auth"
CITY = "杭州"
PAGES = {
    "anjuke": '<div class="zu-itemmod" link="/fangyuan/1234"><h3>测试房源</h3><span class="price">2000 元/月</span></div>',
    "beike": '<div class="content__list--item"><p class="content__list--item--title"><a href="/zufang/HZ1234.html">测试房源</a></p><span class="content__list--item-price">2100 元/月</span></div>',
}
FOREIGN_COOKIE = {"domain": ".example.test", "name": "foreign", "value": "fixture"}


class FakePage:
    def __init__(self):
        self.states = iter(())
        self.current = ("https://login.example.test", "", [])
        self.visited = []
        self.cookie_reads = []
        self.closed = False
        self.polled = Event()
        self.window_closed = False

    def get(self, url, *, retry, timeout):
        assert retry == 0 and timeout == 10
        self.visited.append(url)

    @property
    def url(self):
        if self.window_closed:
            raise RuntimeError("fake window closed")
        self.polled.set()
        self.current = next(self.states, self.current)
        return self.current[0]

    @property
    def html(self):
        return self.current[1]

    def cookies(self, *, all_domains, all_info):
        assert all_domains and all_info
        self.cookie_reads.append(self.current[2])
        return self.current[2]


@pytest.fixture
def auth_browser(monkeypatch, tmp_path):
    config = listing_sources.ListingSourceSettings(
        _env_file=None, provider="anjuke,beike,lianjia", cookie_dir=str(tmp_path)
    )
    page = FakePage()
    threads = []

    def launch(_data_dir, *, headless, persistent):
        assert not headless and persistent
        return page

    page.quit = lambda **kwargs: setattr(page, "closed", True)

    def make_thread(**kwargs):
        worker = Thread(**kwargs)
        assert worker.daemon
        threads.append(worker)
        return worker

    def join():
        for worker in threads:
            worker.join(3)
            assert not worker.is_alive()

    throttle = source_throttle.SourceThrottle()
    listings = listing_sources.ListingSourceOrchestrator(
        settings_provider=lambda: config
    )

    def make_manager(*, page_factory=launch, timeout=180):
        connections = browser.PlatformConnectionManager(
            page_factory=page_factory, settings=lambda: config, throttle=throttle
        )
        auth = source_auth.SourceAuthManager(
            connections=connections,
            require_source=listings.require_source,
            timeout=timeout,
            poll_interval=0.005,
            thread_factory=make_thread,
        )
        monkeypatch.setattr(source_auth, "get_source_auth_manager", lambda: auth)
        return auth, connections

    auth, connections = make_manager()
    yield SimpleNamespace(
        page=page,
        join=join,
        threads=threads,
        auth=auth,
        connections=connections,
        config=config,
        throttle=throttle,
        make_manager=make_manager,
    )
    page.window_closed = True
    join()


def _start(client, provider="anjuke", city=CITY):
    return client.post(f"{AUTH}/start", json={"provider": provider, "city": city})


@pytest.mark.parametrize("provider", ["anjuke", "beike"])
@pytest.mark.parametrize("early_close", [False, True])
def test_auth_completes_after_city_listings_and_platform_cookies(
    auth_browser, tmp_path, provider, early_close
):
    page, join = auth_browser.page, auth_browser.join
    url = browser.rental_url(provider, "hz")
    cookie = {
        "domain": f".{browser.DOMAINS[provider]}",
        "name": "session",
        "value": "fixture",
    }
    mixed_cookies = [FOREIGN_COOKIE, cookie]
    page.states = iter(
        [
            (browser.rental_url(provider, "sh"), PAGES[provider], mixed_cookies),
            (url, "<main>请先登录</main>", mixed_cookies),
            (url, PAGES[provider], [FOREIGN_COOKIE]),
            (url, PAGES[provider], mixed_cookies),
        ]
    )
    path = tmp_path / f"{provider}_hz.json"
    auth_browser.throttle.record_failure(
        provider, ListingSourceError("source_unavailable", "离线", 502), 45
    )

    def close_window(*, force, del_data):
        assert not force and not del_data
        assert json.loads(path.read_text(encoding="utf-8")) == [cookie]
        assert auth_browser.throttle.check_cooldown(provider) is None
        page.closed = True
        if early_close:
            raise PageDisconnectedError

    page.quit = close_window

    with TestClient(app) as client:
        # An unrelated provider can use its browser while authorization runs.
        with auth_browser.connections.exclusive_provider_browser("lianjia"):
            started = _start(client, provider)
            assert (
                started.status_code == 201
                and started.headers["Cache-Control"] == "no-store"
            )
            data = started.json()
            assert data["status"] == "starting" and data["cookie_count"] == 0
            assert data["setup_command"].endswith(
                f"--provider {provider} --city {CITY}"
            )
            join()
        get = client.get(f"{AUTH}/{data['session_id']}")
        assert get.headers["Cache-Control"] == "no-store"
        assert get.json() == data | {
            "status": "completed",
            "message": f"已完成{data['label']}（{CITY}）连接，已保存登录状态。",
            "cookie_count": 1,
        }
        assert client.post(f"{AUTH}/{data['session_id']}/cancel").json() == get.json()
        assert page.visited == [url] and page.closed
        assert page.cookie_reads == [[FOREIGN_COOKIE], mixed_cookies]
        assert json.loads(path.read_text(encoding="utf-8")) == [cookie]
        assert list(tmp_path.glob("*.json")) == [path]
        assert auth_browser.throttle.check_cooldown(provider) is None
        for removed in (True, False):
            delete = client.delete(f"{AUTH}/{provider}", params={"city": CITY})
            assert (
                delete.status_code == 200
                and delete.headers["Cache-Control"] == "no-store"
            )
            assert delete.json() == {
                "provider": provider,
                "city": CITY,
                "disconnected": removed,
            }
            assert not path.exists()


def test_auth_returns_existing_session_and_reports_busy_and_not_found(
    auth_browser, tmp_path
):
    page, join, threads = auth_browser.page, auth_browser.join, auth_browser.threads
    with TestClient(app) as client:
        started = _start(client).json()
        endpoint = f"{AUTH}/{started['session_id']}"
        assert page.polled.wait(3)
        assert client.get(endpoint).json()["status"] == "waiting_user"
        assert _start(client).json()["session_id"] == started["session_id"]
        for provider, city in [("beike", CITY), ("anjuke", "上海")]:
            busy = _start(client, provider, city)
            assert (
                busy.status_code == 409 and busy.headers["Cache-Control"] == "no-store"
            )
            assert busy.json()["detail"]["code"] == "auth_session_busy"
        assert len(threads) == 1
        for missing in (
            client.get(f"{AUTH}/missing"),
            client.post(f"{AUTH}/missing/cancel"),
        ):
            assert (
                missing.status_code == 404
                and missing.headers["Cache-Control"] == "no-store"
            )
            assert missing.json()["detail"]["code"] == "auth_session_not_found"
        for _ in range(2):
            cancelled = client.post(f"{endpoint}/cancel")
            assert cancelled.headers["Cache-Control"] == "no-store"
            assert cancelled.json()["status"] == "cancelled"
        join()
        assert client.get(endpoint).json() == cancelled.json()
    assert page.closed and not list(tmp_path.glob("*.json"))


@pytest.mark.parametrize("state", ["timeout", "failed"])
def test_auth_closes_browser_on_timeout_or_window_error(auth_browser, tmp_path, state):
    page, join = auth_browser.page, auth_browser.join
    if state == "failed":
        page.window_closed = True
    else:
        auth_browser.make_manager(timeout=0.04)
    with TestClient(app) as client:
        data = _start(client).json()
        join()
        response = client.get(f"{AUTH}/{data['session_id']}")
    assert response.json()["status"] == state
    assert response.json()["cookie_count"] == 0
    assert page.closed and not list(tmp_path.glob("*.json"))


def test_auth_validates_provider_and_city_without_opening_browser(auth_browser):
    auth_browser.config.provider = "anjuke"
    with TestClient(app) as client:
        unsupported = _start(client, city="宁波")
        disabled = _start(client, provider="beike")
        invalid = _start(client, provider="guanyu")
        bad_delete = client.delete(f"{AUTH}/anjuke", params={"city": " "})
    assert [
        response.status_code
        for response in (unsupported, disabled, invalid, bad_delete)
    ] == [422, 503, 422, 422]
    assert all(
        response.headers["Cache-Control"] == "no-store"
        for response in (unsupported, disabled, invalid, bad_delete)
    )
    assert unsupported.json()["detail"]["code"] == "source_city_unsupported"
    assert disabled.json()["detail"]["code"] == "source_disabled"
    assert not auth_browser.threads


def test_auth_prunes_all_but_last_twenty_finished_sessions(auth_browser):
    auth, _ = auth_browser.make_manager(timeout=0)
    join = auth_browser.join
    sessions = []
    for _ in range(22):
        sessions.append(auth.start_auth_session("anjuke", CITY))
        join()
    for session in sessions[:2]:
        with pytest.raises(listing_sources.ListingSourceError, match="找不到"):
            auth.get_auth_session(session.session_id)
    assert all(
        auth.get_auth_session(session.session_id).status == "timeout"
        for session in sessions[2:]
    )


def test_disconnect_cancels_active_session_for_provider_in_another_city(
    auth_browser, tmp_path
):
    page, join = auth_browser.page, auth_browser.join
    saved = tmp_path / "anjuke_hz.json"
    other_city = tmp_path / "anjuke_sh.json"
    for path in (saved, other_city):
        path.write_text("[]", encoding="utf-8")
    with TestClient(app) as client:
        data = _start(client, city="上海").json()
        assert page.polled.wait(3)
        response = client.delete(f"{AUTH}/anjuke", params={"city": CITY})
        assert response.json()["disconnected"]
        join()
        assert (
            client.get(f"{AUTH}/{data['session_id']}").json()["status"] == "cancelled"
        )
    assert page.closed and not saved.exists() and other_city.exists()


def test_disconnect_waits_for_profile_close_and_removes_fallback_cookie(
    auth_browser, tmp_path
):
    page, join = auth_browser.page, auth_browser.join
    config = auth_browser.config
    config.profile_dir = str(tmp_path / "profiles-custom")
    expected = tmp_path / "profiles-custom" / "anjuke"
    other_profile = expected.with_name("lianjia")
    other_profile.mkdir(parents=True)
    fallback = tmp_path / "anjuke_sh.json"
    fallback.write_text(
        json.dumps([{"domain": ".anjuke.com", "name": "login", "value": "fixture"}]),
        encoding="utf-8",
    )

    def launch(data_dir, *, headless, persistent):
        assert persistent and not headless and Path(data_dir) == expected
        expected.mkdir()
        return page

    def quit_page(*, force, del_data):
        assert not force and not del_data
        (expected / "saved-on-close").touch()
        page.closed = True

    page.quit = quit_page

    auth_browser.make_manager(page_factory=launch)
    auth_browser.throttle.record_failure(
        "anjuke", ListingSourceError("source_unavailable", "离线", 502), 45
    )

    with TestClient(app) as client:
        data = _start(client).json()
        assert page.polled.wait(3) and expected.exists()
        response = client.delete(f"{AUTH}/anjuke", params={"city": CITY})
        assert response.json()["disconnected"]
        assert (
            client.get(f"{AUTH}/{data['session_id']}").json()["status"] == "cancelled"
        )
        join()
    assert page.closed and other_profile.is_dir()
    assert not expected.exists() and not fallback.exists()
    assert auth_browser.throttle.check_cooldown("anjuke") is None


def test_disconnect_reports_profile_without_cookie(auth_browser, tmp_path):
    profile = browser.profile_path(tmp_path, "beike")
    profile.mkdir(parents=True)
    assert auth_browser.auth.disconnect_source("beike", CITY)
    assert not profile.exists()
    assert not auth_browser.auth.disconnect_source("beike", CITY)


def test_disconnect_cannot_delete_a_profile_open_in_the_setup_cli(
    auth_browser, tmp_path
):
    profile = browser.profile_path(tmp_path, "beike")
    profile.mkdir(parents=True)
    with browser.profile_lease(profile), pytest.raises(ListingSourceError) as error:
        auth_browser.auth.disconnect_source("beike", CITY)
    assert error.value.code == "auth_session_busy"
    assert profile.is_dir()
    assert auth_browser.auth.disconnect_source("beike", CITY)


def test_beike_auth_accepts_zu_ke_com_redirect_host(auth_browser, tmp_path):
    page, join = auth_browser.page, auth_browser.join
    cookie = {"domain": ".ke.com", "name": "lianjia_token", "value": "fixture"}
    page.states = iter([("https://hz.zu.ke.com/zufang/", PAGES["beike"], [cookie])])
    path = tmp_path / "beike_hz.json"

    with TestClient(app) as client:
        data = _start(client, "beike").json()
        join()
        result = client.get(f"{AUTH}/{data['session_id']}").json()

    assert result["status"] == "completed" and result["cookie_count"] == 1
    assert json.loads(path.read_text(encoding="utf-8")) == [cookie]


def test_lianjia_auth_skips_anonymous_homepage_until_city_page_two(
    auth_browser, tmp_path
):
    page, join = auth_browser.page, auth_browser.join
    url = "https://hz.lianjia.com/zufang/pg2/"
    html = PAGES["beike"]
    anonymous = {"domain": ".lianjia.com", "name": "anonymous", "value": "fixture"}
    session = {"domain": ".lianjia.com", "name": "session", "value": "fixture"}
    page.states = iter(
        [
            ("https://hz.lianjia.com/zufang/", html, [anonymous]),
            ("https://nb.lianjia.com/zufang/pg2/", html, [anonymous]),
            ("https://hz.lianjia.com/zufang/pg20/", html, [anonymous]),
            (url, "<main>请先登录</main>", [anonymous]),
            (url, html, [FOREIGN_COOKIE]),
            (url, html, [session]),
        ]
    )

    with TestClient(app) as client:
        data = _start(client, "lianjia").json()
        join()
        result = client.get(f"{AUTH}/{data['session_id']}").json()

    assert result["status"] == "completed" and result["cookie_count"] == 1
    assert page.visited == [url] and page.closed
    assert page.cookie_reads == [[FOREIGN_COOKIE], [session]]
    assert json.loads((tmp_path / "lianjia_hz.json").read_text(encoding="utf-8")) == [
        session
    ]
