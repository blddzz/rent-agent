import atexit
import json
import logging
import re
from collections.abc import Callable
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from os import environ
from pathlib import Path
from shutil import rmtree, which
from socket import socket
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Condition, Event, Lock
from time import monotonic, sleep
from typing import TYPE_CHECKING, Literal, Protocol
from urllib.parse import urlsplit

from DrissionPage.errors import PageDisconnectedError
from filelock import FileLock, Timeout

from app.integrations import source_throttle
from app.integrations.browser_lifecycle import (
    ChromiumInstance,
    LocalProcessLifecycle,
    ProcessLifecycle,
)
from app.integrations.html_parsing import within_domain
from app.integrations.listing_source_errors import (
    BrowserAuthInProgress,
    ListingSourceError,
)

if TYPE_CHECKING:
    from DrissionPage import ChromiumPage

BrowserProvider = Literal["anjuke", "beike", "lianjia"]
CITY_CODES = {
    "北京": "bj",
    "上海": "sh",
    "杭州": "hz",
    "深圳": "sz",
    "广州": "gz",
    "成都": "cd",
    "武汉": "wh",
    "南京": "nj",
    "苏州": "su",
    "天津": "tj",
    "重庆": "cq",
    "西安": "xa",
}
CITY_NAMES = {code: city for city, code in CITY_CODES.items()}
LABELS: dict[BrowserProvider, str] = {
    "anjuke": "安居客",
    "beike": "贝壳找房",
    "lianjia": "链家",
}
DOMAINS = {"anjuke": "anjuke.com", "beike": "ke.com", "lianjia": "lianjia.com"}
PAGE_SEGMENT = re.compile(r"/(?:fangyuan/p\d+(?=/|$)|zufang/pg\d+(?=/|rs|$))")
logger = logging.getLogger(__name__)
_LOCAL_PROCESSES = LocalProcessLifecycle()


def rental_url(
    provider: BrowserProvider, code: str, *, page: int = 1, keyword: str | None = None
) -> str:
    from app.integrations.sources import BROWSER_ADAPTERS

    return BROWSER_ADAPTERS[provider].rental_url(code, page=page, keyword=keyword)


def expected_hosts(provider: BrowserProvider, code: str) -> frozenset[str]:
    """Return valid listing hostnames for a city, including *.zu.* redirects."""
    if not code:
        return frozenset()
    if provider == "beike":
        return frozenset({f"{code}.ke.com", f"{code}.zu.ke.com"})
    if provider == "lianjia":
        return frozenset({f"{code}.lianjia.com", f"{code}.zu.lianjia.com"})
    return frozenset({f"{code}.zu.anjuke.com"})


def authorization_url(provider: BrowserProvider, code: str) -> str:
    from app.integrations.sources import BROWSER_ADAPTERS

    return BROWSER_ADAPTERS[provider].authorization_url(code)


def matches_rental_location(
    requested_url: str, final_url: str, allowed_hosts: frozenset[str]
) -> bool:
    target = urlsplit(final_url)
    if target.scheme != "https" or target.hostname not in allowed_hosts:
        return False
    requested_page = PAGE_SEGMENT.search(urlsplit(requested_url).path)
    if requested_page is None:
        return True
    final_page = PAGE_SEGMENT.search(target.path)
    return final_page is not None and final_page[0] == requested_page[0]


def setup_command(provider: BrowserProvider, city: str) -> str:
    return f"uv run --locked python -m app.integrations.setup_cookies --provider {provider} --city {city}"


def manual_setup_error(
    provider: BrowserProvider,
    city: str,
    *,
    verification_page: bool = False,
    in_progress: bool = False,
) -> ListingSourceError:
    reason = "需要安全验证" if verification_page else "需要登录或登录已失效"
    error_type = ListingSourceError
    if in_progress:
        reason = "的浏览器登录目录正在使用，请完成手动连接后重试"
        error_type = BrowserAuthInProgress
    # Anjuke reports a verification wall. Beike requires rebuilding its local session.
    verification_status = provider == "anjuke"
    command = setup_command(provider, city)
    return error_type(
        "source_verification_required"
        if verification_status
        else "source_auth_required",
        f"{LABELS[provider]}{reason}。请在 backend 目录运行 "
        f"{command}，在打开的浏览器中手动登录或完成验证后重试。",
        503 if verification_status else 401,
        setup_command=command,
    )


def browser_unavailable(provider: BrowserProvider) -> ListingSourceError:
    return ListingSourceError(
        "source_unavailable", f"{LABELS[provider]}暂时无法读取，请稍后重试。", 502
    )


def platform_cookies(provider: BrowserProvider, cookies: object) -> list[dict]:
    if not isinstance(cookies, list):
        return []
    return [
        cookie
        for cookie in cookies
        if isinstance(cookie, dict)
        and isinstance(cookie.get("name"), str)
        and isinstance(cookie.get("value"), str)
        and isinstance(domain := cookie.get("domain"), str)
        and within_domain(domain.lstrip(".").lower(), DOMAINS[provider])
    ]


def _edge_executable() -> str | None:
    if edge := which("msedge"):
        return edge
    for folder in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        if base := environ.get(folder):
            path = Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe"
            if path.is_file():
                return str(path)
    return None


def build_chromium_options(data_dir: str, *, headless: bool, persistent: bool = False):
    from DrissionPage import ChromiumOptions

    options = ChromiumOptions(read_file=False)
    if not persistent:
        options.set_tmp_path(data_dir)
    Path(data_dir).mkdir(parents=True, exist_ok=True, mode=0o700)
    # Keep ownership of the profile path and clean it up after process exit.
    with socket() as port_socket:
        port_socket.bind(("127.0.0.1", 0))
        options.set_local_port(port_socket.getsockname()[1])
    options.set_user_data_path(data_dir)
    options.headless(headless)
    options.set_argument("--disable-blink-features=AutomationControlled")
    # Interactive (non-headless) sessions must use normal load mode; DrissionPage's
    # eager mode fires CDP Page.stopLoading() on DOMContentLoaded, which aborts
    # deferred verification scripts (e.g. 58.com / Anjuke antibot widgets).
    options.set_timeouts(base=3, page_load=10 if headless else 30, script=3)
    options.set_load_mode("eager" if headless else "normal")
    return options


def _launch_chromium_page(data_dir: str, *, headless: bool, persistent: bool = False):
    from DrissionPage import ChromiumPage

    options = build_chromium_options(data_dir, headless=headless, persistent=persistent)
    try:
        page = ChromiumPage(options)
    except FileNotFoundError:
        edge = _edge_executable()
        if edge is None:
            raise
        page = ChromiumPage(options.set_browser_path(edge))
    instance = ChromiumInstance(
        page, int(options.address.rsplit(":", 1)[1]), Path(data_dir).resolve()
    )
    if page.browser._is_exists:
        instance.stop_driver()
        raise RuntimeError("Cannot use an existing Chromium debugging endpoint")
    return instance


def profile_lease(profile_dir: Path) -> FileLock:
    """Keep the backend and standalone setup CLI from sharing a live Chromium profile."""
    profile_dir = profile_dir.resolve()
    profile_dir.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock_path = profile_dir.with_name(f".{profile_dir.name}.lock")
    return FileLock(lock_path, timeout=0, thread_local=False)


def apply_cookies(
    page,
    cookies: list[dict],
    *,
    url: str,
    provider: BrowserProvider,
    pooled: bool,
    persistent: bool = False,
) -> None:
    if persistent:
        if cookies and not platform_cookies(
            provider, list(page.cookies(all_domains=True, all_info=True))
        ):
            page.browser.set.cookies(cookies)
        return
    if pooled:
        page.set.cookies.clear()
        if page.url != "about:blank":
            with suppress(Exception):
                page.run_js(
                    "try { localStorage.clear(); } catch {} "
                    "try { sessionStorage.clear(); } catch {}"
                )
    if not cookies:
        return
    if not pooled:
        page.browser.set.cookies(cookies)
        return
    try:
        page.browser.set.cookies(cookies)
    except Exception:
        parsed = urlsplit(url)
        if not parsed.hostname:
            raise
        origin = f"{parsed.scheme}://{parsed.hostname}/"
        if page.get(
            origin, retry=0, timeout=10
        ) is False or not matches_rental_location(
            origin, page.url, frozenset({parsed.hostname})
        ):
            raise RuntimeError("Cookie origin navigation failed") from None
        page.set.cookies(cookies)


class ConnectionSettings(Protocol):
    cookie_dir: str
    profile_dir: str | None


def _listing_settings() -> ConnectionSettings:
    # The listing-source facade still owns settings during this migration.
    from app.integrations.listing_sources import settings

    return settings()


class BrowserPageFactory(Protocol):
    def __call__(
        self, data_dir: str, *, headless: bool, persistent: bool
    ) -> "ChromiumInstance | ChromiumPage": ...


class ListingParser(Protocol):
    def __call__(
        self,
        provider: BrowserProvider,
        html: str,
        *,
        city: str,
        page_url: str,
        queried_at: datetime,
    ) -> list: ...


@dataclass
class _PooledBrowser:
    headless: bool
    profile_dir: Path | None
    page: "ChromiumPage"
    shutdown: Callable[[], None]
    cleanup: ExitStack
    closing: bool = False


@dataclass(frozen=True)
class AuthorizationResult:
    cookie_file: Path
    cookie_count: int


class AuthorizationCancellation:
    """Serialize cancellation and the final credential write."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._cancelled = Event()
        self._saved = False

    def is_set(self) -> bool:
        return self._cancelled.is_set()

    def cancel(self) -> bool:
        with self._lock:
            if self._saved:
                return False
            self._cancelled.set()
            return True

    def commit(self, save: Callable[[], None]) -> bool:
        with self._lock:
            if self.is_set():
                return False
            save()
            self._saved = True
            return True


_RETRYABLE_AUTH_ERRORS = {
    "source_auth_required",
    "source_verification_required",
    "auth_wrong_location",
    "auth_no_listings",
    "auth_no_cookies",
}


def _safe_child(path: Path) -> bool:
    # Reject file symlinks and profile symlinks/junctions before touching their targets.
    try:
        return (
            not path.is_symlink()
            and path.resolve() == path.parent.resolve() / path.name
        )
    except (OSError, RuntimeError):
        return False


def _cookie_fallbacks(root: Path, provider: BrowserProvider):
    for path in root.glob(f"{provider}_*.json"):
        try:
            if not _safe_child(path):
                continue
            mtime = path.stat().st_mtime_ns
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, RuntimeError):
            continue
        if platform_cookies(provider, raw):
            yield mtime, path


class PlatformConnectionManager:
    def __init__(
        self,
        *,
        page_factory: BrowserPageFactory = _launch_chromium_page,
        monotonic: Callable[[], float] = monotonic,
        sleep: Callable[[float], None] = sleep,
        settings: Callable[[], ConnectionSettings] = _listing_settings,
        throttle: source_throttle.SourceThrottle = source_throttle.default_throttle,
        process_lifecycle: ProcessLifecycle = _LOCAL_PROCESSES,
    ) -> None:
        self._page_factory = page_factory
        self.monotonic = monotonic
        self.sleep = sleep
        self._settings = settings
        self._throttle = throttle
        self._process_lifecycle = process_lifecycle
        self._changed = Condition()
        self._provider_locks = {provider: Lock() for provider in LABELS}
        self._interactive_providers: set[BrowserProvider] = set()
        self._authorizations: dict[BrowserProvider, AuthorizationCancellation] = {}
        self._disconnecting: set[BrowserProvider] = set()
        self._pooled_browsers: dict[BrowserProvider, _PooledBrowser] = {}
        self._shutting_down = False

    @staticmethod
    def cookie_path(cookie_dir: str, provider: BrowserProvider, code: str) -> Path:
        if provider not in LABELS or code not in CITY_NAMES:
            raise ValueError("Unsupported listing source or city code")
        return Path(cookie_dir).expanduser() / f"{provider}_{code}.json"

    @staticmethod
    def profile_path(
        cookie_dir: str | Path,
        provider: BrowserProvider,
        *,
        profile_root: str | Path | None = None,
    ) -> Path:
        if provider not in LABELS:
            raise ValueError("Unsupported listing source")
        root = (
            Path(profile_root).expanduser()
            if profile_root
            else Path(cookie_dir).expanduser() / "profiles"
        )
        return root / provider

    @staticmethod
    def resolve_cookie_file(
        cookie_dir: str, provider: BrowserProvider, code: str
    ) -> Path:
        """Prefer the requested city's file, then reuse the newest saved credentials."""
        primary = PlatformConnectionManager.cookie_path(cookie_dir, provider, code)
        if primary.is_file() and _safe_child(primary):
            return primary
        newest = max(_cookie_fallbacks(primary.parent, provider), default=None)
        return newest[1] if newest else primary

    @staticmethod
    def load_cookies(
        provider: BrowserProvider, city: str, cookie_file: Path
    ) -> list[dict]:
        try:
            if not _safe_child(cookie_file):
                raise FileNotFoundError
            raw = json.loads(cookie_file.read_text(encoding="utf-8"))
        except FileNotFoundError:
            if provider in ("anjuke", "lianjia"):
                return []
        except (OSError, ValueError):
            pass
        else:
            if cookies := platform_cookies(provider, raw):
                return cookies
        raise manual_setup_error(provider, city)

    @staticmethod
    def save_cookies(path: Path, cookies: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        temporary = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, delete=False
            ) as output:
                temporary = Path(output.name)
                json.dump(cookies, output, ensure_ascii=False)
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _paths(self, provider: BrowserProvider, code: str) -> tuple[Path, Path]:
        config = self._settings()
        return (
            self.cookie_path(config.cookie_dir, provider, code),
            self.profile_path(
                config.cookie_dir, provider, profile_root=config.profile_dir
            ),
        )

    def _reset_pooled_browser(self, provider: BrowserProvider) -> None:
        if entry := self._pooled_browsers.get(provider):
            entry.closing = True
            try:
                entry.shutdown()
            except Exception as error:
                # Keep the page and lease so the next attempt must retry shutdown.
                logger.error(
                    "Pooled browser shutdown failed for %s (%s)",
                    provider,
                    type(error).__name__,
                )
                raise
            entry.cleanup.close()
            del self._pooled_browsers[provider]

    def close_provider_browser(self, provider: BrowserProvider) -> None:
        with self._provider_locks[provider]:
            self._reset_pooled_browser(provider)

    def close(self) -> None:
        with self._changed:
            self._shutting_down = True
        for provider in self._provider_locks:
            self.close_provider_browser(provider)

    def require_fetch_browser(self, provider: BrowserProvider, city: str) -> None:
        with self._changed:
            if (
                provider in self._interactive_providers
                or provider in self._disconnecting
            ):
                raise manual_setup_error(provider, city, in_progress=True)
            if self._shutting_down:
                raise browser_unavailable(provider)

    def _launch_page(
        self, cleanup: ExitStack, *, headless: bool, profile_dir: Path | None
    ) -> "tuple[ChromiumPage, Callable[[], None]]":
        data_dir = (
            str(profile_dir)
            if profile_dir is not None
            else cleanup.enter_context(
                TemporaryDirectory(
                    prefix="rent-agent-browser-", ignore_cleanup_errors=True
                )
            )
        )
        instance = self._page_factory(
            data_dir, headless=headless, persistent=profile_dir is not None
        )
        if isinstance(instance, ChromiumInstance):
            instance.capture_process_tree(self._process_lifecycle)
            return instance.page, lambda: instance.close(self._process_lifecycle)

        def close_injected_page() -> None:
            with suppress(PageDisconnectedError, ProcessLookupError):
                instance.quit(force=False, del_data=profile_dir is None)

        return instance, close_injected_page

    @contextmanager
    def _open_page(self, *, headless: bool, profile_dir: Path | None):
        with ExitStack() as cleanup:
            page, shutdown = self._launch_page(
                cleanup, headless=headless, profile_dir=profile_dir
            )
            try:
                yield page
            finally:
                shutdown()

    @contextmanager
    def browser_page(self, *, headless: bool, profile_dir: Path | None = None):
        with ExitStack() as cleanup:
            if profile_dir is not None:
                cleanup.enter_context(profile_lease(profile_dir))
            yield cleanup.enter_context(
                self._open_page(headless=headless, profile_dir=profile_dir)
            )

    @contextmanager
    def acquire_fetch_page(
        self,
        provider: BrowserProvider,
        city: str,
        *,
        headless: bool,
        profile_dir: Path | None,
        cookie_file: Path | None = None,
    ):
        self.require_fetch_browser(provider, city)
        with self._provider_locks[provider]:
            self.require_fetch_browser(provider, city)
            if profile_dir is not None:
                profile_dir = profile_dir.resolve()
            entry = self._pooled_browsers.get(provider)
            if entry and (
                entry.closing
                or (entry.headless, entry.profile_dir) != (headless, profile_dir)
            ):
                self._reset_pooled_browser(provider)
                entry = None
            with ExitStack() as cleanup:
                if entry is None and profile_dir is not None:
                    try:
                        cleanup.enter_context(profile_lease(profile_dir))
                    except Timeout:
                        raise manual_setup_error(
                            provider, city, in_progress=True
                        ) from None
                # Read after acquiring the lease. A disconnected credential must not
                # be carried into a newly opened profile.
                cookies = (
                    self.load_cookies(provider, city, cookie_file)
                    if cookie_file
                    else []
                )
                if entry is None:
                    page, shutdown = self._launch_page(
                        cleanup, headless=headless, profile_dir=profile_dir
                    )
                    page_cleanup = cleanup.pop_all()
                    entry = _PooledBrowser(
                        headless, profile_dir, page, shutdown, page_cleanup
                    )
                    self._pooled_browsers[provider] = entry
            try:
                yield entry.page, cookies
            except source_throttle.SourceCooldownError:
                raise
            except BaseException:
                self._reset_pooled_browser(provider)
                raise

    def is_disconnecting(self, provider: BrowserProvider) -> bool:
        with self._changed:
            return provider in self._disconnecting

    @contextmanager
    def exclusive_provider_browser(
        self,
        provider: BrowserProvider,
        *,
        cancellation: AuthorizationCancellation | None = None,
    ):
        with self._changed:
            if provider in self._disconnecting and cancellation is not None:
                cancellation.cancel()
            if (
                provider in self._interactive_providers
                or provider in self._disconnecting
            ):
                raise ListingSourceError(
                    "auth_session_busy", "该平台的浏览器正在用于手动连接。", 409
                )
            if self._shutting_down:
                raise browser_unavailable(provider)
            self._interactive_providers.add(provider)
            if cancellation is not None:
                self._authorizations[provider] = cancellation
        try:
            self.close_provider_browser(provider)
            yield
        finally:
            with self._changed:
                self._authorizations.pop(provider, None)
                self._interactive_providers.remove(provider)
                self._changed.notify_all()

    @contextmanager
    def interactive_browser_page(self, provider: BrowserProvider, *, profile_dir: Path):
        with (
            self.exclusive_provider_browser(provider),
            self.browser_page(headless=False, profile_dir=profile_dir) as page,
        ):
            yield page

    @staticmethod
    def _verified_cookies(
        page,
        provider: BrowserProvider,
        city: str,
        url: str,
        allowed_hosts: frozenset[str],
        parse_html: ListingParser,
    ) -> list[dict]:
        page_url = page.url
        if not matches_rental_location(url, page_url, allowed_hosts):
            raise ListingSourceError(
                "auth_wrong_location",
                f"当前页面不是目标租房列表。请在浏览器中返回 {url} 后重试。",
                422,
            )
        if not parse_html(
            provider,
            page.html,
            city=city,
            page_url=page_url,
            queried_at=datetime.now(UTC),
        ):
            raise ListingSourceError(
                "auth_no_listings",
                "当前页面没有可读取的挂牌月租。请打开该城市的租房列表后再运行命令。",
                422,
            )
        cookies = platform_cookies(
            provider, list(page.cookies(all_domains=True, all_info=True))
        )
        if not cookies:
            raise ListingSourceError(
                "auth_no_cookies",
                "没有可保存的平台 Cookie。请确认已完成登录并打开租房列表。",
                422,
            )
        return cookies

    def verify_and_save_cookies(
        self,
        provider: BrowserProvider,
        code: str,
        *,
        parse_html: ListingParser,
        on_waiting: Callable[[], None],
        cancellation: AuthorizationCancellation | None = None,
        timeout: float | None = None,
        poll_interval: float = 1.0,
    ) -> AuthorizationResult | None:
        """Verify a manual connection once, or poll for the Web flow until its deadline."""
        cookie_file, profile = self._paths(provider, code)
        city = CITY_NAMES[code]
        url = authorization_url(provider, code)
        hosts = expected_hosts(provider, code)
        cancellation = cancellation or AuthorizationCancellation()
        deadline = None if timeout is None else self.monotonic() + timeout
        if cancellation.is_set():
            return None
        with (
            self.exclusive_provider_browser(provider, cancellation=cancellation),
            profile_lease(profile),
            self._open_page(headless=False, profile_dir=profile) as page,
        ):
            if cancellation.is_set():
                return None
            page.get(url, retry=0, timeout=10)
            if cancellation.is_set():
                return None
            on_waiting()
            while not cancellation.is_set():
                if deadline is not None and self.monotonic() >= deadline:
                    return None
                try:
                    cookies = self._verified_cookies(
                        page, provider, city, url, hosts, parse_html
                    )
                except ListingSourceError as error:
                    if deadline is None or error.code not in _RETRYABLE_AUTH_ERRORS:
                        raise
                else:
                    break

                next_poll = min(deadline, self.monotonic() + poll_interval)
                while (
                    not cancellation.is_set()
                    and (remaining := next_poll - self.monotonic()) > 0
                ):
                    self.sleep(min(0.25, remaining))
            else:
                return None

            def save() -> None:
                self.save_cookies(cookie_file, cookies)
                self._throttle.clear_cooldown(provider)

            if cancellation.commit(save):
                return AuthorizationResult(cookie_file.resolve(), len(cookies))
        return None

    def disconnect_platform(
        self,
        provider: BrowserProvider,
        code: str,
        *,
        cancel_pending: Callable[[], None] | None = None,
    ) -> bool:
        cookie_file, profile = self._paths(provider, code)
        with self._changed:
            self._changed.wait_for(lambda: provider not in self._disconnecting)
            self._disconnecting.add(provider)
        try:
            if cancel_pending is not None:
                cancel_pending()
            with self._changed:
                if authorization := self._authorizations.get(provider):
                    authorization.cancel()
                self._changed.wait_for(
                    lambda: provider not in self._interactive_providers
                )
            with self._provider_locks[provider]:
                self._reset_pooled_browser(provider)
                if not _safe_child(cookie_file) or not _safe_child(profile):
                    raise ListingSourceError(
                        "source_unavailable", "该平台的登录状态路径无效。", 502
                    )
                with profile_lease(profile):
                    # Every valid fallback can reconnect the provider across cities.
                    paths = {cookie_file}
                    paths.update(
                        path
                        for _, path in _cookie_fallbacks(cookie_file.parent, provider)
                    )
                    existed = False
                    for path in paths:
                        if _safe_child(path) and path.is_file():
                            path.unlink(missing_ok=True)
                            existed = True
                    if profile.is_dir() and _safe_child(profile):
                        rmtree(profile)
                        existed = True
                    self._throttle.clear_cooldown(provider)
                    return existed
        except Timeout:
            raise ListingSourceError(
                "auth_session_busy",
                "该平台登录目录正在使用，请关闭手动连接浏览器后重试。",
                409,
            ) from None
        finally:
            with self._changed:
                self._disconnecting.remove(provider)
                self._changed.notify_all()


connection_manager = PlatformConnectionManager()
atexit.register(connection_manager.close)
