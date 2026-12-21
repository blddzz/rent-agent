from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

from bs4 import BeautifulSoup

from app.integrations.html_parsing import EMPTY_RESULTS, content_text
from app.integrations.listing_source_errors import (
    BrowserAuthInProgress as BrowserAuthInProgress,
)
from app.integrations.listing_source_errors import ListingSourceError
from app.integrations.platform_connection import (
    CITY_CODES,
    PlatformConnectionManager,
    apply_cookies,
    browser_unavailable,
    connection_manager,
    expected_hosts,
    matches_rental_location,
)
from app.integrations.platform_connection import CITY_NAMES as CITY_NAMES
from app.integrations.platform_connection import DOMAINS as DOMAINS
from app.integrations.platform_connection import LABELS as LABELS
from app.integrations.platform_connection import BrowserProvider as BrowserProvider
from app.integrations.platform_connection import authorization_url as authorization_url
from app.integrations.platform_connection import (
    manual_setup_error as manual_setup_error,
)
from app.integrations.platform_connection import platform_cookies as platform_cookies
from app.integrations.platform_connection import profile_lease as profile_lease
from app.integrations.platform_connection import rental_url as rental_url
from app.integrations.platform_connection import setup_command as setup_command
from app.integrations.sources import BROWSER_ADAPTERS
from app.rental.listings import Listing

parse_anjuke_html = BROWSER_ADAPTERS["anjuke"].parse_html
parse_beike_html = BROWSER_ADAPTERS["beike"].parse_html
parse_lianjia_html = BROWSER_ADAPTERS["lianjia"].parse_html


def parse_provider_html(
    provider: BrowserProvider,
    html: str,
    *,
    city: str,
    page_url: str,
    queried_at: datetime,
) -> list[Listing]:
    return BROWSER_ADAPTERS[provider].parse_html(
        html, city=city, page_url=page_url, queried_at=queried_at
    )


cookie_path = PlatformConnectionManager.cookie_path
profile_path = PlatformConnectionManager.profile_path
resolve_cookie_file = PlatformConnectionManager.resolve_cookie_file
read_platform_cookies = PlatformConnectionManager.load_cookies


def browser_page(*, headless: bool, profile_dir: Path | None = None):
    return connection_manager.browser_page(headless=headless, profile_dir=profile_dir)


def exclusive_provider_browser(provider: BrowserProvider):
    return connection_manager.exclusive_provider_browser(provider)


def interactive_browser_page(provider: BrowserProvider, *, profile_dir: Path):
    return connection_manager.interactive_browser_page(
        provider, profile_dir=profile_dir
    )


def close_provider_browser(provider: BrowserProvider) -> None:
    connection_manager.close_provider_browser(provider)


def require_fetch_browser(provider: BrowserProvider, city: str) -> None:
    connection_manager.require_fetch_browser(provider, city)


def fetch_browser_page(
    url: str,
    *,
    provider: BrowserProvider,
    city: str,
    cookie_file: Path,
    headless: bool,
    profile_dir: Path | None = None,
    before_navigation: Callable[[], None] | None = None,
    connections: PlatformConnectionManager | None = None,
) -> tuple[str, str]:
    connections = connections if connections is not None else connection_manager
    connections.require_fetch_browser(provider, city)
    profile_dir = (
        profile_dir
        if profile_dir is not None
        else profile_path(cookie_file.parent, provider)
    ).resolve()
    url_host = urlsplit(url).hostname
    allowed_hosts = expected_hosts(provider, CITY_CODES.get(city, ""))
    if url_host:
        allowed_hosts |= {url_host}
    adapter = BROWSER_ADAPTERS[provider]
    try:
        with connections.acquire_fetch_page(
            provider,
            city,
            headless=headless,
            profile_dir=profile_dir,
            cookie_file=cookie_file,
        ) as (page, cookies):
            apply_cookies(
                page,
                cookies,
                url=url,
                provider=provider,
                pooled=True,
                persistent=True,
            )
            if before_navigation is not None:
                before_navigation()
                connections.require_fetch_browser(provider, city)
            if page.get(url, retry=0, timeout=10) is False:
                raise browser_unavailable(provider)
            deadline = connections.monotonic() + 3
            while True:
                final_url, html = page.url, page.html
                soup = BeautifulSoup(html, "html.parser")
                cards = soup.select(adapter.card_selector)
                adapter.check_access(
                    soup,
                    has_cards=bool(cards),
                    city=city,
                    url=final_url,
                    hard_only=True,
                )
                if matches_rental_location(url, final_url, allowed_hosts) and (
                    cards or EMPTY_RESULTS.search(content_text(soup))
                ):
                    return final_url, html
                if connections.monotonic() >= deadline:
                    adapter.check_access(
                        soup, has_cards=bool(cards), city=city, url=final_url
                    )
                    raise browser_unavailable(provider)
                connections.sleep(0.2)
    except ListingSourceError:
        raise
    except Exception as error:
        raise browser_unavailable(provider) from error
