from collections.abc import Callable
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path

import httpx

from app.integrations.cache import CachedListings
from app.integrations.listing_source_errors import ListingSourceError
from app.integrations.platform_connection import CITY_CODES, LABELS, expected_hosts
from app.integrations.sources.base import HTTP_HEADERS, PageRequest
from app.integrations.sources.beike import LianjiaCardAdapter

LIANJIA_CITIES = CITY_CODES


class LianjiaAdapter(LianjiaCardAdapter):
    provider = "lianjia"
    label = LABELS[provider]
    city_codes = LIANJIA_CITIES
    photo_domains = ("ljcdn.com", "lianjia.com")
    source_note = "链家挂牌信息。具体空房、租期和附加费用请向经纪人或房东核对。"

    def __init__(self, *, transport: httpx.BaseTransport | None = None) -> None:
        self._transport = transport

    def authorization_url(self, code: str) -> str:
        # Page one can display listings and issue cookies anonymously.
        return self.rental_url(code, page=2)

    def try_anonymous_http(
        self,
        url: str,
        request: PageRequest,
        cookie_file: Path,
        profile: Path,
        start: Callable[[], None],
    ) -> CachedListings | None:
        if (
            request.page != 1
            or request.keyword
            or cookie_file.is_file()
            or profile.is_dir()
        ):
            return None
        start()
        try:
            with httpx.Client(
                timeout=10,
                follow_redirects=True,
                headers=HTTP_HEADERS,
                transport=self._transport,
            ) as client:
                response = client.get(url)
        except httpx.HTTPError:
            return None
        if response.status_code == 429:
            raise ListingSourceError(
                "source_unavailable", "链家暂时限制请求频率，请稍后重试。", 502
            )
        if (
            response.status_code == 200
            and response.url.scheme == "https"
            and response.url.host
            in expected_hosts(self.provider, self.city_codes[request.city])
        ):
            queried_at = datetime.now(UTC)
            with suppress(ListingSourceError):
                records = self.parse_html(
                    response.text,
                    city=request.city,
                    page_url=str(response.url),
                    queried_at=queried_at,
                )
                if records:
                    return CachedListings(fetched_at=queried_at, listings=records)
        return None
