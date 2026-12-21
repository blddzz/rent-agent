import re
from datetime import datetime
from urllib.parse import urlsplit
from uuid import NAMESPACE_URL, uuid5

import httpx
from bs4 import BeautifulSoup, Tag
from pydantic import ValidationError

from app.integrations.html_parsing import (
    LISTING_TAG_NOISE,
    TAG_NOISE,
    listing_photos,
    listing_tags,
    within_domain,
)
from app.integrations.sources.base import HttpListingAdapter, PageRequest
from app.rental.listings import ExternalSource, Listing

LABEL = "Wellcee"
WELLCEE_ORIGIN = "https://www.wellcee.com"
WELLCEE_CITIES = {
    "北京": "beijing",
    "上海": "shanghai",
    "杭州": "hangzhou",
    "深圳": "shenzhen",
    "广州": "guangzhou",
    "成都": "chengdu",
    "武汉": "wuhan",
    "南京": "nanjing",
    "苏州": "suzhou",
    "天津": "tianjin",
    "重庆": "chongqing",
    "西安": "xian",
}
WELLCEE_DETAIL = re.compile(r"^/(?:en/)?rent-apartment/([0-9]{1,64})$")
WELLCEE_PRICE = re.compile(r"([0-9][0-9,]*)\s*RMB\s*/\s*(?:月|M)", re.I)
WELLCEE_EMPTY = re.compile(
    r"\bno (?:matching )?(?:listings|results|apartments|properties)\b", re.I
)


def wellcee_url(city: str) -> str:
    return f"{WELLCEE_ORIGIN}/rent-apartment/{WELLCEE_CITIES[city]}/list"


def _wellcee_photo(card: Tag, page_url: str) -> str | None:
    for photo in listing_photos(card, page_url, ("wellcee.com",)):
        host = urlsplit(photo).hostname
        if host == "upp.wellcee.com" or "/w/300/h/300" in photo.lower():
            continue
        if host == "hp.wellcee.com" or "qnimg" in photo.lower():
            return photo
    return None


def parse_wellcee_html(
    html: str, *, city: str, page_url: str, queried_at: datetime
) -> list[Listing]:
    soup = BeautifulSoup(html, "html.parser")
    records: dict[str, Listing] = {}
    for card in soup.find_all("a", href=WELLCEE_DETAIL):
        href = card.get("href")
        if not isinstance(href, str) or not (match := WELLCEE_DETAIL.fullmatch(href)):
            continue
        reference = match[1]
        if reference in records:
            continue
        texts = list(card.stripped_strings)
        for index, text in enumerate(texts):
            if price_match := WELLCEE_PRICE.fullmatch(text):
                after_price = texts[index + 1 :]
                break
        else:
            continue
        number = price_match[1].replace(",", "")
        if len(number) > 6 or not 300 <= (price := int(number)) <= 500_000:
            continue
        location = after_price[0] if after_price else ""
        if LISTING_TAG_NOISE.fullmatch(location) or TAG_NOISE.fullmatch(location):
            location = ""
        tags = listing_tags(after_price[1:] if location else after_price)
        detail = f"{WELLCEE_ORIGIN}/rent-apartment/{reference}"
        title = " · ".join([location, *tags[:2]]) if location else "Wellcee 房源"
        try:
            records[reference] = Listing(
                id=uuid5(NAMESPACE_URL, f"wellcee:{detail}").hex,
                title=title[:120],
                city=city,
                district=location.split(maxsplit=1)[0][:40] if location else None,
                address=location[:200] or None,
                monthly_rent_cny=price,
                source_kind="external",
                source_name=LABEL,
                source_note="Wellcee 挂牌信息。具体空房、租期和附加费用请向发布者核对。",
                snapshot_date=queried_at.date(),
                external_source=ExternalSource(
                    provider="wellcee",
                    reference=reference,
                    url=detail,
                    queried_at=queried_at,
                    rent_from_cny=price,
                    rent_to_cny=price,
                    photo_url=_wellcee_photo(card, page_url),
                    tags=tags,
                ),
            )
        except ValidationError:
            continue
    return list(records.values())


class WellceeAdapter(HttpListingAdapter):
    provider = "wellcee"
    label = LABEL
    city_codes = WELLCEE_CITIES
    pagination = "first_page"
    keyword_strategy = "client"
    parse_html = staticmethod(parse_wellcee_html)

    def url(self, request: PageRequest) -> str:
        return wellcee_url(request.city)

    def keyword_key(self, request: PageRequest) -> str:
        return ""

    def matches_list_location(self, city: str, url: httpx.URL) -> bool:
        path = url.path.rstrip("/")
        expected_path = f"/rent-apartment/{self.city_codes[city]}/list"
        return (
            url.scheme == "https"
            and within_domain(url.host, "wellcee.com")
            and path
            in (
                expected_path,
                f"/en{expected_path}",
            )
        )

    def readable_empty_page(self, soup: BeautifulSoup, content: str) -> bool:
        return bool(
            WELLCEE_EMPTY.search(content) or soup.find("a", href=WELLCEE_DETAIL)
        )
