import re
from datetime import datetime
from hashlib import sha256
from urllib.parse import quote, urlsplit
from uuid import NAMESPACE_URL, uuid5

import httpx
from bs4 import BeautifulSoup, Tag
from pydantic import ValidationError

from app.integrations.html_parsing import (
    AREA,
    LAYOUT,
    attribute,
    clean_text,
    extract_floor,
    listing_photos,
    listing_tags,
    parse_rent,
    safe_url,
    within_domain,
)
from app.integrations.sources.base import HttpListingAdapter, PageRequest
from app.rental.listings import ExternalSource, Listing

LABEL = "房天下"
FANG_ORIGIN = "https://zu.fang.com"
FANG_CITIES = {
    "北京": "bj",
    "上海": "sh",
    "杭州": "hz",
    "深圳": "sz",
    "广州": "gz",
    "成都": "cd",
    "武汉": "wuhan",
    "南京": "nj",
    "苏州": "suzhou",
    "天津": "tj",
    "重庆": "cq",
    "西安": "xian",
}
FANG_NO_MATCHES = re.compile(r"^\s*(?:很抱歉[，,]\s*)?没有找到相符的房源")
FANG_REFERENCE = re.compile(r"([A-Za-z0-9_-]{1,64})\.s?html?", re.I)


def fang_url(
    city: str, *, max_monthly_rent_cny: int, page: int = 1, keyword: str | None = None
) -> str:
    url = f"{FANG_ORIGIN}/{FANG_CITIES[city]}/"
    segments = []
    if max_monthly_rent_cny < 999_999:
        segments.append(f"c20-d2{max_monthly_rent_cny}")
    if page > 1:
        segments.append(f"i3{page}")
    if keyword:
        segments.append(f"kw{quote(keyword, safe='')}")
    return url + f"house/{'-'.join(segments)}/" if segments else url


def _fang_city_hosts(slug: str) -> set[str]:
    hosts = {f"{slug}.fang.com", f"{slug}.zu.fang.com", f"zu.{slug}.fang.com"}
    if slug == "bj":
        hosts.add("zu1.fang.com")
    return hosts


def _fang_detail(card: Tag, slug: str, page_url: str) -> str | None:
    anchors = card.select("p.title a[href]") + card.select("dt.img a[href]")
    for anchor in anchors:
        url = safe_url(attribute(anchor, "href"), page_url, ("fang.com",))
        if not url:
            continue
        target = urlsplit(url)
        path, _, filename = target.path.rpartition("/")
        if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", filename):
            continue
        if path == f"/{slug}/chuzu" or (
            path == "/chuzu" and target.hostname in _fang_city_hosts(slug)
        ):
            return f"{FANG_ORIGIN}/{slug}/chuzu/{filename}"
    return None


def parse_fang_html(
    html: str, *, city: str, page_url: str, queried_at: datetime
) -> list[Listing]:
    soup = BeautifulSoup(html, "html.parser")
    if soup.find(string=FANG_NO_MATCHES):
        return []
    slug = FANG_CITIES[city]
    records: dict[str, Listing] = {}
    for card in soup.select("dl.list"):
        detail = _fang_detail(card, slug, page_url)
        price = parse_rent(card.select_one(".moreInfo .price"))
        title = clean_text(card.select_one("p.title a")) or clean_text(
            card.select_one("p.title")
        )
        if detail is None or price is None or not title or detail in records:
            continue
        path = urlsplit(detail).path
        reference = FANG_REFERENCE.fullmatch(path.rsplit("/", 1)[-1])
        specs = clean_text(card.select_one("p.font15"))
        layout = LAYOUT.search(specs)
        area = AREA.search(specs)
        area_sqm = int(float(area[1]) + 0.5) if area else 0
        parts = [part for tag in card.select("p.gray6 a") if (part := clean_text(tag))]
        subway = clean_text(card.select_one("span.subInfor"))
        note = "房天下挂牌信息。具体空房、租期和附加费用请向房东或经纪人核对。"
        try:
            records[detail] = Listing(
                id=uuid5(NAMESPACE_URL, f"fang:{detail}").hex,
                title=title[:120],
                city=city,
                district=parts[0][:40] if parts else None,
                address=" · ".join(parts)[:200] or None,
                layout=re.sub(r"\s+", "", layout[0]) if layout else None,
                area_sqm=area_sqm if 0 < area_sqm <= 65_535 else None,
                monthly_rent_cny=price,
                source_kind="external",
                source_name=LABEL,
                source_note=f"{note}{subway}"[:500],
                snapshot_date=queried_at.date(),
                external_source=ExternalSource(
                    provider="fang",
                    reference=reference[1]
                    if reference
                    else sha256(path.encode()).hexdigest()[:24],
                    url=detail,
                    queried_at=queried_at,
                    rent_from_cny=price,
                    rent_to_cny=price,
                    photo_url=next(
                        listing_photos(card, page_url, ("soufunimg.com", "fang.com")),
                        None,
                    ),
                    floor=extract_floor(specs),
                    tags=listing_tags(
                        clean_text(tag)
                        for tag in card.select("span.note:not(.subInfor)")
                    ),
                ),
            )
        except ValidationError:
            continue
    return list(records.values())


class FangAdapter(HttpListingAdapter):
    provider = "fang"
    label = LABEL
    city_codes = FANG_CITIES
    parse_html = staticmethod(parse_fang_html)

    def url(self, request: PageRequest) -> str:
        return fang_url(
            request.city,
            max_monthly_rent_cny=request.filters.max_monthly_rent_cny,
            keyword=request.keyword,
            page=request.page,
        )

    def keyword_key(self, request: PageRequest) -> str:
        return f"r{request.filters.max_monthly_rent_cny}:{request.keyword or ''}"

    def matches_list_location(self, city: str, url: httpx.URL) -> bool:
        slug = self.city_codes[city]
        path = url.path.rstrip("/")
        return (
            url.scheme == "https"
            and within_domain(url.host, "fang.com")
            and (
                path == f"/{slug}"
                or path.startswith(f"/{slug}/house/")
                or (
                    url.host in _fang_city_hosts(slug)
                    and (not path or path.startswith("/house/"))
                )
            )
        )

    def readable_empty_page(self, soup: BeautifulSoup, content: str) -> bool:
        return soup.select_one("dl.list") is not None
