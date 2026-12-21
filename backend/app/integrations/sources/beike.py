import re
from urllib.parse import quote

from bs4 import Tag

from app.integrations.html_parsing import (
    AREA,
    LAYOUT,
    attribute,
    clean_text,
    parse_rent,
)
from app.integrations.platform_connection import CITY_CODES, DOMAINS, LABELS
from app.integrations.sources.base import (
    BrowserCard,
    BrowserListingAdapter,
    browser_district,
    browser_title,
)

BEIKE_CITIES = CITY_CODES


class LianjiaCardAdapter(BrowserListingAdapter):
    card_selector = ".content__list--item"
    tag_selector = ".content__list--item--bottom i, .content__list--item--bottom span"
    reference_pattern = re.compile(r"\A/zufang/([A-Za-z0-9_-]+)\.html/?\Z")

    def rental_url(
        self, code: str, *, page: int = 1, keyword: str | None = None
    ) -> str:
        origin = f"https://{code}.{DOMAINS[self.provider]}/zufang/"
        prefix = f"pg{page}" if page > 1 else ""
        if keyword:
            return f"{origin}{prefix}rs{quote(keyword, safe='')}/"
        return f"{origin}{prefix}/" if prefix else origin

    def is_detail_path(self, path: str) -> bool:
        return path.startswith("/zufang/") and path.rstrip("/").endswith(".html")

    def card_fields(self, card: Tag) -> BrowserCard:
        title_tag = card.select_one(".content__list--item--title")
        anchors = card.select(
            'a[href*="/zufang/"], a[href*="ke.com"], a[href*="lianjia.com"]'
        )
        description = card.select_one(".content__list--item--des")
        details = clean_text(description)
        location_links = (
            [label for tag in description.select("a") if (label := clean_text(tag))]
            if description is not None
            else []
        )
        address = " · ".join(location_links)
        if not address:
            location = details.split("/", 1)[0].strip()
            if not (AREA.search(location) or LAYOUT.search(location)):
                address = location
        district = (
            location_links[0]
            if len(location_links) > 1
            else browser_district(address or details)
        )
        links = [
            attribute(anchor, "href")
            for anchor in card.select(".content__list--item--title a[href]")
        ]
        links.extend(attribute(anchor, "href") for anchor in anchors)
        return BrowserCard(
            title=browser_title(title_tag, anchors),
            price=parse_rent(card.select_one(".content__list--item-price")),
            details=details,
            address=address,
            district=district,
            links=links,
        )


class BeikeAdapter(LianjiaCardAdapter):
    provider = "beike"
    label = LABELS[provider]
    city_codes = BEIKE_CITIES
    photo_domains = ("ljcdn.com", "ke.com")
    source_note = "贝壳找房挂牌信息。具体空房、租期和附加费用请向经纪人或房东核对。"
    requires_cookie = True
