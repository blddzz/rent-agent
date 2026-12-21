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
from app.integrations.platform_connection import CITY_CODES, LABELS
from app.integrations.sources.base import (
    BrowserCard,
    BrowserListingAdapter,
    browser_district,
    browser_title,
    normalize_search_keyword,
)

ANJUKE_CITIES = CITY_CODES
ANJUKE_DETAIL_PATH = re.compile(
    r"/fangyuan/(?!p\d+$)(?=[^/]*\d)[A-Za-z0-9_-]+(?:\.s?html?)?", re.I
)


class AnjukeAdapter(BrowserListingAdapter):
    provider = "anjuke"
    label = LABELS[provider]
    city_codes = ANJUKE_CITIES
    card_selector = ".zu-itemmod"
    tag_selector = ".details-item.bot-tag span, .tag, .item-condition span"
    photo_domains = ("ajkimg.com", "58cdn.com.cn", "anjukestatic.com")
    source_note = "安居客挂牌信息。具体空房、租期和附加费用请向房东或经纪人核对。"
    reference_pattern = re.compile(r"(?:^|/)(?:[a-zA-Z])?(\d+)(?:\.s?html?)?/?$")

    def rental_url(
        self, code: str, *, page: int = 1, keyword: str | None = None
    ) -> str:
        origin = f"https://{code}.zu.anjuke.com"
        if keyword := normalize_search_keyword(keyword):
            suffix = f"p{page}/" if page > 1 else ""
            return f"{origin}/fangyuan/{suffix}?q={quote(keyword, safe='')}"
        return f"{origin}/" if page <= 1 else f"{origin}/fangyuan/p{page}/"

    def is_detail_path(self, path: str) -> bool:
        return ANJUKE_DETAIL_PATH.fullmatch(path) is not None

    def keep_tag(self, label: str) -> bool:
        return not (LAYOUT.search(label) or AREA.search(label) or "元/" in label)

    def card_fields(self, card: Tag) -> BrowserCard:
        title_tag = card.select_one("h3, .house-title")
        anchors = card.select("a[href]")
        parts = [clean_text(tag) for tag in card.select(".details-item")]
        details = " ".join(parts)
        address = clean_text(card.select_one("address, .address"))
        if not address:
            address = " ".join(
                part for part in parts if not (AREA.search(part) or LAYOUT.search(part))
            )
        links = [
            attribute(card, "link"),
            *(
                attribute(anchor, "href")
                for anchor in card.select(
                    "h3 a[href], .house-title a[href], a.house-title[href]"
                )
            ),
        ]
        links.extend(attribute(anchor, "href") for anchor in anchors)
        return BrowserCard(
            title=browser_title(title_tag, anchors),
            price=parse_rent(card.select_one(".price")),
            details=details,
            address=address,
            district=browser_district(address) or browser_district(details),
            links=links,
        )
