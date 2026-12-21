"""Pure HTML field and URL parsing shared by listing sources."""

import re
from collections.abc import Iterable, Iterator
from urllib.parse import urljoin, urlsplit, urlunsplit

from bs4 import BeautifulSoup, Tag

CHROME_TAGS = ("header", "nav", "footer", "script", "style")
EMPTY_RESULTS = re.compile(
    r"没有找到|未找到|暂无(?:符合|相关|房源)|无符合|没有符合|没有相关|没有房源|无房源"
)
RENT_NUMBER = re.compile(r"(?<![\d.])\d+(?:,\d{3})*(?![\d.])")
LAYOUT = re.compile(
    r"\d{1,2}\s*室(?:\s*\d{1,2}\s*厅)?(?:\s*\d{1,2}\s*卫)?|开间|单间|一居室"
)
AREA = re.compile(r"(\d{1,5}(?:\.\d+)?)\s*(?:㎡|平方米|平米|m²|m2|m\^2)", re.I)
FLOOR = re.compile(
    r"(?:\d{1,3}\s*/\s*\d{1,3}\s*层|"
    r"(?<!\d)\d{1,3}\s*层\s*[（(]\s*(?:共\s*)?\d{1,3}\s*层\s*[）)]|"
    r"(?:[高中低](?:楼)?层|第\s*\d{1,3}\s*层)"
    r"\s*(?:[（(]\s*(?:共\s*)?\d{1,3}\s*层\s*[）)]|[/／共]\s*\d{1,3}\s*层)?)"
)
TAG_NOISE = re.compile(r"^\d+(?:\.\d+)?(?:元|㎡|m²|室|厅|卫|层)?$", re.I)
PLACEHOLDER_IMAGE = re.compile(r"/default/\d+-\d+\.(?:png|jpe?g)$", re.I)


def attribute(tag: Tag, key: str) -> str | None:
    value = tag.get(key)
    return value if isinstance(value, str) else None


def content_text(soup: BeautifulSoup) -> str:
    return " ".join(
        text
        for node in soup.find_all(string=True)
        if (text := str(node).strip()) and not node.find_parent(CHROME_TAGS)
    )


def extract_floor(text: str) -> str | None:
    match = FLOOR.search(text)
    if not match:
        return None
    normalized = re.sub(r"\s+", "", match[0])
    return normalized[:24] or None


def parse_rent(tag: Tag | None) -> int | None:
    price = clean_text(tag)
    if re.search(r"(?:/|每)\s*(?:天|日|周|年)|起", price):
        return None
    numbers = RENT_NUMBER.findall(price)
    if len(numbers) != 1:
        return None
    number = numbers[0].replace(",", "")
    if len(number) > 6:
        return None
    rent = int(number)
    return rent if 300 <= rent <= 500_000 else None


def safe_url(
    value: str | None, page_url: str, domains: tuple[str, ...], *, photo: bool = False
) -> str | None:
    if not value or re.search(r"[\s\\]", value.strip()):
        return None
    try:
        url = urlsplit(urljoin(page_url, value.strip()))
        allowed_schemes = ("https",) if photo else ("http", "https")
        if (
            url.scheme not in allowed_schemes
            or url.username is not None
            or url.password is not None
            or url.port not in (None, 443)
            or not url.hostname
            or not any(within_domain(url.hostname, domain) for domain in domains)
        ):
            return None
        return urlunsplit(
            (
                "https",
                url.hostname,
                url.path if photo else url.path.rstrip("/"),
                url.query if photo else "",
                "",
            )
        )
    except ValueError:
        return None


def clean_text(tag: Tag | None) -> str:
    return tag.get_text(" ", strip=True) if tag is not None else ""


def within_domain(hostname: str, domain: str) -> bool:
    return hostname == domain or hostname.endswith(f".{domain}")


LISTING_TAG_NOISE = re.compile(
    r"new|renew|最后登录|last login|\d{4}[-/]\d{1,2}[-/]\d{1,2}", re.I
)
PLACEHOLDER_PHOTO = re.compile(
    r"(?:^|[/_.-])(?:placeholder|loading(?:\d+_\d+)?|no[_-]?pic|default)(?:[/_.-]|$)",
    re.I,
)


def listing_tags(texts: Iterable[str]) -> list[str]:
    tags = []
    seen: set[str] = set()
    for text in texts:
        tag = " ".join(text.split())
        key = tag.casefold()
        if (
            not 2 <= len(tag) <= 10
            or TAG_NOISE.fullmatch(tag)
            or LISTING_TAG_NOISE.fullmatch(tag)
            or key in seen
        ):
            continue
        seen.add(key)
        tags.append(tag)
        if len(tags) == 6:
            break
    return tags


def listing_photos(card: Tag, page_url: str, domains: tuple[str, ...]) -> Iterator[str]:
    images = card.select("img")
    for attr in ("data-original", "data-src", "src"):
        for image in images:
            photo = safe_url(attribute(image, attr), page_url, domains, photo=True)
            if not photo:
                continue
            path = urlsplit(photo).path
            if not (PLACEHOLDER_PHOTO.search(path) or PLACEHOLDER_IMAGE.search(path)):
                yield photo
