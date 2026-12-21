import re
from collections.abc import Callable, Collection, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal, Protocol
from urllib.parse import urlsplit
from uuid import NAMESPACE_URL, uuid5

import httpx
from bs4 import BeautifulSoup, Tag
from pydantic import Field, HttpUrl, StringConstraints, ValidationError

from app.integrations.cache import (
    CachedListings,
    ExternalListingCache,
    provider_cache_key,
)
from app.integrations.html_parsing import (
    AREA,
    EMPTY_RESULTS,
    LAYOUT,
    PLACEHOLDER_IMAGE,
    TAG_NOISE,
    attribute,
    clean_text,
    content_text,
    extract_floor,
    safe_url,
)
from app.integrations.listing_source_errors import ListingSourceError
from app.integrations.platform_connection import (
    CITY_CODES,
    DOMAINS,
    BrowserProvider,
    PlatformConnectionManager,
    expected_hosts,
    manual_setup_error,
)
from app.rental.listings import (
    ExternalProvider,
    ExternalSource,
    Listing,
    ListingFilters,
    ShortText,
    filter_listings,
)

MAX_SEARCH_PAGE = 5
HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9",
}

HttpProvider = Literal["fang", "wellcee"]
CacheStatus = Literal["live", "hit", "partial_hit"]
Pagination = Literal["server", "first_page", "project_batches"]
KeywordStrategy = Literal["server", "client"]


class OfferSelection(ListingFilters):
    reference: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9._-]{1,64}$")]
    provider: ExternalProvider = "guanyu"
    keyword: ShortText | None = None
    page: int = Field(default=1, ge=1, le=MAX_SEARCH_PAGE)
    refresh: bool = False


@dataclass
class ProviderSnapshot:
    records: list[Listing]
    partial: bool = False
    has_more: bool = False
    cache_status: CacheStatus = "live"
    cached_at: datetime | None = None
    over_budget: bool = False
    message: str | None = None
    stale: bool = False
    revalidating: bool = False
    updated_at: datetime | None = None


class CacheEntry(Protocol):
    @property
    def fetched_at(self) -> datetime: ...


class OutboundFetch(Protocol):
    def __call__(
        self, provider: ExternalProvider, *, refresh: bool, pace_at_entry: bool = True
    ) -> AbstractContextManager[Callable[[], None]]: ...


class BrowserLoad(Protocol):
    def __call__(
        self,
        provider: ExternalProvider,
        url: str,
        read: Callable[[], CachedListings | None],
        load: Callable[[], CachedListings],
        *,
        manual_retry: bool,
    ) -> tuple[CachedListings, bool]: ...


class BrowserFetch(Protocol):
    def __call__(
        self,
        url: str,
        *,
        provider: BrowserProvider,
        city: str,
        cookie_file: Path,
        profile_dir: Path,
        before_navigation: Callable[[], None],
    ) -> tuple[str, str]: ...


@dataclass(frozen=True)
class BrowserConnection:
    cookie_dir: str
    profile_dir: str | None
    require_available: Callable[[BrowserProvider, str], None]
    fetch_page: BrowserFetch


@dataclass(frozen=True)
class DistrictPriority:
    target_district: str
    adjacent_districts: tuple[str, ...]


@dataclass(frozen=True)
class AdapterContext:
    """Services shared by adapters within one search or offer resolution."""

    get_cache: Callable[[], ExternalListingCache]
    lock: Callable[[str], AbstractContextManager]
    outbound_fetch: OutboundFetch
    cache_hit: Callable[
        [
            ExternalProvider,
            str,
            CacheEntry,
            Callable[[], CacheEntry | None],
            Callable[[], object],
        ],
        tuple[bool, bool],
    ]
    cooldown: Callable[[ExternalProvider], ListingSourceError | None]
    browser_load: BrowserLoad
    connections: BrowserConnection
    district_priority: DistrictPriority | None = None


class ListingSourceAdapter(Protocol):
    """Platform listing discovery, caching and selection for one source."""

    @property
    def provider(self) -> ExternalProvider: ...

    label: str
    requires_cookie: bool
    auth_supported: bool
    city_codes: Mapping[str, str]
    pagination: Pagination
    keyword_strategy: KeywordStrategy

    @property
    def supported_cities(self) -> Collection[str]: ...

    def build_cache_key(
        self, filters: ListingFilters, *, keyword: str | None = None, page: int = 1
    ) -> str: ...

    def fetch_snapshot(
        self,
        filters: ListingFilters,
        *,
        keyword: str | None = None,
        page: int = 1,
        refresh: bool = False,
        context: AdapterContext,
    ) -> ProviderSnapshot: ...

    def resolve_offer(
        self, selection: OfferSelection, *, context: AdapterContext
    ) -> Listing: ...

    def lookup_identity(
        self, listing: Listing, *, context: AdapterContext
    ) -> Listing | None: ...


class SourceMetadata[ProviderT: ExternalProvider]:
    provider: ProviderT
    label: str
    city_codes: Mapping[str, str]
    pagination: Pagination = "server"
    keyword_strategy: KeywordStrategy = "server"
    requires_cookie = False
    auth_supported = False

    @property
    def supported_cities(self) -> Collection[str]:
        return self.city_codes.keys()


def normalize_search_keyword(keyword: str | None) -> str | None:
    if not keyword:
        return None
    cleaned = " ".join(keyword.split())
    return re.sub(r"(?:\s*(?:附近|周边|旁边|一带|周围))+$", "", cleaned) or None


def keyword_matches(
    listing: Listing, needle: str, *, include_tags: bool = False
) -> bool:
    parts = (listing.title, listing.district, listing.address)
    if include_tags and listing.external_source:
        parts += tuple(listing.external_source.tags)
    return any(needle in part.casefold() for part in parts if part)


def find_offer(
    entry: CachedListings, provider: ExternalProvider, reference: str
) -> Listing | None:
    return next(
        (
            listing
            for listing in entry.listings
            if (metadata := listing.external_source)
            and metadata.provider == provider
            and metadata.reference == reference
        ),
        None,
    )


@dataclass(frozen=True)
class PageRequest:
    filters: ListingFilters
    keyword: str | None
    page: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "keyword", normalize_search_keyword(self.keyword))

    @property
    def city(self) -> str:
        return self.filters.city


class PagedListingAdapter[ProviderT: ExternalProvider](SourceMetadata[ProviderT]):
    def cache_city_code(self, city: str) -> str:
        return self.city_codes[city]

    def keyword_key(self, request: PageRequest) -> str:
        return request.keyword or ""

    def build_cache_key(
        self, filters: ListingFilters, *, keyword: str | None = None, page: int = 1
    ) -> str:
        request = PageRequest(filters, keyword, page)
        return provider_cache_key(
            self.provider,
            self.cache_city_code(request.city),
            self.keyword_key(request),
            page=1 if self.pagination == "first_page" else page,
        )

    def _load(
        self,
        request: PageRequest,
        context: AdapterContext,
        cache: ExternalListingCache,
        *,
        refresh: bool,
        reference: str | None = None,
        background: bool = False,
    ) -> tuple[CachedListings, bool]:
        raise NotImplementedError

    def _read(
        self,
        cache: ExternalListingCache,
        request: PageRequest,
        reference: str | None = None,
    ) -> CachedListings | None:
        key = self.build_cache_key(
            request.filters, keyword=request.keyword, page=request.page
        )
        entry = cache.get_json(key, CachedListings)
        if entry is not None and (
            reference is None or find_offer(entry, self.provider, reference)
        ):
            return entry
        return None

    def _write(
        self, cache: ExternalListingCache, request: PageRequest, entry: CachedListings
    ) -> None:
        key = self.build_cache_key(
            request.filters, keyword=request.keyword, page=request.page
        )
        cache.set_json(key, entry)

    def fetch_snapshot(
        self,
        filters: ListingFilters,
        *,
        keyword: str | None = None,
        page: int = 1,
        refresh: bool = False,
        context: AdapterContext,
    ) -> ProviderSnapshot:
        if self.pagination == "first_page" and page > 1:
            return ProviderSnapshot(records=[])

        cache = context.get_cache()
        request = PageRequest(filters, keyword, page)
        entry, hit = self._load(request, context, cache, refresh=refresh)
        stale = revalidating = False
        if hit:
            stale, revalidating = context.cache_hit(
                self.provider,
                self.build_cache_key(filters, keyword=keyword, page=page),
                entry,
                lambda: self._read(cache, request),
                lambda: self._load(
                    request, context, cache, refresh=True, background=True
                ),
            )
        records = entry.listings
        if self.keyword_strategy == "client" and request.keyword:
            needle = request.keyword.casefold()
            records = [
                listing
                for listing in records
                if keyword_matches(listing, needle, include_tags=True)
            ]
        return ProviderSnapshot(
            records=records,
            cache_status="hit" if hit else "live",
            cached_at=entry.fetched_at if hit else None,
            stale=stale,
            revalidating=revalidating,
            updated_at=entry.fetched_at,
        )

    def resolve_offer(
        self, selection: OfferSelection, *, context: AdapterContext
    ) -> Listing:
        cache = context.get_cache()
        page = 1 if self.pagination == "first_page" else selection.page
        listing = None
        if not selection.refresh:
            latest: tuple[datetime, bool, int] | None = None
            pages = (
                (1,)
                if self.pagination == "first_page"
                else range(MAX_SEARCH_PAGE, 0, -1)
            )
            for candidate_page in pages:
                request = PageRequest(selection, selection.keyword, candidate_page)
                cached = self._read(cache, request)
                if cached is None:
                    continue
                candidate = find_offer(cached, self.provider, selection.reference)
                order = (cached.fetched_at, candidate_page == page, -candidate_page)
                if candidate is not None and (latest is None or order > latest):
                    latest, listing = order, candidate
        if listing is None:
            request = PageRequest(selection, selection.keyword, page)
            entry, _ = self._load(
                request,
                context,
                cache,
                refresh=selection.refresh,
                reference=selection.reference,
            )
            listing = find_offer(entry, self.provider, selection.reference)
        if listing is None:
            raise ListingSourceError(
                "source_offer_missing", "平台已找不到该房源，请重新查询。", 404
            )
        result = filter_listings([listing], selection)
        if result.matches or result.pending_confirmation:
            return listing
        raise ListingSourceError(
            "source_offer_changed", "挂牌报价或租期已变化，请重新查询。", 409
        )

    def lookup_identity(
        self, listing: Listing, *, context: AdapterContext
    ) -> Listing | None:
        """Read source facts before applying any workspace budget or lease filter."""
        source = listing.external_source
        assert source is not None
        filters = ListingFilters(
            city=listing.city, max_monthly_rent_cny=999_999, lease_months=65_535
        )
        pages = (
            (1,) if self.pagination == "first_page" else range(1, MAX_SEARCH_PAGE + 1)
        )
        for page in pages:
            request = PageRequest(filters, None, page)
            entry, _ = self._load(
                request,
                context,
                context.get_cache(),
                refresh=True,
                reference=source.reference,
            )
            matches = [
                item
                for item in entry.listings
                if item.external_source is not None
                and item.external_source.provider == source.provider
                and item.external_source.reference == source.reference
                and str(item.external_source.url) == str(source.url)
            ]
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                raise ListingSourceError(
                    "source_unavailable", "来源身份存在歧义。", 502
                )
        return None


class HttpListingAdapter(PagedListingAdapter[HttpProvider]):
    def __init__(self, *, transport: httpx.BaseTransport | None = None) -> None:
        self._transport = transport

    def cache_city_code(self, city: str) -> str:
        # The legacy cache uses shared city codes for the HTTP providers' URL slugs.
        return CITY_CODES[city]

    def url(self, request: PageRequest) -> str:
        raise NotImplementedError

    def matches_list_location(self, city: str, url: httpx.URL) -> bool:
        raise NotImplementedError

    def readable_empty_page(self, soup: BeautifulSoup, content: str) -> bool:
        raise NotImplementedError

    def parse_html(
        self, html: str, *, city: str, page_url: str, queried_at: datetime
    ) -> list[Listing]:
        raise NotImplementedError

    def fetch_listings(self, city: str, url: str) -> CachedListings:
        error = ListingSourceError(
            "source_unavailable", f"{self.label}暂时无法读取，请稍后重试。", 502
        )
        try:
            with httpx.Client(
                timeout=12,
                follow_redirects=True,
                headers=HTTP_HEADERS,
                transport=self._transport,
            ) as client:
                response = client.get(url)
                response.raise_for_status()
        except httpx.HTTPError as exc:
            raise error from exc
        if not self.matches_list_location(city, response.url):
            raise error
        queried_at = datetime.now(UTC)
        html = response.text
        records = self.parse_html(
            html, city=city, page_url=str(response.url), queried_at=queried_at
        )
        if not records:
            soup = BeautifulSoup(html, "html.parser")
            content = content_text(soup)
            if not EMPTY_RESULTS.search(content) and not self.readable_empty_page(
                soup, content
            ):
                raise error
        return CachedListings(fetched_at=queried_at, listings=records)

    def _load(
        self,
        request: PageRequest,
        context: AdapterContext,
        cache: ExternalListingCache,
        *,
        refresh: bool,
        reference: str | None = None,
        background: bool = False,
    ) -> tuple[CachedListings, bool]:
        url = self.url(request)
        with context.lock(url):
            if (
                not refresh
                and (entry := self._read(cache, request, reference)) is not None
            ):
                return entry, True
            with context.outbound_fetch(
                self.provider, refresh=refresh and not background
            ):
                entry = self.fetch_listings(request.city, url)
            self._write(cache, request, entry)
            return entry, False


LOGIN = re.compile(
    r"请(?:先|重新)?登[录陆]|登录后|登录贝壳|账号登录|手机(?:号)?登录|扫码登录|"
    r"(?:登录|cookie|session).{0,12}(?:过期|失效|expired)|\blogin\b|sign in",
    re.I,
)
LOGIN_URL = re.compile(
    r"(?:^|[./_-])(?:c?login|passport|signin|auth)(?:$|[./_-])", re.I
)
VERIFICATION = re.compile(
    r"验证|人机|滑块|访问受限|访问异常|异常访问|访问(?:过于)?频繁|访问被拒绝|captcha|blocked|access denied",
    re.I,
)
VERIFICATION_URL = re.compile(r"captcha|verify|challenge|security", re.I)
DISTRICT = re.compile(r"(?<![\w])([\u4e00-\u9fff]{1,10}?(?:区|县|旗))(?=$|[\s/·-])")
DISTRICT_WITHOUT_SUFFIX = re.compile(
    r"(?:^|\s)([\u4e00-\u9fff]{2,8})\s*-\s*[\u4e00-\u9fff]"
)
REFERENCE = re.compile(r"[A-Za-z0-9._-]{1,64}")


def browser_district(text: str) -> str:
    match = DISTRICT.search(text) or DISTRICT_WITHOUT_SUFFIX.search(text)
    return match[1] if match else ""


@dataclass(frozen=True)
class BrowserCard:
    title: str
    price: int | None
    details: str
    address: str
    district: str
    links: list[str | None]


def browser_title(node: Tag | None, anchors: list[Tag]) -> str:
    return clean_text(node) or next(
        (label for anchor in anchors if (label := clean_text(anchor))), ""
    )


class BrowserListingAdapter(PagedListingAdapter[BrowserProvider]):
    auth_supported = True
    card_selector: str

    def rental_url(
        self, code: str, *, page: int = 1, keyword: str | None = None
    ) -> str:
        raise NotImplementedError

    def authorization_url(self, code: str) -> str:
        return self.rental_url(code)

    photo_domains: tuple[str, ...]
    source_note: str
    reference_pattern: re.Pattern[str]
    tag_selector: str

    def card_fields(self, card: Tag) -> BrowserCard:
        raise NotImplementedError

    def is_detail_path(self, path: str) -> bool:
        raise NotImplementedError

    def keep_tag(self, label: str) -> bool:
        return True

    def check_access(
        self,
        soup: BeautifulSoup,
        *,
        has_cards: bool,
        city: str,
        url: str,
        hard_only: bool = False,
    ) -> None:
        if has_cards:
            return
        target = urlsplit(url)
        location = f"{target.hostname or ''} {target.path}"
        if VERIFICATION_URL.search(location) or soup.select_one(
            'iframe[src*="captcha" i], iframe[src*="verify" i]'
        ):
            raise manual_setup_error(self.provider, city, verification_page=True)
        if LOGIN_URL.search(location):
            raise manual_setup_error(self.provider, city)
        if hard_only:
            return
        body = content_text(soup)
        if EMPTY_RESULTS.search(body):
            return
        if LOGIN.search(body):
            raise manual_setup_error(self.provider, city)
        if VERIFICATION.search(body):
            raise manual_setup_error(self.provider, city, verification_page=True)

    def parse_html(
        self, html: str, *, city: str, page_url: str, queried_at: datetime
    ) -> list[Listing]:
        soup = BeautifulSoup(html, "html.parser")
        cards = soup.select(self.card_selector)
        self.check_access(soup, has_cards=bool(cards), city=city, url=page_url)
        listings: dict[str, Listing] = {}
        allowed_hosts = expected_hosts(self.provider, self.city_codes.get(city, ""))
        if not allowed_hosts and (hostname := urlsplit(page_url).hostname):
            allowed_hosts = frozenset({hostname})
        for card in cards:
            listing = self._card_listing(
                card, city, page_url, queried_at, allowed_hosts
            )
            if listing is not None:
                listings.setdefault(listing.id, listing)
        return list(listings.values())

    def _detail_url(
        self, links: list[str | None], page_url: str, allowed_hosts: frozenset[str]
    ) -> str | None:
        for candidate in links:
            url = safe_url(candidate, page_url, (DOMAINS[self.provider],))
            if url is None:
                continue
            target = urlsplit(url)
            if target.hostname in allowed_hosts and self.is_detail_path(target.path):
                return url
        return None

    def _tags(self, card: Tag) -> list[str]:
        tags: list[str] = []
        for node in card.select(self.tag_selector):
            label = re.sub(r"\s+", "", clean_text(node))
            if (
                not (2 <= len(label) <= 10)
                or TAG_NOISE.fullmatch(label)
                or label in tags
                or not self.keep_tag(label)
            ):
                continue
            tags.append(label)
            if len(tags) >= 6:
                break
        return tags

    def _photo(self, card: Tag, page_url: str) -> str | None:
        if (image := card.select_one("img")) is not None:
            for attr in ("data-src", "lazy_src", "src"):
                photo = safe_url(
                    attribute(image, attr), page_url, self.photo_domains, photo=True
                )
                if photo and not PLACEHOLDER_IMAGE.search(urlsplit(photo).path):
                    return photo
        return None

    def _card_listing(
        self,
        card: Tag,
        city: str,
        page_url: str,
        queried_at: datetime,
        allowed_hosts: frozenset[str],
    ) -> Listing | None:
        fields = self.card_fields(card)
        detail_url = self._detail_url(fields.links, page_url, allowed_hosts)
        if detail_url is None or fields.price is None or not fields.title:
            return None
        path = urlsplit(detail_url).path
        match = self.reference_pattern.search(path)
        reference = (
            match[1]
            if match and REFERENCE.fullmatch(match[1])
            else sha256(path.encode()).hexdigest()[:24]
        )
        layout = LAYOUT.search(fields.details)
        area = AREA.search(fields.details)
        area_sqm = int(float(area[1]) + 0.5) if area else None
        try:
            return Listing(
                id=uuid5(NAMESPACE_URL, f"{self.provider}:{detail_url}").hex,
                title=fields.title[:120],
                city=city,
                district=fields.district[:40] or None,
                layout=re.sub(r"\s+", "", layout[0]) if layout else None,
                area_sqm=area_sqm if area_sqm and area_sqm <= 65_535 else None,
                address=fields.address[:200] or None,
                monthly_rent_cny=fields.price,
                source_kind="external",
                source_name=self.label,
                source_note=self.source_note,
                snapshot_date=queried_at.date(),
                external_source=ExternalSource(
                    provider=self.provider,
                    reference=reference,
                    url=HttpUrl(detail_url),
                    queried_at=queried_at,
                    rent_from_cny=fields.price,
                    rent_to_cny=fields.price,
                    photo_url=self._photo(card, page_url),
                    floor=extract_floor(fields.details),
                    tags=self._tags(card),
                ),
            )
        except ValidationError:
            return None

    def try_anonymous_http(
        self,
        url: str,
        request: PageRequest,
        cookie_file: Path,
        profile: Path,
        start: Callable[[], None],
    ) -> CachedListings | None:
        return None

    def _load(
        self,
        request: PageRequest,
        context: AdapterContext,
        cache: ExternalListingCache,
        *,
        refresh: bool,
        reference: str | None = None,
        background: bool = False,
    ) -> tuple[CachedListings, bool]:
        provider, city = self.provider, request.city
        connections = context.connections
        code = self.city_codes[city]
        cookie_file = PlatformConnectionManager.resolve_cookie_file(
            connections.cookie_dir, provider, code
        )
        profile = PlatformConnectionManager.profile_path(
            connections.cookie_dir, provider, profile_root=connections.profile_dir
        )
        if self.requires_cookie and reference is None and not cookie_file.is_file():
            raise manual_setup_error(provider, city)
        url = self.rental_url(code, page=request.page, keyword=request.keyword)
        manual_retry = refresh and not background

        def read() -> CachedListings | None:
            return None if refresh else self._read(cache, request, reference)

        def load() -> CachedListings:
            if self.requires_cookie and not cookie_file.is_file():
                raise manual_setup_error(provider, city)
            connections.require_available(provider, city)
            with context.outbound_fetch(
                provider, refresh=manual_retry, pace_at_entry=False
            ) as start:
                entry = self.try_anonymous_http(
                    url, request, cookie_file, profile, start
                )
                if entry is None:
                    page_url, html = connections.fetch_page(
                        url,
                        provider=provider,
                        city=city,
                        cookie_file=cookie_file,
                        profile_dir=profile,
                        before_navigation=start,
                    )
                    queried_at = datetime.now(UTC)
                    entry = CachedListings(
                        fetched_at=queried_at,
                        listings=self.parse_html(
                            html, city=city, page_url=page_url, queried_at=queried_at
                        ),
                    )
            self._write(cache, request, entry)
            return entry

        return context.browser_load(
            provider, url, read, load, manual_retry=manual_retry
        )
