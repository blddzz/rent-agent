import json
import re
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from threading import Lock
from typing import Literal
from uuid import NAMESPACE_URL, uuid5

import httpx
from pydantic import AwareDatetime, BaseModel, Field, HttpUrl, ValidationError

from app.integrations.cache import CachedListings, ExternalListingCache
from app.integrations.listing_source_errors import ListingSourceError
from app.integrations.sources.base import (
    MAX_SEARCH_PAGE,
    AdapterContext,
    OfferSelection,
    ProviderSnapshot,
    SourceMetadata,
    keyword_matches,
)
from app.rental.districts import normalize_district, resolve_keyword_district
from app.rental.external_search import platform_listing_district
from app.rental.listings import ExternalSource, Listing, ListingFilters, filter_listings

PLATFORM = "龙湖冠寓"
CITY = "杭州"
ORIGIN = "https://www.iguanyu.com"
GUANYU_CITIES: dict[str, tuple[str, str]] = {
    "北京": ("bj", "1"),
    "上海": ("sh", "73"),
    "杭州": ("hz", "87"),
    "深圳": ("sz", "199"),
    "广州": ("gz", "197"),
    "成都": ("cd", "235"),
    "武汉": ("wh", "169"),
    "南京": ("nj", "74"),
    "苏州": ("sz1", "78"),
    "天津": ("tj", "2"),
    "重庆": ("cq", "234"),
    "西安": ("xa", "288"),
}
PROJECT_LIMIT = 8
SOURCE_ID = re.compile(r"[1-9][0-9]{0,8}")
MONTHLY_PRICE = re.compile(r"[¥￥]?([0-9]{1,9})(?:\s*[-–]\s*[¥￥]?([0-9]{1,9}))?")
GUANYU_REFERENCE = re.compile(r"[1-9][0-9]{0,8}\.[1-9][0-9]{0,8}")


def guanyu_city_info(city: str) -> tuple[str, str]:
    info = GUANYU_CITIES.get(city)
    if info is None:
        raise ListingSourceError(
            "source_city_unsupported", f"{PLATFORM}暂不支持{city}。", 422
        )
    return info


def guanyu_list_url(city: str) -> str:
    abbr, _ = guanyu_city_info(city)
    return f"{ORIGIN}/{abbr}/houselist"


def guanyu_detail_url(city: str) -> str:
    abbr, city_id = guanyu_city_info(city)
    return f"{ORIGIN}/{abbr}/guanyudetail/{city_id}/"


def validate_reference(reference: str) -> None:
    if not GUANYU_REFERENCE.fullmatch(reference):
        raise ValueError("冠寓房型编号无效")


def projects_cache_key(abbr: str) -> str:
    return f"rent_agent:guanyu:projects:{abbr}"


def project_cache_key(abbr: str, project_id: str) -> str:
    return f"rent_agent:guanyu:project:{abbr}:{project_id}"


class CachedProjects(BaseModel):
    fetched_at: AwareDatetime
    bookable: dict[str, int | None]
    districts: dict[str, str] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )


@dataclass(frozen=True)
class GuanyuCache:
    cache: ExternalListingCache
    abbr: str

    def get_projects(self) -> CachedProjects | None:
        return self.cache.get_json(projects_cache_key(self.abbr), CachedProjects)

    def set_projects(self, entry: CachedProjects) -> None:
        self.cache.set_json(projects_cache_key(self.abbr), entry)

    def get_rooms(self, project_ids: Sequence[str]) -> dict[str, CachedListings]:
        keys = {project_cache_key(self.abbr, item): item for item in project_ids}
        return {
            keys[key]: entry
            for key, entry in self.cache.get_many_json(
                list(keys), CachedListings
            ).items()
        }

    def set_rooms(self, project_id: str, entry: CachedListings) -> None:
        self.cache.set_json(project_cache_key(self.abbr, project_id), entry)


def source_page(
    client: httpx.Client, url: str, *, verified_project: bool = False
) -> dict:
    try:
        response = client.get(url)
        if (
            verified_project
            and response.status_code == 410
            and response.url == httpx.URL(url)
        ):
            raise ListingSourceError(
                "source_offer_off_market", "官网明确移除该项目。", 410
            )
        response.raise_for_status()
        _, marker, script = response.text.partition("window.__NUXT__=")
        if marker:
            payload, _ = json.JSONDecoder().raw_decode(script.lstrip())
            if payload.get("error") is None and payload.get("serverRendered") is True:
                page = payload["data"][0]
                if isinstance(page, dict):
                    return page
    except (
        httpx.HTTPError,
        AttributeError,
        KeyError,
        IndexError,
        TypeError,
        ValueError,
    ) as error:
        raise ListingSourceError(
            "source_unavailable", "龙湖冠寓官网暂时无法读取，请稍后重试。", 502
        ) from error
    raise ListingSourceError(
        "source_unavailable", "龙湖冠寓官网暂时无法读取，请稍后重试。", 502
    )


def room_photo(room: dict) -> HttpUrl | None:
    for key in ("imgOss", "imgUrl"):
        candidate = room.get(key)
        if not isinstance(candidate, str):
            continue
        try:
            url = HttpUrl(candidate)
        except ValidationError:
            continue
        if (
            url.scheme == "https"
            and url.host == "goyoo-assets.longfor.com"
            and url.port == 443
            and not url.username
            and not url.password
            and re.fullmatch(r"/prod/[\w/-]+\.(?:jpe?g|png|webp)", url.path or "")
        ):
            return url
    return None


def room_listing(
    project: dict,
    room: dict,
    project_id: str,
    queried_at: datetime,
    *,
    city: str = CITY,
) -> Listing | None:
    room_id = str(room.get("layoutId", ""))
    if room.get("isFull") is True or not SOURCE_ID.fullmatch(room_id):
        return None
    if room.get("priceUnit") != "/月":
        return None
    price = MONTHLY_PRICE.fullmatch(
        str(room.get("minPrice", "")).strip().replace(",", "")
    )
    if price is None:
        return None
    low = int(price[1])
    high = int(price[2] or price[1])
    if low > high:
        return None
    room_name = room.get("roomType")
    if not isinstance(room_name, str) or not room_name.strip():
        return None
    reference = f"{project_id}.{room_id}"
    url = guanyu_detail_url(city) + project_id
    area = re.fullmatch(r"([1-9][0-9]{0,3})㎡", str(room.get("area", "")).strip())
    try:
        return Listing(
            id=uuid5(NAMESPACE_URL, f"{url}#{room_id}").hex,
            title=f"{project['itemName']} · {room_name}",
            city=city,
            district=project.get("district"),
            address=project.get("addr"),
            layout=room_name,
            area_sqm=int(area[1]) if area else None,
            monthly_rent_cny=high,
            source_kind="external",
            source_name=PLATFORM,
            source_note="官网房型报价。具体空房、租期和附加费用请向门店核对。",
            snapshot_date=queried_at.date(),
            external_source=ExternalSource(
                provider="guanyu",
                reference=reference,
                url=url,
                queried_at=queried_at,
                rent_from_cny=low,
                rent_to_cny=high,
                photo_url=room_photo(room),
            ),
        )
    except (KeyError, ValidationError):
        return None


def project_rooms(
    client: httpx.Client,
    project_id: str,
    *,
    city: str = CITY,
    verified_project: bool = False,
) -> CachedListings:
    abbr, _ = guanyu_city_info(city)
    detail = source_page(
        client, guanyu_detail_url(city) + project_id, verified_project=verified_project
    )
    params, project, production = (
        detail.get(key) for key in ("params", "data", "dataProduction")
    )
    if (
        not isinstance(params, dict)
        or params.get("cityAbbr") != abbr
        or not isinstance(project, dict)
        or str(project.get("itemId")) != project_id
        or not isinstance(project.get("itemName"), str)
        or not isinstance(production, dict)
        or not isinstance(production.get("layoutList"), list)
    ):
        raise ListingSourceError(
            "source_unavailable", "龙湖冠寓房型详情暂时无法读取。", 502
        )
    queried_at = datetime.now(UTC)
    rooms = [] if project.get("isFull") is True else production["layoutList"]
    return CachedListings(
        fetched_at=queried_at,
        listings=[
            listing
            for room in rooms
            if isinstance(room, dict)
            and (
                listing := room_listing(
                    project, room, project_id, queried_at, city=city
                )
            )
        ],
    )


def _project_district(city: str, project: dict) -> str | None:
    for key in ("district", "districtName", "areaName"):
        if isinstance(label := project.get(key), str) and (
            district := normalize_district(city, label)
        ):
            return district
    for key in (
        "addr",
        "address",
        "projectAddress",
        "itemName",
        "projectName",
        "storeName",
        "name",
    ):
        if isinstance(clue := project.get(key), str) and (
            district := resolve_keyword_district(city, clue)
        ):
            return district
    return None


def _load_projects(
    cache: GuanyuCache,
    context: AdapterContext,
    get_client: Callable[[], httpx.Client],
    refresh: bool,
    *,
    city: str,
    background: bool = False,
) -> tuple[CachedProjects, bool]:
    list_url = guanyu_list_url(city)
    if not refresh and (entry := cache.get_projects()) is not None:
        return entry, True
    with context.lock(list_url):
        if not refresh and (entry := cache.get_projects()) is not None:
            return entry, True
        with context.outbound_fetch("guanyu", refresh=refresh and not background):
            projects = source_page(get_client(), list_url).get("projectList")
            if not isinstance(projects, list):
                raise ListingSourceError(
                    "source_unavailable", "龙湖冠寓门店列表暂时无法读取。", 502
                )
        entry = CachedProjects(fetched_at=datetime.now(UTC), bookable={})
        for item in projects:
            if (
                not isinstance(item, dict)
                or item.get("isFull") is True
                or not SOURCE_ID.fullmatch(project_id := str(item.get("itemId", "")))
            ):
                continue
            low = item.get("minPriceNum")
            entry.bookable[project_id] = low if isinstance(low, int) else None
            if district := _project_district(city, item):
                entry.districts[project_id] = district
        cache.set_projects(entry)
        return entry, False


def _load_rooms(
    cache: GuanyuCache,
    context: AdapterContext,
    get_client: Callable[[], httpx.Client],
    project_id: str,
    refresh: bool,
    *,
    city: str,
    background: bool = False,
) -> tuple[CachedListings, bool]:
    with context.lock(guanyu_detail_url(city) + project_id):
        if not refresh:
            entry = cache.get_rooms([project_id]).get(project_id)
            if entry is not None:
                return entry, True
        with context.outbound_fetch("guanyu", refresh=refresh and not background):
            entry = project_rooms(get_client(), project_id, city=city)
        cache.set_rooms(project_id, entry)
        return entry, False


class GuanyuAdapter(SourceMetadata[Literal["guanyu"]]):
    provider = "guanyu"
    label = PLATFORM
    city_codes = {city: code for city, (code, _) in GUANYU_CITIES.items()}
    pagination = "project_batches"
    keyword_strategy = "client"

    def __init__(self, *, transport: httpx.BaseTransport | None = None) -> None:
        self._transport = transport

    def _client(self) -> httpx.Client:
        return httpx.Client(timeout=10, transport=self._transport)

    def _refresh_projects(
        self, cache: GuanyuCache, context: AdapterContext, *, city: str
    ) -> None:
        with self._client() as client:
            _load_projects(
                cache, context, lambda: client, refresh=True, city=city, background=True
            )

    def _refresh_rooms(
        self, cache: GuanyuCache, context: AdapterContext, project: str, *, city: str
    ) -> None:
        with self._client() as client:
            _load_rooms(
                cache,
                context,
                lambda: client,
                project,
                refresh=True,
                city=city,
                background=True,
            )

    def build_cache_key(
        self, filters: ListingFilters, *, keyword: str | None = None, page: int = 1
    ) -> str:
        abbr, _ = guanyu_city_info(filters.city)
        return projects_cache_key(abbr)

    def fetch_snapshot(
        self,
        filters: ListingFilters,
        *,
        keyword: str | None = None,
        page: int = 1,
        refresh: bool = False,
        context: AdapterContext,
    ) -> ProviderSnapshot:
        city = filters.city
        abbr, _ = guanyu_city_info(city)
        list_url = guanyu_list_url(city)
        detail_url = guanyu_detail_url(city)
        cache = context.get_cache()
        projects_cache = GuanyuCache(cache, abbr)
        records: list[Listing] = []
        cache_times: list[datetime] = []
        updated_times: list[datetime] = []
        failures = 0
        stale = revalidating = False
        priority = context.district_priority

        def record_hit(
            entry: CachedProjects | CachedListings,
            key: str,
            read: Callable[[], CachedProjects | CachedListings | None],
            refresh_entry: Callable[[], None],
        ) -> None:
            nonlocal stale, revalidating
            cache_times.append(entry.fetched_at)
            entry_stale, scheduled = context.cache_hit(
                self.provider, key, entry, read, refresh_entry
            )
            stale = stale or entry_stale
            revalidating = revalidating or scheduled

        def record_rooms(project: str, entry: CachedListings, hit: bool) -> None:
            district = projects.districts.get(project) if priority else None
            records.extend(
                listing.model_copy(update={"district": district})
                if district and platform_listing_district(listing) is None
                else listing
                for listing in entry.listings
            )
            updated_times.append(entry.fetched_at)
            if hit:
                record_hit(
                    entry,
                    detail_url + project,
                    lambda: projects_cache.get_rooms([project]).get(project),
                    lambda: self._refresh_rooms(
                        projects_cache, context, project, city=city
                    ),
                )

        with ExitStack() as resources:
            client: httpx.Client | None = None
            client_lock = Lock()

            def get_client() -> httpx.Client:
                nonlocal client
                with client_lock:
                    if client is None:
                        client = resources.enter_context(self._client())
                    return client

            projects, hit = _load_projects(
                projects_cache, context, get_client, refresh, city=city
            )
            updated_times.append(projects.fetched_at)
            if hit:
                record_hit(
                    projects,
                    list_url,
                    lambda: projects_cache.get_projects(),
                    lambda: self._refresh_projects(projects_cache, context, city=city),
                )
            bookable = projects.bookable
            district_ranks = (
                {
                    district: index
                    for index, district in enumerate(
                        (priority.target_district, *priority.adjacent_districts)
                    )
                }
                if priority
                else {}
            )

            def store_rank(project: str) -> tuple[int, int]:
                district = projects.districts.get(project, "")
                low = bookable[project]
                return (
                    district_ranks.get(district, len(district_ranks)),
                    low if low is not None else filters.max_monthly_rent_cny,
                )

            eligible = sorted(
                (
                    project
                    for project, low in bookable.items()
                    if low is None or low <= filters.max_monthly_rent_cny
                ),
                key=store_rank,
            )
            start = max(0, page - 1) * PROJECT_LIMIT
            selected = eligible[start : start + PROJECT_LIMIT]
            cached_rooms = {} if refresh else projects_cache.get_rooms(selected)
            for project, entry in cached_rooms.items():
                record_rooms(project, entry, hit=True)
            missing = [project for project in selected if project not in cached_rooms]
            if missing:
                with ThreadPoolExecutor(max_workers=4) as pool:
                    tasks = [
                        pool.submit(
                            _load_rooms,
                            projects_cache,
                            context,
                            get_client,
                            project,
                            refresh,
                            city=city,
                        )
                        for project in missing
                    ]
                    for project, task in zip(missing, tasks, strict=True):
                        try:
                            entry, hit = task.result()
                            record_rooms(project, entry, hit)
                        except ListingSourceError:
                            failures += 1
        if selected and failures == len(selected):
            if not refresh and (failure := context.cooldown("guanyu")):
                raise failure
            raise ListingSourceError(
                "source_unavailable", "龙湖冠寓房型详情暂时无法读取。", 502
            )
        cache_status = "live"
        if cache_times:
            cache_status = (
                "hit" if len(cache_times) == len(selected) + 1 else "partial_hit"
            )
        has_more = len(eligible) > start + PROJECT_LIMIT
        notices = []
        if has_more:
            notices.append(f"本次最多查询 {PROJECT_LIMIT} 家门店。")
        if failures:
            notices.append(f"{failures} 家门店暂时无法查询。")
        over_budget = bool(bookable and not eligible)
        if keyword:
            needle = keyword.casefold()
            if priority and keyword == priority.target_district:
                records = [
                    listing
                    for listing in records
                    if platform_listing_district(listing) == priority.target_district
                    or keyword_matches(listing, needle)
                ]
            else:
                records = [
                    listing for listing in records if keyword_matches(listing, needle)
                ]
            over_budget = False
            if not records and has_more and page < MAX_SEARCH_PAGE:
                notices.append("当前批次门店无关键词匹配，可继续加载下一页。")
        return ProviderSnapshot(
            records=records,
            partial=failures > 0 or has_more,
            has_more=has_more,
            cache_status=cache_status,
            cached_at=min(cache_times, default=None),
            over_budget=over_budget,
            message="".join(notices) or None,
            stale=stale,
            revalidating=revalidating,
            updated_at=min(updated_times),
        )

    def resolve_offer(
        self, selection: OfferSelection, *, context: AdapterContext
    ) -> Listing:
        validate_reference(selection.reference)
        project_id, _ = selection.reference.split(".")
        with context.lock(guanyu_detail_url(selection.city) + project_id):
            with (
                self._client() as client,
                context.outbound_fetch(self.provider, refresh=selection.refresh),
            ):
                rooms = project_rooms(client, project_id, city=selection.city)
            return self._checked_offer(selection, project_id, rooms, context)

    def lookup_identity(
        self, listing: Listing, *, context: AdapterContext
    ) -> Listing | None:
        source = listing.external_source
        assert source is not None
        validate_reference(source.reference)
        project_id, _ = source.reference.split(".")
        if str(source.url) != guanyu_detail_url(listing.city) + project_id:
            raise ListingSourceError("source_unavailable", "来源项目链接不匹配。", 502)
        with (
            context.lock(guanyu_detail_url(listing.city) + project_id),
            self._client() as client,
            context.outbound_fetch(self.provider, refresh=True),
        ):
            rooms = project_rooms(
                client, project_id, city=listing.city, verified_project=True
            )
        matches = [
            item
            for item in rooms.listings
            if item.external_source
            and item.external_source.reference == source.reference
            and str(item.external_source.url) == str(source.url)
        ]
        if len(matches) > 1:
            raise ListingSourceError("source_unavailable", "来源身份存在歧义。", 502)
        return matches[0] if matches else None

    def _checked_offer(
        self,
        selection: OfferSelection,
        project_id: str,
        rooms: CachedListings,
        context: AdapterContext,
    ) -> Listing:
        for listing in rooms.listings:
            if (
                listing.external_source
                and listing.external_source.reference == selection.reference
            ):
                result = filter_listings([listing], selection)
                if result.matches or result.pending_confirmation:
                    abbr, _ = guanyu_city_info(selection.city)
                    GuanyuCache(context.get_cache(), abbr).set_rooms(project_id, rooms)
                    return listing
                raise ListingSourceError(
                    "source_offer_changed", "官网报价或租期已变化，请重新查询。", 409
                )
        raise ListingSourceError(
            "source_offer_missing", "官网已找不到该房型，请重新查询。", 404
        )
