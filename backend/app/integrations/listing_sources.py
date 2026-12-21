import asyncio
import logging
from _thread import LockType
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from datetime import datetime
from functools import lru_cache, partial
from pathlib import Path
from threading import Lock, Thread
from typing import Annotated, Literal, cast
from weakref import WeakValueDictionary

from pydantic import (
    BaseModel,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.integrations import browser_sources, source_throttle
from app.integrations.cache import (
    CachedListings,
    ExternalListingCache,
    get_external_cache,
)
from app.integrations.listing_source_errors import (
    BrowserAuthInProgress,
    ListingSourceError,
)
from app.integrations.maps import (
    MAX_TRANSIT_ITEMS,
    get_map_provider,
    resolve_destination_district,
    resolve_map_sync,
)
from app.integrations.platform_connection import (
    BrowserProvider,
    PlatformConnectionManager,
    connection_manager,
    setup_command,
)
from app.integrations.sources import DEFAULT_ADAPTERS
from app.integrations.sources.base import (
    MAX_SEARCH_PAGE,
    AdapterContext,
    BrowserConnection,
    BrowserFetch,
    CacheEntry,
    CacheStatus,
    DistrictPriority,
    ListingSourceAdapter,
    OfferSelection,
    ProviderSnapshot,
)
from app.integrations.sources.guanyu import validate_reference
from app.rental.commute import MapProvider, MapResolveResult, Place
from app.rental.districts import (
    list_city_districts,
    normalize_district,
    ordered_adjacent_districts,
    resolve_keyword_district,
)
from app.rental.external_search import (
    apply_map_measurements,
    district_listing_order,
    map_listing_batch,
    platform_listing_district,
    tag_platform_listing,
)
from app.rental.listings import (
    Address,
    ExternalProvider,
    Listing,
    ListingFilters,
    ListingMatchTier,
    ListingSearchResult,
    ShortText,
    filter_listings,
)
from app.rental.workspaces import DEFAULT_WORKSPACE, WORKSPACE_ID_PATTERN

logger = logging.getLogger(__name__)

PROVIDERS = tuple(DEFAULT_ADAPTERS)
LABELS = {provider: adapter.label for provider, adapter in DEFAULT_ADAPTERS.items()}
SourceState = Literal[
    "ok", "auth_required", "verification_required", "unsupported_city", "unavailable"
]
FAILURE_STATES: dict[str, SourceState] = {
    "source_auth_required": "auth_required",
    "source_verification_required": "verification_required",
    "source_city_unsupported": "unsupported_city",
    "source_unavailable": "unavailable",
    "source_disabled": "unavailable",
}
DEFAULT_TARGET_COUNT = 12
DIRECT_KEYWORD_THRESHOLD = 3
BLOCKED_SOURCE_STATES = {"auth_required", "verification_required", "unsupported_city"}
DistrictSearchMode = Literal[
    "standard",
    "district_priority",
    "keyword_direct",
    "district_confirmation_required",
    "citywide_override",
    "cross_district_keyword",
]


class DistrictSearch(BaseModel):
    mode: DistrictSearchMode = "standard"
    destination_address: Address | None = None
    company_district: str | None = None
    adjacent_districts: list[str] = Field(default_factory=list)
    used_city_fallback: bool = False
    sort_basis: Literal["distance_commute", "district_then_rent", "rent"] = "rent"
    available_districts: list[str] = Field(default_factory=list)
    effective_districts: list[str] = Field(default_factory=list)


class ListingSourceSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RENT_LISTING_SOURCE_", env_file=".env", extra="ignore"
    )
    provider: str = "disabled"
    cookie_dir: str = "../.local/cookies"
    profile_dir: str | None = None
    headless: bool = True
    min_interval_seconds: float = Field(default=1.5, ge=0, allow_inf_nan=False)
    cooldown_seconds: float = Field(default=45.0, ge=0, allow_inf_nan=False)

    @field_validator("provider")
    @classmethod
    def validate_provider(cls, value: str) -> str:
        tokens = [token.strip().lower() for token in value.split(",")]
        if tokens not in (["all"], ["disabled"]) and any(
            token not in PROVIDERS for token in tokens
        ):
            raise ValueError("租房来源配置包含不支持的来源")
        return ",".join(tokens)

    def enabled_providers(self) -> list[ExternalProvider]:
        if self.provider == "all":
            return list(PROVIDERS)
        return [
            provider
            for provider in dict.fromkeys(self.provider.split(","))
            if provider in PROVIDERS
        ]


@lru_cache
def settings() -> ListingSourceSettings:
    return ListingSourceSettings()


class SourceStatus(BaseModel):
    provider: ExternalProvider
    label: str
    status: SourceState
    count: int = 0
    cache_status: CacheStatus | Literal["none"] = "none"
    message: str | None = None
    setup_command: str | None = None
    stale: bool = False
    revalidating: bool = False
    updated_at: datetime | None = None


class SourceMetadata(BaseModel):
    provider: ExternalProvider
    label: str
    enabled: bool
    supports_city: bool
    requires_cookie: bool
    cookie_ready: bool
    setup_command: str | None = None


class ExternalSources(BaseModel):
    enabled_providers: list[ExternalProvider]
    supported_cities: list[str]
    sources: list[SourceMetadata]


class ExternalSearchResult(ListingSearchResult):
    partial: bool = False
    cache_status: CacheStatus = "live"
    cached_at: datetime | None = None
    source_statuses: list[SourceStatus] = Field(default_factory=list)
    revalidating: bool = False
    district_search: DistrictSearch | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # The Agent can reuse the measurements without adding map data to HTTP or SSE.
    map_context: MapResolveResult | None = Field(default=None, exclude=True)


class ExternalSourceResult(BaseModel):
    provider: ExternalProvider
    status: SourceStatus
    matches: list[Listing] = Field(default_factory=list)
    pending_confirmation: list[Listing] = Field(default_factory=list)
    partial: bool = False
    district_search: DistrictSearch | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class ExternalSearchQuery(ListingFilters):
    refresh: bool = False
    providers: list[ExternalProvider] | None = None
    keyword: ShortText | None = None
    page: int = Field(default=1, ge=1, le=MAX_SEARCH_PAGE)
    destination_address: Address | None = None
    target_district: ShortText | None = None
    skip_district_priority: bool = False
    target_count: int | None = Field(default=None, ge=1, le=50)
    effective_districts: list[ShortText] | None = Field(default=None, max_length=24)

    def listing_filters(self) -> ListingFilters:
        return ListingFilters.model_validate(
            self.model_dump(include=set(ListingFilters.model_fields))
        )

    @field_validator("providers", mode="before")
    @classmethod
    def split_providers(cls, value: object) -> object:
        if isinstance(value, str):
            value = [value]
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            return [token.strip() for item in value for token in item.split(",")]
        return value


class ExternalSave(OfferSelection):
    workspace_id: Annotated[str, StringConstraints(pattern=WORKSPACE_ID_PATTERN)] = (
        DEFAULT_WORKSPACE
    )
    matched_keyword: ShortText | None = None

    @model_validator(mode="after")
    def validate_guanyu_reference(self):
        if self.provider == "guanyu":
            validate_reference(self.reference)
        return self


@dataclass
class ProviderResult:
    event: ExternalSourceResult
    snapshot: ProviderSnapshot | ListingSourceError


class ExternalSearchStarted(BaseModel):
    city: str
    providers: list[ExternalProvider]
    keyword: str | None
    page: int | None = None


def _start_revalidation(task: Callable[[], None]) -> None:
    Thread(target=task, name="listing-revalidation", daemon=True).start()


def _listing_order(listing: Listing) -> tuple[int, str]:
    return listing.monthly_rent_cny, listing.id


def _offer_key(listing: Listing) -> str:
    return listing.external_source.reference if listing.external_source else listing.id


def _combined_cache_status(snapshots: Sequence[ProviderSnapshot]) -> CacheStatus:
    if not any(snapshot.cached_at is not None for snapshot in snapshots):
        return "live"
    return (
        "hit"
        if all(snapshot.cache_status == "hit" for snapshot in snapshots)
        else "partial_hit"
    )


def _source_failure(failures: Sequence[ListingSourceError]) -> ListingSourceError:
    priority = (
        "source_verification_required",
        "source_auth_required",
        "source_unavailable",
        "source_city_unsupported",
        "source_disabled",
    )
    return min(
        failures,
        key=lambda error: (
            priority.index(error.code) if error.code in priority else len(priority)
        ),
    )


class ListingSourceOrchestrator:
    """Coordinate searches and offer resolution across listing sources."""

    def __init__(
        self,
        *,
        adapters: Mapping[ExternalProvider, ListingSourceAdapter] = DEFAULT_ADAPTERS,
        connections: PlatformConnectionManager = connection_manager,
        cache: ExternalListingCache | None = None,
        throttle: source_throttle.SourceThrottle = source_throttle.default_throttle,
        settings_provider: Callable[[], ListingSourceSettings] = settings,
        submit_revalidation: Callable[[Callable[[], None]], None] = _start_revalidation,
        browser_fetch: BrowserFetch | None = None,
        map_provider: MapProvider | None = None,
    ) -> None:
        self._adapters = dict(adapters)
        self._connections = connections
        self._get_cache = get_external_cache if cache is None else lambda: cache
        self._throttle = throttle
        self._settings = settings_provider
        self._submit_revalidation = submit_revalidation
        self._browser_fetch = browser_fetch
        self._map_provider = map_provider
        self._source_locks: WeakValueDictionary[str, LockType] = WeakValueDictionary()
        self._source_locks_guard = Lock()
        self._browser_flights: dict[str, Future[CachedListings]] = {}
        self._revalidation_flights: set[str] = set()
        self._revalidation_guard = Lock()

    def _enabled_providers(
        self, config: ListingSourceSettings
    ) -> list[ExternalProvider]:
        return [
            provider
            for provider in config.enabled_providers()
            if provider in self._adapters
        ]

    def require_source(self, city: str, provider: ExternalProvider = "guanyu") -> None:
        if (
            provider not in self._adapters
            or provider not in self._settings().enabled_providers()
        ):
            raise ListingSourceError("source_disabled", "真实来源尚未启用。", 503)
        adapter = self._adapters[provider]
        if city not in adapter.supported_cities:
            unsupported_city = city if provider == "guanyu" else "该城市"
            raise ListingSourceError(
                "source_city_unsupported",
                f"{adapter.label}暂不支持{unsupported_city}。",
                422,
            )

    def external_sources(self, city: str | None = None) -> ExternalSources:
        config = self._settings()
        enabled = self._enabled_providers(config)
        city = city.strip() if city else None
        sources = []
        for provider, adapter in self._adapters.items():
            code = adapter.city_codes.get(city) if city else None
            command = None
            cookie_ready = not adapter.auth_supported
            if city and code and adapter.auth_supported:
                # Only the browser source adapters support authorization.
                browser_provider = cast(BrowserProvider, provider)
                command = setup_command(browser_provider, city)
                with suppress(ListingSourceError):
                    cookie_ready = bool(
                        self._connections.load_cookies(
                            browser_provider,
                            city,
                            self._connections.resolve_cookie_file(
                                config.cookie_dir, browser_provider, code
                            ),
                        )
                    )
            sources.append(
                SourceMetadata(
                    provider=provider,
                    label=adapter.label,
                    enabled=provider in enabled,
                    supports_city=city is None or city in adapter.supported_cities,
                    requires_cookie=adapter.requires_cookie,
                    cookie_ready=cookie_ready,
                    setup_command=command,
                )
            )
        return ExternalSources(
            enabled_providers=enabled,
            supported_cities=list(
                dict.fromkeys(
                    city
                    for adapter in self._adapters.values()
                    for city in adapter.city_codes
                )
            ),
            sources=sources,
        )

    def _source_lock(self, key: str) -> LockType:
        with self._source_locks_guard:
            return self._source_locks.setdefault(key, Lock())

    @contextmanager
    def _outbound_fetch(
        self,
        provider: ExternalProvider,
        *,
        refresh: bool,
        pace_at_entry: bool = True,
    ) -> Generator[Callable[[], None]]:
        config = self._settings()

        def check() -> None:
            if not refresh and (failure := self._provider_cooldown(provider)):
                raise failure

        def start() -> None:
            check()
            self._throttle.pace(provider, config.min_interval_seconds)
            check()

        if pace_at_entry:
            start()
        else:
            check()
        try:
            yield start
        except (BrowserAuthInProgress, source_throttle.SourceCooldownError):
            raise
        except ListingSourceError as error:
            self._throttle.record_failure(provider, error, config.cooldown_seconds)
            raise
        else:
            self._throttle.clear_cooldown(provider)

    def _revalidate(
        self,
        key: str,
        read: Callable[[], CacheEntry | None],
        refresh: Callable[[], object],
    ) -> bool:
        with self._revalidation_guard:
            if key in self._revalidation_flights:
                return True
            self._revalidation_flights.add(key)

        def run() -> None:
            try:
                current = read()
                if current is None or self._get_cache().is_stale(current.fetched_at):
                    refresh()
            except Exception as error:
                logger.warning(
                    "Listing cache revalidation failed: %s", type(error).__name__
                )
            finally:
                with self._revalidation_guard:
                    self._revalidation_flights.discard(key)

        try:
            self._submit_revalidation(run)
        except Exception as error:
            with self._revalidation_guard:
                self._revalidation_flights.discard(key)
            logger.warning(
                "Could not start listing revalidation: %s", type(error).__name__
            )
            return False
        return True

    def _cache_hit(
        self,
        provider: ExternalProvider,
        key: str,
        entry: CacheEntry,
        read: Callable[[], CacheEntry | None],
        refresh: Callable[[], object],
    ) -> tuple[bool, bool]:
        stale = self._get_cache().is_stale(entry.fetched_at)
        scheduled = (
            stale
            and self._provider_cooldown(provider) is None
            and self._revalidate(key, read, refresh)
        )
        return stale, scheduled

    def _provider_cooldown(
        self, provider: ExternalProvider
    ) -> ListingSourceError | None:
        failure = self._throttle.check_cooldown(provider)
        if failure is None or not self._adapters[provider].auth_supported:
            return failure
        # The setup CLI runs in a separate process and signals success via its cookie export.
        root = Path(self._settings().cookie_dir).expanduser()
        for path in root.glob(f"{provider}_*.json"):
            with suppress(OSError):
                self._throttle.clear_cooldown(
                    provider, credentials_updated_ns=path.stat().st_mtime_ns
                )
        return self._throttle.check_cooldown(provider)

    def _browser_load(
        self,
        provider: ExternalProvider,
        url: str,
        read: Callable[[], CachedListings | None],
        load: Callable[[], CachedListings],
        *,
        manual_retry: bool,
    ) -> tuple[CachedListings, bool]:
        lock = self._source_lock(url)
        with lock:
            if (entry := read()) is not None:
                return entry, True
            if not manual_retry and (failure := self._provider_cooldown(provider)):
                raise failure
            running = self._browser_flights.get(url)
            if running is None:
                flight = self._browser_flights[url] = Future()
        if running is not None:
            try:
                return running.result(), False
            except source_throttle.SourceCooldownError:
                if not manual_retry:
                    raise
                # The joined flight was blocked before fetching. An explicit refresh can proceed.
                return self._browser_load(provider, url, read, load, manual_retry=True)

        try:
            entry = load()
        except BaseException as error:
            with lock:
                del self._browser_flights[url]
                flight.set_exception(error)
            raise
        else:
            with lock:
                del self._browser_flights[url]
                flight.set_result(entry)
            return entry, False

    def _adapter_context(
        self, district_priority: DistrictPriority | None = None
    ) -> AdapterContext:
        config = self._settings()
        return AdapterContext(
            get_cache=self._get_cache,
            lock=self._source_lock,
            outbound_fetch=self._outbound_fetch,
            cache_hit=self._cache_hit,
            cooldown=self._provider_cooldown,
            browser_load=self._browser_load,
            district_priority=district_priority,
            connections=BrowserConnection(
                cookie_dir=config.cookie_dir,
                profile_dir=config.profile_dir,
                require_available=self._connections.require_fetch_browser,
                fetch_page=self._browser_fetch
                or partial(
                    browser_sources.fetch_browser_page,
                    connections=self._connections,
                    headless=config.headless,
                ),
            ),
        )

    def _search_provider(
        self,
        provider: ExternalProvider,
        filters: ListingFilters,
        refresh: bool,
        keyword: str | None,
        *,
        page: int = 1,
        district_priority: DistrictPriority | None = None,
    ) -> ProviderSnapshot | ListingSourceError:
        try:
            self.require_source(filters.city, provider)
            return self._adapters[provider].fetch_snapshot(
                filters,
                refresh=refresh,
                keyword=keyword,
                page=page,
                context=self._adapter_context(district_priority),
            )
        except ListingSourceError as error:
            return error

    def requested_providers(
        self,
        providers: Sequence[ExternalProvider] | None,
    ) -> list[ExternalProvider]:
        requested = list(
            dict.fromkeys(providers or self._enabled_providers(self._settings()))
        )
        if not requested:
            raise ListingSourceError("source_disabled", "真实来源尚未启用。", 503)
        return requested

    def _provider_result(
        self,
        provider: ExternalProvider,
        snapshot: ProviderSnapshot | ListingSourceError,
        filters: ListingFilters,
    ) -> ProviderResult:
        adapter = self._adapters.get(provider)
        label = adapter.label if adapter is not None else LABELS[provider]
        if isinstance(snapshot, ListingSourceError):
            event = ExternalSourceResult(
                provider=provider,
                status=SourceStatus(
                    provider=provider,
                    label=label,
                    status=FAILURE_STATES.get(snapshot.code, "unavailable"),
                    message=str(snapshot),
                    setup_command=snapshot.setup_command,
                ),
                partial=True,
            )
        else:
            filtered = filter_listings(
                sorted(snapshot.records, key=_listing_order), filters
            )
            event = ExternalSourceResult(
                provider=provider,
                status=SourceStatus(
                    provider=provider,
                    label=label,
                    status="ok",
                    count=len(filtered.matches) + len(filtered.pending_confirmation),
                    cache_status=snapshot.cache_status,
                    message=snapshot.message,
                    stale=snapshot.stale,
                    revalidating=snapshot.revalidating,
                    updated_at=snapshot.updated_at,
                ),
                matches=filtered.matches,
                pending_confirmation=filtered.pending_confirmation,
                partial=snapshot.partial,
            )
        return ProviderResult(event, snapshot)

    def iter_provider_results(
        self,
        requested: Sequence[ExternalProvider],
        filters: ListingFilters,
        *,
        refresh: bool,
        keyword: str | None,
        page: int = 1,
        district_priority: DistrictPriority | None = None,
    ) -> Iterator[ProviderResult]:
        def run_provider(
            provider: ExternalProvider,
        ) -> ProviderSnapshot | ListingSourceError:
            return self._search_provider(
                provider,
                filters,
                refresh,
                keyword,
                page=page,
                district_priority=district_priority,
            )

        if len(requested) == 1:
            provider = requested[0]
            yield self._provider_result(provider, run_provider(provider), filters)
            return
        with ThreadPoolExecutor(max_workers=len(requested)) as pool:
            tasks = {
                pool.submit(run_provider, provider): provider for provider in requested
            }
            for task in as_completed(tasks):
                yield self._provider_result(tasks[task], task.result(), filters)

    def merge_provider_results(
        self, results: Sequence[ProviderResult], filters: ListingFilters
    ) -> ExternalSearchResult:
        failures: list[ListingSourceError] = []
        successes: list[ProviderSnapshot] = []
        records: list[Listing] = []
        for result in results:
            snapshot = result.snapshot
            if isinstance(snapshot, ListingSourceError):
                failures.append(snapshot)
            else:
                successes.append(snapshot)
                records.extend(snapshot.records)
        if not successes:
            raise _source_failure(failures)

        records.sort(key=_listing_order)
        result = filter_listings(records, filters)
        if result.empty_reason == "no_city_matches" and any(
            item.over_budget for item in successes
        ):
            result.empty_reason = "over_budget"
        cache_times = [
            item.cached_at for item in successes if item.cached_at is not None
        ]
        return ExternalSearchResult(
            matches=result.matches,
            pending_confirmation=result.pending_confirmation,
            empty_reason=result.empty_reason,
            partial=bool(failures) or any(item.partial for item in successes),
            cache_status=_combined_cache_status(successes),
            cached_at=min(cache_times, default=None),
            source_statuses=[item.event.status for item in results],
            revalidating=any(item.revalidating for item in successes),
        )

    def search_external(
        self,
        filters: ListingFilters,
        *,
        refresh: bool = False,
        providers: Sequence[ExternalProvider] | None = None,
        keyword: str | None = None,
        page: int = 1,
    ) -> ExternalSearchResult:
        return self.search(
            ExternalSearchQuery(
                **filters.model_dump(include=set(ListingFilters.model_fields)),
                refresh=refresh,
                providers=list(providers) if providers is not None else None,
                keyword=keyword,
                page=page,
            )
        )

    def search(self, query: ExternalSearchQuery) -> ExternalSearchResult:
        for event in self.iter_search(query):
            if isinstance(event, ExternalSearchResult):
                return event
        raise RuntimeError("External search did not return a result")

    def iter_search(
        self, query: ExternalSearchQuery
    ) -> Iterator[ExternalSearchStarted | ExternalSourceResult | ExternalSearchResult]:
        district_search, priority = self._district_scope(query)
        if district_search and district_search.mode == "district_confirmation_required":
            yield self._started(query, [])
            yield ExternalSearchResult(
                matches=[],
                pending_confirmation=[],
                empty_reason=None,
                district_search=district_search,
            )
            return

        requested = self.requested_providers(query.providers)
        yield self._started(query, requested)
        filters = query.listing_filters()
        if district_search is not None and priority is not None:
            yield from self._iter_district_search(
                query, filters, requested, district_search, priority
            )
            return
        results = {}
        for result in self.iter_provider_results(
            requested,
            filters,
            refresh=query.refresh,
            keyword=query.keyword,
            page=query.page,
        ):
            if (
                district_search is not None
                and query.keyword is not None
                and isinstance(result.snapshot, ProviderSnapshot)
            ):
                district = resolve_keyword_district(query.city, query.keyword)
                tagged = [
                    tag_platform_listing(
                        listing, "keyword_direct", query.keyword, district
                    )
                    for listing in result.snapshot.records
                ]
                result = self._provider_result(
                    result.event.provider,
                    replace(result.snapshot, records=tagged),
                    filters,
                )
            result.event.district_search = district_search
            results[result.event.provider] = result
            yield result.event
        merged = self.merge_provider_results(
            [results[provider] for provider in requested], filters
        )
        merged.district_search = district_search
        # Keep streaming provider results as they arrive. The completed result
        # carries measurements sampled once from the merged rent order.
        if query.destination_address:
            offers = sorted(
                merged.matches + merged.pending_confirmation, key=_listing_order
            )
            measured, merged.map_context = self._measure_offers(
                offers, query.city, query.destination_address
            )
            for records in (merged.matches, merged.pending_confirmation):
                records[:] = [measured.get(item.id, item) for item in records]
        yield merged

    def _measure_offers(
        self, offers: Sequence[Listing], city: str, address: str
    ) -> tuple[dict[str, Listing], MapResolveResult | None]:
        batch = map_listing_batch(offers, MAX_TRANSIT_ITEMS)
        if not batch:
            return {}, None
        destination = Place(city=city, address=address)
        resolved = resolve_map_sync(batch, destination, self._map_provider)
        return apply_map_measurements(offers, resolved), resolved

    @staticmethod
    def _started(
        query: ExternalSearchQuery, providers: list[ExternalProvider]
    ) -> ExternalSearchStarted:
        fields = {"page": query.page} if query.page > 1 else {}
        return ExternalSearchStarted(
            city=query.city, providers=providers, keyword=query.keyword, **fields
        )

    def _district_scope(
        self, query: ExternalSearchQuery
    ) -> tuple[DistrictSearch | None, DistrictPriority | None]:
        destination = query.destination_address
        if query.skip_district_priority:
            return DistrictSearch(
                mode="citywide_override", destination_address=destination
            ), None
        if query.target_district:
            district = normalize_district(query.city, query.target_district)
            if district is None:
                raise ListingSourceError(
                    "invalid_request", "请选择该城市的行政区。", 422
                )
            neighbors = ordered_adjacent_districts(query.city, district)
        elif destination:
            resolved = asyncio.run(
                resolve_destination_district(
                    query.city,
                    destination,
                    provider=self._map_provider or get_map_provider(),
                )
            )
            district = resolved.district
            neighbors = resolved.adjacent_districts
        else:
            return None, None
        metadata = DistrictSearch(
            destination_address=destination,
            company_district=district,
        )
        if district is None:
            if query.keyword is None:
                metadata.mode = "district_confirmation_required"
                metadata.available_districts = list(list_city_districts(query.city))
            else:
                metadata.mode = "keyword_direct"
            return metadata, None
        if (
            query.keyword
            and query.keyword not in (destination or "")
            and (
                keyword_district := resolve_keyword_district(query.city, query.keyword)
            )
            and keyword_district != district
        ):
            metadata.mode = "cross_district_keyword"
            return metadata, None
        metadata.mode = "district_priority"
        return metadata, DistrictPriority(district, tuple(neighbors))

    def _district_page_scope(
        self,
        query: ExternalSearchQuery,
        filters: ListingFilters,
        requested: list[ExternalProvider],
        metadata: DistrictSearch,
        priority: DistrictPriority,
    ) -> list[str]:
        if query.effective_districts is not None:
            selected = [
                normalize_district(query.city, label)
                for label in query.effective_districts
            ]
            if (
                selected
                and selected[0] == priority.target_district
                and all(
                    district in priority.adjacent_districts for district in selected[1:]
                )
            ):
                return list(
                    dict.fromkeys(district for district in selected if district)
                )
            if not selected and query.keyword:
                return []
            raise ListingSourceError(
                "invalid_request", "翻页行政区超出本次找房范围。", 422
            )

        # Rebuild the first-page scope from source caches when a caller has no scope to send.
        original = query.model_copy(update={"page": 1, "refresh": False})
        for event in self._iter_district_search(
            original,
            filters,
            requested,
            metadata.model_copy(deep=True),
            priority,
            measure=False,
        ):
            if (
                isinstance(event, ExternalSearchResult)
                and event.district_search is not None
            ):
                return event.district_search.effective_districts
        raise RuntimeError("External search did not return a district scope")

    def _iter_district_search(
        self,
        query: ExternalSearchQuery,
        filters: ListingFilters,
        requested: list[ExternalProvider],
        metadata: DistrictSearch,
        priority: DistrictPriority,
        *,
        measure: bool = True,
    ) -> Iterator[ExternalSourceResult | ExternalSearchResult]:
        page_scope = (
            self._district_page_scope(query, filters, requested, metadata, priority)
            if query.page > 1
            else None
        )
        by_provider: dict[ExternalProvider, list[ProviderResult]] = {
            provider: [] for provider in requested
        }
        selected: dict[ExternalProvider, dict[str, Listing]] = {
            provider: {} for provider in requested
        }
        active = list(requested)
        attempted: set[str | None] = set()

        def run_stage(
            keyword: str | None, tier: ListingMatchTier, district: str | None = None
        ) -> int:
            if keyword in attempted or not active:
                return sum(map(len, selected.values()))
            attempted.add(keyword)
            stage_priority = priority
            if district is not None and district != priority.target_district:
                stage_priority = DistrictPriority(
                    district,
                    tuple(
                        name
                        for name in (
                            priority.target_district,
                            *priority.adjacent_districts,
                        )
                        if name != district
                    ),
                )
            query_district = district or (
                resolve_keyword_district(query.city, keyword) if keyword else None
            )
            for result in self.iter_provider_results(
                tuple(active),
                filters,
                refresh=query.refresh,
                keyword=keyword,
                page=query.page,
                district_priority=stage_priority if keyword is not None else None,
            ):
                provider = result.event.provider
                if isinstance(result.snapshot, ProviderSnapshot):
                    records = [
                        record
                        for record in result.snapshot.records
                        if district is None
                        or platform_listing_district(record) in (None, district)
                    ]
                    result = replace(
                        result, snapshot=replace(result.snapshot, records=records)
                    )
                    valid = filter_listings(records, filters)
                    for record in (*valid.matches, *valid.pending_confirmation):
                        key = _offer_key(record)
                        if key not in selected[provider]:
                            selected[provider][key] = tag_platform_listing(
                                record,
                                tier,
                                keyword,
                                query_district,
                            )
                elif (
                    result.event.status.status in BLOCKED_SOURCE_STATES
                    or result.snapshot.code == "source_disabled"
                ):
                    active.remove(provider)
                by_provider[provider].append(result)
            return sum(map(len, selected.values()))

        count = run_stage(query.keyword, "keyword_direct") if query.keyword else 0
        if page_scope == [] or (
            page_scope is None and count >= DIRECT_KEYWORD_THRESHOLD
        ):
            metadata.mode = "keyword_direct"
        else:
            metadata.sort_basis = "district_then_rent"
            target = query.target_count or DEFAULT_TARGET_COUNT
            districts = (
                page_scope
                if page_scope is not None
                else (priority.target_district, *priority.adjacent_districts)
            )
            for index, district in enumerate(districts):
                if not active or (page_scope is None and index > 0 and count >= target):
                    break
                metadata.effective_districts.append(district)
                if index > 0:
                    metadata.adjacent_districts.append(district)
                count = run_stage(
                    district,
                    "adjacent_district" if index > 0 else "company_district",
                    district,
                )
            if page_scope is None and active and count < target:
                metadata.used_city_fallback = True
                run_stage(None, "city_fallback")

        offers = [
            listing for provider in requested for listing in selected[provider].values()
        ]
        sort_key, _ = district_listing_order(offers, metadata.effective_districts)
        resolved = None
        if measure and query.destination_address:
            measured, resolved = self._measure_offers(
                sorted(offers, key=sort_key), query.city, query.destination_address
            )
            if measured:
                for records in selected.values():
                    for key, listing in records.items():
                        records[key] = measured.get(listing.id, listing)
                sort_key, used_measurements = district_listing_order(
                    [measured.get(item.id, item) for item in offers],
                    metadata.effective_districts,
                )
                if used_measurements:
                    metadata.sort_basis = "distance_commute"

        results = []
        for provider, provider_results in by_provider.items():
            result = self._combine_district_results(
                provider, provider_results, selected[provider], filters
            )
            result.event.matches.sort(key=sort_key)
            result.event.pending_confirmation.sort(key=sort_key)
            result.event.district_search = metadata
            results.append(result)
            yield result.event
        merged = self.merge_provider_results(results, filters)
        merged.matches.sort(key=sort_key)
        merged.pending_confirmation.sort(key=sort_key)
        merged.district_search = metadata
        merged.map_context = resolved
        yield merged

    def _combine_district_results(
        self,
        provider: ExternalProvider,
        results: Sequence[ProviderResult],
        selected: dict[str, Listing],
        filters: ListingFilters,
    ) -> ProviderResult:
        snapshots = [
            result.snapshot
            for result in results
            if isinstance(result.snapshot, ProviderSnapshot)
        ]
        failures = [
            result.snapshot
            for result in results
            if isinstance(result.snapshot, ListingSourceError)
        ]
        if not snapshots:
            return self._provider_result(provider, _source_failure(failures), filters)
        records = dict(selected)
        for snapshot in snapshots:
            for record in snapshot.records:
                records.setdefault(_offer_key(record), record)
        combined = ProviderSnapshot(
            records=list(records.values()),
            partial=bool(failures) or any(snapshot.partial for snapshot in snapshots),
            cache_status=_combined_cache_status(snapshots),
            cached_at=min(
                (item.cached_at for item in snapshots if item.cached_at is not None),
                default=None,
            ),
            over_budget=any(snapshot.over_budget for snapshot in snapshots),
            message="".join(
                dict.fromkeys(
                    snapshot.message for snapshot in snapshots if snapshot.message
                )
            )
            or None,
            stale=any(snapshot.stale for snapshot in snapshots),
            revalidating=any(snapshot.revalidating for snapshot in snapshots),
            updated_at=min(
                (item.updated_at for item in snapshots if item.updated_at is not None),
                default=None,
            ),
        )
        return self._provider_result(provider, combined, filters)

    def resolve_external(self, selection: ExternalSave) -> Listing:
        self.require_source(selection.city, selection.provider)
        has_matched_keyword = "matched_keyword" in selection.model_fields_set
        if has_matched_keyword:
            selection = selection.model_copy(
                update={"keyword": selection.matched_keyword}
            )
        listing = self._adapters[selection.provider].resolve_offer(
            selection, context=self._adapter_context()
        )
        if has_matched_keyword and listing.external_source is not None:
            source = listing.external_source.model_copy(
                update={"matched_keyword": selection.matched_keyword}
            )
            return listing.model_copy(update={"external_source": source})
        return listing

    def lookup_candidate(self, listing: Listing) -> Listing | None:
        source = listing.external_source
        assert source is not None
        self.require_source(listing.city, source.provider)
        return self._adapters[source.provider].lookup_identity(
            listing, context=self._adapter_context()
        )


_default_orchestrator = ListingSourceOrchestrator()


def get_listing_source_orchestrator() -> ListingSourceOrchestrator:
    return _default_orchestrator


def require_source(city: str, provider: ExternalProvider = "guanyu") -> None:
    get_listing_source_orchestrator().require_source(city, provider)


def external_sources(city: str | None = None) -> ExternalSources:
    return get_listing_source_orchestrator().external_sources(city)


def requested_providers(
    providers: Sequence[ExternalProvider] | None,
) -> list[ExternalProvider]:
    return get_listing_source_orchestrator().requested_providers(providers)


def iter_provider_results(
    requested: Sequence[ExternalProvider],
    filters: ListingFilters,
    *,
    refresh: bool,
    keyword: str | None,
    page: int = 1,
) -> Iterator[ProviderResult]:
    return get_listing_source_orchestrator().iter_provider_results(
        requested, filters, refresh=refresh, keyword=keyword, page=page
    )


def merge_provider_results(
    results: Sequence[ProviderResult], filters: ListingFilters
) -> ExternalSearchResult:
    return get_listing_source_orchestrator().merge_provider_results(results, filters)


def search_external(
    filters: ListingFilters,
    *,
    refresh: bool = False,
    providers: Sequence[ExternalProvider] | None = None,
    keyword: str | None = None,
    page: int = 1,
) -> ExternalSearchResult:
    return get_listing_source_orchestrator().search_external(
        filters, refresh=refresh, providers=providers, keyword=keyword, page=page
    )


def resolve_external(selection: ExternalSave) -> Listing:
    return get_listing_source_orchestrator().resolve_external(selection)


def resolve_external_with_fallback(
    selection: ExternalSave, snapshot: Callable[[], Listing | None]
) -> Listing:
    try:
        return resolve_external(selection)
    except ListingSourceError:
        if (record := snapshot()) is not None:
            matches = filter_listings([record], selection)
            if matches.matches or matches.pending_confirmation:
                return record
        raise
