import logging
from collections import OrderedDict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from functools import lru_cache
from hashlib import sha256
from threading import Lock
from time import monotonic
from typing import Literal, Protocol, cast

from pydantic import AwareDatetime, BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from redis import Redis
from redis.backoff import NoBackoff
from redis.exceptions import RedisError
from redis.retry import Retry

from app.rental.listings import Listing

logger = logging.getLogger(__name__)


class CacheSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RENT_CACHE_", env_file=".env", extra="ignore"
    )
    redis_url: str = ""
    ttl_seconds: int = Field(default=300, ge=10, le=3600)
    stale_ttl_seconds: int = Field(default=1800, ge=60, le=86400)


type CacheValue = bytes | str | None


class CacheStore(Protocol):
    def get(self, key: str) -> CacheValue: ...

    def mget(self, keys: Sequence[str]) -> Sequence[CacheValue]: ...

    def set(self, key: str, value: str, *, ex: int) -> object: ...


class MemoryCacheStore:
    def __init__(self, max_entries: int = 512) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self._max_entries = max_entries
        self._entries: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._lock = Lock()

    def get(self, key: str) -> str | None:
        with self._lock:
            return self._get(key, monotonic())

    def mget(self, keys: Sequence[str]) -> list[str | None]:
        with self._lock:
            now = monotonic()
            return [self._get(key, now) for key in keys]

    def _get(self, key: str, now: float) -> str | None:
        if (entry := self._entries.get(key)) is None:
            return None
        expires_at, value = entry
        if expires_at <= now:
            del self._entries[key]
            return None
        self._entries.move_to_end(key)
        return value

    def set(self, key: str, value: str, *, ex: int) -> None:
        with self._lock:
            now = monotonic()
            self._entries[key] = now + ex, value
            self._entries.move_to_end(key)
            if len(self._entries) > self._max_entries:
                expired = [
                    item
                    for item, (expires_at, _) in self._entries.items()
                    if expires_at <= now
                ]
                for item in expired:
                    del self._entries[item]
                if len(self._entries) > self._max_entries:
                    self._entries.popitem(last=False)


class CachedListings(BaseModel):
    fetched_at: AwareDatetime
    listings: list[Listing]


CachedRooms = CachedListings


def _decode[Entry: BaseModel](model: type[Entry], value: CacheValue) -> Entry | None:
    if value is not None:
        try:
            return model.model_validate_json(value)
        except ValueError:
            logger.warning("Invalid external listing cache entry")
    return None


class ExternalListingCache:
    def __init__(
        self,
        client: CacheStore | None = None,
        ttl_seconds: int = 300,
        stale_ttl_seconds: int | None = None,
    ) -> None:
        self._memory = MemoryCacheStore()
        self._redis = client
        self._lock = Lock()
        self._failed_operations: set[str] = set()
        self.ttl_seconds = ttl_seconds
        self.stale_ttl_seconds = (
            ttl_seconds if stale_ttl_seconds is None else stale_ttl_seconds
        )

    @property
    def backend(self) -> Literal["redis", "memory"]:
        with self._lock:
            return "redis" if self._redis is not None else "memory"

    def _cached[Result](
        self, operation: str, call: Callable[[CacheStore], Result]
    ) -> Result:
        with self._lock:
            redis = self._redis
        if redis is not None:
            try:
                return call(redis)
            except RedisError as error:
                with self._lock:
                    self._redis = None
                    if operation not in self._failed_operations:
                        self._failed_operations.add(operation)
                        logger.warning(
                            "External listing cache %s failed over to memory (%s)",
                            operation,
                            type(error).__name__,
                        )
        else:
            with self._lock:
                if self._failed_operations and operation not in self._failed_operations:
                    self._failed_operations.add(operation)
                    logger.warning(
                        "External listing cache %s failed over to memory (Redis unavailable)",
                        operation,
                    )
        return call(self._memory)

    def is_stale(self, fetched_at: datetime, now: datetime | None = None) -> bool:
        return (
            (now or datetime.now(UTC)) - fetched_at
        ).total_seconds() > self.ttl_seconds

    def get_json[Entry: BaseModel](self, key: str, model: type[Entry]) -> Entry | None:
        return _decode(model, self._cached("GET", lambda store: store.get(key)))

    def get_many_json[Entry: BaseModel](
        self, keys: Sequence[str], model: type[Entry]
    ) -> dict[str, Entry]:
        if not keys:
            return {}
        values = self._cached("MGET", lambda store: store.mget(keys))
        return {
            key: entry
            for key, raw in zip(keys, values, strict=True)
            if (entry := _decode(model, raw)) is not None
        }

    def set_json(self, key: str, entry: BaseModel) -> None:
        value = entry.model_dump_json(round_trip=True)
        self._cached(
            "SET", lambda store: store.set(key, value, ex=self.stale_ttl_seconds)
        )

    def get_provider_listings(
        self, provider: str, city_code: str, keyword_key: str, *, page: int = 1
    ) -> CachedListings | None:
        return self.get_json(
            provider_cache_key(provider, city_code, keyword_key, page=page),
            CachedListings,
        )

    def set_provider_listings(
        self,
        provider: str,
        city_code: str,
        keyword_key: str,
        entry: CachedListings,
        *,
        page: int = 1,
    ) -> None:
        self.set_json(
            provider_cache_key(provider, city_code, keyword_key, page=page), entry
        )


def provider_cache_key(
    provider: str, city_code: str, keyword_key: str, *, page: int = 1
) -> str:
    keyword_hash = sha256(keyword_key.encode()).hexdigest()
    suffix = "" if page <= 1 else f":p{page}"
    return f"rent_agent:{provider}:listings:{city_code}:{keyword_hash}{suffix}"


@lru_cache
def get_external_cache() -> ExternalListingCache:
    try:
        settings = CacheSettings()
    except ValueError as error:
        logger.warning(
            "External listing cache configuration failed: %s", type(error).__name__
        )
        return ExternalListingCache(stale_ttl_seconds=1800)

    client = None
    try:
        if settings.redis_url:
            client = Redis.from_url(
                settings.redis_url,
                socket_connect_timeout=0.5,
                socket_timeout=0.5,
                retry=Retry(NoBackoff(), 0),
            )
    except (RedisError, ValueError) as error:
        logger.warning(
            "External listing cache configuration failed: %s", type(error).__name__
        )
    return ExternalListingCache(
        # Redis shares return annotations with its async API. This is the sync client.
        cast(CacheStore, client) if client is not None else None,
        settings.ttl_seconds,
        stale_ttl_seconds=max(settings.ttl_seconds, settings.stale_ttl_seconds),
    )
