from datetime import UTC, datetime, timedelta

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from app.integrations import cache
from app.integrations.cache import (
    CachedRooms,
    ExternalListingCache,
    MemoryCacheStore,
)


def test_memory_store_gets_live_values_and_expires_at_ttl(monkeypatch):
    clock = 100
    monkeypatch.setattr(cache, "monotonic", lambda: clock)
    store = MemoryCacheStore()
    store.set("a", "stored", ex=10)
    assert store.get("a") == "stored"
    assert store.mget(["unknown", "a", "a"]) == [None, "stored", "stored"]
    clock += 10
    assert store.get("a") is None
    assert store.mget(["a"]) == [None]


def test_memory_store_evicts_lru_and_prefers_removing_expired_entries(monkeypatch):
    clock = 100
    monkeypatch.setattr(cache, "monotonic", lambda: clock)
    store = MemoryCacheStore(max_entries=2)
    store.set("old", "old", ex=30)
    store.set("recent", "recent", ex=30)
    assert store.get("old") == "old"
    store.set("short", "short", ex=1)
    assert store.get("recent") is None
    assert store.get("old") == "old"
    clock += 1
    store.set("new", "new", ex=30)
    assert store.mget(["old", "short", "new"]) == ["old", None, "new"]


def test_zero_config_cache_has_a_stale_read_window(monkeypatch):
    monkeypatch.setenv("RENT_CACHE_REDIS_URL", "")
    monkeypatch.setenv("RENT_CACHE_TTL_SECONDS", "10")
    monkeypatch.setenv("RENT_CACHE_STALE_TTL_SECONDS", "60")
    clock = 100
    monkeypatch.setattr(cache, "monotonic", lambda: clock)
    listing_cache = cache.get_external_cache.__wrapped__()
    now = datetime(2026, 12, 1, tzinfo=UTC)
    entry = CachedRooms(fetched_at=now, listings=[])
    assert listing_cache.backend == "memory"
    listing_cache.set_json("listings", entry)
    assert listing_cache.get_json("listings", CachedRooms) == entry
    assert not listing_cache.is_stale(now, now=now + timedelta(seconds=10))
    clock += 11
    assert listing_cache.get_json("listings", CachedRooms) == entry
    assert listing_cache.is_stale(now, now=now + timedelta(seconds=11))
    clock += 49
    assert listing_cache.get_json("listings", CachedRooms) is None


class OfflineRedis:
    def get(self, key):
        raise RedisConnectionError("redis credentials must stay out of logs")

    def mget(self, keys):
        raise RedisConnectionError("redis credentials must stay out of logs")

    def set(self, key, value, *, ex):
        raise RedisConnectionError("redis credentials must stay out of logs")


@pytest.mark.parametrize("operation", ["GET", "MGET", "SET"])
def test_redis_failure_switches_to_memory(operation, caplog):
    listing_cache = ExternalListingCache(OfflineRedis())
    entry = CachedRooms(fetched_at=datetime.now(UTC), listings=[])
    assert listing_cache.backend == "redis"
    if operation == "GET":
        assert listing_cache.get_json("listings", CachedRooms) is None
    elif operation == "MGET":
        assert listing_cache.get_many_json(["17"], CachedRooms) == {}
    else:
        listing_cache.set_json("17", entry)
        assert listing_cache.get_many_json(["17"], CachedRooms) == {"17": entry}

    assert listing_cache.backend == "memory"
    listing_cache.set_json("19", entry)
    assert listing_cache.get_many_json(["19"], CachedRooms) == {"19": entry}
    assert f"External listing cache {operation} failed" in caplog.text
    assert "redis credentials" not in caplog.text


def test_redis_initialization_failure_preserves_configured_ttls(monkeypatch, caplog):
    def offline(*args, **kwargs):
        raise RedisConnectionError("secret")

    monkeypatch.setenv("RENT_CACHE_REDIS_URL", "redis://offline.test")
    monkeypatch.setenv("RENT_CACHE_TTL_SECONDS", "25")
    monkeypatch.setenv("RENT_CACHE_STALE_TTL_SECONDS", "60")
    monkeypatch.setattr(cache.Redis, "from_url", offline)
    listing_cache = cache.get_external_cache.__wrapped__()
    assert listing_cache.backend == "memory"
    assert (listing_cache.ttl_seconds, listing_cache.stale_ttl_seconds) == (25, 60)
    assert "configuration failed" in caplog.text
    assert "secret" not in caplog.text
