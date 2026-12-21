import pytest
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

from app.integrations import cache, listing_sources, model
from app.main import app


@pytest.fixture
def status_settings(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RENT_DB_PASSWORD", "mysql-password-example")
    monkeypatch.setenv("RENT_DB_SQLITE_PATH", str(tmp_path / "private.db"))
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "model-key-example")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://private-model.test")
    monkeypatch.setenv("RENT_MAP_AMAP_KEY", "map-key-example")
    settings = (cache.get_external_cache, listing_sources.settings, model.settings)
    for get_settings in settings:
        get_settings.cache_clear()
    yield
    for get_settings in settings:
        get_settings.cache_clear()


def test_default_system_status_is_safe_and_exact(status_settings, monkeypatch):
    monkeypatch.setenv("RENT_DB_BACKEND", "sqlite")
    monkeypatch.setenv("RENT_CACHE_REDIS_URL", "")
    monkeypatch.setenv("RENT_AGENT_MODE", "demo")
    monkeypatch.setenv("RENT_MAP_PROVIDER", "demo")
    monkeypatch.setenv("RENT_LISTING_SOURCE_PROVIDER", "disabled")

    with TestClient(app) as client:
        response = client.get("/api/system/status")
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    assert response.json() == {
        "db_backend": "sqlite",
        "cache_backend": "memory",
        "agent_mode": "demo",
        "map_provider": "demo",
        "listing_providers": [],
    }


def test_status_reports_configured_mysql_redis_and_runtime_fallback(
    status_settings, monkeypatch
):
    class OfflineRedis:
        def get(self, key):
            raise RedisConnectionError("redis-password-example")

    monkeypatch.setenv("RENT_DB_BACKEND", "mysql")
    monkeypatch.setenv(
        "RENT_CACHE_REDIS_URL", "redis://:redis-password-example@private-redis.test"
    )
    monkeypatch.setenv("RENT_AGENT_MODE", "model")
    monkeypatch.setenv("RENT_MAP_PROVIDER", "amap")
    monkeypatch.setenv("RENT_LISTING_SOURCE_PROVIDER", "all")
    monkeypatch.setattr(cache.Redis, "from_url", lambda *args, **kwargs: OfflineRedis())

    expected = {
        "db_backend": "mysql",
        "cache_backend": "redis",
        "agent_mode": "model",
        "map_provider": "amap",
        "listing_providers": [
            "guanyu",
            "fang",
            "wellcee",
            "anjuke",
            "beike",
            "lianjia",
        ],
    }
    with TestClient(app) as client:
        response = client.get("/api/system/status")
        assert response.status_code == 200
        assert response.headers["Cache-Control"] == "no-store"
        assert response.json() == expected
        assert (
            cache.get_external_cache().get_json("listings", cache.CachedListings)
            is None
        )
        assert client.get("/api/system/status").json() == expected | {
            "cache_backend": "memory"
        }
