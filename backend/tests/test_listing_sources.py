import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Barrier, Event

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from redis.exceptions import ConnectionError as RedisConnectionError

from app.integrations import cache as cache_module
from app.integrations import listing_sources as source
from app.integrations.cache import ExternalListingCache
from app.integrations.source_throttle import SourceThrottle
from app.integrations.sources import DEFAULT_ADAPTERS
from app.integrations.sources.guanyu import (
    PROJECT_LIMIT,
    CachedProjects,
    GuanyuAdapter,
    GuanyuCache,
    room_photo,
)
from app.main import app
from app.rental.listings import ListingFilters

PROJECTS_KEY = "rent_agent:guanyu:projects:hz"
ROOMS_KEY = "rent_agent:guanyu:project:hz:17"
LIST_PATH = "/hz/houselist"
DETAIL_PATH = "/hz/guanyudetail/87/17"


@pytest.mark.parametrize(
    ("fresh_ttl", "stale_ttl", "expected_expiration"),
    [(60, 1800, 1800), (120, 60, 120)],
)
def test_configured_cache_uses_hard_expiration_and_soft_freshness(
    monkeypatch, fresh_ttl, stale_ttl, expected_expiration
):
    expirations = []

    class FakeClient:
        def set(self, key, value, *, ex):
            expirations.append(ex)

    monkeypatch.setenv("RENT_CACHE_REDIS_URL", "redis://offline.test")
    monkeypatch.setenv("RENT_CACHE_TTL_SECONDS", str(fresh_ttl))
    monkeypatch.setenv("RENT_CACHE_STALE_TTL_SECONDS", str(stale_ttl))
    monkeypatch.setattr(
        cache_module.Redis, "from_url", lambda *_args, **_kwargs: FakeClient()
    )
    cache_module.get_external_cache.cache_clear()
    try:
        cache = cache_module.get_external_cache()
    finally:
        cache_module.get_external_cache.cache_clear()
    fetched = datetime(2026, 1, 1, tzinfo=UTC)
    cache.set_json(PROJECTS_KEY, CachedProjects(fetched_at=fetched, bookable={}))
    assert expirations == [expected_expiration]
    assert not cache.is_stale(fetched, now=fetched + timedelta(seconds=fresh_ttl))
    assert cache.is_stale(
        fetched, now=fetched + timedelta(seconds=fresh_ttl, microseconds=1)
    )


class FakeRedis:
    def __init__(self):
        self.entries = {}
        self.batches = []
        self.unavailable = False
        self.on_get = lambda key, value: None

    def get(self, key):
        if self.unavailable:
            raise RedisConnectionError("offline")
        value = self.entries.get(key)
        self.on_get(key, value)
        return value

    def mget(self, keys):
        self.batches.append(keys)
        return [self.get(key) for key in keys]

    def set(self, key, value, *, ex):
        if self.unavailable:
            raise RedisConnectionError("offline")
        assert ex == 300
        self.entries[key] = value


@pytest.fixture
def redis_cache():
    return FakeRedis()


@pytest.fixture
def search_filters():
    return ListingFilters(city="杭州", max_monthly_rent_cny=2600, lease_months=6)


def page(payload):
    state = {"error": None, "serverRendered": True, "data": [payload]}
    return f"<script>window.__NUXT__={json.dumps(state)}</script>"


@pytest.fixture
def guanyu(redis_cache):
    requests = []
    conditions = {
        "offline": False,
        "price": "¥1,900-2,600",
        "full": False,
        "failed_project": None,
        "extra_projects": [],
    }

    def gateway(request):
        requests.append(request.url.path)
        assert request.url.host == "www.iguanyu.com"
        if conditions["offline"]:
            return httpx.Response(503)
        if request.url.path == LIST_PATH:
            return httpx.Response(
                200,
                text=page(
                    {
                        "projectList": [
                            {"itemId": "17", "minPriceNum": 1500, "isFull": False},
                            {"itemId": "58", "minPriceNum": 1600, "isFull": True},
                            {"itemId": "28", "minPriceNum": 3200, "isFull": False},
                            *conditions["extra_projects"],
                        ]
                    }
                ),
            )
        assert request.url.path.startswith("/hz/guanyudetail/87/")
        project_id = request.url.path.split("/")[-1]
        if project_id == conditions["failed_project"]:
            return httpx.Response(503)
        return httpx.Response(
            200,
            text=page(
                {
                    "params": {"cityAbbr": "hz"},
                    "data": {
                        "itemName": "测试公寓",
                        "itemId": project_id,
                        "district": "西湖区",
                        "addr": "测试路1号"
                        if project_id == "17"
                        else f"测试路{project_id}号",
                        "isFull": conditions["full"],
                    },
                    "dataProduction": {
                        "layoutList": [
                            {
                                "layoutId": "20",
                                "roomType": "落地窗单间",
                                "minPrice": conditions["price"]
                                if project_id == "17"
                                else "¥3200",
                                "priceUnit": "/月",
                                "imgOss": "https://goyoo-assets.longfor.com/prod/common/room-20.jpg?x-oss-process=image/resize,s_570",
                                "imgUrl": "https://goyoo-assets.longfor.com/prod/common/room-20.jpg",
                            },
                            {
                                "layoutId": "23",
                                "roomType": "宽敞套房",
                                "minPrice": "¥1,800-4,500",
                                "priceUnit": "/月",
                            },
                            {
                                "layoutId": "24",
                                "roomType": "起步价单间",
                                "minPrice": "¥1500",
                                "priceUnit": "/月起",
                            },
                            {
                                "layoutId": "25",
                                "roomType": "满租单间",
                                "minPrice": "¥1900",
                                "priceUnit": "/月",
                                "isFull": True,
                            },
                        ]
                    },
                }
            ),
        )

    def unexpected_browser(*args, **kwargs):
        pytest.fail("This fixture has no connected browser source")

    config = source.ListingSourceSettings(_env_file=None, provider="guanyu")
    cache = ExternalListingCache(redis_cache)
    scheduled = []
    clock = [100.0]
    search = source.ListingSourceOrchestrator(
        adapters={
            **DEFAULT_ADAPTERS,
            "guanyu": GuanyuAdapter(transport=httpx.MockTransport(gateway)),
        },
        cache=cache,
        browser_fetch=unexpected_browser,
        throttle=SourceThrottle(monotonic=lambda: clock[0]),
        settings_provider=lambda: config,
        submit_revalidation=scheduled.append,
    )
    return requests, conditions, search, config, cache, scheduled, clock


def test_search_uses_room_price_upper_bound_and_preserves_provenance(guanyu):
    requests, _, search, *_ = guanyu
    filters = ListingFilters(city="杭州", max_monthly_rent_cny=2600, lease_months=6)
    result = search.search_external(filters)
    assert len(result.pending_confirmation) == 1 and not result.matches
    listing = result.pending_confirmation[0]
    assert listing.monthly_rent_cny == 2600 and listing.uses_source_range
    assert listing.min_lease_months is None
    metadata = listing.external_source
    assert metadata.reference == "17.20" and metadata.rent_from_cny == 1900
    assert metadata.url.path == "/hz/guanyudetail/87/17" and metadata.queried_at.tzinfo
    assert metadata.photo_url.path == "/prod/common/room-20.jpg"
    assert metadata.photo_url.query == "x-oss-process=image/resize,s_570"
    assert requests == ["/hz/houselist", "/hz/guanyudetail/87/17"]
    stored = search.resolve_external(
        source.ExternalSave(**filters.model_dump(), reference="17.20")
    )
    assert stored.id == listing.id
    assert stored.external_source.photo_url == metadata.photo_url


def test_room_photo_uses_only_a_room_image_from_the_official_cdn():
    photo = "https://goyoo-assets.longfor.com/prod/common/room-20.png"
    spoofed = "https://goyoo-assets.longfor.com.example.com/prod/common/room-20.jpg"
    assert str(room_photo({"imgOss": spoofed, "imgUrl": photo})) == photo
    assert room_photo({"imgUrl": spoofed, "projectImage": photo}) is None
    assert room_photo({"imgUrl": "http://goyoo-assets.longfor.com/prod/a.jpg"}) is None


def test_empty_search_source_failure_and_changed_offer_are_distinct(guanyu):
    requests, conditions, search, *_ = guanyu
    low = ListingFilters(city="杭州", max_monthly_rent_cny=300, lease_months=6)
    assert search.search_external(low).empty_reason == "over_budget"
    assert requests == ["/hz/houselist"]
    conditions["offline"] = True
    with pytest.raises(source.ListingSourceError) as error:
        search.search_external(low, refresh=True)
    assert error.value.code == "source_unavailable"
    conditions.update(offline=False, price="¥1900-3000")
    requested = source.ExternalSave(
        city="杭州",
        max_monthly_rent_cny=2800,
        lease_months=6,
        reference="17.20",
        refresh=True,
    )
    with pytest.raises(source.ListingSourceError) as error:
        search.resolve_external(requested)
    assert error.value.code == "source_offer_changed"


def test_lease_change_has_full_cache_hit(guanyu, redis_cache, search_filters):
    requests, _, search, *_ = guanyu
    first = search.search_external(search_filters)
    assert first.cache_status == "live" and first.cached_at is None
    assert set(redis_cache.entries) == {PROJECTS_KEY, ROOMS_KEY}

    later = search.search_external(
        search_filters.model_copy(update={"lease_months": 12})
    )
    assert later.cache_status == "hit"
    assert later.pending_confirmation == first.pending_confirmation
    assert (
        later.cached_at
        == ExternalListingCache(redis_cache)
        .get_json(PROJECTS_KEY, CachedProjects)
        .fetched_at
    )
    assert requests == [LIST_PATH, DETAIL_PATH]


def test_higher_budget_only_fetches_new_project(guanyu, redis_cache, search_filters):
    requests, _, search, *_ = guanyu
    search.search_external(search_filters)
    result = search.search_external(
        search_filters.model_copy(update={"max_monthly_rent_cny": 3500})
    )
    assert result.cache_status == "partial_hit"
    assert (
        result.cached_at
        == ExternalListingCache(redis_cache)
        .get_json(PROJECTS_KEY, CachedProjects)
        .fetched_at
    )
    assert [item.monthly_rent_cny for item in result.pending_confirmation] == [
        2600,
        3200,
    ]
    assert requests == [LIST_PATH, DETAIL_PATH, "/hz/guanyudetail/87/28"]
    assert [ROOMS_KEY, "rent_agent:guanyu:project:hz:28"] in redis_cache.batches


def test_refresh_replaces_cache_with_live_results(guanyu, redis_cache, search_filters):
    requests, conditions, search, *_ = guanyu
    search.search_external(search_filters)
    conditions["price"] = "¥2000-2500"
    refreshed = search.search_external(search_filters, refresh=True)
    assert refreshed.cache_status == "live" and refreshed.cached_at is None
    assert refreshed.pending_confirmation[0].monthly_rent_cny == 2500
    assert (
        search.search_external(search_filters).pending_confirmation
        == refreshed.pending_confirmation
    )
    assert requests == [LIST_PATH, DETAIL_PATH, LIST_PATH, DETAIL_PATH]


def test_save_revalidates_and_updates_room_cache(guanyu, redis_cache, search_filters):
    requests, conditions, search, *_ = guanyu
    original = search.search_external(search_filters).pending_confirmation[0]
    conditions["price"] = "¥2000-2700"
    selection = source.ExternalSave(**search_filters.model_dump(), reference="17.20")
    with pytest.raises(source.ListingSourceError, match="官网报价或租期已变化"):
        search.resolve_external(selection)
    assert search.search_external(search_filters).pending_confirmation == [original]

    conditions["price"] = "¥2000-2500"
    saved = search.resolve_external(selection)
    assert saved.monthly_rent_cny == 2500
    assert search.search_external(search_filters).pending_confirmation == [saved]
    assert requests == [LIST_PATH, DETAIL_PATH, DETAIL_PATH, DETAIL_PATH]


def test_guanyu_refreshes_each_stale_cache_key_once(
    guanyu, redis_cache, search_filters
):
    requests, conditions, search, *_ = guanyu
    first = search.search_external(search_filters)
    (source_status,) = first.source_statuses
    assert source_status.updated_at is not None and source_status.cache_status == "live"
    assert not source_status.stale and not source_status.revalidating

    _, _, _, _, cache, scheduled, clock = guanyu
    timestamp = datetime.now(UTC) - timedelta(seconds=cache.ttl_seconds + 10)
    guanyu_cache = GuanyuCache(cache, "hz")
    projects = guanyu_cache.get_projects()
    assert projects is not None
    guanyu_cache.set_projects(projects.model_copy(update={"fetched_at": timestamp}))
    rooms = guanyu_cache.get_rooms(["17"])["17"]
    guanyu_cache.set_rooms("17", rooms.model_copy(update={"fetched_at": timestamp}))
    conditions["price"] = "¥1,900-2,500"

    for _ in range(2):
        stale = search.search_external(search_filters)
        (status,) = stale.source_statuses
        assert status.cache_status == "hit" and status.stale and status.revalidating
        assert stale.revalidating and status.updated_at == stale.cached_at == timestamp
        assert stale.pending_confirmation[0].monthly_rent_cny == 2600
    assert len(scheduled) == 2
    assert requests == [LIST_PATH, DETAIL_PATH]

    for revalidate in scheduled:
        revalidate()
    fresh = search.search_external(search_filters)
    (status,) = fresh.source_statuses
    assert status.cache_status == "hit" and status.updated_at > timestamp
    assert not status.stale and not status.revalidating and not fresh.revalidating
    assert fresh.pending_confirmation[0].monthly_rent_cny == 2500
    assert requests == [LIST_PATH, DETAIL_PATH, LIST_PATH, DETAIL_PATH]


def test_hard_expiration_fetches_live_before_queued_revalidation(
    guanyu, redis_cache, search_filters
):
    requests, _, search, _, cache, scheduled, _ = guanyu
    search.search_external(search_filters)
    project_cache = GuanyuCache(cache, "hz")
    projects = project_cache.get_projects()
    timestamp = projects.fetched_at - timedelta(seconds=cache.ttl_seconds + 1)
    project_cache.set_projects(projects.model_copy(update={"fetched_at": timestamp}))
    assert search.search_external(search_filters).revalidating
    assert requests == [LIST_PATH, DETAIL_PATH] and len(scheduled) == 1

    # Model Redis expiring the stale entry while the background task is still queued.
    assert project_cache.get_projects().fetched_at == timestamp
    del redis_cache.entries[PROJECTS_KEY]
    result = search.search_external(search_filters)
    assert result.cache_status == "partial_hit" and not result.revalidating
    scheduled.pop()()
    assert requests == [LIST_PATH, DETAIL_PATH, LIST_PATH]


def test_guanyu_retries_stale_revalidation_after_source_error(
    guanyu, redis_cache, search_filters, caplog
):
    requests, conditions, search, *_ = guanyu
    search.search_external(search_filters)
    _, _, _, _, cache, scheduled, clock = guanyu
    old = datetime.now(UTC) - timedelta(seconds=cache.ttl_seconds + 10)
    guanyu_cache = GuanyuCache(cache, "hz")
    projects = guanyu_cache.get_projects()
    assert projects is not None
    guanyu_cache.set_projects(projects.model_copy(update={"fetched_at": old}))

    conditions["offline"] = True
    assert search.search_external(search_filters).revalidating
    scheduled.pop()()
    assert "Listing cache revalidation failed" in caplog.text
    assert guanyu_cache.get_projects().fetched_at == old

    conditions["offline"] = False
    assert not search.search_external(search_filters).revalidating and not scheduled
    clock[0] += 45.0
    assert search.search_external(search_filters).revalidating
    scheduled.pop()()
    assert not search.search_external(search_filters).revalidating
    assert requests == [LIST_PATH, DETAIL_PATH, LIST_PATH, LIST_PATH]


def test_redis_failure_falls_back_to_live(guanyu, redis_cache, search_filters, caplog):
    requests, _, search, *_ = guanyu
    redis_cache.unavailable = True
    result = search.search_external(search_filters)
    assert result.cache_status == "live" and result.cached_at is None
    assert len(result.pending_confirmation) == 1
    assert requests == [LIST_PATH, DETAIL_PATH]
    for operation in ("GET", "MGET", "SET"):
        assert f"External listing cache {operation} failed" in caplog.text


def test_invalid_room_entry_is_repaired_and_empty_room_list_is_cached(
    guanyu, redis_cache, search_filters
):
    requests, conditions, search, *_ = guanyu
    redis_cache.entries[ROOMS_KEY] = "invalid JSON"
    conditions["full"] = True
    assert search.search_external(search_filters).cache_status == "live"
    cached = search.search_external(search_filters)
    assert cached.cache_status == "hit" and not cached.pending_confirmation
    assert requests == [LIST_PATH, DETAIL_PATH]


def test_concurrent_cold_searches_share_source_fetches(
    guanyu, redis_cache, search_filters
):
    requests, _, search, *_ = guanyu
    paired = Event()
    barrier = Barrier(2, action=paired.set, timeout=5)

    def on_get(key, value):
        # Force both callers to observe the same cold store before either fetch starts.
        if key == PROJECTS_KEY and value is None and not paired.is_set():
            barrier.wait()

    redis_cache.on_get = on_get
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(search.search_external, search_filters) for _ in range(2)]
        first, second = [task.result() for task in tasks]
    assert first.pending_confirmation == second.pending_confirmation
    assert requests == [LIST_PATH, DETAIL_PATH]


@pytest.mark.anyio
async def test_search_route_forwards_refresh(guanyu, search_filters, monkeypatch):
    requests, _, search, *_ = guanyu
    monkeypatch.setattr(source, "get_listing_source_orchestrator", lambda: search)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        route = "/api/listings/external/search"
        params = search_filters.model_dump()
        for status, extra in (("live", {}), ("hit", {}), ("live", {"refresh": "true"})):
            response = await client.get(route, params={**params, **extra})
            assert response.status_code == 200
            assert response.json()["cache_status"] == status
            assert response.headers["Cache-Control"] == "no-store"
    assert requests == [LIST_PATH, DETAIL_PATH, LIST_PATH, DETAIL_PATH]


def test_guanyu_keyword_with_unready_browser_source(guanyu, tmp_path, search_filters):
    _, _, search, config, *_ = guanyu
    config.provider = "guanyu,beike"
    config.cookie_dir = str(tmp_path)
    result = search.search_external(search_filters, keyword="测试路1号")
    assert result.partial
    assert [status.status for status in result.source_statuses] == [
        "ok",
        "auth_required",
    ]
    assert len(result.pending_confirmation) == 1
    assert result.pending_confirmation[0].external_source.provider == "guanyu"
    empty = search.search_external(
        search_filters, providers=["guanyu"], keyword="别的门店"
    )
    assert empty.empty_reason == "no_city_matches"
    assert empty.source_statuses[0].count == 0


def test_guanyu_keyword_miss_can_continue_to_next_batch(guanyu, search_filters):
    _, conditions, search, *_ = guanyu
    conditions["extra_projects"] = [
        {"itemId": str(100 + index), "minPriceNum": 3000}
        for index in range(PROJECT_LIMIT - 1)
    ]
    search_filters = search_filters.model_copy(update={"max_monthly_rent_cny": 3500})
    first = search.search_external(search_filters, keyword="测试路28号", page=1)
    second = search.search_external(search_filters, keyword="测试路28号", page=2)
    assert first.partial and first.source_statuses[0].count == 0
    assert (
        "当前批次门店无关键词匹配，可继续加载下一页" in first.source_statuses[0].message
    )
    assert not second.partial
    assert [row.address for row in second.pending_confirmation] == ["测试路28号"]


def test_guanyu_keyword_miss_does_not_promise_another_page_after_source_failure(
    guanyu, search_filters
):
    _, conditions, search, *_ = guanyu
    conditions["failed_project"] = "28"
    search_filters = search_filters.model_copy(update={"max_monthly_rent_cny": 3500})
    result = search.search_external(search_filters, keyword="别的门店")
    assert result.partial and result.source_statuses[0].count == 0
    assert result.source_statuses[0].message == "1 家门店暂时无法查询。"


def test_guanyu_supports_multiple_cities():
    requests = []

    def handler(request):
        requests.append(request.url.path)
        if request.url.path == "/sh/houselist":
            return httpx.Response(
                200,
                text=page(
                    {
                        "projectList": [
                            {"itemId": 828, "minPriceNum": 2900, "isFull": False}
                        ]
                    }
                ),
            )
        assert request.url.path == "/sh/guanyudetail/73/828"
        return httpx.Response(
            200,
            text=page(
                {
                    "params": {"cityAbbr": "sh"},
                    "data": {
                        "itemId": 828,
                        "itemName": "龙湖冠寓上海测试店",
                        "district": "徐汇区",
                        "addr": "华泾路1号",
                        "isFull": False,
                    },
                    "dataProduction": {
                        "layoutList": [
                            {
                                "layoutId": 101,
                                "roomType": "阳光一居",
                                "area": "32㎡",
                                "minPrice": "2900-3200",
                                "priceUnit": "/月",
                                "isFull": False,
                            }
                        ]
                    },
                }
            ),
        )

    config = source.ListingSourceSettings(_env_file=None, provider="guanyu")
    search = source.ListingSourceOrchestrator(
        adapters={"guanyu": GuanyuAdapter(transport=httpx.MockTransport(handler))},
        cache=ExternalListingCache(),
        settings_provider=lambda: config,
        throttle=SourceThrottle(),
    )

    sh_filters = ListingFilters(city="上海", max_monthly_rent_cny=3500, lease_months=6)
    result = search.search_external(sh_filters, providers=["guanyu"])
    assert len(result.pending_confirmation) == 1
    item = result.pending_confirmation[0]
    assert item.city == "上海"
    assert (
        str(item.external_source.url)
        == "https://www.iguanyu.com/sh/guanyudetail/73/828"
    )
    assert requests == ["/sh/houselist", "/sh/guanyudetail/73/828"]
