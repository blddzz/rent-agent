import asyncio
import json
import logging
from collections import Counter

import httpx
import pytest
from pydantic import SecretStr

from app.integrations import maps
from app.rental.commute import Coordinates, MapListingInput, Place
from app.rental.districts import list_city_districts


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_amap_mcp_http_connects_and_handles_partial_map_results(
    monkeypatch, caplog
):
    calls = []
    endpoints = {
        "杭州东站": "120.2,30.29",
        "杭州西兴地铁站": "120.2,30.18",
        "杭州仓前街道": "120.0,30.28",
    }
    transit_tool = "maps_direction_transit_integrated"

    def mock_server(request):
        assert request.url.params["key"] == "test-map-key"
        if request.method in ("GET", "DELETE"):
            return httpx.Response(405)

        message = json.loads(request.content)
        method = message["method"]
        if method == "initialize":
            payload = {
                "protocolVersion": message["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mock-amap", "version": "0.1"},
            }
        elif method == "notifications/initialized":
            return httpx.Response(202)
        elif method == "tools/list":
            payload = {
                "tools": [
                    {"name": "maps_geo", "inputSchema": {"type": "object"}},
                    {"name": transit_tool, "inputSchema": {"type": "object"}},
                ]
            }
        else:
            assert method == "tools/call"
            name, args = message["params"]["name"], message["params"]["arguments"]
            calls.append((name, args))
            if name == "maps_geo":
                coords = endpoints.get(args["address"])
                data = {"return": [{"location": coords}] if coords else []}
                payload = {"content": [{"type": "text", "text": json.dumps(data)}]}
            else:
                assert name == transit_tool
                assert args["city"] == args["cityd"] == "杭州"
                assert args["destination"] == "120.2,30.29"
                if args["origin"] == "120.2,30.18":
                    payload = {
                        "content": [],
                        "structuredContent": {
                            "route": {
                                "transits": [{"duration": "3600"}, {"duration": 2410}]
                            }
                        },
                    }
                else:
                    assert args["origin"] == "120.0,30.28"
                    payload = {
                        "content": [
                            {"type": "text", "text": '{"route":{"transits":[]}}'}
                        ]
                    }
        return httpx.Response(
            200, json={"jsonrpc": "2.0", "id": message["id"], "result": payload}
        )

    transport = httpx.MockTransport(mock_server)

    async def send_to_mock(_transport, request):
        return await transport.handle_async_request(request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send_to_mock)
    caplog.set_level(logging.INFO, logger="httpx")
    provider = maps.Amap(SecretStr("test-map-key"))
    routed = Place(city="杭州", address="西兴地铁站")
    no_route = Place(city="杭州", address="仓前街道")
    missing = Place(city="杭州", address="未知地址")

    results = await provider.transit(
        {routed, no_route, missing}, Place(city="杭州", address="杭州东站")
    )

    assert results[routed].status == "estimated"
    assert results[routed].duration_seconds == 2410
    assert results[routed].source == "amap"
    assert results[no_route].status == "route_not_found"
    assert results[missing].status == "origin_not_found"
    assert calls.count(("maps_geo", {"city": "杭州", "address": "杭州东站"})) == 1
    assert "test-map-key" not in caplog.text


@pytest.mark.anyio
async def test_amap_without_credentials_reports_service_unavailable():
    origin = Place(city="杭州", address="西兴地铁站")
    results = await maps.Amap(None).transit(
        {origin}, Place(city="杭州", address="杭州东站")
    )

    assert results[origin].status == "service_unavailable"
    assert results[origin].duration_seconds is None


@pytest.fixture
def amap_mcp(monkeypatch):
    def connect(call_tool, *, cache_path=None):
        async def mock_server(request):
            if request.method in ("GET", "DELETE"):
                return httpx.Response(405)
            message = json.loads(request.content)
            match message["method"]:
                case "initialize":
                    payload = {
                        "protocolVersion": message["params"]["protocolVersion"],
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "fixture-amap", "version": "1"},
                    }
                case "notifications/initialized":
                    return httpx.Response(202)
                case "tools/list":
                    payload = {
                        "tools": [
                            {"name": tool, "inputSchema": {"type": "object"}}
                            for tool in (
                                "maps_geo",
                                "maps_direction_transit_integrated",
                            )
                        ]
                    }
                case "tools/call":
                    payload = await call_tool(**message["params"])
                case _:
                    pytest.fail(f"Unexpected MCP method {message['method']}")
            return httpx.Response(
                200, json={"jsonrpc": "2.0", "id": message["id"], "result": payload}
            )

        transport = httpx.MockTransport(mock_server)

        async def send(_transport, request):
            return await transport.handle_async_request(request)

        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
        return maps.Amap(
            SecretStr("test-map-key"), cache_path=cache_path, retry_delay_seconds=0
        )

    return connect


@pytest.mark.anyio
@pytest.mark.parametrize("cached_precision", [None, "exact", "district_approx"])
async def test_destination_uses_text_and_landmarks_with_cached_exact_coordinates(
    monkeypatch, tmp_path, cached_precision
):
    async def unexpected_request(*_args):
        pytest.fail("Text and landmark resolution must not send Amap requests")

    monkeypatch.setattr(
        httpx.AsyncHTTPTransport, "handle_async_request", unexpected_request
    )
    addresses = (
        ("普陀区新国脉大厦", "text"),
        ("新国脉大厦", "landmark"),
    )
    cache_path = tmp_path / "geocode.json"
    coords = Coordinates(lng=121.46, lat=31.34)
    if cached_precision is not None:
        cache_path.write_text(
            json.dumps(
                {
                    f"上海|{address}": {
                        **coords.model_dump(),
                        "precision": cached_precision,
                    }
                    for address, _ in addresses
                }
            ),
            encoding="utf-8",
        )
    provider = maps.Amap(SecretStr("test-map-key"), cache_path=cache_path)
    for address, source in addresses:
        result = await maps.resolve_destination_district(
            "上海", address, provider=provider
        )
        assert (result.status, result.district, result.source) == (
            "resolved",
            "普陀区",
            source,
        )
        if cached_precision == "exact":
            assert result.coords == coords
            assert result.precision == "exact"
            assert result.adjacent_districts[0] == "宝山区"
        else:
            assert result.coords is None
            assert result.precision is None
            assert result.adjacent_districts[0] == "长宁区"


@pytest.mark.anyio
@pytest.mark.parametrize("level", ["门牌号", "区县"])
async def test_destination_persists_normalized_amap_district(amap_mcp, tmp_path, level):
    cache_path = tmp_path / "geocode.json"
    calls = []

    async def call_tool(name, arguments):
        assert name == "maps_geo"
        calls.append(arguments)
        return {
            "content": [],
            "structuredContent": {
                "geocodes": [
                    {"location": "121.52,31.18", "district": "浦东", "level": level}
                ]
            },
        }

    city, address = "上海", "离线样例公司"
    provider = amap_mcp(call_tool, cache_path=cache_path)
    first = await maps.resolve_destination_district(city, address, provider=provider)
    assert (first.status, first.district, first.source) == (
        "resolved",
        "浦东新区",
        "amap",
    )
    assert first.coords == Coordinates(lng=121.52, lat=31.18)
    assert len(first.adjacent_districts) > 2

    restarted = amap_mcp(call_tool, cache_path=cache_path)
    assert (
        await maps.resolve_destination_district(city, address, provider=restarted)
        == first
    )
    assert calls == [{"address": "上海离线样例公司", "city": "上海"}]

    # Existing map rendering still excludes district-level responses from exact points.
    map_result = await restarted.resolve_map([], Place(city=city, address=address))
    assert map_result.destination is not None
    assert map_result.destination.coords == (
        first.coords if level == "门牌号" else None
    )


@pytest.mark.anyio
async def test_legacy_geocode_stays_usable_and_can_backfill_district(
    amap_mcp, tmp_path
):
    cache_path = tmp_path / "geocode.json"
    cache_path.write_text(
        json.dumps(
            {"上海|历史样例公司": [121.52, 31.18], "上海|另一旧地址": [121.4, 31.2]}
        ),
        encoding="utf-8",
    )
    calls = []

    async def call_tool(name, arguments):
        assert name == "maps_geo"
        calls.append(arguments)
        return {
            "content": [],
            "structuredContent": {
                "results": [
                    {
                        "location": "121.55,31.22",
                        "district": "浦东新区",
                        "level": "区县",
                    }
                ]
            },
        }

    place = Place(city="上海", address="历史样例公司")
    exact = Coordinates(lng=121.52, lat=31.18)
    provider = amap_mcp(call_tool, cache_path=cache_path)
    legacy = await provider.resolve_map([], place)
    assert legacy.destination is not None and legacy.destination.coords == exact
    assert calls == []

    first = await maps.resolve_destination_district(
        place.city, place.address, provider=provider
    )
    assert first.district == "浦东新区"
    assert first.coords == exact

    restarted = amap_mcp(call_tool, cache_path=cache_path)
    assert (
        await maps.resolve_destination_district(
            place.city, place.address, provider=restarted
        )
        == first
    )
    other = await restarted.resolve_map([], Place(city="上海", address="另一旧地址"))
    assert other.destination is not None
    assert other.destination.coords == Coordinates(lng=121.4, lat=31.2)
    assert calls == [{"address": "上海历史样例公司", "city": "上海"}]


@pytest.mark.anyio
@pytest.mark.parametrize("reply", ["empty", "error", "invalid_district", "wrong_city"])
async def test_destination_returns_available_districts_when_unresolved(amap_mcp, reply):
    async def call_tool(**_kwargs):
        if reply == "error":
            return {
                "isError": True,
                "content": [{"type": "text", "text": "INVALID_PARAMS"}],
            }
        matches = {
            "empty": [],
            "invalid_district": [
                {"location": "121.46,31.2", "district": "杭州市滨江区"}
            ],
            "wrong_city": [
                {"location": "120.7,30.0", "city": "舟山市", "district": "普陀区"}
            ],
        }[reply]
        return {"content": [], "structuredContent": {"geocodes": matches}}

    for provider in (maps.DemoMap(), amap_mcp(call_tool), maps.Amap(None)):
        result = await maps.resolve_destination_district(
            "上海", "离线样例公司", provider=provider
        )
        assert (result.status, result.district, result.source) == (
            "unresolved",
            None,
            "unresolved",
        )
        assert result.adjacent_districts == []
        assert result.available_districts == list(list_city_districts("上海"))


@pytest.mark.anyio
async def test_amap_throttles_concurrent_mcp_calls_and_retries_only_transient_failures(
    amap_mcp,
):
    active = peak = 0
    attempts = Counter()
    busy_address = "上海样例住址0"
    invalid_address = "上海样例住址1"
    coords = {f"上海样例住址{i}": f"121.{20 + i},31.2" for i in range(6)}

    async def call_tool(name, arguments):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            await asyncio.sleep(0.01)
        finally:
            active -= 1
        if name == "maps_geo":
            address = arguments["address"]
            attempts[address] += 1
            if address == invalid_address or (
                address == busy_address and attempts[address] == 1
            ):
                info = (
                    "INVALID_PARAMS"
                    if address == invalid_address
                    else "QPS_HAS_EXCEEDED_THE_LIMIT"
                )
                return {"isError": True, "content": [{"type": "text", "text": info}]}
            return {
                "content": [],
                "structuredContent": {
                    "results": [{"location": coords.get(address, "121.4,31.2")}]
                },
            }
        return {"content": [], "structuredContent": {"transits": [{"duration": "900"}]}}

    provider = amap_mcp(call_tool)
    places = {Place(city="上海", address=f"样例住址{i}") for i in range(6)}
    destination = Place(city="上海", address="样例目的地")
    # Both map entry points share the provider's limit.
    results, _ = await asyncio.gather(
        provider.transit(places, destination),
        provider.resolve_map([], Place(city="上海", address="另一处样例目的地")),
    )

    assert peak <= 2
    assert attempts[busy_address] == 2 and attempts[invalid_address] == 1
    assert results[Place(city="上海", address="样例住址0")].duration_seconds == 900
    assert (
        results[Place(city="上海", address="样例住址1")].status == "service_unavailable"
    )


@pytest.mark.anyio
async def test_amap_composite_address_fallback_caches_real_matches_by_original_address(
    amap_mcp,
):
    addresses = [
        "景江苑B区 闵行 - 浦江 - 浦秀路598弄",
        "华岑佳苑(一区) 青浦 - 金泽 - 泽厚路500弄1-20号",
        "样例小区 样例区 - 样例镇 - 样例路",
    ]
    calls = []
    found = {"上海闵行浦江浦秀路598弄": "121.51,31.07", "上海华岑佳苑": "121.18,31.15"}

    async def call_tool(name, arguments):
        assert name == "maps_geo"
        address = arguments["address"]
        calls.append(address)
        matches = [{"location": found[address]}] if address in found else []
        return {"content": [], "structuredContent": {"geocodes": matches}}

    provider = amap_mcp(call_tool)
    items = [
        MapListingInput(id=str(i), city="上海", title=f"样例 {i}", address=address)
        for i, address in enumerate(addresses)
    ]
    result = await provider.resolve_map(items, None)

    assert [
        point.coords.model_dump() if point.coords else None for point in result.items
    ] == [
        {"lng": 121.51, "lat": 31.07},
        {"lng": 121.18, "lat": 31.15},
        None,
    ]
    assert calls.index("上海" + addresses[0]) < calls.index("上海闵行浦江浦秀路598弄")
    calls.clear()
    cached = await provider.resolve_map(items[:2], None)
    assert cached.items == result.items[:2]
    assert calls == []


@pytest.mark.anyio
async def test_demo_map_resolve_and_workplace_extraction():
    from app.agent.policy import extract_workplace_destination
    from app.rental.commute import MapListingInput

    assert (
        extract_workplace_destination("我在阿里巴巴西溪园区上班，找4000以内一居")
        == "阿里巴巴西溪园区"
    )
    assert extract_workplace_destination("公司在张江高科附近，预算5000") == "张江高科"
    assert extract_workplace_destination("通勤到杭州东站") == "杭州东站"

    result = await maps.DemoMap().resolve_map(
        [
            MapListingInput(
                id="l1",
                title="滨江西兴一居",
                city="杭州",
                district="滨江区",
                address="西兴地铁站",
                monthly_rent_cny=3300,
                source_name="安居客",
            )
        ],
        Place(city="杭州", address="杭州东站"),
    )
    assert result.mode == "demo"
    assert result.destination is not None and result.destination.coords is not None
    assert len(result.items) == 1
    pt = result.items[0]
    assert pt.coords is not None
    assert (
        pt.straight_distance_meters is not None and pt.straight_distance_meters > 1000
    )
    assert pt.duration_seconds == 42 * 60
