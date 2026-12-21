import asyncio
import json
import logging
import re
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from contextvars import ContextVar
from functools import lru_cache, partial
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import BoundedSemaphore, Lock
from time import perf_counter
from typing import Literal
from urllib.parse import quote_plus

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import McpError
from mcp.types import INTERNAL_ERROR, TextContent
from pydantic import BaseModel, Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.rental.commute import (
    Commute,
    Coordinates,
    CoordPrecision,
    DestinationDistrictResolution,
    GeocodeResult,
    MapDestinationPoint,
    MapListingInput,
    MapListingPoint,
    MapProvider,
    MapResolveResult,
    Place,
    haversine_meters,
)
from app.rental.districts import (
    extract_district_from_text,
    list_city_districts,
    match_landmark_district,
    normalize_district,
    ordered_adjacent_districts,
)

logger = logging.getLogger(__name__)
AMAP_ENDPOINT = "https://mcp.amap.com/mcp"
AMAP_TOOLS = ("maps_geo", "maps_direction_transit_integrated")
DEMO_ESTIMATES = {("杭州", "西兴地铁站", "杭州", "杭州东站"): 42 * 60}
MAX_TRANSIT_ITEMS = 8
GEOCODE_CACHE_LIMIT = 2000
TRANSIENT_AMAP_ERROR = re.compile(
    r"\b429\b|\bqps\b|qps_|too many requests|rate[ _-]?limit"
    r"|(?:gateway[ _]?)?timeout|temporarily[ _]unavailable|access_too_frequent|限流|频率",
    re.IGNORECASE,
)
AmapCall = Callable[[str, dict[str, str]], Awaitable[dict]]
_probing_amap = ContextVar("probing_amap", default=False)

# GCJ-02 reference coordinates for local demo/fallback positioning (clearly marked as demo).
DEMO_LANDMARKS: dict[str, dict[str, tuple[float, float]]] = {
    "杭州": {
        "杭州东站": (120.2126, 30.2909),
        "西兴地铁站": (120.2165, 30.2072),
        "西兴": (120.2165, 30.2072),
        "阿里巴巴西溪园区": (120.0262, 30.2797),
        "未来科技城": (120.0088, 30.2816),
        "仓前": (120.0021, 30.2784),
        "滨江": (120.2119, 30.2084),
        "钱江世纪城": (120.2442, 30.2435),
        "钱江新城": (120.2131, 30.2512),
        "奥体": (120.2339, 30.2314),
        "武林广场": (120.1636, 30.2713),
        "西湖": (120.1489, 30.2591),
        "文三路": (120.1322, 30.2768),
        "城西银泰": (120.1112, 30.3017),
        "大江东": (120.4918, 30.2683),
        "下沙": (120.3435, 30.3121),
        "萧山": (120.2645, 30.1851),
        "余杭": (120.0046, 30.2756),
        "拱墅": (120.1419, 30.3193),
        "上城": (120.1693, 30.2426),
        "临平": (120.2991, 30.4193),
    },
    "上海": {
        "张江": (121.5924, 31.2039),
        "张江高科": (121.5877, 31.2018),
        "陆家嘴": (121.4998, 31.2397),
        "人民广场": (121.4737, 31.2304),
        "静安寺": (121.4459, 31.2236),
        "徐家汇": (121.4365, 31.1956),
        "漕河泾": (121.4021, 31.1704),
        "莘庄": (121.3853, 31.1112),
        "虹桥": (121.3204, 31.1942),
        "五角场": (121.5142, 31.3005),
        "浦东": (121.5447, 31.2225),
        "闵行": (121.3816, 31.1129),
        "徐汇": (121.4365, 31.1885),
        "静安": (121.4474, 31.2279),
        "长宁": (121.4246, 31.2204),
        "杨浦": (121.5260, 31.2595),
        "普陀": (121.3956, 31.2495),
        "宝山": (121.4891, 31.4045),
        "松江": (121.2277, 31.0322),
    },
    "北京": {
        "西二旗": (116.3062, 40.0532),
        "中关村": (116.3168, 39.9834),
        "望京": (116.4706, 39.9968),
        "国贸": (116.4618, 39.9087),
        "亦庄": (116.5060, 39.7960),
        "上地": (116.3106, 40.0326),
        "东直门": (116.4342, 39.9417),
        "海淀": (116.2981, 39.9593),
        "朝阳": (116.4436, 39.9219),
        "丰台": (116.2869, 39.8586),
        "东城": (116.4160, 39.9288),
        "西城": (116.3659, 39.9125),
        "昌平": (116.2312, 40.2207),
        "通州": (116.6571, 39.9096),
        "大兴": (116.3414, 39.7269),
    },
    "深圳": {
        "科技园": (113.9499, 22.5416),
        "高新园": (113.9532, 22.5404),
        "后海": (113.9429, 22.5177),
        "福田": (114.0550, 22.5215),
        "南山": (113.9304, 22.5333),
        "宝安": (113.8831, 22.5533),
        "龙华": (114.0449, 22.6967),
        "龙岗": (114.2469, 22.7209),
        "罗湖": (114.1317, 22.5484),
    },
    "广州": {
        "珠江新城": (113.3212, 23.1193),
        "琶洲": (113.3676, 23.1004),
        "天河": (113.3614, 23.1246),
        "海珠": (113.3174, 23.0837),
        "越秀": (113.2668, 23.1289),
        "白云": (113.2732, 23.1579),
        "番禺": (113.3842, 22.9377),
        "黄埔": (113.4597, 23.1064),
    },
    "成都": {
        "天府软件园": (104.0695, 30.5476),
        "高新": (104.0658, 30.5702),
        "金融城": (104.0751, 30.5789),
        "武侯": (104.0430, 30.6423),
        "锦江": (104.0835, 30.6562),
        "青羊": (104.0615, 30.6739),
        "成华": (104.1019, 30.6603),
        "天府新区": (104.0762, 30.4648),
    },
    "武汉": {
        "光谷": (114.4139, 30.5067),
        "洪山": (114.3438, 30.5000),
        "武昌": (114.3158, 30.5539),
        "江汉": (114.2709, 30.6015),
        "汉阳": (114.2185, 30.5539),
        "江岸": (114.3094, 30.6001),
    },
    "南京": {
        "软件大道": (118.7745, 31.9781),
        "河西": (118.7316, 32.0046),
        "建邺": (118.7316, 32.0046),
        "雨花台": (118.7788, 31.9920),
        "鼓楼": (118.7697, 32.0663),
        "玄武": (118.7978, 32.0486),
        "江宁": (118.8400, 31.9526),
    },
    "苏州": {
        "工业园区": (120.7200, 31.3204),
        "金鸡湖": (120.7038, 31.3125),
        "姑苏": (120.6196, 31.3179),
        "高新": (120.5523, 31.3094),
        "吴中": (120.6321, 31.2623),
        "相城": (120.6424, 31.3689),
    },
    "天津": {
        "滨海": (117.6980, 39.0267),
        "和平": (117.2146, 39.1172),
        "南开": (117.1507, 39.1382),
        "河西": (117.2233, 39.1096),
        "河东": (117.2516, 39.1283),
    },
    "重庆": {
        "观音桥": (106.5313, 29.5750),
        "解放碑": (106.5770, 29.5572),
        "渝北": (106.6312, 29.7181),
        "江北": (106.5743, 29.6066),
        "渝中": (106.5690, 29.5528),
        "南岸": (106.6444, 29.5009),
    },
    "西安": {
        "高新": (108.8855, 34.2225),
        "软件新城": (108.8453, 34.2121),
        "雁塔": (108.9487, 34.2225),
        "曲江": (108.9725, 34.2051),
        "碑林": (108.9343, 34.2306),
        "未央": (108.9468, 34.2929),
    },
}

CITY_CENTERS: dict[str, tuple[float, float]] = {
    "杭州": (120.1551, 30.2741),
    "上海": (121.4737, 31.2304),
    "北京": (116.4074, 39.9042),
    "深圳": (114.0579, 22.5431),
    "广州": (113.2644, 23.1291),
    "成都": (104.0665, 30.5723),
    "武汉": (114.3054, 30.5931),
    "南京": (118.7969, 32.0603),
    "苏州": (120.5853, 31.2989),
    "天津": (117.2010, 39.0842),
    "重庆": (106.5516, 29.5630),
    "西安": (108.9398, 34.3416),
}


def _allow_dependency_log(_: logging.LogRecord) -> bool:
    # SDK diagnostics can include remote messages or credentials echoed by the server.
    return not _probing_amap.get()


for _dependency_logger in (
    "client",
    "mcp.client.streamable_http",
    "httpx",
    "httpcore.connection",
    "httpcore.http11",
    "httpcore.http2",
    "httpcore.proxy",
    "httpcore.socks",
):
    logging.getLogger(_dependency_logger).addFilter(_allow_dependency_log)


class MapSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RENT_MAP_",
        env_file=".env",
        extra="ignore",
        hide_input_in_errors=True,
    )

    provider: Literal["demo", "amap"] = "demo"
    amap_key: SecretStr | None = None
    geocode_cache_path: str = "../.local/geocode_cache.json"
    retry_delay_seconds: float = Field(default=0.3, ge=0, le=3)

    @property
    def amap_configured(self) -> bool:
        return self.provider == "amap" and bool(self.amap_key)


class _GeocodeCache:
    """Thread-safe geocode cache with optional JSON persistence."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._lock = Lock()
        self._entries: dict[str, GeocodeResult] = {}
        if path is not None:
            self._load()

    @staticmethod
    def _key(place: Place) -> str:
        return f"{place.city.strip()}|{place.address.strip()}"

    def _load(self) -> None:
        if self._path is None or not self._path.is_file():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        for key, entry in raw.items():
            city, _, _ = key.partition("|")
            if isinstance(entry, list) and len(entry) == 2:
                entry = {"lng": entry[0], "lat": entry[1]}
            if not isinstance(entry, dict):
                continue
            district = entry.get("district")
            try:
                self._entries[key] = GeocodeResult.model_validate(
                    {
                        "coords": {"lng": entry.get("lng"), "lat": entry.get("lat")},
                        "district": normalize_district(city, district)
                        if isinstance(district, str)
                        else None,
                        "precision": entry.get("precision", "exact"),
                    }
                )
            except ValidationError:
                continue

    def _save_unlocked(self) -> None:
        if self._path is None:
            return
        tmp = None
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                key: {
                    "lng": entry.coords.lng,
                    "lat": entry.coords.lat,
                    "district": entry.district,
                    "precision": entry.precision,
                }
                for key, entry in self._entries.items()
            }
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self._path.parent, delete=False
            ) as stream:
                tmp = Path(stream.name)
                json.dump(payload, stream, ensure_ascii=False)
            tmp.replace(self._path)
        except OSError:
            if tmp is not None:
                with suppress(OSError):
                    tmp.unlink(missing_ok=True)

    def get(self, place: Place) -> GeocodeResult | None:
        with self._lock:
            return self._entries.get(self._key(place))

    def set(self, place: Place, result: GeocodeResult) -> GeocodeResult:
        key = self._key(place)
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                district = result.district or existing.district
                if (
                    existing.precision == "exact"
                    and result.precision == "district_approx"
                ):
                    result = existing
                result = result.model_copy(update={"district": district})
            elif len(self._entries) >= GEOCODE_CACHE_LIMIT:
                oldest = next(iter(self._entries))
                del self._entries[oldest]
            if result != existing:
                self._entries[key] = result
                self._save_unlocked()
            return result


class AmapProbeResult(BaseModel):
    status: Literal["ok", "demo_fallback", "unconfigured", "error"]
    mode: Literal["amap", "demo"]
    latency_ms: int = 0
    discovered_tools: list[str] = Field(default_factory=list)
    message: str


async def probe_amap_mcp() -> AmapProbeResult:
    settings = MapSettings()
    if settings.provider == "demo":
        return AmapProbeResult(
            status="demo_fallback",
            mode="demo",
            message="当前为本地演示通勤估算模式。如需启用高德地图 MCP，请在 backend/.env 设置 RENT_MAP_PROVIDER=amap 并填写 RENT_MAP_AMAP_KEY。",
        )
    key = settings.amap_key
    if not key:
        return AmapProbeResult(
            status="unconfigured",
            mode="amap",
            message="已选择高德模式，但尚未配置 RENT_MAP_AMAP_KEY。",
        )

    started = perf_counter()
    probe_token = _probing_amap.set(True)
    try:
        async with (
            asyncio.timeout(6),
            httpx.AsyncClient(transport=AmapKeyTransport(key), timeout=6) as http,
            streamable_http_client(AMAP_ENDPOINT, http_client=http) as (read, write, _),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            listed = await session.list_tools()
        secret = key.get_secret_value()
        encoded_secret = quote_plus(secret)
        names = sorted(
            tool.name
            for tool in listed.tools
            if secret not in tool.name and encoded_secret not in tool.name
        )
        return AmapProbeResult(
            status="ok",
            mode="amap",
            latency_ms=round((perf_counter() - started) * 1000),
            discovered_tools=names[:20],
            message=f"高德地图 MCP 连接正常，发现 {len(names)} 个工具。",
        )
    except Exception:
        return AmapProbeResult(
            status="error",
            mode="amap",
            latency_ms=round((perf_counter() - started) * 1000),
            message="高德地图 MCP 探测失败，请检查网络或高德 Web 服务 Key 配置。",
        )
    finally:
        _probing_amap.reset(probe_token)


def _deterministic_jitter(
    seed: str, span_lng: float = 0.012, span_lat: float = 0.009
) -> tuple[float, float]:
    digest = sha256(seed.encode("utf-8")).hexdigest()
    lng_raw = int(digest[:6], 16) / 0xFFFFFF
    lat_raw = int(digest[6:12], 16) / 0xFFFFFF
    return (lng_raw - 0.5) * span_lng, (lat_raw - 0.5) * span_lat


def _demo_coords(
    city: str,
    text: str,
    *,
    seed: str,
    jitter_on_approx: bool = True,
) -> tuple[Coordinates | None, CoordPrecision | None]:
    landmarks = DEMO_LANDMARKS.get(city, {})
    for name in sorted(landmarks, key=len, reverse=True):
        if name in text:
            lng, lat = landmarks[name]
            is_district = len(name) <= 2 or name.endswith(("区", "新区"))
            if is_district and jitter_on_approx:
                dlng, dlat = _deterministic_jitter(seed)
                return Coordinates(
                    lng=round(lng + dlng, 6), lat=round(lat + dlat, 6)
                ), "district_approx"
            if jitter_on_approx:
                dlng, dlat = _deterministic_jitter(seed, 0.004, 0.003)
                return Coordinates(
                    lng=round(lng + dlng, 6), lat=round(lat + dlat, 6)
                ), "district_approx"
            return Coordinates(lng=lng, lat=lat), "district_approx"
    center = CITY_CENTERS.get(city)
    if center is None:
        return None, None
    lng, lat = center
    if jitter_on_approx:
        dlng, dlat = _deterministic_jitter(seed, 0.025, 0.018)
        return Coordinates(
            lng=round(lng + dlng, 6), lat=round(lat + dlat, 6)
        ), "district_approx"
    return Coordinates(lng=lng, lat=lat), "district_approx"


class DemoMap:
    async def transit(
        self, origins: set[Place], destination: Place
    ) -> dict[Place, Commute]:
        estimates = {}
        for origin in origins:
            duration = DEMO_ESTIMATES.get(
                (origin.city, origin.address, destination.city, destination.address)
            )
            estimates[origin] = Commute(
                status="route_not_found" if duration is None else "estimated",
                source="demo",
                duration_seconds=duration,
            )
        return estimates

    async def resolve_map(
        self, items: list[MapListingInput], destination: Place | None
    ) -> MapResolveResult:
        dest_point: MapDestinationPoint | None = None
        if destination is not None:
            d_coords, d_prec = _demo_coords(
                destination.city,
                destination.address,
                seed=f"dest:{destination.city}:{destination.address}",
                jitter_on_approx=False,
            )
            dest_point = MapDestinationPoint(
                city=destination.city,
                address=destination.address,
                coords=d_coords,
                precision=d_prec,
            )

        points: list[MapListingPoint] = []
        for item in items:
            lookup_text = " ".join(
                part for part in (item.address, item.district, item.title) if part
            )
            coords, precision = _demo_coords(
                item.city, lookup_text, seed=f"{item.id}:{lookup_text}"
            )
            straight = (
                haversine_meters(coords, dest_point.coords)
                if coords is not None
                and dest_point is not None
                and dest_point.coords is not None
                else None
            )
            duration = None
            status = "not_requested"
            if destination is not None:
                if item.address:
                    duration = DEMO_ESTIMATES.get(
                        (item.city, item.address, destination.city, destination.address)
                    )
                    status = "estimated" if duration is not None else "route_not_found"
                else:
                    status = "missing_origin"
            points.append(
                MapListingPoint(
                    id=item.id,
                    title=item.title,
                    city=item.city,
                    district=item.district,
                    address=item.address,
                    monthly_rent_cny=item.monthly_rent_cny,
                    source_name=item.source_name,
                    coords=coords,
                    precision=precision,
                    straight_distance_meters=straight,
                    duration_seconds=duration,
                    commute_status=status,
                    source="demo",
                )
            )
        return MapResolveResult(mode="demo", destination=dest_point, items=points)


class MapLookupError(Exception):
    def __init__(self, *, transient: bool = False) -> None:
        super().__init__()
        self.transient = transient


class AmapKeyTransport(httpx.AsyncHTTPTransport):
    def __init__(self, key: SecretStr) -> None:
        super().__init__(retries=1)
        self.key = key

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        # Add the query credential below HTTPX's request logging and MCP's error reporting.
        signed = httpx.Request(
            request.method,
            request.url.copy_merge_params({"key": self.key.get_secret_value()}),
            headers=request.headers,
            stream=request.stream,
            extensions=request.extensions,
        )
        try:
            return await super().handle_async_request(signed)
        except httpx.RequestError as error:
            error.request = request
            raise


async def call_amap(
    session: ClientSession, name: str, arguments: dict[str, str]
) -> dict:
    result = await session.call_tool(name, arguments)
    text = next(
        (part.text for part in result.content if isinstance(part, TextContent)), ""
    )
    payload = result.structuredContent
    if result.isError:
        raise MapLookupError(
            transient=bool(TRANSIENT_AMAP_ERROR.search(f"{text} {payload}"))
        )
    if payload is None:
        try:
            payload = json.loads(text)
        except ValueError:
            raise MapLookupError(
                transient=bool(TRANSIENT_AMAP_ERROR.search(text))
            ) from None
    if not isinstance(payload, dict) or payload.get("status") not in (None, 1, "1"):
        raise MapLookupError(transient=bool(TRANSIENT_AMAP_ERROR.search(str(payload))))
    return payload


def _parse_location_coords(location: str) -> Coordinates | None:
    try:
        lng, lat = map(float, location.split(","))
    except ValueError:
        return None
    if -180 <= lng <= 180 and -90 <= lat <= 90:
        return Coordinates(lng=lng, lat=lat)
    return None


def normalize_address_candidates(address: str) -> list[str]:
    cleaned = re.sub(r"\([^()]*\)|（[^（）]*）", "", address).strip()
    parts = re.split(r"\s+[-－–—]\s+", cleaned)
    if len(parts) == 1:
        return [cleaned] if cleaned and cleaned != address else []
    prefix = parts[0].rsplit(maxsplit=1)
    road = "".join([prefix[-1], *parts[1:]]).replace(" ", "")
    candidates = [road, prefix[0]] if len(prefix) == 2 else [road]
    return [item for item in dict.fromkeys(candidates) if item and item != address]


async def _lookup_geocode(call: AmapCall, place: Place) -> GeocodeResult | None:
    address = (
        place.address
        if place.address.startswith(place.city)
        else place.city + place.address
    )
    payload = await call("maps_geo", {"address": address, "city": place.city})
    matches = (
        payload.get("results")
        if "results" in payload
        else payload.get("return", payload.get("geocodes"))
    )
    if not isinstance(matches, list):
        raise MapLookupError
    if not matches or not isinstance(matches[0], dict):
        return None
    match = matches[0]
    location = match.get("location")
    if (
        not isinstance(location, str)
        or (coords := _parse_location_coords(location)) is None
    ):
        return None
    district = match.get("district")
    matched_city = match.get("city")
    if not isinstance(district, str) or (
        isinstance(matched_city, str)
        and matched_city.strip()
        and matched_city.strip().removesuffix("市")
        != place.city.strip().removesuffix("市")
    ):
        district = None
    else:
        district = normalize_district(place.city, district)
    coarse = match.get("level") in ("省", "市", "区县", "乡镇")
    return GeocodeResult(
        coords=coords,
        district=district,
        precision="district_approx" if coarse else "exact",
    )


def _geocode_matches(result: GeocodeResult | None, *, require_district: bool) -> bool:
    if result is None:
        return False
    if require_district:
        return result.district is not None
    return result.precision == "exact"


async def _geocode_result(
    call: AmapCall, place: Place, *, cache: _GeocodeCache, require_district: bool
) -> GeocodeResult | None:
    cached = cache.get(place)
    if _geocode_matches(cached, require_district=require_district):
        return cached
    fallback = cached
    for address in (place.address, *normalize_address_candidates(place.address)):
        result = await _lookup_geocode(call, Place(city=place.city, address=address))
        if result is None:
            continue
        if _geocode_matches(result, require_district=require_district):
            return cache.set(place, result)
        if fallback is None and (
            result.district is not None or result.precision == "exact"
        ):
            fallback = result
    if fallback is not None and fallback is not cached:
        cache.set(place, fallback)
    return None


async def geocode(call: AmapCall, place: Place, *, cache: _GeocodeCache) -> str | None:
    result = await _geocode_result(call, place, cache=cache, require_district=False)
    if result is None:
        return None
    return f"{result.coords.lng},{result.coords.lat}"


def _parse_positive_int(value: object) -> int | None:
    if type(value) is int or type(value) is str:
        digits = str(value)
        if digits.isdecimal() and len(digits) <= 9:
            return int(digits)
    return None


async def _transit_metrics(
    call: AmapCall,
    origin: Place,
    destination: Place,
    start: str,
    endpoint: str,
) -> tuple[Commute, int | None]:
    payload = await call(
        "maps_direction_transit_integrated",
        {
            "origin": start,
            "destination": endpoint,
            "city": origin.city,
            "cityd": destination.city,
        },
    )
    route = payload.get("route")
    if not isinstance(route, dict):
        route = payload
    transits = route.get("transits") if isinstance(route, dict) else None
    if transits == [] or (transits is None and payload.get("count") in (0, "0")):
        return Commute(status="route_not_found", source="amap"), None
    if not isinstance(transits, list):
        raise MapLookupError

    route_distance = _parse_positive_int(route.get("distance")) or _parse_positive_int(
        payload.get("distance")
    )
    candidates: list[tuple[int, int | None]] = []
    for transit in transits:
        if not isinstance(transit, dict):
            continue
        duration = _parse_positive_int(transit.get("duration"))
        if duration is not None:
            dist = _parse_positive_int(transit.get("distance")) or route_distance
            candidates.append((duration, dist))
    if not candidates:
        raise MapLookupError
    best_duration, best_distance = min(candidates, key=lambda pair: pair[0])
    return (
        Commute(status="estimated", source="amap", duration_seconds=best_duration),
        best_distance,
    )


async def plan_transit(
    call: AmapCall,
    origin: Place,
    destination: Place,
    endpoint: str,
    *,
    cache: _GeocodeCache,
) -> Commute:
    try:
        start = await geocode(call, origin, cache=cache)
        if start is None:
            return Commute(status="origin_not_found", source="amap")
        commute, _ = await _transit_metrics(call, origin, destination, start, endpoint)
        return commute
    except (McpError, MapLookupError):
        return Commute(status="service_unavailable", source="amap")


class Amap:
    def __init__(
        self,
        key: SecretStr | None,
        *,
        cache_path: Path | None = None,
        retry_delay_seconds: float = 0.3,
    ) -> None:
        self.key = key
        self._cache = _GeocodeCache(cache_path)
        self._retry_delay_seconds = retry_delay_seconds
        # Agent searches may share this provider across threads with separate event loops.
        self._tool_slots = BoundedSemaphore(2)

    async def _call(
        self, session: ClientSession, name: str, arguments: dict[str, str]
    ) -> dict:
        for attempt in range(2):
            while not self._tool_slots.acquire(blocking=False):
                await asyncio.sleep(0.025)
            try:
                return await call_amap(session, name, arguments)
            except McpError as error:
                if attempt or not (
                    error.error.code in (429, -32001, INTERNAL_ERROR)
                    or TRANSIENT_AMAP_ERROR.search(error.error.message)
                ):
                    raise
            except MapLookupError as error:
                if attempt or not error.transient:
                    raise
            finally:
                self._tool_slots.release()
            await asyncio.sleep(self._retry_delay_seconds)
        raise AssertionError("Amap tool retry did not return or raise")

    @asynccontextmanager
    async def _connect(
        self, key: SecretStr, *, timeout: int
    ) -> AsyncGenerator[AmapCall]:
        async with (
            asyncio.timeout(timeout),
            httpx.AsyncClient(transport=AmapKeyTransport(key), timeout=10) as http,
            streamable_http_client(AMAP_ENDPOINT, http_client=http) as (read, write, _),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            yield partial(self._call, session)

    def cached_geocode(self, place: Place) -> GeocodeResult | None:
        """Read a geocode from the local cache without contacting Amap."""
        return self._cache.get(place)

    async def geocode(
        self, place: Place, *, require_district: bool = False
    ) -> GeocodeResult | None:
        """Look up a place, optionally backfilling a district from coarse responses."""
        if not self.key or not self.key.get_secret_value():
            return None
        cached = self.cached_geocode(place)
        if _geocode_matches(cached, require_district=require_district):
            return cached
        try:
            async with self._connect(self.key, timeout=15) as call:
                return await _geocode_result(
                    call, place, cache=self._cache, require_district=require_district
                )
        except (
            McpError,
            MapLookupError,
            httpx.HTTPError,
            TimeoutError,
            OSError,
            ExceptionGroup,
        ):
            logger.warning("Amap MCP geocode request failed")
            return None

    async def transit(
        self, origins: set[Place], destination: Place
    ) -> dict[Place, Commute]:
        if not self.key or not self.key.get_secret_value():
            return {
                origin: Commute(status="service_unavailable", source="amap")
                for origin in origins
            }
        try:
            async with self._connect(self.key, timeout=15) as call:
                endpoint = await geocode(call, destination, cache=self._cache)
                if endpoint is None:
                    return {
                        origin: Commute(status="destination_not_found", source="amap")
                        for origin in origins
                    }
                return dict(
                    zip(
                        origins,
                        await asyncio.gather(
                            *(
                                plan_transit(
                                    call,
                                    origin,
                                    destination,
                                    endpoint,
                                    cache=self._cache,
                                )
                                for origin in origins
                            )
                        ),
                        strict=True,
                    )
                )
        except (
            McpError,
            MapLookupError,
            httpx.HTTPError,
            TimeoutError,
            OSError,
            ExceptionGroup,
        ):
            logger.warning("Amap MCP commute request failed")
            return {
                origin: Commute(status="service_unavailable", source="amap")
                for origin in origins
            }

    async def resolve_map(
        self, items: list[MapListingInput], destination: Place | None
    ) -> MapResolveResult:
        if not self.key or not self.key.get_secret_value():
            return MapResolveResult(
                mode="amap",
                destination=(
                    MapDestinationPoint(
                        city=destination.city, address=destination.address
                    )
                    if destination
                    else None
                ),
                items=[
                    MapListingPoint(
                        id=item.id,
                        title=item.title,
                        city=item.city,
                        district=item.district,
                        address=item.address,
                        monthly_rent_cny=item.monthly_rent_cny,
                        source_name=item.source_name,
                        commute_status=(
                            "service_unavailable" if destination else "not_requested"
                        ),
                        source="amap",
                    )
                    for item in items
                ],
            )

        dest_point = (
            MapDestinationPoint(city=destination.city, address=destination.address)
            if destination
            else None
        )
        try:
            async with self._connect(self.key, timeout=25) as call:
                endpoint_str: str | None = None
                dest_coords: Coordinates | None = None
                if destination is not None:
                    try:
                        endpoint_str = await geocode(
                            call, destination, cache=self._cache
                        )
                        if endpoint_str:
                            dest_coords = _parse_location_coords(endpoint_str)
                            if dest_point is not None and dest_coords is not None:
                                dest_point.coords = dest_coords
                                dest_point.precision = "exact"
                    except (McpError, MapLookupError):
                        endpoint_str = None

                async def resolve_item(
                    idx: int, item: MapListingInput
                ) -> MapListingPoint:
                    raw_addr = (item.address or "").strip() or (
                        f"{item.district or ''} {item.title}".strip()
                    )
                    if not raw_addr:
                        return MapListingPoint(
                            id=item.id,
                            title=item.title,
                            city=item.city,
                            district=item.district,
                            address=item.address,
                            monthly_rent_cny=item.monthly_rent_cny,
                            source_name=item.source_name,
                            commute_status=(
                                "missing_origin" if destination else "not_requested"
                            ),
                            source="amap",
                        )
                    origin = Place(city=item.city, address=raw_addr)
                    try:
                        start_str = await geocode(call, origin, cache=self._cache)
                    except (McpError, MapLookupError):
                        start_str = None
                    origin_coords = (
                        _parse_location_coords(start_str) if start_str else None
                    )
                    straight = (
                        haversine_meters(origin_coords, dest_coords)
                        if origin_coords is not None and dest_coords is not None
                        else None
                    )
                    duration: int | None = None
                    transit_dist: int | None = None
                    status = "not_requested"
                    if destination is not None:
                        if endpoint_str is None:
                            status = "destination_not_found"
                        elif start_str is None:
                            status = "origin_not_found"
                        elif idx < MAX_TRANSIT_ITEMS:
                            try:
                                commute, transit_dist = await _transit_metrics(
                                    call,
                                    origin,
                                    destination,
                                    start_str,
                                    endpoint_str,
                                )
                                status = commute.status
                                duration = commute.duration_seconds
                            except (McpError, MapLookupError):
                                status = "service_unavailable"
                        else:
                            status = "not_requested"
                    return MapListingPoint(
                        id=item.id,
                        title=item.title,
                        city=item.city,
                        district=item.district,
                        address=item.address,
                        monthly_rent_cny=item.monthly_rent_cny,
                        source_name=item.source_name,
                        coords=origin_coords,
                        precision="exact" if origin_coords is not None else None,
                        straight_distance_meters=straight,
                        transit_distance_meters=transit_dist,
                        duration_seconds=duration,
                        commute_status=status,
                        source="amap",
                    )

                points = await asyncio.gather(
                    *(resolve_item(idx, item) for idx, item in enumerate(items))
                )
                return MapResolveResult(
                    mode="amap", destination=dest_point, items=list(points)
                )
        except (
            McpError,
            MapLookupError,
            httpx.HTTPError,
            TimeoutError,
            OSError,
            ExceptionGroup,
        ):
            logger.warning("Amap MCP map resolve failed")
            return MapResolveResult(
                mode="amap",
                destination=dest_point,
                items=[
                    MapListingPoint(
                        id=item.id,
                        title=item.title,
                        city=item.city,
                        district=item.district,
                        address=item.address,
                        monthly_rent_cny=item.monthly_rent_cny,
                        source_name=item.source_name,
                        commute_status=(
                            "service_unavailable" if destination else "not_requested"
                        ),
                        source="amap",
                    )
                    for item in items
                ],
            )


def resolve_map_sync(
    items: list[MapListingInput],
    destination: Place | None,
    provider: MapProvider | None = None,
) -> MapResolveResult:
    active = provider or get_map_provider()
    return asyncio.run(active.resolve_map(items, destination))


@lru_cache
def get_map_provider() -> MapProvider:
    settings = MapSettings()
    if settings.provider == "amap":
        cache_path = Path(settings.geocode_cache_path).expanduser()
        return Amap(
            settings.amap_key,
            cache_path=cache_path,
            retry_delay_seconds=settings.retry_delay_seconds,
        )
    return DemoMap()


async def resolve_destination_district(
    city: str, destination: str, *, provider: MapProvider | None = None
) -> DestinationDistrictResolution:
    """Resolve a destination using explicit districts, known landmarks, then Amap."""
    city = city.strip().removesuffix("市")
    destination = destination.strip()
    available = list_city_districts(city)
    district = extract_district_from_text(city, destination)
    source: Literal["text", "landmark", "amap"] = "text"
    coords = None
    precision = None
    if district is None:
        district = match_landmark_district(city, destination)
        source = "landmark"
    if available and destination:
        active = provider if provider is not None else get_map_provider()
        if isinstance(active, Amap):
            with suppress(ValidationError):
                place = Place(city=city, address=destination)
                if district is None:
                    result = await active.geocode(place, require_district=True)
                    if result is not None:
                        district = result.district
                        coords = result.coords
                        precision = result.precision
                        source = "amap"
                elif (cached := active.cached_geocode(place)) and (
                    cached.precision == "exact"
                ):
                    coords = cached.coords
                    precision = cached.precision
    if district is None:
        return DestinationDistrictResolution(
            status="unresolved",
            city=city,
            destination=destination,
            source="unresolved",
            available_districts=list(available),
        )
    return DestinationDistrictResolution(
        status="resolved",
        city=city,
        destination=destination,
        district=district,
        source=source,
        coords=coords,
        precision=precision,
        adjacent_districts=ordered_adjacent_districts(
            city, district, origin_coords=coords if precision == "exact" else None
        ),
    )
