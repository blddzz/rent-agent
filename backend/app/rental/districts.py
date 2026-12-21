"""Deterministic administrative district queries for the supported rental cities."""

import re

from app.rental._district_data import DISTRICT_REFERENCE, LANDMARK_NAMES
from app.rental.commute import Coordinates, haversine_meters

DISTRICT_CENTERS = {
    city: {
        district: Coordinates(lng=lng, lat=lat)
        for district, (lng, lat, _) in reference.items()
    }
    for city, reference in DISTRICT_REFERENCE.items()
}

LANDMARK_DISTRICTS = {
    city: {
        name: district for district, names in grouped.items() for name in names.split()
    }
    for city, grouped in LANDMARK_NAMES.items()
}


def _build_adjacency() -> dict[str, dict[str, set[str]]]:
    graph = {}
    for city, reference in DISTRICT_REFERENCE.items():
        edges: dict[str, set[str]] = {district: set() for district in reference}
        for district, (_, _, neighbors) in reference.items():
            for neighbor in neighbors.split():
                edges[district].add(neighbor)
                edges[neighbor].add(district)
        graph[city] = edges
    return graph


_ADJACENCY = _build_adjacency()
_DISTRICT_SUFFIX = re.compile(r"(?:土家族苗族自治县|苗族土家族自治县|新区|区|县|市)$")
_CITY_PREFIX = re.compile(
    r"^(?:[\u4e00-\u9fff]+?(?:省|自治区))?"
    r"((?:(?![区县])[\u4e00-\u9fff]){2,7}?)市"
)
_ADDRESS_SEPARATOR = re.compile(r"[\s,，、/;；()（）:：-]+")
_AREA_SUFFIX = re.compile(r"(?:附近|周边|一带)$")
_DEMO_AREA_NAMES = {"亦庄", "虹桥", "高新", "天府新区", "光谷", "工业园区", "渝北"}
_DISTRICT_NAMES = {
    city: {
        name: district
        for district in districts
        for name in (district, _DISTRICT_SUFFIX.sub("", district))
    }
    for city, districts in DISTRICT_CENTERS.items()
}
# All of the former Jiangbei district was transferred. The former Yubei was split.
_DISTRICT_NAMES["重庆"].update({"江北区": "两江新区", "江北": "两江新区"})


def _city_key(city: str) -> str:
    return city.strip().removesuffix("市")


def _local_text(city: str, text: str) -> str:
    text = text.strip()
    if prefix := _CITY_PREFIX.match(text):
        if prefix[1] == city:
            return text[prefix.end() :].strip()
        if f"{prefix[1].removeprefix(city)}市" not in DISTRICT_CENTERS.get(city, {}):
            return ""
    return text


def normalize_district(city: str, text: str) -> str | None:
    """Normalize a district label, including a standalone short name."""
    city = _city_key(city)
    label = _local_text(city, text).removeprefix(city).strip()
    return _DISTRICT_NAMES.get(city, {}).get(label)


def list_city_districts(city: str) -> tuple[str, ...]:
    """List county-level districts, counties and cities selectable in this city."""
    return tuple(DISTRICT_CENTERS.get(_city_key(city), {}))


def _area_tokens(city: str, text: str) -> set[str]:
    return {
        _AREA_SUFFIX.sub("", part.removeprefix(city))
        for part in _ADDRESS_SEPARATOR.split(text)
    }


def _explicit_districts(city: str, text: str) -> set[str]:
    tokens = _area_tokens(city, text)
    return {
        district
        for name, district in _DISTRICT_NAMES.get(city, {}).items()
        if name in tokens or (name.endswith(("区", "县", "市")) and name in text)
    }


def extract_district_from_text(city: str, text: str) -> str | None:
    """Find one explicit district, allowing short names as standalone tokens."""
    city = _city_key(city)
    matches = _explicit_districts(city, _local_text(city, text))
    return next(iter(matches)) if len(matches) == 1 else None


def match_landmark_district(city: str, text: str) -> str | None:
    """Match known landmarks, favoring specific names over embedded short names."""
    city = _city_key(city)
    text = _local_text(city, text)
    tokens = _area_tokens(city, text)
    district_names = _DISTRICT_NAMES.get(city, {})
    matches = {
        name: district
        for name, district in LANDMARK_DISTRICTS.get(city, {}).items()
        if name in tokens
        or (
            name not in district_names and name not in _DEMO_AREA_NAMES and name in text
        )
    }
    districts = {
        district
        for name, district in matches.items()
        if not any(name != longer and name in longer for longer in matches)
    }
    return next(iter(districts)) if len(districts) == 1 else None


def ordered_adjacent_districts(
    city: str, district: str, *, origin_coords: Coordinates | None = None
) -> list[str]:
    """Order all neighboring districts by distance from the origin or district center."""
    city = _city_key(city)
    normalized = normalize_district(city, district)
    if normalized is None:
        return []
    centers = DISTRICT_CENTERS[city]
    origin = origin_coords if origin_coords is not None else centers[normalized]
    return sorted(
        _ADJACENCY[city][normalized],
        key=lambda neighbor: (haversine_meters(origin, centers[neighbor]), neighbor),
    )


def resolve_keyword_district(city: str, keyword: str) -> str | None:
    """Resolve a search keyword as an explicit district or a known landmark."""
    city = _city_key(city)
    explicit = _explicit_districts(city, _local_text(city, keyword))
    if explicit:
        return next(iter(explicit)) if len(explicit) == 1 else None
    return match_landmark_district(city, keyword)
