import math
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from app.rental.field_types import Address, ShortText

MapSource = Literal["demo", "amap"]
CoordPrecision = Literal["exact", "district_approx"]
CommuteStatus = Literal[
    "estimated",
    "not_requested",
    "missing_origin",
    "origin_not_found",
    "destination_not_found",
    "route_not_found",
    "service_unavailable",
]


class Coordinates(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    lng: float = Field(ge=-180, le=180)
    lat: float = Field(ge=-90, le=90)


class GeocodeResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    coords: Coordinates
    district: str | None = None
    precision: CoordPrecision = "exact"


class DestinationDistrictResolution(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["resolved", "unresolved"]
    city: str
    destination: str
    district: str | None = None
    source: Literal["text", "landmark", "amap", "unresolved"]
    coords: Coordinates | None = None
    precision: CoordPrecision | None = None
    adjacent_districts: list[str] = Field(default_factory=list)
    available_districts: list[str] = Field(default_factory=list)


def haversine_meters(a: Coordinates, b: Coordinates) -> int:
    """Compute great-circle straight-line distance in meters between two coordinates."""
    earth_radius = 6_371_000.0
    lat1, lat2 = math.radians(a.lat), math.radians(b.lat)
    dlat = lat2 - lat1
    dlng = math.radians(b.lng - a.lng)
    sin_lat = math.sin(dlat / 2)
    sin_lng = math.sin(dlng / 2)
    h = sin_lat * sin_lat + math.cos(lat1) * math.cos(lat2) * sin_lng * sin_lng
    return round(2 * earth_radius * math.asin(min(1.0, math.sqrt(h))))


class Place(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    city: ShortText
    address: Address


class Commute(BaseModel):
    status: CommuteStatus
    source: MapSource | None = None
    duration_seconds: int | None = Field(default=None, ge=0)


class MapListingInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=64)
    title: ShortText
    city: ShortText
    district: str | None = Field(default=None, max_length=60)
    address: str | None = Field(default=None, max_length=240)
    monthly_rent_cny: int | None = Field(default=None, ge=0)
    source_name: str | None = Field(default=None, max_length=60)


class MapResolveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    destination: Place | None = None
    items: list[MapListingInput] = Field(default_factory=list, max_length=15)


class MapDestinationPoint(BaseModel):
    city: str
    address: str
    coords: Coordinates | None = None
    precision: CoordPrecision | None = None


class MapListingPoint(BaseModel):
    id: str
    title: str
    city: str
    district: str | None = None
    address: str | None = None
    monthly_rent_cny: int | None = None
    source_name: str | None = None
    coords: Coordinates | None = None
    precision: CoordPrecision | None = None
    straight_distance_meters: int | None = Field(default=None, ge=0)
    transit_distance_meters: int | None = Field(default=None, ge=0)
    duration_seconds: int | None = Field(default=None, ge=0)
    commute_status: CommuteStatus = "not_requested"
    source: MapSource | None = None


class MapResolveResult(BaseModel):
    mode: MapSource
    destination: MapDestinationPoint | None = None
    items: list[MapListingPoint] = Field(default_factory=list)


class MapProvider(Protocol):
    async def transit(
        self, origins: set[Place], destination: Place
    ) -> dict[Place, Commute]: ...

    async def resolve_map(
        self, items: list[MapListingInput], destination: Place | None
    ) -> MapResolveResult: ...
