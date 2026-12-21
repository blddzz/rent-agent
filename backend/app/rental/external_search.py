from collections.abc import Callable, Sequence
from itertools import islice, zip_longest

from app.rental.commute import MapListingInput, MapResolveResult, haversine_meters
from app.rental.districts import normalize_district, resolve_keyword_district
from app.rental.listings import Listing, ListingMatchTier


def platform_listing_district(listing: Listing) -> str | None:
    return (
        normalize_district(listing.city, listing.district or "")
        or resolve_keyword_district(listing.city, listing.address or "")
        or resolve_keyword_district(listing.city, listing.title)
    )


def tag_platform_listing(
    listing: Listing,
    tier: ListingMatchTier,
    keyword: str | None,
    district: str | None,
) -> Listing:
    source = listing.external_source
    if source is None:
        return listing
    return listing.model_copy(
        update={
            "external_source": source.model_copy(
                update={
                    "match_tier": tier,
                    "match_district": platform_listing_district(listing) or district,
                    "matched_keyword": keyword,
                }
            )
        }
    )


def _tier_group(listing: Listing) -> int:
    tier = listing.external_source.match_tier if listing.external_source else None
    if tier == "keyword_direct":
        return 0
    if tier == "city_fallback":
        return 2
    return 1


def district_listing_order(
    listings: Sequence[Listing], districts: Sequence[str]
) -> tuple[Callable[[Listing], tuple[int, int, int, int, int, str]], bool]:
    district_ranks = {district: index for index, district in enumerate(districts)}
    measured_groups: set[int] = set()
    distance_groups: set[int] = set()
    for listing in listings:
        source = listing.external_source
        group = _tier_group(listing)
        if group == 0 or source is None:
            continue
        if (
            source.distance_meters is not None
            or source.transit_duration_seconds is not None
        ):
            measured_groups.add(group)
        if (
            source.transit_duration_seconds is None
            and source.distance_meters is not None
        ):
            distance_groups.add(group)

    def key(listing: Listing) -> tuple[int, int, int, int, int, str]:
        group = _tier_group(listing)
        source = listing.external_source
        district_rank = len(districts) if group == 1 else 0
        if source is not None:
            if group == 1 and source.match_district is not None:
                district_rank = district_ranks.get(
                    source.match_district, len(districts)
                )
            if group in measured_groups:
                # Compare like units. If some routes only have distance, use distance
                # for the circle and keep other verified measurements ahead of unknowns.
                first, second = source.transit_duration_seconds, source.distance_meters
                if group in distance_groups:
                    first, second = second, first
                if first is not None:
                    return (
                        group,
                        0,
                        first,
                        district_rank,
                        listing.monthly_rent_cny,
                        listing.id,
                    )
                if second is not None:
                    return (
                        group,
                        1,
                        second,
                        district_rank,
                        listing.monthly_rent_cny,
                        listing.id,
                    )
        return group, 2, 0, district_rank, listing.monthly_rent_cny, listing.id

    return key, bool(measured_groups)


def map_listing_batch(listings: Sequence[Listing], limit: int) -> list[MapListingInput]:
    # Sample across the searched districts so that a large company district cannot
    # consume the whole measurement budget before a nearby district is represented.
    groups: dict[tuple[int, str | None], list[Listing]] = {}
    for listing in listings:
        source = listing.external_source
        if source is not None:
            district = (
                source.match_district
                if source.match_tier == "adjacent_district"
                else None
            )
            groups.setdefault((_tier_group(listing), district), []).append(listing)
    sample = (
        listing
        for batch in zip_longest(*groups.values())
        for listing in batch
        if listing is not None
    )
    return [
        MapListingInput(
            id=listing.id,
            title=listing.title[:40],
            city=listing.city,
            district=listing.district
            or (
                listing.external_source.match_district
                if listing.external_source is not None
                else None
            ),
            address=listing.address,
            monthly_rent_cny=listing.monthly_rent_cny,
            source_name=listing.source_name[:60],
        )
        for listing in islice(sample, limit)
    ]


def apply_map_measurements(
    listings: Sequence[Listing], resolved: MapResolveResult
) -> dict[str, Listing]:
    destination = resolved.destination
    points = {point.id: point for point in resolved.items}
    measured: dict[str, Listing] = {}
    for listing in listings:
        source = listing.external_source
        point = points.get(listing.id)
        if source is None or point is None:
            continue

        distance = duration = None
        approximate = point.precision == "district_approx" or (
            destination is not None and destination.precision == "district_approx"
        )
        real_route = (
            not approximate
            and resolved.mode == "amap"
            and point.commute_status == "estimated"
        )
        if real_route:
            duration = point.duration_seconds
            distance = point.transit_distance_meters
        if (
            point.precision == "exact"
            and destination is not None
            and destination.precision == "exact"
        ):
            if point.coords is not None and destination.coords is not None:
                distance = haversine_meters(point.coords, destination.coords)
            elif point.straight_distance_meters is not None:
                distance = point.straight_distance_meters
        commute_status = point.commute_status
        measured[listing.id] = listing.model_copy(
            update={
                "external_source": source.model_copy(
                    update={
                        "distance_meters": distance,
                        "transit_duration_seconds": duration,
                        "commute_status": commute_status
                        if commute_status != "estimated" or real_route
                        else None,
                        "coord_precision": point.precision,
                    }
                )
            }
        )
    return measured
