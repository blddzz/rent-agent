import asyncio
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from app.rental import listings
from app.rental.commute import Commute, MapProvider, Place

FeeField = Literal["monthly_management_fee_cny", "agency_fee_cny", "deposit_cny"]
FEE_FIELDS: tuple[FeeField, ...] = (
    "monthly_management_fee_cny",
    "agency_fee_cny",
    "deposit_cny",
)
ListingId = Annotated[str, StringConstraints(min_length=1, max_length=32)]


class ComparisonRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    listing_ids: list[ListingId] = Field(min_length=1, max_length=6)
    destination: Place | None = None

    @field_validator("listing_ids")
    @classmethod
    def require_unique_ids(cls, values: list[str]) -> list[str]:
        if len(set(values)) != len(values):
            raise ValueError("房源 ID 不能重复")
        return values


class Costs(BaseModel):
    monthly_known_total_cny: int
    first_month_known_outlay_cny: int
    unknown_fields: list[FeeField]


class ComparisonItem(BaseModel):
    listing: listings.Listing
    costs: Costs
    commute: Commute


class ComparisonResult(BaseModel):
    destination: Place | None
    items: list[ComparisonItem]


def calculate_costs(listing: listings.Listing) -> Costs:
    monthly_total = listing.monthly_rent_cny + (listing.monthly_management_fee_cny or 0)
    return Costs(
        monthly_known_total_cny=monthly_total,
        first_month_known_outlay_cny=monthly_total
        + (listing.agency_fee_cny or 0)
        + (listing.deposit_cny or 0),
        unknown_fields=[
            field for field in FEE_FIELDS if getattr(listing, field) is None
        ],
    )


async def compare_listings(
    data: ComparisonRequest, provider: MapProvider
) -> ComparisonResult:
    records = await asyncio.to_thread(listings.list_listings, data.listing_ids)
    return await compare_records(data, provider, records)


async def compare_records(
    data: ComparisonRequest, provider: MapProvider, records: list[listings.Listing]
) -> ComparisonResult:
    by_id = {record.id: record for record in records}
    missing_ids = [
        listing_id for listing_id in data.listing_ids if listing_id not in by_id
    ]
    if missing_ids:
        raise listings.ListingNotFound(missing_ids)

    origins = {
        record.id: Place(city=record.city, address=record.address)
        for record in records
        if record.address is not None
    }
    estimates = (
        await provider.transit(set(origins.values()), data.destination)
        if data.destination and origins
        else {}
    )

    items = []
    for listing_id in data.listing_ids:
        if data.destination is None:
            commute = Commute(status="not_requested")
        elif listing_id not in origins:
            commute = Commute(status="missing_origin")
        else:
            commute = estimates[origins[listing_id]]
        record = by_id[listing_id]
        items.append(
            ComparisonItem(
                listing=record, costs=calculate_costs(record), commute=commute
            )
        )
    return ComparisonResult(destination=data.destination, items=items)
