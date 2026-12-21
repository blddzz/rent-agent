from datetime import UTC, date, datetime
from unittest.mock import Mock

import pytest
from httpx import ASGITransport, AsyncClient

from app.integrations.maps import DemoMap, get_map_provider
from app.main import app
from app.rental import listings
from app.rental.comparison import calculate_costs


@pytest.fixture
def anyio_backend():
    return "asyncio"


def sample(**overrides):
    return listings.Listing.model_validate(
        {
            "id": "demo-005",
            "title": "滨江西兴一居",
            "city": "杭州",
            "monthly_rent_cny": 3300,
            "source_kind": "demo",
            "source_name": "合成样本",
            "snapshot_date": date(2026, 12, 1),
        }
        | overrides
    )


def test_costs_keep_known_zero_separate_from_unknown_and_deposit_out_of_monthly_total():
    costs = calculate_costs(sample(agency_fee_cny=0, deposit_cny=3300))
    assert costs.monthly_known_total_cny == 3300
    assert costs.first_month_known_outlay_cny == 6600
    assert costs.unknown_fields == ["monthly_management_fee_cny"]


def test_confirmed_fields_override_changed_source_values_including_explicit_unknown():
    listing = sample(monthly_rent_cny=3500, address="来源新地址", agency_fee_cny=800)
    source_row = listing.model_dump(
        exclude={"confirmed_fields", "external_source", "rent_quote_conflict"}
    )
    timestamp = datetime(2026, 12, 1, 12)
    cursor = Mock()
    cursor.fetchall.return_value = [
        source_row
        | {
            "field_name": "monthly_rent_cny",
            "value_json": "3200",
            "confirmed_at": timestamp,
        },
        source_row
        | {
            "field_name": "agency_fee_cny",
            "value_json": "null",
            "confirmed_at": timestamp,
        },
    ]

    [effective] = listings.read_listings(cursor, [listing.id])

    assert effective.monthly_rent_cny == 3200
    assert effective.agency_fee_cny is None
    assert effective.address == "来源新地址"
    assert effective.confirmed_fields["monthly_rent_cny"].source_value == 3500
    assert effective.confirmed_fields["agency_fee_cny"].value is None
    assert effective.confirmed_fields["agency_fee_cny"].confirmed_at.tzinfo is UTC
    assert calculate_costs(effective).first_month_known_outlay_cny == 3200


@pytest.mark.anyio
async def test_comparison_separates_unavailable_routes_and_cost_data(monkeypatch):
    routed = sample(
        address="西兴地铁站",
        monthly_management_fee_cny=120,
        agency_fee_cny=0,
        deposit_cny=3300,
    )
    no_route = sample(id="demo-006", address="仓前街道", monthly_rent_cny=3900)
    no_address = sample(id="demo-001", city="北京")
    monkeypatch.setitem(app.dependency_overrides, get_map_provider, DemoMap)
    monkeypatch.setattr(
        listings, "list_listings", lambda ids: [routed, no_route, no_address]
    )
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/api/listings/compare",
            json={
                "listing_ids": [no_route.id, routed.id, no_address.id],
                "destination": {"city": "杭州", "address": "杭州东站"},
            },
        )

    assert response.status_code == 200
    no_route_result, routed_result, missing_result = response.json()["items"]
    assert [
        item["listing"]["id"]
        for item in (no_route_result, routed_result, missing_result)
    ] == [no_route.id, routed.id, no_address.id]
    assert no_route_result["commute"] == {
        "status": "route_not_found",
        "source": "demo",
        "duration_seconds": None,
    }
    assert no_route_result["costs"]["monthly_known_total_cny"] == 3900
    assert routed_result["commute"] == {
        "status": "estimated",
        "source": "demo",
        "duration_seconds": 2520,
    }
    assert routed_result["costs"]["first_month_known_outlay_cny"] == 6720
    assert missing_result["commute"]["status"] == "missing_origin"


@pytest.mark.anyio
async def test_compare_reports_missing_listing_and_rejects_empty_correction(
    monkeypatch,
):
    monkeypatch.setattr(listings, "list_listings", lambda ids: [sample()])
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        comparison = await client.post(
            "/api/listings/compare", json={"listing_ids": ["demo-005", "missing"]}
        )
        empty = await client.patch("/api/listings/demo-005", json={})
        null_rent = await client.patch(
            "/api/listings/demo-005", json={"monthly_rent_cny": None}
        )

    assert comparison.status_code == 404
    assert comparison.json()["detail"]["listing_ids"] == ["missing"]
    assert empty.status_code == 422
    assert null_rent.status_code == 422
    assert null_rent.json()["detail"][0]["loc"][-1] == "monthly_rent_cny"
