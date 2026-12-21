from datetime import UTC, date, datetime

from pydantic import HttpUrl

from app.rental import listings
from app.rental.search_service import SearchCriteria, evaluate_listings_search


def test_conflicting_quote_cannot_be_reported_as_qualified():
    record = listings.Listing(
        id="conflict",
        title="离线候选",
        city="杭州",
        monthly_rent_cny=3500,
        min_lease_months=6,
        source_kind="external",
        source_name="离线来源",
        snapshot_date=date(2026, 12, 1),
        confirmed_fields={
            "monthly_rent_cny": listings.FieldConfirmation(
                source_value=3800,
                value=3500,
                confirmed_at=datetime(2026, 12, 2, tzinfo=UTC),
            )
        },
        external_source=listings.ExternalSource(
            provider="guanyu",
            reference="test",
            url=HttpUrl("https://example.invalid/test"),
            queried_at=datetime(2026, 12, 2, tzinfo=UTC),
            rent_from_cny=3800,
            rent_to_cny=3800,
        ),
    )
    result = evaluate_listings_search([record], SearchCriteria("杭州", 3600, 6))
    assert not result.all_matches
    reasons = result.excluded[0]["exclusion_reasons"]
    assert isinstance(reasons, list) and isinstance(reasons[0], dict)
    assert reasons[0]["code"] == "quote_conflict"
    assert result.empty_reason == "quote_conflict"
