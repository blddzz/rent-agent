import re
from datetime import UTC, date, datetime
from unittest.mock import MagicMock

import pytest
from httpx import ASGITransport, AsyncClient
from pymysql.err import OperationalError

from app.integrations import listing_sources
from app.main import app
from app.rental import listings


@pytest.fixture
async def client():
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def search_data(monkeypatch):
    def sample(id_, city, rent, months):
        return listings.Listing(
            id=id_,
            title=id_,
            city=city,
            monthly_rent_cny=rent,
            min_lease_months=months,
            source_kind="demo",
            source_name="项目内置合成样本",
            snapshot_date=date(2026, 12, 1),
        )

    records = [
        sample("at-limits", "杭州", 4000, 6),
        sample("other-city", "上海", 3200, 3),
        sample("over-budget", "杭州", 4200, 3),
        sample("long-lease", "杭州", 3000, 12),
        sample("unknown-lease", "杭州", 3300, None),
        sample("unknown-over-budget", "杭州", 4100, None),
        sample("unknown-other-city", "北京", 2900, None),
    ]
    monkeypatch.setattr(listings, "list_listings", lambda: records)


@pytest.mark.anyio
async def test_lists_demo_provenance(client, monkeypatch):
    listing = listings.Listing(
        id="demo-001",
        title="朝阳望京一居",
        city="北京",
        district="朝阳区",
        layout="1 室 1 厅",
        area_sqm=42,
        monthly_rent_cny=4900,
        source_kind="demo",
        source_name="项目内置合成样本",
        snapshot_date=date(2026, 12, 1),
    )
    monkeypatch.setattr(listings, "list_listings", lambda: [listing])

    response = await client.get("/api/listings")

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == [listing.model_dump(mode="json")]


@pytest.mark.anyio
async def test_database_failure_is_distinct_from_an_empty_list(client, monkeypatch):
    def connection_failed():
        raise OperationalError(2003, "internal connection details")

    monkeypatch.setattr(listings, "connect", connection_failed)

    response = await client.get("/api/listings")

    assert response.status_code == 503
    assert response.json() == {
        "detail": {"code": "database_unavailable", "message": "房源数据库暂时不可用。"}
    }


@pytest.mark.anyio
@pytest.mark.usefixtures("search_data")
async def test_search_applies_all_conditions_and_separates_unknown_lease(client):
    response = await client.get(
        "/api/listings/search",
        params={"city": " 杭州 ", "max_monthly_rent_cny": 4000, "lease_months": 6},
    )

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    result = response.json()
    assert [listing["id"] for listing in result["matches"]] == ["at-limits"]
    assert [listing["id"] for listing in result["pending_confirmation"]] == [
        "unknown-lease"
    ]
    assert result["empty_reason"] is None


@pytest.mark.anyio
@pytest.mark.usefixtures("search_data")
@pytest.mark.parametrize(
    ("city", "rent", "lease", "reason", "pending"),
    [
        ("杭", 4000, 6, "no_city_matches", []),
        ("杭州", 2999, 12, "over_budget", []),
        ("杭州", 3200, 6, "lease_too_short", []),
        ("北京", 2900, 12, "lease_unconfirmed", ["unknown-other-city"]),
    ],
)
async def test_search_keeps_empty_results(client, city, rent, lease, reason, pending):
    response = await client.get(
        "/api/listings/search",
        params={"city": city, "max_monthly_rent_cny": rent, "lease_months": lease},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["matches"] == []
    assert [listing["id"] for listing in result["pending_confirmation"]] == pending
    assert result["empty_reason"] == reason


@pytest.mark.anyio
async def test_search_requires_all_three_filters(client):
    response = await client.get("/api/listings/search", params={"city": "杭州"})

    assert response.status_code == 422
    assert {item["loc"][-1] for item in response.json()["detail"]} == {
        "max_monthly_rent_cny",
        "lease_months",
    }


@pytest.mark.anyio
async def test_import_rejects_missing_required_fields_and_client_supplied_provenance(
    client,
):
    response = await client.post(
        "/api/listings",
        json={"title": "   ", "monthly_rent_cny": True, "source_kind": "demo"},
    )

    assert response.status_code == 422
    assert {item["loc"][-1] for item in response.json()["detail"]} == {
        "title",
        "city",
        "monthly_rent_cny",
        "source_kind",
    }


@pytest.mark.anyio
async def test_import_sends_only_listing_columns_to_mysql(client, monkeypatch):
    connection = MagicMock()
    connection.__enter__.return_value = connection
    cursor = connection.cursor.return_value.__enter__.return_value
    monkeypatch.setattr(listings, "connect", lambda: connection)

    response = await client.post(
        "/api/listings",
        json={
            "title": "手动补录样本",
            "city": "杭州",
            "monthly_rent_cny": 3100,
        },
    )

    assert response.status_code == 201
    assert response.json()["confirmed_fields"] == {}
    sql, params = cursor.execute.call_args.args
    assert set(params) == set(re.findall(r"%\((\w+)\)s", sql))
    connection.commit.assert_called_once()


@pytest.mark.anyio
@pytest.mark.parametrize("stale", [False, True])
@pytest.mark.parametrize(
    ("provider", "reference", "url", "source_name"),
    [
        (
            "guanyu",
            "17.20",
            "https://www.iguanyu.com/hz/guanyudetail/87/17",
            "龙湖冠寓",
        ),
        ("anjuke", "175526", "https://hz.zu.anjuke.com/fangyuan/175526", "安居客"),
        ("beike", "HZ5526", "https://hz.ke.com/zufang/HZ5526.html", "贝壳找房"),
    ],
)
async def test_reimport_uses_newest_quote_and_exposes_conflict(
    client, monkeypatch, stale, provider, reference, url, source_name
):
    older = listings.ExternalSource(
        provider=provider,
        reference=reference,
        url=url,
        queried_at=datetime(2026, 12, 1, tzinfo=UTC),
        rent_from_cny=3100,
        rent_to_cny=3400,
    )
    newer = older.model_copy(
        update={
            "queried_at": datetime(2026, 12, 2, tzinfo=UTC),
            "rent_from_cny": 2700,
            "rent_to_cny": 2900,
        },
    )
    incoming, previous = (older, newer) if stale else (newer, older)
    published = listings.Listing(
        id="external-1",
        title="杭州官网房型",
        city="杭州",
        monthly_rent_cny=incoming.rent_to_cny,
        source_kind="external",
        source_name=source_name,
        snapshot_date=incoming.queried_at.date(),
        external_source=incoming,
    )
    connection = MagicMock()
    connection.__enter__.return_value = connection
    cursor = connection.cursor.return_value.__enter__.return_value
    cursor.fetchone.return_value = {"metadata_json": previous.model_dump_json()}
    confirmed_at = datetime(2026, 12, 1, 1)
    cursor.fetchall.return_value = [
        published.model_dump(
            exclude={"external_source", "confirmed_fields", "rent_quote_conflict"}
        )
        | {
            "monthly_rent_cny": newer.rent_to_cny,
            "snapshot_date": newer.queried_at.date(),
            "external_json": newer.model_dump_json(),
            "field_name": "monthly_rent_cny",
            "value_json": "3300",
            "confirmed_at": confirmed_at,
        }
    ]
    monkeypatch.setattr(listings, "connect", lambda: connection)
    monkeypatch.setattr(listing_sources, "resolve_external", lambda _: published)

    filters = {"city": "杭州", "max_monthly_rent_cny": 3000, "lease_months": 6}
    selection = filters | {"reference": incoming.reference}
    if provider != "guanyu":
        selection["provider"] = provider
    response = await client.post("/api/listings/external/save", json=selection)
    assert response.status_code == 201
    row = response.json()
    assert row["id"] == published.id
    assert row["external_source"] == newer.model_dump(mode="json")
    assert row["monthly_rent_cny"] == 3300 and row["rent_quote_conflict"]
    assert row["confirmed_fields"]["monthly_rent_cny"] == {
        "value": 3300,
        "source_value": 2900,
        "confirmed_at": "2026-12-01T01:00:00Z",
    }
    statements = list(cursor.execute.call_args_list)
    assert "FOR UPDATE" in statements[1].args[0]
    updates = statements[2:-1]
    if stale:
        assert not updates
    else:
        update_listing, update_source = updates
        assert "UPDATE listings" in update_listing.args[0]
        assert update_listing.args[1] == (2900, newer.queried_at.date(), published.id)
        assert "INSERT INTO listing_external_sources" in update_source.args[0]
        assert update_source.args[1] == (published.id, newer.model_dump_json())
    connection.commit.assert_called_once()


@pytest.mark.parametrize(
    ("confirmed", "conflict"),
    [(None, False), (2699, True), (2700, False), (2900, False), (2901, True)],
)
def test_quote_conflict_uses_the_entire_inclusive_range(confirmed, conflict):
    now = datetime(2026, 12, 1, tzinfo=UTC)
    listing = listings.Listing(
        id="external-1",
        title="杭州官网房型",
        city="杭州",
        monthly_rent_cny=confirmed or 2900,
        source_kind="external",
        source_name="龙湖冠寓",
        snapshot_date=now.date(),
        external_source=listings.ExternalSource(
            provider="guanyu",
            reference="17.20",
            url="https://www.iguanyu.com/hz/guanyudetail/87/17",
            queried_at=now,
            rent_from_cny=2700,
            rent_to_cny=2900,
        ),
        confirmed_fields={}
        if confirmed is None
        else {
            "monthly_rent_cny": listings.FieldConfirmation(
                value=confirmed,
                source_value=2900,
                confirmed_at=now,
            )
        },
    )
    assert listing.rent_quote_conflict is conflict
