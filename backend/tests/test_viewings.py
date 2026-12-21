from contextlib import nullcontext
from unittest.mock import Mock

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.rental import viewings


def slot(start, end, buffer=30):
    return viewings.ViewingSlot.model_validate(
        {
            "starts_at": f"2030-06-05T{start}:00+08:00",
            "ends_at": f"2030-06-05T{end}:00+08:00",
            "travel_buffer_minutes": buffer,
        }
    )


def appointment():
    return viewings.Appointment(
        id="confirmed-1",
        listing_id="demo-005",
        slot=slot("09:00", "09:30", 35),
        status="confirmed",
        revision=1,
    )


@pytest.mark.parametrize(
    ("start", "end", "listing_id", "error_code"),
    [
        ("08:30", "09:01", "demo-005", "viewing_overlap"),
        ("09:25", "10:00", "demo-006", "viewing_overlap"),
        ("09:30", "10:00", "demo-005", None),
        ("10:04", "10:30", "demo-006", "insufficient_travel_buffer"),
        ("10:05", "10:30", "demo-006", None),
        ("08:00", "08:30", "demo-006", "insufficient_travel_buffer"),
        ("08:00", "08:25", "demo-006", None),
    ],
)
def test_schedule_checks_both_directions_with_exact_boundaries(
    start, end, listing_id, error_code
):
    existing = appointment()
    candidate = slot(start, end)
    if error_code is None:
        viewings.check_slot(listing_id, candidate, [existing])
        return
    with pytest.raises(viewings.ViewingError) as conflict:
        viewings.check_slot(listing_id, candidate, [existing])
    assert conflict.value.detail["code"] == error_code
    assert conflict.value.detail["conflicting_appointment_id"] == existing.id
    if error_code == "insufficient_travel_buffer":
        assert conflict.value.detail["required_minutes"] == 35


def test_reschedule_draft_does_not_update_original_appointment(monkeypatch):
    original = appointment()
    proposed_slot = slot("09:10", "09:40")
    cursor = Mock()
    monkeypatch.setattr(viewings, "schedule_write", lambda: nullcontext(cursor))
    monkeypatch.setattr(
        viewings, "lookup_appointment", lambda cursor, id, *, workspace_id: original
    )
    require_available = Mock(return_value=original.listing_id)
    monkeypatch.setattr(viewings, "require_available_slot", require_available)
    expected = viewings.Draft(
        id="draft-1",
        operation="reschedule",
        listing_id=original.listing_id,
        appointment_id=original.id,
        appointment_revision=1,
        slot=proposed_slot,
        status="pending",
        result_appointment_id=None,
    )
    monkeypatch.setattr(viewings, "lookup_draft", lambda cursor, id: expected)

    result = viewings.create_draft(
        viewings.RescheduleDraft(
            operation="reschedule", appointment_id=original.id, slot=proposed_slot
        )
    )

    assert result.status == "pending"
    assert original.slot == slot("09:00", "09:30", 35)
    require_available.assert_called_once_with(
        cursor, original.listing_id, proposed_slot, original.id, workspace_id=None
    )
    cursor.execute.assert_called_once()
    sql, values = cursor.execute.call_args.args
    assert "INSERT INTO viewing_drafts" in sql and original.id in values


def test_repeat_confirmation_returns_applied_draft_without_another_write(monkeypatch):
    cursor = Mock()
    applied = viewings.Draft(
        id="draft-1",
        operation="create",
        listing_id="demo-005",
        appointment_id=None,
        appointment_revision=None,
        slot=slot("09:00", "09:30"),
        status="applied",
        result_appointment_id="draft-1",
    )
    monkeypatch.setattr(viewings, "schedule_write", lambda: nullcontext(cursor))
    monkeypatch.setattr(viewings, "lookup_draft", lambda cursor, id: applied)

    assert viewings.confirm_draft(applied.id) == applied
    cursor.execute.assert_not_called()


def test_stale_reschedule_cannot_overwrite_current_appointment(monkeypatch):
    cursor = Mock()
    current = appointment().model_copy(update={"revision": 2})
    old = viewings.Draft(
        id="draft-1",
        operation="reschedule",
        listing_id=current.listing_id,
        appointment_id=current.id,
        appointment_revision=1,
        slot=slot("09:10", "09:40"),
        status="pending",
        result_appointment_id=None,
    )
    monkeypatch.setattr(viewings, "schedule_write", lambda: nullcontext(cursor))
    monkeypatch.setattr(viewings, "lookup_draft", lambda cursor, id: old)
    monkeypatch.setattr(
        viewings, "lookup_appointment", lambda cursor, id, *, workspace_id: current
    )

    with pytest.raises(viewings.ViewingError) as conflict:
        viewings.confirm_draft(old.id)
    assert conflict.value.detail["code"] == "stale_viewing_draft"
    cursor.execute.assert_not_called()


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_api_requires_time_zone_and_availability_source():
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        naive = await client.post(
            "/api/viewings/drafts",
            json={
                "operation": "create",
                "listing_id": "demo-005",
                "slot": {
                    "starts_at": "2030-06-05T09:00:00",
                    "ends_at": "2030-06-05T09:30:00",
                },
            },
        )
        reversed_slot = await client.post(
            "/api/viewings/drafts",
            json={
                "operation": "create",
                "listing_id": "demo-005",
                "slot": {
                    "starts_at": "2030-06-05T09:30:00+08:00",
                    "ends_at": "2030-06-05T09:00:00+08:00",
                },
            },
        )
        no_source = await client.put(
            "/api/viewings/listings/demo-005/availability",
            json={"status": "off_market"},
        )

    assert (
        naive.status_code == reversed_slot.status_code == no_source.status_code == 422
    )
    assert {item["loc"][-1] for item in naive.json()["detail"]} == {
        "starts_at",
        "ends_at",
    }
    assert no_source.json()["detail"][0]["loc"][-1] == "source_note"


@pytest.mark.anyio
async def test_conflict_is_returned_with_code_and_buffer_details(monkeypatch):
    def conflict(draft_id, *, workspace_id=None):
        viewings.check_slot("demo-006", slot("10:04", "10:30"), [appointment()])

    monkeypatch.setattr(viewings, "confirm_draft", conflict)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/api/viewings/drafts/draft-1/confirm")

    detail = response.json()["detail"]
    assert response.status_code == 409
    assert detail["code"] == "insufficient_travel_buffer"
    assert detail["available_minutes"] == 34
    assert detail["required_minutes"] == 35
