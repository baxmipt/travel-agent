"""Фильтр отелей по удобствам: агент отсекает отели без запрошенного признака."""

from travel_agent.agent.rules import pair_violations
from travel_agent.agent.schemas import Constraints


FLIGHT = {"flight_id": "F", "is_direct": True, "baggage_included": 1,
          "departure_time": "10:00", "arrival_time": "14:00", "stops": 0}


def _hotel(**over):
    base = {"hotel_id": "H", "stars": 4, "breakfast_included": 1, "free_cancellation": 1,
            "rating": 8.5, "notes": "", "pool": 0, "sauna": 0, "air_conditioning": 0,
            "wifi": 1, "parking": 0, "beach": 0, "city_center": 0, "family_room": 0}
    base.update(over)
    return base


def test_sauna_required_rejects_hotel_without_sauna():
    c = Constraints(sauna_required=True)
    assert "sauna" in pair_violations(FLIGHT, _hotel(sauna=0), c, 100000, 200000)
    assert "sauna" not in pair_violations(FLIGHT, _hotel(sauna=1), c, 100000, 200000)


def test_pool_required_rejects_hotel_without_pool():
    c = Constraints(pool_required=True)
    assert "pool" in pair_violations(FLIGHT, _hotel(pool=0), c, 100000, 200000)
    assert "pool" not in pair_violations(FLIGHT, _hotel(pool=1), c, 100000, 200000)


def test_family_room_required():
    c = Constraints(family_room_required=True)
    assert "family_room" in pair_violations(FLIGHT, _hotel(family_room=0), c, 100000, 200000)


def test_no_amenity_request_does_not_filter():
    c = Constraints()
    assert pair_violations(FLIGHT, _hotel(), c, 100000, 200000) == []
