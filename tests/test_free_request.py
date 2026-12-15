"""Свободная заявка: подбор без готовой группы из БД, по полям пользователя."""

import pytest

from travel_agent.db.build import build
from travel_agent.db.tools import search_free_request
from travel_agent.agent.rules import merge_constraints, select_plan
from travel_agent.agent.schemas import Constraints


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "t.sqlite"
    build(path)
    return path


def test_free_request_one_person_budget(db):
    search = search_free_request(
        destination="AER", origin_city="Moscow", nights=4,
        travelers_count=1, budget_rub=150000, db_path=db,
    )
    assert search["request"]["group_size"] == 1
    assert search["request"]["nights"] == 4
    assert search["priced_for"] == 1
    assert search["flights"] and search["hotels"]
    plan = select_plan(search, merge_constraints(search, Constraints()))
    assert plan is not None
    assert plan.total_price_rub <= 150000


def test_free_request_scales_flight_by_people(db):
    one = search_free_request(destination="AER", origin_city="Moscow", nights=4,
                              travelers_count=1, budget_rub=300000, db_path=db)
    three = search_free_request(destination="AER", origin_city="Moscow", nights=4,
                                travelers_count=3, budget_rub=300000, db_path=db)
    cheap_one = min(o["flight_total_rub"] for o in one["trip_options"])
    cheap_three = min(o["flight_total_rub"] for o in three["trip_options"])
    assert cheap_three > cheap_one


def test_free_request_unknown_destination_raises(db):
    with pytest.raises(ValueError, match="Unsupported destination"):
        search_free_request(destination="ZZZ", origin_city="Moscow", nights=3,
                            travelers_count=1, budget_rub=100000, db_path=db)


def test_free_request_baggage_filter(db):
    search = search_free_request(destination="KZN", origin_city="Moscow", nights=2,
                                 travelers_count=1, budget_rub=100000, db_path=db)
    plan = select_plan(search, merge_constraints(search, Constraints(baggage_required=True)))
    assert plan is not None
    flight = next(f for f in search["flights"] if f["flight_id"] == plan.flight_id)
    assert flight["baggage_included"] == 1
