"""Веер вариантов: несколько кандидатов под бюджет, разбивка цены, подсказки."""

import pytest

from travel_agent.agent.options import build_options, upgrade_hints
from travel_agent.agent.schemas import Constraints
from travel_agent.db.build import build
from travel_agent.db.tools import search_free_request


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "t.sqlite"
    build(path)
    return path


def test_sochi_offers_several_options(db):
    search = search_free_request(destination="AER", origin_city="Moscow", nights=5,
                                 travelers_count=2, budget_rub=150000, db_path=db)
    options = build_options(search, Constraints())
    assert len(options) >= 2
    # все в бюджете
    assert all(o.total <= 150000 for o in options)
    # у каждого есть разбивка и черты
    for o in options:
        assert o.flight_total > 0 and o.hotel_total > 0
        assert o.total == o.flight_total + o.hotel_total or o.tour_id
        assert o.features


def test_best_option_pricier_than_cheapest(db):
    search = search_free_request(destination="AER", origin_city="Moscow", nights=5,
                                 travelers_count=2, budget_rub=150000, db_path=db)
    options = build_options(search, Constraints())
    totals = [o.total for o in options if o.label != "Пакетный тур"]
    assert max(totals) > min(totals)  # не жмётся к одному дешёвому


def test_upgrade_hints_present(db):
    search = search_free_request(destination="AER", origin_city="Moscow", nights=5,
                                 travelers_count=2, budget_rub=150000, db_path=db)
    options = build_options(search, Constraints())
    hints = upgrade_hints(search, Constraints(), options)
    # есть хотя бы подсказка про отель классом выше
    assert any("отель" in h for h in hints)


def test_no_options_when_over_budget(db):
    search = search_free_request(destination="AER", origin_city="Moscow", nights=5,
                                 travelers_count=2, budget_rub=30000, db_path=db)
    options = build_options(search, Constraints())
    assert options == []
