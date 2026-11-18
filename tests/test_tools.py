import json
import sqlite3

import pytest

from travel_agent.db.build import build
from travel_agent.db.tools import get_group, search_options


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "travelers.sqlite"
    build(path)
    return path


def test_get_group_preserves_preferences_and_comments(db_path):
    group = get_group("G-0001", db_path)
    assert group["budget_rub"] == 180000
    assert group["group_comment"] == "Семья с ребёнком, без ночных прилётов"
    assert len(group["members"]) == 3
    parent = next(member for member in group["members"] if member["traveler_id"] == "T-0002")
    assert {item["comment"] for item in parent["preferences"]} >= {"Завтрак обязателен"}
    json.dumps(group, ensure_ascii=False)


def test_search_returns_over_budget_options_and_tours(db_path):
    result = search_options("G-0005", db_path=db_path)
    options = {
        (item["flight_id"], item["hotel_id"]): item
        for item in result["trip_options"]
    }
    assert options["FL-510", "HT-402"]["total_price_rub"] == 235000
    assert options["FL-510", "HT-402"]["within_budget"] is False
    assert options["FL-510", "HT-410"]["within_budget"] is True
    tour = search_options("G-0002", db_path=db_path)["tours"][0]
    assert (tour["tour_id"], tour["flight_id"], tour["hotel_id"]) == (
        "TR-020", "FL-205", "HT-101"
    )
    assert tour["total_price_rub"] == 214700
    json.dumps(result, ensure_ascii=False)


def test_search_applies_changes_without_writing_to_database(db_path):
    result = search_options(
        "G-0002",
        {
            "budget_rub": 220000,
            "start_date": "2026-08-03",
            "end_date": "2026-08-10",
            "traveler_ids": ["T-0004", "T-0005", "T-0006"],
        },
        db_path,
    )
    option = next(
        item for item in result["trip_options"]
        if item["flight_id"] == "FL-209" and item["hotel_id"] == "HT-101"
    )
    assert result["request"]["nights"] == 7
    assert result["request"]["group_comment"] == "Пара, пляжный отдых, желательно без лишних пересадок"
    assert (option["flight_total_rub"], option["hotel_total_rub"]) == (144450, 98210)
    assert option["within_budget"] is False
    assert result["tours"][0]["total_price_rub"] is None
    assert result["tours"][0]["price_valid_for_group_size"] is False
    assert len(get_group("G-0002", db_path)["members"]) == 2
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM group_members WHERE group_id = 'G-0002'").fetchone()[0] == 2


def test_search_changes_destination_and_origin(db_path):
    result = search_options(
        "G-0001", {"destination": "DXB", "origin_city": "St Petersburg"}, db_path
    )
    assert {flight["flight_id"] for flight in result["flights"]} == {"FL-205", "FL-209"}
    assert {hotel["hotel_id"] for hotel in result["hotels"]} == {"HT-101", "HT-108"}
    assert result["request"]["group_size"] == 3


def test_tools_reject_unknown_ids_and_invalid_changes(db_path):
    with pytest.raises(ValueError, match="Unknown group_id"):
        get_group("G-9999", db_path)
    with pytest.raises(ValueError, match="Unknown traveler_id"):
        search_options("G-0001", {"traveler_ids": ["T-9999"]}, db_path)
    with pytest.raises(ValueError, match="Unsupported destination"):
        search_options("G-0001", {"destination": "XXX"}, db_path)
    with pytest.raises(ValueError, match="Unknown change fields"):
        search_options("G-0001", {"flight_id": "FL-102"}, db_path)
    with pytest.raises(ValueError, match="end_date must be after start_date"):
        search_options("G-0001", {"end_date": "2026-07-10"}, db_path)
