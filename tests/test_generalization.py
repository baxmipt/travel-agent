import csv
import sqlite3
from pathlib import Path

import pytest

from travel_agent.db.build import build
from travel_agent.db.tools import search_options


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def foreign_dir(tmp_path):
    """Чужой набор: другие города, другие ID, тур без готовой связки с рейсом."""
    directory = tmp_path / "foreign"
    directory.mkdir()
    _write(directory / "travelers.csv", [
        {"traveler_id": "P-1", "full_name": "Тест", "age": "30", "citizenship": "IT",
         "home_airport": "FCO", "loyalty_program": "", "notes": ""},
        {"traveler_id": "P-2", "full_name": "Тест 2", "age": "28", "citizenship": "IT",
         "home_airport": "FCO", "loyalty_program": "", "notes": ""},
    ])
    _write(directory / "travel_groups.csv", [
        {"group_id": "GR-1", "origin_city": "Rome", "destination": "LIS",
         "start_date": "2026-05-01", "end_date": "2026-05-05",
         "budget_rub": "150000", "group_comment": "Пара"},
    ])
    _write(directory / "group_members.csv", [
        {"group_id": "GR-1", "traveler_id": "P-1", "role_in_group": "adult"},
        {"group_id": "GR-1", "traveler_id": "P-2", "role_in_group": "adult"},
    ])
    _write(directory / "traveler_preferences.csv", [
        {"traveler_id": "P-1", "preference_type": "meal", "preference_value": "breakfast",
         "comment": "Завтрак"},
    ])
    _write(directory / "flights.csv", [
        {"flight_id": "F-1", "origin_city": "Rome", "destination": "LIS", "price_rub": "40000",
         "baggage_included": "1", "stops": "0", "departure_time": "09:00",
         "arrival_time": "11:00", "fare_type": "standard", "notes": ""},
        {"flight_id": "F-2", "origin_city": "Rome", "destination": "LIS", "price_rub": "32000",
         "baggage_included": "0", "stops": "1", "departure_time": "06:00",
         "arrival_time": "10:00", "fare_type": "basic", "notes": ""},
    ])
    _write(directory / "hotels.csv", [
        {"hotel_id": "H-1", "destination": "LIS", "stars": "4", "price_per_night_rub": "9000",
         "breakfast_included": "1", "free_cancellation": "1", "rating": "8.5", "notes": "центр"},
        {"hotel_id": "H-2", "destination": "LIS", "stars": "3", "price_per_night_rub": "6000",
         "breakfast_included": "0", "free_cancellation": "0", "rating": "7.0", "notes": ""},
    ])
    _write(directory / "tours.csv", [
        {"tour_id": "T-9", "destination": "LIS", "total_price_rub": "98000",
         "includes_flight": "1", "includes_transfer": "1", "hotel_id": "H-1", "notes": "пакет"},
    ])
    return directory


def test_build_accepts_foreign_dataset(foreign_dir, tmp_path):
    db_path = tmp_path / "foreign.sqlite"
    build(db_path, csv_dir=foreign_dir)
    conn = sqlite3.connect(db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM travel_groups").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM flights").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM tour_flights").fetchone()[0] == 1
        flight = conn.execute(
            "SELECT flight_id FROM tour_flights WHERE tour_id = 'T-9'"
        ).fetchone()[0]
        assert flight in ("F-1", "F-2")
    finally:
        conn.close()


def test_search_works_on_foreign_destination(foreign_dir, tmp_path):
    db_path = tmp_path / "foreign.sqlite"
    build(db_path, csv_dir=foreign_dir)
    search = search_options("GR-1", None, db_path)
    assert search["request"]["destination"] == "LIS"
    assert search["tours"] and search["tours"][0]["tour_id"] == "T-9"
    assert search["trip_options"]


def test_city_aliases_come_from_data(foreign_dir, tmp_path):
    """Справочник городов читается из данных: новый город распознаётся без правки кода."""
    _write(foreign_dir / "cities.csv", [
        {"alias": "лиссабон", "code": "LIS"},
        {"alias": "lisbon", "code": "LIS"},
        {"alias": "рим", "code": "FCO"},
    ])
    from travel_agent.agent.destinations import destination_code

    codes = destination_code("Хочу в Лиссабон", foreign_dir)
    assert codes == "LIS"
    assert destination_code("Рим на выходные", foreign_dir) == "FCO"
