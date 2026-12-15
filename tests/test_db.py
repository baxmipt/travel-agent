import sqlite3
from pathlib import Path

import pytest
from travel_agent.db.build import ROOT, build


@pytest.fixture
def conn(tmp_path):
    db_path = tmp_path / "test.sqlite"
    build(db_path)
    connection = sqlite3.connect(db_path)
    connection.execute("PRAGMA foreign_keys = ON")
    yield connection
    connection.close()


def test_row_counts(conn):
    expected = {
        "travelers": 15,
        "travel_groups": 9,
        "group_members": 16,
        "traveler_preferences": 11,
        "flights": 20,
        "hotels": 22,
        "tours": 6,
        "tour_flights": 6,
        "price_basis": 9,
    }
    for table, count in expected.items():
        actual = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        assert actual == count, table


def test_arrival_day_offset(conn):
    rows = conn.execute(
        "SELECT flight_id FROM v_flights WHERE arrival_day_offset = 1 ORDER BY flight_id"
    ).fetchall()
    assert [r[0] for r in rows] == ["FL-611", "FL-618"]


def test_foreign_key_is_enforced(conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO group_members (group_id, traveler_id, role_in_group) "
            "VALUES ('G-0001', 'T-9999', 'adult')"
        )

import csv
from datetime import date

def read_reference(name):
    path = ROOT / "data" / "reference" / name
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_flight_recommendations_match_db(conn):
    for ref in read_reference("flight_recommendations.csv"):
        group_dest = conn.execute(
            "SELECT destination FROM travel_groups WHERE group_id = ?",
            (ref["group_id"],),
        ).fetchone()[0]
        for key in ("recommended_flight_id", "alternative_flight_id"):
            row = conn.execute(
                "SELECT destination FROM flights WHERE flight_id = ?", (ref[key],)
            ).fetchone()
            assert row is not None, ref[key]
            assert row[0] == group_dest, ref[key]
        total = int(ref["estimated_flight_total"])
        if total > 0:
            price = conn.execute(
                "SELECT price_rub FROM flights WHERE flight_id = ?",
                (ref["recommended_flight_id"],),
            ).fetchone()[0]
            assert price == total, ref["group_id"]


def test_hotel_recommendations_match_db(conn):
    for ref in read_reference("hotel_recommendations.csv"):
        start, end = conn.execute(
            "SELECT start_date, end_date FROM travel_groups WHERE group_id = ?",
            (ref["group_id"],),
        ).fetchone()
        nights = (date.fromisoformat(end) - date.fromisoformat(start)).days
        assert nights == int(ref["nights"]), ref["group_id"]
        for key in ("recommended_hotel_id", "alternative_hotel_id"):
            row = conn.execute(
                "SELECT hotel_id FROM hotels WHERE hotel_id = ?", (ref[key],)
            ).fetchone()
            assert row is not None, ref[key]
        total = int(ref["estimated_hotel_total"])
        if total > 0:
            price = conn.execute(
                "SELECT price_per_night_rub FROM hotels WHERE hotel_id = ?",
                (ref["recommended_hotel_id"],),
            ).fetchone()[0]
            assert abs(price * nights - total) <= 50, ref["group_id"]


def test_group_preferences_include_comments(conn):
    rows = conn.execute(
        "SELECT traveler_id, preference_type, preference_value, preference_comment "
        "FROM v_group_preferences WHERE group_id = 'G-0001' ORDER BY traveler_id"
    ).fetchall()
    assert len(rows) == 4
    assert ("T-0002", "meal", "breakfast", "Завтрак обязателен") in rows


def test_trip_options_calculate_group_price(conn):
    row = conn.execute(
        "SELECT group_size, nights, flight_total_rub, hotel_total_rub, total_price_rub "
        "FROM v_trip_options WHERE group_id = 'G-0002' "
        "AND flight_id = 'FL-205' AND hotel_id = 'HT-101'"
    ).fetchone()
    assert row == (2, 6, 118500, 84180, 202680)


def test_trip_options_scale_flight_price_after_group_change(conn):
    conn.execute("INSERT INTO group_members VALUES ('G-0002', 'T-0006', 'adult')")
    row = conn.execute(
        "SELECT group_size, flight_total_rub, total_price_rub "
        "FROM v_trip_options WHERE group_id = 'G-0002' "
        "AND flight_id = 'FL-209' AND hotel_id = 'HT-101'"
    ).fetchone()
    assert row == (3, 144450, 228630)


def test_search_filters_budget(conn):
    query = Path(__file__).resolve().parents[1] / "src/travel_agent/db/search.sql"
    rows = conn.execute(query.read_text(encoding="utf-8"), {"group_id": "G-0005"}).fetchall()
    assert all(row[7] <= row[8] for row in rows)
    assert ("FL-510", "HT-410") in {(row[1], row[2]) for row in rows}
    assert ("FL-510", "HT-402") not in {(row[1], row[2]) for row in rows}
