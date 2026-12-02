import csv
import os
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCHEMA = Path(__file__).with_name("schema.sql")
CSV_DIR = ROOT / "data" / "travelers"
DB_PATH = Path(os.environ.get("TRAVEL_DB_PATH") or CSV_DIR / "travelers.sqlite")

CSV_TABLES = [
    "travelers",
    "travel_groups",
    "group_members",
    "traveler_preferences",
    "flights",
    "hotels",
    "tours",
]


def load_csv(conn: sqlite3.Connection, table: str) -> int:
    path = CSV_DIR / f"{table}.csv"
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    columns = list(rows[0])
    placeholders = ", ".join("?" * len(columns))
    sql = f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders})"
    conn.executemany(sql, [[row[c] for c in columns] for row in rows])
    return len(rows)

TOUR_FLIGHTS = [
    ("TR-114", "FL-412", "price_match"),
    ("TR-020", "FL-205", "assumption"),
    ("TR-203", "FL-611", "assumption"),
]

PRICE_BASIS_SQL = """
INSERT INTO price_basis (destination, group_id, priced_for)
SELECT g.destination, g.group_id, COUNT(*)
FROM travel_groups AS g
JOIN group_members AS m ON m.group_id = g.group_id
GROUP BY g.group_id
"""


def build(db_path: Path = DB_PATH) -> None:
    db_path.unlink(missing_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(SCHEMA.read_text(encoding="utf-8"))
        for table in CSV_TABLES:
            print(f"{table}: {load_csv(conn, table)}")
        conn.executemany(
            "INSERT INTO tour_flights (tour_id, flight_id, basis) VALUES (?, ?, ?)",
            TOUR_FLIGHTS,
        )
        conn.execute(PRICE_BASIS_SQL)
        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    build()
