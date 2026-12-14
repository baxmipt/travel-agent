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


def load_csv(conn: sqlite3.Connection, table: str, csv_dir: Path = CSV_DIR) -> int:
    path = csv_dir / f"{table}.csv"
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return 0
    columns = list(rows[0])
    placeholders = ", ".join("?" * len(columns))
    sql = f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders})"
    conn.executemany(sql, [[row[c] for c in columns] for row in rows])
    return len(rows)


def _tour_flight_links(conn: sqlite3.Connection, csv_dir: Path) -> list[tuple[str, str, str]]:
    """Связь тур→рейс приходит из данных; при отсутствии файла строится по направлению.

    Цена тура не задаёт рейс однозначно, поэтому готовый список в данных приоритетнее.
    Без файла берём самый дешёвый рейс того же направления, который дешевле самого тура.
    """
    path = csv_dir / "tour_flights.csv"
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        return [(row["tour_id"], row["flight_id"], row.get("basis") or "assumption") for row in rows]
    return [
        (tour_id, flight_id, "assumption")
        for tour_id, flight_id in conn.execute(
            "SELECT t.tour_id, ("
            "  SELECT f.flight_id FROM flights AS f"
            "  WHERE f.destination = t.destination AND f.price_rub < t.total_price_rub"
            "  ORDER BY f.price_rub, f.flight_id LIMIT 1"
            ") FROM tours AS t WHERE EXISTS ("
            "  SELECT 1 FROM flights AS f"
            "  WHERE f.destination = t.destination AND f.price_rub < t.total_price_rub)"
        ).fetchall()
    ]

PRICE_BASIS_SQL = """
INSERT INTO price_basis (destination, group_id, priced_for)
SELECT g.destination, g.group_id, COUNT(*)
FROM travel_groups AS g
JOIN group_members AS m ON m.group_id = g.group_id
GROUP BY g.group_id
"""


def build(db_path: Path = DB_PATH, csv_dir: Path = CSV_DIR) -> None:
    db_path.unlink(missing_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(SCHEMA.read_text(encoding="utf-8"))
        for table in CSV_TABLES:
            print(f"{table}: {load_csv(conn, table, csv_dir)}")
        conn.executemany(
            "INSERT INTO tour_flights (tour_id, flight_id, basis) VALUES (?, ?, ?)",
            _tour_flight_links(conn, csv_dir),
        )
        conn.execute(PRICE_BASIS_SQL)
        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    build()
