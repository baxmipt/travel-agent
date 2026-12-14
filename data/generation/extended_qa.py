import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from travel_agent.db.build import build

OUT = Path(".runtime/extended")
CITIES = (("IST", "Стамбул"), ("DXB", "Дубай"), ("BKK", "Бангкок"), ("AYT", "Анталью"))
VARIATIONS = (
    (5000, "базовый вариант", {}),
    (29000, "только прямой перелёт", {"direct_only": True}),
    (17000, "багаж в тарифе обязателен", {"baggage_required": True}),
    (7000, "обязателен вылет с 07:00", {"no_early_departure": True}),
    (18000, "без ночного прилёта", {"no_night_arrival": True}),
    (12000, "обязателен завтрак", {"breakfast_required": True}),
    (18000, "только отель от четырёх звёзд с бесплатной отменой", {"min_stars": 4, "free_cancellation_required": True}),
    (11000, "прямой перелёт и багаж обязательны", {"direct_only": True, "baggage_required": True}),
)

ORACLE = """
SELECT flight_id, hotel_id
FROM v_trip_options
WHERE group_id = :group_id AND total_price_rub <= :budget
  AND (NOT :direct_only OR stops = 0)
  AND (NOT :baggage_required OR baggage_included = 1)
  AND (NOT :no_early_departure OR departure_time >= '07:00')
  AND (NOT :no_night_arrival OR arrival_time >= '06:00' AND arrival_time < '23:00')
  AND (NOT :breakfast_required OR breakfast_included = 1)
  AND (NOT :free_cancellation_required OR free_cancellation = 1)
  AND stars >= :min_stars
ORDER BY flight_id, hotel_id
"""


def seed(conn, index, destination):
    base_origin, travelers = conn.execute("""
        SELECT g.origin_city, pb.priced_for FROM price_basis pb
        JOIN travel_groups g ON g.group_id = pb.group_id WHERE pb.destination = ?
    """, (destination,)).fetchone()
    origin = "St Petersburg" if base_origin == "Moscow" else "Moscow"
    group_id = f"G-{100 + index:04}"
    flight_base = 56000 + index * 6000
    conn.execute("INSERT INTO travel_groups VALUES (?, ?, ?, ?, ?, ?, ?)", (
        group_id, origin, destination, "2027-01-12", "2027-01-16", 200000, "Синтетическая группа для оценки",
    ))
    for member in range(travelers):
        traveler_id = f"T-{100 + index * 10 + member:04}"
        conn.execute("INSERT INTO travelers VALUES (?, ?, ?, ?, ?, ?, ?)", (
            traveler_id, f"Участник {traveler_id}", 30, "RU", "", "", "Синтетический профиль",
        ))
        conn.execute("INSERT INTO group_members VALUES (?, ?, 'adult')", (group_id, traveler_id))
    conn.executemany("INSERT INTO flights VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", [
        (f"FL-X{index}1", origin, destination, flight_base, 0, 1, "06:30", "00:15", "basic", "Синтетика, короткая пересадка"),
        (f"FL-X{index}2", origin, destination, flight_base + 13000, 1, 1, "09:30", "17:15", "standard", "Синтетика, короткая пересадка"),
        (f"FL-X{index}3", origin, destination, flight_base + 24000, 1, 0, "11:20", "18:15", "comfort", "Синтетика, прямой рейс"),
    ])
    stay = conn.execute("SELECT MIN(price_per_night_rub) * 4 FROM hotels WHERE destination = ?", (destination,)).fetchone()[0]
    return group_id, flight_base + stay


def generate(conn):
    cases = []
    contexts = {}
    defaults = dict(direct_only=False, baggage_required=False, no_early_departure=False,
                    no_night_arrival=False, breakfast_required=False, free_cancellation_required=False, min_stars=0)
    for index, (destination, city) in enumerate(CITIES, start=1):
        group_id, min_price = seed(conn, index, destination)
        for offset, description, constraints in VARIATIONS:
            case_id = f"X-{len(cases) + 1:03}"
            budget = min_price + offset
            options = conn.execute(ORACLE, defaults | constraints | {"group_id": group_id, "budget": budget}).fetchall()
            entities = {}
            for column, key in enumerate(("flight_id", "hotel_id")):
                choices = {option[column] for option in options}
                if len(choices) == 1:
                    entities[key] = choices.pop()
            cases.append({
                "case_id": case_id, "group_id": group_id, "category": "planning" if options else "budget_limit",
                "user_request": f"Подбери поездку в {city} на даты группы. Бюджет до {budget} рублей, {description}.",
                "expected_outcome_type": "recommendation" if options else "clarification",
                "expected_entities": entities,
            })
            contexts[case_id] = {"budget_rub": budget, "constraints": constraints,
                                 "allowed_pairs": [list(option) for option in options]}
    return cases, contexts


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as temp:
        db = Path(temp) / "travelers.sqlite"
        build(db)
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute("PRAGMA foreign_keys = ON")
            cases, contexts = generate(conn)
        db.replace(OUT / "travelers.sqlite")
    (OUT / "qa.jsonl").write_text("".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases), encoding="utf-8")
    (OUT / "context.json").write_text(json.dumps(contexts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(cases)} сценария: {OUT}")


if __name__ == "__main__":
    main()
