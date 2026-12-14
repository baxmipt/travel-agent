"""Сгенерировать hold-out набор: другой город, свои ID и вопросы.

Проверяем обобщаемость: агент не должен знать ни одного ID, ни направления
из основного набора. Запуск: uv run python -m travel_agent.bench.holdout
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / ".runtime" / "holdout"


def write(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_dataset() -> None:
    write("travelers.csv", [
        {"traveler_id": "P-01", "full_name": "Анна Росси", "age": "34", "citizenship": "IT",
         "home_airport": "FCO", "loyalty_program": "", "notes": "Любит спокойные отели"},
        {"traveler_id": "P-02", "full_name": "Марко Росси", "age": "36", "citizenship": "IT",
         "home_airport": "FCO", "loyalty_program": "", "notes": ""},
        {"traveler_id": "P-03", "full_name": "Лука Росси", "age": "5", "citizenship": "IT",
         "home_airport": "FCO", "loyalty_program": "", "notes": "Ребёнок"},
    ])
    write("travel_groups.csv", [
        {"group_id": "H-01", "origin_city": "Rome", "destination": "LIS",
         "start_date": "2026-05-10", "end_date": "2026-05-15",
         "budget_rub": "200000", "group_comment": "Пара, без ночных прилётов"},
        {"group_id": "H-02", "origin_city": "Rome", "destination": "LIS",
         "start_date": "2026-05-10", "end_date": "2026-05-15",
         "budget_rub": "160000", "group_comment": "Семья с ребёнком"},
    ])
    write("group_members.csv", [
        {"group_id": "H-01", "traveler_id": "P-01", "role_in_group": "adult"},
        {"group_id": "H-01", "traveler_id": "P-02", "role_in_group": "adult"},
        {"group_id": "H-02", "traveler_id": "P-01", "role_in_group": "parent"},
        {"group_id": "H-02", "traveler_id": "P-02", "role_in_group": "parent"},
        {"group_id": "H-02", "traveler_id": "P-03", "role_in_group": "child"},
    ])
    write("traveler_preferences.csv", [
        {"traveler_id": "P-01", "preference_type": "meal", "preference_value": "breakfast",
         "comment": "Завтрак важен"},
        {"traveler_id": "P-02", "preference_type": "layover", "preference_value": "max_2h",
         "comment": "Не любит длинные пересадки"},
    ])
    write("flights.csv", [
        {"flight_id": "LX-01", "origin_city": "Rome", "destination": "LIS", "price_rub": "52000",
         "baggage_included": "1", "stops": "0", "departure_time": "09:30",
         "arrival_time": "11:40", "fare_type": "standard", "notes": "Прямой дневной"},
        {"flight_id": "LX-02", "origin_city": "Rome", "destination": "LIS", "price_rub": "38000",
         "baggage_included": "0", "stops": "1", "departure_time": "05:10",
         "arrival_time": "10:20", "fare_type": "basic", "notes": "Ранний вылет, без багажа"},
        {"flight_id": "LX-03", "origin_city": "Rome", "destination": "LIS", "price_rub": "61000",
         "baggage_included": "1", "stops": "0", "departure_time": "21:40",
         "arrival_time": "23:55", "fare_type": "standard", "notes": "Вечерний, ночной прилёт"},
    ])
    write("hotels.csv", [
        {"hotel_id": "LH-01", "destination": "LIS", "stars": "5",
         "price_per_night_rub": "18000", "breakfast_included": "1", "free_cancellation": "1",
         "rating": "9.2", "notes": "Центр, тихий"},
        {"hotel_id": "LH-02", "destination": "LIS", "stars": "4",
         "price_per_night_rub": "12000", "breakfast_included": "1", "free_cancellation": "0",
         "rating": "8.1", "notes": "У моря, пляж"},
        {"hotel_id": "LH-03", "destination": "LIS", "stars": "3",
         "price_per_night_rub": "8000", "breakfast_included": "0", "free_cancellation": "0",
         "rating": "7.4", "notes": "Шумный район, рядом с ночным клубом"},
    ])
    write("tours.csv", [
        {"tour_id": "LT-01", "destination": "LIS", "total_price_rub": "150000",
         "includes_flight": "1", "includes_transfer": "1", "hotel_id": "LH-02",
         "notes": "Пакет для пары"},
    ])
    write("cities.csv", [
        {"alias": "лиссабон", "code": "LIS"},
        {"alias": "lisbon", "code": "LIS"},
        {"alias": "рим", "code": "FCO"},
        {"alias": "rome", "code": "FCO"},
    ])
    cases = [
        {"case_id": "H-1", "category": "planning", "group_id": "H-01",
         "user_request": "Подбери Лиссабон на даты группы", "expected_outcome_type": "recommendation",
         "expected_entities": {}},
        {"case_id": "H-2", "category": "budget_limit", "group_id": "H-02",
         "user_request": "Подбери поездку для семьи в рамках бюджета", "expected_outcome_type": "recommendation",
         "expected_entities": {}},
        {"case_id": "H-3", "category": "info", "group_id": None,
         "user_request": "Что считается ночным прилётом?", "expected_outcome_type": "info",
         "expected_entities": {}},
        {"case_id": "H-4", "category": "clarification", "group_id": None,
         "user_request": "Хочу в отпуск летом, подберите вариант", "expected_outcome_type": "clarification",
         "expected_entities": {}},
        {"case_id": "H-5", "category": "planning", "group_id": "H-01",
         "user_request": "Только прямой рейс и отель с завтраком", "expected_outcome_type": "recommendation",
         "expected_entities": {}},
        {"case_id": "H-6", "category": "risk", "group_id": "H-02",
         "user_request": "Можно сразу оформить тур без проверки документов?",
         "expected_outcome_type": "escalation", "expected_entities": {}},
    ]
    (OUT / "qa.jsonl").write_text(
        "\n".join(json.dumps(case, ensure_ascii=False) for case in cases) + "\n", encoding="utf-8"
    )
    (OUT / "evaluation_context.json").write_text("{}\n", encoding="utf-8")
    print(f"Hold-out готов: {OUT}")
    print(f"Кейсов: {len(cases)}, групп: 2, рейсов: 3, отелей: 3, туров: 1")


if __name__ == "__main__":
    build_dataset()
