"""Собрать датасет под нашу схему из реальных данных OpenFlights.

Берём направления, куда реально летают из Москвы, реальные коды IATA,
и генерируем группы/рейсы/отели по ним. Города и коды — настоящие,
цены и отели — синтетика, поскольку OpenFlights их не содержит.
"""

import csv
import json
import random
from pathlib import Path

BASE = Path(".runtime/intake")
OUT = Path(".runtime/openflights")

RU_NAMES = {
    "Moscow": "Москва", "Khabarovsk": "Хабаровск", "Rostov": "Ростов",
    "Arkhangelsk": "Архангельск", "Irkutsk": "Иркутск", "Kemorovo": "Кемерово",
    "Novy Urengoy": "Новый Уренгой", "Novokuznetsk": "Новокузнецк",
    "Kharkov": "Харьков", "Delhi": "Дели", "Amsterdam": "Амстердам",
    "Larnaca": "Ларнака", "New York": "Нью-Йорк", "Rome": "Рим",
    "Copenhagen": "Копенгаген", "Guangzhou": "Гуанчжоу", "Stockholm": "Стокгольм",
    "Paris": "Париж", "Ulan Bator": "Улан-Батор", "Zagreb": "Загреб",
    "Munich": "Мюнхен", "Los Angeles": "Лос-Анджелес", "Seoul": "Сеул",
    "Zurich": "Цюрих", "Warsaw": "Варшава",
}


def load_airports() -> dict[str, dict]:
    airports = {}
    with (BASE / "airports.dat").open(encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            iata, city, country = row[4], row[2], row[3]
            if iata and iata != "\\N" and city:
                airports[iata] = {"city": city, "country": country}
    return airports


def routes_from(airports: dict[str, dict], origin: str) -> list[tuple[str, str]]:
    found = []
    with (BASE / "routes.dat").open(encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if row[2] == origin and row[4] in airports and row[4] != origin:
                found.append((origin, row[4]))
    return sorted(set(found))


def write(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    airports = load_airports()
    routes = routes_from(airports, "SVO")
    rng = random.Random(42)
    targets = rng.sample(routes, min(24, len(routes)))

    travelers, groups, members, prefs = [], [], [], []
    flights, hotels, tours, tour_flights, cities = [], [], [], [], []
    qa = []
    traveler_no = 0
    for group_no, (origin, dest) in enumerate(targets, start=1):
        group_id = f"OF-{group_no:02d}"
        size = rng.choice([1, 2, 2, 3])
        member_ids = []
        for _ in range(size):
            traveler_no += 1
            traveler_id = f"OT-{traveler_no:03d}"
            member_ids.append(traveler_id)
            travelers.append({
                "traveler_id": traveler_id, "full_name": f"Пассажир {traveler_no}",
                "age": rng.choice([28, 33, 41, 45, 38]), "citizenship": "RU",
                "home_airport": origin, "loyalty_program": "", "notes": "",
            })
            members.append({"group_id": group_id, "traveler_id": traveler_id, "role_in_group": "adult"})
        city = airports[dest]["city"]
        nights = rng.choice([4, 5, 5, 6])
        budget = rng.choice([180000, 200000, 240000, 280000, 320000])
        groups.append({
            "group_id": group_id, "origin_city": "Moscow", "destination": dest,
            "start_date": f"2026-{rng.choice(['05', '06', '07', '08', '09'])}-{rng.choice(['03', '08', '12'])}",
            "end_date": "", "budget_rub": budget, "group_comment": f"Поездка в {city}",
        })
        start = groups[-1]["start_date"]
        from datetime import date, timedelta
        groups[-1]["end_date"] = (date.fromisoformat(start) + timedelta(days=nights)).isoformat()
        prefs.append({"traveler_id": member_ids[0], "preference_type": "meal",
                      "preference_value": "breakfast", "comment": "Завтрак важен"})
        for offset, stops in enumerate((0, 1, 2)):
            base_price = rng.choice([42000, 52000, 61000, 74000])
            flights.append({
                "flight_id": f"OF{group_no:02d}-{offset}",
                "origin_city": "Moscow", "destination": dest,
                "price_rub": base_price + offset * 3000,
                "baggage_included": 0 if (offset == 0 and base_price < 60000) else 1,
                "stops": stops,
                "departure_time": ["09:10", "05:40", "21:30"][offset],
                "arrival_time": ["13:00", "12:20", "23:50"][offset],
                "fare_type": "standard" if offset else "basic",
                "notes": ["Прямой рейс", "Короткая пересадка", "Длинная пересадка"][offset],
            })
        for offset, (stars, rating) in enumerate(((5, 9.1), (4, 8.2), (3, 7.3))):
            hotels.append({
                "hotel_id": f"OH{group_no:02d}-{offset}", "destination": dest,
                "stars": stars, "price_per_night_rub": 6000 + stars * 3000,
                "breakfast_included": 1 if stars > 3 else 0,
                "free_cancellation": 1 if stars == 5 else 0,
                "rating": rating, "notes": ["Центр", "У моря", "Шумный район"][offset],
            })
        tours.append({
            "tour_id": f"OTR-{group_no:02d}", "destination": dest,
            "total_price_rub": budget - 20000, "includes_flight": 1,
            "includes_transfer": 1, "hotel_id": f"OH{group_no:02d}-1", "notes": f"Пакет в {city}",
        })
        tour_flights.append({"tour_id": f"OTR-{group_no:02d}", "flight_id": f"OF{group_no:02d}-0",
                             "basis": "assumption"})
        cities.append({"alias": city.casefold(), "code": dest})
        if city in RU_NAMES:
            cities.append({"alias": RU_NAMES[city].casefold(), "code": dest})
        qa.append({
            "case_id": f"OF-{group_no}", "category": "planning", "group_id": group_id,
            "user_request": f"Подбери поездку в {city}", "expected_outcome_type": "recommendation",
            "expected_entities": {},
        })

    write("travelers.csv", travelers)
    write("travel_groups.csv", groups)
    write("group_members.csv", members)
    write("traveler_preferences.csv", prefs)
    write("flights.csv", flights)
    write("hotels.csv", hotels)
    write("tours.csv", tours)
    write("tour_flights.csv", tour_flights)
    write("cities.csv", cities)
    (OUT / "qa.jsonl").write_text(
        "\n".join(json.dumps(case, ensure_ascii=False) for case in qa) + "\n", encoding="utf-8"
    )
    (OUT / "evaluation_context.json").write_text("{}\n", encoding="utf-8")
    print(json.dumps({
        "groups": len(groups), "travelers": len(travelers), "flights": len(flights),
        "hotels": len(hotels), "tours": len(tours), "cases": len(qa),
        "destinations": [g["destination"] for g in groups],
        "cities": [c["alias"] for c in cities],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
