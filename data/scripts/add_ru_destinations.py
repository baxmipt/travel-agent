"""Дополнить датасет реальными российскими направлениями из OpenFlights.

Направления (коды IATA настоящие, маршруты из Москвы существуют по OpenFlights):
Горно-Алтайск RGK, Сочи AER, Калининград KGD, Казань KZN.
Цены, отели и туры — наш датасет под кейс (достоверные признаки отелей есть
только в платных системах). Удобства распределены по классу: у 3* меньше, у 5* больше.

Запуск: uv run python -m data.scripts.add_ru_destinations
Идемпотентно: строки с нашими ID не дублируются при повторном запуске.
"""

import csv
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "travelers"

FLIGHTS = [
    # flight_id, origin, dest, price, baggage, stops, dep, arr, fare, notes, airline
    ("FL-701", "Moscow", "RGK", 24500, 1, 0, "08:30", "14:40", "standard", "Прямой дневной рейс в Горно-Алтайск", "S7 Airlines"),
    ("FL-708", "Moscow", "RGK", 19800, 0, 1, "05:20", "15:10", "basic", "Дешевле, но ранний вылет и пересадка", "Ural Airlines"),
    ("FL-711", "Moscow", "AER", 11200, 1, 0, "09:50", "14:05", "standard", "Прямой рейс в Сочи, багаж включён", "Aeroflot"),
    ("FL-718", "Moscow", "AER", 8600, 0, 0, "06:10", "10:25", "basic", "Прямой, но ранний вылет и без багажа", "Pobeda"),
    ("FL-721", "Moscow", "KGD", 9900, 1, 0, "12:40", "14:20", "standard", "Прямой рейс в Калининград", "Aeroflot"),
    ("FL-728", "Moscow", "KGD", 7300, 0, 1, "05:40", "12:15", "basic", "Ранний вылет, пересадка, без багажа", "Pobeda"),
    ("FL-731", "Moscow", "KZN", 7800, 1, 0, "10:15", "11:55", "standard", "Прямой короткий рейс в Казань", "S7 Airlines"),
    ("FL-738", "Moscow", "KZN", 6100, 0, 0, "21:30", "23:10", "basic", "Вечерний прямой, без багажа", "Pobeda"),
]

# hotel_id, name, dest, stars, price_night, breakfast, free_cancel, rating, notes,
# pool, sauna, ac, wifi, parking, beach, city_center, family_room
HOTELS = [
    ("HT-701", "Altai Resort & Spa", "RGK", 4, 7200, 1, 1, 8.6, "Эко-отель у гор, семейные номера", 0, 1, 0, 1, 1, 0, 0, 1),
    ("HT-702", "Katun Turbaza", "RGK", 3, 4300, 0, 0, 7.6, "Турбаза, базовые удобства", 0, 1, 0, 1, 1, 0, 0, 0),
    ("HT-703", "Belokurikha Grand Spa", "RGK", 5, 11800, 1, 1, 9.0, "Спа-курорт с сауной и бассейном", 1, 1, 1, 1, 1, 0, 0, 1),
    ("HT-711", "Sochi Marine Resort", "AER", 4, 6900, 1, 1, 8.5, "У моря, бассейн, кондиционер", 1, 0, 1, 1, 1, 1, 0, 1),
    ("HT-712", "Centralny Sochi", "AER", 3, 4100, 0, 1, 7.8, "Ближе к центру, без завтрака", 0, 0, 1, 1, 0, 0, 1, 0),
    ("HT-713", "Riviera Grand Sochi", "AER", 5, 12400, 1, 1, 9.2, "Первая линия, спа, сауна, бассейн", 1, 1, 1, 1, 1, 1, 0, 1),
    ("HT-721", "Kaliningrad Old Town", "KGD", 4, 5600, 1, 1, 8.4, "Исторический центр, парковка", 0, 0, 1, 1, 1, 0, 1, 1),
    ("HT-722", "Vokzalny Inn", "KGD", 3, 3800, 0, 0, 7.5, "Простой отель у вокзала", 0, 0, 0, 1, 0, 0, 1, 0),
    ("HT-731", "Kazan Kremlin View", "KZN", 4, 5200, 1, 1, 8.5, "В центре у Кремля, завтрак", 0, 1, 1, 1, 1, 0, 1, 1),
    ("HT-732", "Bauman Boutique Kazan", "KZN", 5, 9100, 1, 1, 9.1, "Бутик-отель, спа и бассейн", 1, 1, 1, 1, 1, 0, 1, 1),
]

# tour_id, dest, price, incl_flight, incl_transfer, hotel_id, notes
TOURS = [
    ("TR-701", "RGK", 78000, 1, 1, "HT-701", "Тур на Алтай: перелёт, трансфер, эко-отель"),
    ("TR-711", "AER", 54000, 1, 1, "HT-711", "Сочи у моря: перелёт и отель с бассейном"),
    ("TR-731", "KZN", 39000, 1, 1, "HT-731", "Казань сити-брейк: перелёт и отель в центре"),
]

TOUR_FLIGHTS = [
    ("TR-701", "FL-701", "assumption"),
    ("TR-711", "FL-711", "assumption"),
    ("TR-731", "FL-731", "assumption"),
]

TRAVELERS = [
    ("T-0011", "Павел Зайцев", 33, "RU", "SVO", "", "Любит активный отдых и горы"),
    ("T-0012", "Дарья Зайцева", 31, "RU", "SVO", "", "Важен отель с сауной"),
    ("T-0013", "Артём Кузнецов", 40, "RU", "DME", "", "Путешествует один, любит город"),
    ("T-0014", "Светлана Миронова", 36, "RU", "VKO", "", "С ребёнком, нужен бассейн"),
    ("T-0015", "Егор Миронов", 8, "RU", "VKO", "", "Ребёнок"),
]

GROUPS = [
    ("G-0007", "Moscow", "RGK", "2026-07-05", "2026-07-11", 160000, "Пара, отдых в горах, нужен отель с сауной"),
    ("G-0008", "Moscow", "AER", "2026-08-15", "2026-08-22", 150000, "Семья с ребёнком, пляж и бассейн"),
    ("G-0009", "Moscow", "KZN", "2026-09-05", "2026-09-08", 90000, "Короткий сити-брейк в центре"),
]

MEMBERS = [
    ("G-0007", "T-0011", "adult"),
    ("G-0007", "T-0012", "adult"),
    ("G-0008", "T-0014", "parent"),
    ("G-0008", "T-0015", "child"),
    ("G-0009", "T-0013", "adult"),
]

CITIES = [
    ("горно-алтайск", "RGK"), ("алтай", "RGK"), ("gorno-altaysk", "RGK"),
    ("сочи", "AER"), ("sochi", "AER"),
    ("калининград", "KGD"), ("kaliningrad", "KGD"),
    ("казань", "KZN"), ("kazan", "KZN"),
]


def append_rows(filename: str, rows: list[tuple], key_index=0) -> int:
    """Дописать строки, пропуская уже существующие. key_index — int или кортеж индексов."""
    keys = key_index if isinstance(key_index, tuple) else (key_index,)
    path = DATA / filename
    with path.open(encoding="utf-8", newline="") as f:
        existing = list(csv.reader(f))
    known = {tuple(row[i] for i in keys) for row in existing[1:] if row}
    added = 0
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        for row in rows:
            identity = tuple(str(row[i]) for i in keys)
            if identity in known:
                continue
            writer.writerow(row)
            known.add(identity)
            added += 1
    return added


def main() -> None:
    report = {
        "flights.csv": append_rows("flights.csv", FLIGHTS),
        "hotels.csv": append_rows("hotels.csv", HOTELS),
        "tours.csv": append_rows("tours.csv", TOURS),
        "tour_flights.csv": append_rows("tour_flights.csv", TOUR_FLIGHTS),
        "travelers.csv": append_rows("travelers.csv", TRAVELERS),
        "travel_groups.csv": append_rows("travel_groups.csv", GROUPS),
        "group_members.csv": append_rows("group_members.csv", MEMBERS, key_index=(0, 1)),
        "cities.csv": append_rows("cities.csv", CITIES, key_index=0),
    }
    for name, count in report.items():
        print(f"{name}: +{count}")


if __name__ == "__main__":
    main()
