"""Подбор веера вариантов под заявку: не один ответ, а 2-3 с разбивкой и сравнением.

Стратегия — лучшее в рамках бюджета, а не самое дешёвое: показываем эконом,
оптимальный (отель классом выше, ближе к бюджету) и тур, если он выгоден.
У каждого варианта разбивка цены и ключевые черты; плюс подсказки «что если».
Движок подбора (rules.select_plan) не трогаем — здесь только формирование подборки.
"""

from dataclasses import dataclass, field

from travel_agent.agent.rules import (
    TOUR_PREMIUM_MAX, _flight_label, _hotel_label, hotel_violations, is_night, pair_violations,
)
from travel_agent.agent.schemas import Constraints


@dataclass
class Option:
    label: str
    flight: dict
    hotel: dict
    flight_total: int
    hotel_total: int
    total: int
    tour_id: str | None = None
    tour_note: str | None = None
    features: list[str] = field(default_factory=list)
    within_budget: bool = True
    includes_transfer: bool = False


def _features(hotel: dict, flight: dict) -> list[str]:
    tags = [f"{hotel['stars']}*"]
    tags.append("с багажом" if flight["baggage_included"] else "ручная кладь")
    tags.append("прямой" if flight.get("is_direct") else "с пересадкой")
    if hotel.get("breakfast_included"):
        tags.append("завтрак")
    for col, name in (("pool", "бассейн"), ("sauna", "сауна"), ("beach", "у моря"),
                      ("air_conditioning", "кондиционер"), ("free_cancellation", "отмена")):
        if hotel.get(col):
            tags.append(name)
    return tags


def _feasible(search: dict, constraints: Constraints) -> list[tuple]:
    flights = {f["flight_id"]: f for f in search["flights"]}
    hotels = {h["hotel_id"]: h for h in search["hotels"]}
    budget = search["request"]["budget_rub"]
    out = []
    for o in search["trip_options"]:
        f, h, total = flights[o["flight_id"]], hotels[o["hotel_id"]], o["total_price_rub"]
        if pair_violations(f, h, constraints, total, budget):
            continue
        if constraints.no_night_arrival and is_night(f["arrival_time"]):
            continue
        out.append((o, f, h, total))
    return out


def build_options(search: dict, constraints: Constraints, *, tour_requested: bool = False) -> list[Option]:
    """Собрать до трёх несхожих вариантов в рамках бюджета, от дешёвого к топовому."""
    feasible = _feasible(search, constraints)
    if not feasible:
        return []
    by_price = sorted(feasible, key=lambda x: x[3])
    cheapest = by_price[0]
    priciest = by_price[-1]  # самый дорогой в бюджете = «лучшее под бюджет»

    chosen = []
    seen = set()

    def add(label, item):
        o, f, h, total = item
        key = (f["flight_id"], h["hotel_id"])
        if key in seen:
            return
        seen.add(key)
        chosen.append(Option(
            label=label, flight=f, hotel=h,
            flight_total=o["flight_total_rub"], hotel_total=o["hotel_total_rub"],
            total=total, features=_features(h, f), within_budget=total <= search["request"]["budget_rub"],
        ))

    add("Экономный", cheapest)
    # «Лучшее под бюджет» — по возможности другой рейс, чтобы веер показывал разное время вылета
    other = [item for item in feasible if item[1]["flight_id"] != cheapest[1]["flight_id"]]
    best_under = max(other or feasible, key=lambda x: (x[2]["stars"], x[2]["rating"], x[3]))
    if (best_under[1]["flight_id"], best_under[2]["hotel_id"]) != (cheapest[1]["flight_id"], cheapest[2]["hotel_id"]):
        add("Лучшее под бюджет", best_under)

    # Тур, если он проходит по бюджету и доступен
    for tour in search["tours"]:
        if not tour.get("price_valid_for_group_size"):
            continue
        total = tour["total_price_rub"]
        if total is None or total > search["request"]["budget_rub"]:
            continue
        flights = {f["flight_id"]: f for f in search["flights"]}
        hotels = {h["hotel_id"]: h for h in search["hotels"]}
        f, h = flights.get(tour["flight_id"]), hotels.get(tour["hotel_id"])
        if not f or not h or pair_violations(f, h, constraints, total, search["request"]["budget_rub"]):
            continue
        if constraints.no_night_arrival and is_night(f["arrival_time"]):
            continue
        if constraints.with_child and not tour_requested:
            continue
        separate = f["flight_total_rub"] + h["hotel_total_rub"]
        if separate > 0 and (total - separate) / separate > TOUR_PREMIUM_MAX and not tour_requested:
            continue
        chosen.append(Option(
            label="Пакетный тур", flight=f, hotel=h,
            flight_total=f["flight_total_rub"], hotel_total=h["hotel_total_rub"],
            total=total, tour_id=tour["tour_id"], tour_note=tour.get("notes"),
            features=_features(h, f), within_budget=True,
            includes_transfer=bool(tour.get("includes_transfer")),
        ))
        break
    return chosen


def _hotel_features(hotel: dict) -> list[str]:
    tags = [f"{hotel['stars']}*"]
    if hotel.get("breakfast_included"):
        tags.append("завтрак")
    for col, name in (("pool", "бассейн"), ("sauna", "сауна"), ("beach", "у моря"),
                      ("air_conditioning", "кондиционер"), ("free_cancellation", "отмена")):
        if hotel.get(col):
            tags.append(name)
    return tags


def build_hotel_options(search: dict, constraints: Constraints) -> list[Option]:
    """Веер вариантов только отеля, когда перелёт не нужен."""
    budget = search["request"]["budget_rub"]
    feasible = [h for h in search["hotels"]
                if not hotel_violations(h, constraints) and h["hotel_total_rub"] <= budget]
    if not feasible:
        return []
    by_price = sorted(feasible, key=lambda h: h["hotel_total_rub"])
    chosen = []

    def add(label, hotel):
        chosen.append(Option(
            label=label, flight={}, hotel=hotel, flight_total=0,
            hotel_total=hotel["hotel_total_rub"], total=hotel["hotel_total_rub"],
            features=_hotel_features(hotel), within_budget=True,
        ))

    add("Экономный", by_price[0])
    best = max(feasible, key=lambda h: (h["stars"], h["rating"], h["hotel_total_rub"]))
    if best["hotel_total_rub"] > by_price[0]["hotel_total_rub"]:
        add("Лучшее под бюджет", best)
    return chosen


def min_feasible_total(search: dict, constraints: Constraints, *, flight_needed: bool = True) -> int | None:
    """Минимально возможная цена под ограничения заявки, без учёта бюджета."""
    if not flight_needed:
        totals = [h["hotel_total_rub"] for h in search["hotels"] if not hotel_violations(h, constraints)]
        return min(totals) if totals else None
    flights = {f["flight_id"]: f for f in search["flights"]}
    hotels = {h["hotel_id"]: h for h in search["hotels"]}
    totals = [o["total_price_rub"] for o in search["trip_options"]
              if not pair_violations(flights[o["flight_id"]], hotels[o["hotel_id"]],
                                     constraints, o["total_price_rub"], 10**12)
              and not (constraints.no_night_arrival and is_night(flights[o["flight_id"]]["arrival_time"]))]
    return min(totals) if totals else None


def upgrade_hints(search: dict, constraints: Constraints, chosen: list[Option]) -> list[str]:
    """Подсказки «что если»: багаж и отель классом выше, если это доступно в бюджете."""
    if not chosen:
        return []
    hints = []
    base = min(chosen, key=lambda o: o.total)
    feasible = _feasible(search, constraints)

    if not base.flight["baggage_included"]:
        with_bag = [item for item in feasible
                    if item[1]["baggage_included"] and item[2]["hotel_id"] == base.hotel["hotel_id"]]
        if with_bag:
            diff = min(item[3] for item in with_bag) - base.total
            if diff > 0:
                hints.append(f"добавить багаж — примерно +{diff} ₽")

    higher = [item for item in feasible if item[2]["stars"] > base.hotel["stars"]]
    if higher:
        cheapest_higher = min(higher, key=lambda x: x[3])
        diff = cheapest_higher[3] - base.total
        stars = cheapest_higher[2]["stars"]
        if diff > 0:
            hints.append(f"отель {stars}* вместо {base.hotel['stars']}* — примерно +{diff} ₽")
    return hints
