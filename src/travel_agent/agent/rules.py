import re

from travel_agent.agent.schemas import Constraints, PlanCandidate, RuleRef

EARLY_DEPARTURE_BEFORE = "07:00"
NIGHT_FROM = "23:00"
NIGHT_TO = "06:00"
LONG_LAYOVER_HOURS = 4
LONG_TRIP_NIGHTS = 7
TOUR_PREMIUM_MAX = 0.10
BAGGAGE_PRICE_DIFF_EXPLAIN = 0.15
RATING_FALLBACK_MIN = 7.5

PREFERENCE_MAP = {
    ("departure_time", "daytime"): "no_early_departure",
    ("meal", "breakfast"): "breakfast_required",
    ("flight", "avoid_night_arrival"): "no_night_arrival",
    ("hotel_style", "quiet_beach"): "quiet_beach",
    ("baggage", "included"): "baggage_required",
    ("cancellation", "free"): "free_cancellation_required",
    ("flight", "direct"): "direct_only",
    ("location", "city_center"): "city_center",
}
TRAVELER_COMMENT_FLAGS = {
    "breakfast_required": r"\b(?<!не )(?:нужен|важен|обязателен) завтрак\b|\bзавтрак (?:нужен|важен|обязателен)\b",
    "free_cancellation_required": r"\b(?<!не )(?:нужна|важна|обязательна) бесплатная отмена\b|\bбесплатная отмена (?:нужна|важна|обязательна)\b",
    "baggage_required": r"\b(?<!не )(?:нужен|важен|обязателен) багаж\b|\bбагаж (?:нужен|важен|обязателен|обязательно включен)\b",
    "direct_only": r"\bтолько прям\w* (?:рейс\w*|перелет\w*)|\bбез пересадок\b",
    "no_early_departure": r"\bбез ранн\w* вылет\w*|\bизбега\w* (?:ранн\w* вылет\w*|вылет\w* до 07:00)",
    "no_night_arrival": r"\b(?:без|нежелательн\w*) ночн\w* прилет\w*",
    "quiet_hotel": r"\bне люб\w* шум\w*|\bбез шум\w*|\b(?:тих|спокойн)\w* отел\w*",
    "quiet_beach": r"\bпляжн\w* отдых\w*|\bотел\w* у моря\b",
    "city_center": r"\bотел\w* (?:в центре|ближе к центру)\b",
    "pool_required": r"\b(?:с )?бассейн\w*|\bнужен бассейн\b",
    "sauna_required": r"\bсаун\w*|\bбан\w*(?:\s|$)|\bспа\b|\bspa\b",
    "air_conditioning_required": r"\bкондиционер\w*|\bс кондиционером\b",
    "parking_required": r"\bпарковк\w*|\bс парковкой\b|\bместо для машин\w*",
    "beach_required": r"\bу (?:самого )?мор\w*|\bна берегу\b|\bпервая линия\b|\bс пляжем\b",
    "family_room_required": r"\bсемейн\w* номер\w*|\bномер для семьи\b",
}
SHORT_LAYOVER_COMMENT = (
    r"\bбез длинн\w* пересад\w*|\bплохо перенос\w* (?:длинн\w* )?пересад\w*|"
    r"\bпересад\w* (?:не (?:более|дольше)|до) 2 (?:ч\b|час\w*)|"
    r"\bпересад\w* длиннее 2 (?:ч\b|час\w*) нежелательн\w*"
)
NOISY_HOTEL = r"\b(?:рядом с|у|возле) ночн\w* клуб\w*|(?<!не )\bшумн\w* (?:район\w*|улиц\w*|номер\w*)"


def _minutes(clock: str) -> int:
    hour, minute = clock.split(":")
    return int(hour) * 60 + int(minute)


def is_early(departure_time: str) -> bool:
    return _minutes(departure_time) < _minutes(EARLY_DEPARTURE_BEFORE)


def is_night(arrival_time: str) -> bool:
    minutes = _minutes(arrival_time)
    return minutes >= _minutes(NIGHT_FROM) or minutes < _minutes(NIGHT_TO)


def layover_class(flight: dict) -> str:
    if flight.get("stops", 0) == 0:
        return "direct"
    notes = (flight.get("notes") or "").lower()
    if "длинн" in notes or "почти 5" in notes:
        return "long"
    if "коротк" in notes:
        return "short"
    return "unknown"


def _has_child(travelers: list[dict]) -> bool:
    return any(
        member.get("role_in_group") == "child" or member.get("age", 99) < 7
        for member in travelers
    )


def has_risk(travelers: list[dict]) -> bool:
    return any(
        preference["preference_type"] == "restriction"
        and preference["preference_value"] == "visa_check"
        for member in travelers
        for preference in member.get("preferences", [])
    )


def _apply_comment(constraints: Constraints, comment: str) -> None:
    text = (comment or "").lower()
    if "только прямой" in text or "только прямые" in text:
        constraints.direct_only = True
    if "5*" in text or "только 5" in text:
        constraints.min_stars = max(constraints.min_stars, 5)
    if "без ночных" in text or "без ночного" in text:
        constraints.no_night_arrival = True
    if "завтрак" in text:
        constraints.breakfast_required = True
    if "бесплатн" in text and "отмен" in text:
        constraints.free_cancellation_required = True
    if "багаж" in text:
        constraints.baggage_required = True


def _apply_traveler_comment(constraints: Constraints, comment: str | None) -> None:
    text = " ".join((comment or "").casefold().replace("ё", "е").split())
    for field_name, pattern in TRAVELER_COMMENT_FLAGS.items():
        if re.search(pattern, text):
            setattr(constraints, field_name, True)
    stars = re.findall(r"\b(?:не ниже|минимум|только|от|отел\w*)\s+([1-5])\s*(?:\*|звезд\w*)", text)
    if stars:
        constraints.min_stars = max(constraints.min_stars, *(int(value) for value in stars))
    if re.search(SHORT_LAYOVER_COMMENT, text):
        constraints.max_layover_hours = min(constraints.max_layover_hours or 2.0, 2.0)


def merge_constraints(search: dict, request: Constraints) -> Constraints:
    merged = Constraints(**request.to_dict())
    travelers = search["travelers"]
    for member in travelers:
        _apply_traveler_comment(merged, member.get("notes"))
        for preference in member.get("preferences", []):
            key = (preference["preference_type"], preference["preference_value"])
            field_name = PREFERENCE_MAP.get(key)
            if field_name:
                setattr(merged, field_name, True)
            if key == ("hotel_class", "4plus"):
                merged.min_stars = max(merged.min_stars, 4)
            if key == ("layover", "max_2h"):
                merged.max_layover_hours = min(merged.max_layover_hours or 2.0, 2.0)
            _apply_traveler_comment(merged, preference.get("comment"))
    _apply_comment(merged, search["request"].get("group_comment", ""))
    if _has_child(travelers) or search["request"]["nights"] >= LONG_TRIP_NIGHTS:
        merged.baggage_required = True
    return merged


def hotel_violations(hotel: dict, constraints: Constraints) -> list[str]:
    violations = []
    if constraints.min_stars and hotel["stars"] < constraints.min_stars:
        violations.append("min_stars")
    if constraints.breakfast_required and not hotel["breakfast_included"]:
        violations.append("breakfast")
    if constraints.free_cancellation_required and not hotel["free_cancellation"]:
        violations.append("free_cancellation")
    if constraints.quiet_hotel and re.search(NOISY_HOTEL, (hotel.get("notes") or "").casefold()):
        violations.append("noisy_hotel")
    if constraints.min_rating and hotel["rating"] < constraints.min_rating:
        violations.append("min_rating")
    for field_name, column, tag in (
        ("pool_required", "pool", "pool"),
        ("sauna_required", "sauna", "sauna"),
        ("air_conditioning_required", "air_conditioning", "air_conditioning"),
        ("parking_required", "parking", "parking"),
        ("beach_required", "beach", "beach"),
        ("family_room_required", "family_room", "family_room"),
    ):
        if getattr(constraints, field_name) and not hotel.get(column):
            violations.append(tag)
    return violations


def pair_violations(flight: dict, hotel: dict, constraints: Constraints, total: int, budget: int) -> list[str]:
    violations = []
    if constraints.direct_only and not flight.get("is_direct"):
        violations.append("direct_only")
    violations.extend(hotel_violations(hotel, constraints))
    if constraints.baggage_required and not flight["baggage_included"]:
        violations.append("baggage")
    if constraints.no_early_departure and is_early(flight["departure_time"]):
        violations.append("early_departure")
    if constraints.max_layover_hours is not None:
        kind = layover_class(flight)
        if kind == "long":
            violations.append("long_layover")
        elif kind == "unknown" and flight.get("stops", 0) > 0 and constraints.max_layover_hours <= 2:
            violations.append("layover_unknown")
    if total > budget:
        violations.append("budget")
    return violations


def _score(flight: dict, hotel: dict, constraints: Constraints, total: int) -> float:
    score = -total / 100000.0 + hotel["rating"] * 0.05
    notes = (hotel.get("notes") or "").lower()
    if constraints.quiet_beach and ("пляж" in notes or "море" in notes):
        score += 0.3
    if constraints.city_center and "центр" in notes:
        score += 0.3
    if is_night(flight["arrival_time"]) and "поздн" in notes:
        score += 0.3
    if flight.get("is_direct"):
        score += 0.1
    return score


def _refs(*sections: tuple[str, str]) -> list[RuleRef]:
    return [RuleRef(source=source, section=section) for source, section in sections]


def _flight_label(flight: dict) -> str:
    airline = (flight.get("airline") or "").strip()
    route = f"{flight.get('origin_city', '')}→{flight.get('destination', '')}".strip("→")
    head = airline or flight["flight_id"]
    tail = f", {route}" if route else ""
    return f"{head} {flight['departure_time']}–{flight['arrival_time']}{tail}"


def _hotel_label(hotel: dict) -> str:
    name = (hotel.get("name") or "").strip()
    return name or hotel["hotel_id"]


def select_plan(
    search: dict,
    constraints: Constraints,
    *,
    tour_requested: bool = False,
    relax_night: bool = False,
) -> PlanCandidate | None:
    request = search["request"]
    budget = request["budget_rub"]
    flights = {flight["flight_id"]: flight for flight in search["flights"]}
    hotels = {hotel["hotel_id"]: hotel for hotel in search["hotels"]}

    feasible = []
    for option in search["trip_options"]:
        flight = flights[option["flight_id"]]
        hotel = hotels[option["hotel_id"]]
        total = option["total_price_rub"]
        violations = pair_violations(flight, hotel, constraints, total, budget)
        if violations:
            continue
        feasible.append((option, flight, hotel, total))

    prefer_daytime = constraints.no_night_arrival and not relax_night
    night_violation = False
    if prefer_daytime:
        daytime = [item for item in feasible if not is_night(item[1]["arrival_time"])]
        if daytime:
            feasible = daytime
        elif feasible:
            night_violation = True

    best = None
    if feasible:
        option, flight, hotel, total = max(
            feasible, key=lambda item: (_score(item[1], item[2], constraints, item[3]), -item[3])
        )
        violations = ["night_arrival_no_alternative"] if night_violation else []
        best = PlanCandidate(
            flight_id=flight["flight_id"],
            hotel_id=hotel["hotel_id"],
            total_price_rub=total,
            within_budget=total <= budget,
            violations=violations,
            score=_score(flight, hotel, constraints, total),
            rationale_parts=[
                f"перелёт {_flight_label(flight)} ({flight['flight_total_rub']} ₽)",
                f"отель «{_hotel_label(hotel)}» {hotel['stars']}* ({hotel['hotel_total_rub']} ₽)",
                f"итого {total} ₽ при бюджете {budget} ₽",
            ],
            rule_refs=_refs(
                ("data/documents/02_baggage_and_fares.md", "Время вылета и пересадки"),
                ("data/documents/03_hotel_policy.md", "Базовые требования"),
            ),
        )

    tour = _select_tour(search, constraints, flights, hotels, budget, tour_requested, prefer_daytime)
    if tour is not None and (not tour.violations or best is None or best.violations):
        return tour
    return best


def _select_tour(
    search: dict,
    constraints: Constraints,
    flights: dict,
    hotels: dict,
    budget: int,
    tour_requested: bool,
    prefer_daytime: bool,
) -> PlanCandidate | None:
    child = _has_child(search["travelers"])
    night_fallback = None
    for tour in search["tours"]:
        if not tour.get("price_valid_for_group_size"):
            continue
        total = tour["total_price_rub"]
        if total is None or total > budget:
            continue
        flight = flights.get(tour["flight_id"])
        hotel = hotels.get(tour["hotel_id"])
        if flight is None or hotel is None:
            continue
        if pair_violations(flight, hotel, constraints, total, budget):
            continue
        if child and not tour_requested:
            continue
        separate = flight["flight_total_rub"] + hotel["hotel_total_rub"]
        if separate <= 0:
            continue
        premium = (total - separate) / separate
        if premium > TOUR_PREMIUM_MAX and not tour_requested:
            continue
        refs = _refs(("data/documents/04_package_tours.md", "Когда предлагать тур"))
        if tour.get("flight_link_basis") == "assumption":
            refs.append(RuleRef(source="data/documents/04_package_tours.md", section="Ограничения"))
        candidate = PlanCandidate(
            flight_id=flight["flight_id"],
            hotel_id=hotel["hotel_id"],
            tour_id=tour["tour_id"],
            total_price_rub=total,
            within_budget=total <= budget,
            violations=[],
            score=_score(flight, hotel, constraints, total) + 0.2,
            rationale_parts=[
                f"пакетный тур {tour.get('notes') or tour['tour_id']} ({total} ₽)",
                f"раздельная сборка {separate} ₽, надбавка {premium * 100:.1f}%",
                f"перелёт {_flight_label(flight)}, отель «{_hotel_label(hotel)}» {hotel['stars']}*",
            ],
            rule_refs=refs,
        )
        if not prefer_daytime or not is_night(flight["arrival_time"]):
            return candidate
        if night_fallback is None:
            candidate.violations.append("night_arrival_no_alternative")
            night_fallback = candidate
    return night_fallback


def baggage_compromise(flights: list[dict]) -> str | None:
    with_baggage = [f for f in flights if f["baggage_included"]]
    without = [f for f in flights if not f["baggage_included"]]
    if not with_baggage or not without:
        return None
    cheap_with = min(f["flight_total_rub"] for f in with_baggage)
    cheap_without = min(f["flight_total_rub"] for f in without)
    if cheap_without <= 0:
        return None
    diff = (cheap_with - cheap_without) / cheap_without
    if 0 <= diff < BAGGAGE_PRICE_DIFF_EXPLAIN:
        return f"разница с багажом {diff * 100:.1f}% (<15%), объясните компромисс"
    return None
