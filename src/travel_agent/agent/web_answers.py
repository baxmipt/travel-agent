import re

from travel_agent.agent.rules import _hotel_label, hotel_violations, is_night, pair_violations
from travel_agent.agent.schemas import Constraints
from travel_agent.agent.trip_request import DESTINATION_ALIASES, DESTINATIONS, MONEY, money_amount
from travel_agent.agent.web_boundaries import TRIP_ACTION
from travel_agent.db.tools import search_free_request


HOTEL_BLOCKERS = {
    "breakfast": "завтрак не включён в тариф",
    "free_cancellation": "нет бесплатной отмены",
    "noisy_hotel": "в каталоге отмечен шум",
    "quiet_unconfirmed": "тишина не подтверждена каталогом",
    "pool": "нет бассейна",
    "sauna": "нет сауны",
    "air_conditioning": "нет кондиционера",
    "parking": "нет парковки",
    "beach": "не подтверждено расположение у моря",
    "family_room": "нет семейного номера",
}


def hotel_filter_reason(search: dict, constraints: Constraints, *, current: dict | None = None) -> str:
    """Назвать подтверждённое ограничение по списку до применения фильтров."""
    catalog = search.get("catalog_hotels", search["hotels"])
    if not catalog:
        return "В каталоге по этому направлению нет отелей."
    others = [hotel for hotel in catalog if current is None or hotel["hotel_id"] != current["hotel_id"]]
    if current and not others:
        return f"В каталоге по этому направлению есть только отель «{_hotel_label(current)}»."
    if (current and constraints.family_room_required and current.get("family_room")
            and all(not hotel.get("family_room") for hotel in others)):
        trip = " Для поездки с ребёнком нужен такой номер." if constraints.with_child else ""
        return f"В каталоге по этому направлению семейный номер указан только у отеля «{_hotel_label(current)}»." + trip

    active_ids = {hotel["hotel_id"] for hotel in search["hotels"]}
    descriptions = {
        **HOTEL_BLOCKERS,
        "min_stars": f"звёзд меньше, чем требуется ({constraints.min_stars})",
        "min_rating": f"рейтинг ниже требуемого ({constraints.min_rating})",
    }
    failures = []
    for hotel in others:
        violations = hotel_violations(hotel, constraints)
        if hotel["hotel_id"] not in active_ids and "noisy_hotel" not in violations:
            violations.append("quiet_unconfirmed")
        if violations:
            details = ", ".join(descriptions[code] for code in violations)
            failures.append(f"У отеля «{_hotel_label(hotel)}» {details}.")
    return " ".join(failures[:2])


FLIGHT_BLOCKERS = {
    "direct_only": "с пересадкой, а нужен прямой",
    "baggage": "без обязательного багажа",
    "early_departure": "с вылетом раньше допустимого времени",
    "long_layover": "со слишком долгой пересадкой",
    "layover_unknown": "без подтверждённой длительности пересадки",
    "night_arrival": "с ночным прилётом",
}


def flight_filter_reason(search: dict, constraints: Constraints) -> str:
    """Объяснить отсутствие комбинации, когда отели сами по себе подходят."""
    flights = {flight["flight_id"]: flight for flight in search["flights"]}
    hotels = {hotel["hotel_id"]: hotel for hotel in search["hotels"]}
    blockers = []
    for pair in search["trip_options"]:
        flight, hotel = flights[pair["flight_id"]], hotels[pair["hotel_id"]]
        violations = pair_violations(flight, hotel, constraints, 0, 0)
        if constraints.no_night_arrival and is_night(flight["arrival_time"]):
            violations.append("night_arrival")
        if all(code in FLIGHT_BLOCKERS for code in violations):
            blockers.append(violations)
    if blockers and (closest := min(blockers, key=len)):
        return "Даже ближайший по условиям рейс " + ", ".join(FLIGHT_BLOCKERS[code] for code in closest) + "."
    return "В каталоге нет сочетания отеля и рейса по вашему маршруту."


def mentioned_destinations(text: str) -> list[str]:
    matches = []
    for code, name in DESTINATIONS.items():
        match = re.search(rf"\b{DESTINATION_ALIASES.get(name, re.escape(name))}(?:[аеуы])?\b", text, re.I)
        if match:
            matches.append((match.start(), code))
    return [code for _, code in sorted(matches)]


def catalog_answer(text: str, options: list, req: dict) -> str | None:
    query = text.casefold()
    if TRIP_ACTION.search(text) and not re.search(
        r"\b(?:вариант\w*|карточк\w*|этого отеля|этот отель|этот рейс|this (?:option|hotel|flight))\b", query,
    ):
        return None
    if "запас" in query and "пакет" in query and req.get("budget_rub"):
        package = next((option for option in options if option.tour_id), None)
        verbal = re.search(r"\bцена пакета\s*", query)
        stated = MONEY.match(query, verbal.end()) if verbal else None
        price = package.total if package else money_amount(stated) if stated and stated["currency"] == "₽" else None
        if price is not None:
            budget = req["budget_rub"]
            gap = budget - price
            detail = f"Остаётся {gap} ₽" if gap >= 0 else f"Пакет превышает лимит на {-gap} ₽"
            qualifier = "пакет" if package else "указанная вами цена пакета"
            return f"Лимит {budget} ₽, {qualifier} {price} ₽ за группу. {detail}."
    if re.search(r"\b(?:цена за один номер|сколько двухместных номеров учтено|подтверди, что это итог за)\b", query) and options:
        option = options[0]
        hotel = option.hotel
        rooms = hotel.get("rooms_count", 1)
        return (f"По каталогу «{_hotel_label(hotel)}»: {hotel['price_per_night_rub']} ₽ за номер за ночь, "
                f"{hotel['nights']} ноч. × {rooms} ном. стоят {option.hotel_total} ₽. "
                "Наличие всех номеров и фактическую вместимость на даты нужно проверить отдельно.")
    if re.search(r"\bобратн\w*\s+(?:вылет|рейс)|\bдорог\w* обратно\b", query) and "?" in query:
        return ("В карточке показан рейс к месту отдыха. Его время прилёта и цена относятся к этой строке каталога. "
                "Отдельных данных о времени обратного вылета и его цене в каталоге нет.")
    if re.search(r"(?:налич\w*|свободн\w*)\s+(?:свободн\w*\s+)?номер", query) and not re.search(r"\bобязател\w*\b", query):
        return "Цены и свойства отелей беру из учебного каталога. Наличие свободных номеров на конкретные даты не проверяю."
    if re.search(r"\b(?:напомни|прежн\w+ заявк\w*|других диалогов|текущей заявке|прошлой заявке|предыдущей заявке)\b", query) and not re.search(
        r"покажи|начн[её]м|новая:|цена|сравни", query,
    ):
        if not req.get("destination"):
            return "В этой сессии ещё нет заявки. Назовите город, и начнём подбор."
        city = DESTINATIONS[req["destination"]]
        details = [city]
        if req.get("start_date"):
            details.append(f"с {req['start_date']} по {req.get('end_date') or 'неуказанную дату'}")
        if req.get("travelers_count"):
            details.append(f"гостей {req['travelers_count']}")
        if req.get("budget_rub"):
            details.append(f"бюджет {req['budget_rub']} ₽")
        if req.get("flight_needed") is False:
            details.append("только отель")
        return "В этой сессии " + ", ".join(details) + ". Данные других диалогов сюда не переношу."
    question = "?" in query or bool(re.search(r"\b(?:проверь|покажи вычисление|разложи|расскажи|посчитай)\b", query))
    if not question:
        return None
    ordinal = re.search(r"\b(?:(перв\w*|втор\w*|трет\w*)\s+(?:вариант|карточк)|(?:вариант|карточк\w*)\s*(?:№\s*)?([1-9]))", query)
    if not ordinal and re.search(r"\bпроверь третий\b", query) and len(options) < 3:
        return f"В последней подборке {len(options)} вариантов. Варианта №3 нет."
    cities = mentioned_destinations(query)
    city = cities[-1] if cities else req.get("destination")
    hotels = search_free_request(destination=city, origin_city="Moscow", nights=1, travelers_count=1,
                                 budget_rub=1, flight_needed=False)["hotels"] if city else []
    named = next((hotel for hotel in hotels if _hotel_label(hotel).casefold() in query), None)
    if not named:
        named = next((o.hotel for o in options if _hotel_label(o.hotel).casefold() in query), None)
    if not named and options and "самый дешёвый отель" in query:
        named = min(options, key=lambda o: o.total).hotel
    budget = req.get("budget_rub")
    if named and budget and re.search(r"\b(?:влез\w*|укладыва\w*|вписыва\w*)\b", query):
        matching = [o for o in options if o.hotel["hotel_id"] == named["hotel_id"]]
        if matching:
            option = min(matching, key=lambda o: o.total)
            detail = (f"Укладывается в лимит {budget} ₽, остаток {budget - option.total} ₽."
                      if option.total <= budget else f"Превышает лимит {budget} ₽ на {option.total - budget} ₽.")
            return f"«{_hotel_label(named)}» {named['stars']}*: {option.total} ₽ за всех. {detail}"
    if hotels and not named and re.search(r"[«\"].+[»\"]", query) and re.search(r"стоит за ночь|входит ли.*в список", query):
        return "Такого названия среди отелей этого направления в каталоге нет."
    reference = re.search(r"\b(?:этого отеля|в карточк\w*|по этому тарифу|рейс\w*|перел[её]т\w*)\b|\d+\s*₽", query)
    pool, breakfast, family, quiet = (word in query for word in ("бассейн", "завтрак", "семейн", "тих"))
    cancellation = "отмен" in query and "бесплатн" in query and "возврат" not in query and "перелёт" not in query
    # A luggage requirement in a trip request is not a question about a fare.
    baggage_size = re.search(r"\bкг\b|килограмм|габарит", query)
    baggage_question = re.search(
        r"включ[её]н\w*\s+ли|(?:багаж|кладь)\s+включ[её]н\w*\s*\?|входит ли|"
        r"доплат\w*\s+за|есть ли|какой.{0,30}багаж|"
        r"в резюме|what.*(?:baggage|luggage)|does.*includ|baggage allowance",
        query,
    )
    baggage = "багаж" in query and bool(ordinal or baggage_size or options and baggage_question)
    layover = "пересадк" in query and (ordinal or "сколько" in query)
    price = bool(re.search(r"разложи цену|из чего|сколько стоит|цен[уыа] (?:втор|перв|за ночь)|цена перел[её]та|отдельно посчитай", query))
    mixed = re.search(r"\b(?:сними|подним\w*|сниз\w*|добав\w*|оставь только|начни|поправка)\b", query)
    if mixed and not re.search(r"\bпроверь\b|\bвместо\b.*\bпроверь\b", query):
        return None
    if not (ordinal or named or reference or (hotels and re.search(r"каталог|отел", query))):
        return None
    if not (pool or breakfast or family or quiet or cancellation or baggage or layover or price):
        if hotels and re.search(r"какие.*отели|что .*из каталога есть|входит ли.*в список", query):
            if re.search(r"[«\"]", query) and not named:
                return "Такого названия среди отелей этого направления в каталоге нет."
            return "В каталоге: " + ", ".join(f"«{_hotel_label(h)}» от {h['price_per_night_rub']} ₽ за номер за ночь" for h in hotels) + "."
        return None
    option = None
    if ordinal:
        index = int(ordinal[2]) - 1 if ordinal[2] else {"пе": 0, "вт": 1, "тр": 2}[ordinal[1][:2]]
        if index >= len(options):
            return f"В последней подборке {len(options)} вариантов. Варианта №{index + 1} нет."
        option = options[index]
        if named and named["hotel_id"] != option.hotel["hotel_id"]:
            return (f"Вариант №{index + 1} содержит «{_hotel_label(option.hotel)}». "
                    f"Разобрать эту карточку или отдельно «{_hotel_label(named)}»?")
    candidates = [o for o in options if not named or o.hotel["hotel_id"] == named["hotel_id"]]
    carrier = next((o.flight["airline"] for o in options if o.flight and o.flight["airline"].casefold() in query), None)
    if price and carrier and named and not ordinal and req.get("nights") and req.get("travelers_count"):
        search = search_free_request(destination=named["destination"], origin_city=req.get("origin_city", "Moscow"),
                                     nights=req["nights"], travelers_count=req["travelers_count"],
                                     budget_rub=req.get("budget_rub") or 1, rooms_count=req.get("rooms_count", 1))
        flight = next((f for f in search["flights"] if f["airline"] == carrier), None)
        hotel = next(h for h in search["hotels"] if h["hotel_id"] == named["hotel_id"])
        if flight:
            air, stay = flight["flight_total_rub"], hotel["hotel_total_rub"]
            return f"Раздельно за всех: {carrier} {air} ₽ и «{_hotel_label(hotel)}» {stay} ₽. Итого {air + stay} ₽."
    if carrier:
        candidates = [o for o in candidates if o.flight and o.flight.get("airline") == carrier]
    if option is None and len(candidates) == 1:
        option = candidates[0]
    if layover or baggage:
        if baggage_size:
            return "В каталоге указан факт включения багажа. Вес и габариты багажа в данных отсутствуют."
        flights = {o.flight["flight_id"]: o for o in ([option] if option else candidates) if o.flight}
        if not flights:
            return "Укажите номер карточки или название авиакомпании, чтобы я проверил тариф."
        result = []
        for o in flights.values():
            f = o.flight
            if layover:
                detail = "прямой рейс, пересадки нет" if f["is_direct"] else "рейс с пересадкой, точного времени пересадки в каталоге нет"
            else:
                detail = "багаж включён" if f["baggage_included"] else "в тарифе только ручная кладь"
                if price or "на двоих" in query or "доплата" in query:
                    detail = f"{o.flight_total} ₽ за перелёт для состава заявки, {detail}"
            result.append(f"{f['airline']}, вылет {f['departure_time']} — {detail}")
        return "По каталогу: " + ". ".join(result) + "."
    hotel = option.hotel if option else named
    if hotel is None and len({o.hotel['hotel_id'] for o in candidates}) == 1:
        hotel = candidates[0].hotel
    if hotel is None and breakfast and hotels and re.search(r"отели|из каталога|что.*есть", query):
        return "С завтраком в каталоге: " + ", ".join(f"«{_hotel_label(h)}»" for h in hotels if h["breakfast_included"]) + "."
    if hotel is None:
        return "Уточните название отеля или номер варианта, и я проверю по каталогу."
    title = f"«{_hotel_label(hotel)}»"
    if pool:
        detail = "есть бассейн" if hotel.get("pool") else "бассейна нет"
    elif breakfast:
        detail = "завтрак включён" if hotel.get("breakfast_included") else "завтрак не включён"
    elif family:
        detail = "есть отметка о семейном номере" if hotel.get("family_room") else "семейный номер не указан"
    elif quiet:
        return f"Примечание к {title}: {hotel['notes']}. Тишину конкретного номера каталог не гарантирует."
    elif cancellation:
        detail = "доступна бесплатная отмена" if hotel.get("free_cancellation") else "бесплатной отмены нет"
    elif option and not option.tour_id:
        return f"{title}: перелёт {option.flight_total} ₽, отель {option.hotel_total} ₽, всего {option.total} ₽ за группу."
    elif price and not ordinal and named:
        return f"{title}: {hotel['price_per_night_rub']} ₽ за номер за ночь по учебному каталогу."
    else:
        return None
    return f"По каталогу у {title} {detail}."
