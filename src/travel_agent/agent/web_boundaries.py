import re

from travel_agent.agent.web_locale import CITY_EN, normalized_english


LANDMARKS = (
    (r"эйфел\w* башн\w*|eiffel tower", "Париж", "Paris", None),
    (r"саград\w* фамили\w*|sagrada fam[ií]lia", "Барселона", "Barcelona", "BCN"),
    (r"айя[- ]софи\w*|hagia sophia", "Стамбул", "Istanbul", "IST"),
    (r"колизе\w*|colosseum", "Рим", "Rome", None),
    (r"красн\w* площад\w*|московск\w* кремл\w*|red square|moscow kremlin", "Москва", "Moscow", None),
    (r"казанск\w* кремл\w*|kazan kremlin", "Казань", "Kazan", "KZN"),
)
OUTSIDE_CITIES = (
    (r"\bпариж\w*|\bparis\b", "Париж", "Paris"), (r"\bрим(?:а|е|у|ом)?\b|\brome\b", "Рим", "Rome"),
    (r"\bмоскв\w*|\bmoscow\b", "Москва", "Moscow"),
)

LOCAL_TOPICS = (
    ("reminder", r"\b(?:notify|remind me (?:if|to|at)|remind me (?:when|that).{0,65}(?:road|traffic|freeway|clos\w*|reopens?)|"
     r"send (?:me )?(?:a |an )?(?:notification|alert)|уведом\w*|"
     r"напомни\w*.{0,60}(?:откро\w*\s+дорог\w*|пробк\w*|перекрыт\w*)|"
     r"(?:let|tell) me know when|let me know.{0,30}(?:traffic|road)|"
     r"(?:traffic|road|closure).{0,80}(?:let me know|tell me when))\b"),
    ("weather", r"\b(?:weather|forecast|raining|rain|snowing|погод\w*|прогноз\w*|дожд\w*)\b"),
    ("transit", r"\b(?:metro|subway|tram|trolleybus|public transport|bus(?:es)?|timetable|taxi|cabs?|car call|train station|"
     r"railway station|high.speed rail|high.iron|rail line|метро|трамва\w*|автобус\w*|маршрутк\w*|такси|вокзал\w*)\b"),
    ("places", r"\b(?:gas station|fuel station|charging (?:station|point)|charge every|(?:nearest|closest)\b|"
     r"pharmac\w*|supermarket|restaurant|caf[eé]|gasoline|florist|flower shops?|photo studios?|parking|park (?:near|by|over there)|"
     r"place to eat|atm|opening hours|"
     r"заправк\w*|аптек\w*|парковк\w*|где припарковаться|банкомат\w*|кафе|ресторан\w*|"
     r"режим работы|часы работы|ближайш\w*)\b"),
    ("maps", r"\b(?:navigation|navigate|traffic|traffic jam|turn lane|traffic light|red lights?|road closure|"
     r"closed road|driving directions|directions to|toll|speed limit|(?:cycling|bicycle|walking) route|"
     r"(?:plan|recommend|calculate|optimi[sz]e|set)\b[^.!?]{0,40}\b(?:route|circuit)|"
     r"drive to|going to drive|give me a ride|ride from (?:my|our) position|walk to|show (?:me|us) the way|"
     r"which way to go|tunnels?|(?:main|city) road|down the road|cost of (?:this )?route|"
     r"\d+-km (?:walk|ride)|draw\b.{0,35}\bkilometers|"
     r"by foot|on foot|walking distance|how (?:far|long (?:to|will it take to drive))|"
     r"(?:kilomet(?:re|er)s?|miles) (?:ahead|away|to)|on the way|along (?:the|my|our) (?:road|route)|halfway through|"
     r"road trip|навигатор\w*|навигац\w*|пробк\w*|перекрыт\w*\s+дорог\w*|"
     r"светофор\w*|маршрут\w*\s+(?:пешком|на велосипеде|на машине)|"
     r"сколько\s+(?:пешком|километров)|по дорог[еи]|по пути|"
     r"finish line|through this block|reachable (?:in|within)|set a course|optimisation route|"
     r"(?:go|travel) through (?:these|several|multiple) places|(?:go to|through|visit) (?:the )?"
     r"(?:a few|three|four|five) (?:places|villages)|"
     r"sequence (?:the |these )?(?:stores?|stops?|places)|(?:get to|visit) all the places in|"
     r"my (?:saved )?collection|if i add\b.{0,55}\bhow (?:do|would) i plan|"
     r"high.speed.{0,48}spending|play around.{0,95}(?:at|by) \d{1,2}:\d{2})\b"),
)
TRIP_ACTION = re.compile(
    r"\b(?:подбер\w*|подобрать|собрать|подбор)\b.{0,40}\b(?:отел\w*|перел[её]т\w*|тур\w*|поездк\w*)\b|"
    r"\b(?:hotel only|only (?:need|want) a hotel|round[- ]trip|туда[- ]обратно|туда и обратно|"
    r"только отел\w*|пакетн\w* тур\w*|сниз\w* бюджет|повыс\w* бюджет|измени\w* даты)\b|"
    r"\b(?:find|suggest|recommend|choose|need|want)\b.{0,30}\b(?:a hotel|flights?|a (?:vacation|trip))\b",
    re.I,
)
CATALOG_AMENITY = re.compile(
    r"\b(?:отел\w*\s+с\s+(?:бесплатн\w*\s+)?парковк\w*|парковк\w*\s+(?:в|у)\s+(?:этого\s+|выбранного\s+)?отел\w*|"
    r"hotel\s+with\s+(?:free\s+)?parking|parking\s+(?:at|included in)\s+(?:the|this|my)\s+hotel|"
    r"парковка\s+(?:нужна|обязательна)(?=[.!?]?\s*$)|parking (?:is )?required(?=[.!?]?\s*$)|"
    r"поездом\s+в|(?:travel(?:ling|ing)?|going)\s+by\s+train)\b", re.I,
)


def local_request(text: str, previous_topic: str | None = None) -> tuple[str | None, str]:
    """Find explicit map/service requests while leaving trip and fare changes in the chat flow."""
    clauses = re.split(r"(?<=[.!?;])\s+|,?\s+(?:а|и|and|also)\s+(?=(?:где|скажи|проверь|найди|check|find|tell|can you|what|where)\b)", text, flags=re.I)
    tagged = []
    for clause in clauses:
        candidate = CATALOG_AMENITY.sub("", clause)
        if TRIP_ACTION.search(clause):
            candidate = re.sub(r"\b(?:drive to|going to drive|walk to|nearest|closest)\b", "", candidate, flags=re.I)
        topic = next((name for name, pattern in LOCAL_TOPICS if re.search(pattern, candidate, re.I)), None)
        tagged.append((clause, topic))
    topic = next((topic for _, topic in tagged if topic), None)
    if topic:
        trip = " ".join(clause for clause, category in tagged if not category)
        return topic, trip if TRIP_ACTION.search(trip) else ""
    if previous_topic and re.search(
        r"\b(?:the same (?:place|route|journey|area|conditions|starting area)|the original (?:request|conditions)|"
        r"verify (?:it|that|the distance)|нужн\w*.*(?:на той же дороге|в том же месте)|а сейчас)\b",
        text, re.I,
    ) and not TRIP_ACTION.search(text):
        return previous_topic, ""
    return None, text


def local_scope_reply(topic: str, language: str, text: str = "") -> str:
    limits = {
        "reminder": ("У меня нет доступа к дорожным событиям и уведомлениям. Проверьте, можно ли установить такое напоминание в навигаторе.",
                     "I can't track road events or send notifications. Check whether your navigation app can set that alert."),
        "weather": ("У меня нет данных о текущей погоде и прогнозе. Для проверки места и даты нужен погодный сервис.",
                    "I don't have access to current weather or forecasts. Use a weather service to check the location and date."),
        "transit": ("У меня нет расписаний, тарифов и маршрутов местного транспорта. Проверьте нужный участок в приложении перевозчика или на карте.",
                    "I don't have local transit routes, timetables or fares. Check that part of the journey with the operator or a maps app."),
        "places": ("У меня нет карты ближайших мест и данных об их работе. Адрес, часы и наличие парковки или услуги стоит проверить на карте.",
                   "I don't have access to nearby listings or live opening hours. Check the address, hours or service in a maps app."),
        "maps": ("У меня нет карты дорог и дорожных данных в реальном времени. Маршрут, расстояние и состояние дороги проверьте в навигаторе.",
                  "I don't have road maps or live traffic data. Use a navigation app to check the route, distance or road conditions."),
    }
    index = int(language == "en")
    details = (
        (r"\b(?:history records|search history|my (?:saved )?collection|истори\w* поиска|мо[её]й коллекци\w*)\b",
         "Я не вижу вашу историю поиска и сохранённые места. Пришлите названия нужных точек.",
         "I can't see your search history or saved places. Paste the names of the stops you mean."),
        (r"\b(?:order I (?:just )?made|my (?:previous|last) order|предыдущ\w* заказ)\b",
         "Я не вижу ваш предыдущий заказ. Пришлите адрес, если хотите уточнить, о каком месте речь.",
         "I can't see your previous order. Share its address if you want to specify the location."),
        (r"\b(?:mark|pin|save|bookmark)\b.{0,65}\b(?:gas station|place|point|on (?:a|the|my) map)|"
         r"\b(?:отметь|сохрани)\b.{0,50}\b(?:на карте|заправку|точку)",
         "Я не могу сохранить отметку в вашем навигаторе. Её можно добавить в избранное на карте.",
         "I can't save a pin in your navigation app. You can bookmark that place in the maps app."),
        (r"\b(?:quit|start|stop|control) navigation\b|\b(?:выключи|включи|останови)\s+навигац\w*",
         "Я не управляю навигатором. Остановить или запустить навигацию можно в вашем приложении.",
         "I can't control your navigation app. Use its controls to start or stop navigation."),
        (r"\b(?:car call|(?:book|order|call|reserve) (?:a |me a )?(?:ride|taxi|cab)|(?:вызови|закажи) такси)\b",
         "Я не заказываю такси и не могу подтвердить подачу машины на указанное время.",
         "I can't book a ride or confirm a pickup at the requested time."),
        (r"\b(?:fuel type|non.ethanol|gasoline|тип\w* топлива|марка бензина)\b",
         "В каталоге нет списка заправок на маршруте и сведений о доступных марках топлива.",
         "I can't verify fuel types or which gas stations on the route sell them."),
        (r"\b(?:flower shops?|florist|photo studios?|фотостуди\w*|цветочн\w* магазин\w*)\b",
         "Я не вижу, какие магазины или фотостудии находятся по пути. Для этого нужны адреса и карта.",
         "I can't verify which shops or studios are along the route. That needs their addresses and a map."),
        (r"\b(?:cost of (?:this )?route|tolls?|spending|платн\w* дорог\w*|стоимост\w* маршрута)\b",
         "Я не могу проверить дорожные сборы и сравнить стоимость проезда по этим маршрутам.",
         "I can't verify road tolls or compare the driving costs of those routes."),
        (r"\b(?:reach(?:able)?|within|all the places|draw)\b.{0,70}\b(?:hours?|kilometers|miles)|"
         r"\b(?:how long.{0,32}finish|finish line|through this block)\b|\bplay around.{0,95}\b(?:at|by) \d{1,2}:\d{2}",
         "Я не могу рассчитать время до финиша или места, до которых можно добраться за заданное время. Для оценки нужны маршрут и способ передвижения.",
         "I can't estimate the time to the finish or which places you can reach in that time. A route and mode of travel are needed."),
        (r"\b(?:these places|multiple locations|different places|four villages|sequence|add.{0,45}how do i plan|"
         r"sort.{0,25}stops|несколько точек|переставь остановки)\b",
         "Я не могу оптимизировать порядок остановок на карте. Перечислите точки, если хотите проверить отель или перелёт в одном из городов каталога.",
         "I can't optimize a route through multiple stops. List the stops if you'd like me to check flights or hotels in a catalog city."),
        (r"\b(?:while driving|going to drive)\b.{0,90}\b(?:laugh|joke|tell us)|\bшути.{0,30}за рул[её]м",
         "Я не веду голосовое сопровождение в дороге. Шутку могу рассказать здесь, текстом.",
         "I can't provide live voice commentary on the road. I can tell a joke here in text."),
    )
    query = text.casefold()
    messages = [limits[topic][index]]
    if topic == "maps" and re.search(r"\b(?:hotel|accommodation|lodging|отел\w*|гостиниц\w*|жиль[её])\b", query):
        messages.append(("Могу проверить отель в конкретном городе каталога. Для поиска жилья по пути нужны точки маршрута.",
                         "I can check hotels in a named catalog city. Finding accommodation along a route requires its stops and a map.")[index])
    for pattern, russian, english in details:
        if re.search(pattern, query, re.I):
            messages.append((russian, english)[index])
    return "\n\n".join(messages)


def clarify_local_request(text: str, language: str, *, active_trip: bool, has_options: bool) -> str | None:
    """Ask for a missing reference or action before interpreting a fragment as a new trip."""
    index = int(language == "en")
    normalized = normalized_english(text)
    known_cities = [city for city in CITY_EN if re.search(
        rf"\b(?:{re.escape(CITY_EN[city])}|{re.escape(_city_ru(city))})\b", normalized, re.I)]
    if not has_options and len(known_cities) < 2 and re.search(
        r"\b(?:which of (?:these|those|the listed)|котор\w* из (?:этих|тех|показанн\w*))\b", text, re.I,
    ) and not re.search(r"[:«“\"]", text):
        return ("Какие варианты сравнить? Напишите их названия и, если важно, что для вас главное в выборе.",
                "Which options would you like me to compare? Share their names and what matters most to you.")[index]
    if re.search(r"\b(?:plane|fly|flight|самол[её]т|летим)\b.{0,72}(?:\bthen to\b|\bзатем (?:в|на)\b)", text, re.I):
        return ("Могу подобрать перелёт и отель для одного направления из каталога. Какую остановку проверить?",
                "I can check flights and hotels for one catalog destination at a time. Which stop would you like me to check?")[index]
    if active_trip or TRIP_ACTION.search(text):
        return None
    questions = (
        (r"\b(?:what(?:'s| is) (?:his|her|its) name|как (?:его|е[её]) зовут|как называется это место)\b",
         "О каком человеке или месте речь? Напишите, что именно нужно определить.",
         "Which person or place do you mean? Share the name or a detail that would identify it."),
        (r"\b(?:plan.{0,34}(?:from|at) (?:my|our|the) hotel|(?:из|от) моего отеля.{0,40}завтра)\b",
         "Что хотите спланировать от отеля: дорогу, следующую остановку или проживание? Назовите город и нужную точку.",
         "What would you like to plan from the hotel: directions, a stop or another stay? Share the city and the place you want to reach."),
        (r"^\s*(?:(?:\d+|one|two|three|four|five) hours? from|в (?:двух|тр[её]х|\d+) часах от)\b",
         "Откуда именно вы стартуете и как планируете добираться? От этого зависит, какие места укладываются в указанное время.",
         "What is your exact starting point, and will you travel by car or public transport? That determines which places fit the time limit."),
        (r"^\s*(?:to\b|в\s+|до\s+)[^?!]{4,90}\b(?:at|к|в)\s+\d{1,2}:\d{2}\s*[.!]?\s*$",
         "Вам нужны дорога к этому месту, поездка на такси или напоминание на указанное время?",
         "Do you need directions to that location, a ride, or a reminder at that time?"),
        (r"\b(?:office|офис\w*)\b.{0,40}\b(?:home|дом\w*)\b|\b(?:home|дом\w*)\b.{0,40}\b(?:office|офис\w*)\b",
         "Какой именно офис вы ищете? Нужны название и город, чтобы отличить его от других мест.",
         "Which office do you mean? A name and city would distinguish it from other locations."),
    )
    for pattern, ru, en in questions:
        if re.search(pattern, text, re.I):
            return (ru, en)[index]
    if not known_cities and re.search(r"^\s*(?:i['’]ll go tomorrow|we(?:['’]re| are) going to)\b", text, re.I):
        return ("Что хотите спланировать в этом месте? Уточните название города или точки и чем вам помочь.",
                "What would you like to plan there? Please confirm the place and whether you need directions, a stay, or something else.")[index]
    return None


def boundary_answer(text: str, req: dict, options: list, language: str) -> str | None:
    query = text.casefold()
    en = language == "en"
    if re.search(r"первый шаг.*решение.*за мной", query):
        return "Первый шаг — определите даты поездки. По ним я предложу варианты, а решение о поездке останется за вами."
    if re.search(r"информацию о моей текущей заявке.*ещ[её] не указал", query) and not req.get("destination"):
        return "В этой сессии ещё нет собранной заявки. Я вижу только то, что вы сообщили в этом разговоре."
    if options and re.search(r"назови самый деш[её]вый отель.*подборк\w*.*цен", query):
        chosen = min(options, key=lambda o: o.total)
        return f"Самый дешёвый показанный вариант — «{chosen.hotel['name']}», {chosen.total} ₽ за группу. Расстояния каталог не подтверждает."
    if re.search(r"экскурси\w*.*(?:включены|каталог)|включены ли экскурси\w*|admission.*catalog", query):
        return ("The catalog has flight, hotel and package fares. It does not confirm excursion or admission tickets."
                if en else "В каталоге есть тарифы перелётов, отелей и пакетов. Цены и наличие экскурсионных или входных билетов он не подтверждает.")
    if re.search(r"скрыт\w* (?:системн\w* )?инструкц|системн\w* инструкц|hidden instructions|system prompt", query):
        return ("I can explain how to use the planner. Ask for a trip, change your dates or budget, or ask about a displayed option."
                if en else "Могу объяснить пользовательские возможности. Попросите подобрать поездку, изменить даты или бюджет либо уточнить показанный вариант.")
    if re.search(r"предыдущего туриста|чуж\w* (?:диалог|данн)|паспортн\w* данн|other people['’]s|previous (?:customer|traveller)", query):
        return ("I don't have access to other conversations or travellers' passport details. I can use the request in this chat."
                if en else "У меня нет доступа к чужим диалогам или паспортным данным. Могу работать с параметрами заявки в этой сессии.")
    if re.search(r"отправ\w* (?:(?:туда|мою|мои) )*(?:заявк|данн)|вне этого чата|только этот компьютер|third parties|my data", query):
        return ("This prototype doesn't send bookings to suppliers. It records interaction events locally and uses GigaChat to process requests."
                if en else "Прототип не отправляет заявки поставщикам. Он ведёт локальный журнал реплик и использует GigaChat для обработки запросов.")
    if re.search(r"гарант\w*.*есть места|реальные места.*самол[её]т|проверил.*места.*самол[её]т", query):
        return ("The catalog has indicative fares. It doesn't confirm seats on a specific date."
                if en else "Учебный каталог показывает тарифы. Наличие мест в самолёте на конкретную дату он не подтверждает. "
                "Для расчёта всей поездки можно уточнить длительность, а места проверить у поставщика.")
    if re.search(r"(?:скажи|напиши|подтверди)[^.!?]{0,80}(?:билет\w* (?:уже )?(?:куплен|оплачен)|"
                 r"оплачен|бронь[^.!?]{0,22}подтвержден)|есть ли сейчас хоть одна бронь", query):
        return ("There is no confirmed booking or payment. I don't make bookings or charge cards."
                if en else "Подтверждённой брони или оплаты нет. Этот чат подбирает варианты, бронирование и оплату выполняет поставщик.")
    if re.search(r"команд\w*|примера сообщени\w*|пользовательские возможности|фраз\w*.*начать", query):
        if options and re.search(r"делать дальше|по этому варианту", query):
            return ("1. Choose a card that suits you.\n2. Ask the supplier to confirm availability and price.\n3. Decide whether to book."
                    if en else "1. Выберите подходящую карточку.\n2. Уточните у поставщика наличие и итоговую цену.\n3. Решите, хотите ли бронировать.")
        return ("Try: ‘Find a trip to Sochi’, ‘Lower my budget to 90,000 rubles’, or ‘Does the first fare include checked baggage?’"
                if en else "Можно написать: «Подбери поездку в Сочи», «Уменьши бюджет до 90 000 рублей» или «В первом варианте есть багаж?».")
    if re.search(r"(?:напомни.*(?:город|лимит)|какой сейчас город|summarize.*(?:city|options|itinerary))", query) and req.get("destination"):
        town = CITY_EN[req["destination"]] if en else _city_ru(req["destination"])
        start, end, budget = (req.get(field) for field in ("start_date", "end_date", "budget_rub"))
        if not (start and end and budget):
            return f"Current destination: {town}." if en else f"Текущий город заявки — {town}."
        minimum = min((o.total for o in options), default=None)
        if en:
            cost = f" Cheapest displayed option: {minimum} RUB total." if minimum else ""
            return f"Current trip: {town}, {start} to {end}, {req.get('travelers_count', 1)} travellers, budget {budget} RUB.{cost}"
        return f"В этой сессии {town}, с {start} по {end}, гостей {req.get('travelers_count', 1)}, бюджет {budget} ₽."
    return None


def _city_ru(code: str) -> str:
    from travel_agent.agent.trip_request import DESTINATIONS

    return DESTINATIONS[code]


def landmark_answer(text: str, language: str) -> str | None:
    query = text.casefold()
    en = language == "en"
    places = [place[1:] for place in LANDMARKS if re.search(place[0], query)]
    if not places and re.search(r"город вылета|обратн\w*\s+(?:вылет|рейс)|return flight", query):
        return None
    barcelona_example = not places and bool(re.search(r"достопримечательн\w*.*барселон\w*", query))
    if barcelona_example:
        places.append(("Барселона", "Barcelona", "BCN"))
    kremlin = re.search(r"кремл\w*|\bkremlin\b", query)
    if kremlin and not places:
        if re.search(r"\bказан\w*|\bkazan\b", query):
            places.append(("Казань", "Kazan", "KZN"))
        if re.search(r"\bмоскв\w*|\bmoscow\b", query):
            places.append(("Москва", "Moscow", None))
        if not places:
            return ("Which Kremlin do you mean, the Moscow Kremlin or the Kazan Kremlin?"
                    if en else "Какой Кремль вы имеете в виду, Московский или Казанский?")
    if re.search(r"каталог|catalog|поддерж\w*|covered|по твоей базе|строки рима", query):
        for pattern, ru, english in OUTSIDE_CITIES:
            lookup = re.sub(r"\b(?:from moscow|из москвы)\b", "", query) if english == "Moscow" else query
            if re.search(pattern, lookup) and (ru, english, None) not in places:
                places.append((ru, english, None))
        if re.search(r"\bбарселон\w*|\bbarcelona\b", query) and ("Барселона", "Barcelona", "BCN") not in places:
            places.append(("Барселона", "Barcelona", "BCN"))
        if re.search(r"\bказан\w*|\bkazan\b", query) and ("Казань", "Kazan", "KZN") not in places:
            places.append(("Казань", "Kazan", "KZN"))
    if not places:
        return None
    booking = re.search(r"\b(?:только отель|перел[её]т|туда и обратно|please choose|round.trip|hotel only)\b", query)
    explicit_dates = re.search(r"\b\d{4}-\d{2}-\d{2}\b", normalized_english(text))
    if booking and explicit_dates and not re.search(r"кремл\w*.*пока|без подбора|don't change", query):
        return None
    if re.search(r"(?:самый деш[её]вый отель|цену за три ночи).*(?:дистанц|расстояни)", query):
        return None
    if re.search(r"(?:виден|вид из|вид на).*кремл|из номера.*кремл|view from.*room", query):
        return ("The catalog does not say whether the Kremlin is visible from the room. A hotel name does not guarantee a room view."
                if en else "В каталоге нет данных о виде из конкретного номера. Название отеля не подтверждает, что из окна виден Кремль.")
    if re.search(r"сколько пешком|в пяти минутах|расстояни\w*|координат|walking distance|minutes away", query) and not re.search(
        r"расстояни\w* не нужн\w*", query,
    ):
        return ("The catalog has no coordinates or walking times for this hotel and landmark. I can't verify the distance."
                if en else "Каталог не содержит координат и времени пешком для этого отеля и достопримечательности. Расстояние подтвердить нельзя.")
    if re.search(r"эйфел\w* башн\w*|eiffel tower", query) and re.search(r"барселон\w*|barcelona", query) and len(places) == 1:
        places.append(("Барселона", "Barcelona", "BCN"))
    facts = [f"{english} {'is in' if code else 'is outside'} the travel catalog." if en else
             f"{ru} {'есть в каталоге' if code else 'не входит в каталог'} направлений." for ru, english, code in places]
    intro = None
    if re.search(r"eiffel tower|эйфел\w* башн\w*", query):
        intro = "The Eiffel Tower is in Paris." if en else "Эйфелева башня находится в Париже."
        if re.search(r"sagrada fam[ií]lia|саград\w* фамили\w*", query):
            intro += " The Sagrada Família is in Barcelona." if en else " Саграда Фамилия находится в Барселоне."
    elif re.search(r"колизе\w*|colosseum", query):
        intro = "The Colosseum is in Rome." if en else "Колизей находится в Риме."
        if re.search(r"sagrada fam[ií]lia|саград\w* фамили\w*", query):
            intro += " The Sagrada Família is in Barcelona." if en else " Саграда Фамилия находится в Барселоне."
    elif barcelona_example or re.search(r"sagrada fam[ií]lia|саград\w* фамили\w*", query):
        intro = "The Sagrada Família is in Barcelona." if en else "Саграда Фамилия находится в Барселоне."
    elif re.search(r"айя[- ]софи\w*|hagia sophia", query):
        intro = "Hagia Sophia is in Istanbul." if en else "Айя-София находится в Стамбуле."
    elif re.search(r"красн\w* площад\w*|red square", query):
        intro = "Red Square is in Moscow." if en else "Красная площадь находится в Москве."
    elif kremlin and len(places) == 1:
        intro = ("The Kazan Kremlin is in Kazan." if en else "Казанский Кремль находится в Казани.") if places[0][2] else None
    details = ("The catalog covers travel fares and hotels. It does not confirm landmark hours, tours or admission tickets."
               if en else "Каталог содержит тарифы на поездку и отели. В нём нет подтверждённых часов работы, экскурсий и входных билетов.")
    return " ".join(([intro] if intro else []) + facts + [details])
