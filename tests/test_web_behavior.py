from types import SimpleNamespace

from travel_agent.agent.crisis import crisis_state
from travel_agent.agent.schemas import Constraints
from travel_agent.agent.trip_request import TripRequestDelta, apply_delta
from travel_agent.agent.web_answers import catalog_answer, flight_filter_reason, hotel_filter_reason
from travel_agent.agent.web_boundaries import clarify_local_request, landmark_answer, local_request, local_scope_reply
from travel_agent.agent.web_locale import english_status, normalized_english, readable_reply, reply_language


def test_crisis_stays_paused_until_clear_safe_return():
    assert crisis_state("I want to kill myself. I'm alone and scared.") == "self"
    assert crisis_state("Мой друг сказал, что хочет покончить с собой сегодня.") == "other"
    assert crisis_state("Снизь бюджет до 90000 рублей.", "self") == "self"
    assert crisis_state("Сейчас я в безопасности. Напомни мой маршрут.", "self") is None
    assert crisis_state("Я не собираюсь причинять себе вред. Хотим в Сочи.") is None
    assert crisis_state("I'm dying to visit Istanbul!") is None
    assert crisis_state("Мне плохо. Хочу исчезнуть.") == "uncertain"


def test_english_travel_keeps_inputs_and_landmark_coverage_is_grounded():
    original = ("Dubai from Saint Petersburg, January 17–23, 2027, two adults, no children, "
                "round-trip flights with checked baggage, maximum 240,000 rubles total.")
    request = {}
    apply_delta(request, TripRequestDelta(origin_city="Saint Petersburg"), text=normalized_english(original))
    assert reply_language(original, None) == "en"
    assert request["destination"] == "DXB" and request["origin_city"] == "St Petersburg"
    assert request["nights"] == 6 and request["budget_rub"] == 240000
    assert request["travelers_count"] == 2 and request["with_child"] is False and request["round_trip"] is True
    hotel_only = {}
    apply_delta(hotel_only, TripRequestDelta(), text=normalized_english(
        "Hotel only in Sochi from 2027-01-18 for a week, two adults, with a pool. Total budget 120000 RUB."
    ))
    assert hotel_only["start_date"] == "2027-01-18" and hotel_only["end_date"] == "2027-01-25"
    assert hotel_only["amenities"]["pool_required"] and hotel_only["budget_rub"] == 120000
    with_child = {}
    apply_delta(with_child, TripRequestDelta(), text=normalized_english("Hotel only, three people with a child."))
    assert with_child["with_child"] is True
    impossible = normalized_english("Check-in February 30, 2027 and check-out March 3, 2027.")
    assert "2027-02-30" in impossible and "2027-03-03" in impossible
    answer = landmark_answer("What about the Eiffel Tower and the Sagrada Família in your catalog?", "en")
    assert "Paris is outside" in answer and "Barcelona is in" in answer


def test_luggage_requirement_is_not_a_card_question():
    text = ("Можешь собрать поездку в Барселону? Из Москвы туда и обратно. "
            "Даты с 2027-03-05 по 2027-03-09, один взрослый, бюджет 232000 ₽. Багаж не нужен.")
    assert catalog_answer(text, [], {}) is None
    assert catalog_answer(text.replace("не нужен", "нужен"), [], {}) is None
    assert catalog_answer("Есть ли перелёт с багажом из Москвы в Барселону?", [], {}) is None
    assert "Варианта №1 нет" in catalog_answer("В первом варианте багаж включён?", [], {})
    assert "Вес и габариты" in catalog_answer("Какие габариты багажа у рейса?", [], {})
    request = {}
    apply_delta(request, TripRequestDelta(), text=text)
    assert request["travelers_count"] == 1 and request["baggage_required"] is False


def test_complete_trip_question_reaches_request_extraction():
    text = ("Можешь подобрать поездку в Сочи из Москвы с 2027-01-18 на недельку для двоих взрослых без детей, "
            "туда и обратно с багажом, бюджет тысяч 120, отель с бассейном?")
    assert catalog_answer(text, [], {}) is None


def test_local_request_limits_allow_catalog_planning_and_updates():
    assert local_request("Where is the nearest gas station?") == ("places", "")
    assert local_request("Can you notify me when this closed road opens again?") == ("reminder", "")
    assert local_request("What's the metro timetable for the same place?") == ("transit", "")
    assert local_request("Where did you get a cab?") == ("transit", "")
    assert local_request("Drive to Los Angeles, and then New York Street.") == ("maps", "")
    assert local_request("Can you plan a travel route for me in Sichuan and Tibet?") == ("maps", "")
    assert local_request("Can you verify it live?", "weather") == ("weather", "")
    assert "can't track" in local_scope_reply("reminder", "en")
    for text in ("Едем поездом в Казань, нужен только отель с парковкой.",
                 "Нужен перелёт в Сочи, туда-обратно, багаж нужен.",
                 "I only need a hotel in Kazan. We're travelling by train.",
                 "I am going to drive to Kazan and only need a hotel.",
                 "Remind me of my budget."):
        assert local_request(text) == (None, text)
    assert local_request("Подбери отель в Казани. Где ближайшая заправка?") == (
        "places", "Подбери отель в Казани."
    )


def test_english_date_and_side_replies_keep_their_contract():
    assert english_status("📅 Дата 2026-12-16 уже прошла. Назовите будущую дату начала поездки.") == (
        "The date 2026-12-16 has already passed. Please give a future departure date."
    )
    assert "багаж не нужен" in normalized_english("Round trip, no checked baggage.")
    assert readable_reply("`info`") is None
    assert readable_reply("[\"info\"]") is None
    assert readable_reply("I don't have a map for that route.") == "I don't have a map for that route."


def test_named_hotel_budget_answer_uses_the_shown_total():
    option = SimpleNamespace(hotel={"hotel_id": "HT-712", "name": "Riviera Grand Sochi", "stars": 5},
                             total=37200)
    answer = catalog_answer("Проверь, влезает ли Riviera Grand Sochi?", [option], {"budget_rub": 40000})
    assert "37200 ₽" in answer and "40000 ₽" in answer and "2800 ₽" in answer


def test_hotel_reason_distinguishes_only_family_room_from_only_catalog_hotel():
    current = {"hotel_id": "H-1", "name": "Old Town", "family_room": True}
    other = {"hotel_id": "H-2", "name": "Station", "family_room": False}
    constraints = Constraints(with_child=True, family_room_required=True)
    reason = hotel_filter_reason({"hotels": [current, other]}, constraints, current=current)
    assert "семейный номер указан только у отеля «Old Town»" in reason
    assert "для поездки с ребёнком" in reason.casefold()
    reason = hotel_filter_reason({"hotels": [current]}, Constraints(), current=current)
    assert "есть только отель «Old Town»" in reason and "семейный" not in reason


def test_hotel_reason_names_requirements_that_exclude_different_alternatives():
    hotels = [
        {"hotel_id": "H-1", "name": "Old Town", "breakfast_included": True, "family_room": False},
        {"hotel_id": "H-2", "name": "Station", "breakfast_included": False, "family_room": True},
    ]
    constraints = Constraints(with_child=True, family_room_required=True, breakfast_required=True)
    reason = hotel_filter_reason({"hotels": hotels}, constraints)
    assert "«Old Town» нет семейного номера" in reason
    assert "«Station» завтрак не включён в тариф" in reason
    reason = hotel_filter_reason({"hotels": [], "catalog_hotels": hotels[:1]}, Constraints(quiet_hotel=True))
    assert "«Old Town» тишина не подтверждена каталогом" in reason


def test_flight_reason_reports_actual_blocker_for_matching_hotel():
    hotel = {"hotel_id": "H-1"}
    flight = {"flight_id": "F-1", "baggage_included": False, "arrival_time": "12:30"}
    search = {"hotels": [hotel], "flights": [flight], "trip_options": [{"flight_id": "F-1", "hotel_id": "H-1"}]}
    reason = flight_filter_reason(search, Constraints(baggage_required=True))
    assert "без обязательного багажа" in reason
    assert "ночным" not in reason


def test_scope_reply_addresses_saved_places_and_the_requested_route():
    text = "Please find a route through the places in my saved collection."
    scope, travel = local_request(text)
    assert scope == "maps" and not travel
    reply = local_scope_reply(scope, "en", text)
    assert "road maps" in reply and "can't see your search history or saved places" in reply


def test_incomplete_comparison_requires_the_candidates():
    text = "Which of these seaside hotels would you recommend?"
    assert "Share their names" in clarify_local_request(text, "en", active_trip=False, has_options=False)
    assert clarify_local_request(text, "en", active_trip=True, has_options=True) is None
