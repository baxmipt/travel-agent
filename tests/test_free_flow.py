import pytest

from travel_agent.agent import trip_request
from travel_agent.agent.options import build_hotel_options, build_options, min_feasible_total
from travel_agent.agent.rules import is_night, merge_constraints, pair_violations
from travel_agent.agent.schemas import Constraints
from travel_agent.db.build import build
from travel_agent.db.tools import flight_origins, search_free_request


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "travelers.sqlite"
    build(path)
    return path


def test_hotel_only_search_and_min_price(db_path):
    search = search_free_request(
        destination="IST", origin_city="Moscow", nights=7,
        travelers_count=1, budget_rub=10, flight_needed=False, db_path=db_path,
    )
    assert search["flights"] == [] and search["trip_options"] == [] and search["tours"] == []
    assert search["hotels"]
    merged = merge_constraints(search, Constraints())
    assert build_hotel_options(search, merged) == []
    cheapest = min_feasible_total(search, merged, flight_needed=False)
    assert cheapest == min(h["hotel_total_rub"] for h in search["hotels"])
    search["request"]["budget_rub"] = cheapest
    options = build_hotel_options(search, merged)
    assert options and options[0].total == cheapest and options[0].flight == {}
    search = search_free_request(
        destination="IST", origin_city="Moscow", nights=5,
        travelers_count=3, budget_rub=180000, db_path=db_path,
    )
    merged = merge_constraints(
        search, Constraints(with_child=True, no_night_arrival=True, baggage_required=True)
    )
    options = build_options(search, merged)
    assert options
    assert all(not is_night(o.flight["arrival_time"]) for o in options)
    assert all(o.flight["baggage_included"] for o in options)
    flights = {f["flight_id"]: f for f in search["flights"]}
    hotels = {h["hotel_id"]: h for h in search["hotels"]}
    daytime = [o["total_price_rub"] for o in search["trip_options"]
               if not is_night(flights[o["flight_id"]]["arrival_time"])
               and not pair_violations(flights[o["flight_id"]], hotels[o["hotel_id"]],
                                       merged, o["total_price_rub"], 10**12)]
    assert min_feasible_total(search, merged) == min(daytime)
    fan = build_options(search, merge_constraints(search, Constraints()))
    assert len(fan) >= 2
    assert fan[0].flight["flight_id"] != fan[1].flight["flight_id"]


def test_delta_flight_needed_and_budget_confirm_reset():
    req = {}
    trip_request.apply_delta(req, trip_request.TripRequestDelta(flight_needed=False, budget_rub=10))
    assert req["flight_needed"] is False and req["budget_rub"] == 10
    req["budget_confirmed"] = True
    trip_request.apply_delta(req, trip_request.TripRequestDelta(budget_rub=120000))
    assert "budget_confirmed" not in req and req["budget_rub"] == 120000
    trip_request.apply_delta(req, trip_request.TripRequestDelta(flight_needed=True))
    assert req["flight_needed"] is True
    trip_request.apply_delta(req, trip_request.TripRequestDelta(origin_city="Новосибирск"))
    assert req["origin_named"] == "Новосибирск" and "origin_city" not in req
    trip_request.apply_delta(req, trip_request.TripRequestDelta(budget_rub=5000, budget_currency="USD"))
    assert "budget_rub" not in req and req["budget_currency"] == "USD"
    trip_request.apply_delta(req, trip_request.TripRequestDelta(budget_rub=350000))
    assert req["budget_rub"] == 350000 and "budget_currency" not in req
    trip_request.apply_delta(req, trip_request.TripRequestDelta(origin_city="Moscow"))
    assert req["origin_city"] == "Moscow" and "origin_named" not in req
    trip_request.apply_delta(req, trip_request.TripRequestDelta(origin_city="неважно откуда"))
    assert req["origin_city"] == "Moscow" and "origin_named" not in req
    trip_request.apply_delta(req, trip_request.TripRequestDelta(with_child=True, start_date="2026-08-03"))
    assert req["with_child"] is True and req["start_date"] == "2026-08-03"
    trip_request.apply_delta(req, trip_request.TripRequestDelta(start_date="2026-12-10", end_date="2026-12-17"))
    assert req["nights"] == 7 and req["end_date"] == "2026-12-17"
    trip_request.apply_delta(req, trip_request.TripRequestDelta(buy_requested=True))
    assert req["buy_requested"] is True
    trip_request.apply_delta(req, trip_request.TripRequestDelta(side_question="почему при ребёнке нельзя ночной рейс?"))
    assert req["side_question"] == "почему при ребёнке нельзя ночной рейс?"
    assert trip_request.nights_word(1) == "ночь"
    assert trip_request.nights_word(2) == "ночи"
    assert trip_request.nights_word(7) == "ночей"
    assert trip_request.nights_word(11) == "ночей"

    trip_request.apply_delta(req, trip_request.TripRequestDelta(visa_risk=True))
    trip_request.apply_delta(req, trip_request.TripRequestDelta(budget_rub=230000))
    assert req["visa_risk"] is True and req["budget_rub"] == 230000
    trip_request.apply_delta(req, trip_request.TripRequestDelta(budget_rub=205000, visa_risk=False))
    assert req["visa_risk"] is True and req["budget_rub"] == 205000
    trip_request.apply_delta(req, trip_request.TripRequestDelta(reset=True))
    assert req == {}


def test_budget_text_does_not_change_transport_without_evidence():
    request = {"flight_needed": True}
    for guessed_mode in (None, False):
        delta = trip_request.TripRequestDelta(budget_rub=205000, flight_needed=guessed_mode)
        trip_request.apply_delta(request, delta, text="Бюджет на всю поездку 205000 рублей.")
        assert request["budget_rub"] == 205000 and request["flight_needed"] is True
    trip_request.apply_delta(request, trip_request.TripRequestDelta(budget_rub=190000),
                             text="Бюджет 190 тысяч, доберёмся поездом.")
    assert request["budget_rub"] == 190000 and request["flight_needed"] is False
    trip_request.apply_delta(request, trip_request.TripRequestDelta(budget_rub=195000, flight_needed=True),
                             text="Повысим бюджет до 195 тысяч.")
    assert request["budget_rub"] == 195000 and request["flight_needed"] is False


def test_million_budget_is_grounded_without_changing_transport():
    request = {"budget_rub": 168000, "flight_needed": False, "travelers_count": 10}
    delta = trip_request.TripRequestDelta(budget_rub=1, flight_needed=True)
    trip_request.apply_delta(request, delta, text="А если повысим деньги до 1 млн")
    assert request["budget_rub"] == 1000000 and request["flight_needed"] is False
    trip_request.apply_delta(request, trip_request.TripRequestDelta(), text="Бюджет 1,25 миллиона рублей.")
    assert request["budget_rub"] == 1250000


@pytest.mark.parametrize(("text", "intent", "budget"), [
    ("А отель не изменишь?", "different", 168000),
    ("Отель хочу дороже", "more_expensive", 168000),
    ("Возьми другой отель и бюджет 260 тысяч", "different", 260000),
])
def test_hotel_change_does_not_turn_into_price_explanation(text, intent, budget):
    request = {"budget_rub": 168000, "destination": "KGD", "with_child": True, "flight_needed": False}
    delta = trip_request.TripRequestDelta(why_price=True, side_question=text)
    trip_request.apply_delta(request, delta, text=text)
    assert delta.hotel_change == intent
    assert delta.why_price is None and delta.side_question is None
    assert request == {"budget_rub": budget, "destination": "KGD", "with_child": True, "flight_needed": False}


def test_hotel_price_question_and_keep_hotel_do_not_request_replacement():
    for text in ("Почему отель дороже?", "Поменяй бюджет до 200 тысяч, отель оставь."):
        delta = trip_request.TripRequestDelta(hotel_change="different")
        trip_request.apply_delta({"budget_rub": 168000}, delta, text=text)
        assert delta.hotel_change is None


def test_transport_change_cannot_fill_child_status_before_user_answers():
    request = {"destination": "KGD"}
    trip_request.apply_delta(request, trip_request.TripRequestDelta(with_child=False),
                             text="Туда поеду на машине.")
    assert "with_child" not in request
    trip_request.apply_delta(request, trip_request.TripRequestDelta(), text="С ребёнком.")
    assert request["with_child"] is True


@pytest.mark.parametrize("text", ["Я только", "Только я.", "Я один", "Еду одна", "Just me."])
def test_solo_update_sets_one_traveller_and_clears_previous_child_status(text):
    request = {"destination": "IST", "travelers_count": 3, "with_child": True}
    trip_request.apply_delta(request, trip_request.TripRequestDelta(), text=text)
    assert request == {"destination": "IST", "travelers_count": 1, "with_child": False}


def test_explicit_child_status_is_kept_for_contradictory_count():
    request = {}
    delta = trip_request.TripRequestDelta(travelers_count=1, with_child=True)
    trip_request.apply_delta(request, delta, text="Всего один человек, с ребёнком.")
    assert request["travelers_count"] == 1 and request["with_child"] is True


def test_catalog_flight_origins_do_not_require_dates_or_budget(db_path):
    assert flight_origins("ist", db_path=db_path) == ["Moscow"]
    assert flight_origins("DXB", db_path=db_path) == ["St Petersburg"]
    assert flight_origins("NONE", db_path=db_path) == []


def test_complete_colloquial_request_recovers_fields_the_model_omits():
    request = {}
    delta = trip_request.TripRequestDelta(destination_code="AER", origin_city="Moscow")
    trip_request.apply_delta(
        request, delta, text="Хочу в Сочи из Москвы, вдвоём на недельку, бюджет тысяч 120, с бассейном",
    )
    assert request["nights"] == 7 and request["travelers_count"] == 2
    assert request["budget_rub"] == 120000 and request["amenities"] == {"pool_required": True}


def test_amount_after_other_question_updates_budget_without_changing_transport():
    request = {"destination": "AER", "flight_needed": False, "nights": 7}
    trip_request.apply_delta(request, trip_request.TripRequestDelta(), text="120к")
    assert request == {"destination": "AER", "flight_needed": False, "nights": 7, "budget_rub": 120000}


def test_recall_recovers_only_missing_values_from_previous_statements():
    request = {"destination": "AER", "travelers_count": 3, "budget_rub": 140000, "flight_needed": False}
    trip_request.recover_missing_trip_fields(request, ["В Сочи вдвоём на недельку, бюджет тысяч 120.", "Туда обратно."])
    assert request["nights"] == 7 and request["round_trip"] is True
    assert request["travelers_count"] == 3 and request["budget_rub"] == 140000
    assert request["flight_needed"] is False


def test_explicit_return_trip_adds_flights_to_previous_hotel_only_request():
    request = {"destination": "KZN", "flight_needed": False}
    trip_request.apply_delta(request, trip_request.TripRequestDelta(),
                             text="Хочу в Сочи из Москвы с 2027-01-18, туда обратно с багажом.")
    assert request["destination"] == "AER" and request["flight_needed"] is True
    trip_request.apply_delta(request, trip_request.TripRequestDelta(),
                             text="Туда и обратно на поезде, нужен только отель.")
    assert request["flight_needed"] is False


def test_replanning_preserves_explicit_budget_units_and_validates_route_dates():
    delta = trip_request.TripRequestDelta
    request = {"destination": "AER", "origin_city": "Moscow", "travelers_count": 2, "start_date": "2027-01-17",
               "end_date": "2027-01-22", "nights": 5}
    trip_request.apply_delta(request, delta(origin_city="Екатеринбург"))
    assert "origin_city" not in request and request["origin_named"] == "Екатеринбург"
    trip_request.apply_delta(request, delta(budget_rub=214700), text=(
        "Потолок 100000 рублей на человека. Подходит ли пакет за 214700 ₽?"
    ))
    assert request["budget_rub"] == 200000
    trip_request.apply_delta(request, delta(travelers_count=3))
    assert request["budget_rub"] == 300000
    trip_request.apply_delta(request, delta(), text="На три ночи вместо пяти, дата заезда та же.")
    assert request["end_date"] == "2027-01-20" and request["nights"] == 3
    trip_request.apply_delta(request, delta(), text="Заезд 2027-01-24, выезд 2027-01-22.")
    assert request["end_date"] == "2027-01-22" and request["nights"] == -2
    trip_request.apply_delta(request, delta(), text="Выезд 2027-01-24, заезд 2027-01-22.")
    assert request["nights"] == 2
    trip_request.apply_delta(request, delta(destination_code="поезд", travelers_count=1),
                             text="Вместо поезда полетим из Москвы. Даты те же.")
    assert request["destination"] == "AER" and request["origin_city"] == "Moscow"
    assert request["travelers_count"] == 3 and request["nights"] == 2


def test_explicit_reset_can_fill_a_new_trip_and_remove_an_amenity():
    delta = trip_request.TripRequestDelta
    request = {"destination": "DXB", "visa_risk": True, "amenities": {"pool_required": True}}
    trip_request.apply_delta(request, delta(), text=(
        "Начни новую заявку. Только отель в Сочи, двое взрослых без детей, бюджет 70000 рублей."
    ))
    assert request["destination"] == "AER" and request["flight_needed"] is False
    assert request["travelers_count"] == 2 and request["budget_rub"] == 70000
    assert "visa_risk" not in request and "amenities" not in request
    trip_request.apply_delta(request, delta(pool=True), text="Нужен бассейн.")
    assert request["amenities"] == {"pool_required": True}
    trip_request.apply_delta(request, delta(pool=True), text="Бассейн не обязателен.")
    assert "amenities" not in request


def test_two_rooms_cost_more_than_the_budget_and_stay_separate_from_guests(db_path):
    req = {"travelers_count": 4}
    delta = trip_request.TripRequestDelta
    trip_request.apply_delta(req, delta(travelers_count=2), text="Нужно два двухместных номера.")
    assert req["travelers_count"] == 4 and req["rooms_count"] == 2
    search = search_free_request(destination="AER", origin_city="Moscow", nights=2, travelers_count=4,
                                 budget_rub=15000, flight_needed=False, rooms_count=req["rooms_count"], db_path=db_path)
    assert min_feasible_total(search, Constraints(), flight_needed=False) == 16400
    assert build_hotel_options(search, Constraints()) == []


def test_fractional_limit_and_implicit_model_rooms_are_grounded_in_text():
    req = {"travelers_count": 2}
    delta = trip_request.TripRequestDelta(budget_rub=5000, rooms_count=2, pool=True, min_stars=4)
    trip_request.apply_delta(req, delta, text="Максимум 24,5 тыс. рублей на человека. Бассейн по возможности.")
    assert req["budget_rub"] == 49000 and req["budget_per_person_rub"] == 24500
    assert "rooms_count" not in req and "min_stars" not in req and "amenities" not in req
    trip_request.apply_delta(req, trip_request.TripRequestDelta(),
                             text="Если с пересадкой, максимум 2 часа. Бюджет прежний.")
    assert req["short_layover"] is True and req["budget_rub"] == 49000
