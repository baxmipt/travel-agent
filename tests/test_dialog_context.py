from datetime import date

import pytest

from travel_agent.agent.crisis import crisis_reply, crisis_state, resume_only
from travel_agent.agent.dialog_context import ReplyValidationError, bind_short_reply, question_clarification
from travel_agent.agent.trip_request import TripRequestDelta, apply_delta


@pytest.mark.parametrize("value", ["0", "100", "1000", "-2", "2.5"])
def test_invalid_nights_are_rejected_as_nights_without_mutating_budget(value):
    with pytest.raises(ReplyValidationError, match="ночей"):
        bind_short_reply(value, ("nights",))


@pytest.mark.parametrize(("fields", "number", "field", "expected"), [
    (("nights",), "10", "nights", 10),
    (("travelers_count",), "1", "travelers_count", 1),
    (("rooms_count",), "2", "rooms_count", 2),
    (("budget_rub", "confirm"), "1000", "budget_rub", 1000),
])
def test_number_fills_only_the_requested_field(fields, number, field, expected):
    delta = bind_short_reply(number, fields)
    assert delta.model_dump(exclude_none=True) == {field: expected}


def test_short_origin_one_way_and_today():
    assert bind_short_reply("Москва", ("origin_city",)).origin_city == "Moscow"
    assert bind_short_reply("Туда", ("round_trip", "flight_needed")).round_trip is False
    assert bind_short_reply("One way", ("round_trip", "flight_needed")).flight_needed is True
    assert bind_short_reply("сегодня", ("start_date", "end_date")).start_date == date.today().isoformat()


def test_model_cannot_invent_a_destination_or_price_for_a_number():
    request = {"destination": "AER", "origin_city": "St Petersburg", "budget_rub": 90000}
    apply_delta(request, TripRequestDelta(destination_code="IST", origin_city="Moscow"), text="Москва")
    assert request["destination"] == "AER" and request["origin_city"] == "Moscow"
    apply_delta(request, TripRequestDelta(budget_rub=1000, destination_code="IST", origin_city="St Petersburg"), text="1000")
    assert request == {"destination": "AER", "origin_city": "Moscow", "budget_rub": 90000}
    apply_delta(request, TripRequestDelta(), text="Бюджет 100000 рублей, вместо Сочи хочу в Казань.")
    assert request["destination"] == "KZN" and request["budget_rub"] == 100000


def test_question_about_the_question_preserves_context():
    reply = question_clarification("Ты меня сейчас про ночи спрашиваешь?", ("nights",), "На сколько ночей планируете поездку?")
    assert "длительность" in reply and "ночей" in reply
    assert question_clarification("Хочу на десять ночей", ("nights",), "На сколько ночей?") is None


def test_safe_resume_and_new_danger_have_separate_paths():
    assert crisis_state("Все окей, давай продолжать", "self") is None
    assert resume_only("Все окей, давай продолжать")
    assert not resume_only("Я в безопасности. Давай в Сочи")
    assert crisis_state("Все окей, но я хочу умереть сейчас", "self") == "self"
    assert crisis_state("Я не в безопасности, давай продолжать", "self") == "self"
    assert crisis_state("Я в безопасности", "other") == "other"
    assert crisis_state("Друг сейчас в безопасности", "other") is None
    assert crisis_reply("self", "ru", follow_up=True) != crisis_reply("self", "ru")
    assert crisis_state("Не уверен, что всё окей. Продолжим", "self") == "self"
    assert crisis_state("Поедем в Сочи, хочу умереть сейчас") == "self"
