"""Неизвестное направление не должно молча подменяться прежним."""

from travel_agent.agent.trip_request import TripRequestDelta, apply_delta


def test_unknown_city_flags_and_resets_previous():
    # был выбран Сочи, пользователь называет Крым (которого нет в данных)
    req = {"destination": "AER", "nights": 5}
    apply_delta(req, TripRequestDelta(destination_code="CRY"))
    assert req.get("destination") is None  # старое направление сброшено
    assert req.get("unknown_destination") == "CRY"
    assert req["nights"] == 5  # прочие поля не тронуты


def test_known_city_clears_unknown_flag():
    req = {"unknown_destination": "CRY"}
    apply_delta(req, TripRequestDelta(destination_code="AER"))
    assert req["destination"] == "AER"
    assert "unknown_destination" not in req


def test_none_destination_keeps_current():
    # пользователь уточняет другое поле, направление не называет
    req = {"destination": "AER"}
    apply_delta(req, TripRequestDelta(nights=4))
    assert req["destination"] == "AER"
    assert "unknown_destination" not in req
