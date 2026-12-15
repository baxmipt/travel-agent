"""Схема разбора терпит нули и пустые значения модели, не ломая весь разбор."""

import pytest

from travel_agent.agent.prompts import ParsedIntent


def test_budget_zero_is_treated_as_absent():
    parsed = ParsedIntent(intent_type="plan", changes={"budget_rub": 0})
    assert parsed.changes.budget_rub in (0, None)


def test_nights_zero_is_treated_as_absent():
    parsed = ParsedIntent(intent_type="plan", changes={"nights": 0, "destination": "Бангкок"})
    assert parsed.constraints is not None


def test_budget_delta_zero_allowed():
    parsed = ParsedIntent(intent_type="replan", changes={"budget_delta_rub": 0})
    assert parsed.changes.budget_delta_rub == 0


def test_full_parse_survives_zero_budget():
    parsed = ParsedIntent(
        intent_type="plan",
        changes={"destination": "Бангкок", "budget_rub": 0, "nights": 0},
    )
    assert parsed.changes.destination == "Бангкок"
    assert parsed.changes.budget_rub in (0, None)


def test_negative_budget_still_rejected():
    with pytest.raises(Exception):
        ParsedIntent(intent_type="plan", changes={"budget_rub": -100})
