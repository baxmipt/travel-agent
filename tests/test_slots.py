import pytest

from ui.slots import SlotError, parse_relative, parse_slot, validate_fields, yes_no


@pytest.mark.parametrize("pending, text, value", [
    ("nights", "12", 12),
    ("travelers_count", "12", 12),
    ("budget_rub", "12", 12),
    ("budget_rub", "12345678", 12_345_678),
    ("budget_rub", "1\u202f750 000", 1_750_000),
    ("budget_rub", "до 290 тыс. руб.", 290_000),
    ("round_trip", "Туда.", False),
    ("round_trip", "туда только", False),
    ("round_trip", "туда-обратно", True),
    ("round_trip", "туда и обратно", True),
    ("baggage_required", "Хватит ручной клади.", False),
    ("baggage_required", "с багажом", True),
    ("baggage_required", "Нет.", False),
    ("round_trip", "Да", True),
])
def test_short_answers_bind_to_expected_field(pending, text, value):
    assert parse_slot(text, pending) == {pending: value}


@pytest.mark.parametrize("text", [
    "Хватит.", "хватит ручной", "ручной", "ручная", "достаточно", "нам хватит",
    "только ручная", "ручной достаточно", "мне ручной клади хватит",
])
def test_elliptical_baggage_answers_only_with_pending_baggage(text):
    assert parse_slot(text, "baggage_required") == {"baggage_required": False}
    assert parse_slot(text, "round_trip") is None
    assert parse_slot(text, None) is None


@pytest.mark.parametrize("text", [
    "Хватит?", "ручной клади достаточно?", "Хватит ли ручной клади",
    "мне не хватит ручной", "ручной недостаточно", "не ручная, а багаж",
    "хватит, но теперь нас пятеро", "достаточно, добавь обратный билет",
])
def test_baggage_questions_negations_and_mixed_turns_stay_with_router(text):
    assert parse_slot(text, "baggage_required") is None


@pytest.mark.parametrize("text, field, value", [
    ("на 10 ночей", "nights", 10),
    ("дней на 16", "nights", 16),
    ("нас 3", "travelers_count", 3),
    ("12 человек", "travelers_count", 12),
    ("Бюджет 173000", "budget_rub", 173_000),
    ("снизь бюджет до 93к", "budget_rub", 93_000),
    ("1,25 миллиона рублей", "budget_rub", 1_250_000),
    ("тысяч 170", "budget_rub", 170_000),
    ("154 999 ₽", "budget_rub", 154_999),
])
def test_explicit_field_wins_over_pending(text, field, value):
    assert parse_slot(text, "origin_city") == {field: value}


@pytest.mark.parametrize("text", [
    "Уменьши бюджет на 5000", "Что если 17 ночей?", "130 евро",
    "Сколько можно взять багажа?", "Тур за 85000 без проверки документов",
    "В один конец и уточни правила пересадки", "4 ночи, багаж нужен", "5 или 6",
])
def test_uncertain_or_compound_answers_stay_with_router(text):
    assert parse_slot(text, "budget_rub") is None


@pytest.mark.parametrize("field, bad, boundary", [
    ("nights", 61, 60), ("nights", 0, 1),
    ("travelers_count", 21, 20), ("budget_rub", -1, 1), ("budget_rub", 1.5, 1),
])
def test_numeric_constraints_match_the_model(field, bad, boundary):
    for call in (lambda: parse_slot(str(bad), field), lambda: validate_fields({field: bad})):
        with pytest.raises(SlotError) as err:
            call()
        assert err.value.field == field
    assert parse_slot(str(boundary), field) == {field: boundary}
    validate_fields({field: None})


def test_acknowledgement_is_scoped():
    assert yes_no("Нет, не нужен.") is False
    assert yes_no("Да!") is True
    assert yes_no("Да, а если поменять рейс?") is None
    assert parse_slot("22", None) is None
    assert parse_slot("нет", "destination") is None


@pytest.mark.parametrize("text", ["не нужно", "нам не нужны", "нет, не нужна", "Не требуется!", "не надо"])
def test_negative_short_answers_require_a_pending_boolean(text):
    assert parse_slot(text, "baggage_required") == {"baggage_required": False}
    assert parse_slot(text, "round_trip") == {"round_trip": False}
    assert parse_slot(text, None) is None
    assert parse_slot(text, "nights") is None


@pytest.mark.parametrize("text", ["Не нужно?", "не нужно ли платить?", "Не нужно, но хочу завтрак",
                                  "да, не нужно", "нет, нужен", "нужно ли это детям?"])
def test_only_unambiguous_yes_no_answers_bind_to_the_pending_question(text):
    assert yes_no(text) is None
    assert parse_slot(text, "baggage_required") is None


@pytest.mark.parametrize("text, field, delta", [
    ("Уменьши бюджет на 2 300 рублей", "budget_delta", -2300),
    ("повысить бюджет на 13 тысяч", "budget_delta", 13_000),
    ("Снизьте бюджет на 0,1 млн ₽.", "budget_delta", -100_000),
    ("поднять бюджет на 8к", "budget_delta", 8_000),
    ("нас будет на одного больше", "travelers_delta", 1),
    ("нас на двоих меньше", "travelers_delta", -2),
    ("Нас стало на 4 человека больше!", "travelers_delta", 4),
])
def test_relative_changes_are_signed_and_not_absolute(text, field, delta):
    assert parse_relative(text) == {field: delta}
    assert parse_slot(text, "travelers_count") is None


@pytest.mark.parametrize("text", [
    "Уменьши бюджет до 44 тысяч", "поменять бюджет на 55000", "увеличь бюджет на -5000",
    "на двоих меньше", "нас будет на одного больше?", "что если нас станет на двоих меньше",
    "Нас будет на 2 больше, а сколько стоит номер?", "подними бюджет на 50 евро",
    "повысь бюджет на 10% и добавь багаж", "на 15000", "увеличить бюджет на 0",
])
def test_ambiguous_or_compound_request_is_not_a_relative_change(text):
    assert parse_relative(text) is None


@pytest.mark.parametrize("text, count", [
    ("Нас двое", 2), ("А теперь нас будет трое", 3), ("Вдвоём", 2),
    ("Нас будет четверо", 4), ("Нас пятеро", 5), ("теперь нас 6", 6),
])
def test_group_count_replaces_previous_value(text, count):
    assert parse_slot(text, None) == {"travelers_count": count}
    assert parse_relative(text) is None
