from copy import deepcopy

import pytest

from ui.dialog import ChatTurn, _sections
from ui.suggestions import suggestion


def answer_with(phrase):
    for (source, doc, section), paragraphs in _sections().items():
        for line in "\n".join(paragraphs).splitlines():
            if phrase in line.lower():
                return {"outcome_type": "info", "decision_rationale": line + " [1]",
                        "rule_refs": [{"source": source, "document_id": doc, "section": section}]}
    raise AssertionError(phrase)


@pytest.mark.parametrize("question, phrase, field", [
    ("Можно ли отменить бронь?", "бесплатная отмена", "free_cancellation"),
    ("Зависит ли отмена от смены планов?", "с бесплатной отменой", "free_cancellation"),
    ("Как выбрать тариф с багажом?", "тарифы с багажом", "baggage_required"),
    ("Какие правила для пересадок?", "прямые рейсы", "direct_only"),
    ("Как учитывать питание в отеле?", "просит завтрак", "breakfast"),
    ("Что с семейным номером?", "family room", "family_room"),
    ("Какой отель подойдёт у моря?", "до пляжа", "beach"),
])
def test_suggestion_is_supported_and_requires_confirmation(question, phrase, field):
    req = {"destination": "KZN", "amenities": {}}
    before = deepcopy(req)
    prompt, label, fields = suggestion(question, answer_with(phrase), req)
    assert req == before and prompt.endswith("?") and label
    assert fields == {field: True} and getattr(ChatTurn(route="trip", **fields), field)


def test_no_unrelated_or_duplicate_filters():
    hotel = answer_with("бесплатная отмена")
    req = {"destination": "AER"}
    for q in ["Можно ли отменить билет?", "Как вернуть деньги за тур?", "Условия отмены тура?",
              "Как выбрать номер?"]:
        assert suggestion(q, hotel, req) is None
    assert suggestion("Отмена?", hotel, dict(req, amenities={"free_cancellation_required": True})) is None
    assert suggestion("Багаж?", answer_with("тарифы с багажом"), dict(req, baggage_required=True)) is None


def test_refusals_and_unknown_sources_offer_no_action():
    answer = answer_with("бесплатная отмена")
    for change in ({"rule_refs": []}, {"rule_refs": [{"source": "invented"}]},
                   {"decision_rationale": "Нет ответа."}, {"outcome_type": "clarification"},
                   {"decision_rationale": "Бесплатная отмена [2]"}):
        assert suggestion("Отмена брони?", answer | change, {"nights": 3}) is None
