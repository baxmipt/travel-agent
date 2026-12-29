"""Подсказки после справки. Фильтры меняются только при подтверждении в чате."""

import re

from travel_agent.agent.trip_request import AMENITY_FIELDS
from ui.dialog import _sections


# Поле заявки, тема вопроса, подтверждение в цитате, предложение и подпись кнопки.
_FILTERS = (
    ("free_cancellation", r"отмен|аннулир|возврат|вернуть деньги",
     r"бесплатн\w* отмен|отмен\w* (?:бесплатн|без штраф)",
     "отели с бесплатной отменой брони", "С бесплатной отменой отеля"),
    ("baggage_required", r"багаж|чемодан|ручн\w* клад", r"багаж",
     "тарифы с включённым багажом", "С багажом"),
    ("direct_only", r"прям\w* (?:рейс|перелет)|пересад|стыков",
     r"прям\w* (?:рейс|перелет)|без пересад", "прямые рейсы", "Без пересадок"),
    ("breakfast", r"завтрак|питани", r"завтрак",
     "отели с завтраком", "С завтраком"),
    ("family_room", r"семейн\w* номер|размещени\w* (?:с )?ребен|family room",
     r"семейн\w* номер|family room", "отели с семейным номером", "Семейный номер"),
    ("beach", r"пляж|у моря|побереж", r"пляж|у моря",
     "отели у пляжа", "У пляжа"),
)


def _cited_rules(answer):
    refs = answer.get("rule_refs") or []
    for line in answer.get("decision_rationale", "").lower().replace("ё", "е").splitlines():
        for index in re.findall(r"\[(\d{1,3})\]", line):
            if not 1 <= int(index) <= len(refs):
                continue
            ref = refs[int(index) - 1]
            key = (ref.get("source"), ref.get("document_id"), ref.get("section"))
            if str(key[0]).startswith("data/documents/") and key in _sections():
                yield line, " ".join(_sections()[key]).lower().replace("ё", "е")


def suggestion(question: str, answer: dict, req: dict) -> tuple[str, str, dict] | None:
    """Предложить один фильтр, упомянутый и в вопросе, и в подтверждённом правиле."""
    if not req or answer.get("outcome_type", "info") != "info":
        return None
    question = question.lower().replace("ё", "е")
    rules = list(_cited_rules(answer))
    for field, topic, evidence, description, label in _FILTERS:
        if not re.search(topic, question):
            continue
        if field == "free_cancellation" and re.search(
            r"билет|рейс|перелет|тариф|\bтур(?:а|у|ом|е|ы|ов)?\b|пакет", question
        ):
            continue
        if req.get(field) or req.get("amenities", {}).get(AMENITY_FIELDS.get(field, field)):
            continue
        if any(re.search(evidence, line) and re.search(evidence, source) for line, source in rules):
            return f"Оставить в вашей подборке только {description}?", label, {field: True}
    return None
