"""Interpret short answers using the field the assistant actually asked for."""

import re
from datetime import date, timedelta
from decimal import Decimal

from travel_agent.agent.trip_request import ORIGIN_ALIASES, TripRequestDelta


class ReplyValidationError(ValueError):
    pass


def bind_short_reply(text: str, fields) -> TripRequestDelta | None:
    fields = set(fields or ())
    message = text.casefold().strip().rstrip(".!?").strip()
    if not fields:
        return None
    if fields in ({"baggage_required"}, {"with_child"}):
        answers = {"да": True, "ага": True, "угу": True, "конечно": True,
                   "yes": True, "yeah": True, "yep": True, "sure": True,
                   "нет": False, "неа": False, "no": False, "nope": False}
        if message in answers:
            return TripRequestDelta(**{next(iter(fields)): answers[message]})
    counts = fields & {"nights", "travelers_count", "rooms_count", "budget_rub"}
    number = re.fullmatch(r"[+-]?\d+(?:[.,]\d+)?", message)
    if number:
        if len(counts) != 1:
            if "start_date" in fields:
                raise ReplyValidationError("Для даты нужны день, месяц и год. Например, 2027-01-18. Другие параметры не менял.")
            raise ReplyValidationError("Неясно, к какому из запрошенных параметров относится число. "
                                       "Укажите параметр вместе со значением. Заявку не менял.")
        field = counts.pop()
        amount = Decimal(message.replace(",", "."))
        limits = {"nights": (60, "ночей"), "travelers_count": (20, "человек"),
                  "rooms_count": (20, "номеров"), "budget_rub": (None, "рублей")}
        maximum, unit = limits[field]
        if amount != amount.to_integral_value() or amount < 1 or maximum and amount > maximum:
            bound = f"от 1 до {maximum}" if maximum else "больше нуля"
            raise ReplyValidationError(f"Вы указали {text.strip()} {unit}. Допустимы только целые значения {bound}. "
                                       "Другие параметры не менял.")
        return TripRequestDelta(**{field: int(amount)})
    if "origin_city" in fields:
        alias = re.sub(r"^(?:из|from)\s+", "", message)
        if origin := ORIGIN_ALIASES.get(alias):
            return TripRequestDelta(origin_city=origin)
    if "round_trip" in fields:
        if message in {"да", "нет", "yes", "no"}:
            raise ReplyValidationError("Здесь нужно выбрать тип поездки. Напишите «туда», «туда-обратно» "
                                       "или «только отель», чтобы я не угадывал по ответу «да» или «нет».")
        if re.fullmatch(r"(?:только\s+)?(?:туда|в одну сторону|one[- ]way|only there)", message):
            return TripRequestDelta(round_trip=False, flight_needed=True)
        if re.fullmatch(r"туда(?:\s+(?:и\s+)?|[-–—])обратно|round[- ]trip", message):
            return TripRequestDelta(round_trip=True, flight_needed=True)
    if "start_date" in fields:
        offsets = {"сегодня": 0, "завтра": 1, "послезавтра": 2, "today": 0, "tomorrow": 1,
                   "the day after tomorrow": 2}
        if message in offsets:
            return TripRequestDelta(start_date=(date.today() + timedelta(days=offsets[message])).isoformat())
    if fields == {"baggage_required"}:
        if re.fullmatch(r"(?:да[,\s]+)?(?:багаж )?нужен(?: багаж)?", message):
            return TripRequestDelta(baggage_required=True)
        if re.fullmatch(r"(?:нет[,\s]+)?(?:багаж )?не нужен(?: багаж)?|"
                        r"в руках понесу|(?:только )?ручная кладь|достаточно ручной клади|carry[- ]on(?: only)?", message):
            return TripRequestDelta(baggage_required=False)
    return None


def question_clarification(text: str, fields, question: str | None) -> str | None:
    if not question or not re.search(
        r"\b(?:(?:ты|вы)\s+(?:меня\s+)?(?:сейчас\s+)?(?:про\s+\w+\s+)?(?:спрашива\w*|уточня\w*)|"
        r"(?:что|о ч[её]м|про что)\s+(?:ты\s+|вы\s+)?(?:сейчас\s+)?(?:спрашива\w*|уточня\w*)|"
        r"what are you asking)\b", text, re.I,
    ):
        return None
    labels = {"nights": "длительность поездки в ночах", "origin_city": "город вылета",
              "budget_rub": "бюджет поездки", "travelers_count": "число путешественников",
              "rooms_count": "число номеров", "start_date": "дату начала поездки",
              "round_trip": "тип билета", "baggage_required": "нужен ли багаж"}
    label = next((labels[f] for f in fields or () if f in labels), "параметры из последнего вопроса")
    return f"Сейчас уточняю {label}. " + question.removeprefix("🙏 Извините, не так понял. ")
