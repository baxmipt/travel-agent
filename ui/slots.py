"""Однозначные короткие ответы на вопросы анкеты. Свободный текст остаётся модели."""

import re
from decimal import Decimal, localcontext

from pydantic import ValidationError

from travel_agent.agent.trip_request import TripRequestDelta


class SlotError(ValueError):
    def __init__(self, field: str, message: str):
        super().__init__(message)
        self.field = field


_HINTS = {
    "nights": "Количество ночей должно быть целым числом от 1 до 60.",
    "travelers_count": "Укажите число путешественников от 1 до 20.",
    "budget_rub": "Укажите положительную сумму в целых рублях.",
}


def validate_fields(fields: dict) -> None:
    """Используем ограничения заявки и поясняем, какое именно поле исправить."""
    for field, hint in _HINTS.items():
        value = fields.get(field)
        if value is None:
            continue
        if isinstance(value, bool):
            raise SlotError(field, hint)
        try:
            TripRequestDelta(**{field: value})
        except ValidationError:
            prefix = f"Получил {value}. " if isinstance(value, (int, float, Decimal)) else ""
            raise SlotError(field, prefix + hint) from None


def _normalize(text: str) -> str:
    return " ".join(text.casefold().replace("ё", "е").split()).rstrip(".! ")


def yes_no(text: str) -> bool | None:
    text = _normalize(text)
    if text in {"да", "ага", "давайте", "давай", "верно", "подходит", "согласен", "согласна",
                "конечно", "подтверждаю", "ок", "хорошо"}:
        return True
    if text in {"нет", "не подходит", "неа"}:
        return False
    # Только законченный ответ. «Не нужно ли ...?» и пожелания с уточнением
    # должны остаться у маршрутизатора.
    if m := re.fullmatch(r"(?:(да|нет),? )?(?:(?:мне|нам) )?(не )?"
                         r"(?:нужен|нужн[аоы]|надо|требу(?:ется|ются))", text):
        positive = not m[2]
        if not m[1] or (m[1] == "да") == positive:
            return positive
    return None


_NUMBER = r"[+\-−]?(?:\d{1,3}(?: \d{3})+|\d+)(?:[.,]\d+)?"
_SCALE = r"тыс\.?|тысяч[аи]?|[кk]|млн\.?|миллион(?:а|ов)?"
_CURRENCY = r"₽|р\.?|руб\.?|рубл(?:ь|я|ей)"
_BUDGET = (r"(?:(?:мой|общий|новый) )?бюджет\s*[:=—]?\s*(?:до )?"
           r"|(?:измени|поменяй|исправь) бюджет (?:на |до )"
           r"|(?:увеличь|снизь|уменьши|подними) бюджет до ")
_AMOUNT = rf"({_NUMBER})\s*({_SCALE})?\s*(?:{_CURRENCY})?"
_MONEY = re.compile(rf"(?:{_BUDGET})?{_AMOUNT}")
_COUNT = {
    "один": 1, "одна": 1, "одного": 1, "одну": 1,
    "два": 2, "две": 2, "двое": 2, "двоих": 2,
    "три": 3, "трое": 3, "троих": 3,
    "четыре": 4, "четверо": 4, "четверых": 4,
    "пять": 5, "пятеро": 5, "пятерых": 5,
}
_GROUP = {"вдвоем": 2, "втроем": 3, "вчетвером": 4, "впятером": 5}
_PEOPLE = r"чел|человека?|гост(?:ь|я|ей)|турист(?:а|ов)?"
_INCREASE = r"увеличь(?:те)?|увеличить|подними(?:те)?|поднять|повысить|повысь(?:те)?"
_DECREASE = r"уменьши(?:те|ть)?|снизь(?:те)?|снизить|сократи(?:те|ть)?"


def _quantity(field: str, amount: str, unit: str | None = None) -> int:
    # Не округляем дробные значения до целых и не используем двоичную арифметику.
    amount = amount.replace(" ", "").replace(",", ".").replace("−", "-")
    if len(amount) > 256:
        raise SlotError(field, "Слишком длинное число. " + _HINTS[field])
    with localcontext() as ctx:
        ctx.prec = len(amount) + 7
        value = Decimal(amount)
        if unit:
            value *= 1_000_000 if unit.startswith("м") else 1_000
    validate_fields({field: value})
    return int(value)


def parse_relative(text: str) -> dict | None:
    """Вернуть только приращение. Для абсолютного значения нужна текущая заявка."""
    text = re.sub(r"^(?:а )?теперь ", "", _normalize(text))
    if m := re.fullmatch(rf"({_INCREASE}|{_DECREASE}) бюджет на {_AMOUNT}", text):
        verb, amount, unit = m.groups()
        if not amount[0].isdigit():
            return None
        try:
            value = _quantity("budget_rub", amount, unit)
        except SlotError:
            return None
        return {"budget_delta": value if re.fullmatch(_INCREASE, verb) else -value}
    if m := re.fullmatch(
        rf"нас (?:(?:будет|стало|станет) )?на (\w+)(?: (?:{_PEOPLE}))? (больше|меньше)", text
    ):
        count = int(m[1]) if re.fullmatch(r"\d{1,3}", m[1]) else _COUNT.get(m[1])
        if count:
            return {"travelers_delta": count if m[2] == "больше" else -count}
    return None


def _numeric(text: str, pending: str | None) -> dict | None:
    unit = None
    if pending == "budget_rub":
        text = text.removeprefix("до ")
    if re.fullmatch(rf"(?:на )?{_NUMBER}", text):
        # Без единицы измерения число относится только к ожидаемому числовому полю.
        if pending not in _HINTS:
            return None
        field, amount = pending, text.removeprefix("на ")
    elif m := re.fullmatch(rf"(?:на )?({_NUMBER})\s*(?:ночь|ночи|ночей|сутки|суток|день|дня|дней)", text):
        field, amount = "nights", m[1]
    elif m := re.fullmatch(rf"(?:ночей|дней) (?:на )?({_NUMBER})", text):
        field, amount = "nights", m[1]
    elif m := re.fullmatch(rf"(?:нас |на )?({_NUMBER})\s*(?:{_PEOPLE})", text):
        field, amount = "travelers_count", m[1]
    elif m := re.fullmatch(rf"(?:нас|человек|гостей|туристов) ({_NUMBER})", text):
        field, amount = "travelers_count", m[1]
    else:
        if m := _MONEY.fullmatch(text):
            amount, unit = m.groups()
        elif m := re.fullmatch(rf"(?:{_BUDGET})?({_SCALE}) ({_NUMBER})(?: (?:{_CURRENCY}))?", text):
            unit, amount = m.groups()
        else:
            return None
        field = "budget_rub"
    return {field: _quantity(field, amount, unit)}


def check_proposed_value(text: str, pending: str | None) -> str | None:
    """Проверить предположительное значение поля, не записывая его в заявку."""
    if pending not in _HINTS:
        return None
    phrase = _normalize(text).rstrip("? ")
    match = re.fullmatch(
        r"(?:(?:а|и) )?(?:(?:что(?: (?:будет|произойдет))?,? )?если|можно(?: ли)?) "
        r"(?:(?:я|мы) )?(?:(?:хочу|хотим|захочу|захотим|нужно|надо|будет) )?(.+?)"
        r"(?:,? (?:хочу|хотим|нужно|надо|можно))?", phrase,
    )
    if not match:
        return None
    try:
        fields = parse_slot(match[1], pending)
    except SlotError as exc:
        if exc.field == pending:
            return f"Это ограничение формы подбора. {_HINTS[pending]} Заявку я не менял."
        return None
    if fields and pending in fields:
        return "Форма подбора допускает такое значение. Чтобы его сохранить, укажите его в ответе."
    return None


def parse_slot(text: str, pending: str | None) -> dict | None:
    """Только полное совпадение. Не забираем числа из вопросов и составных реплик."""
    text = _normalize(text)
    group = re.sub(r"^(?:а )?теперь ", "", text)
    if group in _GROUP:
        return {"travelers_count": _GROUP[group]}
    if pending == "travelers_count" and group in _COUNT:
        return {"travelers_count": _COUNT[group]}
    if m := re.fullmatch(rf"нас (?:(?:будет|стало|станет) )?(\w+)(?: (?:{_PEOPLE}))?", group):
        if m[1] in _COUNT or m[1].isdecimal():
            return {"travelers_count": _quantity("travelers_count", str(_COUNT.get(m[1], m[1])))}
    if pending in ("baggage_required", "round_trip") and (choice := yes_no(text)) is not None:
        return {pending: choice}
    if pending == "round_trip" and text == "туда":
        return {"round_trip": False}
    if re.fullmatch(r"(?:только туда|туда только|в одну сторону|без обратного билета)", text):
        return {"round_trip": False}
    if re.fullmatch(r"(?:туда(?: и |[-–— ]+)обратно|в обе стороны|с обратным билетом)", text):
        return {"round_trip": True}
    if pending == "baggage_required":
        if text == "багаж":
            return {"baggage_required": True}
        # Уточнение противопоставляет багаж и ручную кладь. Без него
        # короткие «хватит» и «достаточно» могут относиться к другому вопросу.
        if re.fullmatch(
            r"(?:(?:мне|нам) )?(?:(?:хватит|достаточно)(?: ручной(?: клади)?)?"
            r"|(?:только )?ручн(?:ая|ой)(?: клади)?(?: хватит| достаточно)?)", text
        ):
            return {"baggage_required": False}
    if re.fullmatch(r"(?:с багажом|багаж нужен|нужен багаж)", text):
        return {"baggage_required": True}
    if text in {"без багажа", "багаж не нужен", "не нужен багаж"} or re.fullmatch(
        r"(?:только |достаточно |хватит |с )?ручн(?:ая кладь|ой клади|ой кладью)", text
    ):
        return {"baggage_required": False}
    return _numeric(text, pending)
