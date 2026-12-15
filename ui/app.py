"""Живой веб-ассистент планировщика на Chainlit.

Собирает заявку из свободного диалога: направление, откуда, туда-обратно,
сколько ночей, сколько человек, бюджет, багаж, удобства. Недостающее
переспрашивает по одному. Когда данных достаточно — подбирает поездку
функцией search_free_request + select_plan (то же ядро, без готовой группы).

Запуск (из корня репозитория, .env заполнен):
    .venv-ui\\Scripts\\python -m dotenv -f .env run -- .venv-ui\\Scripts\\chainlit run ui/app.py
"""

import re

import chainlit as cl

from travel_agent.agent.destinations import destination_code
from travel_agent.agent.rules import merge_constraints, select_plan, _flight_label, _hotel_label
from travel_agent.agent.schemas import Constraints
from travel_agent.db.tools import search_free_request

DESTINATION_NAME = {
    "RGK": "Горный Алтай", "AER": "Сочи", "KZN": "Казань", "KGD": "Калининград",
    "IST": "Стамбул", "DXB": "Дубай", "BKK": "Бангкок", "AYT": "Анталья",
    "BCN": "Барселона", "HKT": "Пхукет",
}
ORIGINS = {"москв": "Moscow", "moscow": "Moscow", "петербург": "St Petersburg",
           "спб": "St Petersburg", "питер": "St Petersburg"}

AMENITY_TERMS = {
    "pool_required": r"бассейн",
    "sauna_required": r"саун|спа\b|spa",
    "air_conditioning_required": r"кондиционер",
    "parking_required": r"парковк",
    "beach_required": r"у мор|пляж|берег",
    "family_room_required": r"семейн",
    "breakfast_required": r"завтрак",
    "direct_only": r"прям\w* рейс|без пересад",
    "free_cancellation_required": r"бесплатн\w* отмен|возврат",
}


def _extract(text: str, req: dict) -> None:
    """Дополнить заявку полями, которые пользователь назвал в этой реплике."""
    low = " ".join(text.casefold().replace("ё", "е").split())

    code = destination_code(text)
    if code in DESTINATION_NAME:
        req["destination"] = code
    for marker, city in ORIGINS.items():
        if marker in low and "куда" not in low:
            req.setdefault("origin_city", city)

    if re.search(r"туда[- ]обратно|в обе|обратн", low):
        req["round_trip"] = True
    elif re.search(r"в одну сторону|только туда|без обратн", low):
        req["round_trip"] = False

    nights = re.search(r"(\d+)\s*(?:ноч|дн)", low)
    if nights:
        req["nights"] = int(nights.group(1))

    people = re.search(r"(\d+)\s*(?:человек|чел|персон|взросл|пассажир)", low)
    if people:
        req["travelers_count"] = int(people.group(1))
    elif re.search(r"\bодин\b|\bвдвоем\b|\bпара\b|\bпарой\b", low):
        req.setdefault("travelers_count", 1 if "один" in low else 2)

    budget = re.search(r"(\d[\d\s]{2,})\s*(?:руб|р\b|₽|тыс|к\b)", low)
    if budget:
        raw = budget.group(1).replace(" ", "")
        value = int(raw)
        if re.search(r"тыс|к\b", low[budget.end() - 3:budget.end() + 3]):
            value *= 1000
        req["budget_rub"] = value
    else:
        tys = re.search(r"(\d{2,3})\s*(?:тыс|к)\b", low)
        if tys:
            req["budget_rub"] = int(tys.group(1)) * 1000

    if re.search(r"с багаж|нужен багаж|багаж нужен", low):
        req["baggage_required"] = True
    elif re.search(r"без багаж|ручн\w* клад", low):
        req["baggage_required"] = False

    amenities = req.setdefault("amenities", {})
    for field_name, pattern in AMENITY_TERMS.items():
        if re.search(pattern, low):
            amenities[field_name] = True


def _next_question(req: dict) -> str | None:
    if not req.get("destination"):
        return ("Куда хотите поехать? Доступные направления: "
                + ", ".join(sorted(DESTINATION_NAME.values())) + ".")
    if not req.get("origin_city"):
        return "Из какого города вылет — Москва или Санкт-Петербург?"
    if "round_trip" not in req:
        return "Нужен билет туда-обратно или только в одну сторону?"
    if not req.get("nights"):
        return "На сколько ночей планируете поездку?"
    if not req.get("travelers_count"):
        return "Сколько человек поедет?"
    if not req.get("budget_rub"):
        return "Какой бюджет на поездку (в рублях)?"
    if "baggage_required" not in req:
        return "Багаж нужен или достаточно ручной клади?"
    return None


def _summary(req: dict) -> str:
    rt = "туда-обратно" if req.get("round_trip") else "в одну сторону"
    bag = "с багажом" if req.get("baggage_required") else "ручная кладь"
    extra = [k for k in req.get("amenities", {})]
    tail = f", удобства: {', '.join(extra)}" if extra else ""
    return (f"{DESTINATION_NAME.get(req['destination'], req['destination'])}, из {req['origin_city']}, "
            f"{rt}, {req['nights']} ноч., {req['travelers_count']} чел., бюджет {req['budget_rub']} ₽, {bag}{tail}")


def _constraints(req: dict) -> Constraints:
    fields = dict(req.get("amenities", {}))
    if req.get("baggage_required"):
        fields["baggage_required"] = True
    return Constraints(**fields)


def _format(plan, req: dict) -> str:
    if plan is None:
        return ("❓ **Не нашёл вариант в этих рамках.** Попробуйте поднять бюджет, "
                "сократить ночи или смягчить требования — скажите, что меняем.")
    lines = ["✅ **Нашёл вариант:**", "", plan.rationale_parts[0], f"- {plan.rationale_parts[1]}"]
    if plan.tour_id:
        lines.append(f"- итого {plan.total_price_rub} ₽")
    else:
        lines.append(f"- {plan.rationale_parts[2]}")
    if plan.violations:
        lines.append(f"\n⚠️ оговорка: {', '.join(plan.violations)}")
    return "\n".join(lines)


@cl.on_chat_start
async def start():
    cl.user_session.set("req", {})
    await cl.Message(content=(
        "Здравствуйте! Подберу поездку: перелёт и отель.\n\n"
        "Расскажите, **куда**, **откуда**, на **сколько**, **сколько человек** и **бюджет**. "
        "Чего не укажете — переспрошу.\n\n"
        "Например: «Хочу в Сочи из Москвы, вдвоём, 5 ночей, бюджет 120 тысяч, с багажом»."
    )).send()


@cl.on_message
async def on_message(message: cl.Message):
    req = cl.user_session.get("req") or {}
    _extract(message.content, req)
    cl.user_session.set("req", req)

    question = _next_question(req)
    if question:
        await cl.Message(content=question).send()
        return

    async with cl.Step(name="Подбираю поездку") as step:
        try:
            search = search_free_request(
                destination=req["destination"], origin_city=req["origin_city"],
                nights=req["nights"], travelers_count=req["travelers_count"],
                budget_rub=req["budget_rub"],
            )
            merged = merge_constraints(search, _constraints(req))
            plan = select_plan(search, merged)
            step.output = _summary(req)
        except ValueError as exc:
            await cl.Message(content=f"❓ {exc}. Уточните направление или параметры.").send()
            return
        except Exception as exc:
            step.output = f"{type(exc).__name__}: {exc}"
            await cl.Message(content="⚠️ Что-то пошло не так, попробуйте переформулировать.").send()
            return

    await cl.Message(content=f"_Заявка: {_summary(req)}_\n\n" + _format(plan, req)).send()
    await cl.Message(content="Можно изменить любой параметр — например «бюджет 180 тысяч» или «другой город».").send()
