"""Живой веб-ассистент планировщика на Chainlit.

Понимает свободную речь: поля заявки из каждой реплики извлекает GigaChat
(структурой TripRequestDelta), а не регулярки. Накопленная заявка живёт в сессии,
недостающее переспрашивается по одному. Подбор — search_free_request + select_plan
(то же ядро, без готовой группы из БД).

Запуск (из корня репозитория, .env заполнен):
    .venv-ui\\Scripts\\python -m dotenv -f .env run -- .venv-ui\\Scripts\\chainlit run ui/app.py
"""

import os

import chainlit as cl

from travel_agent.agent.rules import merge_constraints, select_plan, _flight_label, _hotel_label
from travel_agent.agent.schemas import Constraints
from travel_agent.agent.trip_request import (
    DESTINATIONS, ORIGINS, EXTRACT_PROMPT, TripRequestDelta, apply_delta,
)
from travel_agent.db.tools import search_free_request


def _make_extractor():
    credentials = os.environ.get("GIGACHAT_CREDENTIALS", "").strip()
    if not credentials:
        return None
    from langchain_gigachat import GigaChat

    model = GigaChat(
        credentials=credentials,
        model=os.environ.get("GIGACHAT_MODEL") or "GigaChat-2",
        ca_bundle_file=os.environ.get("GIGACHAT_CA_BUNDLE_FILE") or None,
        temperature=0.0,
        timeout=30,
    )
    return model.with_structured_output(TripRequestDelta)


async def _extract(text: str, req: dict) -> None:
    extractor = cl.user_session.get("extractor")
    if extractor is None:
        return
    # Историю не передаём: модель извлекает только из текущей реплики, слияние — в apply_delta.
    # Если направление ещё не выбрано, подсказываем, какое поле сейчас в фокусе.
    focus = "" if req.get("destination") else " Если это название города — верни его код."
    delta = await extractor.ainvoke([
        ("system", EXTRACT_PROMPT + focus),
        ("human", text),
    ])
    apply_delta(req, delta)


def _next_question(req: dict) -> str | None:
    if not req.get("destination"):
        return ("Куда хотите поехать? Доступные направления: "
                + ", ".join(sorted(DESTINATIONS.values())) + ".")
    if not req.get("origin_city"):
        return "Из какого города вылет — Москва или Санкт-Петербург?"
    if "round_trip" not in req:
        return "Нужен билет туда-обратно или в одну сторону?"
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
    extra = list(req.get("amenities", {}))
    tail = f", удобства: {', '.join(extra)}" if extra else ""
    return (f"{DESTINATIONS.get(req['destination'], req['destination'])}, из "
            f"{ORIGINS.get(req['origin_city'], req['origin_city'])}, {rt}, {req['nights']} ноч., "
            f"{req['travelers_count']} чел., бюджет {req['budget_rub']} ₽, {bag}{tail}")


def _constraints(req: dict) -> Constraints:
    fields = dict(req.get("amenities", {}))
    if req.get("baggage_required"):
        fields["baggage_required"] = True
    return Constraints(**fields)


def _format(plan, req: dict) -> str:
    if plan is None:
        return ("К сожалению, под эти условия варианта нет. Можно поднять бюджет, "
                "сократить ночи или смягчить требования — скажите, что поменять.")
    lines = ["✅ **Вот что нашёл:**", "", plan.rationale_parts[0], f"- {plan.rationale_parts[1]}"]
    lines.append(f"- итого {plan.total_price_rub} ₽" if plan.tour_id else f"- {plan.rationale_parts[2]}")
    if plan.violations:
        lines.append(f"\n⚠️ с оговоркой: {', '.join(plan.violations)}")
    return "\n".join(lines)


@cl.on_chat_start
async def start():
    extractor = _make_extractor()
    if extractor is None:
        await cl.Message(content="⚠️ Не задан GIGACHAT_CREDENTIALS в .env — бот не сможет понимать запросы.").send()
        return
    cl.user_session.set("extractor", extractor)
    cl.user_session.set("req", {})
    await cl.Message(content=(
        "Здравствуйте! Помогу подобрать поездку — перелёт и отель.\n\n"
        "Просто расскажите своими словами, что хотите. Чего не укажете — переспрошу.\n\n"
        "Например: «Хочу в Сочи из Москвы, вдвоём на недельку, бюджет тысяч 120, с бассейном»."
    )).send()


@cl.on_message
async def on_message(message: cl.Message):
    req = cl.user_session.get("req")
    if req is None:
        await cl.Message(content="Бот не запущен — проверьте GIGACHAT_CREDENTIALS в .env.").send()
        return

    async with cl.Step(name="Понимаю запрос") as step:
        try:
            await _extract(message.content, req)
            cl.user_session.set("req", req)
            step.output = str(req)
        except Exception as exc:
            step.output = f"{type(exc).__name__}: {exc}"
            await cl.Message(content="Не разобрал фразу, попробуйте сказать иначе.").send()
            return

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
            plan = select_plan(search, merge_constraints(search, _constraints(req)))
            step.output = _summary(req)
        except ValueError as exc:
            await cl.Message(content=f"{exc}. Уточните направление или параметры.").send()
            return

    await cl.Message(content=f"_Заявка: {_summary(req)}_\n\n" + _format(plan, req)).send()
    await cl.Message(content="Можно изменить любой параметр — например «пусть будет 180 тысяч» или «давай Казань вместо Сочи».").send()
