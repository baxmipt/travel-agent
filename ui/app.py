"""Веб-интерфейс агента-планировщика на Chainlit.

Запуск (из корня репозитория, с заполненным .env):
    .venv-ui\\Scripts\\python -m dotenv -f .env run -- .venv-ui\\Scripts\\chainlit run ui/app.py

Открывается http://localhost:8000. Диалог ведётся свободно: пользователь называет
направление, даты и бюджет, агент дособирает недостающее уточняющими вопросами.
Направление распознаётся по справочнику городов и сопоставляется с группой-сценарием.
"""

from uuid import uuid4

import chainlit as cl

from travel_agent.agent.destinations import destination_code
from travel_agent.agent.runtime import MissingCredentials, open_agent, run_turn

# Сценарии-группы по направлению: код IATA -> (group_id, человекочитаемое описание).
# Группа несёт состав и бюджет из базы; направление пользователь называет словами.
DESTINATION_GROUPS = {
    "RGK": ("G-0007", "Горный Алтай"),
    "AER": ("G-0008", "Сочи"),
    "KZN": ("G-0009", "Казань"),
    "IST": ("G-0001", "Стамбул"),
    "DXB": ("G-0002", "Дубай"),
    "BKK": ("G-0003", "Бангкок"),
    "AYT": ("G-0004", "Анталья"),
    "BCN": ("G-0005", "Барселона"),
    "HKT": ("G-0006", "Пхукет"),
}

OUTCOME_LABEL = {
    "recommendation": "✅ Нашёл вариант",
    "clarification": "❓ Нужно уточнение",
    "escalation": "⚠️ Нужна ручная проверка",
    "info": "ℹ️ Справка",
    "rejection": "⛔ Так не получится",
}


def _format(answer: dict) -> str:
    lines = [f"**{OUTCOME_LABEL.get(answer['outcome_type'], answer['outcome_type'])}**"]
    if answer.get("flight_id"):
        lines.append(f"- Перелёт: `{answer['flight_id']}`")
    if answer.get("hotel_id"):
        lines.append(f"- Отель: `{answer['hotel_id']}`")
    if answer.get("tour_id"):
        lines.append(f"- Тур: `{answer['tour_id']}`")
    if answer.get("estimated_total_price"):
        lines.append(f"- Итого: **{answer['estimated_total_price']:,} ₽**".replace(",", " "))
    if answer.get("decision_rationale"):
        lines.append(f"\n{answer['decision_rationale']}")
    for question in answer.get("clarifying_questions") or []:
        lines.append(f"\n> {question}")
    if answer.get("escalation_reason"):
        lines.append(f"\n_{answer['escalation_reason']}_")
    refs = answer.get("rule_refs") or []
    if refs:
        shown = ", ".join(f"{r['source'].split('/')[-1]}:{r['section']}" for r in refs[:4])
        lines.append(f"\n📄 Правила: {shown}")
    return "\n".join(lines)


def _steps_text(answer: dict) -> str:
    rows = [f"{s['step']} — {s.get('duration_ms', 0)} мс" for s in answer.get("steps", [])]
    return "\n".join(rows) or "нет шагов"


def _match_group(text: str) -> tuple[str, str] | None:
    """Определить направление по тексту и вернуть (group_id, название) или None."""
    code = destination_code(text)
    if code and code in DESTINATION_GROUPS:
        return DESTINATION_GROUPS[code]
    return None


@cl.on_chat_start
async def start():
    try:
        manager = open_agent()
        graph, _tools = await manager.__aenter__()
    except MissingCredentials as exc:
        await cl.Message(content=f"⚠️ {exc}").send()
        return
    cl.user_session.set("manager", manager)
    cl.user_session.set("graph", graph)
    cl.user_session.set("thread_id", uuid4().hex)
    cl.user_session.set("group", None)

    directions = ", ".join(sorted({name for _, name in DESTINATION_GROUPS.values()}))
    await cl.Message(content=(
        "Здравствуйте! Помогу подобрать поездку для группы: перелёт, отель и при желании тур.\n\n"
        "Расскажите, **куда** хотите, на **какие даты** и какой **бюджет**. "
        "Если чего-то не укажете — переспрошу.\n\n"
        f"Сейчас в системе есть направления: {directions}.\n\n"
        "Например: «Хочу на Алтай в июле, бюджет 160 тысяч, нужен отель с сауной»."
    )).send()


@cl.on_message
async def on_message(message: cl.Message):
    graph = cl.user_session.get("graph")
    if graph is None:
        await cl.Message(content="Агент не запущен — проверьте GIGACHAT_CREDENTIALS в .env.").send()
        return

    text = message.content.strip()
    group = cl.user_session.get("group")

    # Если направление ещё не выбрано, пытаемся определить его по тексту запроса.
    matched = _match_group(text)
    if matched:
        group = matched[0]
        cl.user_session.set("group", group)
        cl.user_session.set("thread_id", uuid4().hex)
    elif group is None:
        directions = ", ".join(sorted({name for _, name in DESTINATION_GROUPS.values()}))
        await cl.Message(content=(
            "Пока не понял направление. Назовите город из списка: "
            f"{directions}.\n\nНапример: «Хочу в Казань на выходные»."
        )).send()
        return

    thread_id = cl.user_session.get("thread_id")
    name = next((n for _, n in DESTINATION_GROUPS.values() if _ == group), group)
    async with cl.Step(name=f"Подбираю: {name}") as step:
        try:
            state = await run_turn(graph, text, group, thread_id)
            answer = state["answer"]
            step.output = _steps_text(answer)
        except Exception as exc:
            step.output = f"{type(exc).__name__}: {exc}"
            await cl.Message(content="⚠️ Что-то пошло не так, попробуйте переформулировать.").send()
            return

    await cl.Message(content=_format(answer)).send()


@cl.on_chat_end
async def end():
    manager = cl.user_session.get("manager")
    if manager is not None:
        try:
            await manager.__aexit__(None, None, None)
        except Exception:
            pass
