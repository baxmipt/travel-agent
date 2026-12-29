"""Подбор поездки и ответы по документам. Запуск из корня проекта через ui/chat.cmd."""

import asyncio
import logging
import os
import secrets
from contextlib import nullcontext
from types import SimpleNamespace

import chainlit as cl

from travel_agent.agent.rules import merge_constraints
from travel_agent.agent.options import build_options, upgrade_hints
from travel_agent.agent.schemas import Constraints
from travel_agent.agent.web_retry import retry_throttled
from travel_agent.db.tools import search_free_request
from travel_agent.rag.corpus import is_catalog_answer
from ui.choices import Selection
from ui.conversation import Conversation
from ui.dialog import Intent, TripUpdate, format_answer
from ui.routes import Routes
from ui.suggestions import suggestion
from ui.rag_client import RagClient

logger = logging.getLogger(__name__)
rag = RagClient()


@cl.on_app_shutdown
async def stop_rag():
    await rag.close()


def _make_model():
    credentials = os.environ.get("GIGACHAT_CREDENTIALS", "").strip()
    if not credentials:
        return None
    from langchain_gigachat import GigaChat

    return GigaChat(
        credentials=credentials,
        model=os.environ.get("GIGACHAT_MODEL") or "GigaChat-2",
        ca_bundle_file=os.environ.get("GIGACHAT_CA_BUNDLE_FILE") or None,
        temperature=0.0,
        timeout=30,
    )


def _constraints(req: dict) -> Constraints:
    fields = dict(req.get("amenities", {}))
    if req.get("baggage_required"):
        fields["baggage_required"] = True
    return Constraints(**fields)


def _step(name):
    if cl.user_session.get("debug", False):
        return cl.Step(name=name)
    return nullcontext(SimpleNamespace())


def _source_actions(sections):
    # Ключи живут в пределах чата. Повторный ответ не инвалидирует старые ссылки.
    sources = cl.user_session.get("sources")
    actions = []
    for label, body in sections:
        key = next((k for k, item in sources.items() if item == (label, body)), None)
        if key is None:
            key = secrets.token_hex(12)
            sources[key] = (label, body)
        actions.append(cl.Action(name="open_source", label=label, icon="book-open", payload={"key": key}))
    return actions


@cl.action_callback("open_source")
async def open_source(action: cl.Action):
    async with cl.user_session.get("lock"):
        key = action.payload.get("key")
        item = cl.user_session.get("sources").get(key) if isinstance(key, str) else None
        if not item:
            await cl.Message(content="Этот источник недоступен. Задайте вопрос повторно.").send()
            return
        label, body = item
        await cl.ElementSidebar.set_title(label)
        await cl.ElementSidebar.set_elements([cl.Text(name=label, content=body, display="inline")], key=key)


def _actions(state):
    token = secrets.token_hex(8)
    cl.user_session.set("action_token", token)
    return [cl.Action(name="dialog_action", label=label, payload={"command": command, "token": token})
            for label, command in state.buttons()]


@cl.action_callback("dialog_action")
async def on_action(action: cl.Action):
    async with cl.user_session.get("lock"):
        state = cl.user_session.get("dialog")
        command = action.payload.get("command")
        if (action.payload.get("token") != cl.user_session.get("action_token")
                or command not in {code for _, code in state.buttons()}):
            await cl.Message(content="Заявка обновилась. Используйте кнопки под последним ответом.",
                             actions=_actions(state)).send()
            return
        await _handle(command)


@cl.on_chat_start
async def start():
    model = _make_model()
    if model is None:
        await cl.Message(content="⚠️ Не задан GIGACHAT_CREDENTIALS в .env — бот не сможет понимать запросы.").send()
        return
    cl.user_session.set("client", model)
    cl.user_session.set("model", retry_throttled(model))
    cl.user_session.set("extractor", retry_throttled(model.with_structured_output(Intent)))
    cl.user_session.set("trip_extractor", retry_throttled(model.with_structured_output(TripUpdate)))
    state = Conversation(Routes.load())
    cl.user_session.set("dialog", state)
    cl.user_session.set("lock", asyncio.Lock())
    cl.user_session.set("spent_tokens", 0)
    cl.user_session.set("sources", {})
    cl.user_session.set("debug", False)
    await cl.Message(content=(
        "Здравствуйте! Подберу перелёт, отель или тур и отвечу на вопросы по правилам поездок.\n\n"
        "**Для подбора** расскажите, куда хотите поехать. Номер группы здесь не нужен. "
        "Например, «В Сочи из Москвы на 7 ночей вдвоём, бюджет 120 тысяч».\n\n"
        "**Спросить о правилах** можно в любой момент. Например, «Как учитывается багаж?» "
        "Нажмите на название раздела под ответом, если захотите свериться с источником. Для поиска только по документам "
        "начните вопрос с `/rules`. Команда `/rules` без вопроса покажет список полных документов.\n\n"
        "`/continue` — вернуться к подбору, `/options` — показать варианты, "
        "`/status` — моя заявка, `/help` — все команды. Память действует в этом чате."
    ), actions=_actions(state)).send()


@cl.on_chat_end
async def stop():
    model = cl.user_session.get("client")
    if model is not None:
        await model._client.aclose()


async def _answer_rules(reply, state):
    question = reply.question
    sections = []
    async with _step("Проверяю документы") as step:
        try:
            result = await rag.ask(question, cl.user_session.get("spent_tokens", 0))
            cl.user_session.set("spent_tokens", result["spent_tokens"])
            steps = result["steps"]
            names = {s["step"] for s in steps}
            if "session_limit" in names:
                text = "Лимит справки исчерпан. Начните новый чат."
            elif "guard" in names or "rule_search_failed" in names:
                raise RuntimeError("Knowledge node unavailable")
            else:
                answer = result["answer"]
                text, sections = format_answer(answer)
                mode = next((s["mode"] for s in steps if "mode" in s), "справочник")
                status = next((s["status"] for s in steps if s["step"] == "grounding"), "—")
                step.language = "text"
                step.output = f"Поиск — {mode}. Проверка ответа — {status}.\nВопрос для поиска — {question}"
                # Список документов не задаёт тему для «А если…» в следующей реплике.
                if is_catalog_answer(answer):
                    state.topic = ""
                elif status == "verified" and reply.route == "info" and sections:
                    state.offer = suggestion(question, answer, state.req)
        except Exception as exc:
            logger.warning("RAG unavailable (%s)", type(exc).__name__)
            step.output = "Не удалось проверить документы."
            text = "Справка временно недоступна. Можно продолжить подбор поездки."
            sections = []
    actions = _source_actions(sections)
    if not reply.search:
        hint = state.offer[0] if state.offer else reply.text
        if hint:
            text += "\n\n" + hint
        actions.extend(_actions(state))
    await cl.Message(content=text, actions=actions).send()
    return text


@cl.on_message
async def on_message(message: cl.Message):
    lock = cl.user_session.get("lock")
    if lock is None:
        await cl.Message(content="Бот не запущен — проверьте GIGACHAT_CREDENTIALS в .env.").send()
        return
    if not message.content.strip():
        await cl.Message(content="Напишите вопрос или пожелания к поездке.").send()
        return
    async with lock:
        await _handle(message.content)


async def _handle(text: str):
    await cl.ElementSidebar.set_elements([])
    state = cl.user_session.get("dialog")
    command = text.strip().lower()
    if command in {"/debug", "/debug on", "/debug off"}:
        state.offer = None
        enabled = not cl.user_session.get("debug") if command == "/debug" else command == "/debug on"
        cl.user_session.set("debug", enabled)
        status = "включён" if enabled else "выключен"
        await cl.Message(content=f"Показ этапов работы {status}.", actions=_actions(state)).send()
        return
    async with _step("Понимаю запрос") as step:
        reply = await state.handle(
            text, cl.user_session.get("extractor"), cl.user_session.get("trip_extractor"),
            cl.user_session.get("model"),
        )
        step.output = {
            "help": "Команды чата", "options": "Сохранённые варианты", "resume": "Продолжение подбора",
            "info": "Справка по документам", "mixed": "Подбор и справка",
            "memory": "Память чата", "undo": "Отмена изменения", "review": "Нужна ручная проверка",
            "booking": "Возможности подбора", "correction": "Изменение заявки",
            "smalltalk": "Разговор", "clarification": "Уточнение параметров",
        }.get(reply.route, "Подбор поездки")
    messages = []
    if reply.question:
        messages.append(await _answer_rules(reply, state))
    if reply.search:
        req = state.req
        async with _step("Подбираю варианты") as step:
            try:
                search = search_free_request(
                    destination=req["destination"], origin_city=req["origin_city"],
                    nights=req["nights"], travelers_count=req["travelers_count"],
                    budget_rub=req["budget_rub"],
                )
                merged = merge_constraints(search, _constraints(req))
                options = build_options(search, merged)
                hints = upgrade_hints(search, merged, options)
                step.output = state.summary()
                state.selection = Selection.create(options, hints, req["budget_rub"], state.summary())
                body = state.selection.body
            except ValueError as exc:
                state.selection = None
                body = f"{exc}. Уточните направление или параметры."
        await cl.Message(content=body, actions=_actions(state)).send()
        messages.append(body)
    elif reply.text and not reply.question:
        await cl.Message(content=reply.text, actions=_actions(state)).send()
        messages.append(reply.text)
    state.remember_answer(" ".join(messages))
