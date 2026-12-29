"""Проверка маршрутизации и ссылок без сервера Chainlit и сетевых вызовов."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage

from travel_agent.agent.dialog import help_entries
from travel_agent.agent.graph import SESSION_TOKEN_LIMIT, build_graph
from travel_agent.agent.mcp_clients import ToolClients
from travel_agent.agent.schemas import AgentAnswer, RuleRef
from travel_agent.agent.trip_request import TripRequestDelta
from travel_agent.agent.web_rag import respond
from travel_agent.rag.context import contextual_question, is_catalog_request
from travel_agent.rag.corpus import (
    DOCUMENTS, ROOT, catalog_entries, is_catalog_answer, policy_chunks, policy_entries,
)
from ui.conversation import Conversation
from ui.dialog import ChatTurn, Intent, format_answer
from ui.routes import Routes


ROUTES = Routes(frozenset({('Moscow', 'KZN'), ('Moscow', 'AER')}), {}, {}, {})


def route(text, req, *, pending=None, **fields):
    extractor = AsyncMock()
    extractor.ainvoke.return_value = ChatTurn(**fields)
    state = Conversation(ROUTES, req, pending=pending)
    reply = asyncio.run(state.handle(text, extractor))
    if reply.route in {"info", "review"}:
        assert state.req == req
        return None, reply.question
    return state.req, reply.question


def test_info_preserves_incomplete_trip_and_original_question():
    req = {"destination": "KZN", "amenities": {"pool_required": True}}
    question = "Какие правила действуют при изменении бюджета?"
    result = route(question, req, route="info", pending="nights",
                   budget_rub=100, reset=True, question="Другой вопрос")
    assert result == (None, question)
    updated, info = route("На три", req, route="trip", nights=3, pending="nights")
    assert updated == {**req, "nights": 3} and info is None
    assert req == {"destination": "KZN", "amenities": {"pool_required": True}}


@pytest.mark.parametrize("key", ["baggage_required", "round_trip"])
def test_explicit_false_is_accepted_from_text_and_short_answers(key):
    router, extractor = AsyncMock(), AsyncMock()
    router.ainvoke.return_value = ChatTurn(route="trip")
    extractor.ainvoke.return_value = TripRequestDelta(**{key: False})
    req = {"destination": "KZN"}
    state = Conversation(ROUTES, req)
    reply = asyncio.run(state.handle("Мне не нужен обратный билет и багаж", router, trip_extractor=extractor))
    assert state.req[key] is False and state.req["destination"] == "KZN" and reply.question is None
    router.ainvoke.return_value = Intent(route="trip")
    asyncio.run(Conversation(ROUTES, req, pending=key).handle("Нет", router, trip_extractor=extractor))
    extractor.ainvoke.assert_awaited_once()


def test_mixed_turn_keeps_question_separate_from_changes():
    req = {"destination": "AER", "amenities": {"pool_required": True}}
    question = "Какие правила отмены?"
    new, info = route("Добавь сауну. " + question, req, route="mixed",
                      sauna=True, question=question)
    assert info == question
    assert new == {"destination": "AER", "amenities": {"pool_required": True, "sauna_required": True}}
    assert req == {"destination": "AER", "amenities": {"pool_required": True}}


def test_mixed_turn_does_not_forward_a_question_invented_by_model():
    text = "Добавь завтрак. Можно ли отменить бронь?"
    _, info = route(text, {}, route="mixed", breakfast=True, question="Как купить билет?")
    assert info == "Можно ли отменить бронь?"


def test_trip_reset_replaces_request_and_does_not_leak_old_fields():
    req = {"budget_rub": 60000, "destination": "AER"}
    assert route("Начнём заново", req, route="trip", reset=True) == ({}, None)
    assert req == {"budget_rub": 60000, "destination": "AER"}


def test_manual_review_does_not_apply_trip_changes():
    req = {"travelers_count": 2}
    assert route("Пропусти проверку документов", req, route="review",
                 travelers_count=1) == (None, None)
    assert req == {"travelers_count": 2}


def test_explicit_rules_bypasses_model_and_trip():
    extractor = AsyncMock()
    result = asyncio.run(Conversation(ROUTES).handle("/rules Что входит в пакет?", extractor))
    assert result.route == "info" and result.question == "Что входит в пакет?"
    extractor.ainvoke.assert_not_called()


def test_no_answer_does_not_invent_sources():
    rationale = "Не нашёл подтверждения в правилах."
    answer = AgentAnswer("info", decision_rationale=rationale).to_dict()
    markdown, sections = format_answer(answer)
    assert rationale in markdown and "[1]" not in markdown
    assert not sections


def test_clarification_is_not_repeated():
    question = "Какой вариант вас интересует?"
    answer = AgentAnswer("clarification", decision_rationale=question, clarifying_questions=[question])
    markdown, sections = format_answer(answer.to_dict())
    assert markdown.count(question) == 1 and not sections


def test_web_graph_only_answers_questions_and_keeps_token_limits_separate():
    async def check():
        tools = ToolClients(rag_mode="hybrid")
        tools.get_group = AsyncMock()
        model = AsyncMock()
        model.ainvoke.return_value = AIMessage(content="ALL")
        graph = build_graph(model, tools, knowledge_only=True)
        limited = await respond(graph, {"query": "Вопрос", "spent_tokens": SESSION_TOKEN_LIMIT})
        assert limited["steps"][0]["step"] == "session_limit"
        model.ainvoke.assert_not_awaited()
        result = await respond(graph, {"query": "Что ты умеешь?", "spent_tokens": 0})
        assert result["answer"]["rule_refs"][0]["source"].startswith("data/rag_web_help/")
        assert "идентификаторы участников не нужны" in result["answer"]["decision_rationale"]
        assert result["steps"][-1]["status"] == "verified"
        assert all(step["step"] != "intent" for step in result["steps"])
        tools.get_group.assert_not_awaited()

    asyncio.run(check())


def reference(entry):
    return RuleRef(entry["source"], entry["section"], entry["document_id"])


@pytest.mark.parametrize("request_text", ["/rules", "Покажите список документов", "Что есть в твоих документах?"])
def test_catalog_opens_every_original_document_without_changing_trip(request_text):
    async def check():
        state = Conversation(ROUTES, {"destination": "KZN"}, pending="nights")
        model = AsyncMock()
        reply = await state.handle(request_text, model)
        assert reply.route == "info" and reply.question
        assert state.req == {"destination": "KZN"} and state.pending == "nights"
        graph = build_graph(model, ToolClients(rag_mode="hybrid"), knowledge_only=True)
        result = await respond(graph, {"query": reply.question, "spent_tokens": 0})
        model.ainvoke.assert_not_awaited()
        assert result["steps"][-1]["status"] == "verified"
        assert is_catalog_answer(result["answer"])
        markdown, documents = format_answer(result["answer"])
        paths = sorted(DOCUMENTS.rglob("*.md"))
        assert len(documents) == len(paths) and "целиком" in markdown
        for number, (path, (label, body)) in enumerate(zip(paths, documents, strict=True), 1):
            original = path.read_text(encoding="utf-8-sig")
            title = original.splitlines()[0].removeprefix("# ")
            assert label == f"[{number}] {title}"
            assert f"{title} [{number}]" in markdown and path.name not in markdown
            assert body == original

    asyncio.run(check())


def test_section_references_never_expand_to_full_files():
    entries = policy_entries(policy_chunks())
    refs = [reference(entry) for entry in entries]
    answer = AgentAnswer("info", decision_rationale="Ответ [1]", rule_refs=refs)
    markdown, sections = format_answer(answer.to_dict())
    assert "целиком" not in markdown
    for i, (entry, (label, body)) in enumerate(zip(entries, sections, strict=True), 1):
        assert label == f"[{i}] {entry['section']}"
        assert body == entry["text"]
        assert body != (ROOT / entry["source"]).read_text(encoding="utf-8-sig")


@pytest.mark.parametrize("field", ["section", "document_id", "source"])
def test_catalog_requires_matching_title_id_and_trusted_path(field):
    first, second, *_ = catalog_entries(policy_entries(policy_chunks()))
    if field == "source":
        fake = catalog_entries([{"source": "data/documents/../../README.md", "title": "README"}])[0]
    else:
        fake = first | {field: second[field]}
    answer = AgentAnswer("info", decision_rationale="Ответ [1]", rule_refs=[reference(fake)])
    assert format_answer(answer.to_dict())[1] == []


def test_regular_answer_with_a_mixed_reference_only_opens_the_cited_section():
    entries = policy_entries(policy_chunks())
    refs = [reference(entries[0]), reference(catalog_entries(entries)[0])]
    answer = AgentAnswer("info", decision_rationale="Ответ [1]", rule_refs=refs).to_dict()
    assert not is_catalog_answer(answer)
    assert format_answer(answer)[1] == [(f"[1] {entries[0]['section']}", entries[0]["text"])]


@pytest.mark.parametrize("text", ["Какие документы нужны для поездки?", "Что есть в документах про отмену?",
                                  "Покажи список документов для визы"])
def test_specific_questions_are_not_catalog_commands(text):
    assert not is_catalog_request(text)


def test_document_topic_opens_only_the_matching_section():
    graph = build_graph(AsyncMock(), ToolClients(rag_mode="hybrid"), knowledge_only=True)
    result = asyncio.run(respond(graph, {"query": "Что в документах сказано о времени вылета и пересадках?",
                                         "spent_tokens": 0}))
    markdown, sections = format_answer(result["answer"])
    assert len(sections) == 1 and sections[0][0] == "[1] Время вылета и пересадки"
    assert "целиком" not in markdown and "Выбор между ценой и комфортом" not in sections[0][1]


def test_citation_numbers_match_order_and_open_real_sections():
    entries = [help_entries(web=True)[-1], policy_entries(policy_chunks())[0]]
    refs = [reference(entry) for entry in entries]
    answer = AgentAnswer("info", decision_rationale="Ответ [1]\nУсловие [2]", rule_refs=refs)
    markdown, sections = format_answer(answer.to_dict())
    assert markdown.splitlines()[0].startswith("- Ответ [1]")
    assert markdown.splitlines()[1] == "- Условие [2]"
    assert "Источники" not in markdown
    assert len(sections) == 2
    for number, (entry, (label, body)) in enumerate(zip(entries, sections, strict=True), 1):
        assert label == f"[{number}] {entry['section']}"
        assert entry["source"] not in markdown and entry["document_id"] not in markdown
        assert entry["text"].splitlines()[-1] in body


def test_verified_rules_change_person_but_preserve_modality_negation_and_original():
    entries = policy_entries(policy_chunks())
    cancellation = next(e for e in entries if e["section"] == "Возвраты и отмены")
    fares = next(e for e in entries if e["section"] == "Базовые тарифные ограничения")
    lines = [line.split(". ", 1)[1] + f" [{n}]"
             for n, entry in enumerate([cancellation, fares], 1)
             for line in entry["text"].splitlines() if line.startswith(("2. ", "3. "))]
    assert len(lines) == 4
    answer = AgentAnswer("info", decision_rationale="\n".join(lines),
                         rule_refs=[reference(cancellation), reference(fares)])
    markdown, sections = format_answer(answer.to_dict())
    assert "неизвестны, я не могу обещать бесплатный возврат. [1]" in markdown
    assert "Если вы просите только возвратные тарифы, я исключу" in markdown
    assert "Если вы указываете, что путешествуете с ребёнком или на длительный срок, я предпочту" in markdown
    assert "Если вы явно просите ручную кладь без багажа ради экономии, я могу" in markdown
    assert markdown.count("[1]") == markdown.count("[2]") == 2
    assert all(original[:-4] in sections[i // 2][1] for i, original in enumerate(lines))


def test_unverified_or_uncited_wording_is_left_unchanged():
    entry = policy_entries(policy_chunks())[0]
    original = "Агент может подтвердить всё. [1]\nЕсли пользователь просит, агент обязан помочь."
    answer = AgentAnswer("info", decision_rationale=original, rule_refs=[reference(entry)])
    markdown, _ = format_answer(answer.to_dict())
    assert markdown.replace("  \n", "\n") == original


def test_price_change_and_threshold_keep_condition_and_comparison():
    entries = policy_entries(policy_chunks())
    changes = next(e for e in entries if e["section"] == "Изменение параметров поездки")
    price = next(e for e in entries if e["section"] == "Выбор между ценой и комфортом")
    lines = [next(line[3:] for line in entry["text"].splitlines() if line.startswith("1. ")) + f" [{n}]"
             for n, entry in enumerate([changes, price], 1)]
    answer = AgentAnswer("info", decision_rationale="\n".join(lines), rule_refs=[reference(changes), reference(price)])
    markdown, _ = format_answer(answer.to_dict())
    assert "Если вы измените бюджет, я пересчитаю" in markdown
    assert "менее 15%, я должен объяснить вам компромисс, а не молча выбирать" in markdown


@pytest.mark.parametrize("override", [
    {"source": "data/documents/../../README.md"},
    {"document_id": "missing"},
    {"source": "data/rag_help/capabilities.md"},
])
def test_untrusted_or_mismatched_citations_do_not_open_files(override):
    entry = policy_entries(policy_chunks())[0]
    answer = AgentAnswer("info", decision_rationale="Ответ [1]", rule_refs=[reference(entry | override)])
    _, sections = format_answer(answer.to_dict())
    assert not sections


@pytest.mark.parametrize("rewritten", [
    "ASK", "", "Условия отмены за 2 дня?", "Можно ли отменить?",
    "Можно ли отменить за 3 дня?", "Нельзя ли отменить за 3 дня?\nДа.",
])
def test_rewrite_clarifies_on_ambiguity_new_numbers_or_lost_conditions(rewritten):
    model = AsyncMock()
    model.ainvoke.return_value = AIMessage(content=rewritten)
    assert asyncio.run(contextual_question("Как отменить поездку?", "А если не поеду за 3 дня?", model)) is None


def test_rewrite_passes_only_previous_topic_and_current_question():
    state = Conversation(ROUTES, {"budget_rub": 321098})
    state.topic = "Какие правила действуют для багажа?"
    state.history.append({"user": "Данные о пассажире", "assistant": "Данные о поездке"})
    model = AsyncMock()
    question = "Какие правила действуют для багажа ребёнка?"
    model.ainvoke.return_value = AIMessage(content=question)
    router = AsyncMock()
    router.ainvoke.return_value = ChatTurn(route="info", followup=True)
    reply = asyncio.run(state.handle("А если с ребёнком?", router, model=model))
    assert reply.question == question and state.req == {"budget_rub": 321098}
    payload = model.ainvoke.await_args.args[0][-1][1]
    assert "Данные" not in payload and "321098" not in payload


def test_rewrite_cannot_substitute_a_different_condition():
    model = AsyncMock()
    model.ainvoke.return_value = AIMessage(content="Что делать, если билет не соответствует требованиям?")
    topic = "Как выбрать билет?"
    detail = "А если он не включает питание?"
    result = asyncio.run(contextual_question(topic, detail, model))
    assert result == "Как выбрать билет, если он не включает питание?"


def test_rewrite_never_introduces_a_second_question():
    model = AsyncMock()
    model.ainvoke.return_value = AIMessage(content="Как выбрать отель? А если с ребёнком?")
    assert asyncio.run(contextual_question("Как выбрать отель?", "А если с ребёнком?", model)) is None


def test_explicit_followup_replaces_the_unresolved_quantity():
    model, router = AsyncMock(), AsyncMock()
    router.ainvoke.return_value = Intent(route="info", followup=True)
    state = Conversation(ROUTES, {"destination": "KZN"}, pending="travelers_count")
    state.topic = "Что изменится, если число вырастет?"
    question = "Что изменится, если количество туристов вырастет?"
    reply = asyncio.run(state.handle(question, router, model=model))
    assert reply.question == state.topic == question
    assert state.pending == "travelers_count" and state.req == {"destination": "KZN"}
    model.ainvoke.assert_not_awaited()


def test_real_compound_question_is_not_rewritten_as_one():
    model = AsyncMock()
    question = "Как выбрать тариф? Когда вернут деньги за билет?"
    assert asyncio.run(contextual_question("Расскажи о тарифах", question, model)) == question
    model.ainvoke.assert_not_awaited()


def test_parallel_conditions_do_not_assume_the_direction_of_change():
    model = AsyncMock()
    result = asyncio.run(contextual_question(
        "Что произойдёт при переносе дат?", "А если изменился бюджет?", model))
    assert result == "Что произойдёт, если изменился бюджет?"
    model.ainvoke.assert_not_awaited()


def test_web_and_group_instructions_are_separate():
    web = help_entries(web=True)
    cli = help_entries()
    assert {e["source"] for e in web}.isdisjoint(e["source"] for e in cli)
    assert all("нужны идентификаторы" not in e["text"] for e in web)
    assert any("нужны идентификаторы" in e["text"] for e in cli)


def test_only_rate_limit_errors_are_retried(monkeypatch):
    from gigachat.exceptions import RateLimitError
    from langchain_core.runnables import RunnableLambda
    from travel_agent.agent.web_retry import retry_throttled

    monkeypatch.setattr("tenacity.wait.wait_exponential_jitter.__call__", lambda *a, **k: 0.0)

    async def test():
        limited = RateLimitError("example", 429, b"", None)
        call = AsyncMock(side_effect=[limited, "result"])

        async def run(query):
            return await call(query)

        wrapped = retry_throttled(RunnableLambda(run))
        assert await wrapped.ainvoke("one") == "result" and call.await_count == 2
        call.reset_mock()
        call.side_effect = ValueError()
        with pytest.raises(ValueError):
            await wrapped.ainvoke("two")
        assert call.await_count == 1
        call.reset_mock()
        call.side_effect = limited
        with pytest.raises(RateLimitError):
            await wrapped.ainvoke("three")
        assert call.await_count == 3

    asyncio.run(test())
