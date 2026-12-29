"""Independent retrieval, citation numbering, partial answers and graph integration."""

import json
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage

from travel_agent.agent.compound import _covered_by_sibling, answer_question, combine, focused_context, parts
from travel_agent.agent.graph import build_graph
from travel_agent.agent.grounding import NO_ANSWER
from travel_agent.agent.prompts import ParsedIntent
from travel_agent.agent.schemas import AgentAnswer, RuleRef


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.parametrize("text", [
    "Нужны отель и билет, можно рассмотреть тур?",
    "Какой тариф учитывает багаж и выбор места?",
    "Если самолёт прибывает ночью, дадут ли такси?",
    "Сколько стоит отель с завтраком и трансфером?",
    "Пересадка длится 4,5 часа. Это много?",
])
def test_one_request_not_a_list(text):
    assert [p.question for p in parts(text)] == [text]


def test_question_boundaries_and_shared_subject():
    assert len(parts("Можно ли отменить билет и когда менять бронь?")) == 2
    assert len(parts("Какая стыковка длинная? Когда вылет ранний? Можно ли отменить отель?")) == 3
    assert len(parts("Как? Где? Почему? Когда?")) == 1
    assert "пересад" in parts("Какая стыковка длинная и известна ли её длительность?")[1].question
    assert len(parts("Всегда ли пакет выгоднее самостоятельной покупки?")) == 2
    assert len(parts("Можно ли вернуть билет и за сколько часов до рейса?")) == 2
    assert len(parts("Когда оформить бронь и через сколько дней можно передумать?")) == 2


def test_arrival_does_not_match_an_early_departure_or_a_percentage():
    subject = parts("Как учитывать прибытие в 03:15? Когда отмена бесплатна?")[0]
    rules = [
        "Доплата за место 15%.",
        "Ранним вылетом считается вылет до 07:00.",
        "Ночным прилётом считается прибытие в интервале 23:00–06:00.",
    ]
    text, shown = focused_context(subject, [{"source": "a", "text": "\n".join(rules)}], [])
    assert shown[0]["rules"]["A"] == rules[2]
    assert rules[1] not in text


def test_remap_per_part_sources_and_deduplicate():
    first = RuleRef("a.md", "Сроки", "a")
    second = RuleRef("b.md", "Условия", "b")
    left = AgentAnswer("info", decision_rationale="Ответ А. [2]", rule_refs=[second, first])
    right = AgentAnswer("info", decision_rationale="Ответ Б. [1]\nОтвет А. [2]", rule_refs=[second, first])
    answer, status = combine([(left, "verified"), (right, "verified")])
    assert status == "verified"
    assert answer.rule_refs == [first, second]
    assert answer.decision_rationale == "Ответ А. [1]\nОтвет Б. [2]"


def test_repeated_fragment_requires_a_displayed_rule_and_relevant_attribute():
    rule = "Бронь предварительная. Подтверждение требуется до оплаты."
    entry = {"source": "a", "section": "Заказ", "rules": {"A": rule}}
    shown = AgentAnswer("info", decision_rationale=rule + " [1]", rule_refs=[RuleRef("a", "Заказ")])
    repeated = "[B] Подтверждение требуется до оплаты. [/B]"
    assert _covered_by_sibling("Когда подтвердить бронь?", repeated, [entry], [shown])
    assert not _covered_by_sibling("Сколько стоит бронь?", repeated, [entry], [shown])
    assert not _covered_by_sibling("Можно подтвердить бронь?", "NO_ANSWER", [entry], [shown])
    assert not _covered_by_sibling("Когда подтвердить бронь?", repeated, [dict(entry, source="b")], [shown])


@pytest.mark.anyio
async def test_missing_part_keeps_supported_answer_only():
    async def lookup(query):
        return [{"source": "a.md", "section": "Порядок", "document_id": "a",
                 "text": "Пересадка длится более четырёх часов."}]

    model = AsyncMock(side_effect=["[A] Пересадка длится более четырёх часов.", "[Z] Такси за 500 рублей."])
    answer, status = await answer_question("Какая пересадка длинная и сколько стоит такси?", lookup, model)
    assert model.await_count == 2 and status == "partial"
    assert "Пересадка" in answer.decision_rationale and "второй части" in answer.decision_rationale
    assert "500" not in answer.decision_rationale and len(answer.rule_refs) == 1


@pytest.mark.anyio
async def test_no_context_never_generates():
    model = AsyncMock()
    answer, status = await answer_question("Когда вылет? Какая цена?", AsyncMock(return_value=[]), model)
    model.assert_not_awaited()
    assert status == "no_answer" and answer.decision_rationale == NO_ANSWER
    assert not answer.rule_refs


@pytest.mark.anyio
async def test_graph_uses_retrieval_per_part_and_charges_every_call():
    tools, model, parser = AsyncMock(), AsyncMock(), AsyncMock()
    tools.rag_mode = "hybrid"
    parser.ainvoke.return_value = {"parsed": ParsedIntent(intent_type="info"), "raw": AIMessage(content="")}
    docs = [
        {"source": "a", "section": "А", "document_id": "a", "text": "Отмена бесплатна при подтверждении."},
        {"source": "b", "section": "Б", "document_id": "b", "text": "Багаж может входить в тариф."},
    ]
    tools.qdrant_find.side_effect = [[], [docs[0]], [docs[1]]]

    async def generate(messages):
        request = json.loads(messages[-1][1])
        text = next(line for line in request["выдержки"].splitlines() if line.startswith("- [A]"))
        return AIMessage(content=text[2:], usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15})

    model.ainvoke.side_effect = generate
    graph = build_graph(model, tools, intent_model=parser)
    state = await graph.ainvoke({"turn": {"query": "Когда отмена бесплатна? Входит ли багаж в тариф?"}},
                                {"configurable": {"thread_id": "compound"}})
    assert state["spent_tokens"] == 30
    assert tools.qdrant_find.await_count == 3
    assert [r["document_id"] for r in state["answer"]["rule_refs"]] == ["a", "b"]
    assert state["answer"]["decision_rationale"].endswith("тариф. [2]")
    tools.get_group.assert_not_awaited()
    tools.search_options.assert_not_awaited()


@pytest.mark.anyio
async def test_live_archive_and_control_answers():
    from travel_agent.bench.rag_compound import RESULT, read
    from travel_agent.bench.rag_compound_summary import SUMMARY, summarize

    metrics = await summarize()
    assert metrics == read(SUMMARY) and metrics["review_matches"]
    groups = metrics["groups"]
    for mode in groups["retrieval"].values():
        assert mode["compound"]["review_pass"] == mode["compound"]["n"] == 3
    for split in ("multi_source", "mixed", "check_mixed"):
        counts = groups[split]["hybrid"]["compound"]
        assert counts["review_pass"] == counts["n"]
    negatives = groups["without_answer"]["hybrid"]["compound"]
    assert negatives["abstained"] == negatives["n"]
    answers = {r["case"]: r["answer"] for r in read(RESULT)["rows"]
               if r["mode"] == "hybrid" and r["variant"] == "compound"}
    assert all(word in answers["R-02"] for word in ("23:00", "06:00", "детьми", "дневная"))
    assert all(word in answers["R-03"] for word in ("не более 10%", "трансфер", "ограничение"))
    assert all(word in answers["H-40"] for word in ("не более 10%", "более чем на 25%"))
    assert "точные часы" in answers["T-23"].lower() and "не более 2 часов" in answers["T-23"]
    assert "Прилёт в 03:15 ночной" in answers["V-02"] and "вылет" not in answers["V-02"]
    assert "Бронирование" in answers["V-12"] and "второй части" in answers["V-12"]
