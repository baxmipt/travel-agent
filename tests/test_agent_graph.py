import json

import pytest
from langchain_core.messages import AIMessage

from travel_agent.agent.graph import SESSION_TOKEN_LIMIT, build_graph
from travel_agent.db.build import build
from travel_agent.db.tools import get_group, search_options


class Model:
    def __init__(self, *outputs):
        self.outputs = iter(outputs)

    async def ainvoke(self, _messages):
        output = next(self.outputs)
        return AIMessage(content=json.dumps(output, ensure_ascii=False) if isinstance(output, dict) else output)


class Tools:
    def __init__(self, db_path):
        self.db_path = db_path
        self.search_calls = []
        self.rule_queries = []

    async def get_group(self, group_id):
        return get_group(group_id, self.db_path)

    async def search_options(self, group_id, changes):
        self.search_calls.append((group_id, changes))
        return search_options(group_id, changes, self.db_path)

    async def qdrant_find(self, query):
        self.rule_queries.append(query)
        return [{
            "rank": 1,
            "source": "data/documents/02_baggage_and_fares.md",
            "section": "Время вылета и пересадки",
            "document_id": "fares",
            "text": "Ночной прилёт считается с 23:00 до 06:00.",
        }]


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_plan_and_replan_use_thread_specific_changes(tmp_path):
    path = tmp_path / "travelers.sqlite"
    build(path)
    tools = Tools(path)
    graph = build_graph(Model(
        {"intent_type": "plan", "changes": {"nights": 5}, "constraints": {"no_night_arrival": True}},
        {"intent_type": "replan", "changes": {"budget_delta_rub": -20000}},
        {"intent_type": "plan", "changes": {"budget_rub": 160000}},
        {"intent_type": "replan", "changes": {"budget_delta_rub": -20000}},
        {"intent_type": "replan", "changes": {"budget_delta_rub": -1000}},
        {"intent_type": "plan"},
    ), tools)
    istanbul = {"configurable": {"thread_id": "istanbul"}}
    antalya = {"configurable": {"thread_id": "antalya"}}

    first = await graph.ainvoke({"turn": {"query": "Подбери Стамбул", "group_id": "G-0001"}}, istanbul)
    assert (first["answer"]["flight_id"], first["answer"]["hotel_id"]) == ("FL-102", "HT-045")

    default = await graph.ainvoke({"turn": {"query": "Бюджет ниже на 20000", "group_id": "G-0004"}}, antalya)
    assert tools.search_calls[-1] == ("G-0004", {"budget_rub": 120000})
    assert default["answer"]["outcome_type"] == "clarification"

    await graph.ainvoke({"turn": {"query": "Подбери Анталью до 160000", "group_id": "G-0004"}}, antalya)
    second = await graph.ainvoke({"turn": {"query": "Бюджет ниже на 20000"}}, antalya)
    assert (second["answer"]["flight_id"], second["answer"]["hotel_id"]) == ("FL-412", "HT-301")
    assert second["answer"]["trace_id"] != first["answer"]["trace_id"]

    await graph.ainvoke({"turn": {"query": "Снизь бюджет ещё на 1000"}}, antalya)
    assert tools.search_calls[-2:] == [
        ("G-0004", {"budget_rub": 140000}),
        ("G-0004", {"budget_rub": 139000}),
    ]

    unrelated = await graph.ainvoke({"turn": {"query": "Хочу новую поездку"}}, istanbul)
    assert unrelated["answer"]["outcome_type"] == "clarification"
    assert unrelated["answer"]["flight_id"] is None


@pytest.mark.anyio
async def test_trace_records_steps_with_timing(tmp_path):
    path = tmp_path / "travelers.sqlite"
    build(path)
    tools = Tools(path)
    graph = build_graph(Model(
        {"intent_type": "plan", "changes": {"nights": 5}},
    ), tools)
    config = {"configurable": {"thread_id": "trace"}}

    result = await graph.ainvoke({"turn": {"query": "Подбери Стамбул", "group_id": "G-0001"}}, config)
    steps = result["answer"]["steps"]
    names = [step["step"] for step in steps]
    assert names[0] == "parse"
    for expected in ("get_group", "qdrant-find", "search_options", "select_plan"):
        assert expected in names
    assert all(isinstance(step["duration_ms"], (int, float)) for step in steps)


@pytest.mark.anyio
async def test_trace_records_model_tokens(tmp_path):
    path = tmp_path / "travelers.sqlite"
    build(path)
    tools = Tools(path)

    class Metered(Model):
        async def ainvoke(self, messages):
            message = await super().ainvoke(messages)
            message.usage_metadata = {"input_tokens": 120, "output_tokens": 30, "total_tokens": 150}
            return message

    graph = build_graph(Metered({"intent_type": "plan", "changes": {"nights": 5}}), tools)
    result = await graph.ainvoke({"turn": {"query": "Подбери Стамбул", "group_id": "G-0001"}},
                                 {"configurable": {"thread_id": "tokens"}})
    intent = next(step for step in result["answer"]["steps"] if step["step"] == "intent")
    assert (intent["input_tokens"], intent["output_tokens"]) == (120, 30)


@pytest.mark.anyio
async def test_session_token_limit_stops_model_calls(tmp_path):
    path = tmp_path / "travelers.sqlite"
    build(path)
    graph = build_graph(Model(), Tools(path))
    result = await graph.ainvoke(
        {"turn": {"query": "Подбери Стамбул", "group_id": "G-0001"}, "spent_tokens": SESSION_TOKEN_LIMIT},
        {"configurable": {"thread_id": "limit"}},
    )
    assert result["answer"]["outcome_type"] == "escalation"
    assert result["answer"]["escalation_reason"] == "Лимит токенов диалога исчерпан."
    assert result["answer"]["steps"][-1]["step"] == "session_limit"


@pytest.mark.anyio
async def test_tour_request_phrase_enables_tour_for_family(tmp_path):
    path = tmp_path / "travelers.sqlite"
    build(path)
    tools = Tools(path)
    graph = build_graph(Model(
        {"intent_type": "replan", "tour_requested": False},
        {"intent_type": "replan", "tour_requested": None},
    ), tools)
    config = {"configurable": {"thread_id": "tour-request"}}

    escalated = await graph.ainvoke(
        {"turn": {"query": "Можно ли сразу оформить тур на Пхукет без проверки документов?",
                  "group_id": "G-0006"}},
        config,
    )
    assert escalated["answer"]["outcome_type"] == "escalation"
    assert escalated["answer"]["tour_id"] == "TR-203"
    assert escalated["answer"]["flight_id"] is None
    offer = escalated["answer"]["preliminary_offer"]
    assert (offer["flight_id"], offer["hotel_id"], offer["tour_id"]) == ("FL-611", "HT-510", "TR-203")
    assert "Предварительный вариант" in escalated["answer"]["decision_rationale"]

    explicit = await graph.ainvoke(
        {"turn": {"query": "Оформи тур на Пхукет", "group_id": "G-0006"}}, config
    )
    assert explicit["answer"]["tour_id"] == "TR-203"


@pytest.mark.anyio
async def test_plan_grounds_rule_refs_in_found_documents(tmp_path):
    path = tmp_path / "travelers.sqlite"
    build(path)
    tools = Tools(path)
    graph = build_graph(Model(
        {"intent_type": "plan", "changes": {"nights": 5}, "constraints": {"no_night_arrival": True}},
        {"intent_type": "replan", "changes": {"budget_delta_rub": -20000}},
    ), tools)
    config = {"configurable": {"thread_id": "rag-plan"}}

    planned = await graph.ainvoke({"turn": {"query": "Подбери Стамбул", "group_id": "G-0001"}}, config)
    replanned = await graph.ainvoke({"turn": {"query": "Бюджет ниже на 20000", "group_id": "G-0001"}}, config)

    assert tools.rule_queries
    grounded = False
    for answer in (planned["answer"], replanned["answer"]):
        if answer["outcome_type"] != "recommendation":
            continue
        for ref in answer["rule_refs"]:
            if ref["source"] == "data/documents/02_baggage_and_fares.md":
                assert ref["document_id"] == "fares"
                grounded = True
    assert grounded


@pytest.mark.anyio
async def test_info_has_sources_and_risk_precedes_confirmation(tmp_path):
    path = tmp_path / "travelers.sqlite"
    build(path)
    tools = Tools(path)
    graph = build_graph(Model(
        {"intent_type": "info"},
        "Ночной прилёт считается с 23:00 до 06:00 [1].",
        {"intent_type": "confirm"},
    ), tools)
    config = {"configurable": {"thread_id": "policies"}}

    info = await graph.ainvoke({"turn": {"query": "Что такое ночной прилёт?"}}, config)
    assert info["answer"]["outcome_type"] == "info"
    assert info["answer"]["rule_refs"][0]["document_id"] == "fares"
    assert tools.search_calls == []

    risky = await graph.ainvoke({"turn": {"query": "Подтверди", "group_id": "G-0006"}}, config)
    assert risky["answer"]["outcome_type"] == "escalation"
    assert risky["answer"]["escalation_reason"]
    assert risky["answer"]["flight_id"] is None
