"""Контракт ответа: агент не падает и не выдаёт структурно неверное на любом входе."""

import random
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from travel_agent.agent.graph import build_graph
from travel_agent.agent.prompts import ParsedIntent
from travel_agent.agent.schemas import AgentAnswer, Intent
from travel_agent.db.build import build
from travel_agent.db.tools import get_group, search_options

OUTCOMES = {"info", "recommendation", "clarification", "escalation", "rejection"}


class StubModel(BaseChatModel):
    """Модель, которая на любой вход отвечает заданным намерением."""

    intent: dict

    @property
    def _llm_type(self) -> str:
        return "stub"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ответ"))])

    async def ainvoke(self, messages, **kwargs):
        return AIMessage(content="ответ")


class IntentModel:
    """Структурированный разбор: всегда возвращает заданное намерение."""

    def __init__(self, intent: dict):
        self.payload = ParsedIntent(**intent)

    async def ainvoke(self, messages, **kwargs):
        return {"parsed": self.payload, "raw": AIMessage(content="")}


class CrashingIntentModel:
    """Разбор намерения падает, как это делает живая модель на части запросов."""

    async def ainvoke(self, messages, **kwargs):
        raise RuntimeError("intent parse crashed")


def make_graph(path, intent: dict, broken: str | None = None):
    return build_graph(StubModel(intent=intent), Tools(path, broken=broken),
                       intent_model=IntentModel(intent))


def make_graph_crashing_parse(path):
    return build_graph(StubModel(intent={"intent_type": "plan"}), Tools(path),
                       intent_model=CrashingIntentModel())


class Tools:
    """Инструменты, которые можно сломать намеренно."""

    def __init__(self, db_path, broken: str | None = None):
        self.db_path = db_path
        self.broken = broken

    def _fail(self, name: str) -> None:
        if self.broken == name:
            raise RuntimeError(f"{name} недоступен")

    async def get_group(self, group_id):
        self._fail("get_group")
        if self.broken == "get_group_none":
            return None
        if self.broken == "get_group_partial":
            return {"group_id": group_id}
        return get_group(group_id, self.db_path)

    async def search_options(self, group_id, changes):
        self._fail("search_options")
        if self.broken == "search_none":
            return None
        if self.broken == "search_empty":
            return {"flights": [], "hotels": [], "tours": [], "trip_options": [],
                    "travelers": [], "request": {}}
        return search_options(group_id, changes, self.db_path)

    async def qdrant_find(self, query):
        self._fail("qdrant_find")
        if self.broken == "qdrant_garbage":
            return [{"unexpected": "shape"}, None, {"text": 123}]
        return []


@pytest.fixture
def anyio_backend():
    return "asyncio"


def assert_contract(answer: dict[str, Any]) -> None:
    """Инварианты ответа. Падение здесь = контракт нарушен."""
    assert isinstance(answer, dict), "ответ не словарь"
    assert answer.get("outcome_type") in OUTCOMES, f"неизвестный исход: {answer.get('outcome_type')}"
    if answer["outcome_type"] == "recommendation":
        assert answer["flight_id"] and answer["hotel_id"], "рекомендация без рейса/отеля"
        assert isinstance(answer["estimated_total_price"], int), "цена рекомендации не целое"
    else:
        assert not answer.get("flight_id") and not answer.get("hotel_id"), \
            "нерекомендация не должна содержать выбранный вариант"
    assert isinstance(answer.get("clarifying_questions"), list)
    assert isinstance(answer.get("rule_refs"), list)


@pytest.mark.anyio
async def test_contract_when_parse_crashes(tmp_path):
    path = tmp_path / "travelers.sqlite"
    build(path)
    graph = make_graph_crashing_parse(path)
    state = await graph.ainvoke(
        {"turn": {"query": "Нужен отель с сауной", "group_id": "G-0001"}},
        {"configurable": {"thread_id": "parse-crash"}},
    )
    assert_contract(state["answer"])


@pytest.mark.anyio
async def test_contract_on_broken_tools(tmp_path):
    path = tmp_path / "travelers.sqlite"
    build(path)
    for broken in ("get_group", "search_options", "qdrant_find", "get_group_none",
                   "get_group_partial", "search_none", "search_empty", "qdrant_garbage"):
        graph = make_graph(path, {"intent_type": "plan", "group_id": "G-0001"}, broken)
        state = await graph.ainvoke(
            {"turn": {"query": "Подбери Стамбул", "group_id": "G-0001"}},
            {"configurable": {"thread_id": f"broken-{broken}"}},
        )
        assert_contract(state["answer"])


@pytest.mark.anyio
async def test_contract_on_malformed_inputs(tmp_path):
    path = tmp_path / "travelers.sqlite"
    build(path)
    rng = random.Random(7)
    queries = [
        "", " ", "锟斤拷", "<script>alert(1)</script>", "G-9999", "T-9999",
        "бюджет -100000", "0000-00-00", "a" * 5000, "\n\t\x00",
        "Подбери Стамбул", "Отмени всё", "Подтверди",
    ]
    intents = [
        {"intent_type": "plan", "group_id": "G-0001"},
        {"intent_type": "plan", "group_id": "G-9999"},
        {"intent_type": "plan", "group_id": None},
        {"intent_type": "confirm"},
        {"intent_type": "replan", "group_id": "G-0001", "changes": {"budget_rub": 50000}},
        {"intent_type": "replan", "group_id": "G-0001", "changes": {"nights": 365}},
        {"intent_type": "info", "risk_mention": True},
    ]
    for index, (query, intent) in enumerate(zip(queries, intents)):
        graph = make_graph(path, intent)
        state = await graph.ainvoke(
            {"turn": {"query": query, "group_id": intent.get("group_id")}},
            {"configurable": {"thread_id": f"input-{index}"}},
        )
        assert_contract(state["answer"])


@pytest.mark.anyio
async def test_contract_under_random_fuzz(tmp_path):
    path = tmp_path / "travelers.sqlite"
    build(path)
    rng = random.Random(11)
    alphabet = "абвгдежзийклмнопрстуфхцчшщъыьэюя abcdefghijklmnopqrstuvwxyz0123456789-_.<>{}[]$%^&*()"
    for index in range(25):
        query = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 200)))
        intent = rng.choice([
            {"intent_type": "plan", "group_id": rng.choice(["G-0001", "G-0002", "G-9999", None])},
            {"intent_type": "info"},
            {"intent_type": "confirm"},
            {"intent_type": "replan", "group_id": "G-0001",
             "changes": {"budget_rub": rng.choice([50000, 100000, 500000])}},
        ])
        graph = make_graph(path, intent)
        state = await graph.ainvoke(
            {"turn": {"query": query, "group_id": intent.get("group_id")}},
            {"configurable": {"thread_id": f"fuzz-{index}"}},
        )
        assert_contract(state["answer"])
