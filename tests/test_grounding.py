"""Grounding info-ответа: модель не выдаёт ID и суммы, которых нет в источниках."""

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from travel_agent.agent.graph import build_graph
from travel_agent.agent.prompts import ParsedIntent


class TextModel(BaseChatModel):
    text: str

    @property
    def _llm_type(self) -> str:
        return "text-stub"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.text))])

    async def ainvoke(self, messages, **kwargs):
        return AIMessage(content=self.text)


class IntentModel:
    def __init__(self, intent: dict):
        self.payload = ParsedIntent(**intent)

    async def ainvoke(self, messages, **kwargs):
        return {"parsed": self.payload, "raw": AIMessage(content="")}


class Tools:
    def __init__(self, entries):
        self.entries = entries

    async def get_group(self, group_id):
        raise ValueError(f"Unknown group_id: {group_id}")

    async def search_options(self, group_id, changes):
        raise ValueError(f"Unknown group_id: {group_id}")

    async def qdrant_find(self, query):
        return self.entries


ENTRIES = [{
    "rank": 1,
    "source": "data/documents/02_baggage_and_fares.md",
    "section": "Время вылета и пересадки",
    "document_id": "fares",
    "text": "Ночной прилёт считается с 23:00 до 06:00. Минимальный стык 90 минут.",
}]


def make(entries, text):
    intent = {"intent_type": "info"}
    return build_graph(TextModel(text=text), Tools(entries), intent_model=IntentModel(intent))


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_info_keeps_grounded_text():
    graph = make(ENTRIES, "Ночной прилёт — с 23:00 до 06:00, минимальный стык 90 минут.")
    state = await graph.ainvoke({"turn": {"query": "Что считается ночным прилётом?"}},
                                {"configurable": {"thread_id": "g-1"}})
    answer = state["answer"]
    assert answer["outcome_type"] == "info"
    assert "23:00" in answer["decision_rationale"]


@pytest.mark.anyio
async def test_info_rejects_invented_identifier():
    graph = make(ENTRIES, "Подойдёт рейс FL-777, он дешевле всего.")
    state = await graph.ainvoke({"turn": {"query": "Что считается ночным прилётом?"}},
                                {"configurable": {"thread_id": "g-2"}})
    answer = state["answer"]
    assert "FL-777" not in (answer["decision_rationale"] or "")
    assert answer["outcome_type"] in ("clarification", "info")
    if answer["outcome_type"] == "info":
        assert not answer.get("flight_id")


@pytest.mark.anyio
async def test_info_rejects_invented_price():
    graph = make(ENTRIES, "Багаж стоит 45000 рублей за место.")
    state = await graph.ainvoke({"turn": {"query": "Что считается ночным прилётом?"}},
                                {"configurable": {"thread_id": "g-3"}})
    answer = state["answer"]
    assert "45000" not in (answer["decision_rationale"] or "")


@pytest.mark.anyio
async def test_info_preserves_the_direction_of_the_package_price_threshold():
    source = {
        "rank": 1,
        "source": "data/documents/04_package_tours.md",
        "section": "Когда предлагать тур",
        "document_id": "04_package_tours_01",
        "text": "Тур приоритетен, если стоит не дороже раздельной сборки более чем на 10%.",
    }
    graph = make([source], "Тур приоритетен при надбавке более чем на 10%.")
    state = await graph.ainvoke(
        {"turn": {"query": "Всегда ли пакетный тур лучше, чем отдельно билет и отель?"}},
        {"configurable": {"thread_id": "package-policy"}},
    )
    answer = state["answer"]
    assert answer["outcome_type"] == "info"
    assert "не превышает 10%" in answer["decision_rationale"]
    assert "надбавке более чем на 10%" not in answer["decision_rationale"]
    assert "[1]" in answer["decision_rationale"]
    assert answer["rule_refs"][0]["document_id"] == "04_package_tours_01"
