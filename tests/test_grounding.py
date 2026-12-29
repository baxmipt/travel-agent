"""Grounding info-ответа: модель не выдаёт ID и суммы, которых нет в источниках."""

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from travel_agent.agent.graph import build_graph
from travel_agent.agent.grounding import NO_ANSWER, grounded_answer
from travel_agent.agent.prompts import ParsedIntent
from travel_agent.rag.corpus import policy_chunks, policy_entries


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


@pytest.mark.parametrize("text", [
    "Условия отмены без ограничений.",
    "Можно вернуть деньги [0].",
    "Согласовано [1, 4].",
    "Можно [1] и [x].",
    "Ночной прилёт в 22:30 [1].",
    "Рейс FL-001 [1].",
    "В салоне можно провозить 8 кг [1].",
    "NO_ANSWER",
])
def test_unsupported_answers_abstain(text):
    answer, _ = grounded_answer(text, ENTRIES)
    assert answer.decision_rationale == NO_ANSWER
    assert not answer.rule_refs


def test_only_cited_sources_can_support_numbers():
    extra = dict(ENTRIES[0], rank=2, text="Платёж 45000 рублей.")
    answer, status = grounded_answer("Платёж 45000 рублей [1].", [*ENTRIES, extra])
    assert status == "unsupported_facts" and not answer.rule_refs


@pytest.mark.parametrize("amount", ["10%", "10 %", "10 процентов"])
def test_package_comparison_cannot_invert_premium(amount):
    docs = [dict(e, rank=i) for i, e in enumerate(
        (e for e in policy_entries(policy_chunks()) if e["document_id"].startswith("04_")), 1
    )]
    answer, status = grounded_answer(
        f"При доплате более чем на {amount} пакет приоритетен [1]. "
        "Нельзя нарушать ключевые ограничения [2].", docs
    )
    assert status == "tour_limit"
    assert "не более 10% [1]" in answer.decision_rationale
    assert "более чем" not in answer.decision_rationale
    assert "ограничения [2]" in answer.decision_rationale


@pytest.mark.anyio
async def test_empty_context_skips_generation():
    graph = make([], "Произвольный ответ")
    state = await graph.ainvoke({"turn": {"query": "Какова норма веса багажа?"}},
                                {"configurable": {"thread_id": "empty-rag"}})
    assert state["answer"]["decision_rationale"] == NO_ANSWER
    assert not any(step["step"] == "answer" for step in state["answer"]["steps"])
