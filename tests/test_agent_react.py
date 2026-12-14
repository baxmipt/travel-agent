import json

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from travel_agent.agent.react import build_agent_graph
from travel_agent.db.build import build
from travel_agent.db.tools import get_group, search_options


def _call(name, args, call_id):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


class ToolModel(BaseChatModel):
    outputs: list
    position: int = 0

    @property
    def _llm_type(self) -> str:
        return "stub-tools"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        message = self.outputs[self.position]
        self.position += 1
        return ChatResult(generations=[ChatGeneration(message=message)])


class Tools:
    def __init__(self, db_path):
        self.db_path = db_path
        self.calls = []

    async def get_group(self, group_id):
        self.calls.append(("get_group", group_id))
        return get_group(group_id, self.db_path)

    async def search_options(self, group_id, changes):
        self.calls.append(("search_options", group_id))
        return search_options(group_id, changes, self.db_path)

    async def qdrant_find(self, query):
        self.calls.append(("qdrant_find", query))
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
async def test_agent_mode_model_chooses_tool_order(tmp_path):
    path = tmp_path / "travelers.sqlite"
    build(path)
    tools = Tools(path)
    model = ToolModel(outputs=[
        _call("get_group", {"group_id": "G-0001"}, "c1"),
        _call("search_options", {"group_id": "G-0001", "changes": {}}, "c2"),
        _call("select_plan", {"group_id": "G-0001", "changes": {}, "tour_requested": False}, "c3"),
        AIMessage(content="Готово."),
    ])
    graph = build_agent_graph(model, tools)

    result = await graph.ainvoke(
        {"turn": {"query": "Подбери Стамбул", "group_id": "G-0001"}},
        {"configurable": {"thread_id": "react-1"}},
    )

    answer = result["answer"]
    assert answer["outcome_type"] == "recommendation"
    assert (answer["flight_id"], answer["hotel_id"]) == ("FL-102", "HT-045")
    tool_steps = [step["step"] for step in answer["steps"]
                  if step["step"] in ("get_group", "search_options", "rules_search", "select_plan")]
    assert tool_steps == ["get_group", "search_options", "select_plan"]
    assert model.position == 4


@pytest.mark.anyio
async def test_agent_mode_does_not_leak_state_between_runs(tmp_path):
    path = tmp_path / "travelers.sqlite"
    build(path)
    tools = Tools(path)
    model = ToolModel(outputs=[
        _call("get_group", {"group_id": "G-0001"}, "a1"),
        _call("search_options", {"group_id": "G-0001", "changes": {}}, "a2"),
        _call("select_plan", {"tour_requested": False}, "a3"),
        AIMessage(content="Готово."),
        _call("rules_search", {"query": "ночной прилёт"}, "b1"),
        AIMessage(content="Ночной прилёт — с 23:00 до 06:00."),
    ])
    graph = build_agent_graph(model, tools)

    first = await graph.ainvoke(
        {"turn": {"query": "Подбери Стамбул", "group_id": "G-0001"}},
        {"configurable": {"thread_id": "leak-1"}},
    )
    second = await graph.ainvoke(
        {"turn": {"query": "Что считается ночным прилётом?"}},
        {"configurable": {"thread_id": "leak-2"}},
    )

    assert first["answer"]["outcome_type"] == "recommendation"
    assert second["answer"]["outcome_type"] == "info"
    assert second["answer"]["flight_id"] is None
    second_steps = [step["step"] for step in second["answer"]["steps"]
                    if step["step"] in ("get_group", "search_options", "rules_search", "select_plan")]
    assert second_steps == ["rules_search"]


@pytest.mark.anyio
async def test_agent_mode_respects_model_choice_to_skip_search(tmp_path):
    path = tmp_path / "travelers.sqlite"
    build(path)
    tools = Tools(path)
    model = ToolModel(outputs=[
        _call("rules_search", {"query": "ночной прилёт"}, "c1"),
        AIMessage(content="Ночной прилёт — с 23:00 до 06:00."),
    ])
    graph = build_agent_graph(model, tools)

    result = await graph.ainvoke(
        {"turn": {"query": "Что считается ночным прилётом?"}},
        {"configurable": {"thread_id": "react-2"}},
    )

    answer = result["answer"]
    assert answer["outcome_type"] == "info"
    tool_steps = [step["step"] for step in answer["steps"]
                  if step["step"] in ("get_group", "search_options", "rules_search", "select_plan")]
    assert tool_steps == ["rules_search"]
    assert not [call for call in tools.calls if call[0] == "search_options"]
