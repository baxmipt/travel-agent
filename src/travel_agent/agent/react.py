"""Режим автономного агента: модель сама выбирает инструменты и их порядок."""

import json
from typing import Annotated, TypedDict
from uuid import uuid4

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from travel_agent.agent.graph import Trace, _candidate_answer, _escalate
from travel_agent.agent.rules import has_risk, merge_constraints, select_plan
from travel_agent.agent.schemas import AgentAnswer, Constraints, RuleRef

AGENT_PROMPT = """Ты агент-планировщик путешествий. Сам решай, какие инструменты звать и в каком порядке.
Инструменты: get_group — профиль и участники группы; search_options — доступные рейсы, отели и туры;
rules_search — правила из базы документов; select_plan — детерминированный подбор лучшего варианта.
Для подбора поездки сначала возьми группу, затем варианты, затем вызови select_plan.
Для вопроса о правилах хватит rules_search. Не выдумывай ID рейсов и отелей: бери только из ответов инструментов.
Если данных не хватает, задай уточняющий вопрос и не вызывай select_plan.
Отвечай по-русски, коротко."""


class AgentState(TypedDict, total=False):
    turn: dict
    steps: list
    messages: Annotated[list, add_messages]
    answer: dict


class _Run:
    def __init__(self):
        self.trace = Trace()
        self.search = None
        self.group = None
        self.rules = None
        self.answer = None


def build_agent_graph(model, tools):
    """Собрать ReAct-граф. Порядок вызовов задаёт модель, не код."""
    run = _Run()

    async def get_group(group_id: str) -> str:
        data = await tools.get_group(group_id)
        run.group = data
        run.trace.step("get_group", group_id=group_id)
        return json.dumps({
            "group_id": data["group_id"],
            "destination": data["destination"],
            "start_date": data["start_date"],
            "end_date": data["end_date"],
            "budget_rub": data["budget_rub"],
            "members": [member["traveler_id"] for member in data["members"]],
            "group_comment": data["group_comment"],
        }, ensure_ascii=False)

    async def search_options(group_id: str, changes: dict | None = None) -> str:
        data = await tools.search_options(group_id, changes or {})
        run.search = data
        run.trace.step("search_options", options=len(data["trip_options"]))
        return json.dumps({
            "flights": [
                {"flight_id": f["flight_id"], "total": f["flight_total_rub"],
                 "departure": f["departure_time"], "arrival": f["arrival_time"]}
                for f in data["flights"]
            ],
            "hotels": [
                {"hotel_id": h["hotel_id"], "stars": h["stars"], "total": h["hotel_total_rub"]}
                for h in data["hotels"]
            ],
            "tours": [
                {"tour_id": t["tour_id"], "total": t["total_price_rub"]} for t in data["tours"]
            ],
        }, ensure_ascii=False)

    async def rules_search(query: str) -> str:
        entries = await tools.qdrant_find(query)
        run.rules = entries
        run.trace.step("rules_search", returned=len(entries))
        return "\n\n".join(
            f"[{index + 1}] {entry['source']}:{entry.get('section', '')}\n{entry['text']}"
            for index, entry in enumerate(entries)
        ) or "Правил по запросу не нашлось."

    async def pick_plan(tour_requested: bool = False) -> str:
        if run.group is None or run.search is None:
            run.trace.step("select_plan", selected=False, skipped="нет данных")
            return "Сначала вызови get_group и search_options."
        if has_risk(run.search["travelers"]):
            run.trace.step("select_plan", selected=False, escalated=True)
            candidate = select_plan(run.search, merge_constraints(run.search, Constraints()),
                                    tour_requested=tour_requested)
            run.answer = _escalate(candidate)
            return "Нужна ручная проверка документов: эскалация, вариант показан как справочный."
        merged = merge_constraints(run.search, Constraints())
        candidate = select_plan(run.search, merged, tour_requested=tour_requested)
        run.trace.step("select_plan", selected=bool(candidate))
        if candidate is None:
            run.answer = AgentAnswer(
                "clarification",
                decision_rationale="Варианта при заданных ограничениях нет.",
                clarifying_questions=["Согласны изменить бюджет или ослабить ограничение?"],
            )
            return "Варианта в рамках ограничений нет."
        run.answer = _candidate_answer(candidate)
        return json.dumps({
            "flight_id": candidate.flight_id,
            "hotel_id": candidate.hotel_id,
            "tour_id": candidate.tour_id,
            "total_price_rub": candidate.total_price_rub,
            "rationale": candidate.rationale_parts,
        }, ensure_ascii=False)

    agent_tools = [
        StructuredTool.from_function(coroutine=get_group, name="get_group",
                                     description="Профиль группы: направление, даты, бюджет, участники."),
        StructuredTool.from_function(coroutine=search_options, name="search_options",
                                     description="Доступные рейсы, отели и туры для группы."),
        StructuredTool.from_function(coroutine=rules_search, name="rules_search",
                                     description="Поиск правил по базе документов."),
        StructuredTool.from_function(coroutine=pick_plan, name="select_plan",
                                     description="Подбор лучшего варианта. Только после get_group и search_options."),
    ]
    bound = model.bind_tools(agent_tools)

    def ingest(state: AgentState) -> dict:
        if state.get("messages"):
            return {}
        turn = state["turn"]
        text = turn["query"]
        if turn.get("group_id"):
            text = f"{text} (группа {turn['group_id']})"
        return {"messages": [HumanMessage(content=text)]}

    async def call_model(state: AgentState) -> dict:
        response = await bound.ainvoke([("system", AGENT_PROMPT), *state["messages"]])
        run.trace.step("model", tool_calls=len(getattr(response, "tool_calls", []) or []))
        return {"messages": [response]}

    async def call_tools(state: AgentState) -> dict:
        last = state["messages"][-1]
        by_name = {item.name: item for item in agent_tools}
        messages = []
        for call in last.tool_calls:
            result = await by_name[call["name"]].ainvoke(call)
            messages.append(ToolMessage(content=result, tool_call_id=call["id"]))
        return {"messages": messages}

    def after_model(state: AgentState) -> str:
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else "finish"

    def finish(state: AgentState) -> dict:
        if run.answer is None:
            run.answer = AgentAnswer(
                "info",
                decision_rationale=state["messages"][-1].content or "Ответ модели.",
                rule_refs=[
                    RuleRef(entry["source"], entry.get("section") or "", entry.get("document_id"))
                    for entry in (run.rules or []) if entry.get("source")
                ],
            )
        run.trace.step("answer", outcome=run.answer.outcome_type)
        return {"answer": {**run.answer.to_dict(), "trace_id": uuid4().hex, "steps": run.trace.steps}}

    graph = StateGraph(AgentState)
    graph.add_node("ingest", ingest)
    graph.add_node("model", call_model)
    graph.add_node("tools", call_tools)
    graph.add_node("finish", finish)
    graph.add_edge(START, "ingest")
    graph.add_edge("ingest", "model")
    graph.add_conditional_edges("model", after_model, ["tools", "finish"])
    graph.add_edge("tools", "model")
    graph.add_edge("finish", END)
    return graph.compile()
