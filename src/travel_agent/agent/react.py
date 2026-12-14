"""Режим автономного агента: модель сама выбирает инструменты и их порядок."""

import json
import time
from typing import Annotated, TypedDict
from uuid import uuid4

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import InjectedToolCallId, StructuredTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import InjectedState, ToolNode
from langgraph.types import Command

from travel_agent.agent.graph import _candidate_answer, _escalate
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
    started: float
    steps: list
    messages: Annotated[list, add_messages]
    search: dict
    group: dict
    rules: list
    answer: dict


def _step(state: AgentState, name: str, **details) -> list:
    now = time.perf_counter()
    previous = state.get("started", now)
    entry = {"step": name, "duration_ms": round((now - previous) * 1000, 1),
             **{key: value for key, value in details.items() if value is not None}}
    return [*state.get("steps", []), entry]


def build_agent_graph(model, tools):
    """Собрать ReAct-граф. Порядок вызовов задаёт модель, не код.

    Всё состояние прогона живёт в AgentState, поэтому один скомпилированный граф
    безопасно обслуживает несколько кейсов подряд без утечки между ними.
    """

    async def get_group(group_id: str, state: Annotated[dict, InjectedState],
                        tool_call_id: Annotated[str, InjectedToolCallId]) -> Command:
        data = await tools.get_group(group_id)
        payload = json.dumps({
            "group_id": data["group_id"], "destination": data["destination"],
            "start_date": data["start_date"], "end_date": data["end_date"],
            "budget_rub": data["budget_rub"],
            "members": [member["traveler_id"] for member in data["members"]],
            "group_comment": data["group_comment"],
        }, ensure_ascii=False)
        return Command(update={
            "group": data,
            "steps": _step(state, "get_group", group_id=group_id),
            "started": time.perf_counter(),
            "messages": [ToolMessage(content=payload, tool_call_id=tool_call_id)],
        })

    async def search_options(group_id: str, state: Annotated[dict, InjectedState],
                            tool_call_id: Annotated[str, InjectedToolCallId],
                            changes: dict | None = None) -> Command:
        data = await tools.search_options(group_id, changes or {})
        payload = json.dumps({
            "flights": [{"flight_id": f["flight_id"], "total": f["flight_total_rub"],
                         "departure": f["departure_time"], "arrival": f["arrival_time"]}
                        for f in data["flights"]],
            "hotels": [{"hotel_id": h["hotel_id"], "stars": h["stars"], "total": h["hotel_total_rub"]}
                       for h in data["hotels"]],
            "tours": [{"tour_id": t["tour_id"], "total": t["total_price_rub"]} for t in data["tours"]],
        }, ensure_ascii=False)
        return Command(update={
            "search": data,
            "steps": _step(state, "search_options", options=len(data["trip_options"])),
            "started": time.perf_counter(),
            "messages": [ToolMessage(content=payload, tool_call_id=tool_call_id)],
        })

    async def rules_search(query: str, state: Annotated[dict, InjectedState],
                          tool_call_id: Annotated[str, InjectedToolCallId]) -> Command:
        entries = await tools.qdrant_find(query)
        text = "\n\n".join(
            f"[{index + 1}] {entry['source']}:{entry.get('section', '')}\n{entry['text']}"
            for index, entry in enumerate(entries)
        ) or "Правил по запросу не нашлось."
        return Command(update={
            "rules": entries,
            "steps": _step(state, "rules_search", returned=len(entries)),
            "started": time.perf_counter(),
            "messages": [ToolMessage(content=text, tool_call_id=tool_call_id)],
        })

    async def pick_plan(state: Annotated[dict, InjectedState],
                       tool_call_id: Annotated[str, InjectedToolCallId],
                       tour_requested: bool = False,
                       constraints: dict | None = None) -> Command:
        group, search = state.get("group"), state.get("search")
        if group is None or search is None:
            return Command(update={
                "steps": _step(state, "select_plan", selected=False, skipped="нет данных"),
                "started": time.perf_counter(),
                "messages": [ToolMessage(content="Сначала вызови get_group и search_options.",
                                         tool_call_id=tool_call_id)],
            })
        requested = {key: value for key, value in (constraints or {}).items()
                     if key in Constraints.__dataclass_fields__}
        merged = merge_constraints(search, Constraints(**requested))
        candidate = select_plan(search, merged, tour_requested=tour_requested)
        if has_risk(search["travelers"]):
            answer = _escalate(candidate)
            update = {"answer": answer.to_dict(),
                      "steps": _step(state, "select_plan", selected=bool(candidate), escalated=True),
                      "started": time.perf_counter(),
                      "messages": [ToolMessage(
                          content="Нужна ручная проверка документов: эскалация, вариант справочный.",
                          tool_call_id=tool_call_id)]}
            return Command(update=update)
        if candidate is None:
            answer = AgentAnswer("clarification", decision_rationale="Варианта при заданных ограничениях нет.",
                                 clarifying_questions=["Согласны изменить бюджет или ослабить ограничение?"])
            return Command(update={
                "answer": answer.to_dict(),
                "steps": _step(state, "select_plan", selected=False),
                "started": time.perf_counter(),
                "messages": [ToolMessage(content="Варианта в рамках ограничений нет.", tool_call_id=tool_call_id)],
            })
        answer = _candidate_answer(candidate)
        payload = json.dumps({
            "flight_id": candidate.flight_id, "hotel_id": candidate.hotel_id, "tour_id": candidate.tour_id,
            "total_price_rub": candidate.total_price_rub, "rationale": candidate.rationale_parts,
        }, ensure_ascii=False)
        return Command(update={
            "answer": answer.to_dict(),
            "steps": _step(state, "select_plan", selected=True),
            "started": time.perf_counter(),
            "messages": [ToolMessage(content=payload, tool_call_id=tool_call_id)],
        })

    agent_tools = [
        StructuredTool.from_function(coroutine=get_group, name="get_group",
                                     description="Профиль группы: направление, даты, бюджет, участники."),
        StructuredTool.from_function(coroutine=search_options, name="search_options",
                                     description="Доступные рейсы, отели и туры для группы."),
        StructuredTool.from_function(coroutine=rules_search, name="rules_search",
                                     description="Поиск правил по базе документов."),
        StructuredTool.from_function(coroutine=pick_plan, name="select_plan",
                                     description=("Подбор лучшего варианта. Только после get_group и search_options. "
                                                  "constraints принимает флаги: breakfast_required, direct_only, "
                                                  "baggage_required, free_cancellation_required, no_night_arrival, "
                                                  "no_early_departure, min_stars, quiet_beach, city_center.")),
    ]
    bound = model.bind_tools(agent_tools)

    def ingest(state: AgentState) -> dict:
        turn = state["turn"]
        text = turn["query"]
        if turn.get("group_id"):
            text = f"{text} (группа {turn['group_id']})"
        return {"messages": [HumanMessage(content=text)], "started": time.perf_counter(), "steps": []}

    async def call_model(state: AgentState) -> dict:
        response = await bound.ainvoke([("system", AGENT_PROMPT), *state["messages"]])
        return {"messages": [response],
                "steps": _step(state, "model", tool_calls=len(getattr(response, "tool_calls", []) or [])),
                "started": time.perf_counter()}

    def after_model(state: AgentState) -> str:
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else "finish"

    def finish(state: AgentState) -> dict:
        answer = state.get("answer")
        if answer is None and state.get("search") is not None:
            search = state["search"]
            merged = merge_constraints(search, Constraints())
            candidate = select_plan(search, merged, tour_requested=False)
            if has_risk(search["travelers"]):
                answer = _escalate(candidate).to_dict()
            elif candidate is not None:
                answer = _candidate_answer(candidate).to_dict()
        if answer is None:
            answer = AgentAnswer(
                "info",
                decision_rationale=state["messages"][-1].content or "Ответ модели.",
                rule_refs=[RuleRef(entry["source"], entry.get("section") or "", entry.get("document_id"))
                           for entry in (state.get("rules") or []) if entry.get("source")],
            ).to_dict()
        steps = _step(state, "answer", outcome=answer["outcome_type"])
        return {"answer": {**answer, "trace_id": uuid4().hex, "steps": steps}}

    graph = StateGraph(AgentState)
    graph.add_node("ingest", ingest)
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode(agent_tools))
    graph.add_node("finish", finish)
    graph.add_edge(START, "ingest")
    graph.add_edge("ingest", "model")
    graph.add_conditional_edges("model", after_model, ["tools", "finish"])
    graph.add_edge("tools", "model")
    graph.add_edge("finish", END)
    return graph.compile()
