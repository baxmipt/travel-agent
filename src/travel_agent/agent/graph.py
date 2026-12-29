import asyncio
import json
import inspect
import logging
import re
import time
from datetime import date, timedelta
from typing import NotRequired, TypedDict
from uuid import uuid4

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from travel_agent.agent.destinations import destination_code
from travel_agent.agent.compound import answer_question
from travel_agent.agent.dialog import answer_dialog
from travel_agent.agent.grounding import NO_ANSWER
from travel_agent.agent.mcp_clients import ToolClients
from travel_agent.agent.prompts import INFO_PROMPT, PARSE_PROMPT, ParsedIntent
from travel_agent.agent.qdrant import format_context
from travel_agent.agent.semantic import answer_with_support
from travel_agent.agent.rules import (
    TOUR_PREMIUM_MAX,
    baggage_compromise,
    has_risk,
    is_night,
    merge_constraints,
    select_plan,
)
from travel_agent.agent.schemas import (
    AgentAnswer,
    Constraints,
    Intent,
    OutcomeType,
    PlanCandidate,
    RuleRef,
)

logger = logging.getLogger(__name__)
BEHAVIOR = "data/documents/05_agent_behavior.md"
SESSION_TOKEN_LIMIT = 60000
CONSTRAINT_TERMS = {
    "direct_only": r"прям|пересад|стыков|беспосад",
    "min_stars": r"зв[её]зд|\d\s*\*|категори",
    "breakfast_required": r"завтрак|питани",
    "free_cancellation_required": r"отмен|возврат",
    "baggage_required": r"багаж|чемодан",
    "no_early_departure": r"ранн|утр|вылет",
    "no_night_arrival": r"ноч|поздн|прил[её]т",
    "max_layover_hours": r"пересад|стыков",
    "quiet_beach": r"пляж|тих|спокой",
    "city_center": r"центр",
    "min_rating": r"рейтинг|оценк",
    "pool_required": r"бассейн",
    "sauna_required": r"саун|бан|спа|spa",
    "air_conditioning_required": r"кондиционер",
    "parking_required": r"парковк|машин|авто",
    "beach_required": r"пляж|мор|берег|перв\w* лини",
    "family_room_required": r"семейн|для семьи|с детьми",
}
QUESTIONS = {
    "request": "Какую поездку нужно подобрать или изменить?",
    "origin_city": "Из какого города планируется вылет?",
    "destination": "Куда планируется поездка?",
    "start_date": "Какова точная дата вылета?",
    "end_date": "Какова точная дата возвращения?",
    "traveler_ids": "Уточните ID участников, которых нужно добавить или убрать.",
}


class Turn(TypedDict):
    query: str
    group_id: NotRequired[str]


class TripMemory(TypedDict):
    group_id: str
    changes: dict
    constraints: dict
    tour_requested: bool
    answer: dict


class AgentState(TypedDict, total=False):
    turn: Turn
    trace_id: str
    intent: dict
    trip: TripMemory
    answer: dict
    steps: list
    spent_tokens: int
    intent_parse_failed: bool


class TurnWork(TypedDict, total=False):
    group_id: str | None
    previous_trip: TripMemory | None
    model_input: str
    group: dict
    changes: dict
    effective: dict
    baseline_risk: bool
    catalog: dict
    eligible_catalog: dict
    merged_constraints: dict
    rule_query: str
    sources: list[dict]
    context: str
    draft: str
    rag_answer: dict
    rag_status: str


class WorkflowState(AgentState, total=False):
    work: TurnWork


class Trace:
    def __init__(self, steps: list | None = None):
        self.steps = list(steps or [])
        self._started = time.perf_counter()

    def step(self, name: str, **details) -> list:
        now = time.perf_counter()
        self.steps.append({
            "step": name,
            "duration_ms": round((now - self._started) * 1000, 1),
            **{key: value for key, value in details.items() if value is not None},
        })
        self._started = now
        return list(self.steps)


def _tokens(*messages) -> dict:
    usage = [message.usage_metadata for message in messages if getattr(message, "usage_metadata", None)]
    if not usage:
        return {}
    return {
        "input_tokens": sum(item["input_tokens"] for item in usage),
        "output_tokens": sum(item["output_tokens"] for item in usage),
        "cached_tokens": sum((item.get("input_token_details") or {}).get("cache_read", 0) for item in usage),
    }


def _clarify(reason: str, *questions: str) -> AgentAnswer:
    return AgentAnswer(
        outcome_type="clarification",
        decision_rationale=reason,
        clarifying_questions=list(questions),
        rule_refs=[RuleRef(BEHAVIOR, "Политика выбора исхода")],
    )


def _escalate(candidate: PlanCandidate | None = None) -> AgentAnswer:
    reason = "Требуется ручная проверка документов и ограничений участников."
    answer = _candidate_answer(candidate, "escalation") if candidate else AgentAnswer("escalation")
    answer.escalation_reason = reason
    answer.decision_rationale = (
        f"{reason} Предварительный вариант для ручной проверки. {answer.decision_rationale}"
        if candidate else reason
    )
    answer.rule_refs.append(RuleRef(BEHAVIOR, "Эскалация и ручная проверка"))
    return answer


def _candidate_answer(candidate: PlanCandidate, outcome: OutcomeType = "recommendation") -> AgentAnswer:
    return AgentAnswer(
        outcome_type=outcome,
        flight_id=candidate.flight_id,
        hotel_id=candidate.hotel_id,
        tour_id=candidate.tour_id,
        estimated_total_price=candidate.total_price_rub,
        decision_rationale="; ".join(candidate.rationale_parts),
        rule_refs=list(candidate.rule_refs),
    )


def _daytime_search(search: dict) -> dict:
    flights = [flight for flight in search["flights"] if not is_night(flight["arrival_time"])]
    flight_ids = {flight["flight_id"] for flight in flights}
    return {
        **search,
        "flights": flights,
        "trip_options": [
            option for option in search["trip_options"] if option["flight_id"] in flight_ids
        ],
        "tours": [tour for tour in search["tours"] if tour["flight_id"] in flight_ids],
    }


def _replan_note(previous: dict, answer: AgentAnswer) -> str:
    labels = {"flight_id": "рейс", "hotel_id": "отель", "tour_id": "тур", "estimated_total_price": "цена, ₽"}
    current = answer.to_dict()
    changes = [
        f"{label} {previous[key]} → {current[key]}" for key, label in labels.items()
        if previous.get(key) is not None and current[key] is not None and previous[key] != current[key]
    ]
    return "Изменения: " + ", ".join(changes) + "." if changes else ""


def _rule_query(query: str, effective: dict, constraints: Constraints) -> str:
    terms = [query, effective.get("destination", "")]
    flags = {
        "direct_only": "прямой рейс без пересадок",
        "breakfast_required": "завтрак",
        "free_cancellation_required": "бесплатная отмена",
        "baggage_required": "багаж",
        "no_early_departure": "ранний вылет",
        "no_night_arrival": "ночной прилёт",
    }
    terms += [phrase for field_name, phrase in flags.items() if getattr(constraints, field_name)]
    if constraints.min_stars:
        terms.append(f"{constraints.min_stars} звёзд отель")
    return " ".join(term for term in terms if term).strip()


OUTCOMES = {"info", "recommendation", "clarification", "escalation", "rejection"}


def _enforce_contract(answer: dict) -> dict:
    """Гарантия формы: невалидный ответ становится честным отказом, а не мусором."""
    outcome = answer.get("outcome_type")
    if outcome not in OUTCOMES:
        fallback = _escalate()
        fallback.escalation_reason = "Некорректный тип исхода."
        return fallback.to_dict()
    if outcome == "recommendation":
        has_offer = answer.get("flight_id") and answer.get("hotel_id")
        price_ok = isinstance(answer.get("estimated_total_price"), int)
        if not has_offer or not price_ok:
            fallback = _clarify("Подходящий вариант не подтверждён.",
                                "Уточните бюджет или ограничения поездки.")
            return fallback.to_dict()
    else:
        if (outcome == "escalation" and answer.get("flight_id") and answer.get("hotel_id")
                and isinstance(answer.get("estimated_total_price"), int)):
            answer["preliminary_offer"] = {
                key: answer.get(key)
                for key in ("flight_id", "hotel_id", "tour_id", "estimated_total_price")
            }
        answer["flight_id"] = None
        answer["hotel_id"] = None
        answer["tour_id"] = None if outcome != "escalation" else answer.get("tour_id")
        answer["estimated_total_price"] = None
    answer.setdefault("clarifying_questions", [])
    answer.setdefault("rule_refs", [])
    return answer


IDENTIFIER = re.compile(r"\b[A-Z]{2}-\d+\b")
AMOUNT = re.compile(r"\b\d{4,}\b")


def _ungrounded(text: str, entries: list[dict]) -> list[str]:
    """Что в тексте модели не подтверждено источниками: ID и крупные суммы."""
    sources = " ".join(entry.get("text") or "" for entry in entries)
    found = [token for token in IDENTIFIER.findall(text) if token not in sources]
    found += [token for token in AMOUNT.findall(text) if token not in sources]
    return found


def _ground_refs(answer: AgentAnswer, entries: list[dict]) -> None:
    grounded = [
        RuleRef(entry["source"], entry.get("section") or "", entry.get("document_id"))
        for entry in entries if entry.get("source")
    ]
    if not grounded:
        return
    seen = {(ref.source, ref.section) for ref in grounded}
    answer.rule_refs = grounded + [
        ref for ref in answer.rule_refs if (ref.source, ref.section) not in seen
    ]


def _package_price_policy(query: str, entries: list[dict]) -> str | None:
    query = query.casefold()
    if not (re.search(r"\b(?:пакет|тур)\w*\b", query)
            and re.search(r"\b(?:отдельн|раздельн|выгод|дорог|дороже|надбав|предпочт|приоритет)\w*\b|10\s*%", query)):
        return None
    source = next((entry for entry in entries if entry.get("document_id") == "04_package_tours_01"), None)
    if source is None:
        return None
    return (
        "Пакет с перелётом, отелем и трансфером рассматривается как приоритетный, если надбавка "
        f"к раздельной покупке не превышает {TOUR_PREMIUM_MAX:.0%} и соблюдены требования поездки. "
        "При большей надбавке пакет не получает приоритет по цене. "
        f"[{source['rank']}]"
    )



async def _search_rules(tools, query: str, trace: Trace) -> list[dict]:
    try:
        rows = await tools.qdrant_find(query)
        entries = [e for e in rows if isinstance(e, dict) and e.get("source")
                   and isinstance(e.get("text"), str) and e["text"].strip()]
    except Exception as exc:
        logger.warning("Rule search unavailable (%s)", type(exc).__name__)
        trace.step("rule_search_failed", error=type(exc).__name__)
        return []
    mode = getattr(tools, "rag_mode", "qdrant")
    trace.step("qdrant-find" if mode in ("qdrant", "hybrid") else "local-search",
               mode=mode, returned=len(entries))
    return entries


def build_graph(model, tools: ToolClients, *, checkpointer=None, intent_model=None, rag_dialog=True):
    parser = PydanticOutputParser(pydantic_object=ParsedIntent)

    def prepare_input(state: WorkflowState) -> dict:
        turn = state["turn"]
        trace_id = uuid4().hex
        trace = Trace([{"step": "parse", "duration_ms": 0.0}])
        spent = state.get("spent_tokens", 0)
        if spent >= SESSION_TOKEN_LIMIT:
            answer = _escalate()
            answer.escalation_reason = "Лимит токенов диалога исчерпан."
            return {
                "trace_id": trace_id,
                "intent": None,
                "answer": answer.to_dict(),
                "steps": trace.step("session_limit", spent_tokens=spent),
            }
        explicit_group = re.search(r"\bG-\d+\b", turn["query"], flags=re.IGNORECASE)
        group_id = turn.get("group_id") or (explicit_group[0].upper() if explicit_group else None)
        trip = state.get("trip")
        if trip and group_id not in (None, trip["group_id"]):
            trip = None
        context = {k: trip[k] for k in ("group_id", "changes", "constraints")} if trip else {}
        payload = json.dumps({
            "запрос": turn["query"], "группа": group_id, "контекст": context,
        }, ensure_ascii=False)
        return {
            "trace_id": trace_id,
            "answer": {},
            "steps": trace.steps,
            "work": {"group_id": group_id, "previous_trip": trip, "model_input": payload},
        }

    async def parse(state: WorkflowState) -> dict:
        turn = state["turn"]
        work = state["work"]
        group_id = work["group_id"]
        trip = work["previous_trip"]
        payload = work["model_input"]
        trace = Trace(state["steps"])
        spent = state.get("spent_tokens", 0)
        parsed = None
        calls = []
        if intent_model is not None:
            structured = await intent_model.ainvoke([("system", PARSE_PROMPT), ("human", payload)])
            parsed = structured["parsed"]
            calls.append(structured["raw"])
        if parsed is None:
            message = await model.ainvoke([
                ("system", f"{PARSE_PROMPT}\n{parser.get_format_instructions()}"), ("human", payload),
            ])
            calls.append(message)
            try:
                parsed = parser.invoke(message)
            except OutputParserException:
                trace.step("parse_failed", **_tokens(*calls))
                return {
                    "intent": Intent(missing=["request"]).to_dict(),
                    "steps": trace.steps,
                    "spent_tokens": spent + sum(_tokens(*calls).values()),
                    "intent_parse_failed": True,
                }

        query = turn["query"].casefold()
        continuation = parsed.intent_type in ("replan", "confirm")
        if continuation and not group_id and trip:
            group_id = trip["group_id"]
        previous = trip if continuation and trip and trip["group_id"] == group_id else None
        changes = dict(previous["changes"]) if previous else {}
        new_changes = parsed.changes.model_dump(mode="json", exclude_none=True)
        if destination := new_changes.get("destination"):
            resolved = destination_code(destination.strip())
            new_changes["destination"] = resolved or destination.strip().upper()
        explicit_ids = set(re.findall(r"\bT-\d+\b", turn["query"], flags=re.IGNORECASE))
        explicit_ids = {traveler_id.upper() for traveler_id in explicit_ids}
        missing = list(parsed.missing)
        for key in ("traveler_ids", "add_traveler_ids", "remove_traveler_ids"):
            if key in new_changes:
                ids = [traveler_id.upper() for traveler_id in new_changes.pop(key)]
                if ids and set(ids) <= explicit_ids:
                    new_changes[key] = ids
                elif ids and continuation and "traveler_ids" not in missing:
                    missing.append("traveler_ids")
        if "add_traveler_ids" in new_changes or "remove_traveler_ids" in new_changes:
            new_changes.pop("traveler_ids", None)
        use_group_dates = re.search(r"дат\w* групп|те же дат|эти дат|дат\w* из профил", query)
        if group_id and use_group_dates:
            new_changes.pop("start_date", None)
            new_changes.pop("end_date", None)
        use_known_start = "nights" in new_changes and not re.search(r"друг\w* дат|перен[ео]с", query)
        if group_id and (use_group_dates or use_known_start):
            missing = [key for key in missing if key not in ("start_date", "end_date")]
        delta = new_changes.pop("budget_delta_rub", None)
        if delta and "budget_rub" not in new_changes:
            if "budget_rub" in changes:
                new_changes["budget_rub"] = changes["budget_rub"] + delta
            else:
                new_changes["budget_delta_rub"] = delta
        changes.update(new_changes)
        constraints = dict(previous["constraints"]) if previous else {}
        parsed_constraints = {
            key: value for key, value in parsed.constraints.model_dump(exclude_unset=True, exclude_none=True).items()
            if key in CONSTRAINT_TERMS and re.search(CONSTRAINT_TERMS[key], query)
        }
        if parsed_constraints.get("max_layover_hours") == 0:
            parsed_constraints.pop("max_layover_hours")
        if re.search(r"вылет\w* (?:с|не раньше) 0?7[:.]00", query):
            parsed_constraints["no_early_departure"] = True
        constraints.update(parsed_constraints)
        tour_requested = parsed.tour_requested
        if tour_requested is None:
            tour_requested = previous["tour_requested"] if previous else False
        if re.search(r"оформ\w* (?:тур|пакет)", query):
            tour_requested = True
        intent = Intent(
            **parsed.model_dump(exclude={"changes", "constraints", "group_id", "tour_requested", "missing", "immutable"}),
            group_id=group_id,
            changes=changes,
            constraints=Constraints(**constraints),
            missing=missing,
            immutable=parsed.immutable or bool(re.search(r"\b(?:с|по) (?:текущ|действующ)\w* требован", query)),
            tour_requested=tour_requested,
        )
        trace.step("intent", intent_type=intent.intent_type, group_id=intent.group_id,
                   model_calls=len(calls), **_tokens(*calls))
        return {
            "intent": intent.to_dict(),
            "steps": trace.steps,
            "spent_tokens": spent + sum(_tokens(*calls).values()),
            "intent_parse_failed": False,
        }

    def route(state: AgentState) -> str:
        intent = state.get("intent")
        if state.get("answer") or intent is None:
            return "finish"
        if intent["intent_type"] == "info" and not intent["risk_mention"]:
            return "knowledge"
        if not intent["group_id"]:
            return "without_group"
        return "plan"

    def without_group(state: AgentState) -> dict:
        steps = list(state.get("steps", []))
        intent = state["intent"]
        if intent["risk_mention"]:
            return {"answer": _escalate().to_dict(), "steps": steps}
        questions = [QUESTIONS[key] for key in intent["missing"]] or ["Какая группа, направление и точные даты?"]
        answer = _clarify("Нужны данные для подбора.", *questions)
        return {"answer": answer.to_dict(), "steps": steps}

    async def retrieve_knowledge(state: WorkflowState) -> dict:
        trace = Trace(state.get("steps"))
        query = state["turn"]["query"]
        if isinstance(getattr(tools, "rag_mode", None), str):
            return {"work": {**state["work"], "rule_query": query}, "steps": trace.steps}
        entries = await _search_rules(tools, query, trace)
        context = format_context(entries)
        if not context:
            answer = AgentAnswer("info", decision_rationale=NO_ANSWER)
            return {"answer": answer.to_dict(), "steps": trace.steps}
        return {
            "steps": trace.steps,
            "work": {**state["work"], "rule_query": query, "sources": entries, "context": context},
        }

    async def draft_knowledge(state: WorkflowState) -> dict:
        trace = Trace(state["steps"])
        query = state["turn"]["query"]
        work = state["work"]
        if isinstance(getattr(tools, "rag_mode", None), str):
            spent = state.get("spent_tokens", 0)
            async def generate(question, context, prompt=INFO_PROMPT):
                nonlocal spent
                if spent >= SESSION_TOKEN_LIMIT:
                    trace.step("session_limit", spent_tokens=spent)
                    return ""
                started = time.perf_counter()
                response = await model.ainvoke([
                    ("system", prompt),
                    ("human", json.dumps({"вопрос": question, "выдержки": context}, ensure_ascii=False)),
                ])
                usage = _tokens(response)
                trace.step("answer", model_ms=round((time.perf_counter() - started) * 1000, 1), **usage)
                spent += sum(usage.values())
                return response.text or ""

            async def search(question):
                return await _search_rules(tools, question, trace)

            index = tools.clause_index if isinstance(tools, ToolClients) else None
            if index and rag_dialog:
                answer, status = await answer_dialog(
                    query, search, generate, lambda q: asyncio.to_thread(index.rank, q), index.entries)
            elif index:
                answer, status = await answer_with_support(
                    query, search, generate, lambda q: asyncio.to_thread(index.rank, q))
            else:
                answer, status = await answer_question(query, search, generate)
            return {"steps": trace.steps, "spent_tokens": spent,
                    "work": {**work, "rag_answer": answer.to_dict(), "rag_status": status}}
        if text := _package_price_policy(query, work["sources"]):
            return {"steps": trace.step("package_policy"), "work": {**work, "draft": text}}
        payload = {"вопрос": query, "выдержки": work["context"]}
        response = await model.ainvoke([
            ("system", INFO_PROMPT),
            ("human", json.dumps(payload, ensure_ascii=False)),
        ])
        usage = _tokens(response)
        return {
            "steps": trace.step("answer", **usage),
            "spent_tokens": state.get("spent_tokens", 0) + sum(usage.values()),
            "work": {**state["work"], "draft": response.text or ""},
        }

    def verify_knowledge(state: WorkflowState) -> dict:
        trace = Trace(state["steps"])
        if "rag_answer" in state["work"]:
            return {"answer": state["work"]["rag_answer"],
                    "steps": trace.step("grounding", status=state["work"]["rag_status"])}
        text = state["work"]["draft"]
        entries = state["work"]["sources"]
        invented = _ungrounded(text, entries)
        if invented:
            trace.step("grounding_failed", tokens=len(invented))
            answer = _clarify(
                "В найденных правилах нет подтверждения части ответа.",
                "Уточните вопрос: нужны только сведения из базы правил.",
            )
        else:
            trace.step("verify_sources", sources=len(entries))
            answer = AgentAnswer(
                "info", decision_rationale=text or "В базе правил не нашлось ответа.",
                rule_refs=[
                    RuleRef(entry["source"], entry.get("section") or "", entry.get("document_id"))
                    for entry in entries if entry.get("source")
                ],
            )
        return {"answer": answer.to_dict(), "steps": trace.steps}

    async def get_group(state: WorkflowState) -> dict:
        intent = state["intent"]
        trace = Trace(state.get("steps"))
        group_id = intent["group_id"]
        try:
            group = await tools.get_group(group_id)
        except (ValueError, RuntimeError) as exc:
            if "Unknown group_id:" not in str(exc):
                raise
            answer = _escalate() if intent["risk_mention"] else _clarify(
                "Группа не найдена.", "Уточните ID группы."
            )
            return {"answer": answer.to_dict(), "steps": trace.step("get_group", found=False)}
        return {
            "steps": trace.step("get_group", group_id=group_id),
            "work": {**state["work"], "group": group},
        }

    def prepare_request(state: WorkflowState) -> dict:
        intent = state["intent"]
        trace = Trace(state["steps"])
        group = state["work"]["group"]
        changes = dict(intent["changes"])
        delta = changes.pop("budget_delta_rub", None)
        if delta is not None:
            changes["budget_rub"] = group["budget_rub"] + delta
        added = changes.pop("add_traveler_ids", None)
        removed = changes.pop("remove_traveler_ids", None)
        if added or removed:
            members = changes.get("traveler_ids", [member["traveler_id"] for member in group["members"]])
            changes["traveler_ids"] = [
                traveler_id for traveler_id in dict.fromkeys(members + (added or []))
                if traveler_id not in (removed or [])
            ]
        nights = changes.pop("nights", None)
        missing = list(intent["missing"])
        start_date = changes.get("start_date", group.get("start_date"))
        if nights is not None and start_date:
            try:
                changes["end_date"] = (date.fromisoformat(start_date) + timedelta(days=nights)).isoformat()
            except OverflowError:
                missing.append("end_date")
        effective = group | changes
        baseline_risk = intent["risk_mention"] or has_risk(group["members"])
        if missing or not all(effective.get(key) for key in ("start_date", "end_date", "destination")):
            questions = [QUESTIONS[key] for key in missing] or ["Уточните направление и точные даты поездки."]
            answer = _escalate() if baseline_risk else _clarify("Для подбора не хватает данных.", *questions)
            return {"answer": answer.to_dict(), "steps": trace.step("need_more_data", missing=missing or None)}
        return {
            "steps": trace.step("prepare_request", destination=effective["destination"],
                                budget_rub=effective.get("budget_rub")),
            "work": {
                **state["work"], "changes": changes, "effective": effective, "baseline_risk": baseline_risk,
            },
        }

    async def search_catalog(state: WorkflowState) -> dict:
        trace = Trace(state["steps"])
        work = state["work"]
        try:
            search = await tools.search_options(state["intent"]["group_id"], work["changes"])
        except (ValueError, RuntimeError) as exc:
            input_errors = ("Unknown traveler_id:", "Unsupported destination:", "budget_rub must",
                            "end_date must", "start_date and end_date must", "must be a nonempty string",
                            "must be a nonempty list of unique IDs")
            if not any(error in str(exc) for error in input_errors):
                raise
            answer = _escalate() if work["baseline_risk"] else _clarify(
                "Не все параметры поездки подходят для поиска.", "Уточните направление, даты, бюджет и состав группы."
            )
            return {"answer": answer.to_dict(), "steps": trace.step("search_options", ok=False)}
        return {
            "steps": trace.step("search_options", options=len(search["trip_options"])),
            "work": {**work, "catalog": search},
        }

    async def retrieve_plan_rules(state: WorkflowState) -> dict:
        trace = Trace(state["steps"])
        work = state["work"]
        constraints = Constraints(**state["intent"]["constraints"])
        query = _rule_query(state["turn"]["query"], work["effective"], constraints)
        entries = await _search_rules(tools, query, trace)
        return {
            "steps": trace.steps,
            "work": {**work, "rule_query": query, "sources": entries},
        }

    def apply_constraints(state: WorkflowState) -> dict:
        trace = Trace(state["steps"])
        work = state["work"]
        search = work["catalog"]
        constraints = Constraints(**state["intent"]["constraints"])
        effective_search = _daytime_search(search) if constraints.no_night_arrival else search
        merged = merge_constraints(effective_search, constraints)
        return {
            "steps": trace.step("merge_constraints", options=len(effective_search["trip_options"])),
            "work": {
                **work, "eligible_catalog": effective_search, "merged_constraints": merged.to_dict(),
            },
        }

    def select_answer(state: WorkflowState) -> dict:
        intent = state["intent"]
        trace = Trace(state["steps"])
        work = state["work"]
        group_id = intent["group_id"]
        search = work["catalog"]
        merged = Constraints(**work["merged_constraints"])
        candidate = select_plan(work["eligible_catalog"], merged, tour_requested=intent["tour_requested"])
        trace.step("select_plan", selected=bool(candidate))
        previous = state.get("trip")
        if previous and previous["group_id"] != group_id:
            previous = None

        if intent["risk_mention"] or has_risk(search["travelers"]):
            answer = _escalate(None if intent["intent_type"] == "confirm" else candidate)
        elif intent["intent_type"] == "confirm" and (
            not previous or previous["answer"]["outcome_type"] != "recommendation"
        ):
            answer = _clarify("В этом диалоге нет выбранного варианта.", "Какую поездку вы хотите подтвердить?")
        elif candidate:
            answer = _candidate_answer(candidate)
            if candidate.violations:
                answer.decision_rationale += ". Дневной альтернативы нет, выбран рейс с ночным прилётом."
            note = baggage_compromise(search["flights"]) if merged.baggage_required else None
            if note:
                answer.decision_rationale += ". " + note.split(", объясните", 1)[0] + "."
            if previous and intent["intent_type"] == "replan":
                detail = _replan_note(previous["answer"], answer)
                if detail:
                    answer.decision_rationale += " " + detail
        elif intent["immutable"] and not intent["delegation"] and intent["intent_type"] != "replan":
            answer = AgentAnswer(
                "rejection",
                decision_rationale="Варианта в рамках бюджета и зафиксированных требований нет.",
                rule_refs=[RuleRef(BEHAVIOR, "Политика выбора исхода")],
            )
        else:
            answer = _clarify(
                "Варианта при заданном бюджете и ограничениях нет.",
                "Согласны изменить бюджет или ослабить одно из ограничений?"
            )
        if answer.outcome_type == "recommendation":
            _ground_refs(answer, work["sources"])
        result = answer.to_dict()
        trace.step("answer", outcome=result["outcome_type"])
        return {
            "answer": result,
            "steps": trace.steps,
            "trip": {
                "group_id": group_id,
                "changes": work["changes"],
                "constraints": intent["constraints"],
                "tour_requested": intent["tour_requested"],
                "answer": result,
            },
        }

    def finish(state: WorkflowState) -> dict:
        steps = state.get("steps", [])
        trace_id = state.get("trace_id") or uuid4().hex
        answer = _enforce_contract({**state["answer"], "trace_id": trace_id})
        answer["steps"] = steps
        logger.info(
            "travel_agent trace_id=%s outcome=%s steps=%d",
            trace_id, answer["outcome_type"], len(steps),
        )
        return {"answer": answer, "work": {}}

    async def guarded(node, state: AgentState) -> dict:
        """Любой сбой узла превращается в честный ответ, не в падение прогона.

        Сбой инструмента — не вина пользователя, поэтому эскалация, а не уточнение:
        агент не должен делать вид, что вопрос решаем, если данные недоступны.
        """
        try:
            result = node(state)
            if inspect.isawaitable(result):
                result = await result
            return result
        except Exception as exc:
            logger.exception("travel_agent node failed")
            answer = _escalate()
            answer.escalation_reason = f"Внутренний сбой: {type(exc).__name__}."
            steps = list(state.get("steps") or [])
            steps.append({"step": "guard", "duration_ms": 0.0, "error": type(exc).__name__})
            return {"answer": answer.to_dict(), "steps": steps}

    def make_guarded(node):
        async def wrapped(state: WorkflowState) -> dict:
            return await guarded(node, state)
        return wrapped

    graph = StateGraph(WorkflowState, input_schema=AgentState, output_schema=AgentState)
    for node, description in (
        (prepare_input, "Подготовить реплику, память и лимит токенов"),
        (parse, "GigaChat: разобрать намерение и параметры"),
        (without_group, "Запросить данные группы или ручную проверку"),
        (get_group, "MCP SQLite: загрузить профиль группы"),
        (prepare_request, "Собрать даты, бюджет и состав"),
        (search_catalog, "MCP SQLite: найти перелёты, отели и туры"),
        (retrieve_plan_rules, "MCP Qdrant: найти источники для рекомендации"),
        (apply_constraints, "Применить условия запроса и профиля"),
        (select_answer, "Выбрать вариант и тип исхода"),
        (retrieve_knowledge, "MCP Qdrant: получить выдержки к справке"),
        (draft_knowledge, "GigaChat: ответить по выдержкам"),
        (verify_knowledge, "Проверить ID и суммы по выдержкам"),
    ):
        graph.add_node(node.__name__, make_guarded(node), metadata={"description": description})
    graph.add_node("finish", finish, metadata={"description": "Проверить форму ответа и сохранить трассу"})

    def next_or_finish(source: str, target: str) -> None:
        def advance(state: WorkflowState) -> str:
            return "finish" if state.get("answer") else target

        graph.add_conditional_edges(source, advance, [target, "finish"])

    graph.add_edge(START, "prepare_input")
    next_or_finish("prepare_input", "parse")
    graph.add_conditional_edges("parse", route, {
        "knowledge": "retrieve_knowledge", "without_group": "without_group",
        "plan": "get_group", "finish": "finish",
    })
    for source, target in (
        ("get_group", "prepare_request"),
        ("prepare_request", "search_catalog"),
        ("search_catalog", "retrieve_plan_rules"),
        ("retrieve_plan_rules", "apply_constraints"),
        ("apply_constraints", "select_answer"),
        ("retrieve_knowledge", "draft_knowledge"),
        ("draft_knowledge", "verify_knowledge"),
    ):
        next_or_finish(source, target)
    graph.add_edge("verify_knowledge", "finish")
    graph.add_edge("without_group", "finish")
    graph.add_edge("select_answer", "finish")
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())
