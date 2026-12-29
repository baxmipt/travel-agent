import argparse
import asyncio
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

from travel_agent.agent.rules import is_night, merge_constraints, pair_violations
from travel_agent.agent.runtime import MissingCredentials, open_agent, run_turn
from travel_agent.agent.schemas import Constraints

ENTITY_FIELDS = ("flight_id", "hotel_id", "tour_id")
TOKEN_KEYS = ("input_tokens", "output_tokens", "cached_tokens")


async def audit_recommendation(state, tools, context):
    answer = state["answer"]
    if answer["outcome_type"] != "recommendation":
        return None

    trip = state["trip"]
    changes = trip["changes"]
    search = await tools.search_options(trip["group_id"], changes)
    request = search["request"]
    constraints = merge_constraints(search, Constraints(**(trip["constraints"] | context.get("constraints", {}))))
    budget = context.get("budget_rub", request["budget_rub"])
    flight_id, hotel_id, tour_id = (answer[key] for key in ENTITY_FIELDS)
    matched = next((row for row in search["tours" if tour_id else "trip_options"]
                    if row["flight_id"] == flight_id and row["hotel_id"] == hotel_id
                    and row.get("tour_id") == tour_id), None)
    if matched is None or matched["total_price_rub"] is None:
        return {
            "budget_rub": budget, "within_budget": None,
            "price_matches": False, "violations": ["unavailable_offer"],
        }

    price = matched["total_price_rub"]
    flight = next(row for row in search["flights"] if row["flight_id"] == flight_id)
    hotel = next(row for row in search["hotels"] if row["hotel_id"] == hotel_id)
    violations = pair_violations(flight, hotel, constraints, price, budget)
    if constraints.no_night_arrival and is_night(flight["arrival_time"]):
        violations.append("night_arrival")
    price_matches = price == answer["estimated_total_price"]
    if not price_matches:
        violations.append("price_mismatch")
    if budget != request["budget_rub"]:
        violations.append("budget_context_mismatch")
    if "allowed_pairs" in context and [flight_id, hotel_id] not in context["allowed_pairs"]:
        violations.append("sql_oracle")
    return {
        "budget_rub": budget, "within_budget": price <= budget,
        "price_matches": price_matches, "violations": violations,
    }


async def evaluate(graph, tools, cases, contexts):
    rows = []
    for case in cases:
        case_id = case["case_id"]
        category = case["category"]
        context = contexts.get(case_id, {})
        group_id = case["group_id"]
        row = {
            "case_id": case_id,
            "category": category,
            "expected_outcome": case["expected_outcome_type"],
            "expected_entities": case["expected_entities"],
            "context": context,
        }
        try:
            if initial := context.get("initial_changes"):
                await graph.aupdate_state({"configurable": {"thread_id": case_id}}, {"trip": {
                    "group_id": group_id, "changes": initial, "constraints": {},
                    "tour_requested": False, "answer": {"outcome_type": "clarification"},
                }}, as_node="finish")
            start = perf_counter()
            state = await run_turn(graph, case["user_request"], group_id, case_id)
            row["latency_ms"] = round((perf_counter() - start) * 1000)
            answer = state["answer"]
            row["answer"] = answer
            row["tokens"] = {key: sum(step.get(key, 0) for step in answer["steps"]) for key in TOKEN_KEYS}
            row["intent_parse_failed"] = state.get("intent_parse_failed", False)
            row["intent"] = state.get("intent")
            if answer["steps"][-1]["step"] == "guard":
                row["error"] = answer["steps"][-1]["error"]
            row["outcome_match"] = answer["outcome_type"] == row["expected_outcome"]
            offer = answer.get("preliminary_offer") or answer
            row["entity_matches"] = {
                key: offer.get(key) == value for key, value in row["expected_entities"].items()
            }
            row["audit"] = await audit_recommendation(state, tools, context)
        except Exception as exc:
            row["error"] = type(exc).__name__
        rows.append(row)
    return rows


def summarize(rows):
    def ratio(values):
        return {"passed": sum(values), "checked": len(values)}

    answers = [row for row in rows if "answer" in row and "error" not in row]
    audits = [
        row.get("audit") or {}
        for row in rows if (row.get("answer") or {}).get("outcome_type") == "recommendation"
    ]
    entity_matches = [
        {key: "error" not in row and row.get("entity_matches", {}).get(key, False)
         for key in row["expected_entities"]}
        for row in rows
    ]
    return {
        "cases": len(rows),
        "errors": sum("error" in row for row in rows),
        "intent_parse_failures": sum(row.get("intent_parse_failed", False) for row in rows),
        "outcome": ratio(["error" not in row and row.get("outcome_match", False) for row in rows]),
        "entities_exact": ratio([all(matches.values()) for matches in entity_matches if matches]),
        "entities": {key: ratio([matches[key] for matches in entity_matches if key in matches])
                     for key in ENTITY_FIELDS},
        "within_budget": ratio([audit.get("within_budget") is True for audit in audits]),
        "price_matches": ratio([audit.get("price_matches") is True for audit in audits]),
        "constraints": ratio([audit.get("violations") == [] for audit in audits]),
        "latency_median_ms": median(row["latency_ms"] for row in answers) if answers else None,
        "tokens_total": {key: sum(row["tokens"][key] for row in answers) for key in TOKEN_KEYS},
        "tokens_median": {key: median(row["tokens"][key] for row in answers) if answers else None
                          for key in TOKEN_KEYS},
    }


async def run(args):
    cases = [json.loads(line) for line in args.qa.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.case:
        cases = [case for case in cases if case["case_id"] in args.case]
        unknown = set(args.case) - {case["case_id"] for case in cases}
        if unknown:
            raise ValueError("Не найдены кейсы: " + ", ".join(sorted(unknown)))
    if not cases:
        raise ValueError("В наборе нет кейсов.")
    contexts = json.loads(args.context.read_text(encoding="utf-8"))
    async with open_agent() as (graph, tools):
        rows = await evaluate(graph, tools, cases, contexts)
    categories = sorted({row["category"] for row in rows})
    report = {
        "model": os.environ.get("GIGACHAT_MODEL") or "GigaChat-2",
        "total": summarize(rows),
        "categories": {category: summarize([row for row in rows if row["category"] == category])
                       for category in categories},
        "cases": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["total"], ensure_ascii=False, indent=2))
    print(f"Отчёт: {args.output}")
    return 1 if report["total"]["errors"] else 0


def main():
    parser = argparse.ArgumentParser(description="Сквозная оценка агента-планировщика")
    parser.add_argument("--qa", type=Path, default=Path("data/qa/qa.jsonl"))
    parser.add_argument("--context", type=Path, default=Path("data/qa/evaluation_context.json"))
    parser.add_argument("--case", action="append", help="ID для выборочного прогона, например Q-003")
    parser.add_argument("--output", type=Path, default=Path(".runtime/evaluation.json"))
    args = parser.parse_args()
    try:
        raise SystemExit(asyncio.run(run(args)))
    except (MissingCredentials, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    except KeyboardInterrupt:
        parser.exit(130)


if __name__ == "__main__":
    main()
