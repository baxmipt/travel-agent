"""Local graph regression with recorded intents, real MCP tools and no hosted model."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_core.messages import AIMessage

from travel_agent.agent.evaluate import evaluate, summarize
from travel_agent.agent.graph import build_graph
from travel_agent.agent.grounding import NO_ANSWER
from travel_agent.agent.mcp_clients import ToolClients
from travel_agent.agent.prompts import ParsedIntent
from travel_agent.bench.rag_answers import request_data
from travel_agent.bench.rag_semantic import paths
from travel_agent.db.build import build
from travel_agent.rag.corpus import ROOT
from travel_agent.rag.search import DEFAULT_MODE

FIELDS = ("outcome_type", "flight_id", "hotel_id", "tour_id", "estimated_total_price")


class RecordedModel:
    """Replay saved intents and the matching live completions for the current policy context."""

    def __init__(self, cases, archive):
        rows = {r["case_id"]: r for r in archive}
        self.by_query = {c["user_request"]: rows[c["case_id"]] for c in cases}
        report = json.loads(paths(True)[1].read_text(encoding="utf-8"))
        self.responses = {r["key"]: r["text"] for r in report["calls"]}

    async def ainvoke(self, messages):
        payload = json.loads(messages[-1][1])
        if "запрос" in payload:
            intent = self.by_query[payload["запрос"]]["intent"]
            constraints = dict(intent["constraints"])
            if constraints.pop("quiet_hotel", False):
                raise ValueError("Cannot replay active internal-only constraint")
            parsed = ParsedIntent(**dict(intent, constraints=constraints))
            return {"parsed": parsed, "raw": AIMessage(content="")}

        key, _ = request_data(payload["вопрос"], payload["выдержки"], messages[0][1])
        return AIMessage(content=self.responses[key])


class WithoutRetrieval:
    def __init__(self, tools):
        self.get_group = tools.get_group
        self.search_options = tools.search_options

    async def qdrant_find(self, query):
        return []


async def run():
    archive = json.loads((ROOT / "evidence/passport-evaluation.json").read_text(encoding="utf-8"))
    data = ROOT / "data/qa"
    cases = [json.loads(line) for line in (data / "qa.jsonl").read_text(encoding="utf-8").splitlines()]
    contexts = json.loads((data / "evaluation_context.json").read_text(encoding="utf-8"))
    model = RecordedModel(cases, archive["cases"])
    (ROOT / ".runtime").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT / ".runtime") as directory:
        db = Path(directory) / "travelers.sqlite"
        build(db)
        async with ToolClients(db, rag_mode=DEFAULT_MODE) as tools:
            # The archive contains only exp2 completions. No calls for dialogue classification.
            graph = build_graph(model, tools, intent_model=model, rag_dialog=False)
            rows = await evaluate(graph, tools, cases, contexts)
            if tools.rag_mode != DEFAULT_MODE:
                raise RuntimeError("The configured ranker was unavailable")
            empty = WithoutRetrieval(tools)
            baseline = build_graph(model, empty, intent_model=model)
            control = await evaluate(baseline, empty, cases, contexts)

    if any("error" in row for row in rows + control):
        raise RuntimeError([(r["case_id"], r["error"]) for r in rows + control if "error" in r])
    if any(s["step"] == "rule_search_failed" for r in rows for s in r["answer"]["steps"]):
        raise RuntimeError("Rule retrieval failed during replay")

    summary = summarize(rows)
    checked = []
    for row, other in zip(rows, control, strict=True):
        answer = row["answer"]
        same = all(answer.get(k) == other["answer"].get(k) for k in FIELDS)
        steps = answer["steps"]
        info = answer["outcome_type"] == "info"
        checked.append({
            "case": row["case_id"], "outcome": answer["outcome_type"],
            "same_outcome_ids_price_without_rag": same,
            "retrieval": next((s["mode"] for s in steps if "mode" in s), None),
            "mismatched_entities": [k for k, match in row["entity_matches"].items() if not match],
            **({"answer": answer["decision_rationale"],
                "sources": [r["document_id"] for r in answer["rule_refs"]],
                "answered": answer["decision_rationale"] != NO_ANSWER} if info else {}),
        })
    output = {
        "model": "recorded intents and live GigaChat responses matched by prompt, question and context",
        "mode": DEFAULT_MODE, "cases": checked,
        "summary": {k: v for k, v in summary.items() if not k.startswith(("tokens", "latency"))},
        "same_outcome_ids_price_without_rag": sum(c["same_outcome_ids_price_without_rag"] for c in checked),
    }
    path = ROOT / "evidence/rag-semantic-replay.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output["summary"], output["same_outcome_ids_price_without_rag"], flush=True)


if __name__ == "__main__":
    asyncio.run(run())
