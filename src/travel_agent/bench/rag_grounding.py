"""Paired RAG evaluation. Only --live sends questions and policy excerpts to GigaChat."""

import argparse
import asyncio
import json
import logging

from travel_agent.agent.grounding import NO_ANSWER, grounded_answer
from travel_agent.agent.prompts import INFO_PROMPT
from travel_agent.agent.qdrant import policy_context, prepare_context
from travel_agent.bench import rag_answers as baseline
from travel_agent.bench.rag_compare import digest
from travel_agent.rag.corpus import ROOT, policy_chunks, policy_entries
from travel_agent.rag.search import PolicySearch

EVIDENCE = ROOT / "evidence"
HOLDOUT = ROOT / "data/rag_eval/grounding_holdout.jsonl"
RANKS = EVIDENCE / "rag-grounding-ranks.json"
RESULT = EVIDENCE / "rag-grounding.json"
LOG = ROOT / ".runtime" / "rag-grounding.jsonl"


def new_cases():
    return [json.loads(line) for line in HOLDOUT.read_text(encoding="utf-8").splitlines()]


async def rank():
    from mcp import Client
    from travel_agent.agent.mcp_clients import knowledge_base_parameters, qdrant_find

    search = PolicySearch("hybrid")
    cases = new_cases()
    rankings = {}
    async with Client(knowledge_base_parameters(search.remote_limit)) as client:
        async def remote(query):
            hits = await qdrant_find(client, query)
            if len(hits) != search.remote_limit:
                raise RuntimeError("Missing Qdrant candidates")
            return hits

        for case in cases:
            hits = await search.search(case["question"], remote)
            rankings[case["id"]] = [h["document_id"] for h in hits]
    report = {"cases": digest(cases), "corpus": digest(search.entries), "rankings": rankings}
    RANKS.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Ranked", len(cases), "holdout cases", flush=True)


def samples():
    for case, mode, _, entries in baseline.contexts(full=True):
        yield case, mode, "grounded", entries
    entries = policy_entries(policy_chunks())
    by_id = {e["document_id"]: e for e in entries}
    cases = new_cases()
    ranks = json.loads(RANKS.read_text(encoding="utf-8"))
    if ranks["corpus"] != digest(entries) or ranks["cases"] != digest(cases):
        raise ValueError("Rerun --rank after data changes")
    for case in cases:
        case["split"] = "holdout" if case["targets"] else "holdout_negative"
        shown = [by_id[i] for i in ranks["rankings"][case["id"]]]
        for variant in ("numbered", "bullets", "grounded"):
            yield case, "hybrid", variant, shown


def prepare(question, variant, entries):
    if variant == "grounded":
        context, shown = policy_context(entries)
        prompt = INFO_PROMPT
    else:
        context, shown = prepare_context(entries)
        if variant == "bullets":
            context = baseline.without_list_numbers(context)
        prompt = baseline.INFO_PROMPT
    key, payload = baseline.request_data(question, context, prompt)
    return key if shown else None, prompt, payload, shown


def evaluate(case, mode, variant, shown, key, raw):
    if variant == "grounded":
        from travel_agent.agent.grounding import policy_answer
        answer, status = policy_answer(case["question"], raw, shown)
    else:
        answer, status = grounded_answer(raw, shown)
    return {
        "case": case["id"], "mode": mode, "variant": variant, "split": case["split"],
        "call": key, "status": status if shown else "empty_context",
        "abstained": answer.decision_rationale == NO_ANSWER,
        "answer": answer.decision_rationale,
        "sources": [entry["document_id"] for entry in shown],
    }


async def run(live):
    LOG.parent.mkdir(exist_ok=True)
    records = [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines()] if LOG.exists() else []
    if not live and not records and RESULT.exists():
        records = json.loads(RESULT.read_text(encoding="utf-8"))["calls"]
    cache = {r["key"]: r for r in records}
    spent = baseline.usage(records)["total_tokens"]
    model = baseline.live_model() if live else None
    rows, calls = [], {}
    try:
        for case, mode, variant, entries in samples():
            key, prompt, payload, shown = prepare(case["question"], variant, entries)
            if key and key not in cache:
                if not live:
                    raise RuntimeError("Incomplete local journal, use --live for new requests")
                baseline.reserve(payload, spent, len(records), prompt)
                record = await baseline.generate(model, prompt, payload, key)
                spent += record["usage"]["total_tokens"]
                baseline.checkpoint(record, LOG)
                records.append(record)
                cache[key] = record
                if len(records) % 25 == 0:
                    print("Calls", len(records), "tokens", spent, case["id"], mode, flush=True)
            if key:
                calls[key] = cache[key]
            raw = cache[key]["text"] if key else ""
            rows.append(evaluate(case, mode, variant, shown, key, raw))
    finally:
        if model:
            await model._client.aclose()
    result = {
        "model": baseline.MODEL, "temperature": 0.01, "max_tokens": baseline.OUTPUT_LIMIT,
        "prompt": INFO_PROMPT, "usage": baseline.usage(calls.values()),
        "calls": list(calls.values()), "rows": rows,
    }
    RESULT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(len(rows), "rows", len(calls), "unique calls", result["usage"], "journal tokens", spent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--rank", action="store_true", help="Rank the new questions using local Qdrant MCP")
    action.add_argument("--live", action="store_true", help="Send questions and policy excerpts to GigaChat")
    args = parser.parse_args()
    if args.live:
        logging.disable(logging.CRITICAL)
    try:
        asyncio.run(rank() if args.rank else run(args.live))
    except Exception as exc:
        if not args.live:
            raise
        print("Live evaluation failed", type(exc).__name__, getattr(exc, "status_code", None))
        raise SystemExit(1) from None
