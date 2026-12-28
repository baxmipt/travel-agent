"""Paired information retrieval and generation, with identical inputs billed once."""

import argparse
import asyncio
import json
import logging

from travel_agent.agent.compound import answer_question, parts
from travel_agent.agent.grounding import NO_ANSWER, policy_answer
from travel_agent.agent.prompts import INFO_PROMPT
from travel_agent.agent.qdrant import policy_context
from travel_agent.bench import rag_answers as api
from travel_agent.bench.rag_compare import digest
from travel_agent.bench.rag_grounding import EVIDENCE, samples
from travel_agent.rag.corpus import ROOT, policy_chunks, policy_entries
from travel_agent.rag.search import PolicySearch

RANKS = EVIDENCE / "rag-compound-ranks.json"
RESULT = EVIDENCE / "rag-compound.json"
LOG = ROOT / ".runtime" / "rag-compound.jsonl"
EXTRA = ROOT / "data/rag_eval/compound.jsonl"
CHECK = ROOT / "data/rag_eval/compound_check.jsonl"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def cases():
    for case, mode, variant, entries in samples():
        if variant == "grounded":
            yield case, mode, [e["document_id"] for e in entries]
    for line in EXTRA.read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        case["split"] = "mixed" if case.get("missing") else "compound"
        yield case, "hybrid", None
    for line in CHECK.read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        case["split"] = "check_mixed" if case.get("missing") else "check"
        yield case, "hybrid", None


def questions(case):
    q = case["question"]
    fields = parts(q)
    return [q] + ([p.search for p in fields] if len(fields) > 1 else [])


async def rank():
    from mcp import Client
    from travel_agent.agent.mcp_clients import knowledge_base_parameters, qdrant_find

    inputs = list(cases())
    ranks = {}
    for mode in ("hybrid", "bm25", "bm25_e5", "qdrant"):
        search = PolicySearch(mode)
        table = ranks[mode] = {}

        async def collect(remote=None):
            for case, current, previous in inputs:
                if mode != current:
                    continue
                for index, query in enumerate(questions(case)):
                    if query in table:
                        continue
                    if index == 0 and previous is not None:
                        table[query] = previous
                    else:
                        hits = await search.search(query, remote)
                        table[query] = [e["document_id"] for e in hits]

        if not search.remote_limit:
            await collect()
        else:
            async with Client(knowledge_base_parameters(search.remote_limit)) as client:
                async def remote(query):
                    entries = await qdrant_find(client, query)
                    if len(entries) != search.remote_limit:
                        raise ValueError("Incomplete Qdrant result")
                    return entries
                await collect(remote)
        print(mode, len(table), flush=True)
    write(RANKS, {"corpus": digest(search.entries), "cases": digest(inputs), "rankings": ranks})


async def compare(complete):
    entries = policy_entries(policy_chunks())
    by_id = {e["document_id"]: e for e in entries}
    inputs = list(cases())
    ranks = read(RANKS)
    if ranks["corpus"] != digest(entries) or ranks["cases"] != digest(inputs):
        raise ValueError("Stale rankings. Rebuild with --rank")
    rows = []
    for case, mode, previous in inputs:
        table = ranks["rankings"][mode]
        query = case["question"]
        if previous is not None and table[query] != previous:
            raise ValueError("Original ranking changed")

        async def search(text):
            return [by_id[i] for i in table[text]]

        async def generate(text, context):
            key, payload = api.request_data(text, context, INFO_PROMPT)
            calls.append(key)
            return await complete(key, payload)

        for variant in ("baseline", "compound"):
            calls = []
            if variant == "baseline":
                context, shown = policy_context(await search(query))
                raw = await generate(query, context) if context else ""
                answer, status = policy_answer(query, raw, shown)
            else:
                answer, status = await answer_question(query, search, generate)
            rows.append({
                "case": case["id"], "split": case["split"], "mode": mode, "variant": variant,
                "calls": calls, "status": status, "abstained": answer.decision_rationale == NO_ANSWER,
                "answer": answer.decision_rationale,
                "sources": [ref.document_id for ref in answer.rule_refs],
            })
    return rows


async def run(live):
    LOG.parent.mkdir(exist_ok=True)
    records = [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines()] if LOG.exists() else []
    if not live and not records:
        report = read(RESULT)
        records = report["calls"] + report.get("superseded", [])
    cache = {r["key"]: r for r in records}
    used = {}
    spent = api.usage(records)["total_tokens"]
    model = api.live_model() if live else None

    async def complete(key, payload):
        nonlocal spent
        if key not in cache:
            if not live:
                raise ValueError("Missing completion. Generation requires --live")
            api.reserve(payload, spent, len(records), INFO_PROMPT)
            record = await api.generate(model, INFO_PROMPT, payload, key)
            api.checkpoint(record, LOG)
            cache[key] = record
            records.append(record)
            spent += record["usage"]["total_tokens"]
            if len(records) % 25 == 0:
                print(len(records), "calls", spent, "tokens", flush=True)
        used[key] = cache[key]
        return used[key]["text"]

    try:
        rows = await compare(complete)
    finally:
        if model:
            await model._client.aclose()
    write(RESULT, {
        "model": api.MODEL, "temperature": 0.01, "max_tokens": api.OUTPUT_LIMIT,
        "prompt": INFO_PROMPT, "usage": api.usage(used.values()), "calls": list(used.values()),
        "superseded": [record for record in records if record["key"] not in used],
        "journal_usage": api.usage(records),
        "ranks": digest(read(RANKS)), "rows": rows,
    })
    print(len(rows), "rows", len(used), "unique calls", api.usage(used.values()), "journal tokens", spent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--rank", action="store_true", help="Run local retrieval for new searches")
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
