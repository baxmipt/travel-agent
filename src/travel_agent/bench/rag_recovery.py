"""Paired hybrid evaluation. Only --live sends questions and policy excerpts to GigaChat."""

import argparse
import asyncio
import json
import logging

from travel_agent.agent.compound import answer_question, parts
from travel_agent.agent.grounding import NO_ANSWER
from travel_agent.agent.prompts import INFO_PROMPT, RECHECK_PROMPT
from travel_agent.bench import rag_answers as api
from travel_agent.bench.rag_compare import digest
from travel_agent.bench.rag_compound import EVIDENCE, ROOT, cases, questions, read, write
from travel_agent.rag.clauses import ClauseIndex
from travel_agent.rag.corpus import policy_chunks, policy_entries
from travel_agent.rag.search import PolicySearch

EVAL = ROOT / "data/rag_eval"
RANKS = EVIDENCE / "rag-recovery-ranks.json"
RESULT = EVIDENCE / "rag-recovery.json"
LOG = ROOT / ".runtime/rag-recovery.jsonl"
LABELS = "3e8dd6ba78d199accabaca2ff415d759d29946cb4d7659a57ec1216fb49415bd"


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def inputs():
    gold, blind = lines(EVAL / "clauses.jsonl"), lines(EVAL / "blind.jsonl")
    if digest(gold + blind) != LABELS:
        raise ValueError("Check frozen evaluation labels")
    expected = {c["id"]: c["required"] for c in gold}
    old = [dict(c, required=expected.get(c["id"], [])) for c, m, _ in cases() if m == "hybrid"]
    return old + [dict(c, split="blind") for c in blind]


def version():
    base = ROOT / "src/travel_agent"
    files = ("agent/compound.py", "agent/grounding.py", "agent/prompts.py", "agent/qdrant.py",
             "rag/clauses.py", "rag/embeddings.py", "rag/retrieval.py", "rag/search.py")
    return digest([(base / f).read_text(encoding="utf-8") for f in files])


async def rank():
    from mcp import Client
    from travel_agent.agent.mcp_clients import knowledge_base_parameters, qdrant_find

    search = PolicySearch("hybrid")
    index = ClauseIndex(search.entries)
    table, clauses = {}, {}
    samples = inputs()
    async with Client(knowledge_base_parameters(search.remote_limit)) as client:
        async def remote(query):
            entries = await qdrant_find(client, query)
            if len(entries) != search.remote_limit:
                raise ValueError("Missing Qdrant candidates")
            return entries

        for case in samples:
            for query in questions(case):
                if query not in table:
                    hits = await search.search(query, remote)
                    table[query] = [e["document_id"] for e in hits]
    for case in samples:
        query = case["question"]
        if len(parts(query)) > 1:
            continue
        hits = index.rank(query)
        if index._unavailable:
            raise RuntimeError("The live comparison requires cached E5 weights")
        clauses[query] = [[e["document_id"], e["text"].splitlines()] for e in hits]
    write(RANKS, {"corpus": digest(search.entries), "samples": digest(samples),
                  "code": version(), "sections": table, "clauses": clauses})
    print(len(samples), "cases", len(table), "section searches", len(clauses), "clause rankings")


async def compare(complete, *, pilot=False):
    ranks = read(RANKS)
    samples = inputs()
    entries = policy_entries(policy_chunks())
    index = ClauseIndex(entries)
    docs = {e["document_id"]: e for e in entries}
    if ranks["corpus"] != digest(entries) or ranks["samples"] != digest(samples):
        raise ValueError("Rerun --rank after a change to the questions or corpus")
    if ranks["code"] != version():
        raise ValueError("Ranking code changed, rerun --rank")
    if pilot:
        samples = [c for c in samples if c["split"] != "blind" and len(parts(c["question"])) == 1]

    async def search(text):
        return [docs[k] for k in ranks["sections"][text]]

    async def generate(question, context, prompt=INFO_PROMPT):
        key, payload = api.request_data(question, context, prompt)
        calls.append(key)
        return await complete(key, prompt, payload)

    async def lookup(question, shown, abstained):
        if not abstained and not index.missing_match(question, shown):
            return []
        hits = []
        for doc, clauses in ranks["clauses"][question]:
            entry = docs[doc]
            valid = {s for i, s in index.clauses if entries[i]["document_id"] == doc}
            if set(clauses) - valid:
                raise ValueError("Non-verbatim rule in saved context")
            hits.append(dict(entry, text="\n".join(clauses)))
        return hits

    rows = []
    for case in samples:
        for variant in ("previous", "recovery"):
            calls = []
            answer, status = await answer_question(
                case["question"], search, generate, lookup=lookup if variant == "recovery" else None,
            )
            rows.append({
                "case": case["id"], "split": case["split"], "variant": variant,
                "calls": calls, "status": status, "abstained": answer.decision_rationale == NO_ANSWER,
                "answer": answer.decision_rationale, "sources": [ref.document_id for ref in answer.rule_refs],
            })
    return rows


async def run(live, pilot=False):
    records = lines(LOG) if LOG.exists() else []
    if not live and not records:
        records = read(RESULT)["calls"]
    cache = {r["key"]: r for r in records}
    spent = api.usage(records)["total_tokens"]
    model = api.live_model() if live else None
    used = set()

    async def complete(key, prompt, payload):
        nonlocal spent
        if key not in cache:
            if not live:
                raise ValueError("Missing archived response")
            api.reserve(payload, spent, len(records), prompt)
            record = await api.generate(model, prompt, payload, key)
            api.checkpoint(record, LOG)
            cache[key] = record
            records.append(record)
            spent += record["usage"]["total_tokens"]
            if len(records) % 25 == 0:
                print(len(records), "calls", spent, "tokens", flush=True)
        used.add(key)
        return cache[key]["text"]

    try:
        rows = await compare(complete, pilot=pilot)
    finally:
        if model:
            await model._client.aclose()
    out = ROOT / ".runtime/recovery-pilot.json" if pilot else RESULT
    write(out, {"ranks": digest(read(RANKS)), "model": api.MODEL, "temperature": 0.01,
                "prompts": [INFO_PROMPT, RECHECK_PROMPT], "max_tokens": api.OUTPUT_LIMIT,
                "usage": api.usage(records), "calls": records, "unused": sorted(cache.keys() - used),
                "rows": rows})
    print(len(rows), "rows", len(used), "active calls", len(records), "billed", spent, "tokens")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--rank", action="store_true", help="Build local rankings")
    action.add_argument("--live", action="store_true", help="Enable generation via GigaChat")
    parser.add_argument("--pilot", action="store_true", help="Only previous single questions")
    args = parser.parse_args()
    if args.live:
        LOG.parent.mkdir(exist_ok=True)
        logging.disable(logging.CRITICAL)
    try:
        asyncio.run(rank() if args.rank else run(args.live, args.pilot))
    except Exception as exc:
        if not args.live:
            raise
        print("Generation stopped", type(exc).__name__, getattr(exc, "status_code", None))
        raise SystemExit(1) from None
