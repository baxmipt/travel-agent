"""Paired exp1/exp2 RAG experiment. Only --live contacts GigaChat."""

import argparse
import asyncio
import logging

from travel_agent.agent.compound import answer_question
from travel_agent.agent.grounding import NO_ANSWER
from travel_agent.agent.prompts import INFO_PROMPT
from travel_agent.agent.semantic import answer_with_support
from travel_agent.bench.rag_recovery import (
    EVAL, EVIDENCE, ROOT, ClauseIndex, PolicySearch, api, digest, inputs, lines, parts, policy_chunks,
    policy_entries, questions, read, version, write,
)

FROZEN = "223af67df3ad7c6b848e189f101c28d187a6a3140d3cc507e5be319a14cb0a8e"
BASELINE = "d88c85204e6bb8216a7dc2e5798e27b0c1b01f7089301f6b91712cfd68977ac9"
RESULT = EVIDENCE / "rag-semantic.json"
RANKS = EVIDENCE / "rag-semantic-ranks.json"
RUNTIME = ROOT / ".runtime"


def code():
    if version() != BASELINE:
        raise ValueError("The exp1 pipeline changed")
    base = ROOT / "src/travel_agent/agent"
    return digest([BASELINE, *((base / f).read_text(encoding="utf-8")
                               for f in ("semantic.py", "mcp_clients.py"))])


def compatible(signature):
    # Older archives also hashed graph.py. This comparison directly invokes
    # exp1 and exp2, independently of the current application graph.
    legacy = "80559637ce1f297430046d3d4d8ea8e3a801027cc3638a085a7b636909f71cc9"
    original_pipeline = "9ed42dc18c4973f3db2bd8361b8726f7e8839c6786a25c7c1c9d60151ec6c148"
    current = code()
    base = ROOT / "src/travel_agent/agent"
    previous_client = (base / "mcp_clients.py").read_text(encoding="utf-8").replace(
        'QDRANT_PATH = (ROOT / os.environ.get("TRAVEL_QDRANT_PATH", ".runtime/knowledge-base")).resolve()',
        'QDRANT_PATH = ROOT / ".runtime" / "knowledge-base"',
    )
    deployment_only = digest([BASELINE, (base / "semantic.py").read_text(encoding="utf-8"), previous_client])
    return signature == current or (signature in {legacy, original_pipeline} and deployment_only == original_pipeline)


def dataset(pilot=False):
    if pilot:
        # The previous fresh set and control questions serve as development data only.
        return [c for c in inputs() if c["split"] in ("blind", "retrieval")]
    data = lines(EVAL / "semantic.jsonl")
    if digest(data) != FROZEN:
        raise ValueError("Frozen evaluation set changed")
    return [dict(c, split="blind") for c in data]


def paths(pilot):
    if pilot:
        return EVIDENCE / "rag-semantic-dev-ranks.json", EVIDENCE / "rag-semantic-dev.json"
    return RANKS, RESULT


async def rank(pilot):
    from mcp import Client
    from travel_agent.agent.mcp_clients import knowledge_base_parameters, qdrant_find

    samples = dataset(pilot)
    search = PolicySearch("hybrid")
    index = ClauseIndex(search.entries)
    sections, clauses = {}, {}
    async with Client(knowledge_base_parameters(search.remote_limit)) as client:
        async def remote(query):
            data = await qdrant_find(client, query)
            if len(data) != search.remote_limit:
                raise RuntimeError("Incomplete Qdrant results")
            return data

        for c in samples:
            for q in questions(c):
                if q not in sections:
                    sections[q] = [e["document_id"] for e in await search.search(q, remote)]
    for c in samples:
        q = c["question"]
        if len(parts(q)) == 1 and q not in clauses:
            clauses[q] = [[e["document_id"], e["text"].splitlines()] for e in index.rank(q)]
            if index._unavailable:
                raise RuntimeError("Evaluation requires local E5")
    data = {"corpus": digest(search.entries), "samples": digest(samples), "code": code(),
            "sections": sections, "clauses": clauses}
    write(paths(pilot)[0], data)
    print("Ranked", len(sections), "section searches and", len(clauses), "clause searches", flush=True)


async def compare(complete, pilot=False):
    samples = dataset(pilot)
    table = read(paths(pilot)[0])
    entries = policy_entries(policy_chunks())
    if (table["corpus"], table["samples"]) != (digest(entries), digest(samples)) or not compatible(table["code"]):
        raise ValueError("Stale rankings")
    index = ClauseIndex(entries)
    docs = {e["document_id"]: e for e in entries}
    valid = {(entries[i]["document_id"], s) for i, s in index.clauses}

    async def search(question):
        return [docs[k] for k in table["sections"][question]]

    async def local(question):
        out = []
        for doc, texts in table["clauses"][question]:
            if any((doc, text) not in valid for text in texts):
                raise ValueError("Clause absent from source")
            out.append(dict(docs[doc], text="\n".join(texts)))
        return out

    async def lookup(question, shown, abstained):
        if not abstained and not index.missing_match(question, shown):
            return []
        return await local(question)

    async def generate(question, context, prompt=INFO_PROMPT):
        key, payload = api.request_data(question, context, prompt)
        calls.append(key)
        return await complete(key, prompt, payload)

    rows = []
    for i, c in enumerate(samples):
        # Alternate which version goes first to distribute API and time fluctuations.
        order = ["exp1", "exp2"] if i % 2 == 0 else ["exp2", "exp1"]
        for variant in order:
            calls = []
            if variant == "exp1":
                answer, status = await answer_question(c["question"], search, generate, lookup=lookup)
            else:
                answer, status = await answer_with_support(c["question"], search, generate, local)
            rows.append({"case": c["id"], "variant": variant, "calls": calls, "status": status,
                         "abstained": answer.decision_rationale == NO_ANSWER,
                         "answer": answer.decision_rationale, "sources": [r.document_id for r in answer.rule_refs]})
    return rows


async def run(pilot, live):
    rank_path, output = paths(pilot)
    journal = RUNTIME / ("semantic-dev.jsonl" if pilot else "rag-semantic.jsonl")
    records = lines(journal) if journal.exists() else []
    if not live and not records:
        records = read(output)["calls"]
    cache = {r["key"]: r for r in records}
    spent = api.usage(records)["total_tokens"]
    model = api.live_model() if live else None
    used = set()

    async def complete(key, prompt, payload):
        nonlocal spent
        if key not in cache:
            if not live:
                raise ValueError("Missing completion for offline replay")
            api.reserve(payload, spent, len(records), prompt)
            record = await api.generate(model, prompt, payload, key)
            api.checkpoint(record, journal)
            cache[key] = record
            records.append(record)
            spent += record["usage"]["total_tokens"]
            if len(records) % 25 == 0:
                print(len(records), "calls", spent, "tokens", flush=True)
        used.add(key)
        return cache[key]["text"]

    try:
        rows = await compare(complete, pilot)
    finally:
        if model:
            await model._client.aclose()
    write(output, {"model": api.MODEL, "temperature": 0.01, "max_tokens": api.OUTPUT_LIMIT,
                   "ranks": digest(read(rank_path)), "usage": api.usage(records), "calls": records,
                   "unused": sorted(cache.keys() - used), "rows": rows})
    print(len(rows), "answers", len(records), "calls", spent, "tokens", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", action="store_true", help="Previously studied questions only")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--rank", action="store_true")
    group.add_argument("--live", action="store_true")
    args = parser.parse_args()
    RUNTIME.mkdir(exist_ok=True)
    if args.live:
        logging.disable(logging.CRITICAL)
    try:
        asyncio.run(rank(args.dev) if args.rank else run(args.dev, args.live))
    except Exception as exc:
        if not args.live:
            raise
        # Avoid printing HTTP payloads or credentials when a request fails.
        print("Stopped", type(exc).__name__, getattr(exc, "status_code", None))
        while exc.__cause__:
            exc = exc.__cause__
            print(type(exc).__name__, getattr(exc, "verify_message", ""))
        raise SystemExit(1) from None
