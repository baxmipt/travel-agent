"""Run from the checkout with 'python -m travel_agent.bench.rag_compare'."""

import argparse
import asyncio
import hashlib
import json
import math
import random
import statistics
from contextlib import AsyncExitStack
from time import perf_counter

from mcp import Client

from travel_agent.agent.mcp_clients import EMBEDDING_MODEL, knowledge_base_parameters, qdrant_find
from travel_agent.rag.corpus import ROOT, policy_chunks, policy_entries
from travel_agent.rag.embeddings import E5_MODEL, E5_REVISION
from travel_agent.rag.search import CANDIDATES, MODES, TOP_K, PolicySearch

REPORT = ROOT / "evidence" / "rag-comparison.json"
CRITERIA = ("recall", "ndcg", "mrr")
SEED = 101


def read_cases(entries: list[dict]) -> list[dict]:
    sections = {(e["source"].split("/")[-1], e["section"]): e["document_id"] for e in entries}
    valid = set(sections.values())
    cases = []
    for name in ("challenge", "retrieval"):
        path = ROOT / "data" / "rag_eval" / f"{name}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            case = json.loads(line)
            if name == "retrieval":
                case["targets"] = [[sections[t["source"], t["section"]]] for t in case.pop("relevant")]
            groups = case["targets"]
            flat = [item for group in groups for item in group]
            if any(not g for g in groups) or set(flat) - valid or len(set(flat)) != len(flat):
                raise ValueError(f"Bad targets for {case['id']}")
            case["split"] = name if groups else "negative"
            cases.append(case)
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Duplicate case IDs")
    return cases


def score(ranking: list[str], targets: list[list[str]]) -> dict[str, float]:
    """A fact can be covered by alternative sections. Only the first match earns credit."""
    seen, ranks = set(), []
    for rank, doc in enumerate(ranking[:TOP_K], 1):
        for i, group in enumerate(targets):
            if doc in group and i not in seen:
                ranks.append(rank)
                seen.add(i)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(TOP_K, len(targets))))
    return {
        "hit": float(bool(ranks)),
        "recall": len(ranks) / len(targets),
        "complete": float(len(ranks) == len(targets)),
        "mrr": 1 / ranks[0] if ranks else 0,
        "ndcg": sum(1 / math.log2(i + 1) for i in ranks) / ideal,
    }


def summarize(cases, predictions, timings):
    result = {}
    for split in ("challenge", "retrieval", "negative"):
        rows = [c for c in cases if c["split"] == split]
        if split == "negative":
            result[split] = {"n": len(rows), "empty": sum(not predictions[c["id"]] for c in rows)}
            continue
        scores = [score(predictions[c["id"]], c["targets"]) for c in rows]
        result[split] = {"n": len(rows), **{
            key: statistics.mean(s[key] for s in scores) for key in scores[0]
        }}
    result["latency_ms"] = {
        "n": len(timings), "p50": round(statistics.median(timings), 3),
        "p95": round(sorted(timings)[math.ceil(.95 * len(timings)) - 1], 3),
    }
    return result


def choose(metrics):
    def priority(mode):
        row = metrics[mode]
        return (*(row["challenge"][key] for key in CRITERIA), -row["latency_ms"]["p50"])
    return max(metrics, key=priority)


def paired_comparison(cases, rankings, winner):
    """Uncertainty across questions, not across repeated latency measurements."""
    split = [c for c in cases if c["split"] == "challenge"]
    comparisons = {}
    for mode in MODES:
        if mode == winner:
            continue
        delta = []
        for case in split:
            row = rankings[case["id"]]
            a, b = [score(row[key], case["targets"])["recall"] for key in (winner, mode)]
            delta.append(a - b)
        rng = random.Random(SEED)
        n = len(delta)
        bootstrap = sorted(sum(rng.choices(delta, k=n)) / n for _ in range(10_000))
        comparisons[mode] = {
            "mean_recall_delta": statistics.mean(delta),
            "paired_bootstrap_95": [bootstrap[250], bootstrap[9749]],
            "wins": sum(d > 0 for d in delta), "losses": sum(d < 0 for d in delta),
        }
    return comparisons


async def measure(mode, cases, repeats):
    index = PolicySearch(mode)
    predictions, timings = {}, []
    async with AsyncExitStack() as stack:
        remote = None
        if index.remote_limit:
            params = knowledge_base_parameters(index.remote_limit)
            client = await stack.enter_async_context(Client(params))

            async def remote(query):
                entries = await qdrant_find(client, query)
                if len({e["chunk_id"] for e in entries}) != index.remote_limit:
                    raise RuntimeError("Unexpected candidate count. Check index and QDRANT_SEARCH_LIMIT.")
                return entries

        await index.search("Правила планирования поездки", remote)
        for turn in range(repeats):
            order = cases.copy()
            random.Random(SEED + turn).shuffle(order)
            for case in order:
                started = perf_counter()
                hits = await index.search(case["question"], remote)
                timings.append((perf_counter() - started) * 1000)
                ranking = [h["document_id"] for h in hits]
                if predictions.setdefault(case["id"], ranking) != ranking:
                    raise RuntimeError(f"Unstable ranking for {mode} / {case['id']}")
    return summarize(cases, predictions, timings), predictions


def digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


async def run(repeats):
    entries = policy_entries(policy_chunks())
    cases = read_cases(entries)
    metrics, rankings = {}, {c["id"]: {} for c in cases}
    for mode in MODES:
        print(f"Running {mode}", flush=True)
        metrics[mode], predictions = await measure(mode, cases, repeats)
        print(metrics[mode], flush=True)
        for case_id, ranking in predictions.items():
            rankings[case_id][mode] = ranking

    winner = choose(metrics)
    report = {
        "corpus_sha256": digest(entries), "cases_sha256": digest(cases),
        "sections": len(entries), "k": TOP_K, "hybrid_depth": CANDIDATES,
        "qdrant_encoder": EMBEDDING_MODEL, "e5_encoder": E5_MODEL, "e5_revision": E5_REVISION,
        "repeats": repeats, "seed": SEED, "selection_split": "challenge",
        "selection_order": [*CRITERIA, "lower_p50"], "winner": winner,
        "metrics": metrics, "winner_vs": paired_comparison(cases, rankings, winner),
        "rankings": rankings,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Selected:", report["winner"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    asyncio.run(run(args.repeats))
