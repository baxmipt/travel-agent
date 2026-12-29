"""Verify every matched prompt, output, token count and source using the local archive."""

import asyncio
from collections import Counter

from travel_agent.bench.rag_compound import EVIDENCE, RANKS, RESULT, api, cases, compare, digest, read, write
from travel_agent.bench.rag_live_summary import cited_all

SUMMARY = EVIDENCE / "rag-compound-summary.json"


async def summarize():
    data = read(RESULT)
    review = read(EVIDENCE / "rag-compound-review.json")
    reviewed = review["digest"] == digest(data)
    if data["ranks"] != digest(read(RANKS)):
        raise ValueError("Check saved ranks")
    calls = {r["key"]: r for r in data["calls"]}
    records = data["calls"] + data["superseded"]
    if (len({r["key"] for r in records}) != len(records) or api.usage(records) != data["journal_usage"]
            or api.usage(calls.values()) != data["usage"]):
        raise ValueError("Check recorded usage")
    used = set()

    async def lookup(key, payload):
        used.add(key)
        return calls[key]["text"]

    if await compare(lookup) != data["rows"] or used != calls.keys():
        raise ValueError("Recorded answers differ from replay")
    questions = {c["id"]: c for c, _, _ in cases()}
    groups = {}
    for row in data["rows"]:
        mode, variant, cid = row["mode"], row["variant"], row["case"]
        case = questions[cid]
        targets = case["targets"]
        splits = [case["split"], "all"]
        if case["split"] in ("challenge", "holdout") and len(targets) > 1:
            splits.append("multi_source")
        if not targets:
            splits.append("without_answer")
        for split in splits:
            bucket = groups.setdefault(split, {}).setdefault(mode, {}).setdefault(variant, Counter())
            bucket["n"] += 1
            bucket["calls"] += len(row["calls"])
            bucket["tokens"] += sum(calls[k]["usage"]["total_tokens"] for k in row["calls"])
            if not targets:
                bucket["abstained"] += row["abstained"]
                continue
            cited = cited_all(row, targets)
            bucket["cited_all"] += cited
            complete = row["status"] == "verified"
            if "missing" in case:
                ordinal = {1: "первой", 2: "второй"}[case["missing"]]
                complete = row["status"] == "partial" and f"По {ordinal} части" in row["answer"]
            if reviewed:
                passed = cited and complete and cid not in review["issues"][variant]
                bucket["review_pass"] += passed
                if split in ("compound", "mixed", "check", "check_mixed") and variant == "compound":
                    bucket["before_adjustment"] += passed and cid not in review["adjustments"]
    return {
        "review_matches": reviewed, "calls": len(records), "usage": data["journal_usage"],
        "final_calls": len(calls), "final_usage": data["usage"], "groups": groups,
    }


if __name__ == "__main__":
    result = asyncio.run(summarize())
    write(SUMMARY, result)
    print(result["calls"], result["usage"], result["groups"]["multi_source"]["hybrid"])
