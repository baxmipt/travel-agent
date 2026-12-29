"""Reproduce the paired comparison from recorded completions without API calls."""

import json
from collections import Counter

from travel_agent.bench.rag_answers import usage
from travel_agent.bench.rag_compare import digest
from travel_agent.bench.rag_grounding import EVIDENCE, RESULT, evaluate, prepare, samples
from travel_agent.bench.rag_live_summary import cited_all


def summarize():
    data = json.loads(RESULT.read_text(encoding="utf-8"))
    review = json.loads((EVIDENCE / "rag-grounding-review.json").read_text(encoding="utf-8"))
    reviewed = digest(data) == review["digest"]
    calls = {r["key"]: r for r in data["calls"]}
    if usage(calls.values()) != data["usage"] or len(calls) != len(data["calls"]):
        raise ValueError("Check recorded token usage")
    groups, used = {}, set()
    for sample, row in zip(samples(), data["rows"], strict=True):
        case, mode, variant, entries = sample
        key, _, _, shown = prepare(case["question"], variant, entries)
        raw = calls[key]["text"] if key else ""
        if key:
            used.add(key)
        if evaluate(case, mode, variant, shown, key, raw) != row:
            raise ValueError(f"Stale response or changed policy for {case['id']} / {mode} / {variant}")
        split = case["split"]
        bucket = groups.setdefault(split, {}).setdefault(variant, {}).setdefault(mode, Counter())
        bucket["n"] += 1
        if not case["targets"]:
            bucket["abstained"] += row["abstained"]
            bucket["no_context"] += key is None
            bucket["model_abstained"] += raw.strip() in {"NO_ANSWER", "[NO_ANSWER]"}
            bucket["filter_blocked"] += row["status"] in {
                "invalid_citations", "unverified_evidence", "unsupported_facts"
            }
            continue
        bucket["passed_filter"] += not row["abstained"]
        bucket["retrieved_all"] += all(set(g).intersection(row["sources"]) for g in case["targets"])
        cited = cited_all(row, case["targets"])
        bucket["cited_all"] += cited
        if reviewed and split != "retrieval":
            issue = row["case"] in review["issues"][variant][mode]
            if issue and not cited:
                raise ValueError("Only answers with all required sources receive a content review")
            passed = cited and not issue
            bucket["review_pass"] += passed
            if variant == "grounded" and split == "holdout":
                bucket["before_parser_fix"] += passed and row["case"] not in review["after_holdout_fix"]
    if used != calls.keys():
        raise ValueError("Unexpected unused completion")
    return {"calls": len(calls), "usage": data["usage"], "review_matches": reviewed, "groups": groups}


if __name__ == "__main__":
    result = summarize()
    path = EVIDENCE / "rag-grounding-summary.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(result["calls"], result["usage"], result["groups"]["holdout"])
