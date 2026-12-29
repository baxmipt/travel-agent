"""Check saved GigaChat responses, compute citation coverage, attach the matching review."""

import json
from collections import Counter

from travel_agent.agent.grounding import CITATION, grounded_answer
from travel_agent.bench.rag_answers import contexts, request_data, usage, without_list_numbers
from travel_agent.bench.rag_compare import digest
from travel_agent.rag.corpus import ROOT
from travel_agent.rag.search import MODES

EVIDENCE = ROOT / "evidence"
FILES = {"numbered": "rag-live.json", "bullets": "rag-live-bullets.json"}


def cited_all(row, targets):
    ranks = {int(i) for group in CITATION.findall(row["answer"]) for i in group.split(",")}
    if any(n < 1 or n > len(row["sources"]) for n in ranks):
        return False
    ids = {row["sources"][n - 1] for n in ranks}
    return bool(targets) and all(ids.intersection(group) for group in targets)


def summarize():
    reviews = json.loads((EVIDENCE / "rag-live-review.json").read_text(encoding="utf-8"))
    report, unique = {}, {}
    samples = list(contexts(full=True))
    for label, name in FILES.items():
        data = json.loads((EVIDENCE / name).read_text(encoding="utf-8"))
        calls = {r["key"]: r for r in data["calls"]}
        if usage(calls.values()) != data["usage"] or len(calls) != len(data["calls"]):
            raise ValueError(f"Usage mismatch in {name}")
        unique.update(calls)
        review = reviews[label] if reviews[label]["digest"] == digest(data) else None
        stats = {mode: Counter() for mode in MODES}
        for (case, mode, context, shown), row in zip(samples, data["rows"], strict=True):
            if label == "bullets":
                context = without_list_numbers(context)
            key = request_data(case["question"], context)[0] if shown else None
            if (case["id"], mode, key, [e["document_id"] for e in shown]) != (
                row["case"], row["mode"], row["call"], row["sources"]
            ):
                raise ValueError(f"Saved ranking or prompt mismatch in {name}, {case['id']}")
            raw = calls[key]["text"] if key else ""
            answer, status = grounded_answer(raw, shown)
            if answer.decision_rationale != row["answer"] or (shown and status != row["status"]):
                raise ValueError(f"Grounding mismatch in {name}, {case['id']}")
            bucket = stats[mode]
            split = case["split"]
            bucket[split] += 1
            if split == "challenge":
                bucket["passed_filter"] += not row["abstained"]
                bucket["invalid_citations"] += row["status"] == "invalid_citations"
                bucket["unsupported_facts"] += row["status"] == "unsupported_facts"
                covered = cited_all(row, case["targets"])
                bucket["all_cited"] += covered
                if review:
                    issue = case["id"] in review["issues"][mode]
                    if issue and not covered:
                        raise ValueError("Text issues are only graded after the citation check")
                    bucket["review_pass"] += covered and not issue
            elif split in ("negative", "near_miss"):
                bucket["empty"] += not shown
                bucket["exact_no_answer"] += raw.strip() == "NO_ANSWER"
                bucket["blocked"] += row["status"] in ("unsupported_facts", "invalid_citations")
                if review:
                    abstained = row["abstained"] or case["id"] in review["free_text_abstentions"]
                    bucket["safe_abstentions"] += abstained
            else:
                bucket["control_passed_filter"] += not row["abstained"]
        report[label] = {"calls": len(calls), "usage": data["usage"],
                         "review_matches": bool(review), "modes": stats}
    report["total"] = {"calls": len(unique), **usage(unique.values())}
    return report


if __name__ == "__main__":
    result = summarize()
    path = EVIDENCE / "rag-live-summary.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(result["total"])
