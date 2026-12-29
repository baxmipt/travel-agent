"""Reproduce the live RAG experiment from saved calls and a pinned test set."""

import asyncio

from travel_agent.agent.semantic import SELECT, VERIFY
from travel_agent.bench.rag_recovery_audit import blind_sheet, rules_by_id, score, source_check
from travel_agent.bench.rag_semantic import (
    EVIDENCE, RANKS, RESULT, api, compare, dataset, digest, paths, read, write,
)

SUMMARY = EVIDENCE / "rag-semantic-summary.json"
SHEET = EVIDENCE / "rag-semantic-blind.md"
REVIEW = EVIDENCE / "rag-semantic-review.json"
VARIANTS = ("exp1", "exp2")


def masked(samples, rows, rules):
    names = {"previous": "exp1", "recovery": "exp2"}
    sheet, order = blind_sheet(samples, {(c["id"], name): rows[c["id"], v]
                                          for c in samples for name, v in names.items()}, rules)
    return sheet, {k: (cid, names[v]) for k, (cid, v) in order.items()}


def totals(cases, variant, rows, calls, passes, manual):
    keys = [(c["id"], variant) for c in cases]
    requests = [calls[k] for key in keys for k in rows[key]["calls"]]
    result = {"n": len(keys), "passed": sum(passes[key] for key in keys),
              "abstained": sum(rows[key]["abstained"] for key in keys),
              "partial": sum(rows[key]["status"] == "partial" for key in keys),
              "calls": len(requests), "tokens": api.usage(requests)["total_tokens"],
              "generation_ms": sum(r["latency_ms"] for r in requests)}
    if manual:
        result["reviewed_pass"] = sum(manual[key] for key in keys)
    return result


async def audit():
    samples, report, rules = dataset(), read(RESULT), rules_by_id()
    if report["ranks"] != digest(read(RANKS)):
        raise ValueError("Rank archive changed")
    calls = {r["key"]: r for r in report["calls"]}
    if len(calls) != len(report["calls"]) or api.usage(calls.values()) != report["usage"]:
        raise ValueError("Inconsistent token counts")
    used = set()
    verification, selections = set(), set()

    async def lookup(key, prompt, payload):
        used.add(key)
        if prompt == VERIFY:
            verification.add(key)
        if prompt == SELECT:
            selections.add(key)
        return calls[key]["text"]

    if await compare(lookup) != report["rows"] or calls.keys() != used or report["unused"]:
        raise ValueError("Final answers could not be reproduced exactly")
    rows = {(r["case"], r["variant"]): r for r in report["rows"]}
    if len(rows) != 2 * len(samples):
        raise ValueError("Incomplete paired evaluation")
    # Post-hoc diagnostic only. Keep the actual first stage, references and local
    # filters fixed. Inspect what the final verifier removed without new API calls.
    async def accept_evidence(key, prompt, payload):
        return "RULE" if prompt == VERIFY else calls[key]["text"]

    unchecked = {row["case"]: row for row in await compare(accept_evidence) if row["variant"] == "exp2"}
    without_check = {
        "passed": sum(score(unchecked[c["id"]], c, rules)[0] for c in samples),
        "changed": [cid for cid, row in unchecked.items() if row["answer"] != rows[cid, "exp2"]["answer"]],
        "verification_calls": len(verification),
        "verification_tokens": api.usage([calls[k] for k in verification])["total_tokens"],
        "selection_calls": len(selections),
        "selection_tokens": api.usage([calls[k] for k in selections])["total_tokens"],
    }
    sheet, order = masked(samples, rows, rules)
    review = read(REVIEW) if REVIEW.exists() else {}
    manual = {}
    if review.get("sheet") == digest(sheet) and review.get("reviewed") == len(order):
        if set(review["failed"]) - order.keys():
            raise ValueError("Unknown reviewed row")
        manual = {key: k not in review["failed"] for k, key in order.items()}
    passes, outcomes = {}, []
    for c in samples:
        cid = c["id"]
        result = {"case": cid}
        for v in VARIANTS:
            key = cid, v
            row = rows[key]
            passes[key], evidence = score(row, c, rules)
            result[v] = {"passed": passes[key], "clauses": evidence, "abstained": row["abstained"]}
            if manual:
                result[v]["reviewed_pass"] = manual[key]
        outcomes.append(result)
    positive = [c for c in samples if c["required"] and not c.get("missing")]
    negative = [c for c in samples if not c["required"]]
    mixed = [c for c in samples if c.get("missing")]
    pairs = [(a["id"], b["id"]) for a, b in zip(positive, negative, strict=True)]
    assert all(a.split("-")[-1] == b.split("-")[-1] for a, b in pairs)
    groups = {name: {v: totals(cases, v, rows, calls, passes, manual) for v in VARIANTS}
              for name, cases in (("supported", positive), ("unsupported", negative),
                                  ("mixed", mixed), ("all", samples))}
    dev_ranks, dev_answers = paths(True)
    dev = read(dev_answers)
    if dev["ranks"] != digest(read(dev_ranks)) or api.usage(dev["calls"]) != dev["usage"]:
        raise ValueError("Inconsistent development costs")
    dev_calls = {r["key"]: r for r in dev["calls"]}
    dev_used = set()

    async def dev_lookup(key, prompt, payload):
        dev_used.add(key)
        return dev_calls[key]["text"]

    if await compare(dev_lookup, pilot=True) != dev["rows"] or dev_calls.keys() - dev_used != set(dev["unused"]):
        raise ValueError("Development answers differ from archive")
    old = {c["id"]: c for c in dataset(True)}
    dev_scores = {v: sum(score(r, old[r["case"]], rules)[0] for r in dev["rows"] if r["variant"] == v)
                  for v in VARIANTS}
    return {
        "groups": groups, "pairs": {v: sum(passes[a, v] and passes[b, v] for a, b in pairs) for v in VARIANTS},
        "gains": [c["id"] for c in samples if not passes[c["id"], "exp1"] and passes[c["id"], "exp2"]],
        "losses": [c["id"] for c in samples if passes[c["id"], "exp1"] and not passes[c["id"], "exp2"]],
        "sheet": digest(sheet), "review_matches": bool(manual), "calls": len(calls),
        "usage": report["usage"], "dev_calls": len(dev["calls"]), "dev_usage": dev["usage"],
        "dev_passed": dev_scores, "dev_n": len(old), "combined": api.usage([*dev["calls"], *calls.values()]),
        "without_semantic_verdict": without_check, "source_check": source_check(report["rows"]),
        "results": outcomes,
    }, sheet


if __name__ == "__main__":
    data, sheet = asyncio.run(audit())
    SHEET.write_text(sheet, encoding="utf-8")
    write(SUMMARY, data)
    print("Review checksum", data["sheet"])
