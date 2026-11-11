"""Section-level retrieval evaluation, separate from full-agent E2E QA."""

import json
import math
from pathlib import Path

from .service import TravelRAG


def evaluate(rag: TravelRAG, dataset: Path, k: int = 3) -> dict:
    if k < 1:
        raise ValueError("k must be positive")
    cases = [json.loads(line) for line in Path(dataset).read_text(encoding="utf-8").splitlines()
             if line.strip()]
    if not cases:
        raise ValueError("Evaluation dataset is empty")
    rows = []
    known = {(c.source, c.section) for c in rag.chunks}
    for case in cases:
        relevant = {(r["source"], r["section"]) for r in case["relevant"]}
        if not relevant or not relevant <= known:
            raise ValueError(f"Unknown/empty relevance labels in {case['id']}")
        hits = rag.search(case["question"], k)
        # Duplicate chunks of the same section consume context but not relevance gain.
        seen, gains = set(), []
        for hit in hits:
            section = (hit.chunk.source, hit.chunk.section)
            gains.append(int(section in relevant and section not in seen))
            seen.add(section)
        first = next((i for i, gain in enumerate(gains, 1) if gain), None)
        ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
        rows.append({"id": case["id"], "hit": float(any(gains)),
                     "recall": len(seen & relevant) / len(relevant),
                     "mrr": 1 / first if first else 0.0,
                     "ndcg": sum(g / math.log2(i + 1) for i, g in enumerate(gains, 1)) / ideal,
                     "retrieved": [{"source": h.chunk.source, "section": h.chunk.section} for h in hits]})
    return {"cases": len(rows), "k": k,
            "metrics": {f"{name}@{k}": round(sum(row[name] for row in rows) / len(rows), 4)
                        for name in ("hit", "recall", "mrr", "ndcg")}, "details": rows}
