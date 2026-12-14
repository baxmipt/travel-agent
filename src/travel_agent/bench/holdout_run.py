"""Прогон hold-out QA через живой агент и сводка по типам исходов."""

import asyncio
import json
import os
from pathlib import Path

from travel_agent.agent.runtime import open_agent, run_turn


def data_dir() -> Path:
    db = os.environ.get("TRAVEL_DB_PATH")
    return Path(db).resolve().parent if db else Path(".runtime/holdout")


def cases(directory: Path) -> list[dict]:
    return [json.loads(line) for line in (directory / "qa.jsonl").read_text(encoding="utf-8").splitlines() if line]


async def main() -> None:
    out = data_dir()
    rows = []
    async with open_agent() as (graph, _toolkit):
        for case in cases(out):
            try:
                state = await run_turn(graph, case["user_request"], case["group_id"], case["case_id"])
                answer = state["answer"]
                rows.append({
                    "case_id": case["case_id"],
                    "expected": case["expected_outcome_type"],
                    "got": answer["outcome_type"],
                    "match": answer["outcome_type"] == case["expected_outcome_type"],
                    "flight_id": answer.get("flight_id"),
                    "hotel_id": answer.get("hotel_id"),
                })
            except Exception as exc:
                rows.append({"case_id": case["case_id"], "expected": case["expected_outcome_type"],
                             "error": f"{type(exc).__name__}: {exc}", "match": False})
    passed = sum(1 for row in rows if row["match"])
    summary = {"passed": passed, "total": len(rows), "rows": rows}
    (out / "result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"hold-out: {passed}/{len(rows)}")


if __name__ == "__main__":
    asyncio.run(main())
