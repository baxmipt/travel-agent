"""Replay both versions, verify exact cited clauses and create a masked review sheet."""

import asyncio
import random
import re
from collections import Counter

from travel_agent.agent.grounding import _render
from travel_agent.agent.qdrant import policy_context
from travel_agent.bench.rag_recovery import (
    EVIDENCE, RANKS, RESULT, ROOT, api, compare, digest, inputs, parts, policy_chunks, policy_entries, read, write,
)

SUMMARY = EVIDENCE / "rag-recovery-summary.json"
SHEET = EVIDENCE / "rag-recovery-blind.md"
REVIEW = EVIDENCE / "rag-recovery-review.json"


def source_check(rows):
    """Cross-check against raw Markdown without the retrieval parser or the answer renderer.

    Derived statements are listed for review. A verbatim match does not imply relevance.
    """
    documents = {}
    for path in (ROOT / "data/documents").glob("*.md"):
        sections = re.split(r"(?m)^## ", path.read_text(encoding="utf-8-sig"))[1:]
        for i, section in enumerate(sections, 1):
            documents[f"{path.stem}_{i:02}"] = [
                re.sub(r"^\d+\.\s+", "", s.strip()) for s in section.splitlines()[1:] if s.strip()
            ]
    checks = {}
    for row in rows:
        counts = checks.setdefault(row["variant"], {"verbatim": 0, "derived": []})
        for line in row["answer"].splitlines():
            match = re.fullmatch(r"(.+) \[(\d+)\]", line)
            if not match:
                continue  # Refusals and partial-answer notices are checked separately in score().
            doc = row["sources"][int(match[2]) - 1]
            if match[1] in documents[doc]:
                counts["verbatim"] += 1
            else:
                counts["derived"].append({"case": row["case"], "source": doc, "claim": match[1]})
    return checks


def rules_by_id():
    return {
        f"{entry['document_id']}#{i}": line
        for entry in policy_entries(policy_chunks())
        for i, line in enumerate(policy_context([entry])[1][0]["rules"].values(), 1)
    }


def score(row, case, rules):
    """Match the full displayed text against each possible clause from the cited section."""
    required = case["required"]
    evidence = set()
    missing = case.get("missing")
    gap = {1: "первой", 2: "второй"}.get(missing)
    notice = f"По {gap} части вопроса в документах недостаточно сведений." if gap else None
    notices = []
    questions = [p.question for p in parts(case["question"])]
    if not row["abstained"]:
        for line in row["answer"].splitlines():
            if re.fullmatch(r"По (?:первой|второй|третьей) части вопроса в документах недостаточно сведений\.", line):
                notices.append(line)
                continue
            match = re.fullmatch(r"(.+) \[(\d+)\]", line)
            if not match or not 1 <= int(match[2]) <= len(row["sources"]):
                raise ValueError(f"Untraceable reference in {row['case']}")
            doc = row["sources"][int(match[2]) - 1]
            matches = {key for key, text in rules.items() if key.startswith(doc + "#")
                       and any(_render(q, text) == match[1] for q in questions)}
            if not matches:
                raise ValueError(f"Answer differs from the cited rule in {row['case']}")
            evidence.update(matches)
    if not required:
        return row["abstained"] and not row["sources"], sorted(evidence)
    passed = notices == ([notice] if missing else []) and all(evidence.intersection(group) for group in required)
    complete = row["status"] == ("partial" if missing else "verified")
    return passed and complete, sorted(evidence)


def blind_sheet(samples, rows, rules):
    """No variant names, calls, status, question IDs, scores or model metadata."""
    rng = random.Random(42017)
    cases = [c for c in samples if c["split"] == "blind"]
    rng.shuffle(cases)
    lines = ["# Сравнение ответов на новые вопросы", "",
             "Оцените А и Б раздельно. Для зачёта ответ должен быть верен, учитывать все условия "
             "и иметь подтверждение. При отсутствии данных нужен отказ по соответствующей части. "
             "Отметьте лишние или вводящие в заблуждение сведения. Одинаковые ответы оценивайте одинаково.",
             ""]
    mapping = {}
    for number, case in enumerate(cases, 1):
        order = ["previous", "recovery"]
        rng.shuffle(order)
        lines.extend([f"## {number}. {case['question']}", ""])
        for name, variant in zip("АБ", order, strict=True):
            row = rows[case["id"], variant]
            mapping[f"{number}{name}"] = (case["id"], variant)
            lines.extend([f"**{name}**", "", row["answer"].replace("\n", "  \n"), ""])
            for index in sorted({int(n) for n in re.findall(r"\[(\d+)\]", row["answer"])}):
                doc = row["sources"][index - 1]
                lines.append(f"- [{index}] {doc}")
            lines.append("")
        lines.extend(["Проверяемые сведения", ""])
        for group in case["required"]:
            lines.append("- " + rules[group[0]])
        if not case["required"]:
            lines.append("- В корпусе нет ответа.")
        if case.get("missing"):
            lines.append(f"- Нет подтверждения для части {case['missing']}.")
        lines.extend(["", "Оценка А ____  Оценка Б ____  Замечания ____", ""])
    return "\n".join(lines), mapping


async def audit():
    samples = inputs()
    rules = rules_by_id()
    if any(key not in rules for case in samples for group in case["required"] for key in group):
        raise ValueError("Invalid clause labels")
    report = read(RESULT)
    if report["ranks"] != digest(read(RANKS)):
        raise ValueError("Stale ranks")
    calls = {r["key"]: r for r in report["calls"]}
    if len(calls) != len(report["calls"]) or api.usage(calls.values()) != report["usage"]:
        raise ValueError("Invalid billing totals")
    used = set()

    async def lookup(key, prompt, payload):
        used.add(key)
        return calls[key]["text"]

    if await compare(lookup) != report["rows"] or calls.keys() - used != set(report["unused"]):
        raise ValueError("Responses do not reproduce the archived evaluation")
    rows = {(r["case"], r["variant"]): r for r in report["rows"]}
    if len(rows) != len(samples) * 2:
        raise ValueError("Incomplete paired evaluation")
    archive = read(EVIDENCE / "rag-compound.json")
    old = {r["case"]: r for r in archive["rows"] if r["mode"] == "hybrid" and r["variant"] == "compound"}
    original = {c["id"]: c for c in samples if c["split"] != "blind"}
    if old.keys() != original.keys() or any(old[k]["calls"] != rows[k, "previous"]["calls"] for k in old):
        raise ValueError("Baseline inputs differ from the previous experiment")
    archived_failures = [k for k, case in original.items() if not score(old[k], case, rules)[0]]
    sheet, mapping = blind_sheet(samples, rows, rules)
    review = read(REVIEW) if REVIEW.exists() else {}
    graded = review.get("sheet") == digest(sheet) and review.get("reviewed") == len(mapping)
    rejected = {mapping[key] for key in review["failed"]} if graded else set()
    groups, results = {}, []
    for case in samples:
        cid = case["id"]
        splits = [case["split"], "all"]
        if case["split"] == "blind":
            splits.append("blind_mixed" if case.get("missing") else
                          "blind_supported" if case["required"] else "blind_negative")
        else:
            splits.append("original")
            if case["split"] in ("challenge", "holdout"):
                splits.append("main")
                if len(case["targets"]) > 1:
                    splits.append("two_sections")
            if not case["required"]:
                splits.append("original_negative")
        item = {"case": cid}
        for variant in ("previous", "recovery"):
            row = rows[cid, variant]
            passed, evidence = score(row, case, rules)
            item[variant] = {"passed": passed, "clauses": evidence}
            if graded and case["split"] == "blind":
                item[variant]["masked_pass"] = (cid, variant) not in rejected
            for split in splits:
                stats = groups.setdefault(split, {}).setdefault(variant, Counter())
                stats["n"] += 1
                stats["passed"] += passed
                stats["calls"] += len(row["calls"])
                stats["tokens"] += sum(calls[k]["usage"]["total_tokens"] for k in row["calls"])
                if graded and split.startswith("blind"):
                    stats["masked_pass"] += (cid, variant) not in rejected
        results.append(item)
    return {
        "calls": len(calls), "usage": report["usage"], "used_calls": len(used),
        "used_tokens": api.usage([calls[k] for k in used])["total_tokens"],
        "archive": {"n": len(old), "failed": archived_failures,
                    "changed_answers_on_repeat": [k for k in old if old[k]["answer"] != rows[k, "previous"]["answer"]]},
        "gains": [i["case"] for i in results if i["recovery"]["passed"] and not i["previous"]["passed"]],
        "losses": [i["case"] for i in results if i["previous"]["passed"] and not i["recovery"]["passed"]],
        "raw_markdown": source_check(report["rows"]),
        "sheet": digest(sheet), "review_matches": graded, "groups": groups, "results": results,
    }, sheet


if __name__ == "__main__":
    result, sheet = asyncio.run(audit())
    write(SUMMARY, result)
    SHEET.write_text(sheet, encoding="utf-8")
    print("Review checksum", result["sheet"])
