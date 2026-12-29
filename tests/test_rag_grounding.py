"""Regression checks for the informational RAG path. No network or model calls."""

import json

import pytest

from travel_agent.agent.grounding import NO_ANSWER, policy_answer
from travel_agent.agent.qdrant import policy_context
from travel_agent.bench.rag_grounding import EVIDENCE
from travel_agent.bench.rag_grounding_summary import summarize
from travel_agent.rag.corpus import policy_chunks, policy_entries


@pytest.fixture(scope="module")
def corpus():
    return {entry["document_id"]: entry for entry in policy_entries(policy_chunks())}


def test_only_shown_rules_receive_labels_and_source_numbers():
    entries = [
        {"source": "large", "text": "x" * 1000},
        {"source": "short", "title": "Рейсы", "section": "Время",
         "text": "Рейсы\nВремя\n1. До 07:00.\n2. После 23:00."},
    ]
    text, shown = policy_context(entries, max_chars=100)
    assert text == "Рейсы / Время\n- [A] До 07:00.\n- [B] После 23:00."
    assert len(shown) == 1 and shown[0]["rank"] == 1
    assert "rules" not in entries[1]
    _, extended = policy_context([{"source": "s", "text": "\n".join(map(str, range(28)))}])
    assert extended[0]["rules"]["AA"] == "26"


@pytest.mark.parametrize(("label", "question", "expected"), [
    ("A", "Вылет в 06:59 ранний?", "Вылет в 06:59 ранний."),
    ("A", "Вылет в 07:00 ранний?", "Вылет в 07:00 не ранний."),
    ("B", "Прилёт в 23:00 ночной?", "Прилёт в 23:00 ночной."),
    ("B", "Прилёт в 05:59 ночной?", "Прилёт в 05:59 ночной."),
    ("B", "Прилёт в 06:00 ночной?", "Прилёт в 06:00 не ночной."),
    ("D", "Длинная ли пересадка 4 часа?", "Пересадка не считается длинной."),
    ("D", "Стыковка 4,5 часа длинная?", "Пересадка считается длинной."),
    ("G", "Тур дороже на 10%?", "Доплата 10% в пределах порога."),
    ("G", "Тур дороже на 10,1%?", "Доплата 10,1% выше порога."),
])
def test_thresholds_use_the_selected_policy(corpus, label, question, expected):
    _, shown = policy_context([corpus["05_agent_behavior_03"]])
    rule = shown[0]["rules"][label]
    answer, status = policy_answer(question, f"[{label.lower()}] {rule}", shown)
    assert status == "verified"
    assert answer.decision_rationale.startswith(expected)
    assert answer.decision_rationale.endswith(" [1]")
    if label == "G":
        assert "не более 10%" in answer.decision_rationale
        assert "ключевые ограничения" in answer.decision_rationale


def test_recover_unique_quote_and_escaped_newline(corpus):
    _, shown = policy_context([corpus["02_baggage_and_fares_02"], corpus["04_package_tours_01"]])
    time, tour = shown[0]["rules"]["A"], shown[1]["rules"]["G"]
    answer, status = policy_answer(
        "Что считается ранним вылетом и когда искать тур под ключ?",
        f"[A] {time}\\n[A] {tour}", shown,
    )
    assert status == "verified"
    assert answer.decision_rationale.splitlines() == [f"{time} [1]", f"{tour} [2]"]
    assert answer.rule_refs[1].document_id == "04_package_tours_01"


def test_near_match_cannot_change_negation_or_percentage(corpus):
    _, shown = policy_context([corpus["02_baggage_and_fares_03"]])
    rule = shown[0]["rules"]["A"]
    changed = rule.replace("менее 15%", "более 25%").replace("не молча", "молча")
    answer, status = policy_answer("Как выбрать тариф с багажом?", f"[A] {changed}", shown)
    assert status == "verified" and answer.decision_rationale == f"{rule} [1]"


@pytest.mark.parametrize(("question", "raw"), [
    ("Какая доплата за прямой рейс?", "[F] {F}"),
    ("Оплатят ли такси при ночном прилёте?", "[B] {B}"),
    ("Сколько стоит провоз багажа?", "[F] {F}"),
    ("Когда вылет ранний?", "[Z] {A}"),
    ("Когда вылет ранний?", "[A] Бесплатный рейс FL-999."),
    ("Когда вылет ранний?", "[A] {A}\nNO_ANSWER"),
    ("Когда вылет ранний?", "[A] {A}\n" * 5),
])
def test_wrong_attribute_or_unverifiable_response_abstains(corpus, question, raw):
    _, shown = policy_context([corpus["05_agent_behavior_03"]])
    answer, _ = policy_answer(question, raw.format_map(shown[0]["rules"]), shown)
    assert answer.decision_rationale == NO_ANSWER
    assert not answer.rule_refs


def test_rebuild_paired_results_offline():
    result = summarize()
    recorded = json.loads((EVIDENCE / "rag-grounding-summary.json").read_text(encoding="utf-8"))
    assert result == recorded
    assert result["review_matches"]
    for variant in ("numbered", "bullets", "grounded"):
        group = result["groups"]["holdout"][variant]["hybrid"]
        assert group["review_pass"] <= group["cited_all"] <= group["retrieved_all"] <= group["n"]
        assert result["groups"]["holdout_negative"][variant]["hybrid"]["n"] == 12
