"""Offline checks for live experiment evidence. Never contact the model in tests."""

import pytest

from travel_agent.bench.rag_answers import MAX_CALLS, TOKEN_CAP, reserve, without_list_numbers
from travel_agent.bench.rag_live_summary import cited_all, summarize


def test_bullets_preserve_links_decimals_and_times():
    sample = "[1] file\n1. Ночью с 23:00.\n12. Рейтинг 7.5.\n[2] file"
    expected = "[1] file\n- Ночью с 23:00.\n- Рейтинг 7.5.\n[2] file"
    assert without_list_numbers(sample) == expected


def test_reserve_stops_before_budget():
    reserve("Как вернуть билет?", 0, 0)
    for payload, spent, count in (("x", TOKEN_CAP - 50, 0), ("x", 0, MAX_CALLS),
                                  ("Я" * 8000, 0, 0)):
        with pytest.raises(RuntimeError, match="budget"):
            reserve(payload, spent, count)


def test_citation_coverage_checks_each_fact():
    row = {"sources": ["a", "duplicate_a", "b"], "answer": "Факт [1, 2]"}
    targets = [["a", "duplicate_a"], ["b"]]
    assert not cited_all(row, targets)
    assert cited_all(dict(row, answer="Факты [2, 3]"), targets)
    assert not cited_all(dict(row, answer="Факты [1, 3, 5]"), targets)


def test_saved_live_experiment_integrity():
    result = summarize()
    for name in ("numbered", "bullets"):
        for mode, counts in result[name]["modes"].items():
            assert counts["challenge"] == 44
            assert counts["negative"] == 12
            assert counts["near_miss"] == (12 if mode == "hybrid" else 0)
            assert counts["all_cited"] <= counts["passed_filter"] <= counts["challenge"]
    assert result["total"]["total_tokens"] <= TOKEN_CAP
    assert result["total"]["calls"] <= MAX_CALLS
