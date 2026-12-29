"""Clause retrieval and audit regression checks. No external API or model weights needed."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage

from travel_agent.agent.compound import answer_question, include_exceptions
from travel_agent.agent.graph import build_graph
from travel_agent.agent.grounding import NO_ANSWER
from travel_agent.agent.mcp_clients import ToolClients
from travel_agent.agent.prompts import RECHECK_PROMPT, ParsedIntent
from travel_agent.bench.rag_answers import MAX_CALLS, TOKEN_CAP
from travel_agent.bench.rag_recovery_audit import SHEET, SUMMARY, audit, read, score
from travel_agent.rag import clauses
from travel_agent.rag.clauses import ClauseIndex


def section(name, *lines):
    return {"document_id": name, "chunk_id": name, "source": name + ".md", "title": "Справка",
            "section": name, "text": "\n".join(["Справка", name, *lines])}


def test_default_hybrid_keeps_the_additional_index_local():
    assert isinstance(ToolClients(rag_mode="hybrid").clause_index, ClauseIndex)
    assert ToolClients(rag_mode="bm25").clause_index is None


def test_graph_checks_selected_evidence_and_counts_both_calls(monkeypatch):
    tools = ToolClients(rag_mode="hybrid")
    tools.qdrant_find = AsyncMock(return_value=[section("alpha", "Закрыто.")])
    index = ClauseIndex([section("beta", "В соседнем павильоне доступна фотопечать.")])
    monkeypatch.setattr(index, "_dense", lambda q: [])
    tools.clause_index = index
    model, parser = AsyncMock(), AsyncMock()
    parser.ainvoke.return_value = {"parsed": ParsedIntent(intent_type="info"), "raw": AIMessage(content="")}
    model.ainvoke.side_effect = [
        AIMessage(content=text, usage_metadata={"input_tokens": 7, "output_tokens": 3, "total_tokens": 10})
        for text in ("[A]", "RULE")
    ]
    graph = build_graph(model, tools, intent_model=parser)
    state = asyncio.run(graph.ainvoke({"turn": {"query": "Где доступна фотопечать?"}},
                                     {"configurable": {"thread_id": "clause"}}))
    assert state["spent_tokens"] == 20
    assert state["answer"]["decision_rationale"] == "В соседнем павильоне доступна фотопечать. [1]"
    assert state["answer"]["rule_refs"][0]["document_id"] == "beta"


def test_recheck_requires_evidence_outside_first_results_or_abstention(monkeypatch, tmp_path):
    a = section("alpha", "1. Выдача пропуска.", "2. Пропуск забирают на входе.")
    b = section("beta", "1. Велосипед сдаётся в автоматическую камеру.")
    index = ClauseIndex([a, b])
    monkeypatch.setattr(clauses, "ROOT", tmp_path)
    assert not index.missing_match("Велосипед", [a])
    assert not index.missing_match("Велосипед и камера", [b])
    assert index.missing_match("Велосипед и камера", [a])
    assert asyncio.run(index.lookup("Велосипед", [a], False)) == []
    matches = asyncio.run(index.lookup("Велосипед", [a], True))
    assert index._unavailable and len(matches) == 1
    assert matches[0]["text"] == "Велосипед сдаётся в автоматическую камеру."
    assert matches[0]["document_id"] == "beta"
    assert index.rank("Зонт") == []


def test_fusion_retains_both_hits_and_prioritizes_sibling_exception(monkeypatch):
    override = "В случае противоречия действует специальный график."
    a = section("alpha", *(f"Общее положение {i}." for i in range(10)), override)
    b = section("beta", "Ремонт велосипеда разрешён.")
    index = ClauseIndex([a, b])
    monkeypatch.setattr(index, "_dense", lambda query: [0, 1, 2, 3, 4, 5])
    hits = index.rank("Ремонт велосипеда")
    assert [h["document_id"] for h in hits] == ["alpha", "beta"]
    lines = hits[0]["text"].splitlines()
    assert lines[0] == override and len(lines) == 8
    assert all(line in a["text"].splitlines() for line in lines)


def test_exception_requires_same_section_and_outcome():
    page = {"rules": {"A": "В общем случае применяется режим `open`.",
                      "B": "Льгота имеет приоритет над режимом `open`.",
                      "C": "Категория имеет приоритет над режимом `closed`."}}
    other = {"rules": {"D": "Регистрация имеет приоритет над режимом `open`."}}
    assert include_exceptions(["A"], [page, other]) == ["B", "A"]
    assert include_exceptions(["B", "A"], [page, other]) == ["B", "A"]
    assert include_exceptions(["C"], [page, other]) == ["C"]


@pytest.mark.parametrize("selection", ("[Z]", "[A] [Y]", "[A] Дописанный факт.", "[A][A][A]", "NO_ANSWER"))
def test_invalid_recheck_does_not_replace_first_verified_answer(selection):
    first = section("alpha", "Самокат оставляют у стойки.")
    other = section("beta", "Самокат можно взять с собой.")
    model = AsyncMock(side_effect=["[A] Самокат оставляют у стойки.", selection])
    lookup = AsyncMock(return_value=[other])
    answer, status = asyncio.run(answer_question(
        "Где оставить самокат?", AsyncMock(return_value=[first]), model, lookup=lookup))
    assert status == "verified" and answer.decision_rationale == "Самокат оставляют у стойки. [1]"
    assert [r.document_id for r in answer.rule_refs] == ["alpha"]
    assert model.await_args.args[-1] == RECHECK_PROMPT and model.await_count == 2


def test_only_selected_clause_is_rendered_and_source_number_is_local():
    a, b = section("alpha", "Пункт приёма закрыт."), section("beta", "Справа есть ячейки.")
    lookup = AsyncMock(return_value=[a, b])
    model = AsyncMock(side_effect=["NO_ANSWER", "[B]"])
    answer, status = asyncio.run(answer_question(
        "Где ячейки?", AsyncMock(return_value=[a]), model, lookup=lookup))
    assert status == "verified" and answer.decision_rationale == "Справа есть ячейки. [2]"
    assert answer.rule_refs[1].document_id == "beta"
    assert lookup.await_args.args[-1] is True


def test_no_extra_call_for_missing_context_or_compound_question():
    lookup = AsyncMock()
    model = AsyncMock(return_value="NO_ANSWER")
    for q, hits in [("Где ячейки?", []),
                    ("Где ячейки? Когда открыто?", [section("alpha", "Справа есть ячейки.")])]:
        answer, _ = asyncio.run(answer_question(q, AsyncMock(return_value=hits), model, lookup=lookup))
        assert not answer.rule_refs and answer.decision_rationale == NO_ANSWER
    lookup.assert_not_awaited()
    assert model.await_count == 2


def test_audit_checks_specific_clause_and_citation_even_for_negative_cases():
    row = {"case": "example", "status": "verified", "abstained": False,
           "answer": "Склад закрыт. [1]", "sources": ["a"]}
    rules = {"a#1": "Склад закрыт.", "a#2": "Офис открыт."}
    case = {"question": "Работает ли офис?", "required": [["a#2"]]}
    assert not score(row, case, rules)[0]
    with pytest.raises(ValueError, match="Untraceable"):
        score(dict(row, sources=[]), dict(case, required=[]), rules)


def test_recorded_paired_generation_replays_and_review_matches():
    summary, sheet = asyncio.run(audit())
    assert summary == read(SUMMARY) and sheet == SHEET.read_text(encoding="utf-8")
    assert summary["review_matches"]
    assert summary["used_calls"] <= summary["calls"] <= MAX_CALLS
    assert summary["used_tokens"] <= summary["usage"]["total_tokens"] <= TOKEN_CAP
    for variant, stats in summary["groups"]["blind"].items():
        checks = summary["raw_markdown"][variant]
        assert checks["verbatim"] > 0 and all(c["claim"] for c in checks["derived"])
        assert 0 <= stats["masked_pass"] <= stats["n"] == 32
        assert summary["groups"]["original"][variant]["n"] == summary["archive"]["n"]
