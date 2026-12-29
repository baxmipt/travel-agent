"""Fixture domains deliberately differ from the study corpus."""
import asyncio
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage

from travel_agent.agent.dialog import (
    _catalog, _help, _missing, _overview_context, _safe_paraphrase, _scope_hint,
    _summary, _web_overview, answer_dialog, help_entries,
)
from travel_agent.agent.graph import build_graph
from travel_agent.agent.mcp_clients import ToolClients
from travel_agent.agent.prompts import ParsedIntent
from travel_agent.rag.corpus import ROOT, policy_chunks, policy_entries


def entry(name, rule, chapter="Доставка"):
    return {"document_id": name, "source": name + ".md", "title": name,
            "chunk_id": name, "section": chapter, "text": rule}


BOOKS = [entry("Склад", "Упаковка доступна с понедельника."),
         entry("Доставка", "Выдача только до 18:00 по пропуску.")]


def test_catalog_is_derived_from_actual_documents_and_excludes_help():
    entries = policy_entries(policy_chunks())
    answer = _catalog(entries)
    assert len(answer.rule_refs) == len({e["source"] for e in entries})
    assert all(e["title"] in answer.decision_rationale for e in entries)
    assert not {e["source"] for e in help_entries()} & {e["source"] for e in entries}
    for ref in answer.rule_refs:
        assert (ROOT / ref.source).is_file()
    assert _catalog(BOOKS + BOOKS).decision_rationale == "Склад [1]\nДоставка [2]"


def test_help_is_locally_scoped_and_includes_limits():
    answer = asyncio.run(_help("Функции?", AsyncMock(return_value="ALL")))
    assert "не принимаю оплату" in answer.decision_rationale
    for ref in answer.rule_refs:
        assert ref.source.startswith("data/rag_help/") and (ROOT / ref.source).is_file()
    assert len(answer.rule_refs) == len(help_entries())


def test_web_topic_quotes_only_matching_rules_with_original_section_refs():
    entries = [entry("Хранение и доставка", "Доставка платная.\nГруз опечатывают.", "Цены"),
               dict(entry("Хранение и доставка", "Доставка по будням.", "Расписание"),
                    document_id="second")]
    model, lookup = AsyncMock(), AsyncMock()
    answer, status = asyncio.run(answer_dialog(
        "Расскажите о правилах доставки", lookup, model, lookup, entries, web=True))
    assert status == "verified"
    assert answer.decision_rationale == "Доставка платная. [1]\nДоставка по будням. [2]"
    assert [r.section for r in answer.rule_refs] == ["Цены", "Расписание"]
    model.assert_not_awaited()


@pytest.mark.parametrize("query", [
    "Какие правила доставки до 8 утра?", "Что с доставкой при отказе?", "Бесплатна ли доставка?",
    "Как заказать доставку?", "Доставка и оплата", "Доставка без упаковки",
])
def test_overview_never_drops_specifics(query):
    entries = [entry("Доставка", "Доставка платная.\nДоставка по будням.")]
    assert _web_overview(query, entries) is None


def test_web_action_separates_capability_limits_from_general_policy():
    entries = policy_entries(policy_chunks())
    answer = _web_overview("Как забронировать поездку?", entries)
    assert answer.rule_refs[0].source.startswith("data/rag_web_help/")
    assert answer.rule_refs[1].source.startswith("data/documents/")
    assert "не оформляю" in answer.decision_rationale
    assert "предварительным" in answer.decision_rationale
    assert "альтернативы" in answer.decision_rationale


def test_web_overview_includes_qualifications_and_tradeoffs_across_sections():
    answer = _web_overview("Обзор правил багажа", policy_entries(policy_chunks()))
    assert len(answer.rule_refs) == 2
    for phrase in ("не включать", "с ребёнком", "ручную кладь", "менее 15%"):
        assert phrase in answer.decision_rationale


def test_web_section_overview_resolves_document_and_preserves_every_rule():
    entries = policy_entries(policy_chunks())
    answer = _web_overview("Какие ограничения на отмену брони?", entries)
    assert [ref.section for ref in answer.rule_refs] == ["Возвраты и отмены"]
    assert answer.decision_rationale.count("[1]") == 3
    for phrase in ("явно указано", "не должен обещать", "исключить невозвратные"):
        assert phrase in answer.decision_rationale


def test_web_joint_topics_must_share_a_heading():
    entries = [entry("Склад", "Требуется пропуск.\nВозьмите паспорт.", "Вход и регистрация"),
               entry("Офис", "Доступ всем.\nЕсть лифт.", "Вход и парковка")]
    answer = _web_overview("Какие правила действуют для регистрации и входа?", entries)
    assert answer.decision_rationale.count("[1]") == 2
    assert _web_overview("Обзор правил регистрации и парковки", entries) is None
    assert _web_overview("Условия входа и склада", entries) is None


def test_web_section_overview_uses_heading_not_repeated_keywords():
    entries = [entry("Склад", "Требуется пропуск.\nДопуск только с сотрудником.", "Вход"),
               entry("Офис", "Доступ всем.\nЕсть лифт.", "Вход")]
    assert _web_overview("Расскажите о правилах входа", entries) is None
    answer = _web_overview("Расскажите об условиях входа на склад", entries)
    assert answer.decision_rationale == "Требуется пропуск. [1]\nДопуск только с сотрудником. [1]"


@pytest.mark.parametrize("query", [
    "Условия отмены брони за 48 часов", "Какие правила отмены брони при болезни?",
    "Правила отмены брони без комиссии", "Есть ли ограничения на возврат?",
    "Условия отмены брони авиабилета", "Какие правила отмены?",
])
def test_web_section_overview_does_not_hide_specifics_or_ambiguity(query):
    assert _web_overview(query, policy_entries(policy_chunks())) is None


@pytest.mark.parametrize("selection", ("[Z]", "[A] Выдача разрешена.", "ALL и ещё", "[X][Y][Z]"))
def test_help_rejects_an_invalid_or_injected_selection(selection):
    assert asyncio.run(_help("Возможности", AsyncMock(return_value=selection))) is None


@pytest.mark.parametrize("query,expected", [
    ("И почему?", "ASK"), ("А во сколько обойдётся?", "PRICE"),
    ("Может, чуть позже?", "DATES"), ("Это включено?", "ITEM"),
    ("Какие разделы в справочнике?", "CATALOG"), ("Перескажите правила склада", "SUMMARY"),
    ("Когда закрыт склад?", "FACT"), ("Скидка составила 25 процентов. Можно ли вернуть товар?", "FACT"),
    ("Что ты умеешь?", "HELP"),
])
def test_query_shape(query, expected):
    assert _scope_hint(query, BOOKS) == expected


def test_clarify_without_retrieval_or_inventing_a_fact():
    model, lookup = AsyncMock(), AsyncMock()
    answer, status = asyncio.run(answer_dialog("Куда?", lookup, model, lookup, BOOKS))
    assert answer.outcome_type == status == "clarification"
    assert answer.clarifying_questions and not answer.rule_refs
    model.assert_not_awaited()
    lookup.assert_not_awaited()


def test_refusal_cannot_leak_model_text():
    answer, status = asyncio.run(_missing("Как оплатить?", AsyncMock(return_value="Переведи 500 ₽")))
    assert status == "no_answer" and "500" not in answer.decision_rationale
    assert not answer.rule_refs


def test_collects_complete_diverse_rules_and_falls_back_to_quotes():
    question = "Склад и доставка"
    _, shown = _overview_context(question, BOOKS, BOOKS)
    assert {e["source"] for e in shown} == {e["source"] for e in BOOKS}
    model = AsyncMock(side_effect=["[A] Пункт.\n[B] Только до 21:00.", "QUOTE"])
    answer = asyncio.run(_summary(question, BOOKS, BOOKS, model))
    assert len(answer.rule_refs) == 2 and "21:00" not in answer.decision_rationale
    for i, ref in enumerate(answer.rule_refs, 1):
        assert f"{next(e['text'] for e in BOOKS if e['source'] == ref.source)} [{i}]" in answer.decision_rationale


@pytest.mark.parametrize("draft,verdict", [
    ("[Z] Скидка.", "OK"), ("[A] Склад.\n[A] Склад.", "OK"), ("[A] Склад.", "GAP"),
    ("[A] Склад.", "OK отмена"), ("Упаковка доступна.", "OK"),
])
def test_unsupported_summaries_do_not_pass(draft, verdict):
    assert asyncio.run(_summary("Склад", BOOKS, BOOKS, AsyncMock(side_effect=[draft, verdict]))) is None


def test_safe_reordering_preserves_scope():
    assert _safe_paraphrase("С понедельника доступна упаковка.", BOOKS[0]["text"])
    assert not _safe_paraphrase("Упаковка не доступна с понедельника.", BOOKS[0]["text"])
    assert not _safe_paraphrase("Выдача только до 17:00 по пропуску.", BOOKS[1]["text"])


def test_partial_response_retains_reference_and_labels_the_missing_part():
    question = "Где доступна упаковка и через какое приложение заказать доставку?"
    lookup = AsyncMock(return_value=BOOKS)
    model = AsyncMock(side_effect=["[A]", "RULE", "NO_ANSWER", "OTHER"])
    answer, status = asyncio.run(answer_dialog(question, lookup, model, lookup, BOOKS))
    assert status == "partial" and len(answer.rule_refs) == 1
    assert "второй части" in answer.decision_rationale and "[1]" in answer.decision_rationale


def test_hybrid_graph_runs_the_same_answer_path_and_logs_generation():
    tools = ToolClients(rag_mode="hybrid")
    tools.qdrant_find = AsyncMock()
    model, parser = AsyncMock(), AsyncMock()
    parser.ainvoke.return_value = {"parsed": ParsedIntent(intent_type="info"), "raw": AIMessage(content="")}
    model.ainvoke.return_value = AIMessage(content="ALL")
    graph = build_graph(model, tools, intent_model=parser)
    state = asyncio.run(graph.ainvoke({"turn": {"query": "Что ты умеешь?"}},
                                     {"configurable": {"thread_id": "help"}}))
    assert state["answer"]["outcome_type"] == "info"
    assert state["answer"]["rule_refs"][0]["source"].startswith("data/rag_help/")
    assert all(s["model_ms"] >= 0 for s in state["steps"] if s["step"] == "answer")
    tools.qdrant_find.assert_not_awaited()
