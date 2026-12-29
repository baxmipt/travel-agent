"""The relevance check receives verbatim evidence only, without the model's prior answer."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from travel_agent.agent.grounding import NO_ANSWER
from travel_agent.agent.qdrant import policy_context
from travel_agent.agent.semantic import SELECT, VERIFY, answer_with_support, candidates, opposite_limit, select_evidence


def entry(doc, text):
    return {"title": "Справочник", "section": "Доставка", "source": doc + ".md",
            "document_id": doc, "chunk_id": doc, "text": text}


ITEM = "Посылки выдаются по паспорту."
OTHER = "Упаковка доступна на складе."
QUERY = "Что нужно для получения посылки?"


@pytest.mark.parametrize("query,text,mismatch", [
    ("Каков минимум для заказа?", "Не более 20 штук.", True),
    ("Какая максимальная длительность занятия?", "Занятия от 15 минут.", True),
    ("Какова нижняя граница?", "Не менее 15 литров.", False),
    ("Какой максимум разрешён?", "От 5 до 10 листов.", False),
    ("Можно ли заказать по минимальной цене?", "Доступно до 5 товаров.", False),
    ("Какая минимальная длина?", "Есть 12 образцов.", False),
])
def test_one_sided_limits_must_match(query, text, mismatch):
    assert opposite_limit(query, text) is mismatch


def test_merge_keeps_complete_rules_deduplicated_in_their_section():
    context, shown = candidates([entry("a", ITEM + "\n" + OTHER)], [entry("a", ITEM)])
    assert len(shown) == 1
    assert context.count(ITEM) == context.count(OTHER) == 1
    assert list(shown[0]["rules"].values()) == [ITEM, OTHER]


@pytest.mark.parametrize("selection", ("[A]", "[a] " + ITEM, "  [A]\n"))
def test_support_check_cannot_see_other_hits_or_the_first_completion(selection):
    model = AsyncMock(side_effect=[selection, "RULE"])
    primary = AsyncMock(return_value=[entry("first", OTHER)])
    extra = AsyncMock(return_value=[entry("second", ITEM)])
    answer, status = asyncio.run(answer_with_support(QUERY, primary, model, extra))
    assert answer.decision_rationale == ITEM + " [1]" and status == "verified"
    assert [r.document_id for r in answer.rule_refs] == ["second"]
    first, second = [call.args for call in model.await_args_list]
    assert first[2] == SELECT and OTHER in first[1]
    assert second[0] == QUERY and second[2] == VERIFY
    assert ITEM in second[1] and OTHER not in second[1]


@pytest.mark.parametrize("selection", ("", "[X]", "[A] [Z]", "[A] [A] [A] [A] [A]",
                                       "NO_ANSWER", "[A] Паспорт не нужен.", "Ответ [A]"))
def test_generated_facts_and_unknown_labels_cannot_reach_verifier(selection):
    _, shown = policy_context([entry("a", ITEM)])
    assert select_evidence(QUERY, selection, shown) == []


@pytest.mark.parametrize("verdict", ("GAP", "NO_ANSWER", "ALLOW GAP", "RULE\nлишнее", "", None))
def test_unsupported_claim_is_rejected_without_citations(verdict):
    model = AsyncMock(side_effect=["[A]", verdict])
    answer, status = asyncio.run(answer_with_support(
        "Каким транспортом доставляют посылки?", AsyncMock(return_value=[entry("a", ITEM)]),
        model, AsyncMock(return_value=[])))
    assert status == "no_answer" and answer.decision_rationale == NO_ANSWER
    assert not answer.rule_refs


def test_only_unsupported_part_is_refused():
    model = AsyncMock(side_effect=["[A]", "GAP", "[A]", "RULE"])
    extra = AsyncMock()
    answer, status = asyncio.run(answer_with_support(
        "Где склад? Что нужно для получения посылки?", AsyncMock(return_value=[entry("a", ITEM)]),
        model, extra))
    assert status == "partial" and answer.decision_rationale.startswith(ITEM + " [1]")
    assert "По первой части" in answer.decision_rationale
    assert len(answer.rule_refs) == 1
    extra.assert_not_awaited()


def test_no_search_context_and_no_evidence_are_safe_to_refuse():
    model, extra = AsyncMock(return_value="NO_ANSWER"), AsyncMock(return_value=[])
    for hits in ([], [entry("x", ITEM)]):
        answer, status = asyncio.run(answer_with_support(QUERY, AsyncMock(return_value=hits), model, extra))
        assert not answer.rule_refs and status == "no_answer"
    assert model.await_count == extra.await_count == 1


@pytest.mark.parametrize("verdict", ("DENY", "ALLOW", "RULE"))
def test_direct_negative_answers_are_distinct_from_missing_information(verdict):
    text = {"DENY": "Съёмка запрещена.", "ALLOW": "Съёмка разрешена.",
            "RULE": "Съёмка разрешена только при наличии пропуска."}[verdict]
    answer, status = asyncio.run(answer_with_support(
        "Можно ли снимать?", AsyncMock(return_value=[entry("x", text)]),
        AsyncMock(side_effect=["[A]", verdict]), AsyncMock(return_value=[])))
    assert status == "verified" and answer.decision_rationale == text + " [1]"


def test_frozen_sample_and_saved_generations_are_reproducible():
    from travel_agent.bench.rag_answers import TOKEN_CAP
    from travel_agent.bench.rag_semantic_audit import SHEET, SUMMARY, VARIANTS, audit, read

    metrics, sheet = asyncio.run(audit())
    assert metrics == read(SUMMARY) and sheet == SHEET.read_text(encoding="utf-8")
    assert metrics["review_matches"]
    assert metrics["combined"]["total_tokens"] <= 2 * TOKEN_CAP
    for v in VARIANTS:
        groups = metrics["groups"]
        supported, unsupported = groups["supported"][v], groups["unsupported"][v]
        assert supported["n"] == unsupported["n"] == 28
        assert groups["all"][v]["n"] == 64 and groups["mixed"][v]["n"] == 8
        assert 0 <= metrics["pairs"][v] <= min(supported["passed"], unsupported["passed"])
        assert unsupported["abstained"] == unsupported["passed"]
        assert groups["all"][v]["reviewed_pass"] <= 64
