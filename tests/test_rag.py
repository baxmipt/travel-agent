"""Offline checks for the shared index, fusion, fallback and evaluation."""

import json
from unittest.mock import AsyncMock, Mock

import pytest

from travel_agent.agent.graph import Trace, _search_rules
from travel_agent.agent.mcp_clients import ToolClients
from travel_agent.agent.qdrant import prepare_context
from travel_agent.bench.rag_compare import REPORT, choose, digest, read_cases, score
from travel_agent.rag.corpus import DOCUMENTS, load_chunks, policy_chunks, policy_entries
from travel_agent.rag.embeddings import DenseIndex
from travel_agent.rag.retrieval import reciprocal_rank_fusion, words
from travel_agent.rag.search import DEFAULT_MODE, MODES, PolicySearch


@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_sections_reproduce_policy_lines():
    chunks = policy_chunks()
    assert len({c.source for c in chunks}) == 5
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    for chunk in chunks:
        lines = (DOCUMENTS / chunk.source).read_text(encoding="utf-8").splitlines()
        assert chunk.text == "\n".join(lines[chunk.line_start - 1:chunk.line_end])


def test_chunking_preserves_complete_exceptions_and_invalidates_changed_titles(tmp_path):
    path = tmp_path / "policy.md"
    exception = "Не обещать бесплатную отмену, если условие не подтверждено."
    path.write_text(f"# A\n## Бронь\nПравило.\n{exception}\n", encoding="utf-8")
    first = load_chunks(tmp_path, max_chars=32, overlap=8)
    assert first[1].text == exception
    path.write_text(f"# B\n## Бронь\nПравило.\n{exception}\n", encoding="utf-8")
    assert first[1].chunk_id != load_chunks(tmp_path, max_chars=32, overlap=8)[1].chunk_id


def test_morphology_and_rrf():
    assert words("бесплатно отменить гостиницу") == words("бесплатная отмена отеля")
    assert words("перелётом") == words("перелетом")
    assert words("завтра") != words("завтрак")
    scores = reciprocal_rank_fusion([[0, 0, 1], [1, 2]])
    assert scores[0] == pytest.approx(1 / 61)
    assert scores[1] == pytest.approx(1 / 62 + 1 / 61)


@pytest.mark.anyio
async def test_hybrid_combines_deduplicates_and_reranks():
    search = PolicySearch("hybrid")
    search._local = Mock(return_value=[1, 2, 0, 4])
    remote = AsyncMock(return_value=[search.entries[i] for i in [3, 0, 0, 1, 5]])
    hits = await search.search("бронь", remote)
    assert [r["rank"] for r in hits] == [1, 2, 3]
    assert [r["chunk_id"] for r in hits[:2]] == [search.entries[i]["chunk_id"] for i in (1, 0)]
    assert len({r["chunk_id"] for r in hits}) == 3
    assert await search.search("  ", remote) == []
    remote.assert_awaited_once()


@pytest.mark.anyio
async def test_stale_index_fails_experiment_but_runtime_uses_local(monkeypatch):
    stale = AsyncMock(return_value=[{"chunk_id": "obsolete"}])
    with pytest.raises(ValueError, match="Stale"):
        await PolicySearch("hybrid").search("багаж", stale)
    monkeypatch.setattr("travel_agent.agent.mcp_clients.qdrant_find", stale)
    tools = ToolClients(rag_mode="hybrid")
    query = "Можно ли бесплатно отменить бронирование?"
    hits = await tools.qdrant_find(query)
    assert tools.rag_mode == "bm25"
    assert hits == await PolicySearch("bm25").search(query)
    assert "Возвраты и отмены" in [h["section"] for h in hits]


@pytest.mark.anyio
async def test_local_modes_and_missing_tools():
    search = PolicySearch("bm25")
    assert not search.remote_limit
    assert await search.search("а и в") == []
    assert await search.search("Как сварить борщ?") == []
    tools = Mock(qdrant_find=AsyncMock(side_effect=RuntimeError))
    trace = Trace()
    assert await _search_rules(tools, "багаж", trace) == []
    assert trace.steps[-1]["step"] == "rule_search_failed"
    with pytest.raises(ValueError, match="TRAVEL_RAG_MODE"):
        PolicySearch("unknown")


def test_e5_cache_and_shape_validation(tmp_path):
    encoder = Mock(cache_key="model-1")
    encoder.passages.return_value = [[2, 0]]
    encoder.query.return_value = [1, 0]
    cache = tmp_path / "vectors.json"
    chunks = policy_chunks()[:1]
    DenseIndex(chunks, encoder, cache)
    assert DenseIndex(chunks, encoder, cache).scores("запрос") == [1.0]
    encoder.passages.assert_called_once()
    encoder.cache_key = "model-2"
    index = DenseIndex(chunks, encoder, cache)
    assert encoder.passages.call_count == 2
    encoder.query.return_value = [1]
    with pytest.raises(ValueError, match="dimensions"):
        index.scores("запрос")


def test_context_omits_whole_section_and_renumbers():
    small = {"rank": 2, "text": "Короткое правило", "source": "a.md"}
    large = dict(small, rank=1, text="Б" * 100)
    context, included = prepare_context([large, small], max_chars=40)
    assert context.startswith("[1]") and large["text"] not in context
    assert included == [dict(small, rank=1)]


def test_metrics_do_not_count_aliases_twice():
    result = score(["a", "alias", "x", "b"], [["a", "alias"], ["b"]])
    assert result["recall"] == .5 and result["hit"] == 1 and result["complete"] == 0
    assert result["mrr"] == 1 and 0 < result["ndcg"] < 1
    assert score(["x"], [["y"]])["ndcg"] == 0


def test_report_matches_labels_and_runtime():
    entries = policy_entries(policy_chunks())
    cases = read_cases(entries)
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    assert (digest(entries), digest(cases)) == (report["corpus_sha256"], report["cases_sha256"])
    assert report["winner"] == choose(report["metrics"]) == DEFAULT_MODE
    for mode in MODES:
        split = [c for c in cases if c["split"] == "challenge"]
        rows = [score(report["rankings"][c["id"]][mode], c["targets"]) for c in split]
        for metric in rows[0]:
            assert sum(r[metric] for r in rows) / len(rows) == pytest.approx(
                report["metrics"][mode]["challenge"][metric]
            )
