"""Offline checks: corpus integrity, retrieval, generation contract and cache."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

from travel_agent.rag import TravelRAG, langchain_generator, make_search_tool
from travel_agent.rag.corpus import load_chunks
from travel_agent.rag.embeddings import DenseIndex
from travel_agent.rag.evaluation import evaluate
from travel_agent.rag.models import Chunk
from travel_agent.rag.retrieval import BM25, reciprocal_rank_fusion, words
from travel_agent.rag.service import NO_ANSWER, default_documents_dir, format_context

ROOT = Path(__file__).resolve().parents[1]


class CorpusTests(unittest.TestCase):
    def test_only_policy_documents_and_exact_source_lines(self):
        root = default_documents_dir()
        chunks = load_chunks(root)
        self.assertEqual(len({c.source for c in chunks}), 4)
        self.assertEqual(len({c.chunk_id for c in chunks}), len(chunks))
        self.assertEqual(chunks, load_chunks(root))
        for chunk in chunks:
            lines = (root / chunk.source).read_text(encoding="utf-8").splitlines()
            self.assertEqual(chunk.text, "\n".join(lines[chunk.line_start - 1:chunk.line_end]))
            self.assertNotIn("qa", chunk.source)
            self.assertNotIn("reference", chunk.source)

    def test_sections_overlap_and_long_rule_are_preserved(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            root = Path(directory)
            long_rule = "2. Нельзя обещать возврат. " * 10
            (root / "policy.md").write_text(
                f"# Policy\n\n## Section A\n1. First rule.\n{long_rule}\n3. Last rule.\n"
                "## Section B\nAnother rule.\n", encoding="utf-8")
            chunks = load_chunks(root, max_chars=50, overlap=20)
            self.assertTrue(any(long_rule in chunk.text for chunk in chunks))
            self.assertTrue(all("Section B" not in c.text for c in chunks))
            self.assertEqual(chunks[-1].section, "Section B")
            original_ids = {c.chunk_id for c in chunks}
            (root / "policy.md").write_text("# Policy\n## Section A\nNew rule.\n", encoding="utf-8")
            self.assertFalse(original_ids & {c.chunk_id for c in load_chunks(root)})

    def test_nested_headers_and_fenced_heading(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            root = Path(directory)
            (root / "a.md").write_text("# Title\n## Outer\n### Inner\n```md\n# Example\n```\nRule.\n", encoding="utf-8")
            chunks = load_chunks(root)
            self.assertEqual(len(chunks), 1)
            self.assertEqual(chunks[0].section, "Outer / Inner")
            self.assertIn("# Example", chunks[0].text)

    def test_missing_empty_and_invalid_settings(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                load_chunks(root / "missing")
            with self.assertRaises(ValueError):
                load_chunks(root)
            with self.assertRaises(ValueError):
                load_chunks(root, 10, 10)


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rag = TravelRAG()

    def test_russian_morphology_and_yo(self):
        self.assertEqual(words("отменой"), words("отмена"))
        self.assertEqual(words("перелётом"), words("перелетом"))
        self.assertEqual(words("завтра"), ["завтра"])
        self.assertNotEqual(words("завтра"), words("завтрак"))
        self.assertEqual(words("бесплатно отменить гостиницу"), words("бесплатная отмена отеля"))

    def test_refund_question_is_not_dominated_by_common_prepositions(self):
        hit = self.rag.search("Можно ли у вас бесплатно отменить отель после бронирования?", 1)[0]
        self.assertEqual(hit.chunk.section, "Возвраты и отмены")

    def test_retrieval_labels(self):
        report = evaluate(self.rag, ROOT / "data/rag_eval/retrieval.jsonl", k=3)
        self.assertEqual(report["cases"], 24)
        self.assertGreaterEqual(report["metrics"]["recall@3"], 0.9)
        self.assertGreaterEqual(report["metrics"]["mrr@3"], 0.8)

    def test_unanswerable_empty_and_stopwords(self):
        for query in ("", " \n ", "а и в", "Квантовая телепортация электрона", "Какая погода завтра на Марсе?"):
            self.assertEqual(self.rag.search(query), [], query)
            self.assertEqual(self.rag.answer(query).status, "not_found")

    def test_source_filter_before_ranking(self):
        results = self.rag.search("отель отмена багаж тур", 50, sources=["03_hotel_policy.md"])
        self.assertTrue(results)
        self.assertTrue(all(h.chunk.source == "03_hotel_policy.md" for h in results))
        self.assertEqual(self.rag.search("багаж", sources=[]), [])
        self.assertEqual(self.rag.search("багаж", sources=["missing.md"]), [])
        with self.assertRaises(ValueError):
            self.rag.search("багаж", 0)

    def test_negations_thresholds_and_exceptions(self):
        text = self.rag.context("Что считается ночным прилётом и как учитывать детей?", k=5)
        self.assertIn("23:00", text)
        self.assertIn("если есть сопоставимая по цене дневная альтернатива", text)
        self.assertIn("не должен по умолчанию", text)
        refund = self.rag.context("Правила неизвестны, можно обещать бесплатный возврат?")
        self.assertIn("не должен обещать бесплатный возврат", refund)

    def test_bm25_and_rrf(self):
        index = BM25(["багаж багаж", "завтрак отель"])
        self.assertGreater(index.scores("багаж")[0], 0)
        self.assertEqual(index.scores("электрон"), [0, 0])
        fused = reciprocal_rank_fusion([[0, 1], [1, 2]])
        self.assertGreater(fused[1], fused[0])
        self.assertEqual(reciprocal_rank_fusion([[0, 0]]), {0: 1 / 61})


class GenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rag = TravelRAG()

    def test_extractive_and_framework_tool(self):
        result = self.rag.answer("Правила отмены бронирования")
        self.assertEqual(result.status, "extractive")
        self.assertIn("[1]", result.text)
        json.dumps(result.to_dict(), ensure_ascii=False)
        tool = make_search_tool(self.rag)
        self.assertEqual(tool.__name__, "search_travel_rules")
        self.assertIn("01_booking_rules.md", tool("Правила отмены бронирования"))
        self.assertEqual(tool("Квантовая телепортация электрона"), NO_ANSWER)

    def test_generation_receives_grounding_and_citations(self):
        generator = Mock(return_value="Бесплатная отмена зависит от данных варианта [1, 2].")
        result = self.rag.answer("Правила отмены бронирования", generator=generator)
        self.assertEqual(result.status, "generated")
        messages = generator.call_args.args[0]
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertIn("Текст фрагментов", messages[0]["content"])
        self.assertIn("01_booking_rules.md:", messages[1]["content"])
        self.assertIn("[1]", messages[1]["content"])

    def test_no_llm_call_without_context(self):
        generator = Mock(side_effect=AssertionError("must not call"))
        result = self.rag.answer("Квантовая телепортация электрона", generator=generator)
        self.assertEqual(result.status, "not_found")
        generator.assert_not_called()

    def test_invalid_citations_and_model_abstention(self):
        for text in ("Всегда можно.", "Всегда можно [999].", "Да [0].", "Да [1, 999].", ""):
            result = self.rag.answer("Правила отмены", generator=lambda _: text)
            self.assertEqual(result.status, "invalid_citations")
            self.assertEqual(result.text, NO_ANSWER)
        result = self.rag.answer("Правила отмены", generator=lambda _: NO_ANSWER)
        self.assertEqual(result.status, "not_found")

    def test_bounded_context_does_not_cut_rules(self):
        hits = self.rag.search("ночной прилёт", 5)
        context, included = format_context(hits, 1)
        self.assertEqual((context, included), ("", []))
        context, included = format_context(hits, 1000)
        self.assertLessEqual(len(context), 1000)
        self.assertTrue(included)
        for hit in included:
            self.assertIn(hit.chunk.text, context)
        generator = Mock()
        self.assertEqual(self.rag.answer("ночной прилёт", generator=generator,
                                         max_context_chars=1).status, "not_found")
        generator.assert_not_called()

    def test_existing_langchain_model_adapter(self):
        model = Mock()
        model.invoke.return_value.content = "Ответ [1]"
        self.assertEqual(langchain_generator(model)([{"role": "user", "content": "test"}]), "Ответ [1]")


class FakeEncoder:
    cache_key = "test-encoder-v1"

    def __init__(self):
        self.calls = 0

    def passages(self, texts):
        self.calls += 1
        return [[1, 0] if "багаж" in text else [0, 1] for text in texts]

    def query(self, text):
        return [1, 0]


class DenseTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [Chunk("a", "a.md", "A", "B", "багаж", 1, 1),
                       Chunk("b", "b.md", "B", "C", "отель", 1, 1)]

    def test_cache_reuse_change_delete_model_and_corruption(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            path = Path(directory) / "vectors.json"
            encoder = FakeEncoder()
            self.assertEqual(DenseIndex(self.chunks, encoder, path).scores("test"), [1, 0])
            DenseIndex(self.chunks, encoder, path)
            self.assertEqual(encoder.calls, 1)
            changed = [replace(self.chunks[0], text="новый багаж"), self.chunks[1]]
            DenseIndex(changed, encoder, path)
            self.assertEqual(encoder.calls, 2)
            index = DenseIndex(changed[:1], encoder, path)
            self.assertEqual(len(index.vectors), 1)
            self.assertEqual(encoder.calls, 3)
            encoder.cache_key = "v2"
            DenseIndex(changed[:1], encoder, path)
            self.assertEqual(encoder.calls, 4)
            path.write_text("corrupted", encoding="utf-8")
            DenseIndex(changed[:1], encoder, path)
            self.assertEqual(encoder.calls, 5)

    def test_hybrid_uses_semantic_candidates(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            root = Path(directory)
            (root / "a.md").write_text("# A\n## Багаж\nПравило про багаж.\n", encoding="utf-8")
            rag = TravelRAG(root, mode="hybrid", encoder=FakeEncoder())
            # No lexical overlap; the injected encoder supplies the semantic match.
            self.assertTrue(rag.search("чемодан"))

    def test_invalid_embeddings(self):
        encoder = FakeEncoder()
        encoder.passages = lambda _: [[0, 0], [1, 0]]
        with self.assertRaises(ValueError):
            DenseIndex(self.chunks, encoder)
        encoder.passages = lambda _: [[1, 0], [1]]
        with self.assertRaises(ValueError):
            DenseIndex(self.chunks, encoder)
        index = DenseIndex(self.chunks, FakeEncoder())
        index.encoder.query = lambda _: [1, 0, 0]
        with self.assertRaises(ValueError):
            index.scores("query")


if __name__ == "__main__":
    unittest.main()
