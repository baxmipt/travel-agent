"""Opt-in checks with real E5 weights, separate from fast offline unit tests."""

import os
import unittest
from pathlib import Path

from travel_agent.rag import TravelRAG
from travel_agent.rag.evaluation import evaluate

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.environ.get("TRAVEL_RAG_SEMANTIC_TESTS") == "1",
                     "Set TRAVEL_RAG_SEMANTIC_TESTS=1 and install rag-semantic to run real E5")
class SemanticIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rag = TravelRAG(mode="hybrid", cache_path=ROOT / ".cache/rag/semantic-test-vectors.json")

    def test_policy_retrieval_with_real_embeddings(self):
        report = evaluate(self.rag, ROOT / "data/rag_eval/retrieval.jsonl", k=3)
        self.assertGreaterEqual(report["metrics"]["recall@3"], 0.9)
        self.assertGreaterEqual(report["metrics"]["mrr@3"], 0.8)

    def test_paraphrases(self):
        cases = [
            ("Когда самолёт прибывает слишком поздно для семьи с маленьким ребёнком?",
             "02_baggage_and_fares.md", "Время вылета и пересадки"),
            ("Оформить отдых одним готовым пакетом или собирать всё отдельно?",
             "04_package_tours.md", "Когда предлагать тур"),
            ("Гостиница у дискотеки подойдёт тому, кто хочет тишины?",
             "03_hotel_policy.md", "Расположение и тип отдыха"),
        ]
        for query, source, section in cases:
            with self.subTest(query=query):
                found = {(hit.chunk.source, hit.chunk.section) for hit in self.rag.search(query, 3)}
                self.assertIn((source, section), found)


if __name__ == "__main__":
    unittest.main()
