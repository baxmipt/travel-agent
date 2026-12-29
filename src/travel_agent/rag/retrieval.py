"""Surface/lemmatized BM25; optional dense retrieval fused with RRF.

Adapted to a small policy corpus from useful_for_rag/mipt_rag/rag_lab*.py.
Russian morphology uses the same pymorphy3 approach as the course materials.
"""

import math
import re
from collections import Counter
from functools import lru_cache

import pymorphy3

from .models import Chunk, SearchHit

STOP_WORDS = set("а без бы был была были быть в вам вас все вы где да для до его ее если есть же за и из или их к как ко ли либо мы на над надо наш не него нее нет но о об от перед по под после при про с со так также то только тот ты у уже через что чтобы это я он она они можно должен агент пользователь правила".split())
# Inflection alone does not equate a verb and its noun, or an adverb/adjective.
LEXICAL_EQUIVALENTS = {"отменить": "отмена", "отменять": "отмена",
                       "бесплатно": "бесплатный", "гостиница": "отель"}


def tokenize(text: str) -> list[str]:
    return [word for word in re.findall(r"[\w]+", text.lower().replace("ё", "е"))
            if word not in STOP_WORDS and (len(word) > 2 or word.isdigit())]


@lru_cache(maxsize=1)
def morphology():
    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=32768)
def lemma(word: str) -> str:
    normal = morphology().parse(word)[0].normal_form
    return LEXICAL_EQUIVALENTS.get(normal, normal)


def words(text: str) -> list[str]:
    return [lemma(word) for word in tokenize(text)]


class BM25:
    def __init__(self, texts: list[str], analyzer=words):
        self.analyzer = analyzer
        self.counts = [Counter(analyzer(text)) for text in texts]
        self.lengths = [sum(count.values()) for count in self.counts]
        self.average = sum(self.lengths) / max(1, len(texts)) or 1
        df = Counter(term for count in self.counts for term in count)
        self.idf = {term: math.log(1 + (len(texts) - freq + 0.5) / (freq + 0.5))
                    for term, freq in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = sorted(set(self.analyzer(query)))
        scores = []
        for counts, length in zip(self.counts, self.lengths):
            norm = 1.5 * (0.25 + 0.75 * length / self.average)
            scores.append(sum(self.idf.get(t, 0) * counts[t] * 2.5 / (counts[t] + norm)
                              for t in terms if counts[t]))
        return scores


def reciprocal_rank_fusion(rankings: list[list[int]], constant: int = 60) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, index in enumerate(dict.fromkeys(ranking), 1):
            scores[index] = scores.get(index, 0) + 1 / (constant + rank)
    return scores


class Retriever:
    def __init__(self, chunks: list[Chunk], dense=None):
        self.chunks = tuple(chunks)
        texts = [chunk.search_text for chunk in chunks]
        self.word_index = BM25(texts)
        self.surface_index = BM25(texts, tokenize)
        self.dense = dense

    def search(self, query: str, k: int = 5, sources: list[str] | None = None) -> list[SearchHit]:
        if k < 1:
            raise ValueError("k must be positive")
        if not query.strip() or not words(query):
            return []
        allowed = {i for i, chunk in enumerate(self.chunks)
                   if sources is None or chunk.source in sources}
        depth = max(20, k)

        def ranked(scores):
            return sorted((i for i in allowed if scores[i] > 0),
                          key=lambda i: (-scores[i], self.chunks[i].chunk_id))[:depth]

        word_scores = self.word_index.scores(query)
        rankings = [ranked(word_scores), ranked(self.surface_index.scores(query))]
        if self.dense is not None:
            rankings.append(ranked(self.dense.scores(query)))
        scores = reciprocal_rank_fusion(rankings)
        indices = sorted(scores, key=lambda i: (-scores[i], self.chunks[i].chunk_id))[:k]
        return [SearchHit(self.chunks[i], scores[i]) for i in indices]
