"""A small, local second index over verbatim policy clauses, independent of QA data."""

import asyncio
import logging
import math
import re
from threading import Lock

from travel_agent.rag.corpus import ROOT
from travel_agent.rag.embeddings import E5_MODEL, E5_REVISION, E5Encoder
from travel_agent.rag.retrieval import BM25, reciprocal_rank_fusion, words

logger = logging.getLogger(__name__)

# Explicit precedence and exceptions govern the other clauses in the same section.
# Surface those statements before the individual alternatives, even if a rule is
# located at the end of a long section and would otherwise be truncated.
OVERRIDE = re.compile(
    r"приоритет над|преимущество перед|имеет (?:большую|высшую) силу|"
    r"за исключением|в порядке исключения|в случае (?:противоречия|коллизии)", re.I,
)


class ClauseIndex:
    """Search the full policy corpus only when the initial context looks incomplete."""

    def __init__(self, entries):
        self.entries = entries
        self.clauses = []
        for i, entry in enumerate(entries):
            prefix = f"{entry['title']}\n{entry['section']}\n"
            for line in entry["text"].removeprefix(prefix).splitlines():
                if line.strip():
                    self.clauses.append((i, re.sub(r"^\d+\.\s+", "", line.strip())))
        self.lexical = BM25([text for _, text in self.clauses])
        self._lock = Lock()
        self._encoder = self._vectors = None
        self._unavailable = False

    def missing_match(self, query, shown):
        """Detect a strong lexical match outside the sections supplied to the model."""
        if not self.clauses:
            return False
        scores = self.lexical.scores(query)
        best = max(range(len(scores)), key=scores.__getitem__)
        section = self.entries[self.clauses[best][0]]
        if any(s.get("chunk_id") == section["chunk_id"] for s in shown):
            return False
        common = set(words(query)).intersection(self.lexical.counts[best])
        # Two or more independent terms carrying at least the information of
        # one unique term and one term shared by sqrt(N) passages.
        weight = sum(self.lexical.idf[t] for t in common)
        return len(common) >= 2 and weight >= 1.5 * math.log(len(self.clauses))

    def _dense(self, query):
        # Do not download models on a user query. BM25 remains usable offline.
        if self._unavailable:
            return []
        try:
            if self._encoder is None:
                snapshot = ROOT / ".runtime/hf/hub" / ("models--" + E5_MODEL.replace("/", "--"))
                path = snapshot / "snapshots" / E5_REVISION
                if not path.is_dir():
                    raise FileNotFoundError("E5 snapshot missing")
                encoder = E5Encoder(local_path=path)
                vectors = encoder.passages([text for _, text in self.clauses])
                self._encoder, self._vectors = encoder, vectors
            vector = self._encoder.query(query)
            scores = [sum(a * b for a, b in zip(vector, v, strict=True)) for v in self._vectors]
            return sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        except Exception as exc:
            self._unavailable = True
            logger.warning("Clause search falling back to BM25 (%s)", type(exc).__name__)
            return []

    def rank(self, query):
        """Fuse clause rankings, retaining the best candidate from both methods."""
        with self._lock:
            dense = self._dense(query)
        scores = self.lexical.scores(query)
        sparse = sorted((i for i, s in enumerate(scores) if s > 0), key=scores.__getitem__, reverse=True)
        rankings = [r[:10] for r in (dense, sparse) if r]
        fused = reciprocal_rank_fusion(rankings, constant=3)
        order = sorted(fused, key=fused.get, reverse=True)
        seeds = list(dict.fromkeys([*(r[0] for r in rankings), *order]))[:5]
        if not seeds:
            return []
        # Include the parent section of the strongest hit. Exceptions and precedence
        # rules often have little lexical overlap with the original question.
        primary = self.clauses[seeds[0]][0]
        groups = {}
        for pos in seeds:
            section, text = self.clauses[pos]
            groups.setdefault(section, []).append(text)
        siblings = [text for section, text in self.clauses if section == primary]
        overrides = [text for text in siblings if OVERRIDE.search(text)]
        groups[primary] = list(dict.fromkeys([*overrides, *groups[primary], *siblings]))[:8]
        return [dict(self.entries[i], text="\n".join(rules)) for i, rules in groups.items()]

    async def lookup(self, query, shown, abstained):
        if not abstained and not self.missing_match(query, shown):
            return []
        return await asyncio.to_thread(self.rank, query)
