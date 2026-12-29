"""Policy retrieval shared by LangGraph and the offline comparison."""

import asyncio
from collections.abc import Awaitable, Callable

from .corpus import ROOT, policy_chunks, policy_entries
from .embeddings import DenseIndex, E5Encoder
from .retrieval import Retriever, reciprocal_rank_fusion

MODES = ("qdrant", "bm25", "bm25_e5", "hybrid")
DEFAULT_MODE = "hybrid"
TOP_K = 3
CANDIDATES = 6
RemoteSearch = Callable[[str], Awaitable[list[dict]]]


class PolicySearch:
    def __init__(self, mode: str):
        if mode not in MODES:
            raise ValueError(f"Unknown TRAVEL_RAG_MODE={mode!r}. Expected one of {MODES}")
        self.mode = mode
        chunks = policy_chunks()
        self.entries = policy_entries(chunks)
        self.indices = {entry["chunk_id"]: i for i, entry in enumerate(self.entries)}
        dense = None
        if mode == "bm25_e5":
            dense = DenseIndex(chunks, E5Encoder(), ROOT / ".runtime" / "e5-index.json")
        self.local = Retriever(chunks, dense) if mode != "qdrant" else None

    @property
    def remote_limit(self) -> int:
        return {"qdrant": TOP_K, "hybrid": CANDIDATES}.get(self.mode, 0)

    def _local(self, query: str) -> list[int]:
        hits = self.local.search(query, k=CANDIDATES)
        return [self.indices[hit.chunk.chunk_id] for hit in hits]

    def _remote(self, entries: list[dict]) -> list[int]:
        indices = []
        for entry in entries:
            index = self.indices.get(entry.get("chunk_id"))
            if index is None or entry.get("text") != self.entries[index]["text"]:
                raise ValueError("Stale Qdrant index. Run homework/rag-mcp/ingest.py --reset")
            if index not in indices:
                indices.append(index)
        return indices[:self.remote_limit]

    async def search(self, query: str, remote: RemoteSearch | None = None) -> list[dict]:
        """Do not silently substitute a different ranker on evaluation failures."""
        if not query.strip():
            return []
        if self.remote_limit:
            if remote is None:
                raise RuntimeError("Missing Qdrant MCP client")
            if self.mode == "hybrid":
                results, local = await asyncio.gather(remote(query), asyncio.to_thread(self._local, query))
                dense = self._remote(results)
                scores = reciprocal_rank_fusion([dense, local])
                # Equal RRF scores keep the order of the first (semantic) list.
                ranking = sorted(scores, key=scores.get, reverse=True)
            else:
                ranking = self._remote(await remote(query))
        else:
            ranking = await asyncio.to_thread(self._local, query)
        return [dict(self.entries[i], rank=rank) for rank, i in enumerate(ranking[:TOP_K], 1)]
