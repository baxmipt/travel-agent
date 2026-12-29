import json
import logging
import os
import sys
from contextlib import AsyncExitStack
from pathlib import Path

from mcp import Client, StdioServerParameters

from travel_agent.agent.qdrant import parse_results
from travel_agent.rag.clauses import ClauseIndex
from travel_agent.rag.search import DEFAULT_MODE, PolicySearch

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[3]
QDRANT_PROJECT = ROOT / "vendor" / "qdrant-mcp"
QDRANT_PATH = (ROOT / os.environ.get("TRAVEL_QDRANT_PATH", ".runtime/knowledge-base")).resolve()
COLLECTION = "travel_policies"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def knowledge_base_parameters(limit: int = 3, *, read_only: bool = True) -> StdioServerParameters:
    executable = QDRANT_PROJECT / ".venv" / (
        "Scripts/mcp-server-qdrant.exe" if os.name == "nt" else "bin/mcp-server-qdrant"
    )
    if not executable.is_file():
        raise FileNotFoundError("Prepare vendor/qdrant-mcp as described in homework/rag-mcp/README.md")
    return StdioServerParameters(
        command=str(executable),
        env={
            "PYTHONUTF8": "1",
            "FASTEMBED_CACHE_PATH": str(ROOT / ".runtime" / "fe"),
            "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "1" if read_only else "0"),
            "QDRANT_READ_ONLY": str(read_only).lower(),
            "QDRANT_LOCAL_PATH": str(QDRANT_PATH),
            "COLLECTION_NAME": COLLECTION,
            "QDRANT_SEARCH_LIMIT": str(limit),
            "EMBEDDING_MODEL": EMBEDDING_MODEL,
        },
        cwd=ROOT,
    )


def travel_db_parameters(db_path: str | Path | None = None) -> StdioServerParameters:
    env = {"TRAVEL_DB_PATH": str(db_path)} if db_path else None
    return StdioServerParameters(
        command=sys.executable,
        args=["-X", "utf8", "-m", "travel_agent.mcp_server"],
        env=env,
        cwd=ROOT,
    )


def _text(result) -> str:
    return "\n".join(getattr(block, "text", "") for block in result.content)


def _unwrap(result) -> dict:
    if result.is_error:
        raise RuntimeError(_text(result))
    structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict):
        inner = structured.get("result")
        return inner if isinstance(inner, dict) else structured
    return json.loads(_text(result))


async def qdrant_find(client, query: str) -> list[dict]:
    result = await client.call_tool("qdrant-find", {"query": query}, read_timeout_seconds=15)
    if result.is_error:
        raise RuntimeError(_text(result))
    return parse_results(result)


class ToolClients:
    def __init__(self, db_path: str | Path | None = None, *, rag_mode: str | None = None):
        self._db_path = db_path
        self.rag_mode = rag_mode or os.environ.get("TRAVEL_RAG_MODE") or DEFAULT_MODE
        self._search = PolicySearch(self.rag_mode)
        self.clause_index = ClauseIndex(self._search.entries) if self.rag_mode == "hybrid" else None
        self._stack = AsyncExitStack()
        self._db = None
        self._kb = None

    async def __aenter__(self) -> "ToolClients":
        self._db = await self._stack.enter_async_context(Client(travel_db_parameters(self._db_path)))
        if self._search.remote_limit:
            try:
                if not (QDRANT_PATH / "collection" / COLLECTION).is_dir():
                    raise FileNotFoundError("Run homework/rag-mcp/ingest.py first")
                params = knowledge_base_parameters(self._search.remote_limit)
                self._kb = await self._stack.enter_async_context(Client(params))
            except Exception as exc:
                self._use_lexical(exc)
        return self

    def _use_lexical(self, exc: Exception) -> None:
        logger.warning("RAG %s unavailable (%s), using BM25", self.rag_mode, type(exc).__name__)
        self.rag_mode = "bm25"
        self._search = PolicySearch(self.rag_mode)

    async def __aexit__(self, *exc) -> None:
        await self._stack.aclose()

    async def get_group(self, group_id: str) -> dict:
        return _unwrap(await self._db.call_tool("get_group", {"group_id": group_id}))

    async def search_options(self, group_id: str, changes: dict | None = None) -> dict:
        args = {"group_id": group_id}
        if changes is not None:
            args["changes"] = changes
        return _unwrap(await self._db.call_tool("search_options", args))

    async def qdrant_find(self, query: str) -> list[dict]:
        """Compatibility entry point for the graph and its existing tool doubles."""
        try:
            return await self._search.search(query, lambda q: qdrant_find(self._kb, q))
        except Exception as exc:
            if self.rag_mode == "bm25":
                raise
            self._use_lexical(exc)
            return await self._search.search(query)
