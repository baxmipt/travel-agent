import json
import sys
from contextlib import AsyncExitStack
from pathlib import Path

from mcp import Client, StdioServerParameters

from travel_agent.agent.qdrant import parse_results

ROOT = Path(__file__).resolve().parents[3]
QDRANT_PROJECT = ROOT / "vendor" / "qdrant-mcp"
QDRANT_PATH = ROOT / ".runtime" / "knowledge-base"
COLLECTION = "travel_policies"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def knowledge_base_parameters() -> StdioServerParameters:
    return StdioServerParameters(
        command="uv",
        args=[
            "run", "--project", str(QDRANT_PROJECT), "--frozen", "--no-dev", "mcp-server-qdrant",
        ],
        env={
            "PYTHONUTF8": "1",
            "QDRANT_LOCAL_PATH": str(QDRANT_PATH),
            "COLLECTION_NAME": COLLECTION,
            "QDRANT_SEARCH_LIMIT": "3",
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


class ToolClients:
    def __init__(self, db_path: str | Path | None = None):
        self._db_path = db_path
        self._stack = AsyncExitStack()
        self._db = None
        self._kb = None

    async def __aenter__(self) -> "ToolClients":
        self._db = await self._stack.enter_async_context(Client(travel_db_parameters(self._db_path)))
        self._kb = await self._stack.enter_async_context(Client(knowledge_base_parameters()))
        return self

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
        result = await self._kb.call_tool("qdrant-find", {"query": query})
        if result.is_error:
            raise RuntimeError(_text(result))
        return parse_results(result)
