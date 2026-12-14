from pathlib import Path

from mcp import StdioServerParameters

ROOT = Path(__file__).resolve().parents[2]
QDRANT_PROJECT = ROOT / "vendor" / "qdrant-mcp"
QDRANT_PATH = ROOT / ".runtime" / "knowledge-base"
COLLECTION = "travel_policies"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def mcp_config() -> dict[str, dict[str, dict[str, object]]]:
    return {
        "mcpServers": {
            "knowledge_base": {
                "command": "uv",
                "args": [
                    "run",
                    "--project",
                    str(QDRANT_PROJECT),
                    "--frozen",
                    "--no-dev",
                    "mcp-server-qdrant",
                ],
                "env": {
                    "PYTHONUTF8": "1",
                    "QDRANT_LOCAL_PATH": str(QDRANT_PATH),
                    "COLLECTION_NAME": COLLECTION,
                    "QDRANT_SEARCH_LIMIT": "3",
                    "EMBEDDING_MODEL": EMBEDDING_MODEL,
                },
            }
        }
    }


def server_parameters() -> StdioServerParameters:
    server = mcp_config()["mcpServers"]["knowledge_base"]
    return StdioServerParameters(**server, cwd=ROOT)
