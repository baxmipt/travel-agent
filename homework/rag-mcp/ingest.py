import argparse
import asyncio
import shutil

from mcp import Client

from travel_agent.agent.mcp_clients import QDRANT_PATH, ROOT, knowledge_base_parameters
from travel_agent.rag.corpus import policy_chunks, policy_entries


def read_sections() -> list[tuple[str, dict]]:
    sections = []
    for entry in policy_entries(policy_chunks()):
        information = entry.pop("text")
        sections.append((information, entry))
    return sections


async def ingest(reset: bool) -> None:
    sections = read_sections()
    if len(sections) < 5:
        raise RuntimeError(f"Expected at least 5 sections, found {len(sections)}")
    if QDRANT_PATH.exists():
        if not reset:
            raise RuntimeError("Index exists. Pass --reset to rebuild it.")
        runtime = (ROOT / ".runtime").resolve()
        if QDRANT_PATH == runtime or not QDRANT_PATH.is_relative_to(runtime):
            raise RuntimeError("Only an index inside .runtime can be reset")
        shutil.rmtree(QDRANT_PATH)

    async with Client(knowledge_base_parameters(read_only=False)) as client:
        tools = {tool.name for tool in (await client.list_tools()).tools}
        if "qdrant-store" not in tools:
            raise RuntimeError("Qdrant MCP server does not expose qdrant-store")
        for information, metadata in sections:
            result = await client.call_tool(
                "qdrant-store",
                {"information": information, "metadata": metadata},
            )
            if result.is_error:
                raise RuntimeError(str(result.content))
    files = len(list((ROOT / "data" / "documents").glob("*.md")))
    print(f"Indexed {len(sections)} sections from {files} policy files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true")
    asyncio.run(ingest(parser.parse_args().reset))
