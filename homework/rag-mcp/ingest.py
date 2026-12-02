import argparse
import asyncio
import shutil
from pathlib import Path

from mcp import Client

from mcp_config import QDRANT_PATH, ROOT, server_parameters


def read_sections() -> list[tuple[str, dict[str, str]]]:
    sections = []
    for path in sorted((ROOT / "data" / "documents").glob("*.md")):
        title = ""
        section = ""
        body = []
        number = 0

        def save_section() -> None:
            if not section or not body:
                return
            number_id = f"{path.stem}_{number:02d}"
            metadata = {
                "document_id": number_id,
                "chunk_id": f"{number_id}_chunk_001",
                "source": path.relative_to(ROOT).as_posix(),
                "title": title,
                "section": section,
            }
            information = "\n".join((title, section, "\n".join(body))).strip()
            sections.append((information, metadata))

        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
            elif line.startswith("## "):
                save_section()
                number += 1
                section = line[3:].strip()
                body = []
            elif section:
                body.append(line)
        save_section()
    return sections


async def ingest(reset: bool) -> None:
    sections = read_sections()
    if len(sections) < 5:
        raise RuntimeError(f"Expected at least 5 sections, found {len(sections)}")
    if QDRANT_PATH.exists():
        if not reset:
            raise RuntimeError("Index exists. Pass --reset to rebuild it.")
        shutil.rmtree(QDRANT_PATH)

    async with Client(server_parameters()) as client:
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
