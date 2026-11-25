import argparse
import asyncio
import json
import xml.etree.ElementTree as ET

from mcp import Client

from mcp_config import server_parameters


async def search(query: str) -> None:
    async with Client(server_parameters()) as client:
        result = await client.call_tool("qdrant-find", {"query": query})
    if result.is_error:
        raise RuntimeError(str(result.content))

    texts = []
    for block in result.content:
        text = getattr(block, "text", "")
        try:
            values = json.loads(text)
        except json.JSONDecodeError:
            values = text
        texts.extend(values if isinstance(values, list) else [values])

    rank = 0
    for text in texts:
        if not isinstance(text, str):
            continue
        if not text.startswith("<entry>"):
            continue
        entry = ET.fromstring(text)
        metadata = json.loads(entry.findtext("metadata") or "{}")
        rank += 1
        print(f"rank={rank}")
        print(f"text={entry.findtext('content', '')}")
        print(f"document_id={metadata.get('document_id')}")
        print(f"chunk_id={metadata.get('chunk_id')}")
        print(f"source={metadata.get('source')}")
        print(f"section={metadata.get('section')}\n")
    if not rank:
        print("No results")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    asyncio.run(search(parser.parse_args().query))
