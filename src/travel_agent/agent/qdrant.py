import json
import xml.etree.ElementTree as ET


def parse_results(result) -> list[dict[str, object]]:
    entries = []
    for block in result.content:
        text = getattr(block, "text", "")
        try:
            values = json.loads(text)
        except json.JSONDecodeError:
            values = [text]
        if not isinstance(values, list):
            values = [values]
        for value in values:
            if not isinstance(value, str) or not value.startswith("<entry>"):
                continue
            entry = ET.fromstring(value)
            metadata = json.loads(entry.findtext("metadata") or "{}")
            entries.append(
                {
                    "rank": len(entries) + 1,
                    "document_id": metadata.get("document_id"),
                    "chunk_id": metadata.get("chunk_id"),
                    "source": metadata.get("source"),
                    "title": metadata.get("title"),
                    "section": metadata.get("section"),
                    "text": entry.findtext("content", ""),
                }
            )
    return entries


def format_context(entries: list[dict], max_chars: int = 8000) -> str:
    blocks = []
    length = 0
    for entry in entries:
        block = (
            f"[{entry['rank']}] {entry['source']}:{entry.get('section', '')}\n{entry['text']}"
        )
        if length + len(block) + 2 > max_chars:
            continue
        blocks.append(block)
        length += len(block) + 2
    return "\n\n".join(blocks)
