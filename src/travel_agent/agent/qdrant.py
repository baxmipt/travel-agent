import json
import re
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


def prepare_context(entries: list[dict], max_chars: int = 8000) -> tuple[str, list[dict]]:
    """Keep whole rules and make citation numbers match the supplied excerpts."""
    blocks, included = [], []
    length = 0
    for entry in entries:
        rank = len(included) + 1
        block = (
            f"[{rank}] {entry['source']}:{entry.get('section', '')}\n{entry['text']}"
        )
        added = len(block) + (2 if blocks else 0)
        if length + added > max_chars:
            continue
        blocks.append(block)
        included.append(dict(entry, rank=rank))
        length += added
    return "\n\n".join(blocks), included


def format_context(entries: list[dict], max_chars: int = 8000) -> str:
    return prepare_context(entries, max_chars)[0]


def _label(index: int) -> str:
    # Spreadsheet-style letters let a longer corpus use AA, AB, ... without truncation.
    prefix = _label(index // 26 - 1) if index >= 26 else ""
    return prefix + chr(65 + index % 26)


def policy_context(entries: list[dict], max_chars: int = 8000) -> tuple[str, list[dict]]:
    """Bullet labels identify individual rules, numeric references still index sections."""
    blocks, included = [], []
    length = offset = 0
    for entry in entries:
        body = entry["text"]
        if entry.get("title") and entry.get("section"):
            body = body.removeprefix(f"{entry['title']}\n{entry['section']}\n")
        lines = [re.sub(r"^\d+\.\s+", "", line.strip()) for line in body.splitlines() if line.strip()]
        if not lines:
            continue
        rules = {_label(offset + index): line for index, line in enumerate(lines)}
        heading = f"{entry.get('title', '')} / {entry.get('section', '')}".strip(" /")
        block = "\n".join([heading, *(f"- [{key}] {line}" for key, line in rules.items())])
        added = len(block) + (2 if blocks else 0)
        if length + added > max_chars:
            continue
        blocks.append(block)
        included.append(dict(entry, rank=len(included) + 1, rules=rules))
        length += added
        offset += len(lines)
    return "\n\n".join(blocks), included
