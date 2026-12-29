"""Markdown sections with exact source lines; no QA/reference data is loaded."""

import hashlib
import re
from pathlib import Path

from .models import Chunk


def load_chunks(documents_dir: Path, max_chars: int = 1200, overlap: int = 150) -> list[Chunk]:
    """Keep rules intact, including negations, thresholds and exceptions.

    max_chars is a soft limit: a single long line/rule is never cut in half.
    Overlap is made of complete lines and stays within one Markdown section.
    """
    if max_chars < 1 or not 0 <= overlap < max_chars:
        raise ValueError("Expected max_chars > 0 and 0 <= overlap < max_chars")
    root = Path(documents_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Documents directory not found: {root}")
    chunks = []
    for path in sorted(root.rglob("*.md")):
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Document symlink escapes documents directory: {path}")
        source = path.relative_to(root).as_posix()
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        title, headings, body, fence = path.stem, [], [], None

        def flush():
            start = 0
            while start < len(body):
                end, length = start, 0
                while end < len(body):
                    size = len(body[end][1]) + 1
                    if end > start and length + size > max_chars:
                        break
                    length += size
                    end += 1
                selected = body[start:end]
                nonempty = [(n, t) for n, t in selected if t.strip()]
                if nonempty:
                    first, last = nonempty[0][0], nonempty[-1][0]
                    text = "\n".join(lines[first - 1:last])
                    section = " / ".join(text for _, text in headings if text != title)
                    identity = f"{source}\0{title}\0{section}\0{first}\0{text}"
                    digest = hashlib.sha256(identity.encode()).hexdigest()[:16]
                    chunks.append(Chunk(f"{source}:{digest}", source, title, section,
                                        text, first, last))
                if end == len(body):
                    break
                next_start, size = end, 0
                while next_start > start + 1:
                    line_size = len(body[next_start - 1][1]) + 1
                    if size + line_size > overlap:
                        break
                    size += line_size
                    next_start -= 1
                start = next_start

        for number, line in enumerate(lines, 1):
            marker = re.match(r"^\s*(`{3,}|~{3,})", line)
            if marker:
                token = marker[1]
                if fence is None:
                    fence = token
                elif token[0] == fence[0] and len(token) >= len(fence):
                    fence = None
                body.append((number, line))
                continue
            heading = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line) if fence is None else None
            if heading:
                flush()
                body = []
                level, name = len(heading[1]), heading[2]
                if level == 1:
                    title = name
                headings = [(n, t) for n, t in headings if n < level] + [(level, name)]
            else:
                body.append((number, line))
        flush()
    if not chunks:
        raise ValueError(f"No nonempty Markdown documents in {root}")
    return chunks


ROOT = Path(__file__).resolve().parents[3]
DOCUMENTS = ROOT / "data" / "documents"


def policy_chunks(documents: Path = DOCUMENTS) -> list[Chunk]:
    # Keep the 18 current Markdown sections intact for all rankers.
    return load_chunks(documents, max_chars=1600)


def policy_entries(chunks: list[Chunk]) -> list[dict]:
    """Same IDs for MCP indexing and local retrieval, including split sections."""
    sections = {}
    entries = []
    for chunk in chunks:
        names = sections.setdefault(chunk.source, {})
        number = names.setdefault(chunk.section, len(names) + 1)
        entries.append({
            "source": f"data/documents/{chunk.source}",
            "document_id": f"{Path(chunk.source).stem}_{number:02d}",
            "chunk_id": chunk.chunk_id, "title": chunk.title, "section": chunk.section,
            "line_start": chunk.line_start, "line_end": chunk.line_end,
            "text": chunk.search_text,
        })
    return entries


def _document_id(source: str) -> str:
    return f"document:{source}"


def is_catalog_answer(answer: dict) -> bool:
    refs = answer.get("rule_refs")
    return bool(refs) and all(ref.get("document_id") == _document_id(ref["source"]) for ref in refs)


def catalog_entries(entries: list[dict]) -> list[dict]:
    """One reference per file. Document IDs cannot overlap with section IDs."""
    documents = {}
    for entry in entries:
        source = entry["source"]
        if source not in documents:
            documents[source] = {
                "source": source, "document_id": _document_id(source), "section": entry["title"],
            }
    return list(documents.values())
