"""Public, framework-independent RAG result types."""

from dataclasses import asdict, dataclass
from typing import Literal


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str
    title: str
    section: str
    text: str
    line_start: int
    line_end: int

    @property
    def search_text(self) -> str:
        return f"{self.title}\n{self.section}\n{self.text}"


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float

    def to_dict(self) -> dict:
        return {**asdict(self.chunk), "score": self.score}


@dataclass(frozen=True)
class RAGAnswer:
    text: str
    status: Literal["extractive", "generated", "not_found", "invalid_citations"]
    sources: tuple[SearchHit, ...] = ()

    def to_dict(self) -> dict:
        return {"text": self.text, "status": self.status,
                "sources": [hit.to_dict() for hit in self.sources]}
