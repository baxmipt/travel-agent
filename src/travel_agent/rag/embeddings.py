"""Optional multilingual E5 with a content-addressed JSON vector cache."""

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

from .models import Chunk

E5_MODEL = "intfloat/multilingual-e5-small"
E5_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


class E5Encoder:
    cache_key = f"{E5_MODEL}:{E5_REVISION}:normalized:query-passage:v1"

    def __init__(self, *, local_path: Path | None = None):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Install semantic dependencies: uv sync --group agent --group rag-e5") from exc
        local = Path(__file__).resolve().parents[3] / ".runtime" / "hf" / "hub"
        self.model = SentenceTransformer(
            str(local_path) if local_path else E5_MODEL, revision=E5_REVISION,
            local_files_only=local_path is not None, device="cpu", trust_remote_code=False,
            cache_folder=str(local) if local.is_dir() else None,
        )

    def passages(self, texts: list[str]) -> list[list[float]]:
        return self._encode(["passage: " + text for text in texts])

    def query(self, text: str) -> list[float]:
        return self._encode(["query: " + text])[0]

    def _encode(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True, batch_size=32,
                                 show_progress_bar=False).tolist()


def normalized(vector) -> list[float]:
    values = [float(value) for value in vector]
    norm = math.sqrt(sum(value * value for value in values))
    if not values or not math.isfinite(norm) or norm == 0:
        raise ValueError("Embedding must be finite and nonzero")
    return [value / norm for value in values]


class DenseIndex:
    def __init__(self, chunks: list[Chunk], encoder, cache_path: Path | None = None,
                 min_similarity: float = 0.75):
        self.encoder = encoder
        if not -1 <= min_similarity <= 1:
            raise ValueError("min_similarity must be between -1 and 1")
        self.min_similarity = min_similarity
        texts = [chunk.search_text for chunk in chunks]
        payload = json.dumps([encoder.cache_key, texts], ensure_ascii=False)
        fingerprint = hashlib.sha256(payload.encode()).hexdigest()
        vectors = None
        if cache_path is not None:
            try:
                cached = json.loads(Path(cache_path).read_text(encoding="utf-8"))
                if cached["fingerprint"] == fingerprint:
                    vectors = self._validate(cached["vectors"], len(chunks))
            except (OSError, ValueError, KeyError, TypeError, OverflowError):
                pass  # A stale/corrupt cache is rebuilt, never deserialized as code.
        if vectors is None:
            vectors = self._validate(encoder.passages(texts), len(chunks))
            if cache_path is not None:
                path = Path(cache_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                                     delete=False) as handle:
                        temporary = Path(handle.name)
                        json.dump({"fingerprint": fingerprint, "vectors": vectors}, handle)
                    os.replace(temporary, path)
                finally:
                    if temporary is not None:
                        temporary.unlink(missing_ok=True)
        self.vectors = vectors

    @staticmethod
    def _validate(vectors, count):
        if len(vectors) != count:
            raise ValueError("Embedding count does not match chunk count")
        result = [normalized(vector) for vector in vectors]
        if len({len(vector) for vector in result}) != 1:
            raise ValueError("Inconsistent embedding dimensions")
        return result

    def scores(self, query: str) -> list[float]:
        vector = normalized(self.encoder.query(query))
        if len(vector) != len(self.vectors[0]):
            raise ValueError("Query and passage embedding dimensions differ")
        scores = [sum(a * b for a, b in zip(vector, passage)) for passage in self.vectors]
        return [max(score, 0) if score >= self.min_similarity else 0 for score in scores]
