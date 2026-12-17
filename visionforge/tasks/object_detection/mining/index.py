"""In-memory exact cosine index with strict vector validation."""

import json
import math
from pathlib import Path


def normalize(vector):
    values = tuple(float(v) for v in vector)
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError("Embedding must contain finite values")
    norm = math.sqrt(sum(v * v for v in values))
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("Embedding must have finite nonzero norm")
    return tuple(v / norm for v in values)


def cosine(left, right):
    if len(left) != len(right):
        raise ValueError("Embedding dimensions do not match")
    return max(-1.0, min(1.0, sum(a * b for a, b in zip(left, right))))


class EmbeddingIndex:
    def __init__(self, ids, vectors):
        if len(ids) != len(vectors) or len(set(ids)) != len(ids):
            raise ValueError("Embedding IDs must be unique and match vector count")
        self.ids = tuple(ids)
        self.vectors = tuple(normalize(v) for v in vectors)
        if len({len(v) for v in self.vectors}) > 1:
            raise ValueError("Embedding dimensions do not match")

    def search(self, vector):
        vector = normalize(vector)
        return sorted(((key, cosine(vector, v)) for key, v in zip(self.ids, self.vectors)),
                      key=lambda item: (-item[1], item[0]))

    def save(self, path, *, metadata=None):
        """Save normalized vectors as inspectable JSON; callers supply provenance."""
        data = {"version": 1, "metadata": metadata or {},
                "ids": self.ids, "vectors": self.vectors}
        Path(path).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("version") != 1 or not isinstance(data.get("metadata"), dict):
            raise ValueError("Unsupported embedding index format")
        return cls(data["ids"], data["vectors"]), data["metadata"]
