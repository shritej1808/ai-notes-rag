"""Embedders. Both return L2-normalised float32 vectors, so cosine similarity is a dot product.

* HashingEmbedder: offline and deterministic. Feature hashing of unigrams + bigrams (signed, to cancel collisions),
  sublinear TF. Captures lexical overlap, not true semantics; good enough to demo and to test the pipeline.
* OpenAIEmbedder: any OpenAI-compatible /embeddings endpoint (OpenAI, Azure, Ollama, LM Studio...).
"""

from __future__ import annotations

import hashlib
from typing import Protocol

import httpx
import numpy as np

from .text import tokens


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _normalise(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1
    return (m / n).astype(np.float32)


class HashingEmbedder:
    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.name = f"hash-{dim}"

    def _index(self, feature: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
        return h % self.dim, 1.0 if (h >> 63) & 1 else -1.0

    def embed(self, texts: list[str]) -> np.ndarray:
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            toks = tokens(text)
            feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]
            counts: dict[str, int] = {}
            for f in feats:
                counts[f] = counts.get(f, 0) + 1
            for f, c in counts.items():
                i, sign = self._index(f)
                m[row, i] += sign * (1 + np.log(c))
        return _normalise(m)


class OpenAIEmbedder:
    def __init__(self, base_url: str, api_key: str, model: str):
        self.base_url, self.api_key, self.model = base_url.rstrip("/"), api_key, model
        self.name = f"openai:{model}"
        self.dim = 0

    def embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), 96):
            r = httpx.post(f"{self.base_url}/embeddings", headers={"Authorization": f"Bearer {self.api_key}"},
                           json={"model": self.model, "input": texts[i : i + 96]}, timeout=60)
            r.raise_for_status()
            out.extend(d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"]))
        m = _normalise(np.array(out, dtype=np.float32))
        self.dim = m.shape[1]
        return m
