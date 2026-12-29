"""Hybrid retrieval: vector similarity and BM25 are ranked independently and fused with Reciprocal Rank Fusion.

RRF score = Σ 1 / (k + rank_i), k = 60 (Cormack et al., 2009). It needs no score calibration between the two
retrievers, which is why it is the common default for hybrid search.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .store import Store, StoredChunk


@dataclass(frozen=True)
class Hit:
    chunk: StoredChunk
    score: float
    vector_rank: int | None
    bm25_rank: int | None


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return fused


def search(store: Store, query: str, k: int = 5, mode: str = "hybrid", pool: int = 30) -> list[Hit]:
    chunks, matrix, bm25 = store.index()
    if not chunks or not query.strip():
        return []
    rankings: list[list[int]] = []
    vec_rank: dict[int, int] = {}
    lex_rank: dict[int, int] = {}
    if mode in ("hybrid", "vector"):
        sims = matrix @ store.embedder.embed([query])[0]
        order = [int(i) for i in np.argsort(-sims)[:pool] if sims[i] > 0]
        vec_rank = {i: r for r, i in enumerate(order, 1)}
        rankings.append(order)
    if mode in ("hybrid", "bm25"):
        scores = bm25.scores(query)
        order = [i for i in sorted(range(len(scores)), key=lambda i: -scores[i])[:pool] if scores[i] > 0]
        lex_rank = {i: r for r, i in enumerate(order, 1)}
        rankings.append(order)
    fused = rrf(rankings)
    best = sorted(fused, key=lambda i: -fused[i])[:k]
    return [Hit(chunks[i], round(fused[i], 5), vec_rank.get(i), lex_rank.get(i)) for i in best]
