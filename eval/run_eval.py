"""Retrieval evaluation: hit@1 / hit@3 / MRR for each search mode over samples/ and eval/qa.json.

Usage: python -m eval.run_eval      (uses the configured embedder; offline hash embedder by default)
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from notesrag.config import Settings
from notesrag.embed import HashingEmbedder
from notesrag.ingest import chunk, extract
from notesrag.search import search
from notesrag.store import Store

ROOT = Path(__file__).resolve().parent.parent


def run() -> dict[str, dict[str, float]]:
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Path(tmp) / "eval.db", HashingEmbedder())
        s = Settings()
        for f in sorted((ROOT / "samples").glob("*.md")):
            raw = f.read_bytes()
            store.add(f.stem, f.name, raw, chunk(extract(f.name, raw), s.chunk_size, s.chunk_overlap))
        qa = json.loads((ROOT / "eval" / "qa.json").read_text())
        results = {}
        for mode in ("bm25", "vector", "hybrid"):
            h1 = h3 = mrr = 0.0
            for item in qa:
                titles = [h.chunk.title for h in search(store, item["q"], 5, mode)]
                if titles[:1] == [item["doc"]]:
                    h1 += 1
                if item["doc"] in titles[:3]:
                    h3 += 1
                if item["doc"] in titles:
                    mrr += 1 / (titles.index(item["doc"]) + 1)
            n = len(qa)
            results[mode] = {"hit@1": round(h1 / n, 2), "hit@3": round(h3 / n, 2), "mrr": round(mrr / n, 3)}
        return results


if __name__ == "__main__":
    for mode, r in run().items():
        print(f"{mode:7s} hit@1={r['hit@1']:.2f} hit@3={r['hit@3']:.2f} mrr={r['mrr']:.3f}")
