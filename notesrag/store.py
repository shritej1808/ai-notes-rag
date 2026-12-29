"""SQLite storage (stdlib, single file) plus an in-memory search index rebuilt lazily after every change."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .bm25 import BM25
from .embed import Embedder
from .ingest import Chunk

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  id INTEGER PRIMARY KEY, title TEXT NOT NULL, filename TEXT, sha256 TEXT UNIQUE NOT NULL,
  embedder TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY, doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  ord INTEGER NOT NULL, text TEXT NOT NULL, heading TEXT, page INTEGER, embedding BLOB NOT NULL);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
"""


@dataclass(frozen=True)
class StoredChunk:
    id: int
    doc_id: int
    title: str
    text: str
    heading: str | None
    page: int | None


class Store:
    def __init__(self, path: Path, embedder: Embedder):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)
        self.embedder = embedder
        self.lock = threading.RLock()
        self._index: tuple[list[StoredChunk], np.ndarray, BM25] | None = None

    def add(self, title: str, filename: str | None, raw: bytes, chunks: list[Chunk]) -> tuple[int, bool]:
        """Returns (document id, created). Identical content (sha256) is not stored twice."""
        digest = hashlib.sha256(raw).hexdigest()
        with self.lock:
            row = self.db.execute("SELECT id FROM documents WHERE sha256 = ?", (digest,)).fetchone()
            if row:
                return row[0], False
            if not chunks:
                raise ValueError("No text could be extracted from this document")
            vectors = self.embedder.embed([f"{c.heading or ''}\n{c.text}" for c in chunks])
            cur = self.db.execute("INSERT INTO documents(title, filename, sha256, embedder, created_at) VALUES (?,?,?,?,?)",
                                  (title, filename, digest, self.embedder.name, time.time()))
            doc_id = cur.lastrowid
            rows = [(doc_id, i, c.text, c.heading, c.page, v.tobytes()) for i, (c, v) in enumerate(zip(chunks, vectors, strict=True))]
            self.db.executemany("INSERT INTO chunks(doc_id, ord, text, heading, page, embedding) VALUES (?,?,?,?,?,?)", rows)
            self.db.commit()
            self._index = None
            return doc_id, True

    def delete(self, doc_id: int) -> bool:
        with self.lock:
            n = self.db.execute("DELETE FROM documents WHERE id = ?", (doc_id,)).rowcount
            self.db.commit()
            self._index = None
            return n > 0

    def documents(self) -> list[dict]:
        rows = self.db.execute("""SELECT d.id, d.title, d.filename, d.embedder, d.created_at, COUNT(c.id)
                                  FROM documents d LEFT JOIN chunks c ON c.doc_id = d.id GROUP BY d.id ORDER BY d.created_at DESC""")
        return [dict(id=r[0], title=r[1], filename=r[2], embedder=r[3], created_at=r[4], chunks=r[5]) for r in rows]

    def index(self) -> tuple[list[StoredChunk], np.ndarray, BM25]:
        with self.lock:
            if self._index is None:
                rows = self.db.execute("""SELECT c.id, c.doc_id, d.title, c.text, c.heading, c.page, c.embedding
                                          FROM chunks c JOIN documents d ON d.id = c.doc_id WHERE d.embedder = ? ORDER BY c.id""",
                                       (self.embedder.name,)).fetchall()
                chunks = [StoredChunk(*r[:6]) for r in rows]
                matrix = np.vstack([np.frombuffer(r[6], dtype=np.float32) for r in rows]) if rows else np.zeros((0, 1), np.float32)
                self._index = (chunks, matrix, BM25([f"{c.heading or ''} {c.title} {c.text}" for c in chunks]))
            return self._index
