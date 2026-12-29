"""FastAPI app: upload notes, search them, ask questions. Run: uvicorn notesrag.api:app --reload"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .answer import answer
from .config import Settings
from .embed import Embedder, HashingEmbedder, OpenAIEmbedder
from .ingest import chunk, extract
from .search import search
from .store import Store

ALLOWED = (".md", ".markdown", ".txt", ".pdf")
STATIC = Path(__file__).parent / "static"


class TextDoc(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=2_000_000)


class Question(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    k: int = Field(default=5, ge=1, le=20)
    mode: str = Field(default="hybrid", pattern="^(hybrid|vector|bm25)$")


def make_embedder(s: Settings) -> Embedder:
    if s.embeddings == "openai":
        if not s.llm_api_key:
            raise RuntimeError("EMBEDDINGS=openai needs LLM_API_KEY")
        return OpenAIEmbedder(s.llm_base_url, s.llm_api_key, s.embed_model)
    return HashingEmbedder()


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or Settings()
    store = Store(s.data_dir / "notes.db", make_embedder(s))
    app = FastAPI(title="AI Notes Search", version=__version__)
    app.state.store, app.state.settings = store, s

    def ingest(title: str, filename: str | None, raw: bytes) -> dict:
        try:
            chunks = chunk(extract(filename or "note.txt", raw), s.chunk_size, s.chunk_overlap)
            doc_id, created = store.add(title, filename, raw, chunks)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return dict(id=doc_id, title=title, chunks=len(chunks), created=created)

    @app.get("/api/health")
    def health():
        return dict(status="ok", version=__version__, embedder=store.embedder.name, llm=s.llm_enabled)

    @app.post("/api/documents", status_code=201)
    async def upload(files: Annotated[list[UploadFile], File()]):
        out = []
        for f in files:
            if not f.filename or not f.filename.lower().endswith(ALLOWED):
                raise HTTPException(415, f"{f.filename}: only {', '.join(ALLOWED)} are supported")
            raw = await f.read()
            if len(raw) > s.max_upload_mb * 1024 * 1024:
                raise HTTPException(413, f"{f.filename}: larger than {s.max_upload_mb} MB")
            out.append(ingest(Path(f.filename).stem, f.filename, raw))
        return out

    @app.post("/api/documents/text", status_code=201)
    def add_text(doc: TextDoc):
        return ingest(doc.title, None, doc.text.encode())

    @app.get("/api/documents")
    def documents():
        return store.documents()

    @app.delete("/api/documents/{doc_id}", status_code=204)
    def delete(doc_id: int):
        if not store.delete(doc_id):
            raise HTTPException(404, "Document not found")

    @app.get("/api/search")
    def do_search(q: str = Query(min_length=1, max_length=500), k: int = Query(5, ge=1, le=50),
                  mode: str = Query("hybrid", pattern="^(hybrid|vector|bm25)$")):
        return [dict(chunk_id=h.chunk.id, document_id=h.chunk.doc_id, title=h.chunk.title, heading=h.chunk.heading,
                     page=h.chunk.page, score=h.score, vector_rank=h.vector_rank, bm25_rank=h.bm25_rank, text=h.chunk.text)
                for h in search(store, q, k, mode)]

    @app.post("/api/ask")
    def ask(q: Question):
        return answer(s, q.question, search(store, q.question, q.k, q.mode))

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
