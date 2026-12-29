# AI Notes Search (RAG)

**Ask your notes, get answers with citations.** Upload Markdown, text or PDF notes; it chunks them by heading, indexes them for **hybrid search** (BM25 + embeddings, fused with Reciprocal Rank Fusion) and answers questions **only from your notes**, with numbered citations back to the exact section and page. It works **fully offline** by default; plug in any OpenAI-compatible model for semantic embeddings and generated answers.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-store-003B57?logo=sqlite&logoColor=white)
![CI](https://github.com/shritej1808/ai-notes-rag/actions/workflows/ci.yml/badge.svg)

> **AI assistants and new contributors:** read [`AGENTS.md`](AGENTS.md) first. It covers the pipeline, every algorithm choice, the file map, evaluation, gotchas and the roadmap.

## How it works
```
upload (.md .txt .pdf) ─► extract (pypdf keeps page numbers) ─► chunk by heading, ~800 chars, 150 overlap
                       ─► embed (offline hashing or OpenAI-compatible) ─► SQLite (chunks + vectors), dedupe by SHA-256
question ─► BM25 top-30 ┐
         ─► vector top-30 ┴─► Reciprocal Rank Fusion (k=60) ─► top-k chunks
         ─► answer: LLM with "cite [n] or say I don't know"  |  offline: extractive best sentences + [n]
```

## Features
- **Hybrid retrieval** with RRF; switch to `bm25` or `vector` per query to compare.
- **Grounded answers:** every sentence carries `[n]` citations; an unknown topic gives *"I don't know based on your notes."*
- **Offline by default:** a feature-hashing embedder and an extractive answerer, with no API keys or GPU.
- **Bring your own model:** `EMBEDDINGS=openai` plus `LLM_API_KEY` works with OpenAI, Azure OpenAI, Ollama, LM Studio, Groq and others (`LLM_BASE_URL`).
- Heading-aware chunking (citations show `Doc > Section > Subsection`), page numbers for PDFs, duplicate uploads ignored.
- Bento-style single-page UI; REST API with OpenAPI docs at `/docs`.

## Quick start
```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
uvicorn notesrag.api:app --reload          # http://localhost:8000, drop the files from samples/
```
Docker: `docker build -t notes-rag . && docker run -p 8000:8000 -v $PWD/data:/data notes-rag`

With a model (optional):
```bash
export LLM_API_KEY=sk-...                  # LLM_BASE_URL=http://localhost:11434/v1 for Ollama
export EMBEDDINGS=openai EMBED_MODEL=text-embedding-3-small LLM_MODEL=gpt-4o-mini
```
Documents are tagged with the embedder that indexed them; after switching embedders, re-upload so vectors are comparable.

## Evaluation
`python -m eval.run_eval` runs 10 questions over the 4 sample notes (`eval/qa.json`) and reports retrieval hit@1, hit@3 and MRR per mode. The current result with the offline embedder is **1.00 / 1.00 / 1.000 for bm25, vector and hybrid**. That's a small **sanity check, not a benchmark**: the set is tiny and lexical. CI runs it on every push and fails if hybrid hit@3 drops below 0.8.

## API
| Method | Path | |
|---|---|---|
| POST | `/api/documents` (multipart `files`) | .md .txt .pdf, max 20MB each |
| POST | `/api/documents/text` `{title, text}` | Paste a note |
| GET / DELETE | `/api/documents`, `/api/documents/{id}` | |
| GET | `/api/search?q=&k=5&mode=hybrid` | Ranked chunks with vector and BM25 ranks |
| POST | `/api/ask` `{question, k, mode}` | `{answer, mode, citations[]}` |
| GET | `/api/health` | Embedder, LLM on or off |

## Local development (IDE)
1. Python 3.11+. **VS Code:** open the folder, select the `.venv` interpreter, and run "Python: FastAPI" or `uvicorn notesrag.api:app --reload`. **PyCharm:** open the folder, set the interpreter to `.venv`, and use a FastAPI run configuration with app `notesrag.api:app`.
2. `pip install -r requirements-dev.txt && ruff check . && pytest -q`. No network is needed.

## License
MIT
