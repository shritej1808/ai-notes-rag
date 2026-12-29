# AGENTS.md: full context for AI assistants and contributors

Everything needed to continue **ai-notes-rag** with no prior conversation. Read it fully and keep it current.

## 1. Purpose
- **Problem:** personal notes (Markdown, text, PDFs) pile up; keyword search misses paraphrases and chat-with-your-docs tools hallucinate or need cloud keys.
- **Solution:** a small, transparent RAG service with hybrid retrieval, **mandatory citations**, an explicit "I don't know", and a fully offline mode.
- **Portfolio angle:** demonstrates retrieval engineering (chunking, BM25, embeddings, RRF), grounded generation, evaluation, and clean Python and FastAPI.

## 2. Stack
Python 3.12, FastAPI 0.115, uvicorn, numpy, pypdf, httpx, SQLite (stdlib). Tests use pytest and FastAPI TestClient; lint is ruff (rules E, F, I, B, UP; line length 140). Exact versions are pinned in `requirements*.txt`.

## 3. Pipeline (where each step lives)
1. **Extract** (`ingest.extract`): PDF → one block per page with `page` set (pypdf `extract_text`; scanned PDFs return empty text and produce no chunks). md/txt → one block (UTF-8, replacement on errors).
2. **Chunk** (`ingest.chunk`): `_sections` splits on Markdown headings, keeping a heading **path** (`A > B`); paragraphs are packed up to `CHUNK_SIZE` (800) characters with `CHUNK_OVERLAP` (150) characters carried into the next chunk; paragraphs longer than `size` are hard-split on whitespace. `overlap >= size` raises ValueError.
3. **Embed** (`embed.py`): text embedded = `heading + "\n" + chunk`.
   - `HashingEmbedder(dim=1024)`: unigrams and bigrams from `text.tokens`, blake2b hash → index and sign, sublinear TF (1 + ln c), L2-normalised. Deterministic, offline, **lexical only**.
   - `OpenAIEmbedder`: POST `{base}/embeddings`, batches of 96, re-sorted by `index`, L2-normalised.
4. **Store** (`store.Store`): SQLite tables `documents(id, title, filename, sha256 UNIQUE, embedder, created_at)` and `chunks(id, doc_id FK CASCADE, ord, text, heading, page, embedding BLOB float32)`. Duplicate content (same sha256) returns the existing id with `created=False`. An in-memory index `(chunks, matrix, BM25)` is built lazily, **only for chunks whose document embedder equals the current one**, and invalidated on add or delete. A thread lock guards writes and index builds.
5. **Search** (`search.search`): vector = `matrix @ embed(query)` (cosine), top `pool`=30 with sim > 0; BM25 (k1=1.5, b=0.75) top 30 with score > 0; fused with `rrf(k=60)`; returns `Hit(chunk, score, vector_rank, bm25_rank)`. Modes: hybrid, vector, bm25.
6. **Answer** (`answer.answer`):
   - With `LLM_API_KEY`: `/chat/completions`, temperature 0, system prompt requires `[n]` citations or the exact string "I don't know based on your notes." Any exception falls back to extractive and reports `mode="extractive (llm failed: X)"`.
   - Extractive: candidate sentences from the top 3 hits; score = Σ IDF of matched query terms (IDF over the candidate sentences) ÷ (1 + 0.15·rank); keep candidates ≥ 50% of the best; output = best sentence, **then the sentence right after it** in the same chunk, then the others; max 3 sentences, each with `[rank+1]`.
   - Citations: `n, chunk_id, document_id, title, heading, page, score, snippet(280)`.

## 4. Text normalisation (`text.py`) (affects everything; change with care and re-run eval)
- Tokens: regex `[a-z0-9]+(?:[-_.][a-z0-9]+)*` on lower-cased text; compound tokens also emit their parts (`inter-state` → `inter-state`, `inter`, `state`); stopwords and 1-character tokens are dropped.
- `stem()`: light and **predictable**, applied identically to query and notes: ies→y, strip ing/ed (≥ 3 characters left), es only after s/x/z/ch/sh, s (not ss); de-double the final consonant only after a suffix strip; drop a final `e` when the length is over 4. Examples: debugging→debug, states/state→stat, created/create→creat, crashloopbackoff unchanged. Earlier bugs (states→stat versus state→state, crashloopbackoff→crashloopbackof) are covered by `test_core.py`.
- `sentences()`: splits on sentence ends, blank lines and list or heading starts; collapses internal whitespace; drops fragments of 20 characters or less.

## 5. Configuration (`config.Settings`, env vars)
`DATA_DIR` (data), `EMBEDDINGS` (hash|openai), `LLM_API_KEY`, `LLM_BASE_URL` (https://api.openai.com/v1), `LLM_MODEL` (gpt-4o-mini), `EMBED_MODEL` (text-embedding-3-small), `CHUNK_SIZE` (800), `CHUNK_OVERLAP` (150), `MAX_UPLOAD_MB` (20). `create_app(settings)` takes explicit settings (used by tests with a tmp dir).

## 6. File map
| Path | Purpose |
|---|---|
| `notesrag/api.py` | FastAPI app factory and routes; serves `static/` (UI at `/`, assets at `/static/*`) |
| `notesrag/config.py` | Settings |
| `notesrag/text.py` | Tokens, stemming, sentences |
| `notesrag/ingest.py` | Extract and chunk |
| `notesrag/embed.py` | Embedders |
| `notesrag/bm25.py` | BM25 |
| `notesrag/store.py` | SQLite and index |
| `notesrag/search.py` | RRF hybrid search |
| `notesrag/answer.py` | Extractive and LLM answers, citations |
| `notesrag/static/*` | UI (citations `[n]` become clickable chips that scroll to the source) |
| `samples/*.md` | 4 demo notes (Kubernetes, Spring Boot, GST, interview prep), written for this repo |
| `eval/qa.json`, `eval/run_eval.py` | 10 Q→doc pairs; hit@1, hit@3 and MRR per mode |
| `tests/test_core.py`, `tests/test_api.py` | Unit and API tests (12) |

## 7. Tests and evaluation
- Core: tokens, stemming and compounds; chunk size, heading path and overlap; embedder normalisation, similarity order and determinism; BM25 idf preference; RRF agreement.
- API: upload samples → ask "How do I debug CrashLoopBackOff?" → extractive answer contains `kubectl logs` with `[1]` from `kubernetes > Debugging CrashLoopBackOff`; "Which tax applies between states?" → answer mentions IGST and nothing from Kubernetes; search ranks; an unknown topic gives "I don't know"; dedupe; text docs; delete 204 then 404; 415 for .exe; PDF page numbers; eval floor (hybrid hit@3 ≥ 0.8).
- Current eval: 1.00 everywhere on the tiny sample set. Treat it as a regression guard, not a quality claim.

## 8. Known limitations
1. The hashing embedder is lexical: paraphrases with no shared words won't match (use `EMBEDDINGS=openai` or add a local model; see roadmap).
2. Brute-force vector search in numpy: fine to roughly 100k chunks; beyond that use an ANN index.
3. No auth or multi-user; single SQLite file.
4. Scanned PDFs need OCR (not included).
5. Changing the embedder hides older documents from search until they're re-uploaded (by design, since mixing vector spaces is wrong).

## 9. Roadmap
1. **Local semantic embeddings:** optional `sentence-transformers` (all-MiniLM-L6-v2) or `fastembed` backend behind `EMBEDDINGS=local`.
2. **Re-embed command:** re-index all documents for the current embedder without re-uploading (keep raw text in the DB).
3. **Bigger eval:** 50+ paraphrased questions, an answer-faithfulness check (does every cited sentence support the answer?), and a CI threshold.
4. **Cross-encoder re-ranking** of the top 20.
5. **Streaming answers** (SSE) in the API and UI.
6. **Sources:** Obsidian vault folder watch, Notion export, web clipper.
7. **ANN index** (hnswlib or sqlite-vec) once over 50k chunks.
8. **Auth** and per-user collections.

## 10. Verify a change
```bash
pip install -r requirements-dev.txt
ruff check . && pytest -q && python -m eval.run_eval
uvicorn notesrag.api:app --reload    # upload samples/*.md and ask the questions in eval/qa.json
```

## UI theme
The UI uses the shared kit `bento.css` + `theme.js` (identical copies in all of the owner's repos; edit the master copy and re-copy). This app uses `<html data-theme="ai">`; themes: bento, ops, finance, bank, chat, ai, link. `theme.js` sets `data-mode` (light/dark) from localStorage key `ui-mode`, falling back to the OS preference, and injects the toggle into `.top`. **Never hard-code colours** in pages or JS: use variables (`--ink`, `--muted`, `--surface`, `--surface-2`, `--line`, `--accent`, `--ok`, `--warn`, `--bad`, `--c1`..`--c5`). For SVG use `style="stroke:var(--c1)"`, because CSS variables don't work in presentation attributes. All URLs in the UI are relative so the app also works behind a path prefix (e.g. `/shritej1808/<app>/`).
