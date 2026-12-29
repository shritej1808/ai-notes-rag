"""Answers with citations.

* With an LLM (LLM_API_KEY set): grounded generation from numbered sources; the model must cite [n] and must say
  it doesn't know when the sources don't contain the answer.
* Without an LLM: extractive answer. The best sentences (by query-term overlap, weighted by retrieval rank) are quoted
  verbatim with their [n] citation. It never invents text.
"""

from __future__ import annotations

import math

import httpx

from .config import Settings
from .search import Hit
from .text import sentences, tokens

SYSTEM = (
    "You answer questions using ONLY the numbered sources provided. Cite sources inline like [1] or [2][3]. "
    "If the sources do not contain the answer, reply exactly: I don't know based on your notes. Be concise."
)


def citations(hits: list[Hit]) -> list[dict]:
    return [dict(n=i + 1, chunk_id=h.chunk.id, document_id=h.chunk.doc_id, title=h.chunk.title, heading=h.chunk.heading,
                 page=h.chunk.page, score=h.score, snippet=h.chunk.text[:280]) for i, h in enumerate(hits)]


def extractive(question: str, hits: list[Hit], max_sentences: int = 3) -> str:
    q = set(tokens(question))
    if not q or not hits:
        return "I don't know based on your notes."
    # candidate sentences from the top 3 hits; query terms weighted by rarity across the candidates (IDF)
    cands = [(rank, i, sents) for rank, h in enumerate(hits[:3]) for sents in [sentences(h.chunk.text)] for i in range(len(sents))]
    toks = [set(tokens(c[2][c[1]])) for c in cands]
    idf = {t: math.log(1 + len(cands) / (1 + sum(t in ts for ts in toks))) for t in q}
    scored = []
    for (rank, i, sents), ts in zip(cands, toks, strict=True):
        w = sum(idf[t] for t in q & ts)
        if w:
            scored.append((w / (1 + 0.15 * rank), rank, i, sents))
    if not scored:
        return "I don't know based on your notes."
    scored.sort(key=lambda x: (-x[0], x[1], x[2]))
    scored = [x for x in scored if x[0] >= 0.5 * scored[0][0]]
    # best sentence, then the sentence right after it (notes often state the "what" then the "how"), then other matches
    _, rank, i, sents = scored[0]
    picks = [(rank, sents[i])] + ([(rank, sents[i + 1])] if i + 1 < len(sents) else [])
    picks += [(r, ss[j]) for _, r, j, ss in scored[1:]]
    seen, out = set(), []
    for r, s in picks:
        if s not in seen:
            seen.add(s)
            out.append(f"{s} [{r + 1}]")
        if len(out) == max_sentences:
            break
    return " ".join(out)


def generate(settings: Settings, question: str, hits: list[Hit]) -> str:
    context = "\n\n".join(f"[{i + 1}] ({h.chunk.title}{' · ' + h.chunk.heading if h.chunk.heading else ''})\n{h.chunk.text}"
                          for i, h in enumerate(hits))
    r = httpx.post(f"{settings.llm_base_url.rstrip('/')}/chat/completions", timeout=60,
                   headers={"Authorization": f"Bearer {settings.llm_api_key}"},
                   json={"model": settings.llm_model, "temperature": 0,
                         "messages": [{"role": "system", "content": SYSTEM},
                                      {"role": "user", "content": f"Sources:\n{context}\n\nQuestion: {question}"}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def answer(settings: Settings, question: str, hits: list[Hit]) -> dict:
    mode = "extractive"
    text = extractive(question, hits)
    if settings.llm_enabled and hits:
        try:
            text, mode = generate(settings, question, hits), "llm"
        except Exception as e:  # fall back rather than fail the request
            mode = f"extractive (llm failed: {type(e).__name__})"
    return dict(answer=text, mode=mode, citations=citations(hits))
