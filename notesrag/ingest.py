"""Turn uploads into text, then into overlapping chunks that remember their heading and page.

Chunking strategy: split on markdown headings first (so chunks don't straddle topics), then pack paragraphs up to
``size`` characters with ``overlap`` characters carried over, so a sentence cut at a boundary is still retrievable.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass

from pypdf import PdfReader


@dataclass(frozen=True)
class Chunk:
    text: str
    heading: str | None
    page: int | None


def extract(filename: str, data: bytes) -> list[tuple[str, int | None]]:
    """Return (text, page) blocks. PDFs keep page numbers; text and markdown are one block."""
    name = filename.lower()
    if name.endswith(".pdf") or data[:4] == b"%PDF":
        reader = PdfReader(io.BytesIO(data))
        return [(p.extract_text() or "", i + 1) for i, p in enumerate(reader.pages)]
    return [(data.decode("utf-8", errors="replace"), None)]


_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$", re.M)


def _sections(text: str) -> list[tuple[str | None, str]]:
    """Split markdown into (heading path, body) sections. Text before the first heading has heading None."""
    out: list[tuple[str | None, str]] = []
    stack: list[tuple[int, str]] = []
    last, heading = 0, None
    for m in _HEADING.finditer(text):
        if m.start() > last:
            out.append((heading, text[last : m.start()]))
        level = len(m.group(1))
        stack = [s for s in stack if s[0] < level] + [(level, m.group(2).strip())]
        heading = " > ".join(s[1] for s in stack)
        last = m.end()
    out.append((heading, text[last:]))
    return [(h, b) for h, b in out if b.strip()]


def chunk(blocks: list[tuple[str, int | None]], size: int = 800, overlap: int = 150) -> list[Chunk]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks: list[Chunk] = []
    for text, page in blocks:
        for heading, body in _sections(text):
            paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
            buf = ""
            for p in paras:
                while len(p) > size:  # very long paragraph: hard-split on whitespace
                    cut = p.rfind(" ", 0, size)
                    cut = cut if cut > size // 2 else size
                    pieces = (buf + "\n\n" + p[:cut]).strip() if buf else p[:cut]
                    chunks.append(Chunk(pieces, heading, page))
                    buf, p = p[max(0, cut - overlap) : cut], p[cut:].strip()
                if len(buf) + len(p) + 2 > size and buf:
                    chunks.append(Chunk(buf.strip(), heading, page))
                    buf = buf[-overlap:] if overlap else ""
                buf = (buf + "\n\n" + p).strip() if buf else p
            if buf.strip():
                chunks.append(Chunk(buf.strip(), heading, page))
    return chunks
