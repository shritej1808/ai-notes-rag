"""Tokenisation shared by BM25, the hashing embedder and extractive answers."""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
STOPWORDS = frozenset(
    """a an and are as at be but by can could did do does for from had has have how i if in into is it its
    of on or our so such than that the their them then there these they this to was we were what when where
    which who why will with would you your about after also any each more most not only other over some""".split()
)


def stem(t: str) -> str:
    """Very light, predictable suffix stripping so query words meet note words:
    debugging→debug, restarts→restart, policies→policy, states/state→stat, created/create→creat, boxes→box.
    Not a linguistic stemmer: both sides are stemmed the same way, which is all matching needs."""
    if len(t) <= 4 or not t.isalpha():
        return t
    stripped = False
    if t.endswith("ies"):
        t, stripped = t[:-3] + "y", True
    elif t.endswith(("ing", "ed")) and len(t) - (3 if t.endswith("ing") else 2) >= 3:
        t, stripped = t[: -3 if t.endswith("ing") else -2], True
    elif t.endswith("es") and (t[-3] in "sxz" or t.endswith(("ches", "shes"))):
        t, stripped = t[:-2], True
    elif t.endswith("s") and not t.endswith("ss"):
        t = t[:-1]
    if stripped and len(t) > 3 and t[-1] == t[-2] and t[-1] not in "aeiouls":   # debugg → debug
        t = t[:-1]
    if len(t) > 4 and t.endswith("e"):
        t = t[:-1]
    return t


def tokens(text: str, keep_stopwords: bool = False) -> list[str]:
    """Lower-cased, lightly stemmed tokens. Compound tokens keep the whole form AND their parts
    (inter-state → inter-state, inter, state) so both exact and partial matches work."""
    out: list[str] = []
    for t in _TOKEN.findall(text.lower()):
        out.append(stem(t))
        if any(c in t for c in "-_."):
            out.extend(stem(p) for p in re.split(r"[-_.]", t) if p)
    return out if keep_stopwords else [t for t in out if t not in STOPWORDS and len(t) > 1]


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n{2,}|\n(?=[-*#\d])", text)
    return [" ".join(p.strip(" -*#\t").split()) for p in parts if len(p.strip()) > 20]
