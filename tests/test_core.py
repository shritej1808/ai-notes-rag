import numpy as np
import pytest

from notesrag.bm25 import BM25
from notesrag.embed import HashingEmbedder
from notesrag.ingest import chunk, extract
from notesrag.search import rrf
from notesrag.text import tokens


def test_tokens_drop_stopwords_and_keep_compound_terms():
    expected = ["crashloopbackoff", "application-test.yml", "application", "test", "yml"]
    assert tokens("What is the CrashLoopBackOff of application-test.yml?") == expected
    assert tokens("debugging restarts policies") == ["debug", "restart", "policy"]
    assert tokens("states state created create boxes") == ["stat", "stat", "creat", "creat", "box"]


def test_chunker_respects_headings_size_and_overlap():
    md = "# A\n\n" + "\n\n".join(f"para {i} " + "word " * 40 for i in range(6)) + "\n\n## B\n\nshort section"
    chunks = chunk(extract("n.md", md.encode()), size=400, overlap=80)
    assert all(len(c.text) <= 400 + 80 + 2 for c in chunks)
    assert chunks[0].heading == "A" and chunks[-1].heading == "A > B"
    assert chunks[-1].text == "short section"
    first_tail = chunks[0].text[-40:]
    assert first_tail in chunks[1].text  # overlap carried over
    with pytest.raises(ValueError):
        chunk([("x", None)], size=100, overlap=100)


def test_hashing_embedder_is_normalised_and_lexically_sensible():
    e = HashingEmbedder()
    v = e.embed(["kubernetes pod restart loop", "pod keeps restarting in kubernetes", "gst invoice tax"])
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
    assert v[0] @ v[1] > v[0] @ v[2]
    assert np.array_equal(e.embed(["same"]), e.embed(["same"]))


def test_bm25_prefers_rare_matching_terms():
    s = BM25(["the cat sat", "igst applies to inter-state supply", "the dog sat"]).scores("inter-state igst")
    assert s.index(max(s)) == 1 and s[0] == 0


def test_rrf_rewards_agreement():
    fused = rrf([[1, 2, 3], [2, 1, 4]])
    assert fused[1] == fused[2] > fused[3] > 0 and 4 in fused
