import math
from collections import Counter

import numpy as np
from aigym.harness import check, close, same_shape

DOCS = [["the", "cat", "sat"], ["the", "dog", "sat", "down"], ["cat", "cat", "cat"]]


def _ref(docs, query, k1=1.5, b=0.75):
    n = len(docs)
    avg = sum(map(len, docs)) / n if n else 0.0
    out = np.zeros(n)
    for q in query:
        df = sum(q in d for d in docs)
        if df == 0:
            continue
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        for i, d in enumerate(docs):
            f = d.count(q)
            ratio = len(d) / avg if avg > 0 else 0.0
            out[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * ratio))
    return out


def _corpus(seed, n=40):
    rng = np.random.default_rng(seed)
    vocab = [f"w{i}" for i in range(30)]
    p = 1.0 / np.arange(1, 31)
    p /= p.sum()
    return [list(rng.choice(vocab, size=int(rng.integers(3, 25)), p=p)) for _ in range(n)]


def test_hand_example(m):
    """matches a hand-computed score for one term"""
    got = m.BM25(DOCS).scores(["cat"])
    close(got, np.array([0.492151, 0.0, 0.803425]), rtol=1e-4, what="scores(['cat'])")


def test_shape_and_dtype(m):
    """returns a float array with one score per document"""
    got = m.BM25(DOCS).scores(["sat", "down"])
    check(isinstance(got, np.ndarray), f"scores must return a NumPy array, got {type(got).__name__}")
    same_shape(got, (3,), what="scores")
    check(got.dtype.kind == "f", f"scores must be floats, got dtype {got.dtype}")


def test_random_corpus(m):
    """random corpus and multi-term queries match the formula"""
    docs = _corpus(0)
    bm = m.BM25(docs)
    for q in (["w0"], ["w1", "w5", "w20"], ["w3", "w29"], ["w0", "w2", "w4", "w8", "w16"]):
        close(bm.scores(q), _ref(docs, q), rtol=1e-6, what=f"scores({q})")


def test_common_term_idf_positive(m):
    """a term in every document still has a small positive idf"""
    docs = [["a", "x"], ["a", "y"], ["a", "z"]]
    got = m.BM25(docs).scores(["a"])
    check(np.all(got > 0), f"a term in every document should still score > 0 (Lucene idf); got {got}")
    close(got, _ref(docs, ["a"]), what="scores(['a'])")


def test_length_normalization(m):
    """b controls length normalization; b=0 ignores document length"""
    docs = [["k"] + ["pad"] * 2, ["k"] + ["pad"] * 20] + [[f"other{i}"] for i in range(4)]
    s = m.BM25(docs, b=0.75).scores(["k"])
    check(s[0] > s[1], f"with b=0.75 the shorter doc should win; got {s[:2]}")
    s0 = m.BM25(docs, b=0.0).scores(["k"])
    close(s0[0], s0[1], what="b=0 scores of equal-tf docs of different length")
    close(m.BM25(docs, k1=0.9, b=0.3).scores(["k"]), _ref(docs, ["k"], 0.9, 0.3),
          what="scores with k1=0.9, b=0.3")


def test_repeated_query_terms(m):
    """a term repeated in the query counts twice"""
    docs = _corpus(1, 15)
    bm = m.BM25(docs)
    close(bm.scores(["w2", "w2"]), 2 * bm.scores(["w2"]), what="scores(['w2','w2']) vs 2*scores(['w2'])")


def test_edge_cases(m):
    """unknown terms, empty query, empty docs and an all-empty corpus give zeros"""
    bm = m.BM25(DOCS + [[]])
    close(bm.scores(["zebra"]), np.zeros(4), what="unknown term")
    close(bm.scores([]), np.zeros(4), what="empty query")
    check(bm.scores(["cat"])[3] == 0, "an empty document must score 0")
    close(m.BM25([[], []]).scores(["a"]), np.zeros(2), what="corpus of empty documents")


def test_docs_untouched(m):
    """does not modify the corpus"""
    docs = _corpus(2, 10)
    copy = [list(d) for d in docs]
    m.BM25(docs).scores(["w1", "w3"])
    check(docs == copy, "BM25 changed the docs list you passed in")
