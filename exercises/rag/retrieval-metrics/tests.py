import math

import numpy as np
from aigym.harness import check, close

RANKED = [["d1", "d2", "d3", "d4"], ["a", "b"], ["x"]]
QRELS = [{"d2": 1, "d4": 2, "d9": 1}, {"a": 3}, {}]
KEYS = ("recall", "precision", "mrr", "ndcg")


def _ref(ranked, qrels, k):
    rows = []
    for docs, rel in zip(ranked, qrels):
        R = sum(g > 0 for g in rel.values())
        if R == 0:
            continue
        top = docs[:k]
        h = [rel.get(d, 0) > 0 for d in top]
        rr = 0.0
        for i, x in enumerate(h):
            if x:
                rr = 1 / (i + 1)
                break
        dcg = sum((2 ** rel.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(top))
        ide = sorted(rel.values(), reverse=True)[:k]
        idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ide))
        rows.append((sum(h) / R, sum(h) / k, rr, dcg / idcg))
    if not rows:
        return dict.fromkeys(KEYS, 0.0)
    a = np.mean(rows, axis=0)
    return dict(zip(KEYS, a))


def _cmp(got, want, what):
    check(isinstance(got, dict), f"{what}: evaluate must return a dict, got {type(got).__name__}")
    for key in KEYS:
        check(key in got, f"{what}: missing key '{key}'")
        close(float(got[key]), want[key], rtol=1e-6, what=f"{what} {key}")


def test_hand_example(m):
    """matches the worked example"""
    idcg = 3 + 1 / math.log2(3) + 0.5
    want = {"recall": (1 / 3 + 1) / 2, "precision": 1 / 3, "mrr": 0.75,
            "ndcg": ((1 / math.log2(3)) / idcg + 1) / 2}
    _cmp(m.evaluate(RANKED, QRELS, 3), want, "example")


def test_precision_divides_by_k(m):
    """precision@k divides by k even when fewer than k docs came back"""
    got = m.evaluate([["a", "b"]], [{"a": 1, "b": 1}], 5)
    close(float(got["precision"]), 0.4, what="precision@5 with 2 retrieved, both relevant")


def test_graded_gain(m):
    """nDCG uses the 2^grade - 1 gain"""
    got = m.evaluate([["x", "y"]], [{"x": 1, "y": 3}], 2)
    want = (1 + 7 / math.log2(3)) / (7 + 1 / math.log2(3))
    close(float(got["ndcg"]), want, what="nDCG with grades 1 then 3")


def test_ideal_includes_unretrieved(m):
    """IDCG counts relevant docs the system never retrieved"""
    got = m.evaluate([["a", "z"]], [{"a": 1, "b": 1}], 2)
    close(float(got["ndcg"]), 1 / (1 + 1 / math.log2(3)), what="nDCG when doc 'b' was missed")
    close(float(got["recall"]), 0.5, what="recall when doc 'b' was missed")


def test_mrr_cutoff(m):
    """a relevant doc below rank k does not count for MRR@k"""
    got = m.evaluate([["n1", "n2", "n3", "hit"]], [{"hit": 1}], 3)
    close(float(got["mrr"]), 0.0, what="MRR@3 when the first hit is at rank 4")


def test_skips_queries_without_relevant(m):
    """queries with no relevant docs are skipped; all skipped gives zeros"""
    got = m.evaluate([["a"], ["b"]], [{"a": 1}, {"b": 0}], 1)
    _cmp(got, dict.fromkeys(KEYS, 1.0), "one perfect query plus one with only grade-0 labels")
    got = m.evaluate([["a"]], [{}], 3)
    _cmp(got, dict.fromkeys(KEYS, 0.0), "every query skipped")


def test_random_batch(m):
    """50 random queries with graded labels match the definitions"""
    rng = np.random.default_rng(0)
    ranked, qrels = [], []
    for _ in range(50):
        docs = [int(x) for x in rng.permutation(100)[:int(rng.integers(5, 30))]]
        labelled = rng.choice(100, size=int(rng.integers(0, 12)), replace=False)
        ranked.append(docs)
        qrels.append({int(d): int(rng.integers(0, 4)) for d in labelled})
    for k in (1, 5, 10, 20):
        _cmp(m.evaluate(ranked, qrels, k), _ref(ranked, qrels, k), f"k={k}")


def test_inputs_untouched(m):
    """does not modify ranked or qrels"""
    ranked = [list(r) for r in RANKED]
    qrels = [dict(q) for q in QRELS]
    m.evaluate(ranked, qrels, 2)
    check(ranked == RANKED and qrels == QRELS, "evaluate changed its inputs")
