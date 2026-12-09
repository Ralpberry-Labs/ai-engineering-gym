import numpy as np
from aigym.harness import check

CHUNKS = ["a b c d", "e f", "g h i j k l", "m"]
SCORES = [0.9, 0.2, 0.8, 0.5]


def words(s):
    return len(s.split())


def _ref(chunks, scores, budget, count):
    if budget <= 0:
        return []
    idx = sorted(range(len(chunks)), key=lambda i: (-scores[i], i))
    left, out = budget, []
    for i in idx:
        c = count(chunks[i])
        if c <= left:
            out.append(i)
            left -= c
    return sorted(out)


def _ids(got):
    return [int(i) for i in got]


def test_small_example(m):
    """packs the 4-chunk example"""
    got = _ids(m.pack_context(CHUNKS, SCORES, 7, words))
    check(got == [0, 1, 3], f"got {got}, want [0, 1, 3]")


def test_skips_and_continues(m):
    """a chunk that doesn't fit is skipped, smaller ones still go in"""
    chunks = ["x " * 10, "y " * 50, "z " * 5, "w " * 3]
    got = _ids(m.pack_context(chunks, [0.5, 0.99, 0.4, 0.3], 20, words))
    check(got == [0, 2, 3], f"got {got}, want [0, 2, 3]: the 50-token chunk can't fit, but the others can")


def test_document_order(m):
    """chosen chunks come back in document order, not score order"""
    got = _ids(m.pack_context(["p", "q", "r", "s"], np.array([0.1, 0.7, 0.9, 0.3]), 3, words))
    check(got == [1, 2, 3], f"got {got}, want [1, 2, 3] (sorted by position)")


def test_exact_fit(m):
    """a chunk that exactly fills the remaining budget is taken"""
    got = _ids(m.pack_context(["a b c", "d e"], [0.9, 0.8], 5, words))
    check(got == [0, 1], f"got {got}, want [0, 1]: 3 + 2 tokens fit a budget of 5 exactly")


def test_ties_prefer_earlier(m):
    """equal scores: the earlier chunk wins the space"""
    got = _ids(m.pack_context(["one two", "three four", "five six"], [0.5, 0.5, 0.5], 4, words))
    check(got == [0, 1], f"got {got}, want [0, 1]")


def test_random_corpus(m):
    """random chunks and budgets match the greedy policy and respect the budget"""
    rng = np.random.default_rng(0)
    chunks = [" ".join(["t"] * int(n)) for n in rng.integers(1, 120, size=300)]
    scores = np.round(rng.random(300), 2)  # rounding creates ties
    for budget in (50, 777, 3000, 100000):
        got = _ids(m.pack_context(chunks, scores, budget, words))
        want = _ref(chunks, list(scores), budget, words)
        used = sum(words(chunks[i]) for i in got)
        check(used <= budget, f"budget {budget}: your chunks use {used} tokens")
        check(got == want, f"budget {budget}: got {len(got)} chunks {got[:6]}...\n  want {len(want)} chunks {want[:6]}...")


def test_tokenizer_calls_and_empty(m):
    """calls count_tokens at most once per chunk; budget 0 or no chunks gives []"""
    calls = []

    def counting(s):
        calls.append(s)
        return len(s.split())

    chunks = [f"c{i} " * (i % 7 + 1) for i in range(50)]
    m.pack_context(chunks, list(range(50)), 60, counting)
    check(len(calls) <= 50, f"count_tokens was called {len(calls)} times for 50 chunks; call it once per chunk")
    check(_ids(m.pack_context(CHUNKS, SCORES, 0, words)) == [], "budget 0 must return []")
    check(_ids(m.pack_context([], [], 100, words)) == [], "no chunks must return []")


def test_inputs_untouched(m):
    """does not modify chunks or scores"""
    chunks, scores = list(CHUNKS), np.array(SCORES)
    m.pack_context(chunks, scores, 7, words)
    check(chunks == CHUNKS and np.array_equal(scores, SCORES), "pack_context changed its inputs")
