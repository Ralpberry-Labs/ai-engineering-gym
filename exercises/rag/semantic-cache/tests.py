import numpy as np
from aigym.harness import check, raises


def v(*xs):
    return np.array(xs, dtype=float)


def test_hit_and_miss(m):
    """returns the answer for a similar query and None for a different one"""
    c = m.SemanticCache(capacity=4, threshold=0.9)
    c.put(v(1, 0), "A")
    got = c.get(v(0.98, 0.1))
    check(got == "A", f"get of a near-identical query returned {got!r}, want 'A'")
    got = c.get(v(0, 1))
    check(got is None, f"get of an orthogonal query returned {got!r}, want None")
    got = c.get(v(50, 4))
    check(got == "A", f"cosine ignores length: get([50, 4]) returned {got!r}, want 'A'")
    check((c.hits, c.misses) == (2, 1), f"hits, misses = {(c.hits, c.misses)}, want (2, 1)")


def test_threshold_inclusive(m):
    """a similarity exactly equal to the threshold is a hit"""
    c = m.SemanticCache(capacity=2, threshold=0.6)
    c.put(v(3, 4), "B")
    got = c.get(v(1, 0))
    check(got == "B", f"cosine([3,4],[1,0]) = 0.6 >= threshold 0.6 should hit; got {got!r}")


def test_best_match_wins(m):
    """returns the most similar entry when several pass the threshold"""
    c = m.SemanticCache(capacity=5, threshold=0.5)
    c.put(v(1, 0, 0), "x")
    c.put(v(1, 1, 0), "xy")
    c.put(v(0, 0, 1), "z")
    got = c.get(v(1, 0.9, 0.05))
    check(got == "xy", f"got {got!r}, want 'xy' (cosine 0.998 beats 0.74)")


def test_lru_eviction(m):
    """evicts the least recently used entry, and a hit counts as a use"""
    c = m.SemanticCache(capacity=2, threshold=0.95)
    c.put(v(1, 0, 0), "a")
    c.put(v(0, 1, 0), "b")
    check(c.get(v(1, 0, 0)) == "a", "expected a hit on 'a'")
    c.put(v(0, 0, 1), "c")  # over capacity: 'b' is now least recently used
    check(len(c) == 2, f"len(cache) = {len(c)}, want 2")
    check(c.get(v(0, 1, 0)) is None, "'b' should have been evicted (it was used least recently)")
    check(c.get(v(1, 0, 0)) == "a", "'a' was used by a hit, so it must survive the eviction")
    check(c.get(v(0, 0, 1)) == "c", "'c' was just added and must be in the cache")


def test_counters_on_empty_cache(m):
    """a lookup on an empty cache counts as a miss"""
    c = m.SemanticCache(capacity=3)
    check(c.get(v(1, 2, 3)) is None, "an empty cache must return None")
    check((c.hits, c.misses) == (0, 1), f"hits, misses = {(c.hits, c.misses)}, want (0, 1)")
    check(len(c) == 0, f"len(empty cache) = {len(c)}")


def test_keeps_own_copy(m):
    """changing the caller's array after put does not change the cache"""
    c = m.SemanticCache(capacity=2, threshold=0.9)
    e = v(1, 0)
    c.put(e, "A")
    e[:] = [0.0, 1.0]  # the caller reuses its buffer
    got = c.get(v(1, 0))
    check(got == "A", f"after the caller overwrote its array, get([1, 0]) returned {got!r}, want 'A'")


def test_many_entries(m):
    """random workload: every stored question is found again, capacity is respected"""
    rng = np.random.default_rng(0)
    E = rng.normal(size=(300, 64))
    c = m.SemanticCache(capacity=100, threshold=0.95)
    for i in range(300):
        c.put(E[i], i)
    check(len(c) == 100, f"len = {len(c)}, want 100")
    for i in range(200, 300):
        got = c.get(E[i] + 0.01 * rng.normal(size=64))
        check(got == i, f"query near entry {i} returned {got!r}")
    check(c.get(E[5]) is None, "entry 5 should have been evicted long ago")
    check((c.hits, c.misses) == (100, 1), f"hits, misses = {(c.hits, c.misses)}, want (100, 1)")


def test_bad_capacity_and_zero_vector(m):
    """capacity < 1 raises; a zero-vector query misses"""
    raises(ValueError, m.SemanticCache, 0, msg="capacity 0 must raise ValueError")
    c = m.SemanticCache(capacity=2, threshold=0.5)
    c.put(v(1, 1), "A")
    check(c.get(v(0, 0)) is None, "a zero-vector query has cosine 0 and must miss")
