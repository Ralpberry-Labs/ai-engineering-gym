import random

from aigym.harness import check, close


def _ref(rankings, k=60):
    sc, first = {}, {}
    for r in rankings:
        seen = set()
        for i, d in enumerate(r, 1):
            if d in seen:
                continue
            seen.add(d)
            first.setdefault(d, len(first))
            sc[d] = sc.get(d, 0.0) + 1.0 / (k + i)
    return sorted(sc.items(), key=lambda t: (-t[1], first[t[0]]))


def _check_list(got, want, what):
    got = list(got)
    check(len(got) == len(want), f"{what}: {len(got)} results, want {len(want)}")
    ids = [g[0] for g in got]
    check(ids == [w[0] for w in want], f"{what}: order {ids[:8]}\n  want {[w[0] for w in want][:8]}")
    close([float(g[1]) for g in got], [w[1] for w in want], rtol=1e-9, what=f"{what} scores")


def test_small_example(m):
    """two short lists fuse as in the example"""
    got = m.rrf([["a", "b", "c"], ["c", "a"]], k=60)
    _check_list(got, [("a", 1 / 61 + 1 / 62), ("c", 1 / 63 + 1 / 61), ("b", 1 / 62)], "rrf example")


def test_ranks_start_at_one(m):
    """the top result of a single list scores 1/(k+1)"""
    got = m.rrf([[7, 8]], k=60)
    _check_list(got, [(7, 1 / 61), (8, 1 / 62)], "single ranking")


def test_uses_k(m):
    """the k argument changes the scores"""
    got = m.rrf([["x", "y"], ["y", "z"]], k=1)
    _check_list(got, _ref([["x", "y"], ["y", "z"]], 1), "rrf with k=1")


def test_ties_first_appearance(m):
    """equal scores keep first-appearance order, not sorted id order"""
    got = m.rrf([["zeta", "alpha"], ["alpha", "zeta"]])
    _check_list(got, [("zeta", 1 / 61 + 1 / 62), ("alpha", 1 / 62 + 1 / 61)], "tied ids")
    got = m.rrf([[30, 10], [20]])
    _check_list(got, [(30, 1 / 61), (20, 1 / 61), (10, 1 / 62)], "tie between lists")


def test_random_hybrid(m):
    """three random rankings of 200 ids match the formula"""
    r = random.Random(3)
    ids = list(range(300))
    rankings = [r.sample(ids, 200), r.sample(ids, 120), r.sample(ids, 50)]
    _check_list(m.rrf(rankings), _ref(rankings), "random fusion")


def test_duplicate_in_one_ranking(m):
    """a repeated id inside one ranking counts only at its best position"""
    got = m.rrf([["a", "b", "a"], ["b"]])
    _check_list(got, [("b", 1 / 62 + 1 / 61), ("a", 1 / 61)], "duplicate id")


def test_empty_inputs(m):
    """no rankings or only empty ones give an empty list"""
    check(list(m.rrf([])) == [], "rrf([]) must return []")
    check(list(m.rrf([[], []])) == [], "rrf([[], []]) must return []")
    _check_list(m.rrf([[], ["q"]]), [("q", 1 / 61)], "one empty ranking")


def test_inputs_untouched(m):
    """does not modify the rankings"""
    rankings = [["a", "b", "c"], ["c", "b"]]
    m.rrf(rankings)
    check(rankings == [["a", "b", "c"], ["c", "b"]], "rrf changed the input lists")
