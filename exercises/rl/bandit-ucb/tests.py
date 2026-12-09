import numpy as np
from aigym.harness import check, close, unchanged


class ScriptedRng:
    """Stands in for np.random.Generator and records every call."""

    def __init__(self, randoms, ints=()):
        self.randoms, self.ints, self.calls = list(randoms), list(ints), []

    def random(self):
        self.calls.append("random")
        return self.randoms.pop(0)

    def integers(self, n):
        self.calls.append(f"integers({n})")
        return self.ints.pop(0)


def test_greedy_branch(m):
    """exploits when the draw is >= epsilon"""
    rng = ScriptedRng([0.5])
    a = m.epsilon_greedy(np.array([0.1, 0.9, 0.3]), 0.1, rng)
    check(a == 1, f"expected the greedy arm 1, got {a!r}")
    check(rng.calls == ["random"], f"expected exactly one rng.random() call, got {rng.calls}")


def test_explore_branch(m):
    """explores when the draw is < epsilon, with one integers(K) call"""
    rng = ScriptedRng([0.05], [2])
    a = m.epsilon_greedy(np.array([0.1, 0.9, 0.3]), 0.1, rng)
    check(a == 2, f"expected the random arm 2, got {a!r}")
    check(rng.calls == ["random", "integers(3)"], f"rng calls were {rng.calls}")
    check(isinstance(a, int), f"return a Python int, got {type(a).__name__}")


def test_ties_lowest_index(m):
    """greedy ties go to the lowest index"""
    a = m.epsilon_greedy(np.array([0.2, 0.7, 0.7]), 0.0, ScriptedRng([0.3]))
    check(a == 1, f"tie between arms 1 and 2 should pick 1, got {a!r}")


def test_ucb_untried_first(m):
    """UCB1 pulls the first untried arm before using the formula"""
    a = m.ucb1(np.array([5.0, 0.0, 0.0, 9.0]), np.array([3, 0, 0, 4]))
    check(a == 1, f"arm 1 has never been pulled, so pick it; got {a!r}")


def test_ucb_formula(m):
    """UCB1 matches q + c*sqrt(ln t / n)"""
    check(m.ucb1(np.array([1.0, 0.5]), np.array([10, 2])) == 1,
          "q=[1, 0.5], counts=[10, 2]: the rarely pulled arm 1 should win")
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.normal(size=6)
        n = rng.integers(1, 50, size=6)
        c = float(rng.uniform(0.2, 3.0))
        want = int(np.argmax(q + c * np.sqrt(np.log(n.sum()) / n)))
        got = m.ucb1(q, n, c=c)
        check(got == want, f"q={np.round(q, 3)}, counts={n}, c={c:.3f}: want arm {want}, got {got}")


def test_sample_mean(m):
    """sample-average updates give the exact mean of each arm's rewards"""
    rng = np.random.default_rng(1)
    q, n = np.zeros(3), np.zeros(3, dtype=int)
    seen = {0: [], 1: [], 2: []}
    for _ in range(40):
        arm = int(rng.integers(3))
        r = float(rng.normal(arm, 1.0))
        seen[arm].append(r)
        q, n = m.update_estimate(q, n, arm, r)
    close(np.asarray(n), np.array([len(seen[k]) for k in range(3)]), what="counts")
    close(q, np.array([np.mean(seen[k]) for k in range(3)]), what="estimates")


def test_constant_step(m):
    """alpha gives an exponential recency-weighted average"""
    q, n = np.array([1.0, 0.0]), np.array([0, 0])
    for r in (3.0, 3.0):
        q, n = m.update_estimate(q, n, 0, r, alpha=0.5)
    close(q, np.array([2.5, 0.0]), what="q after two alpha=0.5 updates toward 3")
    close(np.asarray(n), np.array([2, 0]), what="counts")


def test_inputs_untouched(m):
    """update_estimate returns new arrays and leaves the inputs alone"""
    q, n = np.array([0.5, 1.0]), np.array([2, 1])
    unchanged(lambda a, b: m.update_estimate(a, b, 1, 4.0), q, n)


def test_ucb_finds_best_arm(m):
    """a UCB1 run on a 4-armed bandit pulls the best arm most"""
    rng = np.random.default_rng(2)
    means = np.array([0.2, 0.5, 0.8, 0.4])
    q, n = np.zeros(4), np.zeros(4, dtype=int)
    for _ in range(600):
        a = m.ucb1(q, n)
        q, n = m.update_estimate(q, n, a, float(rng.normal(means[a], 0.3)))
    n = np.asarray(n)
    check(int(np.argmax(n)) == 2 and n[2] > 300,
          f"best arm is 2; pull counts were {n.tolist()}")
