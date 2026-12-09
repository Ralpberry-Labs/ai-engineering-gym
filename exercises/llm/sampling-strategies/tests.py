import numpy as np
from aigym.harness import check, close, unchanged

NEG = -np.inf


def _probs(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def _ref_sample(logits, u, T=1.0, k=None, p=None):
    out = []
    for row, ui in zip(logits, u):
        x = row / T
        if k is not None and k < len(x):
            x = np.where(x >= np.sort(x)[-k], x, NEG)
        if p is not None:
            pr = _probs(x)
            keep = np.zeros(len(x), bool)
            mass = 0.0
            for i in sorted(range(len(x)), key=lambda j: -pr[j]):
                if mass < p:
                    keep[i] = True
                mass += pr[i]
            x = np.where(keep, x, NEG)
        cdf = np.cumsum(_probs(x))
        out.append(int(np.searchsorted(cdf, ui * cdf[-1], side="right")))
    return np.array(out)


def _ids(a):
    return [int(t) for t in np.asarray(a).ravel()]


def test_top_k_hand(m):
    """top-k keeps the k largest logits and sets the rest to -inf"""
    x = np.array([[1.0, 3.0, 2.0, 0.0], [5.0, 5.0, 1.0, 5.0]])
    got = m.top_k_filter(x, 2)
    close(got[0], np.array([NEG, 3.0, 2.0, NEG]), what="top_k_filter([1, 3, 2, 0], k=2)")
    close(got[1], np.array([5.0, 5.0, NEG, 5.0]), what="top_k_filter with a tie at the cut (ties are kept)")
    close(m.top_k_filter(x, 10), x, what="top_k_filter with k >= vocab size")


def test_top_p_hand(m):
    """top-p keeps the token that crosses p and drops the rest"""
    x = np.log(np.array([[0.05, 0.3, 0.5, 0.15]]))
    close(m.top_p_filter(x, 0.7), np.where([[0, 1, 1, 0]], x, NEG),
          what="top_p_filter(probs [.05, .3, .5, .15], p=0.7): keep 0.5 and 0.3")
    close(m.top_p_filter(x, 0.9), np.where([[0, 1, 1, 1]], x, NEG), what="top_p_filter(p=0.9)")
    close(m.top_p_filter(x, 0.01), np.where([[0, 0, 1, 0]], x, NEG),
          what="top_p_filter(p=0.01) must still keep the top token")


def test_inverse_cdf(m):
    """sample picks the first token whose cumulative probability exceeds u"""
    x = np.log(np.array([[0.2, 0.5, 0.3]] * 5))
    u = np.array([0.1, 0.25, 0.69, 0.75, 0.9999999])
    got = _ids(m.sample(x, u))
    check(got == [0, 1, 1, 2, 2], f"sample with probs [.2, .5, .3] and u={u.tolist()}: got {got}, want [0, 1, 1, 2, 2]")


def test_greedy_at_zero_temperature(m):
    """temperature 0 is argmax, whatever u is"""
    x = np.array([[0.1, 2.0, 2.0, -1.0], [3.0, 0.0, 0.0, 0.0]])
    got = _ids(m.sample(x, np.array([0.99, 0.99]), temperature=0.0))
    check(got == [1, 0], f"greedy picks: got {got}, want [1, 0] (lowest index on a tie)")


def test_temperature(m):
    """temperature rescales logits before sampling"""
    x = np.random.default_rng(0).normal(size=(6, 9)) * 2
    u = np.random.default_rng(1).uniform(size=6)
    for T in (0.5, 2.0):
        got, want = _ids(m.sample(x, u, temperature=T)), _ids(_ref_sample(x, u, T))
        check(got == want, f"temperature={T}: got {got}, want {want}")


def test_samples_only_kept_tokens(m):
    """after filtering, samples come only from kept tokens, renormalized"""
    x = np.log(np.array([[0.1, 0.4, 0.2, 0.3]] * 4))
    u = np.array([0.0, 0.5, 0.99, 0.999999])
    got = _ids(m.sample(x, u, top_k=2))
    want = _ids(_ref_sample(x, u, k=2))
    check(got == want, f"top_k=2 samples: got {got}, want {want} (renormalize over the kept tokens)")


def test_full_pipeline(m):
    """temperature, then top-k, then top-p, on a batch"""
    rng = np.random.default_rng(2)
    x = rng.normal(size=(40, 12)) * 3
    u = rng.uniform(size=40)
    for T, k, p in [(0.7, 8, 0.8), (1.5, 5, 0.6), (2.5, None, 0.5)]:
        got = _ids(unchanged(lambda a, b: m.sample(a, b, temperature=T, top_k=k, top_p=p), x, u, what="logits/u"))
        want = _ids(_ref_sample(x, u, T, k, p))
        bad = [i for i in range(40) if got[i] != want[i]]
        check(not bad, f"T={T}, top_k={k}, top_p={p}: {len(bad)} of 40 rows differ, first row {bad[:1]} "
              f"(got {[got[i] for i in bad[:1]]}, want {[want[i] for i in bad[:1]]})")
