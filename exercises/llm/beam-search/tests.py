import numpy as np
from aigym.harness import check, close

BOS, EOS = 0, 1


def _markov(table):
    """step_fn whose next-token log-probs depend only on the last token."""
    with np.errstate(divide="ignore"):
        logt = np.log(np.asarray(table, dtype=float))
    calls = []

    def step(prefixes):
        calls.append([list(p) for p in prefixes])
        return np.stack([logt[p[-1]] for p in prefixes])
    step.calls = calls
    return step


def _random_table(seed, V=6):
    r = np.random.default_rng(seed)
    t = r.uniform(0.05, 1.0, size=(V, V))
    return t / t.sum(1, keepdims=True)


def _ref(step, beam, max_len, alpha):
    beams, done = [([BOS], 0.0)], []
    for _ in range(max_len):
        if not beams:
            break
        lp = step([b[0] for b in beams])
        c = sorted(((s + lp[i, t], i, t) for i, (_, s) in enumerate(beams) for t in range(lp.shape[1])),
                   key=lambda z: (-z[0], z[1], z[2]))[:beam]
        nb = []
        for s, i, t in c:
            (done if t == EOS else nb).append((beams[i][0] + [t], s))
        beams = nb
    done += beams
    out = [(tk[1:], s / len(tk[1:]) ** alpha) for tk, s in done]
    return sorted(out, key=lambda h: (-h[1], len(h[0]), h[0]))


def _toks(h):
    return [int(t) for t in h[0]]


# Token 2 looks best first (0.6) but leads nowhere good; token 3 (0.4) leads to a sure EOS.
TRAP = [
    [0.0, 0.0, 0.6, 0.4],   # after BOS
    [0.0, 1.0, 0.0, 0.0],   # after EOS (never used)
    [0.0, 0.5, 0.0, 0.5],   # after 2: EOS or 3, each 0.5
    [0.0, 1.0, 0.0, 0.0],   # after 3: EOS for sure
]


def test_beam_one_is_greedy(m):
    """beam_size=1 is greedy decoding"""
    res = m.beam_search(_markov(TRAP), BOS, EOS, beam_size=1, max_len=5)
    check(_toks(res[0]) == [2, 1], f"greedy best should be [2, 1] (EOS), got {_toks(res[0])}")
    close(res[0][1], np.log(0.6 * 0.5), what="greedy score")


def test_beam_beats_greedy(m):
    """beam_size=2 finds [3, EOS] with probability 0.4 > 0.3"""
    res = m.beam_search(_markov(TRAP), BOS, EOS, beam_size=2, max_len=5)
    check(_toks(res[0]) == [3, 1], f"best hypothesis should be [3, 1], got {_toks(res[0])}. "
          f"Rank candidates by their total log-prob, not by the last step")
    close(res[0][1], np.log(0.4), what="score of [3, 1]")


def test_finished_beams_stop(m):
    """a hypothesis that emits EOS is finished and never expanded again"""
    step = _markov(TRAP)
    m.beam_search(step, BOS, EOS, beam_size=2, max_len=5)
    bad = [p for call in step.calls for p in call if p[-1] == EOS]
    check(not bad, f"step_fn was called with a prefix ending in EOS: {bad[0] if bad else ''}")
    check(len(step.calls) <= 5, f"call step_fn once per step with all beams; it was called {len(step.calls)} times")


def test_matches_reference(m):
    """matches a reference on random 6-token models (alpha = 0)"""
    for seed, beam in [(0, 2), (1, 3), (2, 4)]:
        table = _random_table(seed)
        got = m.beam_search(_markov(table), BOS, EOS, beam_size=beam, max_len=6)
        want = _ref(_markov(table), beam, 6, 0.0)
        check([_toks(h) for h in got] == [h[0] for h in want],
              f"seed {seed}, beam {beam}: got {[_toks(h) for h in got][:3]}..., want {[h[0] for h in want][:3]}...")
        close(np.array([h[1] for h in got]), np.array([h[1] for h in want]), what=f"scores (seed {seed})")


def test_length_normalization(m):
    """alpha=1 ranks by average log-prob per token, so a longer answer can win"""
    # [1] has probability 0.3; [2, 3, 1] has 0.7 * 1.0 * 0.4 = 0.28 over 3 tokens.
    table = [[0.0, 0.3, 0.7, 0.0], [0.0, 1.0, 0.0, 0.0],
             [0.0, 0.0, 0.0, 1.0], [0.0, 0.4, 0.0, 0.0]]
    raw = m.beam_search(_markov(table), BOS, EOS, beam_size=2, max_len=4, alpha=0.0)
    check(_toks(raw[0]) == [1], f"alpha=0: best should be [1] (log 0.3), got {_toks(raw[0])}")
    norm = m.beam_search(_markov(table), BOS, EOS, beam_size=2, max_len=4, alpha=1.0)
    check(_toks(norm[0]) == [2, 3, 1], f"alpha=1: best should be [2, 3, 1], got {_toks(norm[0])}")
    close(norm[0][1], np.log(0.28) / 3, what="normalized score of [2, 3, 1] (n counts generated tokens incl. EOS)")


def test_max_len_cuts_off(m):
    """beams still running at max_len are returned unfinished"""
    table = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]  # EOS never happens
    res = m.beam_search(_markov(table), BOS, EOS, beam_size=1, max_len=3)
    check(_toks(res[0]) == [2, 2, 2], f"expected the unfinished [2, 2, 2], got {_toks(res[0])}")


def test_deterministic_ties(m):
    """exact ties go to the smaller token id, then the shorter, smaller hypothesis"""
    table = np.full((5, 5), 0.2)
    res = m.beam_search(_markov(table), BOS, EOS, beam_size=2, max_len=2)
    got = [_toks(h) for h in res]
    want = [[1], [0, 0], [0, 1]]
    check(got == want, f"with a uniform model: got {got}, want {want}")
