import numpy as np
from aigym.harness import check, close, raises, same_shape


def _logp(x):
    z = x - x.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def _ref_ppl(logits, ids, ign=-100):
    lp = _logp(logits[:, :-1])
    tot, n = 0.0, 0
    for b in range(ids.shape[0]):
        for t in range(ids.shape[1] - 1):
            y = ids[b, t + 1]
            if y != ign:
                tot -= lp[b, t, y]
                n += 1
    return np.exp(tot / n)


def test_nll_hand(m):
    """uniform logits give NLL log(V); a confident right answer gives about 0"""
    logits = np.array([[[0.0, 0.0, 0.0, 0.0], [10.0, -10.0, -10.0, -10.0]]])
    got = m.token_nll(logits, np.array([[2, 0]]))
    same_shape(got, (1, 2), what="token_nll output")
    close(got, np.array([[np.log(4), -_logp(logits)[0, 1, 0]]]), what="token_nll")


def test_nll_huge_logits(m):
    """stable for logits in the thousands"""
    logits = np.array([[[1000.0, 0.0, -1000.0], [-500.0, 500.0, 0.0]]])
    got = m.token_nll(logits, np.array([[2, 0]]))
    close(got, np.array([[2000.0, 1000.0]]), what="token_nll with huge logits (use log-softmax, not log(softmax))")


def test_nll_ignore_index(m):
    """ignored targets give 0 and are never used as an index"""
    logits = np.random.default_rng(0).normal(size=(2, 3, 5))
    t = np.array([[1, -100, 4], [-100, -100, 0]])
    got = m.token_nll(logits, t)
    lp = _logp(logits)
    want = np.array([[-lp[0, 0, 1], 0, -lp[0, 2, 4]], [0, 0, -lp[1, 2, 0]]])
    close(got, want, what="token_nll with ignore_index=-100")


def test_uniform_model(m):
    """a model that is always uniform over V tokens has perplexity V"""
    ids = np.array([[3, 1, 4, 1, 5, 9, 2, 6]])
    close(m.perplexity(np.zeros((1, 8, 10)), ids), 10.0, what="perplexity of a uniform model")


def test_shift_by_one(m):
    """logits at position t are scored against token t + 1"""
    ids = np.array([[0, 1, 2, 3]])
    logits = np.full((1, 4, 4), -20.0)
    for t in range(3):
        logits[0, t, ids[0, t + 1]] = 20.0     # always predicts the next token
    got = m.perplexity(logits, ids)
    check(abs(got - 1.0) < 1e-6, f"a model that always predicts the next token should have "
          f"perplexity ~1, got {got:.4g}. Score logits[:, :-1] against input_ids[:, 1:]")


def test_padding_is_ignored(m):
    """right-padding with ignore_index does not change the result"""
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(1, 9, 7))
    ids = rng.integers(0, 7, size=(1, 9))
    want = _ref_ppl(logits[:, :6], ids[:, :6])
    padded = ids.copy()
    padded[:, 6:] = -100
    close(m.perplexity(logits, padded), want, what="perplexity of a padded sequence")


def test_batch_is_token_weighted(m):
    """a batch averages over tokens, not over sequences"""
    rng = np.random.default_rng(2)
    logits = rng.normal(size=(3, 10, 6)) * 2
    ids = rng.integers(0, 6, size=(3, 10))
    ids[0, 4:] = -100
    ids[2, 8:] = -100
    close(m.perplexity(logits, ids), _ref_ppl(logits, ids), what="batch perplexity")
    raises(ValueError, m.perplexity, logits[:, :3], np.full((3, 3), -100),
           msg="perplexity with no counted tokens should raise ValueError")
