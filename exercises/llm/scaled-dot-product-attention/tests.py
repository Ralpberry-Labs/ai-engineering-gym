import numpy as np
from aigym.harness import check, close, same_shape, unchanged


def _ref(q, k, v, allowed=None):
    s = q @ np.swapaxes(k, -1, -2) / np.sqrt(q.shape[-1])
    if allowed is not None:
        s = np.where(allowed, s, -1e300)
    s = s - s.max(-1, keepdims=True)
    w = np.exp(s)
    w = w / w.sum(-1, keepdims=True)
    return w @ v, w


def _qkv(seed, B=2, H=3, Tq=4, Tk=4, d=8, dv=5):
    r = np.random.default_rng(seed)
    return (r.normal(size=(B, H, Tq, d)), r.normal(size=(B, H, Tk, d)), r.normal(size=(B, H, Tk, dv)))


def test_hand_example(m):
    """one query, two keys: weights from the scaled scores"""
    q = np.array([[2.0, 0.0]])
    k = np.array([[1.0, 0.0], [0.0, 1.0]])
    v = np.array([[10.0], [20.0]])
    out, w = m.attention(q, k, v)
    a = np.exp(2 / np.sqrt(2))  # scores are [2, 0] / sqrt(2)
    close(w, np.array([[a, 1.0]]) / (a + 1), what="weights")
    close(out, np.array([[(10 * a + 20) / (a + 1)]]), what="output")


def test_matches_reference(m):
    """batched heads (2, 3, 4, 8) match a reference; rows sum to 1"""
    q, k, v = _qkv(0, d=64)
    out, w = m.attention(q, k, v)
    same_shape(out, (2, 3, 4, 5), what="out")
    same_shape(w, (2, 3, 4, 4), what="weights")
    want_out, want_w = _ref(q, k, v)
    close(w, want_w, what="weights (did you divide scores by sqrt(d)?)")
    close(out, want_out, what="out")
    close(w.sum(-1), np.ones((2, 3, 4)), what="weight row sums")


def test_padding_mask(m):
    """a (B, 1, 1, Tk) padding mask blocks keys exactly"""
    q, k, v = _qkv(1, Tq=3, Tk=6)
    keep = np.array([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=bool)[:, None, None, :]
    out, w = m.attention(q, k, v, mask=keep)
    check(np.all(w[0, :, :, 4:] == 0), "masked keys must get weight exactly 0 (mask before softmax)")
    close(w.sum(-1), np.ones((2, 3, 3)), what="weight row sums with a mask")
    want_out, _ = _ref(q[:1], k[:1, :, :4], v[:1, :, :4])
    close(out[:1], want_out, what="output of the padded sequence (same as dropping the pad keys)")


def test_causal_square(m):
    """causal=True with Tq == Tk: no query sees the future"""
    q, k, v = _qkv(2, Tq=5, Tk=5)
    out, w = m.attention(q, k, v, causal=True)
    future = np.triu(np.ones((5, 5), dtype=bool), 1)
    check(np.all(w[..., future] == 0), "weights above the diagonal must be exactly 0")
    want_out, want_w = _ref(q, k, v, ~future)
    close(w, want_w, what="causal weights")
    close(out, want_out, what="causal output")


def test_causal_with_cached_keys(m):
    """causal with Tq < Tk aligns queries to the last keys"""
    q, k, v = _qkv(3, Tq=2, Tk=5)
    out, w = m.attention(q, k, v, causal=True)
    allowed = np.array([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=bool)
    want_out, want_w = _ref(q, k, v, allowed)
    close(w, want_w, what="weights: query i sees keys j <= i + (Tk - Tq)")
    close(out, want_out, what="output")


def test_fully_masked_row(m):
    """a query that may attend nothing gives zeros, not nan"""
    q, k, v = _qkv(4, B=1, H=1, Tq=3, Tk=4)
    mask = np.ones((3, 4), dtype=bool)
    mask[1] = False
    out, w = m.attention(q, k, v, mask=mask)
    check(np.all(np.isfinite(out)) and np.all(np.isfinite(w)),
          "fully masked row produced nan/inf; guard the max and the sum")
    close(w[..., 1, :], np.zeros((1, 1, 4)), what="weights of the fully masked row")
    close(out[..., 1, :], np.zeros((1, 1, 5)), what="output of the fully masked row")
    want_out, _ = _ref(q, k, v, mask)
    close(out[..., [0, 2], :], want_out[..., [0, 2], :], what="other rows")


def test_huge_scores_and_inputs(m):
    """stays finite for huge scores and does not modify inputs"""
    q, k, v = _qkv(5)
    q = q * 1000
    out, w = unchanged(lambda a, b, c: m.attention(a, b, c, causal=True), q, k, v, what="q/k/v")
    want_out, want_w = _ref(q, k, v, np.tril(np.ones((4, 4), dtype=bool)))
    close(w, want_w, what="weights with scores near 1e4")
    close(out, want_out, what="output with scores near 1e4")
