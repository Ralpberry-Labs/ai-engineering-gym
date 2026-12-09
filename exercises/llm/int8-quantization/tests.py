import numpy as np
from aigym.harness import check, close, same_shape, unchanged


def _q(a, axis):
    amax = np.abs(a).max(axis=axis, keepdims=True)
    s = np.where(amax > 0, amax / 127.0, 1.0)
    return np.clip(np.round(a / s), -127, 127), s


def _ref_matmul(x, w):
    qw, sw = _q(w, 0)
    qx, sx = _q(x, -1)
    return (qx @ qw) * sx * sw


def _weights(seed, d_in=32, d_out=8):
    w = np.random.default_rng(seed).normal(size=(d_in, d_out))
    w[:, 2] *= 50.0          # an outlier channel
    w[:, 5] *= 0.01          # a tiny channel
    return w


def test_hand_example(m):
    """quantizes one column with scale absmax / 127"""
    w = np.array([[1.0], [-2.54], [0.254]])
    q, s = m.quantize_per_channel(w)
    close(s, np.array([0.02]), what="scale (2.54 / 127)")
    got = [int(v) for v in np.asarray(q).ravel()]
    check(got == [50, -127, 13], f"q: got {got}, want [50, -127, 13] (round to nearest)")


def test_types_and_ranges(m):
    """q is int8 in [-127, 127]; one float scale per output column"""
    w = _weights(0)
    q, s = m.quantize_per_channel(w)
    check(q.dtype == np.int8, f"q.dtype should be int8, got {q.dtype}")
    same_shape(q, w.shape, what="q")
    same_shape(s, (8,), what="scale")
    check(q.min() >= -127 and q.max() <= 127, "q must stay in [-127, 127]")
    peaks = np.abs(q.astype(int)).max(axis=0)
    check(np.all(peaks == 127), f"every column should use the full range (|q| max 127); "
          f"column peaks are {peaks.tolist()}. Use one scale per column, not one for the whole matrix")


def test_error_bound(m):
    """every dequantized weight is within half a step of the original"""
    w = _weights(1)
    q, s = m.quantize_per_channel(w)
    err = np.abs(m.dequantize(q, s) - w)
    worst = (err / (s / 2)).max()
    check(worst <= 1 + 1e-9, f"error reaches {worst:.3f} x (scale / 2); rounding should keep it <= scale / 2")
    rel = np.abs(m.dequantize(q, s)[:, 5] - w[:, 5]).max() / np.abs(w[:, 5]).max()
    check(rel < 0.01, f"the tiny channel lost {rel:.1%} of its range; it needs its own scale")


def test_zero_column(m):
    """an all-zero column gets scale 1 and dequantizes to zeros"""
    w = np.random.default_rng(2).normal(size=(8, 4))
    w[:, 1] = 0.0
    q, s = m.quantize_per_channel(w)
    check(s[1] == 1.0, f"scale of an all-zero column should be 1.0, got {s[1]}")
    check(np.all(q[:, 1] == 0), "an all-zero column should quantize to zeros")
    close(m.dequantize(q, s)[:, 1], np.zeros(8), what="dequantized zero column")


def test_int8_matmul(m):
    """int8 matmul matches the reference and stays close to float"""
    rng = np.random.default_rng(3)
    w = _weights(3)
    x = rng.normal(size=(2, 5, 32))
    q, s = m.quantize_per_channel(w)
    got = unchanged(m.int8_matmul, x, q, s, what="x/q/scale")
    same_shape(got, (2, 5, 8))
    close(got, _ref_matmul(x, w), rtol=1e-9, atol=1e-9, what="int8_matmul (per-row activation scales)")
    err = np.linalg.norm(got - x @ w) / np.linalg.norm(x @ w)
    check(err < 0.02, f"relative error vs the float matmul is {err:.3%}; expected < 2%")


def test_no_int8_overflow(m):
    """long dot products accumulate in int32 without overflow"""
    rng = np.random.default_rng(4)
    w = np.abs(rng.normal(size=(256, 3))) + 1.0
    x = np.abs(rng.normal(size=(4, 256))) + 1.0
    q, s = m.quantize_per_channel(w)
    got = m.int8_matmul(x, q, s)
    close(got, _ref_matmul(x, w), rtol=1e-9, what="int8_matmul with d_in=256 (int8 sums wrap around past 127)")
    zero_row = m.int8_matmul(np.zeros((1, 256)), q, s)
    close(zero_row, np.zeros((1, 3)), what="int8_matmul of an all-zero row")
