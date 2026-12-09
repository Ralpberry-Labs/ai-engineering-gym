import numpy as np


def attention(q, k, v, mask=None, causal=False):
    """Scaled dot-product attention.

    q: (..., Tq, d)   k: (..., Tk, d)   v: (..., Tk, dv)
    mask: optional bool array broadcastable to (..., Tq, Tk); True = may attend.
    causal: query i may attend key j only if j <= i + (Tk - Tq).
    Returns (out, weights) with shapes (..., Tq, dv) and (..., Tq, Tk).
    A query that may attend nothing gets all-zero weights and a zero output.
    """
    d = q.shape[-1]
    Tq, Tk = q.shape[-2], k.shape[-2]
    scores = q @ np.swapaxes(k, -1, -2) / np.sqrt(d)

    allowed = np.ones(scores.shape, dtype=bool)
    if mask is not None:
        allowed = allowed & mask
    if causal:
        allowed = allowed & np.tri(Tq, Tk, k=Tk - Tq, dtype=bool)

    # Masking happens before softmax: a blocked score becomes -inf, so exp gives 0.
    scores = np.where(allowed, scores, -np.inf)
    row_max = np.max(scores, axis=-1, keepdims=True)
    row_max = np.where(np.isfinite(row_max), row_max, 0.0)  # fully masked rows
    e = np.exp(scores - row_max)
    total = np.sum(e, axis=-1, keepdims=True)
    weights = e / np.where(total == 0, 1.0, total)
    return weights @ v, weights
