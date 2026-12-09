import numpy as np


def flash_attention(q, k, v, block_size, causal=False, mask=None):
    """Attention computed one key block at a time with an online softmax.

    q: (..., T, d)   k: (..., S, d)   v: (..., S, dv)
    mask: optional bool, broadcastable to (..., T, S); True = may attend.
    causal: query i sees key j if j <= i + S - T.
    Returns (out, lse): out (..., T, dv) and lse (..., T), the log-sum-exp of
    each query's scaled, masked scores. A query that may attend nothing gets
    out = 0 and lse = -inf.
    """
    raise NotImplementedError
