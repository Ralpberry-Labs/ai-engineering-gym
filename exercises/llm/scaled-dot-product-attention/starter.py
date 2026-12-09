import numpy as np


def attention(q, k, v, mask=None, causal=False):
    """Scaled dot-product attention.

    q: (..., Tq, d)   k: (..., Tk, d)   v: (..., Tk, dv)
    mask: optional bool array broadcastable to (..., Tq, Tk); True = may attend.
    causal: query i may attend key j only if j <= i + (Tk - Tq).
    Returns (out, weights) with shapes (..., Tq, dv) and (..., Tq, Tk).
    A query that may attend nothing gets all-zero weights and a zero output.
    """
    raise NotImplementedError
