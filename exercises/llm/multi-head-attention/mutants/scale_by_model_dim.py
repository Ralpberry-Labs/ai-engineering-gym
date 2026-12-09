import numpy as np


def split_heads(x, n_heads):
    """(B, T, D) -> (B, n_heads, T, D // n_heads). Head h owns features h*dh:(h+1)*dh."""
    B, T, D = x.shape
    if D % n_heads:
        raise ValueError(f"d_model={D} is not divisible by n_heads={n_heads}")
    return x.reshape(B, T, n_heads, D // n_heads).transpose(0, 2, 1, 3)


def merge_heads(x):
    """(B, H, T, dh) -> (B, T, H * dh), the inverse of split_heads."""
    B, H, T, dh = x.shape
    return x.transpose(0, 2, 1, 3).reshape(B, T, H * dh)


def _attention(q, k, v, mask=None, causal=False):
    d = q.shape[-1]
    Tq, Tk = q.shape[-2], k.shape[-2]
    scores = q @ np.swapaxes(k, -1, -2) / np.sqrt(d)
    allowed = np.ones(scores.shape, dtype=bool)
    if mask is not None:
        allowed = allowed & mask
    if causal:
        allowed = allowed & np.tri(Tq, Tk, k=Tk - Tq, dtype=bool)
    scores = np.where(allowed, scores, -np.inf)
    mx = np.max(scores, axis=-1, keepdims=True)
    e = np.exp(scores - np.where(np.isfinite(mx), mx, 0.0))
    s = e.sum(axis=-1, keepdims=True)
    return (e / np.where(s == 0, 1.0, s)) @ v


def multi_head_attention(x, w_q, w_k, w_v, w_o, n_heads, mask=None, causal=False):
    """Self-attention with n_heads heads.

    x: (B, T, D). w_q, w_k, w_v, w_o: (D, D). mask: bool, broadcastable to
    (B, n_heads, T, T), True = may attend. Returns (B, T, D).
    """
    q = split_heads(x @ w_q, n_heads)
    k = split_heads(x @ w_k, n_heads)
    v = split_heads(x @ w_v, n_heads)
    heads = _attention(q * np.sqrt(q.shape[-1] / x.shape[-1]), k, v, mask=mask, causal=causal)
    return merge_heads(heads) @ w_o
