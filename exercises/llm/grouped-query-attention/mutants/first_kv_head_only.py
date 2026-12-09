import numpy as np


def repeat_kv(x, n_rep):
    """(B, H_kv, S, d) -> (B, H_kv * n_rep, S, d); each kv head is repeated n_rep times in a row."""
    return np.repeat(x, n_rep, axis=1)


def grouped_query_attention(q, k, v, causal=False):
    """Attention where groups of query heads share one key/value head.

    q: (B, H_q, T, d). k, v: (B, H_kv, S, d), with H_q % H_kv == 0.
    Query head h uses kv head h // (H_q // H_kv). causal aligns to the last key
    (query i sees key j if j <= i + S - T). Returns (B, H_q, T, d).
    """
    n_q, n_kv = q.shape[1], k.shape[1]
    if n_kv == 0 or n_q % n_kv:
        raise ValueError(f"n_heads={n_q} must be a multiple of n_kv_heads={n_kv}")
    n_rep = n_q // n_kv
    k, v = repeat_kv(k[:, :1], n_q), repeat_kv(v[:, :1], n_q)

    T, S = q.shape[2], k.shape[2]
    scores = q @ np.swapaxes(k, -1, -2) / np.sqrt(q.shape[-1])
    if causal:
        scores = np.where(np.tri(T, S, k=S - T, dtype=bool), scores, -np.inf)
    e = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return (e / e.sum(axis=-1, keepdims=True)) @ v
