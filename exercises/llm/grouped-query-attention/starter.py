import numpy as np


def repeat_kv(x, n_rep):
    """(B, H_kv, S, d) -> (B, H_kv * n_rep, S, d); each kv head is repeated n_rep times in a row."""
    raise NotImplementedError


def grouped_query_attention(q, k, v, causal=False):
    """Attention where groups of query heads share one key/value head.

    q: (B, H_q, T, d). k, v: (B, H_kv, S, d), with H_q % H_kv == 0.
    Query head h uses kv head h // (H_q // H_kv). causal aligns to the last key
    (query i sees key j if j <= i + S - T). Returns (B, H_q, T, d).
    """
    raise NotImplementedError
