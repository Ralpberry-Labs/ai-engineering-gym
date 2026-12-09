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
    T, S, d = q.shape[-2], k.shape[-2], q.shape[-1]
    lead = np.broadcast_shapes(q.shape[:-2], k.shape[:-2])
    m = np.full(lead + (T, 1), -np.inf)          # running max
    l = np.zeros(lead + (T, 1))                  # running sum of exp(score - m)
    acc = np.zeros(lead + (T, v.shape[-1]))      # running sum of exp(score - m) * v
    q_pos = np.arange(T)[:, None] + (S - T)

    for start in range(0, S - S % block_size, block_size):
        stop = min(start + block_size, S)
        s = q @ np.swapaxes(k[..., start:stop, :], -1, -2) / np.sqrt(d)
        allowed = np.ones(s.shape, dtype=bool)
        if mask is not None:
            allowed = allowed & np.broadcast_to(mask, lead + (T, S))[..., start:stop]
        if causal:
            allowed = allowed & (np.arange(start, stop)[None, :] <= q_pos)
        s = np.where(allowed, s, -np.inf)

        m_new = np.maximum(m, s.max(axis=-1, keepdims=True))
        safe = np.where(np.isfinite(m_new), m_new, 0.0)   # rows with nothing seen yet
        p = np.exp(s - safe)
        alpha = np.exp(m - safe)                           # rescales the old totals
        l = alpha * l + p.sum(axis=-1, keepdims=True)
        acc = alpha * acc + p @ v[..., start:stop, :]
        m = m_new

    seen = l > 0
    out = acc / np.where(seen, l, 1.0)
    lse = np.where(seen, m + np.log(np.where(seen, l, 1.0)), -np.inf)
    return out, lse[..., 0]
