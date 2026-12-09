import numpy as np


class KVCache:
    """Preallocated key/value cache for one attention layer.

    Buffers have shape (batch, n_heads, max_len, head_dim). `length` counts
    the positions filled so far.
    """

    def __init__(self, batch, n_heads, head_dim, max_len):
        self.k = np.zeros((batch, n_heads, max_len, head_dim))
        self.v = np.zeros((batch, n_heads, max_len, head_dim))
        self.max_len = max_len
        self.length = 0

    def append(self, k, v):
        """Store t new positions; k and v are (batch, n_heads, t, head_dim)."""
        t = k.shape[2]
        if self.length + t >= self.max_len:
            raise ValueError(f"cache full: {self.length} + {t} > max_len {self.max_len}")
        self.k[:, :, self.length:self.length + t] = k   # slice assignment copies
        self.v[:, :, self.length:self.length + t] = v
        self.length += t

    def get(self):
        """(keys, values) for the filled positions only: (batch, n_heads, length, head_dim)."""
        return self.k[:, :, :self.length], self.v[:, :, :self.length]


def decode_step(cache, q, k, v):
    """Append the new k, v to the cache, then attend the new queries to everything cached.

    q, k, v: (batch, n_heads, t, head_dim) for the t newest tokens (t = 1 when
    generating, t > 1 for a prefill chunk). New token i may see every cached
    position plus new tokens 0..i. Returns (batch, n_heads, t, head_dim).
    """
    cache.append(k, v)
    keys, values = cache.get()
    t, total = q.shape[2], keys.shape[2]
    scores = q @ np.swapaxes(keys, -1, -2) / np.sqrt(q.shape[-1])
    allowed = np.tri(t, total, k=total - t, dtype=bool)  # causal, aligned to the end
    scores = np.where(allowed, scores, -np.inf)
    e = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return (e / e.sum(axis=-1, keepdims=True)) @ values
