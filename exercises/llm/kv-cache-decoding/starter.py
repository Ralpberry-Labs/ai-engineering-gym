import numpy as np


class KVCache:
    """Preallocated key/value cache for one attention layer.

    Buffers have shape (batch, n_heads, max_len, head_dim). `length` counts
    the positions filled so far.
    """

    def __init__(self, batch, n_heads, head_dim, max_len):
        raise NotImplementedError

    def append(self, k, v):
        """Store t new positions; k and v are (batch, n_heads, t, head_dim)."""
        raise NotImplementedError

    def get(self):
        """(keys, values) for the filled positions only: (batch, n_heads, length, head_dim)."""
        raise NotImplementedError


def decode_step(cache, q, k, v):
    """Append the new k, v to the cache, then attend the new queries to everything cached.

    q, k, v: (batch, n_heads, t, head_dim) for the t newest tokens (t = 1 when
    generating, t > 1 for a prefill chunk). New token i may see every cached
    position plus new tokens 0..i. Returns (batch, n_heads, t, head_dim).
    """
    raise NotImplementedError
