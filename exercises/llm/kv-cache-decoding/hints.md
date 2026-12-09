Slice assignment both writes into the buffer and copies: `self.k[:, :, L:L + t] = k`. Check capacity before writing anything.
---
`get()` must slice to `[:, :, :self.length]`. The rest of the buffer is zeros, and a zero key still gets a weight of `exp(0 - max)` if you let queries see it.
---
With `t` new queries and `total` cached keys, new query `i` sits at absolute position `total - t + i`. The mask is `np.tri(t, total, k=total - t, dtype=bool)`. For `t = 1` it allows every key.
