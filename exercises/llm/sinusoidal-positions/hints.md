Build one row of frequencies and one column of positions, then multiply them with broadcasting: `angles = pos[:, None] * freqs[None, :]`.
---
There are `(d_model + 1) // 2` frequencies: one per sin column. The cos columns use the first `d_model // 2` of them.
---
Slice assignment interleaves for you: `pe[:, 0::2] = np.sin(angles)` and `pe[:, 1::2] = np.cos(angles[:, :d_model // 2])`.
