Store each embedding normalized to unit length (a new array, so the caller's buffer isn't shared). Then cosine is a dot product, and one `np.stack(vecs) @ unit_query` scores every entry at once.
---
Keep entries in a list ordered from least to most recently used. A hit moves its entry to the end. `put` appends to the end, and when you go over capacity you pop index 0.
---
Count a miss on every lookup that returns `None`, including the early return for an empty cache. Use `>=` against the threshold.
