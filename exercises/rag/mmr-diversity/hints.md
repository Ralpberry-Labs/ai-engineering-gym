Normalize the query and every doc row to unit length first (keep zero vectors at zero). Then every cosine is a dot product: relevance is `X @ q`.
---
Keep an array `max_sim` holding, for every document, its highest similarity to anything picked so far. After picking row `i`, update it with `np.maximum(max_sim, X @ X[i])`. That's one matrix-vector product per step instead of recomputing the max over all pairs.
---
Set the score of already-picked rows to `-np.inf` before `np.argmax`, or the same document can win twice. Use `max`, not the sum, over the selected set: the penalty is for being close to *any one* picked result.
