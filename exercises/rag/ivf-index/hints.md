Store every added vector in one growing `(n, D)` array, so id `i` is simply row `i`, plus one Python list of ids per centroid. The next id is the number of vectors stored so far.
---
Squared L2 distances for a whole batch: `diff = x[:, None, :] - centroids[None, :, :]`, then sum `diff**2` over the last axis to get `(N, C)`. `argmin` along axis 1 assigns vectors; a stable `argsort(...)[:, :nprobe]` picks the lists to probe. Don't rank centroids by inner product: that favours long centroids, not close ones.
---
Per query: gather the candidate ids from the probed lists, score them with `data[cand] @ q`, and sort with `np.lexsort((cand, -scores))` (score descending, then id ascending). Write the first `min(k, len(cand))` results into an output pre-filled with `-1` and `-inf`.
