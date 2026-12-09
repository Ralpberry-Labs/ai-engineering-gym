`np.swapaxes(k, -1, -2)` transposes the last two axes for any number of leading dims, so `q @ np.swapaxes(k, -1, -2)` gives `(..., Tq, Tk)` scores.
---
Combine everything into one boolean `allowed` array. For causal, `np.tri(Tq, Tk, k=Tk - Tq, dtype=bool)` is exactly the lower triangle shifted to line up with the last keys. Then `np.where(allowed, scores, -np.inf)` before the softmax.
---
A fully masked row has max `-inf`, and `-inf - (-inf)` is `nan`. Replace a non-finite row max with 0 before subtracting, and divide by the row sum only where it is not 0.
