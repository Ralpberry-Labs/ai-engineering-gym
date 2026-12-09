All pairwise squared distances in one shot: `(X**2).sum(1)[:, None] - 2 * X @ C.T + (C**2).sum(1)[None, :]` gives an `(n, k)` matrix. `argmin(axis=1)` returns the first minimum, which handles ties.
---
k-means++: keep an array `d2` of each point's squared distance to its nearest chosen center. After choosing a new center, `d2 = np.minimum(d2, dist_to_new_center)`. Sample with `rng.choice(n, p=d2 / d2.sum())`.
---
In `update`, start from a copy of the old centers and only overwrite clusters that have members. In `kmeans`, measure `np.linalg.norm(new - old, axis=1).max()` to decide when to stop, and call `assign` one last time before returning.
