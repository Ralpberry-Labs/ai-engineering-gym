`np.unique(y, return_counts=True)` gives the class counts; divide by `len(y)` for the proportions. Handle the empty case before dividing.
---
For each feature, `v = np.unique(X[:, f])` is already sorted and distinct. The candidate thresholds are `(v[:-1] + v[1:]) / 2`.
---
Weight each child by its row count: `(n_L * gini(y_L) + n_R * gini(y_R)) / n`. Keep the best split and only replace it when a new gain is larger by more than `1e-12`. Start from `(None, None, 0.0)` so "no useful split" falls out for free.
