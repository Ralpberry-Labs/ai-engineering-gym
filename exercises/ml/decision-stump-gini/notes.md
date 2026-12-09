## Why this matters

- **Tree ensembles still win on tabular data.** XGBoost, LightGBM and random forests power ranking, risk, pricing and forecasting systems. Their inner loop is exactly this split search.
- **Midpoint thresholds generalise better** than thresholds sitting on a training value, and they make the tree's behaviour on unseen values between two training points well defined.
- **Deterministic tie-breaking** keeps trees reproducible, which matters when you diff models between releases.

## Going further

- Speed: sort each feature once and sweep the thresholds left to right, updating class counts incrementally. That is $O(n \log n)$ per feature instead of $O(n^2)$.
- Histogram-based trees (LightGBM) bucket each feature into about 256 bins first, so the sweep is over bins, not rows.
- Grow a full tree by applying `best_split` recursively, with a max depth and a minimum leaf size to stop overfitting.
- Swap Gini for entropy (information gain), or for variance to get a regression tree.
