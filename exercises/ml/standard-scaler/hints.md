Everything is column-wise: reduce with `axis=0` so `mean_` and `scale_` have one entry per feature, then rely on broadcasting in `transform`.
---
`np.std` uses `ddof=0` by default, which is the population std you want. Guard constant columns with `np.where(std > 0, std, 1.0)`.
---
Leakage check: `transform` must only read `self.mean_` and `self.scale_`. It never calls `.mean()` or `.std()` on its argument.
