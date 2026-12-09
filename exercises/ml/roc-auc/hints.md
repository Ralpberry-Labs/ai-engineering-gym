Sort rows by score, highest first (`np.argsort(-s, kind="stable")`). Then `np.cumsum(y_sorted == 1)` is the TP count after each row and `np.cumsum(y_sorted == 0)` is the FP count.
---
Ties: only keep the cumulative counts at the **last** row of each run of equal scores, e.g. with the mask `np.r_[s_sorted[1:] != s_sorted[:-1], True]`. Prepend 0 to both rates and `inf` to the thresholds.
---
Average ranks: sort ascending, find where each run of equal values starts, and give every member of a run `start + (length + 1) / 2` (1-based). `np.repeat` spreads the average over the run; scatter back with `ranks[order] = ...`.
