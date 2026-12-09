Epsilon-greedy is a single `if`: draw once, compare with `<`, and only call `rng.integers` on the explore branch. `np.argmax` already breaks ties by the lowest index.
---
For UCB1, handle untried arms first with `np.flatnonzero(counts == 0)`. After that every count is positive, so `np.log(counts.sum()) / counts` is safe.
---
The incremental mean: increment the count first, then `q[a] += (r - q[a]) / n[a]`. With the old count the first update divides by zero. Start from `np.array(q, dtype=float)` so you never edit the caller's array.
