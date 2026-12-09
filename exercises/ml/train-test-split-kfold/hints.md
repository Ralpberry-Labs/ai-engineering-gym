For the split, `perm = np.random.default_rng(seed).permutation(n)` gives a shuffled copy of `0..n-1`. Slice it: the first `ceil(test_size * n)` entries are test.
---
For stratification, loop over `np.unique(y)` and collect `rng.permutation(np.flatnonzero(y == c))` for each class. Concatenate those lists into one order.
---
Deal the concatenated order round-robin: `fold[order] = np.arange(n) % k`. Then fold `i` is `np.flatnonzero(fold == i)` and its train set is `np.flatnonzero(fold != i)`. Both come out sorted. Use `yield` to make it a generator.
