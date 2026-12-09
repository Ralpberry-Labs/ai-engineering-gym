# Gini impurity and the best split

A decision tree is built from one repeated step: look at every feature and every threshold, and pick the
split that makes the two halves as "pure" as possible. Random forests and gradient-boosted trees run this
step millions of times.

**Gini impurity** of a set of labels with class proportions $p_c$:
$$G = 1 - \sum_c p_c^2$$
It is 0 for a pure set and grows as the classes mix. A split sends rows with `x[:, f] <= t` left and the
rest right. Its **gain** is the drop in impurity, with each child weighted by its size:
$$\text{gain} = G(y) - \Big(\tfrac{n_L}{n} G(y_L) + \tfrac{n_R}{n} G(y_R)\Big)$$

## Task

Write in `solution.py` (`X` is `(n, d)` floats, `y` is `(n,)` integer labels, any values):

- `gini(y)` returns the Gini impurity as a float. An empty `y` has impurity `0.0`.
- `best_split(X, y)` returns `(feature, threshold, gain)` for the split with the highest gain.
  - Candidate thresholds for feature `f` are the **midpoints** between consecutive distinct sorted values
    of `X[:, f]`. A feature with one distinct value has no candidates.
  - Ties in gain go to the **lowest feature index**, then the **lowest threshold**. Treat gains within
    `1e-12` of each other as equal.
  - If no candidate has gain above `1e-12` (for example `y` is pure, or every feature is constant), return
    `(None, None, 0.0)`.
  - `feature` is an `int`, `threshold` and `gain` are floats.

Do not modify the inputs.

## Example

```python
>>> gini(np.array([0, 0, 1, 1])), gini(np.array([3, 3, 3]))
(0.5, 0.0)
>>> X = np.array([[1.0, 7.0], [2.0, 7.0], [3.0, 7.0], [10.0, 7.0]])
>>> best_split(X, np.array([0, 0, 1, 1]))
(0, 2.5, 0.5)
>>> best_split(X, np.array([1, 1, 1, 1]))
(None, None, 0.0)
```

## Constraints

- NumPy only.
- `n = 300, d = 6` must finish in well under a second.
