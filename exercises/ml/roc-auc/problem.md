# ROC curve and AUC with ties

A classifier outputs a score per row. Any threshold $t$ turns scores into labels: positive if `score >= t`.
Each threshold gives one point on the ROC curve:

- **TPR** (true positive rate, recall) $= TP / P$
- **FPR** (false positive rate) $= FP / N$

where $P$ and $N$ are the numbers of positive and negative rows. The area under this curve (**AUC**) is the
probability that a random positive gets a higher score than a random negative. **Ties count half.**
AUC does not depend on a threshold, so it is the standard metric for rankers and scorers.

Ties are where implementations go wrong. Rows with the same score cross the threshold **together**, so
they make one diagonal step on the curve, not a staircase.

## Task

Write in `solution.py` (`y_true` is a 1-D array of 0/1, `scores` a float array of the same length):

- `roc_curve(y_true, scores)` returns `(fpr, tpr, thresholds)`, three float arrays of the same length.
  `thresholds` is `+inf` followed by the **distinct** scores in decreasing order. Point `i` is the
  (FPR, TPR) you get when you predict positive for `score >= thresholds[i]`. So the curve starts at
  `(0, 0)` and ends at `(1, 1)`.
- `auc_trapezoid(x, y)` returns the area under the piecewise-linear curve through the points, using the
  trapezoid rule. `x` is non-decreasing.
- `roc_auc(y_true, scores)` returns the AUC of `roc_curve` as a float.
- `roc_auc_rank(y_true, scores)` computes the same number from ranks. Rank all scores from 1 (lowest)
  to $n$; tied scores all get the **average** of the ranks they span. Then
  $$\text{AUC} = \frac{R_+ - P(P+1)/2}{P \cdot N}$$
  where $R_+$ is the sum of the ranks of the positive rows.

`roc_curve`, `roc_auc` and `roc_auc_rank` raise `ValueError` if `y_true` has only one class.

## Example

```python
>>> y = np.array([0, 0, 1, 1]); s = np.array([0.1, 0.4, 0.35, 0.8])
>>> fpr, tpr, thr = roc_curve(y, s)
>>> fpr, tpr
(array([0. , 0. , 0.5, 0.5, 1. ]), array([0. , 0.5, 0.5, 1. , 1. ]))
>>> thr
array([inf, 0.8 , 0.4 , 0.35, 0.1 ])
>>> roc_auc(y, s), roc_auc_rank(y, s)
(0.75, 0.75)
>>> roc_auc(np.array([1, 0, 1, 0]), np.array([0.5, 0.5, 0.9, 0.1]))   # one tied pair counts half
0.875
```

## Constraints

- NumPy only, no `sklearn.metrics`. Vectorize: sort once, then use cumulative sums.
- Do not modify the inputs.
