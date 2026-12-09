# Confusion matrix, precision, recall, F1

Accuracy hides a lot. A spam filter that never flags anything is 98% accurate if 2% of mail is spam.
Precision and recall show what the model gets wrong, and they all come from the confusion matrix.

For one class treated as "positive":

- **precision** $= \frac{TP}{TP + FP}$: of the rows we flagged, how many were right.
- **recall** $= \frac{TP}{TP + FN}$: of the real positives, how many we found.
- **F1** $= \frac{2PR}{P + R}$: their harmonic mean.

If a denominator is 0, the metric is **0** (not `nan`). Dashboards and model selection code break on `nan`.

## Task

Write in `solution.py` (labels may be ints or strings; inputs may be lists or arrays):

- `confusion_matrix(y_true, y_pred, labels=None)` returns an int array `C` of shape `(K, K)`. `C[i, j]` counts rows whose **true** label is `labels[i]` and **predicted** label is `labels[j]`. If `labels` is `None`, use the sorted unique values of `y_true` and `y_pred` together.
- `accuracy(y_true, y_pred)` returns the fraction of rows where they match, as a float.
- `precision_recall_f1(y_true, y_pred, average="binary", pos_label=1)` returns a tuple of 3 floats.
  - `"binary"`: the metrics for the class `pos_label` only.
  - `"macro"`: compute precision, recall and F1 for every label (sorted union, as above) and take the plain mean of each. Macro F1 is the mean of the per-class F1 scores.

## Example

```python
>>> y_true = [1, 1, 1, 0, 0]
>>> y_pred = [1, 0, 0, 1, 0]
>>> confusion_matrix(y_true, y_pred)
array([[1, 1],
       [2, 1]])
>>> precision_recall_f1(y_true, y_pred)        # TP=1, FP=1, FN=2
(0.5, 0.333..., 0.4)
>>> precision_recall_f1([0, 0, 1], [0, 0, 0])  # class 1 never predicted
(0.0, 0.0, 0.0)
```

## Constraints

- NumPy only.
- Do not modify the inputs.
