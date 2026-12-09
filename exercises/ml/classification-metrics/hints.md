Map each label to a row/column number with a dict, then loop over `zip(y_true, y_pred)` and do `C[index[t], index[p]] += 1`. True label picks the row.
---
For one class, `tp = sum((y_pred == c) & (y_true == c))`, `fp = sum((y_pred == c) & (y_true != c))`, `fn = sum((y_pred != c) & (y_true == c))`. Write a tiny `safe_div(a, b)` that returns 0 when `b == 0` and use it for all three metrics.
---
Macro averaging: compute `(p, r, f1)` for every label in the sorted union, then average each column. Do not recompute F1 from the averaged P and R.
