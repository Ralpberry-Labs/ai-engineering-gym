## Why this matters

- **Every reported metric depends on the split.** A bug that puts validation rows in train makes a model look great offline and fail in production.
- **Stratification matters for rare classes.** With 2% positives and plain k-fold, some folds can have almost none, and recall on that fold is noise. Fraud, abuse and medical datasets are always stratified.
- **Seeds make experiments reproducible.** If two runs differ, you want it to be because of your change, not because the split moved.

## Going further

- **Group k-fold**: if one user, document or patient has many rows, all of them must land in the same fold, or the model memorises the group. This is the most common leakage in practice.
- **Time-series splits**: for forecasting, always validate on data that comes after the training data.
- Fit all preprocessing (like the scaler from the first exercise) inside each fold, on that fold's train rows only.
