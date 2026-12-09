## Why this matters

- **Gradient descent and distance-based models** (k-NN, k-means, SVMs, linear models with L2) care about feature scale. A feature in dollars will drown one in fractions until you standardize.
- **Leakage is the classic silent bug.** Fitting the scaler on the full dataset before the split lets test statistics flow into training. Scores look better offline and drop in production. Pipelines fit preprocessing inside each training fold for this reason.
- **Serving needs the same numbers.** The fitted `mean_` and `scale_` are model artifacts. They ship with the model so live requests get the exact transform the model saw in training.

## Going further

- Robust scaling uses the median and inter-quantile range, so outliers do not set the scale.
- For streaming data, Welford's algorithm updates mean and variance one batch at a time without storing the data.
- Deep nets do the same thing inside the model: batch norm and layer norm (see the `deep` track).
