Build a one-hot matrix `Y` of shape `(n, C)` from `np.unique(y, return_inverse=True)`. Then `Y.T @ X` gives the `(C, V)` word counts per class in one step, and `Y.sum(0) / n` gives the priors.
---
Smoothing: add `alpha` to every count, then divide each row by its own sum. Since the row sum is `N_c + alpha * V`, this is exactly the Laplace formula. Take logs right away.
---
`joint_log_likelihood` is `X @ feature_log_prob_.T + class_log_prior_`. For `predict_log_proba`, subtract the row max before `exp`, exactly like log-softmax.
