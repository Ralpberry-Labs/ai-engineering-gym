# PCA via SVD

Principal component analysis finds the directions along which data varies most.
It is used to compress embeddings, to visualise them, and to find the dominant
directions in a model's activations.

Center the data, $X_c = X - \bar{x}$, and take its thin SVD, $X_c = U S V^\top$.
The rows of $V^\top$ are the principal directions, already sorted by importance.
The variance along direction $i$ is

$$\lambda_i = \frac{S_i^2}{n - 1}$$

SVD on $X_c$ is preferred to an eigendecomposition of the covariance matrix
$X_c^\top X_c$, because forming that product squares the condition number and
loses precision.

## Task

Write three functions:

- `pca_fit(X, k)`: `X` has shape `(n, d)` with `n >= 2` and `1 <= k <= min(n, d)`. Return a dict with keys:
  - `"mean"`: shape `(d,)`, the column means.
  - `"components"`: shape `(k, d)`, the top `k` directions as orthonormal rows.
  - `"explained_variance"`: shape `(k,)`, $\lambda_1 \ge \dots \ge \lambda_k$, with the `n - 1` denominator.
  - `"explained_variance_ratio"`: shape `(k,)`, each $\lambda_i$ divided by the **total** variance (the sum over all `min(n, d)` directions, not just the top `k`).
- `pca_transform(X, model)`: project new rows onto the components, `(n, d) -> (n, k)`.
- `pca_inverse_transform(Z, model)`: map scores back, `(n, k) -> (n, d)`.

A direction and its negative are equally valid, so SVD libraries return either.
Make results reproducible: flip each component so that **its entry with the largest absolute value is positive**.

Do not change `X`.

## Example

```python
>>> t = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
>>> X = np.stack([1 + t, 1 + 2 * t], axis=1)      # points on a line
>>> model = pca_fit(X, 1)
>>> model["components"]
array([[0.4472136 , 0.89442719]])
>>> model["explained_variance"], model["explained_variance_ratio"]
(array([12.5]), array([1.]))
>>> pca_transform(X, model).ravel()
array([-4.47213595, -2.23606798,  0.        ,  2.23606798,  4.47213595])
```

## Constraints

- NumPy only (`np.linalg.svd` is allowed). No scikit-learn.
- Use `full_matrices=False`; a full `U` would be `(n, n)` and waste memory.
