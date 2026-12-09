Center first: `mean = X.mean(axis=0)` and `Xc = X - mean`. Use a new array, not `X -= mean`, which would change the caller's data. Then `U, S, Vt = np.linalg.svd(Xc, full_matrices=False)`.
---
The variances are `S**2 / (n - 1)`. Keep the full vector for the ratio's denominator and slice `[:k]` for the outputs. The components are `Vt[:k]`.
---
For signs: `big = np.argmax(np.abs(comps), axis=1)`, then `signs = np.sign(comps[np.arange(k), big])` and `comps * signs[:, None]`. Transform is `(X - mean) @ comps.T`; inverse is `Z @ comps + mean`.
