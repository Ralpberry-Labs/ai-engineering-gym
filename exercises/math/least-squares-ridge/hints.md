Build `A = np.concatenate([np.ones((n, 1)), X], axis=1)`. Then the whole problem is one linear system of size `d + 1`.
---
The penalty matrix is the identity with its top-left entry set to 0: `P = np.eye(d + 1); P[0, 0] = 0`. With `P = I`, a huge `lam` would drive the intercept to 0 instead of to the mean of `y`.
---
`np.linalg.solve(A.T @ A + lam * P, A.T @ y)` works for both 1-D and 2-D `y`: `solve` treats each column of the right-hand side as a separate system.
