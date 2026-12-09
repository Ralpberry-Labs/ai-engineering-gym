## Why this matters

- **Linear probes** are ridge regressions (or logistic regressions) on frozen embeddings or activations. They are the standard way to ask "does this layer encode X?" in interpretability and representation learning.
- **Never invert.** `solve` uses an LU factorization: it is faster than forming the inverse and multiplying, and more accurate when the matrix is ill-conditioned. Production solvers go further and use Cholesky (the matrix is symmetric positive definite) or QR/SVD on $A$ directly.
- **Ridge is weight decay.** The $\lambda \|w\|^2$ penalty is the same L2 regularization applied to neural networks, and the Bayesian view treats it as a Gaussian prior on the weights.
- **The unpenalized intercept** matches scikit-learn's `Ridge`, which centers the data so the intercept is not shrunk. Shrinking it is a common silent bug.

## Going further

- Solve the same problem with Cholesky (`np.linalg.cholesky` plus two triangular solves) and compare speed.
- When $d \gg n$, use the dual form $w = A^\top (A A^\top + \lambda I)^{-1} y$, which solves an $n \times n$ system instead. That is kernel ridge regression.
- Pick $\lambda$ by cross-validation. With the SVD of $A$ you can compute the solution for many $\lambda$ values at the cost of one decomposition.
