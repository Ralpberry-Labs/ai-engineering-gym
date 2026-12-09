## Why this matters

- **Vector search and retrieval** (FAISS, ScaNN, pgvector) compute exactly this `||a||^2 + ||b||^2 - 2ab` expansion on GPUs, because the `a @ b.T` part runs at full matmul speed.
- **k-means, k-NN, RBF kernels and contrastive losses** all start from a pairwise distance matrix. `torch.cdist` uses the same trick for large inputs.
- **The clamp is real.** Without it, a sample compared with itself can yield `nan`, which then poisons a loss or a sort. Libraries clamp at 0 (and some recompute the diagonal exactly).
- **Norms are everywhere else too:** L2 for weight decay and gradient clipping, L1 for sparsity (lasso), L-infinity for adversarial robustness budgets.

## Going further

- The expansion loses precision when points are far from the origin and close to each other. Centering the data first helps. Measure how big the error gets with an offset of `1e4`.
- For memory, compute the matrix in blocks of rows so an `(n, m)` float64 grid never has to fit at once.
- Write the squared distance only (`d2`): many algorithms (k-means assignment, nearest neighbour) never need the square root.
