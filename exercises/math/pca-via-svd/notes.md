## Why this matters

- **Embedding compression**: reducing 1536-dim embeddings to 256 dims with PCA (and whitening) often keeps retrieval quality while cutting storage and search cost several-fold.
- **Interpretability**: the top principal directions of a model's residual stream reveal dominant features; steering-vector and representation-engineering work often starts with PCA on activations.
- **Sign normalization is a real bug source**: two runs of SVD can return opposite signs, so cached projections or a saved model silently stop matching. scikit-learn applies a deterministic sign flip (`svd_flip`) for this reason.
- **Low-rank structure** is the idea behind LoRA, SVD-based weight compression and many fast attention approximations.

## Going further

- Check that the reconstruction error $\|X_c - Z V_k\|_F^2$ equals the sum of the discarded $S_i^2$ (the Eckart-Young theorem).
- Whitening: divide the scores by $\sqrt{\lambda_i}$ so every component has unit variance.
- For huge matrices, randomized SVD finds the top `k` directions in a fraction of the time.
