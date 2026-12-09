## Why this matters

- **Vector search runs on k-means.** IVF indexes (FAISS, ScaNN, pgvector's ivfflat) cluster millions of embeddings with k-means and only search the few nearest clusters per query. Product quantization trains a k-means codebook per sub-vector.
- **Data curation for LLMs** clusters embeddings to deduplicate, balance topics and sample diverse training data.
- **Initialization matters.** Plain random init can drop several centers in one dense region and leave others empty. k-means++ gives a provable $O(\log k)$ approximation and is the default everywhere.
- **Empty clusters are real.** They happen with bad init, outliers, or large `k`. Code that returns `nan` there poisons the index.

## Going further

- Mini-batch k-means updates centers from small random batches, which scales to billions of points.
- Run several seeds and keep the lowest inertia (`n_init` in most libraries).
- Spherical k-means normalises vectors and uses cosine similarity, which suits text embeddings.
