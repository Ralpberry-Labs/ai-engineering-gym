## Why this matters

- **Embedding classifiers are k-NN.** Intent routing, few-shot classification with a labelled example bank, and "find similar tickets" all embed the query and vote among its nearest labelled neighbours.
- **The distance trick is the core of vector search.** $\lVert a\rVert^2 - 2a\cdot b + \lVert b\rVert^2$ turns all distances into one matrix multiply, which is exactly how GPU search libraries compute them.
- **Deterministic ties matter in production.** If two replicas return different labels for the same input, caches, tests and audits all break.

## Going further

- For millions of points, exact search is too slow. Approximate nearest neighbour indexes (HNSW, IVF from the k-means exercise) trade a little recall for huge speedups.
- With normalised embeddings, cosine similarity and Euclidean distance give the same ranking.
- Scale features first (see `standard-scaler`). Unscaled features let one column dominate every distance.
