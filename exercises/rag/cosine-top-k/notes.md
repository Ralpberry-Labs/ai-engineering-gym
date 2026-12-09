## Why this matters

- **This is the ground truth for every vector database.** FAISS `IndexFlatIP`, pgvector without an index, and the recall numbers of HNSW and IVF are all measured against exactly this brute-force search.
- **Normalize once at write time.** Production systems store unit-length embeddings so cosine becomes a plain dot product, then one matrix-vector multiply scores a million chunks in milliseconds.
- **Deterministic tie-breaking matters** for caching, evaluation and tests. Duplicate chunks (same text, same embedding) are common in real corpora.

## Going further

- `np.argpartition(-scores, k)` finds the top k in O(N) before sorting only those k. That's the trick for large N.
- Batch the queries: `Q @ X.T` scores many queries at once. The IVF exercise at the end of this track builds an approximate index on top of this.
