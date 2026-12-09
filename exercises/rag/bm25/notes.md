## Why this matters

- **Hybrid search beats either half alone.** Embeddings understand paraphrase; BM25 nails exact tokens like `ERR_SSL_PROTOCOL_ERROR` or `SKU-4471`. Production RAG systems run both and fuse the lists, which is exactly what the next two exercises build.
- **k1 saturates term frequency.** The 10th mention of "cat" adds far less than the 1st, so keyword stuffing doesn't win.
- **b normalizes length.** Long documents mention everything a little; b stops them from winning every query.
- The original Robertson idf `ln((N - df + 0.5)/(df + 0.5))` goes negative for terms in more than half the documents. Lucene added the `1 +` inside the log to keep scores monotone.

## Going further

- Real engines store an inverted index (term -> list of (doc, tf)) and only touch documents that contain a query term. Your per-term vector loop is the dense version of that.
- BM25F weights fields (title vs body). SPLADE learns sparse term weights with a transformer but is served through the same inverted index.
