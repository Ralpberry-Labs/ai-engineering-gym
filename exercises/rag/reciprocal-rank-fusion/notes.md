## Why this matters

- **RRF is the default fusion in production hybrid search.** Elasticsearch, OpenSearch, Weaviate, Qdrant and Azure AI Search all ship it, because it needs no score calibration and no training data.
- **Scores from different retrievers are not comparable.** BM25 is unbounded, cosine is in [-1, 1], a cross-encoder outputs logits. Rank-based fusion sidesteps all of it.
- **Documents found by several retrievers rise to the top**, which is usually what you want: agreement between keyword and semantic search is a strong relevance signal.

## Going further

- Weighted RRF multiplies each list's contribution by a weight to trust one retriever more.
- Convex combination (normalize each score list to [0, 1], then mix) can beat RRF when you have labelled data to tune the weight. The retrieval-metrics exercise gives you the tools to measure it.
- After fusion, a cross-encoder re-ranker usually rescores only the top 50 to 100 fused results.
