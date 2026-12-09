## Why this matters

- **Approximate search is how vector databases scale.** FAISS `IndexIVFFlat`/`IndexIVFPQ`, Milvus, pgvector's `ivfflat` and many managed services are built on exactly this structure.
- **nprobe is the speed/recall knob.** Scanning 8 of 1,024 lists touches under 1 percent of the data. Teams tune nprobe by measuring recall@k against brute force, which is what your last checks did.
- **Padding with -1** is the FAISS convention, so downstream code can always assume a fixed `(Q, k)` shape.

## Going further

- Train the centroids with k-means on a sample of the data; aim for roughly sqrt(N) lists.
- Product quantization (PQ) compresses the vectors inside each list to a few bytes, so a billion vectors fit in RAM.
- HNSW (graph-based) is the other main family. It has higher recall at the same speed but more memory and slower inserts.
