## Why this matters

- **Dedup is the first step of every LLM data pipeline.** The C4, The Pile, RefinedWeb and FineWeb pipelines all run MinHash near-dedup; removing duplicates measurably improves model quality and reduces memorization.
- **In RAG, duplicates crowd the top k.** Five copies of the same boilerplate push the real answer out of the context. Deduping at index time is cheaper than MMR at query time.
- **Shingles capture word order** that a bag of words loses, and 3 to 5 word shingles are a common choice for web text.

## Going further

- **LSH banding** makes this sub-quadratic: split the signature into b bands of r rows, hash each band, and only compare documents that collide in some band. `datasketch` implements it.
- Character shingles (5 to 9 chars) work better for short or noisy text.
- SimHash (used by Google for web dedup) gives one 64-bit fingerprint per document and compares with Hamming distance.
