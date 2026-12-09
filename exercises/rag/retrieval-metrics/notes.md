## Why this matters

- **You can't improve what you don't measure.** Every chunking, embedding or fusion change in a RAG system should move recall@k on a fixed eval set before it ships.
- **Recall@k is the RAG metric that matters most**: if the answer isn't in the top k chunks, the LLM can't use it. Precision@k matters when context is expensive.
- **nDCG rewards putting the best docs first**, which matters because LLMs pay more attention to the start and end of the context.
- BEIR, MTEB and TREC report exactly these numbers. `pytrec_eval` and `ranx` are the standard implementations.

## Going further

- Building qrels is the hard part. Common shortcuts: have an LLM write questions for random chunks (the source chunk is the relevant doc), or have an LLM judge grade the top results.
- Report confidence intervals: bootstrap over queries. A 1-point recall gain on 50 queries is usually noise.
