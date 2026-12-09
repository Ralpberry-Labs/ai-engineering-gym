## Why this matters

- **Duplicates waste context.** Real corpora are full of boilerplate, mirrored pages and overlapping chunks. Five copies of the same paragraph in the prompt cost tokens and crowd out the evidence you needed.
- **MMR is built in** to LangChain (`max_marginal_relevance_search`), LlamaIndex, Elasticsearch and most vector stores. A typical setup fetches 20 to 50 candidates by cosine, then MMR picks the final 5 to 10.
- **lambda is a product decision.** Question answering wants high lambda (0.7 to 0.9). Search result pages and recommendations want more diversity.

## Going further

- Only run MMR over the top candidates from the index; it is O(k·N) per query.
- Determinantal point processes (DPPs) are a more principled diversity model; MMR is the greedy, cheap approximation everybody ships.
