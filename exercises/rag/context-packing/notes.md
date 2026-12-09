## Why this matters

- **Context is a budget.** Every model has a context limit, and long prompts cost money and latency. The context builder decides what the model gets to see.
- **Order matters.** Models attend best to the start and end of the context ("lost in the middle"). Document order keeps the text readable; some systems instead put the best chunk first and last.
- **Don't truncate chunks.** Cutting a chunk mid-sentence can drop the exact fact the answer needed, and the model can't tell the text was cut.

## Going further

- This greedy policy is a heuristic for the 0/1 knapsack problem. Exact knapsack is rarely worth it: scores are noisy anyway.
- Real builders reserve budget for the system prompt, the question, separators between chunks and the answer.
- Merge adjacent chunks from the same document before packing so overlapping text isn't paid for twice.
