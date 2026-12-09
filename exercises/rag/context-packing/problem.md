# Pack retrieved chunks into a token budget

The retriever gave you 40 scored chunks. The prompt has room for 3,000 tokens
of context. You must choose which chunks go in, and in what order, before you
call the LLM. Every RAG system has this step, usually hidden inside a
"context builder".

The common greedy policy:

1. Go through the chunks from highest score to lowest (equal scores: earlier chunk first).
2. Add a chunk if its token count fits in what is left of the budget. If it doesn't fit,
   skip it and keep going: a smaller, lower-scored chunk may still fit.
3. Never cut a chunk in half. A truncated chunk can drop the one sentence that mattered.
4. Put the chosen chunks back in **document order** (their order in the input list),
   so the model reads the text in the order it was written.

## Task

Write `pack_context(chunks, scores, budget, count_tokens)` in `solution.py`.

- `chunks`: list of `N` strings in document order.
- `scores`: list or 1-D NumPy array of `N` floats (higher is better).
- `budget`: int, the maximum total number of tokens.
- `count_tokens`: a function `str -> int`. Tokenizers are slow: call it **at most once per chunk**.
- Return a sorted Python list of the chosen indices. The token counts of the chosen chunks
  must sum to at most `budget`.
- A chunk that fits exactly (count equal to what is left) is taken.
- `budget <= 0` or no chunks returns `[]`. Don't modify the inputs.

## Example

```python
>>> chunks = ["a b c d", "e f", "g h i j k l", "m"]     # 4, 2, 6, 1 tokens
>>> scores = [0.9, 0.2, 0.8, 0.5]
>>> pack_context(chunks, scores, budget=7, count_tokens=lambda s: len(s.split()))
[0, 1, 3]
```

Chunk 0 (score 0.9, 4 tokens) fits, 3 left. Chunk 2 (6 tokens) doesn't fit: skip.
Chunk 3 (1 token) fits, 2 left. Chunk 1 (2 tokens) fits exactly. Return in document order.

## Constraints

- Python stdlib + NumPy.
- `N` up to 10,000.
