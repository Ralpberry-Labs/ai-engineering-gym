## Why this matters

- **Perplexity is the training loss in disguise.** The language-model loss is the same mean NLL; perplexity is just `exp(loss)`. Your `token_nll` is what `F.cross_entropy(..., ignore_index=-100, reduction="none")` computes.
- **Padding bugs give flattering numbers.** Counting pad positions as zero-loss tokens lowers perplexity for free. Comparisons between models or runs with different batch sizes then mean nothing.
- **Shift bugs are the most common LM evaluation bug.** Hugging Face models shift internally when you pass `labels=input_ids`. If you also shift, or never shift, the numbers are silently wrong.
- **Instruction tuning uses the same mask.** Prompt tokens get label `-100` so the model is trained only on the response. That is exactly the ignore path you wrote.

## Going further

- Perplexity depends on the tokenizer. Comparing models with different vocabularies needs bits-per-byte or bits-per-character instead.
- For documents longer than the context window, use a sliding window with a stride and score only the new tokens of each window.
- Perplexity correlates with downstream quality only loosely. Real evaluation adds task benchmarks and human or LLM judges (see the `rag` track).
