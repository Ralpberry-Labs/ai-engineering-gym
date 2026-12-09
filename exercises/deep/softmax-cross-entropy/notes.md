## Why this matters

- **This is the LLM pretraining loss.** Flatten `(batch, seq_len, vocab)` logits to `(batch*seq_len, vocab)` and the labels to `(batch*seq_len,)`, and you have next-token cross-entropy. With a 100k+ vocabulary, the logits tensor is often the largest activation in the whole model.
- **Fused is faster and safer.** `F.cross_entropy` takes logits, not probabilities, for the reasons you just saw: the log-sum-exp form never overflows, and the backward is one subtraction instead of a softmax Jacobian.
- **Mean vs sum is a real choice.** With a mean, the learning rate does not need retuning when the batch size changes. Gradient accumulation across micro-batches has to divide by the *total* number of tokens, or the effective learning rate drifts.
- The fancy-indexing mutant is a real bug: `d[:, y]` selects whole columns, `d[np.arange(N), y]` selects one entry per row.

## Going further

- Add `ignore_index`: labels equal to `-100` (padding) contribute nothing, and the mean is over the real tokens only.
- Add label smoothing: the target puts $1 - \epsilon$ on the label and $\epsilon / C$ everywhere.
- Large-vocabulary training computes this loss in chunks over the sequence so the full logits matrix never exists in memory at once.
