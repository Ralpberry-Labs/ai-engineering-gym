## Why this matters

- **Every classifier and every LLM** ends in a softmax over the vocabulary. With 100k+ logits in mixed precision, the max-shift is not optional.
- **Cross-entropy uses log-softmax, never log(softmax)**. PyTorch's `F.cross_entropy` fuses them for exactly the reason your last test checked.
- The same trick, **log-sum-exp**, appears in attention (FlashAttention's online softmax), CRFs, mixture models and the partition function of energy models.

## Going further

- Temperature: `softmax(x / T)`. Low `T` sharpens, high `T` flattens. You'll use it in the sampling exercise.
- Online softmax computes the max and the sum in one streaming pass, which is the core of FlashAttention (see the `llm` track).
