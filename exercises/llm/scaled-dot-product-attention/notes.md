## Why this matters

- **This is the core of every transformer.** Each layer of an LLM runs it once per head. Everything in the next exercises (multi-head, KV cache, GQA, FlashAttention) is a faster or cheaper way to compute exactly this function.
- **Why $\sqrt{d}$:** a dot product of two random $d$-dim vectors has standard deviation about $\sqrt{d}$. Without the scale, a 128-dim head produces scores so large that the softmax becomes one-hot and gradients vanish.
- **Mask before softmax.** Zeroing weights afterwards leaves rows that sum to less than 1, so padded sequences give different answers from unpadded ones. That is a real class of "batching changes my outputs" bugs.
- **Fully masked rows happen.** Left-padding plus a causal mask leaves pad queries with nothing to attend. If they produce `nan`, it spreads through the next matmul to every token in the batch.

## Going further

- PyTorch's `F.scaled_dot_product_attention(is_causal=True)` aligns the causal mask to the top-left. FlashAttention 2 and most inference servers align it to the bottom-right, like yours, because that is what decoding with a cache needs.
- Masks can be additive float biases instead of booleans: ALiBi, relative position biases and T5 all add to the scores before the softmax.
- Sliding-window attention (Mistral) is just another boolean band in `allowed`.
