## Why this matters

- **FlashAttention is how long context became affordable.** It is the default attention kernel in PyTorch (`scaled_dot_product_attention`), vLLM, TensorRT-LLM and every major training stack. Memory goes from $O(T \cdot S)$ to $O(T)$, and speed improves because the GPU stops writing the score matrix to slow HBM memory.
- **It is exact.** The online rescaling is pure algebra on the log-sum-exp trick from `stable-softmax`. Your checks proved block size 1 and block size 1000 agree.
- **The lse is saved for the backward pass.** FlashAttention recomputes the scores during backprop instead of storing them, and needs each row's log-sum-exp to rebuild the softmax.
- **Split-K decoding (Flash-Decoding)** runs several key blocks in parallel and merges the partial results with the same $(m, \ell, a)$ rescaling. Ring attention does the same across GPUs for million-token contexts.

## Going further

- Real kernels also tile the queries and load each tile into on-chip SRAM, and they skip blocks that the causal mask hides completely.
- Try merging two partial results: given $(m_1, \ell_1, a_1)$ and $(m_2, \ell_2, a_2)$ for disjoint key sets, the combined state uses the same $\alpha$ trick on both sides. That is the core of Flash-Decoding.
- FlashAttention 2 delays the division by $\ell$ to the very end (as you did) to save work in the inner loop.
