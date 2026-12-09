## Why this matters

- **Every production LLM server is built around the KV cache.** vLLM, TGI, TensorRT-LLM and llama.cpp all spend most of their engineering on storing, sharing and evicting it.
- **It is usually the memory bottleneck.** Per token it holds $2 \times \text{layers} \times \text{kv heads} \times \text{head dim}$ numbers. For Llama 3 70B (80 layers, 8 KV heads of 128) in bf16 that is about 320 KB per token, so a 128k-token context needs roughly 40 GB of cache. This is why grouped-query attention (the next exercise) exists.
- **Prefill and decode are different workloads.** Prefill processes the prompt in big parallel chunks and is compute-bound. Decode processes one token and is memory-bound: it reads the whole cache to produce one row. Your `decode_step` handles both, and chunked prefill (your last check) is how servers interleave them.
- **"Cached output equals full output"** is the test real inference engines run after every kernel change.

## Going further

- PagedAttention (vLLM) splits the cache into fixed-size blocks so many requests share GPU memory without fragmentation, and requests with the same prompt prefix share blocks.
- With RoPE, keys are rotated *before* they are cached, at their absolute position. That is why `apply_rope` took explicit positions.
- Caches are often quantized to 8 or 4 bits, and long-context systems evict or compress old entries (sliding windows, attention sinks, H2O).
