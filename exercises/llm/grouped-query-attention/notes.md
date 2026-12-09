## Why this matters

- **GQA is the default in modern LLMs.** Llama 2 70B, Llama 3, Mistral, Mixtral, Qwen 2 and Gemma 2 all use it. PaLM and Falcon used MQA.
- **It is about memory bandwidth, not FLOPs.** Decoding one token reads the whole KV cache. With 8 kv heads instead of 64, Llama 2 70B reads 8x less cache per token, so it serves longer contexts and bigger batches on the same GPU.
- **Quality stays close to MHA**, while MQA (one kv head) loses more. Ainslie et al. (2023) showed you can even convert an MHA checkpoint to GQA by mean-pooling kv heads and briefly training.
- **Head order is a checkpoint contract.** Hugging Face `repeat_kv` uses the `[a, a, b, b]` order. A tile-style bug pairs heads wrongly and silently degrades a loaded model.

## Going further

- Kernels never materialise the repeated k and v. They index the shared kv head directly, or reshape queries into groups as in the last hint.
- DeepSeek-V2/V3 go further with Multi-head Latent Attention (MLA), which caches one small latent vector per token and reconstructs keys and values from it.
- Cache size per token is $2 \times \text{layers} \times H_{kv} \times d$. Plug in numbers for a model you use to see why $H_{kv}$ matters.
