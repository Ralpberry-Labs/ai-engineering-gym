## Why this matters

- **RMSNorm is the norm in Llama, Mistral, Qwen, Gemma and DeepSeek.** Dropping the mean and the bias costs nothing in quality and saves a reduction per token, per layer. In a 70B model that runs on every token you generate.
- **Pre-norm keeps deep stacks trainable.** The residual stream `x` passes through untouched; each block only adds a correction. Forget the `x +` and an 80-layer model stops learning.
- **SwiGLU beats a plain ReLU/GELU FFN** at the same parameter count (Shazeer, "GLU Variants Improve Transformer"). To keep parameters equal, Llama uses a hidden size near $\tfrac{8}{3} D$ instead of $4D$.
- **Weight names matter.** Checkpoints store `gate_proj`, `up_proj` and `down_proj`. Swap gate and up and the model still runs, but outputs are nonsense. That is the `silu_on_up_branch` bug.

## Going further

- Inference engines fuse RMSNorm into the next matmul and fuse `gate` and `up` into one `(D, 2H)` matmul.
- Normalization is usually computed in float32 even when weights are bfloat16, because the mean of squares can overflow or lose precision in 16 bits.
- Mixture-of-Experts models (Mixtral, DeepSeek-V3) replace this one FFN with many SwiGLU experts and a router that picks a few per token.
