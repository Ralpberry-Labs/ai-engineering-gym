## Why this matters

- **It is in nearly every open LLM.** Llama 1 to 4, Mistral, Qwen, Gemma, DeepSeek and Phi all apply RoPE inside every attention layer, to q and k only (never to v).
- **Relative position for free.** Your offset check proved $\langle R_m q, R_n k\rangle = \langle q, R_{n-m} k\rangle$. The model learns "attend to the previous word" once, and it works at every position.
- **Layout bugs are silent.** GPT-J/NeoX-style interleaved pairs and Llama-style halves are both valid rotations. Load weights trained with one into code that uses the other and nothing crashes: the model just produces garbage. Checking against a reference implementation, not only against invariants, is how you catch it.
- **Positions are data, not `arange`.** With a KV cache you rotate only the new token, at its true position. With left padding every row of the batch has its own offsets.

## Going further

- Long-context tricks all edit the angle: position interpolation (divide positions by a factor), NTK-aware scaling (raise `base`), YaRN (scale different frequency bands differently). Llama 3 uses `base = 500000`.
- Fast kernels precompute `cos` and `sin` tables once per sequence length and cache them, then fuse the rotation into the attention kernel.
- Some models apply RoPE to only part of each head (partial rotary, e.g. GPT-NeoX with `rotary_pct`).
