## Why this matters

- **Order is information.** "dog bites man" and "man bites dog" contain the same tokens. Without a position signal a transformer cannot tell them apart.
- **Relative offsets are linear.** Your last check showed that moving $k$ positions rotates every (sin, cos) pair by a fixed angle that does not depend on $p$. A linear layer can therefore learn to attend "3 tokens back". This same idea, applied to queries and keys instead of embeddings, is RoPE, the next exercise.
- **Multiple scales.** Fast pairs separate neighbouring tokens. Slow pairs (wavelengths up to $2\pi \cdot 10000$) separate far-apart positions without repeating.

## Going further

- GPT-2 and BERT used *learned* position embeddings instead. They cannot handle positions past the length they were trained on.
- Modern LLMs (Llama, Qwen, Mistral) use RoPE. Some (BLOOM, MPT) use ALiBi, a linear distance penalty added to attention scores.
- Raising `base` (for example to 500000 in Llama 3) slows every frequency down, which is one of the tricks for long-context models.
