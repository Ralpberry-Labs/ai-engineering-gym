## Why this matters

- **LLM decoding** draws every token with one of these methods. vLLM and other inference servers sample with Gumbel-max style tricks (or exponential races) because they skip the normalization and run in parallel on the GPU.
- **Passing the randomness in** is how real samplers stay reproducible: seeded generators per request, so the same seed gives the same completion and tests can pin outputs.
- **Masks as `-inf`**: top-k, top-p and grammar-constrained decoding all set banned logits to `-inf` and let the sampler ignore them. Your code must never pick one.
- **Inverse CDF** is the method behind `np.random.choice`, `torch.multinomial` and particle-filter resampling.

## Going further

- Add temperature (`logits / T`) and top-k filtering before Gumbel-max.
- Gumbel-top-k: take the k largest of `logits + g` to sample k items without replacement in one shot.
- Gumbel-softmax replaces the argmax with a softmax at a temperature, giving a differentiable relaxation used in discrete VAEs and some routing layers.
- Binary search (`np.searchsorted` per row) makes inverse CDF $O(\log K)$ per draw when you need many draws from one distribution.
