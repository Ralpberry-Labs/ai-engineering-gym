## Why this matters

- **Train vs eval mode bugs are common.** Forgetting `model.eval()` before evaluation leaves dropout on, so metrics are noisy and worse. Inverted dropout is why eval mode can be a pure identity: all the scaling happens at training time.
- **Dropout in transformers** is applied to attention probabilities, to the residual branches and to embeddings. Many large LLMs train with dropout 0 because they see each token about once and do not overfit, but fine-tuning on small datasets often turns it back on.
- **Reproducibility.** The mask must come from a seeded generator. In distributed training each data-parallel rank needs a *different* dropout seed, while tensor-parallel ranks that hold the same activations need the *same* one. Megatron-LM manages separate RNG streams for exactly this.

## Going further

- Store the mask as a compact boolean array and the scale as one float, to save memory, which is what fused kernels do.
- Implement DropPath (stochastic depth): drop a whole residual branch per example instead of single units.
- Monte Carlo dropout keeps dropout on at inference and averages several passes as a cheap uncertainty estimate.
