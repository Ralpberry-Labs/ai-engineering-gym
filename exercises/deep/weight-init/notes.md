## Why this matters

- **Deep networks did not train reliably before this.** Glorot & Bengio (2010) and He et al. (2015) showed that with naive init, the signal shrinks or grows geometrically with depth. Your 20-layer ReLU check is that experiment in miniature.
- **Frameworks pick an init for you.** PyTorch's `nn.Linear` uses a Kaiming-uniform variant by default; Keras uses Glorot-uniform. Knowing which one is used matters when you change the activation or port a model.
- **Seeded generators make runs reproducible.** Passing an explicit `Generator` instead of using global state is how you get identical initial weights across machines, and how JAX forces it with explicit keys.
- **Transformers add more tricks**: GPT-2 scales the residual output projections by $1/\sqrt{2L}$ for $L$ layers, and many LLMs use a small fixed std (0.02) plus normalization layers, which make the model much less sensitive to init.

## Going further

- Write `he_uniform` and a `fan_mode="fan_out"` option (keeps the backward variance steady instead of the forward one).
- Repeat the deep-stack check with Xavier init and ReLU, and watch the activation scale halve every layer.
- Orthogonal init (from the QR decomposition of a Gaussian matrix) keeps all singular values at 1; it is still used in RL and RNNs.
