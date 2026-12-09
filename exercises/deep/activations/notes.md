## Why this matters

- **GELU is in nearly every transformer MLP** (BERT, GPT-2, ViT). Many newer LLMs use SwiGLU, which is built from SiLU $= x\,\sigma(x)$, so the stable sigmoid you wrote is inside it.
- **Exact vs approximate GELU.** PyTorch has `gelu(approximate="tanh")` and the exact erf version. They differ by about 1e-3. Loading weights trained with one into code that uses the other gives a model that is slightly but measurably worse, which is a real porting bug.
- **In-place activations save memory but are dangerous.** PyTorch's `ReLU(inplace=True)` exists to save activation memory, and autograd raises an error if a later backward needs the overwritten value. In NumPy there is no such guard, so your test caught it instead.
- **Stable sigmoid** is the same trick as the stable softmax: never exponentiate a large positive number. Binary cross-entropy implementations (`BCEWithLogitsLoss`) fuse sigmoid and log for the same reason.

## Going further

- Write SiLU/Swish and its backward, then SwiGLU: `silu(x @ W1) * (x @ W3)`.
- Compare the exact GELU, $x\,\Phi(x)$ using `math.erf`, with the tanh approximation and plot the error.
- Dead ReLUs: units whose input is always negative never get gradient. Leaky ReLU fixes it with a small slope for $x < 0$.
