## Why this matters

- **Every autograd library tests itself this way.** `torch.autograd.gradcheck` and JAX's `check_grads` compare analytic gradients against central differences, usually in float64.
- **Custom kernels and custom backward passes** (fused attention, custom CUDA ops, new loss functions) are where gradient bugs hide. A gradcheck on a tiny input catches a wrong sign or a missing factor in seconds.
- **The relative error matters more than the absolute one**: a gradient of size `1e4` off by `1e-3` is fine, one of size `1e-4` off by `1e-3` is broken. Typical thresholds in float64 are around `1e-7` to `1e-5`.

## Going further

- Try float32: the round-off error of `f` divided by `2 eps` grows as `eps` shrinks. Plot the error against `eps` and find the sweet spot (around the cube root of machine epsilon).
- For functions with kinks (ReLU, max, abs), a nudge can cross the kink and give a wrong numerical gradient. Real gradchecks pick inputs away from kinks.
- Checking every entry costs `2n` function calls. For large models, check a random subset of entries or a few random directions $v$ with $\nabla f \cdot v \approx (f(x+\epsilon v) - f(x-\epsilon v))/2\epsilon$.
