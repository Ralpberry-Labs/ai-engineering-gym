## Why this matters

- **Every layer in a network is this pattern**: cache activations in the forward pass, multiply local derivatives in the backward pass. `x.T @ dz` and `dz @ W.T` are the two matmuls behind every linear layer's backward in PyTorch.
- **Broadcast in the forward means sum in the backward.** The bias rule here generalises: any tensor that was broadcast (biases, LayerNorm scales, positional embeddings) gets its gradient by summing over the broadcast axes.
- **Memory**: the cache is why training uses far more memory than inference. Activation checkpointing throws the cache away and recomputes it in the backward pass to save memory.
- **Saturation**: when $|z|$ is large, $1 - \tanh^2(z) \approx 0$ and gradients vanish. This is why tanh and sigmoid gave way to ReLU-family activations in deep stacks.

## Going further

- Check your gradients with the `numerical-gradient` exercise's `gradcheck`.
- Add a second layer and backprop through both. The `dx` you return here is exactly the upstream gradient the previous layer would receive.
- Replace `tanh` with GELU and derive its local derivative.
