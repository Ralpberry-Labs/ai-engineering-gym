## Why this matters

- **Most FLOPs in a transformer are linear layers.** The Q/K/V/output projections and the two MLP matrices in every block are exactly `x @ W + b`, with `x` flattened to `(batch * seq_len, d_model)`.
- **The backward pass costs about twice the forward pass**: one matmul for `dx` and one for `dW`. That is where the usual "training is ~3x the FLOPs of inference" rule of thumb comes from.
- **Layout matters.** PyTorch's `nn.Linear` stores `W` as `(out, in)` and computes `x @ W.T`. This course uses `(in, out)`. Mixing the two up is a classic bug when porting checkpoints.
- `db` is a sum because the bias is broadcast. The same rule holds everywhere: whenever a forward pass broadcasts a tensor, its gradient is summed over the broadcast axes.

## Going further

- Handle inputs of shape `(B, T, D)` by reshaping to `(B*T, D)` and back.
- Drop the bias (most modern LLMs use `bias=False`) and see that nothing else changes.
- LoRA adds a low-rank update `x @ A @ B` beside a frozen `W`; its backward uses the same three rules.
