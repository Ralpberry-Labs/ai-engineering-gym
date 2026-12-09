## Why this matters

- **Every transformer layer is shaped like this.** Llama 3 8B has 32 heads of size 128 per layer. The split/merge reshapes you wrote run billions of times a day in every inference server.
- **Reshape bugs do not crash.** A missing transpose gives an array of the right shape full of the wrong numbers. The only defence is a check against a slow, obviously correct reference, like the per-head loop here.
- **Heads are cheap parallelism.** Splitting $D$ into $H$ heads costs no extra parameters or FLOPs compared with one big head, but lets the model attend to $H$ different things.
- In real checkpoints `w_q`, `w_k`, `w_v` are often stored fused as one `(D, 3D)` matrix (`c_attn` in GPT-2), so one matmul produces all three.

## Going further

- Interpretability work finds specialised heads: induction heads copy earlier patterns, previous-token heads, name-mover heads.
- Many heads can be pruned after training with little loss. That observation led to multi-query and grouped-query attention, which share keys and values across heads (two exercises from now).
- Real kernels never materialise the `(B, H, T, T)` score tensor for long sequences; see the FlashAttention exercise.
