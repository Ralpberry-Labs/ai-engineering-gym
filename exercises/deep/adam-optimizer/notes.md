## Why this matters

- **AdamW trains nearly every LLM.** Typical settings: `beta1=0.9`, `beta2=0.95`, `weight_decay=0.1`, with warmup and cosine decay (the last exercise in this track).
- **Optimizer state is big.** `m` and `v` are two extra copies of every parameter, usually in fp32. For a 7B model that is 56 GB on its own, which is why ZeRO and FSDP shard optimizer state across GPUs, and why 8-bit Adam exists.
- **Adam + L2 is not AdamW.** Loshchilov & Hutter showed that adding decay to the gradient lets Adam's per-parameter scaling cancel it out. PyTorch's `Adam(weight_decay=...)` is the coupled kind and `AdamW` is the decoupled kind; picking the wrong one is a silent regression.
- **Bias correction matters early.** Without it the first few hundred steps with `beta2=0.999` take tiny, wrongly scaled steps.

## Going further

- Exclude biases and normalization gains from weight decay (standard for transformers): pass a set of names to skip.
- Implement AMSGrad (keep the max of $\hat v$) or Adafactor (factor $v$ into row and column means to save memory).
- Try `beta2=0.95` vs `0.999` on a noisy objective and watch the stability change.
