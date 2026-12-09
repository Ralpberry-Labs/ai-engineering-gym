## Why this matters

- **Almost every LLM run uses both.** A typical recipe: AdamW, clip the global gradient norm at 1.0, warm up for a few thousand steps, cosine-decay to about 10% of the peak rate. The total norm you return is also one of the most watched training metrics: spikes in it usually come right before loss spikes.
- **Global, not per-tensor.** `torch.nn.utils.clip_grad_norm_` uses one norm over all parameters. Clipping each tensor on its own changes the update's direction, and the result then depends on how the model happens to be split into tensors.
- **Distributed training complicates the norm.** With sharded parameters (FSDP, tensor parallel) each GPU only has part of the gradient, so the squared norms must be all-reduced before taking the square root.
- **Warmup protects Adam's early steps** while its second-moment estimate is still noisy. Without warmup, large models often diverge in the first few hundred steps.

## Going further

- Write the warmup-stable-decay (WSD) schedule: warmup, a long flat phase, then a short decay. It lets you branch off checkpoints at any point.
- Add skip-on-spike: if the total norm is far above its running average, skip the update entirely.
- Track the norm in float32 even when gradients are float16, and treat `inf`/`nan` norms as "skip this step", as mixed-precision loss scalers do.
