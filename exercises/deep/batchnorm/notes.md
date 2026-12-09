## Why this matters

- **Train/eval mismatch is the classic batchnorm bug.** If eval mode used batch stats, a prediction would change depending on which other images share its batch, and a batch of one would give zeros. That is why `model.eval()` matters so much for CNNs.
- **Running stats are not learned by gradient.** They are buffers updated in the forward pass, saved in the checkpoint next to the weights. Fine-tuning with a tiny batch size can wreck them, which is why people freeze batchnorm when fine-tuning detection models.
- **The backward couples the whole batch.** Every example's gradient depends on every other example in its batch. That makes batchnorm awkward for small or variable batches, sequences and distributed training (SyncBatchNorm has to all-reduce the stats across GPUs).
- PyTorch stores the **unbiased** variance in `running_var` but normalizes with the biased one. This exercise uses biased for both to keep it simple; matching PyTorch exactly needs the $N/(N-1)$ factor.

## Going further

- Extend to `(N, C, H, W)` inputs for CNNs: statistics are per channel, over `N`, `H` and `W`.
- Fold a trained batchnorm into the previous linear or conv layer for inference (new `W' = W * gamma / std`, new bias), a standard deployment optimization.
- Compare with layer normalization (next exercise), which normalizes each example on its own and has no running stats.
