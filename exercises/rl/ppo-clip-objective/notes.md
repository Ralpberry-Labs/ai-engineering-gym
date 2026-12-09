## Why this matters

- **PPO trained the first RLHF chat models** (InstructGPT, early ChatGPT) and is still the default on-policy algorithm in robotics and games. This exact loss is what TRL, OpenRLHF, CleanRL and SB3 compute.
- **Masks are where LLM PPO goes wrong.** Prompts and padding have no actions; averaging over them silently scales the gradient by the fraction of real tokens. Whether you average per token over the batch or per sequence first is a real design choice (Dr. GRPO and DAPO argue about it).
- **`clip_frac` and `approx_kl` are your dashboard.** If clip fraction climbs above ~0.2-0.3 or approx KL above ~0.02-0.05, the learning rate or epochs per batch are too high. Many implementations stop the epoch early when KL passes a target.

## Going further

- The `approx_kl` here is the "k3" estimator: unbiased for KL(old || new) and never negative. GRPO uses the same form against a reference model.
- Value clipping is debated: some studies find it hurts. Try `vf_clip=None` and compare.
