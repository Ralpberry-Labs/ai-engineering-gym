## Why this matters

- **GRPO is how most open reasoning models are trained with RL** (DeepSeekMath, DeepSeek-R1, Qwen and many verifiable-reward setups in TRL, verl and OpenRLHF). With rule-based rewards (is the math answer correct? do the unit tests pass?) there is nothing to learn a value model from, and the group baseline is free.
- **All-same groups are common**: a prompt that is too easy (all correct) or too hard (all wrong) gives zero advantage and zero gradient. DAPO filters those prompts out and resamples, which is why "dynamic sampling" matters for efficiency.
- **Why k3?** You only have samples from the policy, not full distributions. The naive estimate `logp - ref_logp` is unbiased but can be negative and is noisy; k3 is unbiased for KL(pi || ref), always non-negative and has lower variance.

## Going further

- Dr. GRPO argues the std division biases training toward low-variance (too easy or too hard) prompts and recommends `scale=False`.
- Many recent recipes drop the KL penalty entirely for verifiable-reward training and rely on PPO-style clipping instead.
