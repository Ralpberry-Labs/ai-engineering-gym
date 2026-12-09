## Why this matters

- **This is the reward PPO actually optimizes in RLHF.** InstructGPT's objective is "reward-model score minus $\beta$ times KL to the SFT model", and TRL's PPO trainer builds the token rewards exactly this way before running GAE over them.
- **The KL penalty prevents reward hacking.** Without it the policy finds outputs the reward model over-scores (repetition, flattery, weird formatting) and drifts into text the reference model would never write.
- **Off-by-one and padding bugs here are silent.** If the score lands on a padding token it is masked out of the PPO loss, and the policy learns from KL alone. Left padding, which generation code uses so all prompts end at the same column, is where `mask.sum() - 1` breaks.

## Going further

- Adaptive KL control raises or lowers $\beta$ each step to keep the measured KL near a target (InstructGPT, TRL's `AdaptiveKLController`).
- Swap the per-token `logp - ref_logp` (k1) for the k3 estimator from the GRPO exercise for a non-negative, lower-variance penalty.
