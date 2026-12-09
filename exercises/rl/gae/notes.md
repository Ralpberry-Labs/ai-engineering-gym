## Why this matters

- **This is the advantage in PPO**, in Stable-Baselines3, CleanRL, RLlib, and in the PPO stage of RLHF (TRL's `PPOTrainer`, OpenRLHF). The defaults $\gamma = 0.99, \lambda = 0.95$ come from the original PPO paper and still ship in most libraries.
- **The `returns` you computed are the critic's training targets.** Getting them wrong does not crash anything; the value head just learns garbage and training quietly stalls. That is why these masks are checked so carefully.
- In LLM RLHF the reward usually arrives only at the last token, $\gamma = 1$ and $\lambda$ is often 0.95 or 1. GAE then spreads that final score back over the tokens through the value model.

## Going further

- Normalize advantages per batch (subtract mean, divide by std) before the policy loss: almost every PPO implementation does this.
- GRPO (later in this track) drops the critic entirely and uses the group average reward as the baseline instead of $V(s_t)$.
