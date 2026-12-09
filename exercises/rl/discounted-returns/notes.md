## Why this matters

- **Every policy-gradient method** (REINFORCE, A2C, PPO) needs returns or something built from them. The rollout buffer always mixes several episodes and always ends mid-episode, so the done mask and the bootstrap are part of every real implementation, not extras.
- **Truncation vs termination.** Gymnasium splits `done` into `terminated` (the episode really ended, the future is worth 0) and `truncated` (a time limit cut it off, the future is worth `V(s)`). Mixing them up biases the value function. Here `dones` means terminated, and `last_value` handles the truncated tail.
- In LLM fine-tuning with RL the "episode" is one completion and $\gamma$ is usually 1, so the return of every token is just the sum of the rewards after it.

## Going further

- Bootstrapping at mid-buffer time-limit cuts needs a value for each truncated step, not just the last one.
- The `gae` exercise generalizes this: with $\lambda = 1$ GAE gives exactly these returns minus the value baseline.
