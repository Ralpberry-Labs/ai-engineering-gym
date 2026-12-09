## Why this matters

- **DQN is this update with a neural network** in place of the table, plus a replay buffer and a target network to keep the target from chasing itself. Atari, early robotics work and many recommendation and bidding systems run on it.
- **The terminal mask is a classic production bug.** Bootstrapping through a real terminal state leaks value from the next episode; dropping the bootstrap on a time-limit cut (not a real end) makes the agent think time is about to run out. Store `terminated` and `truncated` separately.
- **Q-learning vs SARSA.** Q-learning learns the value of the greedy policy even while exploring, so it is willing to walk next to a cliff. SARSA learns the value of what it actually does, exploration included, and keeps a safer margin. The same off-policy vs on-policy split shows up in PPO (on-policy) vs DQN/SAC (off-policy).

## Going further

- Double Q-learning uses one table to pick `argmax` and the other to evaluate it, fixing the max operator's optimistic bias.
- Expected SARSA replaces `Q[s', a']` with its expectation under the epsilon-greedy policy, which lowers variance.
