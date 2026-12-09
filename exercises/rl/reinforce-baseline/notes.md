## Why this matters

- **Every policy-gradient method starts here.** PPO, A2C and the RLHF policy update are REINFORCE with a better advantage and a trust region. In LLM training the "logits" are the vocabulary logits of each generated token and the "action" is the sampled token.
- **Baselines are why RL on LLMs works at all.** Without one, a reward that is always positive pushes up every sampled completion. Subtracting the batch mean (RLOO, GRPO) or a learned value (PPO) keeps only the signal "better than usual".
- **Normalizing advantages** makes the learning rate independent of the reward scale, which matters when reward models drift or you change the reward function.

## Going further

- Leave-one-out baseline (RLOO): each sample's baseline is the mean of the *other* samples, which keeps the gradient unbiased.
- Add an entropy bonus `-beta * H(pi)` to stop the policy from collapsing too early. You will see it in the PPO exercise.
