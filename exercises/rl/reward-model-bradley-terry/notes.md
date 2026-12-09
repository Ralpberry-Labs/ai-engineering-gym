## Why this matters

- **Every RLHF pipeline has this loss** at the reward-model stage: InstructGPT, Llama 2 (with the margin), and TRL's `RewardTrainer`. The reward model's scalar head is trained on millions of these pairs.
- **Only differences matter.** Adding a constant to every score leaves the loss unchanged, so reward scales drift. That is why PPO pipelines normalize or whiten rewards before use.
- **Accuracy on held-out pairs** is the main reward-model metric. Human agreement on these labels is often only 65-75%, which caps how good the model can look.

## Going further

- DPO (next exercise) plugs the policy's own log-probability ratio into exactly this loss, skipping the separate reward model.
- Multiple-choice rankings (K answers ranked) decompose into all K(K-1)/2 pairs, or use the Plackett-Luce generalization.
