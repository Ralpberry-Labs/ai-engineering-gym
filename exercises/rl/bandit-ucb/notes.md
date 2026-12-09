## Why this matters

- **Online experiments.** Recommendation systems, ad ranking and prompt or model A/B tests are often run as bandits: they shift traffic to the winning variant while still learning, instead of a fixed 50/50 split.
- **The incremental mean** is the same update as a learning rate step: `estimate += step * (target - estimate)`. Q-learning, TD learning and exponential moving averages of metrics (and of weights) all use this exact line.
- **Constant `alpha`** forgets old data, which you want when the world drifts (user taste, a new model version). The sample average never forgets.
- **UCB** is optimism in the face of uncertainty: rarely tried arms get a bonus. The same idea drives exploration bonuses in MCTS (AlphaGo's PUCT rule).

## Going further

- Thompson sampling: keep a Beta or Gaussian posterior per arm, sample from each, pull the best sample. Often beats UCB in practice.
- Contextual bandits (LinUCB) add features of the user or request, which is how most production personalization works.
