## Why this matters

- **DPO is the most widely used preference-tuning method for open models** (Zephyr, Tulu, many Llama and Mistral fine-tunes) because it is just a classification-style loss: two forward passes per pair, no sampling, no value model.
- **`chosen_rewards` and `rejected_rewards` are the training dashboard.** Watch the reward margin and reward accuracy. A common failure is both rewards going down together: the policy lowers the probability of the chosen answers too, just less. That is why variants like DPOP and RPO add an SFT term on the chosen responses.
- **Beta** sets how far from the reference you may move. Small beta (0.01-0.1) allows bigger changes; the reference term is what keeps DPO from collapsing the way an unregularized likelihood objective would.

## Going further

- Label smoothing here is "conservative DPO" (cDPO) for noisy labels. IPO replaces the log-sigmoid with a squared loss to avoid over-fitting deterministic preferences.
- Length matters: summed log-probs favor short answers. SimPO uses the average log-prob instead and drops the reference model.
