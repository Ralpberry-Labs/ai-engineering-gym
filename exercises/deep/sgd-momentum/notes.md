## Why this matters

- **SGD + momentum still trains most vision models.** ResNets on ImageNet are usually trained with momentum 0.9, Nesterov, and weight decay around 1e-4.
- **Functional optimizers are how JAX does it.** Optax optimizers are exactly `init(params) -> state` and `update(grads, state, params) -> (updates, state)`. Pure functions make checkpointing, sharding and replaying a step easy, because nothing hides inside an object.
- **The PyTorch form puts the learning rate outside the velocity.** Some papers write `v = mu * v + lr * g`. That is identical for a constant learning rate but behaves differently when a schedule changes `lr`, which is why reproducing a paper can depend on this detail.
- **L2 decay inside the gradient** goes through the momentum buffer. With Adam this coupling becomes a problem, which is what AdamW fixes (next exercise).

## Going further

- Add `dampening` (scale the new gradient by `1 - dampening` in the velocity update) to match PyTorch fully.
- Plot the path on the quadratic from the last check with momentum 0, 0.5 and 0.9, with and without Nesterov.
- Add a `maximize` flag and parameter groups with different learning rates (common for fine-tuning: smaller lr for the backbone).
