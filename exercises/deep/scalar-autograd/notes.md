## Why this matters

- **This is what `loss.backward()` does.** PyTorch, JAX and TensorFlow all record a graph (or trace) of operations and run each op's vector-Jacobian product in reverse topological order. The scalar version you wrote is the same algorithm with 1x1 Jacobians.
- **Gradient accumulation (`+=`) is why frameworks make you call `optimizer.zero_grad()`.** Gradients add up across uses within a graph, and in PyTorch they also add up across `backward()` calls until you clear them. That is a feature: it is how gradient accumulation over micro-batches works.
- **Reverse mode is cheap for one output.** A loss is one scalar, so one backward pass gives the gradient for every parameter, at a cost close to one forward pass. Forward-mode would need one pass per parameter.

## Going further

- Add `log`, `sigmoid` and a `max` that routes gradient to the winner. Build a tiny MLP class from `Value`s and train it on a toy dataset.
- Replace scalars with NumPy arrays. Each op then needs a backward that handles shapes and broadcasting (sum the gradient over broadcast axes). That is the step from a toy to a real framework, and the next exercises do it by hand for linear layers, activations and losses.
- Real engines free the graph after `backward()` to save memory, and support `no_grad` regions where nothing is recorded (used at inference time).
