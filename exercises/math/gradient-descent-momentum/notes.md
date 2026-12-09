## Why this matters

- **`torch.optim.SGD(momentum=0.9, nesterov=True)`** is still the optimizer behind many vision models. The update you wrote is its core (PyTorch writes Nesterov in an equivalent shifted form).
- **Ill-conditioning is the normal case** in deep learning: some directions are hundreds of times steeper than others. Plain GD must use a learning rate small enough for the steepest direction and then crawls along the flat ones. Your bowl test showed momentum fixing exactly that.
- **Adam's first moment** is momentum written as an exponential moving average, and Lion and other recent optimizers keep building on the same idea.
- **Returning the trajectory** is what you plot when debugging optimization: oscillation means the learning rate is too high, slow drift means it is too low.

## Going further

- Plot the Rosenbrock trajectories. GD hugs the valley floor slowly; momentum overshoots and swings.
- Find the largest stable learning rate for GD on $f = \frac12 x^\top A x$ (it is $2 / \lambda_{\max}$) and the best $\beta$ for momentum given the condition number.
- Add weight decay, learning-rate warmup and cosine decay, the other pieces of a real training schedule.
