## Why this matters

- **Linear models are still everywhere**: click-through baselines, forecasting, calibration layers, the linear probe you fit on frozen embeddings to see what a model knows.
- **Every training loop has this shape**: forward pass, loss, gradient, update, log the loss. The bugs you just guarded against (wrong gradient scale, shifted loss logs) show up in large training runs too.
- **Testing against a closed form** is a standard trick. When you change an optimizer or a gradient kernel, check it on a problem whose exact answer you know.

## Going further

- Mini-batch SGD: sample a batch per step. The gradient becomes noisy but each step is far cheaper.
- Ridge regression adds $\lambda\lVert w\rVert^2$. Its closed form is $(A^\top A + \lambda I)^{-1}A^\top y$ (usually without penalising the bias).
- Badly scaled features make gradient descent crawl. Run the same fit with one feature multiplied by 100 and watch the loss curve; then standardize it.
