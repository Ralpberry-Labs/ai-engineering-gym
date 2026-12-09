## Why this matters

- **Cross-entropy is the LLM training loss.** With one-hot targets $p$, $H(p, q) = -\log q_{\text{target}}$, which is the negative log-likelihood of the next token. Perplexity is $e^{H}$.
- **KL divergence is everywhere in modern training**: the KL penalty that keeps an RLHF or DPO policy near its reference model, knowledge distillation from a teacher's soft labels, and the VAE regulariser.
- **Direction matters.** $\mathrm{KL}(p \| q)$ is "mean-seeking" (q must cover everything p does); $\mathrm{KL}(q \| p)$ is "mode-seeking". Distillation and RL papers pick one on purpose.
- **Entropy is a diagnostic**: a collapsing policy or a model that is too confident shows falling entropy. Many RL setups add an entropy bonus to keep exploring.

## Going further

- In real training code, compute cross-entropy from logits with log-softmax (see `stable-softmax`), never from probabilities, to avoid the `eps` floor altogether.
- Label smoothing mixes the one-hot target with a uniform distribution. Compute how it changes $H(p, q)$.
- Jensen-Shannon divergence is a symmetric, bounded version: $\frac{1}{2}\mathrm{KL}(p\|m) + \frac{1}{2}\mathrm{KL}(q\|m)$ with $m = (p+q)/2$.
