## Why this matters

- **These are the knobs on every LLM API.** OpenAI, Anthropic, vLLM, llama.cpp and Hugging Face `generate` all implement this pipeline. Getting the order wrong (temperature after top-p) changes which tokens are eligible, so the same settings behave differently across servers.
- **Top-p adapts to confidence.** When the model is sure, the nucleus is one or two tokens. When it is unsure, it widens. Fixed top-k cannot do that, which is why top-p (Holtzman et al., "The Curious Case of Neural Text Degeneration") became the default.
- **Explicit randomness makes sampling testable.** Production samplers take a seeded generator per request so a run can be replayed exactly. Passing `u` is the same idea.
- **Greedy is not "best".** It tends to loop and repeat. That is why chat models default to $T \approx 0.7$, top-p around 0.9.

## Going further

- **min-p**: keep tokens whose probability is at least a fraction of the top token's. Popular in local inference.
- **Repetition and frequency penalties** subtract from logits of tokens already generated, before this pipeline runs.
- **Constrained decoding** (JSON mode, grammars) sets disallowed tokens to `-inf` with the same masking trick.
- **Speculative decoding** uses a small draft model and an accept/reject rule that keeps the big model's exact sampling distribution.
