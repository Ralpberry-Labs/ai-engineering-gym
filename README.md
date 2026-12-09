<div align="center">

# ∇ AI Engineering Gym

**Build AI systems from scratch. Get told exactly what you got wrong.**

<!-- total -->80<!-- /total --> hands-on exercises, from softmax and backprop to attention, RAG, agents and RLHF.<br>
Write real code. Instant checks. When you hit a classic bug, the gym names it.

[![Open in browser](https://img.shields.io/badge/▶_Train_in_your_browser-no_install-34d399?style=for-the-badge)](https://ralpberry-labs.github.io/ai-engineering-gym/)

![Python](https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white)
![NumPy only](https://img.shields.io/badge/deps-NumPy_only-013243?logo=numpy)
![Runs in browser](https://img.shields.io/badge/runs_in-browser_(Pyodide)-654FF0?logo=webassembly&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![PRs welcome](https://img.shields.io/badge/PRs-welcome-ff69b4)

![The gym in the browser](assets/screenshot.png)

</div>

---

## Why this exists

Reading about attention is not the same as writing it. Most AI courses give you notebooks to run; this gym gives you a blank function, a spec and a set of checks that behave like a strict senior engineer reviewing your code:

```text
$ aigym check
── Stable softmax and log-softmax ──────────────────────────────────────────
  ✔ matches the textbook formula on a small vector
  ✘ works along axis 0, axis 1 and negative axes
      softmax(axis=0): off by up to 0.981 at index (0, 2, 1) (got 0.0113, want 0.992)
  ✔ log_softmax gives -1000, not -inf, for a vanishing probability
  ✔ does not modify the caller's array

  ██████████░░░░░░░░░░░░░░  3/7 checks

  ◆ diagnosis  this failure pattern matches a classic bug:
    Always normalizes over axis 0 instead of the axis that was asked for.
```

## What makes it different

| | |
|---|---|
| ◆ **Bug diagnosis** | Every exercise ships with *mutants*: realistic wrong solutions (missing bias correction, mask after softmax, wrong axis, in-place mutation…). The gym knows which checks each bug fails, so it can tell you which mistake you made. <!-- mutants -->315<!-- /mutants --> known bugs across the course. |
| ⚡ **Runs anywhere** | The [browser gym](https://ralpberry-labs.github.io/ai-engineering-gym/) runs Python + NumPy locally through WebAssembly: no install, no server, no account. Or use the CLI with your own editor. |
| 🧪 **Proven checks** | `aigym validate` proves, for every exercise, that the reference passes, the starter fails and **every** known bug is caught. <!-- checks -->610<!-- /checks --> checks in total. |
| ↻ **Spaced review** | Passed exercises come back 1, 3, 7, 16, 35 and 80 days later. You rebuild them from a blank file, which is what makes them stick. |
| 🏗 **Capstones from your code** | `aigym capstone mlp` trains a neural net on a spiral using *your* linear layer, activations, loss and Adam. `aigym capstone search` runs a hybrid BM25 + vector search engine built from *your* chunker, BM25, cosine top-k and rank fusion. |
| 🧑‍🏫 **AI tutor** *(optional)* | `aigym tutor` sends your failing code and the check results to Claude for one Socratic hint. It is told never to write the fix for you. |
| ⏱ **Mock interviews** | `aigym interview` picks a random medium/hard problem, starts a clock and grades you against the budget. |
| 🔥 **Progress that motivates** | XP, ten levels, streaks, an activity heatmap, per-track bars and a shareable SVG progress card for your own README. |
| 👀 **Watch mode** | `aigym check --watch` re-runs the checks every time you save. |
| 🔒 **Earned answers** | The notes ("why this matters in production") and the reference solution unlock after you pass. |

## Quick start

![An exercise: problem on the left, editor and checks on the right](assets/exercise.png)

**Browser:** open **[ralpberry-labs.github.io/ai-engineering-gym](https://ralpberry-labs.github.io/ai-engineering-gym/)** and press *Start*. Progress is saved in your browser (export/import it as JSON).

**Terminal:**

```bash
pip install git+https://github.com/Ralpberry-Labs/ai-engineering-gym
aigym                       # dashboard: level, streak, what's next
aigym start stable-softmax  # copies the starter to ~/aigym-work/math/stable-softmax.py
aigym check --watch         # edit in your editor, see checks re-run on every save
```

Or from a clone: `python3 -m aigym …` (only NumPy is needed).

## The curriculum

About <!-- hours -->37<!-- /hours --> hours of focused practice across seven tracks. 🟢 easy (10 XP) · 🟡 medium (25 XP) · 🔴 hard (50 XP). Each title opens the exercise in the browser gym.

<!-- table -->
<details>
<summary><b>∑ Math That Models Run On</b> · 11 exercises</summary>

| | Exercise | What you build | Time |
|---|---|---|---|
| 🟢 | [Stable softmax and log-softmax](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/stable-softmax) | Softmax and log-softmax over any axis that never overflow, even for logits in the thousands. | 15m |
| 🟢 | [Vector norms and pairwise distances](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/vector-norms-distances) | L1, L2 and L-infinity norms, plus an all-pairs Euclidean distance matrix built with broadcasting and one matmul, never nan. | 20m |
| 🟢 | [Cosine similarity matrix](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/cosine-similarity-matrix) | Normalize embeddings and compute a batched all-pairs cosine similarity matrix that returns 0, not nan, for zero vectors. | 15m |
| 🟢 | [Tensor contractions with einsum](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/einsum-matmul) | Batched matmul, outer product, bilinear form, trace and attention scores, each as one np.einsum string. | 20m |
| 🟡 | [Numerical gradients and gradient checking](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/numerical-gradient) | Central-difference gradients for any array shape and a relative-error gradcheck, the tool for proving a backward pass is right. | 25m |
| 🟡 | [Backprop by hand through a tanh layer](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/chain-rule-backprop) | Forward and hand-written backward pass for mean(tanh(xW + b)**2), returning dx, dW and db that pass a numerical gradient check. | 30m |
| 🟡 | [Entropy, cross-entropy and KL divergence](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/kl-divergence-entropy) | Batched entropy, cross-entropy and KL(p||q) that stay finite with zeros in p (0 log 0 = 0) and in q (eps floor). | 20m |
| 🟡 | [Sampling from categorical distributions](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/categorical-sampling) | Deterministic batched categorical sampling: inverse CDF from given uniforms, and Gumbel-max from given noise with masked logits. | 25m |
| 🟡 | [PCA via SVD](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/pca-via-svd) | Fit PCA with a thin SVD: components with a deterministic sign, explained variance and ratio, plus transform and inverse transform. | 30m |
| 🟡 | [Gradient descent, momentum and Nesterov](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/gradient-descent-momentum) | Plain gradient descent, heavy-ball momentum and Nesterov momentum that return the full trajectory, tested on a narrow bowl and Rosenbrock. | 25m |
| 🟡 | [Least squares and ridge regression](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/least-squares-ridge) | Ridge regression through the normal equations with np.linalg.solve, an unpenalized intercept, and multi-target support. | 25m |

</details>

<details>
<summary><b>◎ Classic Machine Learning</b> · 10 exercises</summary>

| | Exercise | What you build | Time |
|---|---|---|---|
| 🟢 | [StandardScaler without leakage](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/standard-scaler) | Fit per-feature mean and std on training data, then transform and invert any batch with those frozen statistics. | 15m |
| 🟡 | [Linear regression by gradient descent](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/linear-regression-gd) | MSE loss and gradient, a batch gradient descent loop with loss history, and the closed-form least-squares answer to check it against. | 25m |
| 🟡 | [Logistic regression with L2](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/logistic-regression) | Stable sigmoid, binary cross-entropy from logits with L2 on the weights only, its gradient, a training loop and predictions. | 30m |
| 🟡 | [Train/test split and stratified k-fold](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/train-test-split-kfold) | A seeded shuffled train/test split and a stratified k-fold generator with no overlap, full coverage and balanced classes. | 25m |
| 🟢 | [Confusion matrix, precision, recall, F1](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/classification-metrics) | Confusion matrix, accuracy, and precision/recall/F1 for binary and macro averaging, returning 0 instead of nan on zero division. | 20m |
| 🟡 | [ROC curve and AUC with ties](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/roc-auc) | ROC curve points from raw scores, trapezoid AUC with correct tie handling, and the rank-based (Mann-Whitney) AUC to cross-check it. | 30m |
| 🔴 | [k-means with k-means++](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/kmeans) | Seeded k-means++ init, vectorized assignment, centroid update with empty-cluster handling, inertia and a tolerance-based stopping rule. | 45m |
| 🟡 | [k-nearest-neighbour classifier](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/knn-classifier) | Vectorized pairwise distances, k-NN majority vote with a deterministic tie break, and optional inverse-distance weighting. | 30m |
| 🟡 | [Gini impurity and the best split](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/decision-stump-gini) | Gini impurity and an exhaustive best-split search over every feature and midpoint threshold, the core step of every decision tree. | 30m |
| 🟡 | [Multinomial naive Bayes for text](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/naive-bayes-text) | Multinomial naive Bayes on a bag-of-words count matrix with Laplace smoothing, scored entirely in log space. | 30m |

</details>

<details>
<summary><b>⧉ Deep Learning From Scratch</b> · 12 exercises</summary>

| | Exercise | What you build | Time |
|---|---|---|---|
| 🔴 | [Scalar autograd engine](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/scalar-autograd) | Build a tiny reverse-mode autodiff engine: a Value class that records operations and backpropagates gradients in topological order. | 45m |
| 🟡 | [Linear layer: forward and backward](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/linear-layer) | Implement the fully connected layer y = xW + b over a batch, and its backward pass that returns dx, dW and db. | 20m |
| 🟡 | [ReLU, GELU and a stable sigmoid](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/activations) | Implement ReLU and GELU with their backward passes, and a sigmoid that never overflows. | 25m |
| 🟡 | [Fused softmax cross-entropy loss](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/softmax-cross-entropy) | Mean cross-entropy over a batch of logits with integer labels, plus its gradient (softmax minus one-hot, divided by N), stable for huge logits. | 25m |
| 🟢 | [Xavier and He weight initialization](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/weight-init) | Initialize weight matrices with Xavier-uniform and He-normal so activations keep a steady scale through deep stacks. | 15m |
| 🟡 | [SGD with momentum and Nesterov](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/sgd-momentum) | A pure, functional SGD optimizer over dicts of parameters, with momentum, Nesterov momentum and L2 weight decay. | 25m |
| 🟡 | [Adam and AdamW](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/adam-optimizer) | A pure Adam optimizer over dicts of parameters, with bias correction and decoupled (AdamW) weight decay. | 30m |
| 🟢 | [Inverted dropout](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/dropout) | Inverted dropout with a seeded rng: random zeroing plus 1/(1-p) rescaling in training, identity in eval, and the matching backward. | 15m |
| 🔴 | [Batch normalization](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/batchnorm) | Batchnorm forward in train mode (batch stats, running-average update) and eval mode (running stats), plus the full train-mode backward. | 40m |
| 🟡 | [Layer normalization](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/layernorm) | LayerNorm forward and backward over the last dimension of a (..., D) tensor, as used in every transformer block. | 30m |
| 🔴 | [Conv2d forward with im2col](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/conv2d-forward) | A batched NCHW conv2d with stride and zero padding, turned into one big matrix multiply with im2col. | 45m |
| 🟡 | [Gradient clipping and warmup + cosine schedule](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/grad-clip-lr-schedule) | Clip a dict of gradients by their global norm, and compute the linear-warmup plus cosine-decay learning rate used to train LLMs. | 25m |

</details>

<details>
<summary><b>◈ Transformers & LLMs</b> · 14 exercises</summary>

| | Exercise | What you build | Time |
|---|---|---|---|
| 🟡 | [Byte-level BPE tokenizer](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/bpe-tokenizer) | Train byte-pair merges on a corpus, then encode and decode text losslessly, including accents, CJK and emoji. | 35m |
| 🟢 | [Sinusoidal position encoding](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/sinusoidal-positions) | Build the original transformer's sin/cos position table, interleaved by column, for any length and any (even odd) model width. | 15m |
| 🟡 | [Rotary position embeddings (RoPE)](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/rope) | Rotate query and key vectors by their positions, Llama style, so attention scores depend only on how far apart two tokens are. | 30m |
| 🟢 | [RMSNorm and SwiGLU feed-forward](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/rmsnorm-swiglu) | Write Llama's RMSNorm, its SwiGLU feed-forward layer, and the pre-norm residual block that joins them. | 20m |
| 🟡 | [Scaled dot-product attention with masks](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/scaled-dot-product-attention) | Batched attention with padding masks, causal masks aligned for KV caches, and fully masked rows that return zeros instead of nan. | 30m |
| 🟡 | [Multi-head attention](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/multi-head-attention) | Project to q, k and v, split into heads, attend in parallel, merge the heads and project out, all without a Python loop over heads. | 30m |
| 🟡 | [KV-cache decoding](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/kv-cache-decoding) | Build the key/value cache that makes LLM generation fast, and prove that cached decoding gives exactly the same outputs as full attention. | 35m |
| 🟡 | [Grouped-query attention (GQA)](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/grouped-query-attention) | Let groups of query heads share key/value heads, the trick that cuts Llama's KV cache by 4-8x, with MHA and MQA as special cases. | 25m |
| 🔴 | [Online-softmax (FlashAttention-style) attention](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/online-softmax-attention) | Compute attention one key block at a time with a running max and running sum, exactly matching naive attention for any block size. | 45m |
| 🟡 | [Sampling: temperature, top-k, top-p](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/sampling-strategies) | Turn next-token logits into a token id the way inference servers do: temperature, top-k, nucleus filtering and inverse-CDF sampling. | 30m |
| 🔴 | [Beam search with length normalization](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/beam-search) | Keep the best few partial outputs at every step, retire hypotheses at EOS, and rank finished ones with length normalization. | 45m |
| 🟢 | [Perplexity with padding](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/perplexity) | Score a causal language model: shift targets by one, skip padding with ignore_index, average over tokens and stay stable for huge logits. | 20m |
| 🟡 | [LoRA adapter: forward, merge, unmerge](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/lora-linear) | Wrap a frozen linear layer with a low-rank adapter, start it as a no-op, and merge or unmerge it for zero-overhead serving. | 25m |
| 🟡 | [Int8 per-channel quantization](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/int8-quantization) | Quantize weights to int8 with one scale per output channel, dequantize them, and run an int8 matmul that accumulates in int32. | 30m |

</details>

<details>
<summary><b>⌕ Retrieval, RAG & Evals</b> · 11 exercises</summary>

| | Exercise | What you build | Time |
|---|---|---|---|
| 🟢 | [Chunk text with overlap](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/chunk-text) | Split a document into fixed-size word windows that overlap, the first step of every RAG pipeline. | 15m |
| 🟡 | [BM25 keyword scoring](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/bm25) | Score documents against a keyword query with Okapi BM25, the sparse half of every hybrid retriever. | 25m |
| 🟢 | [Cosine top-k search](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/cosine-top-k) | Exact nearest-neighbour search by cosine similarity: the brute-force ground truth behind every vector index. | 15m |
| 🟢 | [Reciprocal rank fusion](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/reciprocal-rank-fusion) | Fuse the BM25 and vector-search result lists into one ranking with reciprocal rank fusion. | 15m |
| 🟡 | [Maximal marginal relevance](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/mmr-diversity) | Pick retrieval results that are relevant but not redundant, with greedy maximal marginal relevance. | 25m |
| 🟡 | [Retrieval metrics](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/retrieval-metrics) | Measure a retriever with recall@k, precision@k, MRR and graded nDCG@k over a batch of labelled queries. | 30m |
| 🟢 | [Answer exact match and token F1](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/answer-f1-exact-match) | Grade generated answers the SQuAD way: normalize, then exact match and token F1, best over several gold answers. | 20m |
| 🟡 | [Pack chunks into a token budget](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/context-packing) | Choose retrieved chunks by score to fit an LLM token budget without splitting any, then restore document order. | 20m |
| 🟡 | [Near-duplicate detection with MinHash](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/near-duplicate-detection) | Find near-duplicate documents with word shingles, Jaccard similarity and seeded MinHash signatures. | 35m |
| 🟡 | [Semantic cache with LRU eviction](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/semantic-cache) | Skip repeated LLM calls by returning cached answers for similar query embeddings, with LRU eviction and hit counters. | 30m |
| 🔴 | [IVF vector index](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/ivf-index) | Build an inverted-file vector index: bucket vectors by nearest centroid, search nprobe buckets, return padded top-k. | 45m |

</details>

<details>
<summary><b>⚙ Agents & Tool Use</b> · 11 exercises</summary>

| | Exercise | What you build | Time |
|---|---|---|---|
| 🟡 | [Validate tool-call arguments against a schema](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/tool-schema-validation) | Check a model's tool-call arguments against a JSON-Schema subset and return readable error paths the model can fix. | 25m |
| 🟡 | [Parse tool calls out of raw model text](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/tool-call-parser) | Pull JSON tool calls out of messy model output (fenced blocks or bare objects with chatter around them) and report what failed to parse. | 30m |
| 🟡 | [Tool registry and safe dispatcher](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/tool-dispatcher) | Register tools with a decorator, dispatch calls, and turn unknown tools, bad arguments, crashes and runaway tools into observations. | 30m |
| 🔴 | [A ReAct agent loop](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/react-agent-loop) | Run Thought/Action/Observation turns against a scripted model: parse each reply, call tools, feed back observations, stop at a final answer. | 45m |
| 🟢 | [Retry with exponential backoff and jitter](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/retry-with-backoff) | Retry flaky LLM and tool calls with capped exponential backoff, full jitter, retryable-error filtering and Retry-After hints. | 20m |
| 🟢 | [Token bucket rate limiter](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/token-bucket-rate-limiter) | A token bucket with an injected clock: allow bursts up to capacity, refill at a steady rate, and say how long to wait. | 20m |
| 🔴 | [Conversation memory under a token budget](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/conversation-memory) | Fit a long chat into a token budget: keep the system prompt and the newest turns, summarise the rest, never split a tool call from its results. | 40m |
| 🟡 | [Plan a task graph: levels, cycles, critical path](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/task-dag-planner) | Turn an agent's task plan into parallel execution levels, report dependency cycles with their path, and find the critical path. | 35m |
| 🟡 | [PII redaction guardrail](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/pii-redaction-guardrail) | Replace emails, phone numbers, Luhn-valid card numbers and API keys with numbered placeholders, and restore them afterwards. | 35m |
| 🟢 | [Cost and budget tracker for model calls](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/cost-budget-tracker) | Price model calls from a per-million-token table with cached input, stop calls that would bust the budget, and report spend per model. | 25m |
| 🔴 | [A JSON-RPC 2.0 tool server (MCP-style)](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/jsonrpc-tool-server) | Handle raw JSON-RPC 2.0 for a minimal MCP-style tool server: initialize, tools/list, tools/call, notifications, batches and error codes. | 45m |

</details>

<details>
<summary><b>↻ RL & Alignment</b> · 11 exercises</summary>

| | Exercise | What you build | Time |
|---|---|---|---|
| 🟢 | [Discounted returns with episode boundaries](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/discounted-returns) | Discounted returns for a batch of rollouts: reset at episode ends and bootstrap the cut-off tail with a value estimate. | 15m |
| 🟢 | [Bandits: epsilon-greedy, UCB1 and running means](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/bandit-ucb) | Pick arms with epsilon-greedy and UCB1 and keep incremental value estimates: the explore/exploit core of RL and online A/B tests. | 20m |
| 🟡 | [Policy evaluation and value iteration](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/value-iteration) | Solve a small MDP exactly: evaluate a fixed policy, then run value iteration to get the optimal values and greedy policy. | 30m |
| 🟡 | [Tabular Q-learning and SARSA](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/q-learning) | Write the Q-learning and SARSA updates with terminal handling, then train an agent that finds the shortest path through a gridworld. | 35m |
| 🟡 | [Generalized advantage estimation (GAE)](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/gae) | GAE advantages and value targets over batched rollouts with episode ends and bootstrap values, exactly as PPO computes them. | 30m |
| 🟡 | [REINFORCE with a baseline](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/reinforce-baseline) | The REINFORCE loss for a softmax policy with a mean baseline and normalized advantages, plus its exact gradient with respect to the logits. | 30m |
| 🔴 | [PPO clipped objective](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/ppo-clip-objective) | The full PPO loss over masked tokens: clipped surrogate, clipped value loss, entropy bonus, plus clip fraction and approximate KL stats. | 45m |
| 🟡 | [Reward model loss (Bradley-Terry)](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/reward-model-bradley-terry) | The pairwise Bradley-Terry loss that trains RLHF reward models: stable for any score gap, with gradients and preference accuracy. | 25m |
| 🟡 | [Direct preference optimization (DPO) loss](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/dpo-loss) | The DPO loss from policy and reference log-probs, with beta, label smoothing, implicit rewards and the gradient for the policy log-probs. | 30m |
| 🟡 | [GRPO group advantages and k3 KL](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/grpo-advantages) | Group-relative advantages for GRPO (normalize rewards within each prompt's completions) and the per-token k3 KL penalty to a reference model. | 25m |
| 🟡 | [KL-shaped token rewards for RLHF](https://ralpberry-labs.github.io/ai-engineering-gym/#/ex/kl-shaped-reward) | Turn one reward-model score per completion into per-token PPO rewards: a KL penalty on every real token plus the score on the last one. | 25m |

</details>

<!-- /table -->

## Every command

| Command | What it does |
|---|---|
| `aigym` | Dashboard: level, XP, streak, tracks, heatmap, what to do next |
| `aigym list [-t track] [-d hard] [--todo]` | Browse exercises; 🔒 marks ones whose prerequisites you haven't passed |
| `aigym show <id>` | Read a problem in the terminal |
| `aigym start <id> [--edit]` | Copy the starter into your workspace (and open `$EDITOR`) |
| `aigym check [id\|file] [--watch] [--json]` | Run the checks, with diagnosis, XP and next steps |
| `aigym hint` | Reveal the next hint (2 to 4 per exercise, each costs 2 XP) |
| `aigym notes` / `aigym solution` | Why it matters in production / the reference (after a pass) |
| `aigym next` | The best next exercise: due reviews first, then the next unlocked one |
| `aigym review [id]` | Spaced repetition: rebuild passed exercises from blank |
| `aigym interview [-t track]` | Timed mock interview problem |
| `aigym bench` | Time your solution against the reference |
| `aigym tutor` | Socratic hint from Claude about your failing code |
| `aigym capstone mlp` / `capstone search "query"` | Run real systems made from your own passed code |
| `aigym progress` / `card` / `export` | Stats, SVG progress card, raw JSON |
| `aigym site --serve` | Build and serve the browser gym locally |
| `aigym validate [ids]` | For authors: prove every exercise is sound |
| `aigym doctor` | Check your setup |

### The AI tutor

```bash
pip install "ai-engineering-gym[tutor] @ git+https://github.com/Ralpberry-Labs/ai-engineering-gym"
ant auth login   # or set ANTHROPIC_API_KEY
aigym tutor
```

It uses `claude-opus-5-5` at low effort by default (override with `AIGYM_TUTOR_MODEL`). It sends the problem, your code and the check results, never the reference solution.

## How an exercise works

```text
exercises/<track>/<id>/
  problem.md     the spec: task, shapes, an example, constraints
  starter.py     signatures that raise NotImplementedError
  tests.py       the checks, from a hand-checked example to edge cases and gradient checks
  mutants/*.py   realistic wrong solutions the checks must catch
  hints.md       2 to 4 hints, from a nudge to the key idea
  notes.md       why it matters in real systems (unlocks on pass)
  solution.py    the reference (unlocks on pass)
```

Your code runs in a separate process (or a Web Worker in the browser) with a time limit. Each check reports *what* is wrong: the index and size of the biggest numerical error, a shape mismatch, a `nan` from overflow, an input you mutated, the line of your code that raised.

## Contributing

New exercises are very welcome. Read [AUTHORING.md](AUTHORING.md), copy [`exercises/math/stable-softmax`](exercises/math/stable-softmax), then:

```bash
make check          # unit tests for the gym + validate every exercise
make readme         # refresh the tables above
```

## License

MIT. Use it to learn, teach, run a study group or hire.
