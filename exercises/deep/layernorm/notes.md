## Why this matters

- **Every transformer block has two of these.** GPT-2 and most modern LLMs use pre-norm: `x + attn(ln1(x))`, then `x + mlp(ln2(x))`, plus a final norm before the output head.
- **No batch dependence** means no running statistics, no train/eval difference and no trouble with variable sequence lengths or a batch of one at inference.
- **eps placement is a real porting bug.** Frameworks agree on `sqrt(var + eps)`, but values of eps differ (1e-5 vs 1e-6 vs 1e-12 in BERT). Loading weights with the wrong eps or formula gives small but real accuracy drops.
- LayerNorm is memory-bound, not compute-bound, which is why fused LayerNorm kernels (Apex, Triton) give real speedups.

## Going further

- Write RMSNorm (used by Llama and most recent LLMs): no mean subtraction and no beta, $\text{out} = \gamma\, x / \sqrt{\text{mean}(x^2) + \epsilon}$. Derive its backward.
- Do the statistics in float32 even when `x` is float16, as mixed-precision training does.
- Try QK-norm: applying LayerNorm or RMSNorm to queries and keys before attention, which stabilizes training at large scale.
