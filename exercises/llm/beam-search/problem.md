# Beam search with length normalization

Greedy decoding takes the single best token at each step. It can walk into a dead end: a token that looks good now may lead only to bad continuations. **Beam search** keeps the best `beam_size` partial outputs (beams) at every step instead of one. Translation, speech recognition and many structured-output systems use it.

Scores are sums of log-probabilities. Longer outputs collect more negative terms, so raw scores favour short answers. **Length normalization** divides by $n^\alpha$, where $n$ is the number of generated tokens:

$$\text{score} = \frac{\sum_{i=1}^{n} \log p(y_i \mid y_{<i})}{n^{\alpha}}$$

## Task

Write `beam_search(step_fn, bos_id, eos_id, beam_size, max_len, alpha=0.0)` in `solution.py`.

`step_fn(prefixes)` takes a list of token lists (each starting with `bos_id`) and returns a NumPy array of shape `(len(prefixes), V)` holding next-token log-probabilities. Call it **once per step** with all active beams.

Start with one beam `[bos_id]` with total 0. Then repeat up to `max_len` times:

1. Call `step_fn` on the active beams. Every (beam, token) pair is a candidate with total = beam total + log-prob.
2. Keep the `beam_size` candidates with the highest totals. On exact ties prefer the earlier beam, then the smaller token id.
3. A kept candidate whose token is `eos_id` is **finished**: store it and never expand it again. The others are the new active beams.
4. Stop early if no active beams are left.

Beams still active after `max_len` steps are finished as they are (no EOS).

Return a list of `(tokens, score)` for all finished hypotheses, best score first. `tokens` is a list of ints without `bos_id`, ending with `eos_id` if the hypothesis emitted it. `score = total / len(tokens) ** alpha`. Sort ties by shorter `tokens` first, then by smaller `tokens`.

## Example

```python
# After BOS: token 2 has p=0.6, token 3 has p=0.4.
# After 2: EOS or 3, each 0.5.   After 3: EOS with p=1.
beam_search(step, bos_id=0, eos_id=1, beam_size=1, max_len=5)[0]   # ([2, 1], log 0.3)  greedy
beam_search(step, bos_id=0, eos_id=1, beam_size=2, max_len=5)[0]   # ([3, 1], log 0.4)  better
```

## Constraints

- NumPy and the standard library only.
- Rank candidates by raw totals; apply length normalization only to the final finished list.
