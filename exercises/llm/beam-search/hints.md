Represent a beam as `(tokens, total)`. Building all candidates as tuples `(total + logp[i, t], i, t)` and sorting with the key `(-total, i, t)` gives the exact tie-break the checks expect.
---
Scan the top `beam_size` candidates once: append EOS ones to a `finished` list (drop the BOS when you store them) and everything else to the next list of beams. The next `step_fn` call only sees the unfinished ones.
---
After the loop, add the leftover active beams to `finished`, divide each total by `len(tokens) ** alpha`, and sort with the key `(-score, len(tokens), tokens)`.
