# Answer exact match and token F1

Retrieval metrics tell you if the right chunk was found. You also need to know
if the final answer is right. For short factual answers, the standard check
(from the SQuAD benchmark, still used by most QA and RAG evals) normalizes
both strings, then reports exact match and token-overlap F1.

## Task

Write three functions in `solution.py`.

**`normalize_answer(s)`** returns the normalized string. Apply these steps in this order:

1. Lowercase.
2. Delete every punctuation character in `string.punctuation` (delete it, don't replace it with a space: `"don't"` becomes `"dont"`).
3. Remove the whole words `a`, `an` and `the`. Only whole words: `"banana"` and `"theory"` stay as they are.
4. Collapse all whitespace: split on whitespace and join with single spaces (no leading or trailing spaces).

**`exact_match(prediction, golds)`** returns `1.0` if the normalized prediction equals the
normalized form of any gold answer, else `0.0`.

**`f1_score(prediction, golds)`** returns the best token F1 over the gold answers. For one gold:

- Tokens are the normalized string split on whitespace.
- `common` = number of shared tokens, counting duplicates (a token shared twice counts twice,
  up to the smaller count on each side).
- If either side has no tokens: F1 is `1.0` if both are empty, else `0.0`.
- If `common == 0`: F1 is `0.0`.
- Otherwise precision $= \text{common}/|\text{pred}|$, recall $= \text{common}/|\text{gold}|$,
  F1 $= 2PR/(P+R)$.

Both `exact_match` and `f1_score` raise `ValueError` if `golds` is empty.

## Example

```python
>>> normalize_answer("The  Eiffel Tower!")
'eiffel tower'
>>> exact_match("eiffel tower", ["The Eiffel Tower", "Tour Eiffel"])
1.0
>>> f1_score("the tall Eiffel tower in Paris", ["Eiffel Tower"])
0.5714285714285715        # P = 2/5, R = 2/2
>>> f1_score("Paris", ["London", "Paris, France"])
0.6666666666666666        # best of 0.0 and 2*1*0.5/1.5
```

## Constraints

- Python stdlib only (`string`, `re`, `collections` are fine).
