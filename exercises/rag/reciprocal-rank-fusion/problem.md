# Reciprocal rank fusion

A hybrid retriever gets one ranked list from BM25 and another from vector
search. Their scores live on different scales (BM25 might say 14.2, cosine
says 0.83), so you can't just add them. Reciprocal rank fusion (RRF) ignores
the scores and uses only the positions:

$$\text{RRF}(d) = \sum_{r \in \text{rankings}} \frac{1}{k + \text{rank}_r(d)}$$

$\text{rank}_r(d)$ is the 1-based position of $d$ in ranking $r$ (the top result has rank 1).
A ranking that doesn't contain $d$ adds nothing. $k = 60$ is the usual constant;
it stops the very top positions from dominating.

## Task

Write `rrf(rankings, k=60)` in `solution.py`.

- `rankings`: a list of ranked lists of document ids, best first. Ids are any hashable
  values (ints, strings). Lists can have different lengths and can be empty.
- Return a list of `(doc_id, score)` tuples, one per distinct id, sorted by score, highest first.
- Break exact score ties by first appearance: the id met first when reading `rankings[0]`
  from the top, then `rankings[1]`, and so on, comes first.
- If an id appears more than once inside the same ranking, only its first (best) position counts.
- No rankings, or only empty ones, returns `[]`. Don't modify the input lists.

## Example

```python
>>> rrf([["a", "b", "c"], ["c", "a"]], k=60)
[('a', 0.03252247488101534), ('c', 0.032266458495966696), ('b', 0.016129032258064516)]
```

`a` gets $1/61 + 1/62$, `c` gets $1/63 + 1/61$, `b` gets only $1/62$.

## Constraints

- Python stdlib only.
- Must be linear in the total length of the rankings (no nested scans over all ids).
