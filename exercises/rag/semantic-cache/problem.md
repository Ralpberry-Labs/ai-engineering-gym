# Semantic cache

Users ask the same thing in different words: "How do I reset my password?",
"reset password how?", "forgot my password". An LLM call costs money and
seconds each time. A semantic cache embeds the question and, if a past
question is close enough, returns the stored answer instead of calling the model.

## Task

Write a class `SemanticCache` in `solution.py`.

- `SemanticCache(capacity, threshold=0.9)`: holds at most `capacity` entries.
  Raise `ValueError` if `capacity < 1`. Start with `hits = 0` and `misses = 0` (public int attributes).
- `put(embedding, answer)`: store a new entry (a float array of shape `(D,)` and any answer object).
  It becomes the most recently used entry. If the cache now holds more than `capacity`
  entries, evict the **least recently used** one.
- `get(embedding)`: find the stored entry with the highest cosine similarity to `embedding`.
  - If that similarity is `>= threshold`: it's a hit. Add 1 to `hits`, mark that entry as most
    recently used, and return its answer.
  - Otherwise (including when the cache is empty): it's a miss. Add 1 to `misses` and return `None`.
  - If two entries tie for the highest similarity, use the more recently used one.
- `len(cache)` returns the number of stored entries.

"Used" means stored by `put` or returned by a hit. A zero vector has cosine 0 with everything.
The cache must keep its own copy of each embedding: changing the caller's array after `put`
must not change the cache.

## Example

```python
>>> c = SemanticCache(capacity=2, threshold=0.9)
>>> c.put(np.array([1.0, 0.0]), "answer A")
>>> c.get(np.array([0.98, 0.1]))      # cosine 0.995
'answer A'
>>> c.get(np.array([0.0, 1.0])) is None
True
>>> c.hits, c.misses
(1, 1)
```

## Constraints

- NumPy only. `get` should score all entries with one matrix-vector product, not a Python loop of dot products.
- `capacity` up to 10,000; `D` up to 1,024.
