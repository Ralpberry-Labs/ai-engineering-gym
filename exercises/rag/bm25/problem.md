# BM25 keyword scoring

Vector search misses exact strings: error codes, product SKUs, rare names.
BM25 catches them. It is the default ranking in Elasticsearch, OpenSearch and
Lucene, and the "sparse" half of almost every hybrid retriever.

For a query $Q$ and a document $D$ of length $|D|$ tokens:

$$\text{score}(D, Q) = \sum_{q \in Q} \text{idf}(q)\cdot\frac{f(q, D)\,(k_1 + 1)}{f(q, D) + k_1\left(1 - b + b\,\frac{|D|}{\text{avgdl}}\right)}$$

- $f(q, D)$ is how many times term $q$ appears in $D$.
- avgdl is the mean document length over the corpus.
- $N$ is the number of documents and $\text{df}(q)$ is how many documents contain $q$ at least once.
- Use the Lucene idf, which is never negative:

$$\text{idf}(q) = \ln\left(1 + \frac{N - \text{df}(q) + 0.5}{\text{df}(q) + 0.5}\right)$$

## Task

Write a class `BM25` in `solution.py`:

- `BM25(docs, k1=1.5, b=0.75)`: `docs` is a list of already tokenized documents (`list[list[str]]`).
  Precompute everything that does not depend on the query here.
- `scores(query)`: `query` is a `list[str]`. Return a float NumPy array of shape `(len(docs),)`,
  one score per document, in the original document order.

Rules:

- Every token in `query` counts, so a repeated query term adds its contribution again.
- A query term that appears in no document contributes 0.
- An empty query gives all zeros. An empty document scores 0.
- If every document is empty (avgdl is 0), all scores are 0. Don't divide by zero.
- Don't modify `docs`.

## Example

```python
>>> docs = [["the", "cat", "sat"], ["the", "dog", "sat", "down"], ["cat", "cat", "cat"]]
>>> bm = BM25(docs)
>>> bm.scores(["cat"]).round(4)
array([0.4922, 0.    , 0.8034])
>>> bm.scores(["zebra"])
array([0., 0., 0.])
```

## Constraints

- Python stdlib + NumPy. No `rank_bm25`.
- `scores` will be called many times per index: do the counting once in `__init__`.
