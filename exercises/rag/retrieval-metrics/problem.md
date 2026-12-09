# Retrieval metrics

You changed the chunk size, or added BM25, or swapped the embedding model.
Did retrieval get better? You only know if you measure it on a labelled set of
queries. These four metrics are what every retrieval eval reports.

For one query, look only at the top $k$ retrieved ids. A document is relevant if
its grade is above 0. Let $R$ be the number of relevant documents for the query.

- **recall@k** = (relevant docs in the top $k$) / $R$
- **precision@k** = (relevant docs in the top $k$) / $k$. Always divide by $k$, even if fewer than $k$ ids were retrieved.
- **reciprocal rank@k** = $1/\text{rank}$ of the first relevant doc in the top $k$ (rank starts at 1), or 0 if there is none. MRR is its mean.
- **nDCG@k** uses graded relevance $g_i$ (the grade of the doc at rank $i$, 0 if unlabelled):

$$\text{DCG@k} = \sum_{i=1}^{k} \frac{2^{g_i} - 1}{\log_2(i + 1)} \qquad \text{nDCG@k} = \frac{\text{DCG@k}}{\text{IDCG@k}}$$

IDCG@k is the DCG of the best possible ranking: all labelled grades for that query, sorted
high to low, cut to $k$. That includes relevant docs the system never retrieved.

## Task

Write `evaluate(ranked, qrels, k)` in `solution.py`.

- `ranked`: list with one entry per query, each a list of doc ids, best first (no repeats).
- `qrels`: list of the same length, each a dict `{doc_id: grade}` with integer grades `>= 0`.
- Return a dict `{"recall": float, "precision": float, "mrr": float, "ndcg": float}`: each metric
  averaged over the queries.
- Skip queries that have no relevant document (no grade above 0) in all four averages.
  If every query is skipped, return 0.0 for all four.
- Don't modify the inputs.

## Example

```python
>>> ranked = [["d1", "d2", "d3", "d4"], ["a", "b"], ["x"]]
>>> qrels  = [{"d2": 1, "d4": 2, "d9": 1}, {"a": 3}, {}]
>>> evaluate(ranked, qrels, k=3)
{'recall': 0.6667, 'precision': 0.3333, 'mrr': 0.75, 'ndcg': 0.5764}   # rounded
```

Query 1 finds only `d2` in its top 3 (rank 2). Query 2 finds `a` at rank 1.
Query 3 has no relevant docs, so it is skipped.

## Constraints

- Python stdlib + NumPy.
- Ids are any hashable values.
