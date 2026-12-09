import math


def _dcg(grades):
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(grades))


def evaluate(ranked: list[list], qrels: list[dict], k: int) -> dict:
    """Mean recall@k, precision@k, MRR@k and nDCG@k over the queries."""
    totals = {"recall": 0.0, "precision": 0.0, "mrr": 0.0, "ndcg": 0.0}
    used = 0
    for docs, rel in zip(ranked, qrels):
        n_rel = sum(1 for g in rel.values() if g > 0)
        if n_rel == 0:
            continue  # nothing to find: the query says nothing about the system
        used += 1
        top = docs[:k]
        hits = [rel.get(d, 0) > 0 for d in top]
        totals["recall"] += sum(hits) / n_rel
        totals["precision"] += sum(hits) / k
        first = next((i for i, h in enumerate(hits) if h), None)
        totals["mrr"] += 0.0 if first is None else 1.0 / (first + 1)
        ideal = sorted((rel.get(d, 0) for d in top), reverse=True)
        totals["ndcg"] += _dcg([rel.get(d, 0) for d in top]) / _dcg(ideal)
    if used == 0:
        return {name: 0.0 for name in totals}
    return {name: value / used for name, value in totals.items()}
