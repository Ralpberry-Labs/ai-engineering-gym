def evaluate(ranked: list[list], qrels: list[dict], k: int) -> dict:
    """Mean recall@k, precision@k, MRR@k and nDCG@k over the queries."""
    raise NotImplementedError
