import numpy as np


class BM25:
    """Okapi BM25 over a fixed corpus of tokenized documents."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        raise NotImplementedError

    def scores(self, query: list[str]) -> np.ndarray:
        """BM25 score of every document for `query`, shape (len(docs),)."""
        raise NotImplementedError
