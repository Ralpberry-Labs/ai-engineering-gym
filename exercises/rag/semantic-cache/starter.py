import numpy as np


class SemanticCache:
    """LRU cache keyed by embedding similarity instead of exact match."""

    def __init__(self, capacity: int, threshold: float = 0.9):
        raise NotImplementedError

    def put(self, embedding: np.ndarray, answer) -> None:
        """Store an entry as most recently used; evict the LRU entry if over capacity."""
        raise NotImplementedError

    def get(self, embedding: np.ndarray):
        """Answer of the most similar entry if cosine >= threshold, else None."""
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError
