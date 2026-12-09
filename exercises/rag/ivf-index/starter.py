import numpy as np


class IVFIndex:
    """Inverted-file index: vectors bucketed by nearest centroid, searched by inner product."""

    def __init__(self, centroids: np.ndarray):
        raise NotImplementedError

    def add(self, vectors: np.ndarray) -> np.ndarray:
        """Assign ids and buckets to new vectors; return their ids, int64 (N,)."""
        raise NotImplementedError

    def list_ids(self, c: int) -> np.ndarray:
        """Ids stored in list c, in insertion order."""
        raise NotImplementedError

    def search(self, queries: np.ndarray, k: int, nprobe: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Top-k ids and inner-product scores, both (Q, k), padded with -1 / -inf."""
        raise NotImplementedError
