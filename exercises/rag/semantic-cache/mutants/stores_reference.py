import numpy as np


def _unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else np.zeros_like(v)  # always a new array


class SemanticCache:
    """LRU cache keyed by embedding similarity instead of exact match."""

    def __init__(self, capacity: int, threshold: float = 0.9):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity
        self.threshold = threshold
        self.hits = 0
        self.misses = 0
        self._vecs = []     # unit vectors, least recently used first
        self._answers = []

    def put(self, embedding: np.ndarray, answer) -> None:
        """Store an entry as most recently used; evict the LRU entry if over capacity."""
        self._vecs.append(embedding)
        embedding /= max(np.linalg.norm(embedding), 1e-12)
        self._answers.append(answer)
        if len(self._vecs) > self.capacity:
            self._vecs.pop(0)
            self._answers.pop(0)

    def get(self, embedding: np.ndarray):
        """Answer of the most similar entry if cosine >= threshold, else None."""
        if not self._vecs:
            self.misses += 1
            return None
        sims = np.stack(self._vecs) @ _unit(embedding)
        best = len(sims) - 1 - int(np.argmax(sims[::-1]))  # ties -> most recently used
        if sims[best] >= self.threshold:
            self.hits += 1
            # move the entry to the most-recently-used end
            self._vecs.append(self._vecs.pop(best))
            self._answers.append(self._answers.pop(best))
            return self._answers[-1]
        self.misses += 1
        return None

    def __len__(self) -> int:
        return len(self._vecs)
