import numpy as np


def _sq_dists(x, c):
    """(N, C) squared L2 distances between rows of x and rows of c."""
    diff = x[:, None, :] - c[None, :, :]
    return np.einsum("ncd,ncd->nc", diff, diff)


class IVFIndex:
    """Inverted-file index: vectors bucketed by nearest centroid, searched by inner product."""

    def __init__(self, centroids: np.ndarray):
        self.centroids = np.array(centroids, dtype=float)  # own copy
        n_lists, dim = self.centroids.shape
        self._lists = [[] for _ in range(n_lists)]          # ids per list
        self._data = np.zeros((0, dim))                     # row i = vector with id i

    def add(self, vectors: np.ndarray) -> np.ndarray:
        """Assign ids and buckets to new vectors; return their ids, int64 (N,)."""
        x = np.asarray(vectors, dtype=float)
        start = len(self._data)
        ids = np.arange(start, start + len(x), dtype=np.int64)
        nearest = np.argmin(_sq_dists(x, self.centroids), axis=1)  # first index on ties
        for i, c in zip(ids, nearest):
            self._lists[c].append(int(i))
        self._data = np.vstack([self._data, x])
        return ids

    def list_ids(self, c: int) -> np.ndarray:
        """Ids stored in list c, in insertion order."""
        return np.array(self._lists[c], dtype=np.int64)

    def search(self, queries: np.ndarray, k: int, nprobe: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Top-k ids and inner-product scores, both (Q, k), padded with -1 / -inf."""
        if nprobe < 1:
            raise ValueError("nprobe must be at least 1")
        q = np.asarray(queries, dtype=float)
        probe = np.argsort(_sq_dists(q, self.centroids), axis=1, kind="stable")[:, :nprobe]
        out_ids = np.full((len(q), k), -1, dtype=np.int64)
        out_scores = np.full((len(q), k), -np.inf)
        for row in range(len(q)):
            cand = np.array([i for c in probe[row] for i in self._lists[c]], dtype=np.int64)
            if len(cand) == 0:
                continue
            scores = self._data[cand] @ q[row]
            order = np.lexsort((cand, -scores))[:k]  # score desc, then id asc
            out_ids[row, :len(order)] = cand[order]
            out_scores[row, :len(order)] = scores[order]
        filled = int(np.max(np.sum(out_ids >= 0, axis=1), initial=0))
        return out_ids[:, :filled], out_scores[:, :filled]
