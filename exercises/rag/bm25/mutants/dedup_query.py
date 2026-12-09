import math
from collections import Counter

import numpy as np


class BM25:
    """Okapi BM25 over a fixed corpus of tokenized documents."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n = len(docs)
        self.tf = [Counter(d) for d in docs]
        self.lengths = np.array([len(d) for d in docs], dtype=float)
        self.avgdl = float(self.lengths.mean()) if self.n else 0.0
        df = Counter()
        for counts in self.tf:
            df.update(counts.keys())  # each document counts once per term
        self.idf = {t: math.log(1 + (self.n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        if self.avgdl > 0:
            self.norm = k1 * (1 - b + b * self.lengths / self.avgdl)
        else:
            self.norm = np.full(self.n, k1 * (1 - b))

    def scores(self, query: list[str]) -> np.ndarray:
        """BM25 score of every document for `query`, shape (len(docs),)."""
        out = np.zeros(self.n)
        for q in set(query):
            idf = self.idf.get(q)
            if idf is None:
                continue
            f = np.array([counts.get(q, 0) for counts in self.tf], dtype=float)
            out += idf * f * (self.k1 + 1) / (f + self.norm)
        return out
