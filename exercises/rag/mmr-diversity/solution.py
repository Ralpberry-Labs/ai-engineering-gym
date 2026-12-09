import numpy as np


def _unit(x):
    """Scale vectors along the last axis to length 1; zero vectors stay zero."""
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, n, out=np.zeros_like(x, dtype=float), where=n > 0)


def mmr(query: np.ndarray, docs: np.ndarray, k: int, lambda_: float = 0.5) -> list[int]:
    """Pick k diverse, relevant rows of `docs` by maximal marginal relevance."""
    X = _unit(np.asarray(docs, dtype=float))
    q = _unit(np.asarray(query, dtype=float))
    n = len(X)
    rel = X @ q
    max_sim = np.zeros(n)          # max similarity to anything selected so far
    taken = np.zeros(n, dtype=bool)
    picked = []
    for step in range(min(max(k, 0), n)):
        if step == 0:
            score = rel.copy()
        else:
            score = lambda_ * rel - (1 - lambda_) * max_sim
        score[taken] = -np.inf
        i = int(np.argmax(score))  # argmax returns the lowest index on ties
        picked.append(i)
        taken[i] = True
        sim_i = X @ X[i]
        max_sim = sim_i if step == 0 else np.maximum(max_sim, sim_i)
    return picked
