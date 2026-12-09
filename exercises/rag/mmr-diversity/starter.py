import numpy as np


def mmr(query: np.ndarray, docs: np.ndarray, k: int, lambda_: float = 0.5) -> list[int]:
    """Pick k diverse, relevant rows of `docs` by maximal marginal relevance."""
    raise NotImplementedError
