import numpy as np


def shingles(text: str, n: int = 3) -> set[str]:
    """Set of n-word shingles of the lowercased text."""
    raise NotImplementedError


def jaccard(a: set, b: set) -> float:
    """|a & b| / |a | b|; 1.0 for two empty sets."""
    raise NotImplementedError


def minhash_signature(shingle_set: set[str], num_perm: int = 128, seed: int = 0) -> np.ndarray:
    """MinHash signature (int64, shape (num_perm,)) with the hash family from the problem."""
    raise NotImplementedError


def dedupe(docs: list[str], threshold: float = 0.8, n: int = 3) -> list[int]:
    """Indices of documents to keep; drop any doc too similar to an already kept one."""
    raise NotImplementedError
