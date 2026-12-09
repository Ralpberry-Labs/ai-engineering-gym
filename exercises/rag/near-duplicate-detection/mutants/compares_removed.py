import zlib

import numpy as np

P = 2**31 - 1


def shingles(text: str, n: int = 3) -> set[str]:
    """Set of n-word shingles of the lowercased text."""
    words = text.lower().split()
    if not words:
        return set()
    if len(words) < n:
        return {" ".join(words)}
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def jaccard(a: set, b: set) -> float:
    """|a & b| / |a | b|; 1.0 for two empty sets."""
    union = len(a | b)
    if union == 0:
        return 1.0
    return len(a & b) / union


def minhash_signature(shingle_set: set[str], num_perm: int = 128, seed: int = 0) -> np.ndarray:
    """MinHash signature (int64, shape (num_perm,)) with the hash family from the problem."""
    rng = np.random.default_rng(seed)
    a = rng.integers(1, P, size=num_perm, dtype=np.int64)
    b = rng.integers(0, P, size=num_perm, dtype=np.int64)
    if not shingle_set:
        return np.full(num_perm, P, dtype=np.int64)
    h = np.array([zlib.crc32(s.encode("utf-8")) % P for s in shingle_set], dtype=np.int64)
    # (num_perm, num_shingles) table of hashes; a * h < 2**62 so int64 never overflows
    hashed = (a[:, None] * h[None, :] + b[:, None]) % P
    return hashed.min(axis=1)


def dedupe(docs: list[str], threshold: float = 0.8, n: int = 3) -> list[int]:
    """Indices of documents to keep; drop any doc too similar to an already kept one."""
    kept, kept_sets = [], []
    for i, doc in enumerate(docs):
        s = shingles(doc, n)
        dup = any(jaccard(s, k) >= threshold for k in kept_sets)
        kept_sets.append(s)
        if dup:
            continue
        kept.append(i)
    return kept
