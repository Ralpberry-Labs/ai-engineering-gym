import numpy as np


def normalize(x, axis=-1, eps=1e-12):
    """Scale vectors along `axis` to unit L2 length. All-zero vectors stay zero."""
    norm = np.sqrt(np.sum(x * x, axis=axis, keepdims=True))
    return x / np.maximum(norm, eps)


def cosine_similarity(a, b, eps=1e-12):
    """a: (..., n, d), b: (..., m, d) -> (..., n, m) cosine similarities.

    A pair that involves an all-zero vector has similarity 0.
    """
    an = normalize(a, axis=-1, eps=eps)
    bn = normalize(b, axis=-1, eps=eps)
    # Swap only the last two axes so leading batch dims line up.
    return an @ np.swapaxes(bn, -1, -2)
