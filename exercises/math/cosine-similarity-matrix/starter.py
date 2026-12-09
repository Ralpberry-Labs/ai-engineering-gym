import numpy as np


def normalize(x, axis=-1, eps=1e-12):
    """Scale vectors along `axis` to unit L2 length. All-zero vectors stay zero."""
    raise NotImplementedError


def cosine_similarity(a, b, eps=1e-12):
    """a: (..., n, d), b: (..., m, d) -> (..., n, m) cosine similarities.

    A pair that involves an all-zero vector has similarity 0.
    """
    raise NotImplementedError
