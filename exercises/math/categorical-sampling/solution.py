import numpy as np


def sample_inverse_cdf(probs, u):
    """probs: (..., K) nonnegative weights (need not sum to 1). u: (...) in [0, 1).

    Returns int64 indices (...): the smallest k with cdf[k] > u * total.
    """
    cdf = np.cumsum(probs, axis=-1)
    target = np.asarray(u)[..., None] * cdf[..., -1:]
    # Count how many cumulative sums are <= target. Strict '>' for the pick
    # means a zero-weight category (flat step in the cdf) is never chosen.
    idx = np.sum(cdf <= target, axis=-1)
    return np.minimum(idx, probs.shape[-1] - 1).astype(np.int64)


def gumbel_from_uniform(u):
    """Standard Gumbel noise from uniforms in (0, 1): g = -log(-log(u))."""
    return -np.log(-np.log(u))


def sample_gumbel_max(logits, g):
    """logits: (..., K), may contain -inf for masked entries. g: Gumbel noise, same shape.

    Returns int64 indices (...): argmax(logits + g) along the last axis.
    """
    return np.argmax(logits + g, axis=-1).astype(np.int64)
