import numpy as np


def sample_inverse_cdf(probs, u):
    """probs: (..., K) nonnegative weights (need not sum to 1). u: (...) in [0, 1).

    Returns int64 indices (...): the smallest k with cdf[k] > u * total.
    """
    raise NotImplementedError


def gumbel_from_uniform(u):
    """Standard Gumbel noise from uniforms in (0, 1): g = -log(-log(u))."""
    raise NotImplementedError


def sample_gumbel_max(logits, g):
    """logits: (..., K), may contain -inf for masked entries. g: Gumbel noise, same shape.

    Returns int64 indices (...): argmax(logits + g) along the last axis.
    """
    raise NotImplementedError
