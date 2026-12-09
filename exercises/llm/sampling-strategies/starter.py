import numpy as np


def top_k_filter(logits, k):
    """Keep logits >= the k-th largest in each row (ties kept); set the rest to -inf.

    logits: (B, V). k >= V keeps everything. Returns a new array.
    """
    raise NotImplementedError


def top_p_filter(logits, p):
    """Nucleus filter: keep the smallest set of most likely tokens whose probability sums to >= p.

    A token is kept if the probability mass of the tokens ranked above it is < p,
    so the top token is always kept. logits: (B, V). Returns a new array.
    """
    raise NotImplementedError


def sample(logits, u, temperature=1.0, top_k=None, top_p=None):
    """Pick one token id per row of logits (B, V) using uniform draws u (B,).

    Order: temperature, then top-k, then top-p, then inverse-CDF sampling:
    return the first index whose cumulative probability exceeds u.
    temperature == 0 means greedy (argmax, lowest index on ties).
    """
    raise NotImplementedError
