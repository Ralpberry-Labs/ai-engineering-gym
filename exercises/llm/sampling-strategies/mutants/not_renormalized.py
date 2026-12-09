import numpy as np


def top_k_filter(logits, k):
    """Keep logits >= the k-th largest in each row (ties kept); set the rest to -inf.

    logits: (B, V). k >= V keeps everything. Returns a new array.
    """
    V = logits.shape[-1]
    if k >= V:
        return logits.copy()
    kth = np.sort(logits, axis=-1)[:, V - k][:, None]
    return np.where(logits >= kth, logits, -np.inf)


def top_p_filter(logits, p):
    """Nucleus filter: keep the smallest set of most likely tokens whose probability sums to >= p.

    A token is kept if the probability mass of the tokens ranked above it is < p,
    so the top token is always kept. logits: (B, V). Returns a new array.
    """
    z = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(z)
    probs /= probs.sum(axis=-1, keepdims=True)
    order = np.argsort(-probs, axis=-1, kind="stable")
    sorted_p = np.take_along_axis(probs, order, axis=-1)
    mass_before = np.cumsum(sorted_p, axis=-1) - sorted_p
    keep_sorted = mass_before < p
    keep = np.zeros_like(keep_sorted)
    np.put_along_axis(keep, order, keep_sorted, axis=-1)
    return np.where(keep, logits, -np.inf)


def sample(logits, u, temperature=1.0, top_k=None, top_p=None):
    """Pick one token id per row of logits (B, V) using uniform draws u (B,).

    Order: temperature, then top-k, then top-p, then inverse-CDF sampling:
    return the first index whose cumulative probability exceeds u.
    temperature == 0 means greedy (argmax, lowest index on ties).
    """
    if temperature == 0:
        return np.argmax(logits, axis=-1)
    x = logits / temperature
    if top_k is not None:
        x = top_k_filter(x, top_k)
    if top_p is not None:
        x = top_p_filter(x, top_p)
    raw = logits / temperature
    probs = np.exp(raw - raw.max(axis=-1, keepdims=True))
    probs = probs / probs.sum(axis=-1, keepdims=True)
    probs = np.where(np.isfinite(x), probs, 0.0)
    cdf = np.cumsum(probs, axis=-1)
    target = np.asarray(u)[:, None]
    return np.sum(cdf <= target, axis=-1)
