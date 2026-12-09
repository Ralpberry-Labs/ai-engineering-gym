import numpy as np


def beam_search(step_fn, bos_id, eos_id, beam_size, max_len, alpha=0.0):
    """Beam search over a next-token model.

    step_fn(prefixes) takes a list of token lists (each starts with bos_id) and
    returns an array (len(prefixes), V) of next-token log-probabilities.

    Returns a list of (tokens, score), best first. tokens excludes bos_id and
    includes eos_id if the hypothesis finished. score = total log-prob / n**alpha,
    where n = len(tokens).
    """
    raise NotImplementedError
