import numpy as np


def beam_search(step_fn, bos_id, eos_id, beam_size, max_len, alpha=0.0):
    """Beam search over a next-token model.

    step_fn(prefixes) takes a list of token lists (each starts with bos_id) and
    returns an array (len(prefixes), V) of next-token log-probabilities.

    Returns a list of (tokens, score), best first. tokens excludes bos_id and
    includes eos_id if the hypothesis finished. score = total log-prob / n**alpha,
    where n = len(tokens).
    """
    beams = [([bos_id], 0.0)]          # (tokens including bos, total log-prob)
    done = []                           # (generated tokens, total log-prob)
    for _ in range(max_len):
        if not beams:
            break
        logp = np.asarray(step_fn([toks for toks, _ in beams]), dtype=float)
        cands = [(total + logp[i, t], i, t)
                 for i, (_, total) in enumerate(beams)
                 for t in range(logp.shape[1])]
        # Best total first; ties go to the earlier beam, then the smaller token id.
        cands.sort(key=lambda c: (-c[0], c[1], c[2]))
        survivors = []
        for total, i, t in cands[:beam_size]:
            toks = beams[i][0] + [t]
            if t == eos_id:
                done.append((toks[1:], total))   # finished: never expanded again
            else:
                survivors.append((toks, total))
        beams = survivors
    done.extend((toks[1:], total) for toks, total in beams)  # hit max_len

    scored = [(toks, total / (len(toks) + 1) ** alpha) for toks, total in done]
    scored.sort(key=lambda h: (-h[1], len(h[0]), h[0]))
    return scored
