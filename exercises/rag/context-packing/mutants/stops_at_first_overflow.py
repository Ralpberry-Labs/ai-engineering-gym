import numpy as np


def pack_context(chunks: list[str], scores, budget: int, count_tokens) -> list[int]:
    """Indices of the chunks to put in the prompt, in document order."""
    if budget <= 0 or not chunks:
        return []
    s = np.asarray(scores, dtype=float)
    # stable sort on -score: best first, equal scores keep document order
    order = np.argsort(-s, kind="stable")
    left = budget
    chosen = []
    for i in order:
        cost = count_tokens(chunks[i])  # one tokenizer call per chunk
        if cost <= left:
            chosen.append(int(i))
            left -= cost
            if left == 0:
                break
        else:
            break
    return sorted(chosen)
