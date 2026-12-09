import numpy as np


def token_nll(logits, targets, ignore_index=-100):
    """Negative log-likelihood of each target token.

    logits: (B, T, V) float. targets: (B, T) int.
    Returns (B, T) float: -log softmax(logits)[target], and 0.0 where
    targets == ignore_index.
    """
    z = logits - logits.max(axis=-1, keepdims=True)
    log_probs = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    valid = targets != ignore_index
    safe = np.where(valid, targets, 0)          # never index with ignore_index
    picked = np.take_along_axis(log_probs, safe[..., None], axis=-1)[..., 0]
    return np.where(valid, -picked, 0.0)


def perplexity(logits, input_ids, ignore_index=-100):
    """Perplexity of a causal LM on input_ids.

    logits: (B, T, V), the model's output for input_ids (B, T). Position t
    predicts input_ids[:, t + 1]. Tokens equal to ignore_index are skipped.
    Returns exp(mean NLL over all counted tokens in the batch) as a float.
    Raises ValueError if no token is counted.
    """
    targets = input_ids[:, 1:]
    nll = token_nll(logits[:, :-1], targets, ignore_index)
    n = np.count_nonzero(targets != ignore_index)
    if n == 0:
        raise ValueError("no tokens to score")
    per_seq = nll.sum(axis=1) / np.maximum((targets != ignore_index).sum(axis=1), 1)
    return float(np.exp(per_seq.mean()))
