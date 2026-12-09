import numpy as np


def token_nll(logits, targets, ignore_index=-100):
    """Negative log-likelihood of each target token.

    logits: (B, T, V) float. targets: (B, T) int.
    Returns (B, T) float: -log softmax(logits)[target], and 0.0 where
    targets == ignore_index.
    """
    raise NotImplementedError


def perplexity(logits, input_ids, ignore_index=-100):
    """Perplexity of a causal LM on input_ids.

    logits: (B, T, V), the model's output for input_ids (B, T). Position t
    predicts input_ids[:, t + 1]. Tokens equal to ignore_index are skipped.
    Returns exp(mean NLL over all counted tokens in the batch) as a float.
    Raises ValueError if no token is counted.
    """
    raise NotImplementedError
