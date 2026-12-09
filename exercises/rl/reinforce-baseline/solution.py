import numpy as np


def reinforce_loss(logits, actions, returns, normalize=True, eps=1e-8):
    """REINFORCE loss with a mean baseline. Return (loss float, dlogits (B, K))."""
    z = np.asarray(logits, dtype=np.float64)
    actions = np.asarray(actions)
    G = np.asarray(returns, dtype=np.float64)
    B = z.shape[0]

    adv = G - G.mean()
    if normalize:
        adv = adv / (adv.std() + eps)

    shifted = z - z.max(axis=1, keepdims=True)
    logp = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    rows = np.arange(B)
    loss = -np.mean(adv * logp[rows, actions])

    probs = np.exp(logp)
    onehot = np.zeros_like(z)
    onehot[rows, actions] = 1.0
    dlogits = -(adv / B)[:, None] * (onehot - probs)
    return float(loss), dlogits
