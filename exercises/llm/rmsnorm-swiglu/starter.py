import numpy as np


def rms_norm(x, weight, eps=1e-6):
    """RMSNorm over the last axis: x / sqrt(mean(x**2) + eps) * weight.

    x: (..., D). weight: (D,). Returns the same shape as x.
    """
    raise NotImplementedError


def swiglu_ffn(x, w_gate, w_up, w_down):
    """Llama feed-forward: (silu(x @ w_gate) * (x @ w_up)) @ w_down.

    x: (..., D). w_gate, w_up: (D, H). w_down: (H, D). Returns (..., D).
    """
    raise NotImplementedError


def mlp_block(x, norm_weight, w_gate, w_up, w_down, eps=1e-6):
    """Pre-norm residual block: x + swiglu_ffn(rms_norm(x))."""
    raise NotImplementedError
