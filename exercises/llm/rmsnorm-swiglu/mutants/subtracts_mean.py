import numpy as np


def rms_norm(x, weight, eps=1e-6):
    """RMSNorm over the last axis: x / sqrt(mean(x**2) + eps) * weight.

    x: (..., D). weight: (D,). Returns the same shape as x.
    """
    x = x - np.mean(x, axis=-1, keepdims=True)
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(ms + eps) * weight


def silu(z):
    """z * sigmoid(z), written with tanh so large |z| never overflows."""
    return z * 0.5 * (1.0 + np.tanh(0.5 * z))


def swiglu_ffn(x, w_gate, w_up, w_down):
    """Llama feed-forward: (silu(x @ w_gate) * (x @ w_up)) @ w_down.

    x: (..., D). w_gate, w_up: (D, H). w_down: (H, D). Returns (..., D).
    """
    return (silu(x @ w_gate) * (x @ w_up)) @ w_down


def mlp_block(x, norm_weight, w_gate, w_up, w_down, eps=1e-6):
    """Pre-norm residual block: x + swiglu_ffn(rms_norm(x))."""
    return x + swiglu_ffn(rms_norm(x, norm_weight, eps), w_gate, w_up, w_down)
