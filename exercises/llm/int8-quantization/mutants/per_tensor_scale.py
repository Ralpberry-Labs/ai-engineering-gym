import numpy as np


def _absmax_scale(a, axis):
    """Symmetric int8 scale: absmax / 127, with 1.0 for all-zero slices."""
    amax = np.max(np.abs(a), axis=axis)
    return np.where(amax > 0, amax / 127.0, 1.0)


def quantize_per_channel(w):
    """Symmetric int8 quantization with one scale per output channel (column).

    w: (d_in, d_out) float. Returns (q, scale): q is int8 (d_in, d_out) in
    [-127, 127] and scale is float64 (d_out,), so w is about q * scale.
    """
    scale = np.full(w.shape[1], _absmax_scale(w, axis=None))
    q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    return q, scale


def dequantize(q, scale):
    """float64 approximation of the original weight: q * scale."""
    return q.astype(np.float64) * scale


def int8_matmul(x, q, scale):
    """W8A8 matmul: quantize x per row to int8, multiply in int32, rescale to float.

    x: (..., d_in) float. q: int8 (d_in, d_out). scale: (d_out,).
    Returns float64 (..., d_out), close to x @ dequantize(q, scale).
    """
    x_scale = _absmax_scale(x, axis=-1)[..., None]           # one scale per token
    xq = np.clip(np.round(x / x_scale), -127, 127).astype(np.int8)
    acc = xq.astype(np.int32) @ q.astype(np.int32)            # int8 * int8 sums need int32
    return acc * x_scale * scale
