import numpy as np


def quantize_per_channel(w):
    """Symmetric int8 quantization with one scale per output channel (column).

    w: (d_in, d_out) float. Returns (q, scale): q is int8 (d_in, d_out) in
    [-127, 127] and scale is float64 (d_out,), so w is about q * scale.
    """
    raise NotImplementedError


def dequantize(q, scale):
    """float64 approximation of the original weight: q * scale."""
    raise NotImplementedError


def int8_matmul(x, q, scale):
    """W8A8 matmul: quantize x per row to int8, multiply in int32, rescale to float.

    x: (..., d_in) float. q: int8 (d_in, d_out). scale: (d_out,).
    Returns float64 (..., d_out), close to x @ dequantize(q, scale).
    """
    raise NotImplementedError
