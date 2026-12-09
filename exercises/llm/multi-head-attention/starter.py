import numpy as np


def split_heads(x, n_heads):
    """(B, T, D) -> (B, n_heads, T, D // n_heads). Head h owns features h*dh:(h+1)*dh."""
    raise NotImplementedError


def merge_heads(x):
    """(B, H, T, dh) -> (B, T, H * dh), the inverse of split_heads."""
    raise NotImplementedError


def multi_head_attention(x, w_q, w_k, w_v, w_o, n_heads, mask=None, causal=False):
    """Self-attention with n_heads heads.

    x: (B, T, D). w_q, w_k, w_v, w_o: (D, D). mask: bool, broadcastable to
    (B, n_heads, T, T), True = may attend. Returns (B, T, D).
    """
    raise NotImplementedError
