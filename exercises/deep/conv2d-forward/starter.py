import numpy as np


def im2col(x, KH, KW, stride=1, padding=0):
    """x: (N, C, H, W) -> cols: (N, Ho*Wo, C*KH*KW), rows in (i, j) order, columns in (c, kh, kw) order."""
    raise NotImplementedError


def conv2d_forward(x, w, b, stride=1, padding=0):
    """x: (N, C, H, W), w: (F, C, KH, KW), b: (F,) -> (N, F, Ho, Wo). Cross-correlation."""
    raise NotImplementedError
