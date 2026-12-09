import numpy as np


def im2col(x, KH, KW, stride=1, padding=0):
    """x: (N, C, H, W) -> cols: (N, Ho*Wo, C*KH*KW), rows in (i, j) order, columns in (c, kh, kw) order."""
    N, C, H, W = x.shape
    S, P = stride, padding
    Ho = (H + 2 * P - KH) // S + 1
    Wo = (W + 2 * P - KW) // S + 1
    xp = np.pad(x, ((0, 0), (0, 0), (P, P), (P, P)))
    cols = np.empty((N, C, KH, KW, Ho, Wo), dtype=x.dtype)
    # For each kernel offset (u, v), grab that pixel from every patch at once.
    for u in range(KH):
        for v in range(KW):
            cols[:, :, u, v] = xp[:, :, u:u + S * Ho:S, v:v + S * Wo:S]
    return cols.transpose(0, 4, 5, 1, 2, 3).reshape(N, Ho * Wo, C * KH * KW)


def conv2d_forward(x, w, b, stride=1, padding=0):
    """x: (N, C, H, W), w: (F, C, KH, KW), b: (F,) -> (N, F, Ho, Wo). Cross-correlation."""
    N, C, H, W = x.shape
    F, _, KH, KW = w.shape
    Ho = (H + 2 * padding - KH) // stride + 1
    Wo = (W + 2 * padding - KW) // stride + 1
    cols = im2col(x, KH, KW, stride, padding)           # (N, Ho*Wo, C*KH*KW)
    out = cols @ w[:, :, ::-1, ::-1].reshape(F, -1).T + b                  # (N, Ho*Wo, F)
    return out.transpose(0, 2, 1).reshape(N, F, Ho, Wo)
