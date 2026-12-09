import numpy as np
from aigym.harness import check, close, same_shape


def _naive(x, w, b, S, P):
    N, C, H, W = x.shape
    F, _, KH, KW = w.shape
    xp = np.pad(x, ((0, 0), (0, 0), (P, P), (P, P)))
    Ho, Wo = (H + 2 * P - KH) // S + 1, (W + 2 * P - KW) // S + 1
    out = np.zeros((N, F, Ho, Wo))
    for n in range(N):
        for f in range(F):
            for i in range(Ho):
                for j in range(Wo):
                    out[n, f, i, j] = np.sum(xp[n, :, i * S:i * S + KH, j * S:j * S + KW] * w[f]) + b[f]
    return out


def _rand(seed, N, C, H, W, F, KH, KW):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(N, C, H, W)), rng.normal(size=(F, C, KH, KW)), rng.normal(size=F)


def test_small_example(m):
    """a 2x2 kernel on a 3x3 image, hand-checked"""
    x = np.arange(9.0).reshape(1, 1, 3, 3)
    w = np.array([[[[1.0, 0.0], [0.0, -1.0]]]])
    out = m.conv2d_forward(x, w, np.array([0.5]))
    close(out, np.full((1, 1, 2, 2), -3.5),
          what="conv of arange(9) with [[1,0],[0,-1]] (cross-correlation: do not flip the kernel)")


def test_output_shapes(m):
    """output shape follows (H + 2P - K) // S + 1"""
    cases = [((2, 3, 7, 7), (4, 3, 3, 3), 1, 0, (2, 4, 5, 5)),
             ((1, 2, 8, 6), (5, 2, 3, 2), 2, 1, (1, 5, 4, 4)),
             ((3, 1, 5, 5), (2, 1, 3, 3), 1, 1, (3, 2, 5, 5)),
             ((1, 1, 9, 9), (1, 1, 3, 3), 3, 0, (1, 1, 3, 3))]
    for xs, ws, S, P, want in cases:
        x, w = np.zeros(xs), np.zeros(ws)
        out = m.conv2d_forward(x, w, np.zeros(ws[0]), stride=S, padding=P)
        same_shape(out, want, what=f"conv2d_forward x{xs} w{ws} stride={S} padding={P}")


def test_pointwise_conv(m):
    """a 1x1 conv mixes channels at every pixel like a linear layer"""
    x, w, b = _rand(0, 2, 3, 4, 5, 6, 1, 1)
    out = m.conv2d_forward(x, w, b)
    want = np.einsum("nchw,fc->nfhw", x, w[:, :, 0, 0]) + b[None, :, None, None]
    close(out, want, what="1x1 conv")


def test_im2col_layout(m):
    """im2col rows are patches in (i, j) order, flattened as (c, kh, kw)"""
    x = np.random.default_rng(1).normal(size=(2, 2, 3, 4))
    cols = m.im2col(x, 2, 3)
    same_shape(cols, (2, 2 * 2, 2 * 2 * 3), what="im2col(x, 2, 3) for x (2, 2, 3, 4)")
    close(cols[0, 0], x[0, :, 0:2, 0:3].ravel(), what="cols[0, 0] (patch at output (0, 0))")
    close(cols[1, 1], x[1, :, 0:2, 1:4].ravel(), what="cols[1, 1] (patch at output (0, 1))")
    close(cols[1, 2], x[1, :, 1:3, 0:3].ravel(), what="cols[1, 2] (patch at output (1, 0))")


def test_matches_naive(m):
    """multi-channel, multi-filter conv matches naive loops"""
    x, w, b = _rand(2, 2, 3, 7, 6, 4, 3, 3)
    close(m.conv2d_forward(x, w, b), _naive(x, w, b, 1, 0), what="conv2d (stride 1, no padding)")


def test_same_padding(m):
    """padding=1 with a 3x3 kernel keeps H and W, zeros at the border"""
    x, w, b = _rand(3, 1, 2, 5, 6, 3, 3, 3)
    close(m.conv2d_forward(x, w, b, padding=1), _naive(x, w, b, 1, 1), what="conv2d (stride 1, padding 1)")


def test_stride_and_padding(m):
    """stride 2 with padding 1 and a non-square kernel matches naive loops"""
    x, w, b = _rand(4, 2, 2, 8, 7, 3, 3, 2)
    close(m.conv2d_forward(x, w, b, stride=2, padding=1), _naive(x, w, b, 2, 1),
          what="conv2d (stride 2, padding 1, kernel 3x2)")


def test_inputs_untouched(m):
    """does not modify x, w or b"""
    x, w, b = _rand(5, 1, 2, 5, 5, 2, 3, 3)
    copies = (x.copy(), w.copy(), b.copy())
    m.conv2d_forward(x, w, b, stride=2, padding=2)
    for name, a, c in zip("xwb", (x, w, b), copies):
        check(np.array_equal(a, c), f"conv2d_forward changed {name} in place")
