import numpy as np
from aigym.harness import check, close, same_shape


def _rms(x, w, eps):
    return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps) * w


def _silu(z):
    return z / (1 + np.exp(-np.clip(z, -500, 500)))


def _ffn(x, g, u, d):
    return (_silu(x @ g) * (x @ u)) @ d


def _weights(rng, D, H):
    return (rng.normal(size=(D, H)) / np.sqrt(D), rng.normal(size=(D, H)) / np.sqrt(D),
            rng.normal(size=(H, D)) / np.sqrt(H))


def test_rms_norm_hand(m):
    """rms_norm([3, 4]) divides by the root mean square, 3.5355"""
    got = m.rms_norm(np.array([3.0, 4.0]), np.ones(2), eps=0.0)
    close(got, np.array([3.0, 4.0]) / np.sqrt(12.5), what="rms_norm([3, 4])")


def test_rms_norm_batch(m):
    """normalizes the last axis of a (2, 3, 8) batch and applies the weight"""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 3, 8)) * 4 + 1
    w = rng.normal(size=8)
    got = m.rms_norm(x, w, eps=1e-6)
    same_shape(got, x.shape)
    close(got, _rms(x, w, 1e-6), what="rms_norm on (2, 3, 8)")


def test_rms_norm_keeps_the_mean(m):
    """RMSNorm does not subtract the mean (it is not LayerNorm)"""
    got = m.rms_norm(np.full((2, 4), 5.0), np.array([1.0, 2.0, 3.0, 4.0]), eps=0.0)
    close(got, np.tile([1.0, 2.0, 3.0, 4.0], (2, 1)),
          what="rms_norm of a constant row (LayerNorm would give zeros)")


def test_rms_norm_eps_inside_sqrt(m):
    """eps goes inside the square root, so tiny and zero inputs stay finite"""
    x = np.array([[1e-4, -1e-4, 1e-4, -1e-4], [0.0, 0.0, 0.0, 0.0]])
    close(m.rms_norm(x, np.ones(4), eps=1e-6), _rms(x, np.ones(4), 1e-6),
          what="rms_norm of tiny values with eps=1e-6")


def test_swiglu_hand(m):
    """swiglu_ffn on a 2 -> 2 -> 2 example"""
    x = np.array([[1.0, -2.0]])
    g = np.array([[1.0, 0.0], [0.0, 1.0]])
    u = np.array([[2.0, 0.0], [0.0, 3.0]])
    d = np.eye(2)
    # gate = [1, -2] -> silu = [0.731059, -0.238406]; up = [2, -6]
    want = np.array([[0.7310586 * 2.0, -0.2384058 * -6.0]])
    close(m.swiglu_ffn(x, g, u, d), want, rtol=1e-6, what="swiglu_ffn (silu goes on the gate branch)")


def test_swiglu_random(m):
    """matches a reference on (2, 5, 8) inputs with hidden size 16"""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2, 5, 8))
    W = _weights(rng, 8, 16)
    got = m.swiglu_ffn(x, *W)
    same_shape(got, (2, 5, 8))
    close(got, _ffn(x, *W), what="swiglu_ffn output")
    big = np.array([[-1000.0, 1000.0]])
    out = m.swiglu_ffn(big, np.eye(2), np.eye(2), np.eye(2))
    close(out, np.array([[0.0, 1e6]]), what="swiglu_ffn with gate pre-activations of +-1000")


def test_mlp_block(m):
    """pre-norm residual block x + ffn(rms_norm(x))"""
    rng = np.random.default_rng(2)
    x = rng.normal(size=(3, 4, 8)) * 2
    nw = 1 + 0.1 * rng.normal(size=8)
    W = _weights(rng, 8, 24)
    got = m.mlp_block(x, nw, *W, eps=1e-5)
    close(got, x + _ffn(_rms(x, nw, 1e-5), *W), what="mlp_block output")
    check(not np.allclose(got, x), "the block should change x")
