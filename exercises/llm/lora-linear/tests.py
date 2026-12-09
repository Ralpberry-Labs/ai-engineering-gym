import numpy as np
from aigym.harness import check, close, same_shape


def _layer(m, seed=0, d_in=6, d_out=4, r=2, alpha=8.0, trained=True):
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(d_in, d_out))
    layer = m.LoRALinear(W, r=r, alpha=alpha, seed=seed)
    if trained:  # pretend training moved A and B
        layer.A = rng.normal(size=(d_in, r))
        layer.B = rng.normal(size=(r, d_out))
    return layer, W


def test_starts_as_base_layer(m):
    """B starts at zero, so a fresh adapter changes nothing"""
    layer, W = _layer(m, trained=False)
    same_shape(layer.A, (6, 2), what="A")
    same_shape(layer.B, (2, 4), what="B")
    check(np.any(layer.A != 0), "A should be random, not zeros (if both are zero, B gets no gradient)")
    check(np.all(layer.B == 0), "B must start at exactly zero")
    x = np.random.default_rng(9).normal(size=(3, 6))
    close(layer.forward(x), x @ W, what="output of a fresh LoRA layer")


def test_hand_example(m):
    """forward adds (x A B) * alpha / r"""
    layer = m.LoRALinear(np.eye(2), r=1, alpha=4.0)
    layer.A = np.array([[1.0], [2.0]])
    layer.B = np.array([[0.5, -1.0]])
    x = np.array([[1.0, 1.0]])
    # base [1, 1]; x A = 3; 3 * [0.5, -1] * (4 / 1) = [6, -12]
    close(layer.forward(x), np.array([[7.0, -11.0]]), what="forward (scale is alpha / r)")


def test_batched_forward(m):
    """works on (batch, seq, d_in) inputs"""
    layer, W = _layer(m, 1, r=3, alpha=6.0)
    x = np.random.default_rng(2).normal(size=(2, 5, 6))
    got = layer.forward(x)
    same_shape(got, (2, 5, 4))
    close(got, x @ W + x @ layer.A @ layer.B * 2.0, what="batched forward")
    check(layer.num_trainable() == 6 * 3 + 3 * 4,
          f"num_trainable should be r * (d_in + d_out) = 30, got {layer.num_trainable()}")


def test_merge_keeps_outputs(m):
    """after merge, outputs are unchanged and weight = W + A B * scale"""
    layer, W = _layer(m, 3)
    x = np.random.default_rng(4).normal(size=(5, 6))
    before = layer.forward(x)
    layer.merge()
    close(layer.weight, W + layer.A @ layer.B * 4.0, what="merged weight")
    close(layer.forward(x), before, what="output after merge (don't add the adapter twice)")


def test_merge_twice_then_unmerge(m):
    """merge is idempotent and unmerge restores the base weight"""
    layer, W = _layer(m, 5)
    layer.merge()
    layer.merge()
    close(layer.weight, W + layer.A @ layer.B * 4.0, what="weight after merging twice")
    layer.unmerge()
    close(layer.weight, W, what="weight after unmerge")
    x = np.random.default_rng(6).normal(size=(2, 6))
    close(layer.forward(x), x @ W + x @ layer.A @ layer.B * 4.0, what="output after unmerge")


def test_caller_weight_untouched(m):
    """merging never edits the caller's weight array"""
    rng = np.random.default_rng(7)
    W = rng.normal(size=(6, 4))
    keep = W.copy()
    layer = m.LoRALinear(W, r=2, alpha=2.0)
    layer.B = rng.normal(size=(2, 4))
    layer.merge()
    check(np.array_equal(W, keep), "merge() changed the weight array passed to the constructor; copy it in __init__")
