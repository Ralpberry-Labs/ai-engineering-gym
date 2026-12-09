import numpy as np
from aigym.harness import check, close, same_shape, unchanged, gradcheck


def _ref_loss(pc, pr, rc, rr, beta, ls=0.0):
    z = beta * ((pc - pr) - (rc - rr))
    ls_pos = -np.logaddexp(0.0, -z)
    ls_neg = -np.logaddexp(0.0, z)
    return np.mean(-(1 - ls) * ls_pos - ls * ls_neg)


def _batch(seed, B=8):
    rng = np.random.default_rng(seed)
    rc, rr = rng.uniform(-80, -20, B), rng.uniform(-80, -20, B)
    pc, pr = rc + rng.normal(0, 3, B), rr + rng.normal(0, 3, B)
    return pc, pr, rc, rr


def test_policy_equals_reference(m):
    """an untrained policy (= reference) has loss log 2 and zero rewards"""
    pc, pr, _, _ = _batch(0, 4)
    out = m.dpo_loss(pc, pr, pc, pr, beta=0.1)
    check(isinstance(out, dict), f"return a dict, got {type(out).__name__}")
    close(out["loss"], np.log(2.0), what="loss")
    close(out["chosen_rewards"], np.zeros(4), what="chosen_rewards")
    close(out["rejected_rewards"], np.zeros(4), what="rejected_rewards")


def test_small_example(m):
    """one pair by hand: z = 1"""
    out = m.dpo_loss(np.array([-10.0]), np.array([-12.0]), np.array([-11.0]), np.array([-11.0]), beta=0.5)
    close(out["loss"], np.log1p(np.exp(-1.0)), what="loss")
    close(out["chosen_rewards"], np.array([0.5]), what="chosen_rewards")
    close(out["rejected_rewards"], np.array([-0.5]), what="rejected_rewards")


def test_random_batch(m):
    """loss and implicit rewards match the reference"""
    pc, pr, rc, rr = _batch(1, 16)
    out = m.dpo_loss(pc, pr, rc, rr, beta=0.2)
    close(out["loss"], _ref_loss(pc, pr, rc, rr, 0.2), what="loss")
    same_shape(out["chosen_rewards"], (16,), what="chosen_rewards")
    close(out["chosen_rewards"], 0.2 * (pc - rc), what="chosen_rewards")
    close(out["rejected_rewards"], 0.2 * (pr - rr), what="rejected_rewards")


def test_label_smoothing(m):
    """label smoothing mixes in the flipped-label loss"""
    pc, pr, rc, rr = _batch(2, 10)
    out = m.dpo_loss(pc, pr, rc, rr, beta=0.3, label_smoothing=0.1)
    close(out["loss"], _ref_loss(pc, pr, rc, rr, 0.3, 0.1), what="loss with label_smoothing=0.1")


def test_gradients(m):
    """grad_chosen and grad_rejected match the numerical gradient"""
    pc, pr, rc, rr = _batch(3, 5)
    for ls in (0.0, 0.2):
        out = m.dpo_loss(pc, pr, rc, rr, beta=0.25, label_smoothing=ls)
        gradcheck(lambda x: _ref_loss(x, pr, rc, rr, 0.25, ls), pc, out["grad_chosen"],
                  what=f"grad_chosen (label_smoothing={ls})")
        gradcheck(lambda x: _ref_loss(pc, x, rc, rr, 0.25, ls), pr, out["grad_rejected"],
                  what=f"grad_rejected (label_smoothing={ls})")


def test_far_from_reference(m):
    """stays finite when the policy has moved thousands of nats"""
    pc = np.array([-5.0, -9000.0])
    pr = np.array([-9000.0, -5.0])
    rc = rr = np.array([-50.0, -50.0])
    out = m.dpo_loss(pc, pr, rc, rr, beta=1.0)
    close(out["loss"], 8995.0 / 2, what="loss (second pair is wrong by z = -8995)")
    close(out["grad_chosen"], np.array([0.0, -0.5]), what="grad_chosen")


def test_inputs_untouched(m):
    """does not modify any log-prob array"""
    unchanged(lambda *a: m.dpo_loss(*a, beta=0.1), *_batch(4, 3))
