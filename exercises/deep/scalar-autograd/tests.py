import math
import numpy as np
from aigym.harness import check, close, gradcheck


def _grads(m, fn, xs):
    vs = [m.Value(x) for x in xs]
    out = fn(*vs)
    out.backward()
    return out.data, np.array([v.grad for v in vs])


def test_tiny_graph(m):
    """a * b + 1: forward value and both gradients"""
    a, b = m.Value(2.0), m.Value(-3.0)
    c = a * b + 1
    check(isinstance(c, m.Value), f"a * b + 1 should return a Value, got {type(c).__name__}")
    c.backward()
    close(c.data, -5.0, what="c.data")
    close(c.grad, 1.0, what="c.grad (backward must seed the output with 1)")
    close(a.grad, -3.0, what="a.grad")
    close(b.grad, 2.0, what="b.grad")


def test_number_operands(m):
    """works with plain numbers on either side"""
    x = m.Value(3.0)
    cases = [("x + 1", x + 1, 4.0), ("1 + x", 1 + x, 4.0), ("2 * x", 2 * x, 6.0),
             ("x - 1", x - 1, 2.0), ("1 - x", 1 - x, -2.0), ("x / 2", x / 2, 1.5),
             ("6 / x", 6 / x, 2.0), ("x ** 2", x ** 2, 9.0), ("-x", -x, -3.0),
             ("x.exp()", x.exp(), math.exp(3.0)), ("x.relu()", x.relu(), 3.0)]
    for name, v, want in cases:
        check(isinstance(v, m.Value), f"{name} should return a Value, got {type(v).__name__}")
        close(v.data, want, what=name)


def test_reused_value_accumulates(m):
    """a value used twice gets the sum of both gradients"""
    data, g = _grads(m, lambda x: x * x + x, [3.0])
    close(data, 12.0, what="x*x + x at x=3")
    close(g[0], 7.0, what="d(x*x + x)/dx at x=3 (should be 2x + 1)")
    data, g = _grads(m, lambda a, b: a * b + a * a * b, [2.0, -1.5])
    close(g, np.array([-1.5 + 2 * 2.0 * -1.5, 2.0 + 4.0]), what="grads of a*b + a*a*b")


def test_diamond_graph(m):
    """a shared intermediate node backpropagates exactly once"""
    # h feeds two branches that join again; a naive recursive backward runs h twice.
    def f(x):
        h = x * 2.0 + 1.0
        p = h * h
        q = h.tanh() * 3.0
        return p + q
    data, g = _grads(m, f, [0.3])
    h = 0.3 * 2 + 1
    want = (2 * h + 3 * (1 - math.tanh(h) ** 2)) * 2
    close(g[0], want, what="dout/dx through a shared node h")


def test_unary_grads(m):
    """tanh, exp and relu gradients match the numerical gradient"""
    xs = np.array([0.7, -1.2, 0.4])

    def f(a, b, c):
        return a.tanh() * b.exp() + (c * b).relu() + (b * 0.5).tanh()
    _, g = _grads(m, f, xs)

    def f_num(x):
        a, b, c = x
        return math.tanh(a) * math.exp(b) + max(c * b, 0.0) + math.tanh(0.5 * b)
    gradcheck(f_num, xs, g, what="grads through tanh/exp/relu")


def test_relu_dead_side(m):
    """relu passes no gradient for negative or zero inputs"""
    for x0 in (-2.0, 0.0):
        x = m.Value(x0)
        y = x.relu() * 5.0
        y.backward()
        close(y.data, 0.0, what=f"relu({x0}) * 5")
        close(x.grad, 0.0, what=f"grad of relu at x={x0}")


def test_pow_and_division(m):
    """power and division gradients match the numerical gradient"""
    xs = np.array([1.5, 0.8, 2.0])

    def f(a, b, c):
        return a ** 3 / b + (c ** 0.5) * a - 1 / (b * c)
    _, g = _grads(m, f, xs)

    def f_num(x):
        a, b, c = x
        return a ** 3 / b + c ** 0.5 * a - 1 / (b * c)
    gradcheck(f_num, xs, g, what="grads of a**3/b + sqrt(c)*a - 1/(b*c)")


def test_tiny_neuron(m):
    """a 3-input tanh neuron with a squared loss gets every gradient right"""
    rng = np.random.default_rng(7)
    xs = rng.normal(size=7)   # w0, w1, w2, b, x0, x1, x2

    def f(w0, w1, w2, b, x0, x1, x2):
        y = (w0 * x0 + w1 * x1 + w2 * x2 + b).tanh()
        return (y - 0.5) ** 2
    _, g = _grads(m, f, xs)

    def f_num(v):
        y = math.tanh(v[0] * v[4] + v[1] * v[5] + v[2] * v[6] + v[3])
        return (y - 0.5) ** 2
    gradcheck(f_num, xs, g, what="neuron gradients")
