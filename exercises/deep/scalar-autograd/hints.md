Each operator builds `out = Value(result, (self, other), op)` and attaches a closure `out._backward` that adds `local_derivative * out.grad` to each input's `.grad`. For `+` both local derivatives are 1; for `*` each input gets the *other* input's data.
---
Turn plain numbers into `Value`s at the top of `__add__` and `__mul__`. Then the rest can reuse them: `-a` is `a * -1`, `a - b` is `a + (-b)`, `a / b` is `a * b ** -1`, and the reflected versions (`__radd__`, `__rsub__`, ...) just swap the order.
---
In `backward`, build a topological list with a DFS that appends a node *after* visiting all its `_prev` children. Set `self.grad = 1.0`, then call `_backward()` on the list in reverse. Each node is in the list once, so it runs once, after all its users.
