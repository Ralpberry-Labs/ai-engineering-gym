Check `p` first and raise `ValueError` outside `[0, 1)`. Then handle `train=False` before touching `rng`: just return `x, None`.
---
`keep = rng.random(x.shape) >= p` is `True` with probability `1 - p`. Dividing that boolean array by `1 - p` gives the scaled float mask in one line.
---
The backward of `out = x * mask` is `dout * mask`. Use the same scaled mask, not the 0/1 pattern, or the gradient will be too small by `1 - p`.
