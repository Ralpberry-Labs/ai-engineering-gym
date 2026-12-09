Work with the gap `x = r_chosen - r_rejected - margin`. The per-pair loss is `-log(sigmoid(x)) = log(1 + exp(-x))`, and `np.logaddexp(0, -x)` computes that without overflow.
---
The derivative of `log(1 + exp(-x))` is `-sigmoid(-x)`. Divide by `B` for the mean. The chosen score moves `x` up and the rejected score moves it down, so their gradients are opposite.
---
A stable sigmoid only ever exponentiates a non-positive number: with `e = exp(-|x|)`, use `1 / (1 + e)` where `x >= 0` and `e / (1 + e)` where `x < 0`. Accuracy uses a strict `>` on the raw scores.
