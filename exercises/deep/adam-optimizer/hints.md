Read `t = state["t"] + 1` at the top, and use that `t` everywhere. At `t = 1`, `1 - beta1 ** t = 0.1`, which is what scales the tiny first moment back up.
---
Build three new dicts (`new_params`, `new_m`, `new_v`) in one loop, and return `new_params, {"t": t, "m": new_m, "v": new_v}`. Never write into `state["m"][k]`.
---
Weight decay stays out of `m` and `v`: `p - lr * (m_hat / (np.sqrt(v_hat) + eps) + weight_decay * p)`.
