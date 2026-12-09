# Retry with exponential backoff and jitter

Model APIs fail all the time: `429 Too Many Requests`, `529 Overloaded`, timeouts, dropped connections.
Almost all of these succeed if you wait and try again. How you wait matters. If a thousand clients all retry
after exactly one second, they hit the server together again. **Full jitter** fixes that: each client sleeps a
random time between 0 and an exponentially growing cap.

## Task

Write `retry(fn, *, sleep, rng, max_attempts=5, base_delay=0.5, max_delay=30.0, retry_on=(Exception,))`.

- Call `fn()` (no arguments). If it returns, return its value.
- If it raises an exception that is an instance of something in `retry_on`, retry. Any other exception propagates at once.
- Call `fn` at most `max_attempts` times. If the last attempt fails, re-raise that last exception.
- Before attempt number `k + 1` (after failure number `k`, counting from 0), call `sleep(delay)` with

$$\text{delay} = u \cdot \min(\text{max\_delay},\ \text{base\_delay} \cdot 2^{k}), \qquad u = \texttt{rng.random()}$$

- Draw a fresh `rng.random()` for each delay.
- **Retry-After.** If the exception has an attribute `retry_after` that is not `None`, the server told you how long to wait.
  Use `min(retry_after, max_delay)` as the delay and do not draw from `rng`.
- Never sleep after the final failure: there is nothing left to wait for.

`sleep` and `rng` are passed in so the checks can record the delays. In production you'd pass `time.sleep` and `random.Random()`.

## Example

```python
>>> calls = iter([TimeoutError("t1"), TimeoutError("t2"), "ok"])
>>> def flaky():
...     x = next(calls)
...     if isinstance(x, Exception):
...         raise x
...     return x
>>> delays = []
>>> rng = FixedRng(0.5)                      # rng.random() always returns 0.5
>>> retry(flaky, sleep=delays.append, rng=rng, base_delay=1.0)
'ok'
>>> delays                                   # 0.5 * 1, 0.5 * 2
[0.5, 1.0]
```

## Constraints

- Standard library only. Do not import `time` or `random`; use the `sleep` and `rng` you are given.
- `max_attempts` is at least 1.
