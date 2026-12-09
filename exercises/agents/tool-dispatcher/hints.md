Store `(fn, max_steps)` per name in a dict. `register` returns an inner `decorator(fn)` that stores the function and returns it, so `@reg.register()` leaves the name bound to the real function.
---
Check the arguments before calling: `inspect.signature(fn).bind(**args)` raises `TypeError` if they don't fit. If you instead catch `TypeError` around the call, a bug inside the tool looks like the model's fault.
---
Drive a generator with a loop around `next(gen)`, counting steps. When `next` raises `StopIteration`, its `.value` is the tool's return value. When the count goes past the limit, call `gen.close()` and report the timeout.
---
Wrap the call and the driving in one `try`, and turn any `Exception` into `f"{type(e).__name__}: {e}"`. Keep the timeout as its own branch so its message stays a timeout.
