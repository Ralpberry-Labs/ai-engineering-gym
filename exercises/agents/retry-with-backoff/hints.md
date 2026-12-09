Loop `for attempt in range(max_attempts)`, `return fn()` inside a `try`, and catch only `retry_on`: `except retry_on as e:` accepts a tuple of exception classes, and everything else propagates on its own.
---
On the last attempt, re-raise with a bare `raise` before computing any delay. That keeps the original traceback and avoids a pointless sleep.
---
The delay is `rng.random() * min(max_delay, base_delay * 2 ** attempt)`. Cap first, then jitter. Read `getattr(e, "retry_after", None)` first and skip the rng when the server gave a hint.
