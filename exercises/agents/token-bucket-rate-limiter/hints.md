Store `tokens` and `last` (the time of the last update). Every public method first calls a private `_refill()` that adds `(now - last) * rate`, caps at `capacity`, and sets `last = now`.
---
Updating `last` matters: if you forget it, every call earns the whole elapsed time again and the limiter lets everything through.
---
`wait_time(n)` is the missing tokens divided by the rate: `max(0, (n - tokens) / rate)`. If the clock went backwards (`now < last`), skip the refill and leave `last` alone.
