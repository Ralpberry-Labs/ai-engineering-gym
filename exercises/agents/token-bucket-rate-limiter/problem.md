# Token bucket rate limiter

Model providers limit you in requests per minute and tokens per minute. Go over and you get `429` errors,
retries, and a slower system overall. The fix is to limit yourself first, on the client.

A **token bucket** holds up to `capacity` tokens and starts full. Tokens drip back in at `refill_rate` per second,
never above `capacity`. A request that costs `n` tokens may go only if `n` tokens are in the bucket, and it takes them out.
This allows short bursts (up to `capacity`) while holding the long-run rate to `refill_rate`.

## Task

Write a class `TokenBucket(capacity, refill_rate, clock)`.

- `clock()` returns the current time in seconds as a float. The checks pass a fake clock they move by hand.
- The bucket starts full, at the time `clock()` returns in the constructor.

Methods (each one first adds the tokens earned since the last update, capped at `capacity`):

- `available()` returns the current number of tokens (a float).
- `try_acquire(n=1)`: if at least `n` tokens are there, remove `n` and return `True`. Otherwise change nothing and return `False`.
- `wait_time(n=1)` returns how many seconds from now until `n` tokens are available: `0.0` if they are available already.
  It does not remove tokens.

`try_acquire` and `wait_time` raise `ValueError` if `n <= 0` or `n > capacity`: such a request can never succeed, and
waiting for it would hang forever.

If the clock ever goes backwards (it happens with wall clocks after NTP corrections), add no tokens and keep going.

## Example

```python
>>> clock = FakeClock(100.0)
>>> b = TokenBucket(capacity=10, refill_rate=2, clock=clock)
>>> b.try_acquire(7)
True
>>> b.available()
3.0
>>> b.try_acquire(5)
False
>>> b.wait_time(5)        # need 2 more tokens at 2 per second
1.0
>>> clock.t += 1.0
>>> b.try_acquire(5)
True
```

## Constraints

- Standard library only. Never call `time` yourself: always use `clock`.
- Tokens are fractional: half a second at rate 1 earns 0.5 tokens.
