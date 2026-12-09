from aigym.harness import check, close, raises


class FixedRng:
    def __init__(self, *values):
        self.values, self.i = values, 0

    def random(self):
        v = self.values[self.i % len(self.values)]
        self.i += 1
        return v


class Flaky:
    """Raises the given exceptions in order, then returns `value` forever."""

    def __init__(self, errors, value="ok"):
        self.errors, self.value, self.calls = list(errors), value, 0

    def __call__(self):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return self.value


class RateLimited(Exception):
    def __init__(self, retry_after=None):
        super().__init__("429 Too Many Requests")
        self.retry_after = retry_after


def test_first_try(m):
    """returns at once when the first call works"""
    delays, fn = [], Flaky([], value={"text": "hi"})
    out = m.retry(fn, sleep=delays.append, rng=FixedRng(0.5))
    check(out == {"text": "hi"}, f"return fn()'s value; got {out!r}")
    check(fn.calls == 1 and delays == [], f"expected 1 call and no sleeps, got {fn.calls} calls and sleeps {delays}")


def test_recovers(m):
    """retries until success with growing delays"""
    delays, fn = [], Flaky([TimeoutError("t1"), TimeoutError("t2")])
    out = m.retry(fn, sleep=delays.append, rng=FixedRng(0.5), base_delay=1.0)
    check(out == "ok" and fn.calls == 3, f"expected 'ok' after 3 calls, got {out!r} after {fn.calls}")
    close(delays, [0.5, 1.0], what="delays")


def test_gives_up(m):
    """re-raises the last error after max_attempts, without a final sleep"""
    delays = []
    fn = Flaky([ConnectionError(f"attempt {i}") for i in range(1, 10)])
    try:
        m.retry(fn, sleep=delays.append, rng=FixedRng(0.5), max_attempts=4, base_delay=1.0)
    except ConnectionError as e:
        check(str(e) == "attempt 4", f"re-raise the last error (attempt 4), got {e}")
    else:
        check(False, "expected the final ConnectionError to be raised")
    check(fn.calls == 4, f"expected exactly 4 calls, got {fn.calls}")
    close(delays, [0.5, 1.0, 2.0], what="delays (no sleep after the last failure)")


def test_non_retryable(m):
    """errors outside retry_on are raised immediately"""
    delays, fn = [], Flaky([ValueError("bad request: missing 'model'")])
    raises(ValueError, m.retry, fn, sleep=delays.append, rng=FixedRng(0.5), retry_on=(TimeoutError, ConnectionError),
           msg="a ValueError is not in retry_on, so it must propagate")
    check(fn.calls == 1 and delays == [], f"expected 1 call and no sleeps, got {fn.calls} calls and sleeps {delays}")


def test_delay_cap(m):
    """the exponential delay stops growing at max_delay"""
    delays = []
    fn = Flaky([TimeoutError()] * 5)
    m.retry(fn, sleep=delays.append, rng=FixedRng(0.5), max_attempts=6, base_delay=1.0, max_delay=5.0)
    close(delays, [0.5, 1.0, 2.0, 2.5, 2.5], what="delays with max_delay=5")


def test_full_jitter(m):
    """each delay is a fresh rng.random() times the current cap"""
    delays, rng = [], FixedRng(0.0, 0.25, 0.9)
    m.retry(Flaky([TimeoutError()] * 3), sleep=delays.append, rng=rng, base_delay=1.0)
    close(delays, [0.0, 0.5, 3.6], what="delays for rng values 0.0, 0.25, 0.9")
    check(rng.i == 3, f"expected 3 rng draws, got {rng.i}")


def test_retry_after(m):
    """a retry_after hint replaces the jittered delay, capped at max_delay"""
    delays, rng = [], FixedRng(0.5)
    out = m.retry(Flaky([RateLimited(7), RateLimited(100), RateLimited(None)]), sleep=delays.append, rng=rng,
                  base_delay=1.0, max_delay=30.0)
    check(out == "ok", f"expected 'ok', got {out!r}")
    close(delays, [7.0, 30.0, 2.0], what="delays for retry_after=7, 100, None")
    check(rng.i == 1, f"only the attempt without a hint should draw from rng; drew {rng.i} times")


def test_single_attempt(m):
    """max_attempts=1 means one call and no sleep"""
    delays, fn = [], Flaky([TimeoutError("once")])
    raises(TimeoutError, m.retry, fn, sleep=delays.append, rng=FixedRng(0.5), max_attempts=1)
    check(fn.calls == 1 and delays == [], f"expected 1 call and no sleeps, got {fn.calls} calls and sleeps {delays}")
