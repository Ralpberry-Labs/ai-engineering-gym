from aigym.harness import check, close, raises


class FakeClock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def test_starts_full_and_drains(m):
    """starts full, allows a burst of capacity, then refuses"""
    b = m.TokenBucket(5, 1.0, FakeClock(50.0))
    got = [b.try_acquire() for _ in range(6)]
    check(got == [True] * 5 + [False], f"5 requests should pass and the 6th fail; got {got}")
    close(b.available(), 0.0, what="tokens left")


def test_refills_over_time(m):
    """tokens come back at refill_rate per second"""
    clock = FakeClock(0.0)
    b = m.TokenBucket(5, 1.0, clock)
    b.try_acquire(5)
    clock.t = 2.5
    close(b.available(), 2.5, what="tokens after 2.5 s at 1/s")
    check(b.try_acquire(2) is True, "2 of 2.5 tokens should be allowed")
    check(b.try_acquire(1) is False, "only 0.5 tokens left; acquiring 1 should fail")


def test_capped_at_capacity(m):
    """an idle bucket never holds more than capacity"""
    clock = FakeClock(0.0)
    b = m.TokenBucket(4, 2.0, clock)
    b.try_acquire(3)
    clock.t = 1000.0
    close(b.available(), 4.0, what="tokens after a long idle time")
    check(b.try_acquire(4) is True and b.try_acquire(1) is False,
          "after idling, only a burst of `capacity` should pass")


def test_failed_acquire_changes_nothing(m):
    """a refused request does not take any tokens"""
    clock = FakeClock(0.0)
    b = m.TokenBucket(10, 1.0, clock)
    b.try_acquire(7)
    check(b.try_acquire(4) is False, "4 tokens requested with 3 available should fail")
    close(b.available(), 3.0, what="tokens after a refused request")


def test_wait_time(m):
    """wait_time counts the tokens already there"""
    clock = FakeClock(100.0)
    b = m.TokenBucket(10, 2.0, clock)
    b.try_acquire(7)
    close(b.wait_time(5), 1.0, what="wait_time(5) with 3 tokens at 2/s")
    close(b.wait_time(3), 0.0, what="wait_time(3) with 3 tokens")
    close(b.available(), 3.0, what="wait_time must not take tokens")
    clock.t += 1.0
    check(b.try_acquire(5) is True, "after waiting the reported time, the request must pass")


def test_tokens_per_minute(m):
    """works as an LLM tokens-per-minute limiter"""
    clock = FakeClock(0.0)
    tpm = m.TokenBucket(90_000, 90_000 / 60, clock)
    check(tpm.try_acquire(60_000), "first 60k-token request should pass")
    check(not tpm.try_acquire(60_000), "second 60k-token request should wait")
    close(tpm.wait_time(60_000), 20.0, what="seconds until 60k tokens (30k there, 1.5k/s)")


def test_impossible_requests_raise(m):
    """n above capacity, zero or negative raises ValueError"""
    b = m.TokenBucket(10, 1.0, FakeClock())
    raises(ValueError, b.try_acquire, 11, msg="try_acquire(11) on a bucket of 10 can never succeed: raise ValueError")
    raises(ValueError, b.wait_time, 11, msg="wait_time(11) on a bucket of 10 would wait forever: raise ValueError")
    raises(ValueError, b.try_acquire, 0, msg="try_acquire(0) should raise ValueError")
    raises(ValueError, b.wait_time, -1, msg="wait_time(-1) should raise ValueError")


def test_no_double_refill(m):
    """asking twice at the same time does not earn tokens twice"""
    clock = FakeClock(0.0)
    b = m.TokenBucket(10, 1.0, clock)
    b.try_acquire(10)
    clock.t = 1.0
    got = [round(b.available(), 9) for _ in range(3)]
    check(got == [1.0, 1.0, 1.0], f"available() at the same instant should not change: {got}")
    check(b.try_acquire(1) and not b.try_acquire(1), "only one token was earned in one second")


def test_clock_going_backwards(m):
    """a backwards clock jump adds and removes nothing"""
    clock = FakeClock(10.0)
    b = m.TokenBucket(10, 1.0, clock)
    b.try_acquire(6)
    clock.t = 5.0
    close(b.available(), 4.0, what="tokens after the clock jumped back 5 s")
    clock.t = 11.0
    close(b.available(), 5.0, what="tokens 1 s after the last good reading")
