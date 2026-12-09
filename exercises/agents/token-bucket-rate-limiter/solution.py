class TokenBucket:
    def __init__(self, capacity, refill_rate, clock):
        self.capacity = float(capacity)
        self.rate = float(refill_rate)
        self.clock = clock
        self.tokens = self.capacity
        self.last = clock()

    def _refill(self):
        now = self.clock()
        elapsed = now - self.last
        if elapsed > 0:  # ignore a clock that went backwards
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
            self.last = now

    def _check(self, n):
        if n <= 0 or n > self.capacity:
            raise ValueError(f"n must be in (0, {self.capacity:g}], got {n}")

    def available(self):
        """Current token count after refilling."""
        self._refill()
        return self.tokens

    def try_acquire(self, n=1):
        """Take n tokens and return True, or change nothing and return False."""
        self._check(n)
        self._refill()
        if self.tokens >= n:
            self.tokens -= n
            return True
        return False

    def wait_time(self, n=1):
        """Seconds from now until n tokens are available (0.0 if they already are)."""
        self._check(n)
        self._refill()
        return max(0.0, (n - self.tokens) / self.rate)
