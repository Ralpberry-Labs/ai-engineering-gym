class TokenBucket:
    def __init__(self, capacity, refill_rate, clock):
        raise NotImplementedError

    def available(self):
        """Current token count after refilling."""
        raise NotImplementedError

    def try_acquire(self, n=1):
        """Take n tokens and return True, or change nothing and return False."""
        raise NotImplementedError

    def wait_time(self, n=1):
        """Seconds from now until n tokens are available (0.0 if they already are)."""
        raise NotImplementedError
