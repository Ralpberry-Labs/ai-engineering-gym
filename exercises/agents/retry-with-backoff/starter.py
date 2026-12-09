def retry(fn, *, sleep, rng, max_attempts=5, base_delay=0.5, max_delay=30.0, retry_on=(Exception,)):
    """Call fn() until it succeeds, retrying `retry_on` errors with capped, fully jittered backoff."""
    raise NotImplementedError
