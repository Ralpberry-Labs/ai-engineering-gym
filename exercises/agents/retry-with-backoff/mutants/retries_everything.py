def retry(fn, *, sleep, rng, max_attempts=5, base_delay=0.5, max_delay=30.0, retry_on=(Exception,)):
    """Call fn() until it succeeds, retrying `retry_on` errors with capped, fully jittered backoff."""
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as e:
            if attempt == max_attempts - 1:
                raise
            hint = getattr(e, "retry_after", None)
            if hint is not None:
                delay = min(float(hint), max_delay)
            else:
                delay = rng.random() * min(max_delay, base_delay * 2 ** attempt)
            sleep(delay)
