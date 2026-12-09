import inspect


class _Timeout(Exception):
    pass


def _drive(gen, limit):
    """Run a generator tool to completion, allowing at most `limit` yields."""
    steps = 0
    try:
        while True:
            next(gen)
            steps += 1
            if steps >= limit:
                gen.close()  # runs the tool's finally blocks now
                raise _Timeout(f"timeout: exceeded {limit} steps")
    except StopIteration as stop:
        return stop.value


class ToolRegistry:
    def __init__(self, default_max_steps=100):
        self.default_max_steps = default_max_steps
        self._tools = {}

    def register(self, name=None, *, max_steps=None):
        """Decorator: store the function under `name` (default: its __name__) and return it unchanged."""
        def decorator(fn):
            key = name or fn.__name__
            if key in self._tools:
                raise ValueError(f"tool {key!r} is already registered")
            self._tools[key] = (fn, max_steps)
            return fn
        return decorator

    def names(self):
        """Sorted list of registered tool names."""
        return sorted(self._tools)

    def dispatch(self, call):
        """Run {"tool": ..., "args": {...}} and return an observation dict. Never raises."""
        name = call.get("tool")

        def fail(msg):
            return {"tool": name, "ok": False, "error": msg}

        if name not in self._tools:
            return fail(f"unknown tool {name!r}; available: {', '.join(self.names()) or 'none'}")
        fn, max_steps = self._tools[name]
        limit = self.default_max_steps if max_steps is None else max_steps

        args = call.get("args", {})
        if not isinstance(args, dict):
            return fail("bad arguments: args must be an object")
        try:
            inspect.signature(fn).bind(**args)
        except TypeError as e:
            return fail(f"bad arguments: {e}")

        try:
            out = fn(**args)
            if inspect.isgenerator(out):
                out = _drive(out, limit)
        except _Timeout as e:
            return fail(str(e))
        except Exception as e:
            return fail(f"{type(e).__name__}: {e}")
        return {"tool": name, "ok": True, "result": out}
