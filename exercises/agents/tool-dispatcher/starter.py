import inspect


class ToolRegistry:
    def __init__(self, default_max_steps=100):
        raise NotImplementedError

    def register(self, name=None, *, max_steps=None):
        """Decorator: store the function under `name` (default: its __name__) and return it unchanged."""
        raise NotImplementedError

    def names(self):
        """Sorted list of registered tool names."""
        raise NotImplementedError

    def dispatch(self, call):
        """Run {"tool": ..., "args": {...}} and return an observation dict. Never raises."""
        raise NotImplementedError
