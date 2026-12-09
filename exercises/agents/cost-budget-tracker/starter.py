class BudgetExceeded(Exception):
    """Raised by CostTracker.check when a call would push spend over the budget."""


class CostTracker:
    def __init__(self, prices, budget_usd):
        raise NotImplementedError

    def cost(self, model, input_tokens, output_tokens, cached_input_tokens=0):
        """USD cost of one call. Cached tokens are a subset of input tokens."""
        raise NotImplementedError

    def check(self, model, input_tokens, output_tokens, cached_input_tokens=0):
        """Raise BudgetExceeded if this estimate would push spend over budget; else return the estimate."""
        raise NotImplementedError

    def record(self, model, input_tokens, output_tokens, cached_input_tokens=0):
        """Add a finished call's usage and return its cost. Never raises BudgetExceeded."""
        raise NotImplementedError

    @property
    def remaining(self):
        raise NotImplementedError

    def report(self):
        """{model: {"calls", "input_tokens", "output_tokens", "cached_input_tokens", "cost"}}"""
        raise NotImplementedError
