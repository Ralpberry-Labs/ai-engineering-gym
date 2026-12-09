class BudgetExceeded(Exception):
    """Raised by CostTracker.check when a call would push spend over the budget."""


class CostTracker:
    def __init__(self, prices, budget_usd):
        self.prices = prices
        self.budget = float(budget_usd)
        self.spent = 0.0
        self._usage = {}

    def cost(self, model, input_tokens, output_tokens, cached_input_tokens=0):
        """USD cost of one call. Cached tokens are a subset of input tokens."""
        if model not in self.prices:
            raise ValueError(f"unknown model {model!r}")
        if not 0 <= cached_input_tokens <= input_tokens:
            raise ValueError("cached_input_tokens must be between 0 and input_tokens")
        p = self.prices[model]
        cached_price = p.get("cached_input", p["input"])
        usd = ((input_tokens - cached_input_tokens) * p["input"]
               + cached_input_tokens * cached_price
               + output_tokens * p["output"])
        return usd / 1_000_000

    def check(self, model, input_tokens, output_tokens, cached_input_tokens=0):
        """Raise BudgetExceeded if this estimate would push spend over budget; else return the estimate."""
        c = self.cost(model, input_tokens, output_tokens, cached_input_tokens)
        if self.spent + c >= self.budget:
            raise BudgetExceeded(f"estimated ${c:.4f} would bring spend to ${self.spent + c:.4f}, "
                                 f"over the ${self.budget:.4f} budget")
        return c

    def record(self, model, input_tokens, output_tokens, cached_input_tokens=0):
        """Add a finished call's usage and return its cost. Never raises BudgetExceeded."""
        c = self.cost(model, input_tokens, output_tokens, cached_input_tokens)
        self.spent += c
        u = self._usage.setdefault(model, {"calls": 0, "input_tokens": 0, "output_tokens": 0,
                                           "cached_input_tokens": 0, "cost": 0.0})
        u["calls"] += 1
        u["input_tokens"] += input_tokens
        u["output_tokens"] += output_tokens
        u["cached_input_tokens"] += cached_input_tokens
        u["cost"] += c
        return c

    @property
    def remaining(self):
        return max(0.0, self.budget - self.spent)

    def report(self):
        """{model: {"calls", "input_tokens", "output_tokens", "cached_input_tokens", "cost"}}"""
        return {model: dict(u) for model, u in self._usage.items()}
