# Cost and budget tracker for model calls

An agent that loops can spend real money fast. Every production agent has a budget per task or per user, and
checks it **before** each call, using an estimate. After the call it records what was actually used.

Providers price tokens per million, with different prices for input, output and **cached input** (prompt-cache hits,
usually about a tenth of the input price). The cached tokens are part of the input count: a call with
`input_tokens=10_000, cached_input_tokens=8_000` paid the full price for 2,000 tokens and the cached price for 8,000.

## Task

`BudgetExceeded` is given in the starter. Write `CostTracker(prices, budget_usd)`.

`prices` maps a model name to `{"input": float, "output": float}` and optionally `"cached_input": float`,
all in USD per 1,000,000 tokens. A model without `"cached_input"` charges cached tokens at the normal input price.

- **`cost(model, input_tokens, output_tokens, cached_input_tokens=0)`** returns the USD cost of one call:

$$\frac{(\text{input} - \text{cached}) \cdot p_\text{in} + \text{cached} \cdot p_\text{cached} + \text{output} \cdot p_\text{out}}{10^6}$$

  Raise `ValueError` for an unknown model, or if `cached_input_tokens` is negative or more than `input_tokens`.
- **`check(model, input_tokens, output_tokens, cached_input_tokens=0)`** is called before a call with estimates.
  If `spent + cost > budget`, raise `BudgetExceeded`. Spending exactly the budget is allowed. Otherwise return the estimated cost.
  `check` never changes `spent`.
- **`record(model, input_tokens, output_tokens, cached_input_tokens=0)`** adds a finished call's real usage and returns its cost.
  It never raises `BudgetExceeded`: the money is already spent, and you need the record most when you went over.
- **`spent`**: total USD recorded so far. **`remaining`**: `budget - spent`, but never below `0.0`.
- **`report()`** returns `{model: {"calls", "input_tokens", "output_tokens", "cached_input_tokens", "cost"}}` with totals
  for each model that has at least one recorded call.

## Example

```python
>>> t = CostTracker({"big": {"input": 3.0, "output": 15.0, "cached_input": 0.30}}, budget_usd=1.00)
>>> t.cost("big", 10_000, 1_000, cached_input_tokens=8_000)   # (2000*3 + 8000*0.3 + 1000*15) / 1e6
0.0234
>>> t.check("big", 100_000, 20_000)       # estimate: 0.30 + 0.30
0.6
>>> t.record("big", 100_000, 20_000)
0.6
>>> t.check("big", 100_000, 20_000)
BudgetExceeded: estimated $0.6000 would bring spend to $1.2000, over the $1.0000 budget
```

## Constraints

- Standard library only. Compare money with `>`; the checks use amounts that are exact enough in floating point.
