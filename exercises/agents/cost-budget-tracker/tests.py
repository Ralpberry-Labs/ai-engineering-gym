from aigym.harness import check, close, raises

PRICES = {
    "big": {"input": 3.0, "output": 15.0, "cached_input": 0.30},
    "small": {"input": 0.25, "output": 1.25},
}


def test_cost_basic(m):
    """prices input and output tokens per million"""
    t = m.CostTracker(PRICES, 10.0)
    close(t.cost("big", 1_000, 500), 0.0105, what="big, 1k in / 500 out")
    close(t.cost("small", 2_000_000, 400_000), 1.0, what="small, 2M in / 400k out")
    close(t.cost("big", 0, 0), 0.0, what="an empty call")


def test_cached_input(m):
    """cached tokens are part of the input and get the cached price"""
    t = m.CostTracker(PRICES, 10.0)
    close(t.cost("big", 10_000, 0, cached_input_tokens=8_000), 0.0084, what="10k input of which 8k cached")
    close(t.cost("big", 10_000, 1_000, cached_input_tokens=10_000), 0.018, what="fully cached input")


def test_cached_price_fallback(m):
    """a model without a cached price charges cached tokens at the input price"""
    t = m.CostTracker(PRICES, 10.0)
    close(t.cost("small", 10_000, 0, cached_input_tokens=8_000), 0.0025, what="small, 8k of 10k cached")


def test_bad_inputs(m):
    """unknown models and impossible cache counts raise ValueError"""
    t = m.CostTracker(PRICES, 10.0)
    raises(ValueError, t.cost, "gpt-imaginary", 10, 10, msg="an unknown model must raise ValueError")
    raises(ValueError, t.cost, "big", 100, 10, cached_input_tokens=200,
           msg="more cached tokens than input tokens must raise ValueError")
    raises(ValueError, t.record, "nope", 1, 1, msg="record with an unknown model must raise ValueError")


def test_check_before_call(m):
    """check uses spend so far plus the estimate, and does not spend"""
    t = m.CostTracker(PRICES, 1.0)
    close(t.check("big", 100_000, 20_000), 0.6, what="check returns the estimate")
    close(t.spent, 0.0, what="spent after check (check must not spend)")
    t.record("big", 100_000, 20_000)
    raises(m.BudgetExceeded, t.check, "big", 100_000, 20_000,
           msg="0.6 spent + 0.6 estimated > 1.0 budget: raise BudgetExceeded")
    close(t.spent, 0.6, what="spent after a refused check")
    close(t.check("small", 1_000_000, 0), 0.25, what="a cheaper call still fits")


def test_exact_budget_is_allowed(m):
    """reaching the budget exactly is fine; going one token over is not"""
    t = m.CostTracker({"m": {"input": 2.0, "output": 2.0}}, 0.01)
    close(t.check("m", 5_000, 0), 0.01, what="a call costing exactly the budget")
    t.record("m", 5_000, 0)
    close(t.remaining, 0.0, what="remaining")
    raises(m.BudgetExceeded, t.check, "m", 1, 0, msg="with the budget used up, any paid call must raise")


def test_record_and_report(m):
    """record never raises, remaining stops at 0, report totals each model"""
    t = m.CostTracker(PRICES, 0.05)
    close(t.record("big", 10_000, 1_000, cached_input_tokens=8_000), 0.0234, what="record returns the cost")
    t.record("big", 20_000, 2_000)
    t.record("small", 4_000, 800)
    close(t.spent, 0.0234 + 0.09 + 0.002, what="spent (over budget is allowed in record)")
    close(t.remaining, 0.0, what="remaining when over budget")
    r = t.report()
    check(sorted(r) == ["big", "small"], f"report keys: {sorted(r)}")
    want = {"calls": 2, "input_tokens": 30_000, "output_tokens": 3_000, "cached_input_tokens": 8_000}
    for k, v in want.items():
        check(r["big"].get(k) == v, f"report['big'][{k!r}] = {r['big'].get(k)!r}, want {v}")
    close(r["big"]["cost"], 0.1134, what="report['big']['cost']")
    close(r["small"]["cost"], 0.002, what="report['small']['cost']")
