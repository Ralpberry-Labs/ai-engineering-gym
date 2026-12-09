import inspect
from aigym.harness import check, raises


def _eq(got, want, what):
    check(got == want, f"{what}:\n  got : {got!r}\n  want: {want!r}")


def _err(obs, what):
    check(isinstance(obs, dict) and obs.get("ok") is False and isinstance(obs.get("error"), str),
          f"{what}: expected an observation with ok=False and an 'error' string, got {obs!r}")
    return obs["error"]


def _counter(n):
    def work():
        for _ in range(n):
            yield
        return f"did {n}"
    return work


def test_register_and_dispatch(m):
    """the decorator registers a tool and dispatch returns its result"""
    reg = m.ToolRegistry()

    @reg.register()
    def add(a, b):
        return a + b

    @reg.register("weather")
    def get_weather(city, unit="c"):
        return {"city": city, "temp": 21, "unit": unit}

    check(callable(add) and add(1, 2) == 3, "the decorator must return the original function")
    _eq(reg.dispatch({"tool": "add", "args": {"a": 2, "b": 3}}),
        {"tool": "add", "ok": True, "result": 5}, "dispatch add")
    _eq(reg.dispatch({"tool": "weather", "args": {"city": "Oslo"}}),
        {"tool": "weather", "ok": True, "result": {"city": "Oslo", "temp": 21, "unit": "c"}}, "dispatch weather")


def test_names_and_duplicates(m):
    """names() is sorted and a duplicate name raises ValueError"""
    reg = m.ToolRegistry()
    for n in ("search", "calc", "fetch"):
        reg.register(n)(lambda: None)
    _eq(reg.names(), ["calc", "fetch", "search"], "names()")
    raises(ValueError, reg.register("calc"), lambda: 1, msg="registering 'calc' twice must raise ValueError")


def test_unknown_tool(m):
    """an unknown tool is an observation that lists the real tools"""
    reg = m.ToolRegistry()
    reg.register("search")(lambda q: q)
    reg.register("calc")(lambda expr: expr)
    obs = reg.dispatch({"tool": "serch", "args": {"q": "x"}})
    msg = _err(obs, "unknown tool")
    check(obs.get("tool") == "serch", "the observation must name the tool the model asked for")
    check("serch" in msg and "search" in msg and "calc" in msg,
          f"the error should name the bad tool and list the available ones; got {msg!r}")


def test_bad_arguments(m):
    """arguments that don't fit the signature are rejected before the tool runs"""
    calls = []
    reg = m.ToolRegistry()

    @reg.register()
    def book(flight, seat="aisle"):
        calls.append(flight)
        return "booked"

    for args in ({}, {"flight": "BA1", "colour": "red"}, ["BA1"]):
        msg = _err(reg.dispatch({"tool": "book", "args": args}), f"args={args!r}")
        check(msg.startswith("bad arguments"), f"args={args!r}: error should start with 'bad arguments', got {msg!r}")
    check(calls == [], f"the tool must not run with bad arguments, but it ran {len(calls)} time(s)")


def test_tool_exception(m):
    """a crash inside a tool becomes 'ErrorType: message'"""
    reg = m.ToolRegistry()

    @reg.register()
    def lookup(city):
        raise LookupError(f"no such city: {city}")

    @reg.register()
    def parse(text):
        return int(text) + None  # a TypeError inside the tool body

    _eq(_err(reg.dispatch({"tool": "lookup", "args": {"city": "Atlantis"}}), "lookup"),
        "LookupError: no such city: Atlantis", "error text")
    msg = _err(reg.dispatch({"tool": "parse", "args": {"text": "4"}}), "parse")
    check(msg.startswith("TypeError:"), f"a TypeError raised inside the tool is a crash, not bad arguments; got {msg!r}")


def test_generator_tool(m):
    """a generator tool is driven to the end and its return value is the result"""
    reg = m.ToolRegistry()
    reg.register("job")(_counter(7))
    _eq(reg.dispatch({"tool": "job", "args": {}}), {"tool": "job", "ok": True, "result": "did 7"}, "generator result")


def test_step_budget(m):
    """exactly max_steps yields is fine; one more is a timeout"""
    reg = m.ToolRegistry(default_max_steps=5)
    reg.register("five")(_counter(5))
    reg.register("six")(_counter(6))

    @reg.register()
    def forever():
        while True:
            yield

    _eq(reg.dispatch({"tool": "five", "args": {}}).get("result"), "did 5", "5 yields with a budget of 5")
    for name in ("six", "forever"):
        msg = _err(reg.dispatch({"tool": name, "args": {}}), name)
        check("timeout" in msg, f"{name}: expected a timeout error, got {msg!r}")


def test_per_tool_budget(m):
    """a tool's own max_steps overrides the registry default"""
    reg = m.ToolRegistry(default_max_steps=10)
    reg.register("short", max_steps=2)(_counter(3))
    reg.register("long", max_steps=50)(_counter(20))
    check("timeout" in _err(reg.dispatch({"tool": "short", "args": {}}), "short"),
          "'short' has max_steps=2 and yields 3 times: it must time out")
    _eq(reg.dispatch({"tool": "long", "args": {}}).get("result"), "did 20",
        "'long' has max_steps=50 and yields 20 times")


def test_timeout_closes_generator(m):
    """on timeout the generator is closed so its cleanup runs"""
    reg = m.ToolRegistry(default_max_steps=3)
    log, gens = [], []

    def stream():
        try:
            while True:
                yield
        finally:
            log.append("connection closed")

    @reg.register()
    def tail_logs():
        g = stream()
        gens.append(g)  # keep a reference, like a pool would
        return g

    _err(reg.dispatch({"tool": "tail_logs", "args": {}}), "tail_logs")
    check(inspect.getgeneratorstate(gens[0]) == inspect.GEN_CLOSED and log == ["connection closed"],
          "after a timeout, call the generator's close() so its finally block runs")
