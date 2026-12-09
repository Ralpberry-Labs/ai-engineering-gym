# Tool registry and safe dispatcher

Once you have parsed a tool call, something has to run it. That something must never crash the agent.
A wrong tool name, a missing argument, a tool that raises, or a tool that runs forever must all come back
as an **observation**: a small dict the agent can show the model, so the model can recover.

## Task

Write a class `ToolRegistry(default_max_steps=100)`.

**`register(name=None, *, max_steps=None)`** returns a decorator. The decorator stores the function under
`name` (or the function's `__name__` if `name` is `None`) and returns the function unchanged.
Registering a name twice raises `ValueError`.

**`names()`** returns the registered tool names, sorted.

**`dispatch(call)`** runs `call = {"tool": str, "args": dict}` and returns an observation. It never raises.

| situation | observation |
|---|---|
| success | `{"tool": name, "ok": True, "result": value}` |
| unknown tool | `{"tool": name, "ok": False, "error": "unknown tool ..."}`; the message lists the available names |
| arguments don't fit the signature, or `args` is not a dict | `"error"` starts with `"bad arguments"`; the tool is **not** called |
| the tool raises `SomeError("msg")` | `"error"` is exactly `"SomeError: msg"` |
| the tool runs out of steps | `"error"` contains `"timeout"` |

**Step budgets instead of wall-clock timeouts.** There are no threads here. A long-running tool is written as a
generator function: it `yield`s once per unit of work and `return`s its result. The dispatcher drives it
with `next()` and counts the yields. A tool may yield at most `max_steps` times (its own `max_steps`,
or the registry's `default_max_steps` when it has none). On the yield after that, stop: call the generator's
`close()` so its `finally` blocks release their resources, and return a timeout observation.
A plain (non-generator) function just returns its value.

## Example

```python
reg = ToolRegistry(default_max_steps=3)

@reg.register()
def add(a, b):
    return a + b

@reg.register("crawl", max_steps=2)
def crawl_site(url):
    for page in range(10):
        yield            # one unit of work
    return "10 pages"

reg.dispatch({"tool": "add", "args": {"a": 2, "b": 3}})
# {'tool': 'add', 'ok': True, 'result': 5}
reg.dispatch({"tool": "add", "args": {"a": 2}})
# {'tool': 'add', 'ok': False, 'error': "bad arguments: missing a required argument: 'b'"}
reg.dispatch({"tool": "crawl", "args": {"url": "https://x.io"}})
# {'tool': 'crawl', 'ok': False, 'error': 'timeout: exceeded 2 steps'}
```

## Constraints

- Standard library only. No threads, no signals, no `time`.
- `inspect.signature(fn).bind(**args)` raises `TypeError` exactly when the arguments don't fit, without calling `fn`.
- `inspect.isgenerator(obj)` tells you a call returned a generator. A generator's return value arrives as `StopIteration.value`.
