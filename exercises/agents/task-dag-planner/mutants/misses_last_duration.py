class CycleError(ValueError):
    """Raised for a dependency cycle. `cycle` starts and ends with the same task."""

    def __init__(self, cycle):
        super().__init__("dependency cycle: " + " -> ".join(cycle))
        self.cycle = list(cycle)


def _topo_order(deps):
    """Dependencies-first order. Raises ValueError / CycleError on a bad plan."""
    for task, ds in deps.items():
        for d in ds:
            if d not in deps:
                raise ValueError(f"task {task!r} depends on unknown task {d!r}")

    state, order, stack = {}, [], []  # state: 1 = on the current path, 2 = done

    def visit(t):
        state[t] = 1
        stack.append(t)
        for d in sorted(deps[t]):
            if state.get(d) == 1:
                # d is on the current path: the loop is the part of the path from d onwards.
                raise CycleError(stack[stack.index(d):] + [d])
            if d not in state:
                visit(d)
        stack.pop()
        state[t] = 2
        order.append(t)

    for t in sorted(deps):
        if t not in state:
            visit(t)
    return order


def execution_levels(deps):
    """Return [[tasks with no deps], [tasks one step later], ...], each level sorted."""
    level = {}
    for t in _topo_order(deps):
        level[t] = 1 + max((level[d] for d in deps[t]), default=-1)
    levels = [[] for _ in range(max(level.values(), default=-1) + 1)]
    for t, k in level.items():
        levels[k].append(t)
    return [sorted(x) for x in levels]


def critical_path(deps, durations):
    """Return (total duration, [first task, ..., last task]) of the longest dependency chain."""
    order = _topo_order(deps)
    if not order:
        return 0, []
    finish, prev = {}, {}
    for t in order:
        best = max(deps[t], key=lambda d: finish[d], default=None)
        finish[t] = (finish[best] if best is not None else 0) + durations[t]
        prev[t] = best
    end = max(order, key=lambda t: finish[t])
    path, t = [], end
    while t is not None:
        path.append(t)
        t = prev[t]
    return finish[end] - durations[end], path[::-1]
