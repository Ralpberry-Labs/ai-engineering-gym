import copy
import random
from aigym.harness import check, close, raises

PLAN = {"fetch": [], "parse": ["fetch"], "embed": ["parse"], "summarize": ["parse"],
        "index": ["embed"], "report": ["index", "summarize"]}
DUR = {"fetch": 2, "parse": 1, "embed": 10, "summarize": 4, "index": 3, "report": 1}


def _random_dag(seed, n=40):
    rng = random.Random(seed)
    names = [f"t{i:02d}" for i in range(n)]
    rng.shuffle(names)  # so that alphabetical order is not a valid topological order
    deps = {names[i]: sorted(rng.sample(names[:i], k=min(i, rng.randint(0, 3)))) for i in range(n)}
    dur = {t: rng.randint(1, 9) for t in names}
    return deps, dur


def _ref_longest(deps, dur):
    memo = {}

    def f(t):
        if t not in memo:
            memo[t] = dur[t] + max((f(d) for d in deps[t]), default=0)
        return memo[t]
    return max((f(t) for t in deps), default=0)


def _eq(got, want, what):
    check(got == want, f"{what}:\n  got : {got}\n  want: {want}")


def test_levels_small(m):
    """groups a pipeline into parallel levels"""
    _eq(m.execution_levels(PLAN), [["fetch"], ["parse"], ["embed", "summarize"], ["index"], ["report"]], "levels")


def test_level_waits_for_slowest_dependency(m):
    """a task runs after its deepest dependency, not its shallowest"""
    deps = {"a": [], "b": ["a"], "c": ["b"], "d": ["a", "c"], "e": []}
    _eq(m.execution_levels(deps), [["a", "e"], ["b"], ["c"], ["d"]], "levels")


def test_levels_random_dag(m):
    """on random plans every dependency sits in an earlier level"""
    for seed in range(5):
        deps, _ = _random_dag(seed)
        levels = m.execution_levels(deps)
        where = {t: k for k, lv in enumerate(levels) for t in lv}
        check(sorted(where) == sorted(deps) and sum(map(len, levels)) == len(deps),
              f"seed {seed}: every task must appear in exactly one level")
        for k, lv in enumerate(levels):
            check(lv == sorted(lv), f"seed {seed}: level {k} is not sorted")
            for t in lv:
                check(all(where[d] < k for d in deps[t]), f"seed {seed}: {t} is in level {k} but a dependency is not earlier")
                check(k == 0 or any(where[d] == k - 1 for d in deps[t]),
                      f"seed {seed}: {t} could run earlier than level {k}")


def test_edge_cases(m):
    """empty plans and independent tasks"""
    _eq(m.execution_levels({}), [], "levels of {}")
    _eq(m.execution_levels({"y": [], "x": []}), [["x", "y"]], "two independent tasks")
    _eq(m.critical_path({}, {}), (0, []), "critical_path of {}")


def test_unknown_dependency(m):
    """a dependency on a missing task raises ValueError"""
    bad = {"answer": ["search", "rerank"], "search": []}
    raises(ValueError, m.execution_levels, bad, msg="'rerank' is not a task: raise ValueError")
    raises(ValueError, m.critical_path, bad, {"answer": 1, "search": 1}, msg="'rerank' is not a task: raise ValueError")


def test_cycle_path(m):
    """a cycle raises CycleError with just the loop, closed on itself"""
    deps = {"app": ["build"], "build": ["codegen"], "codegen": ["build"], "lint": []}
    try:
        m.execution_levels(deps)
    except m.CycleError as e:
        c = e.cycle
    else:
        check(False, "expected CycleError for build -> codegen -> build")
    check(isinstance(c, list) and len(c) >= 2 and c[0] == c[-1], f"cycle must start and end with the same task: {c}")
    check(sorted(set(c)) == ["build", "codegen"] and len(c) == 3,
          f"cycle should contain only the looping tasks (build, codegen), not tasks leading into it: {c}")
    check(all(c[i + 1] in deps[c[i]] for i in range(len(c) - 1)), f"each task must depend on the next one: {c}")
    check(issubclass(m.CycleError, ValueError), "CycleError must be a ValueError")


def test_self_dependency(m):
    """a task that depends on itself is a cycle of length one"""
    try:
        m.critical_path({"a": ["a"], "b": []}, {"a": 1, "b": 1})
    except m.CycleError as e:
        _eq(e.cycle, ["a", "a"], "cycle")
    else:
        check(False, "expected CycleError for a -> a")


def test_critical_path(m):
    """finds the longest chain by total duration"""
    length, path = m.critical_path(PLAN, DUR)
    close(length, 17, what="critical path length")
    _eq(path, ["fetch", "parse", "embed", "index", "report"], "critical path")
    plan2 = dict(PLAN)
    before = copy.deepcopy(plan2)
    length, path = m.critical_path(plan2, dict(DUR, summarize=20))
    close(length, 24, what="length when summarize takes 20")
    _eq(path, ["fetch", "parse", "summarize", "report"], "path when summarize takes 20")
    check(plan2 == before, "critical_path modified deps")


def test_critical_path_random(m):
    """on random plans the path is valid and as long as the true maximum"""
    for seed in range(5):
        deps, dur = _random_dag(seed)
        length, path = m.critical_path(deps, dur)
        close(length, _ref_longest(deps, dur), what=f"seed {seed}: length")
        check(len(path) > 0 and deps[path[0]] == [], f"seed {seed}: the path must start at a task with no dependencies")
        check(all(path[i] in deps[path[i + 1]] for i in range(len(path) - 1)),
              f"seed {seed}: each task in the path must depend on the one before it: {path}")
        close(sum(dur[t] for t in path), length, what=f"seed {seed}: sum of durations on the path")
