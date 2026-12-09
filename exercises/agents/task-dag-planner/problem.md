# Plan a task graph: levels, cycles, critical path

Planner agents break a goal into tasks with dependencies: "embed the chunks" needs "parse the files", which needs
"fetch the files". An orchestrator then runs everything it can in parallel. Before it does, it must check the plan:
an LLM-written plan can depend on a task that doesn't exist, or loop back on itself.

A plan is a dict `deps`: task name (`str`) -> list of the tasks it depends on.

## Task

`CycleError` is given in the starter. It is a `ValueError` with a `.cycle` attribute.

**`execution_levels(deps)`** returns a list of levels, each a list of task names sorted alphabetically.
Level 0 holds the tasks with no dependencies. A task's level is one more than the highest level among its dependencies.
So every task in a level can run in parallel once the earlier levels are done. Empty `deps` gives `[]`.

**`critical_path(deps, durations)`** takes `durations`: task -> time (a number). It returns `(length, path)`:
the longest chain of dependent tasks by total duration, and that chain as a list from the first task to run to the last.
`length` is the sum of the durations on the path, which is the shortest possible time for the whole plan with unlimited
workers. Empty `deps` gives `(0, [])`. If several paths tie, return any of them.

Both functions validate the plan first:

- A dependency that is not a key of `deps` raises `ValueError`.
- A cycle raises `CycleError(cycle)` where `cycle` is a list that starts and ends with the same task, contains only the
  tasks in the loop (not tasks that merely lead into it), and in which each task depends on the next one.
  A task that depends on itself gives `[t, t]`.

## Example

```python
>>> plan = {"fetch": [], "parse": ["fetch"], "embed": ["parse"], "summarize": ["parse"],
...         "index": ["embed"], "report": ["index", "summarize"]}
>>> execution_levels(plan)
[['fetch'], ['parse'], ['embed', 'summarize'], ['index'], ['report']]
>>> critical_path(plan, {"fetch": 2, "parse": 1, "embed": 10, "summarize": 4, "index": 3, "report": 1})
(17, ['fetch', 'parse', 'embed', 'index', 'report'])
>>> execution_levels({"app": ["build"], "build": ["codegen"], "codegen": ["build"]})
CycleError: dependency cycle: build -> codegen -> build      # e.cycle == ['build', 'codegen', 'build']
```

## Constraints

- Standard library only. Plans have at most a few hundred tasks.
- Do not modify `deps`.
