## Why this matters

- **Plan-and-execute agents** (LLMCompiler, LangGraph's plan-and-execute, multi-agent orchestrators) ask a model for a task graph, then run independent tasks in parallel. Levels are the simplest parallel schedule; the critical path tells you the best possible latency.
- **LLM plans are untrusted input.** Models invent task ids and write circular plans. Catching that before execution, with a message like `build -> codegen -> build`, lets you send the plan back for repair instead of deadlocking.
- **The same algorithms run build systems and data pipelines.** Make, Bazel, Airflow and Dagster all topologically sort a DAG and detect cycles.

## Going further

- Level scheduling waits for a whole level. A ready-queue scheduler (Kahn's algorithm with a heap ordered by remaining critical path) starts each task the moment its deps finish.
- Add a worker limit: with `k` workers, scheduling becomes NP-hard, and "longest remaining path first" is a strong heuristic.
- Re-plan on failure: when a task fails, drop its descendants and ask the model for a new subgraph.
