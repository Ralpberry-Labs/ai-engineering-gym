## Why this matters

- **The agent loop must survive its tools.** One unhandled exception kills a whole multi-step task. Production frameworks (OpenAI Agents SDK, LangGraph, the Claude Agent SDK) catch tool failures and hand them back to the model as error results, with `is_error: true` in Anthropic's API.
- **Good error text drives recovery.** "unknown tool 'serch'; available: calc, search" usually gets the right call on the next turn. A bare "KeyError" usually does not.
- **Budgets beat hangs.** Real systems use wall-clock timeouts, async cancellation or a subprocess kill. The idea is the same as your step budget: every tool has a bounded cost, and cleanup runs when you cut it off.

## Going further

- Async tools: `asyncio.wait_for(tool(**args), timeout)` and cancellation, the async version of `close()`.
- Run several independent calls from one model turn in parallel and return the observations in call order.
- Add per-tool permissions (read-only vs side-effecting) and require confirmation for the dangerous ones.
