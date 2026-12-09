## Why this matters

- **This is the core of every agent.** LangChain's original agent, AutoGPT, and today's tool-calling loops in the OpenAI and Anthropic SDKs all follow the same shape: call the model, run the requested tool, append the result, repeat, with a step cap.
- **Hallucinated observations are a real failure mode.** Text-completion models happily continue a pattern and write the tool's answer themselves. Production prompts add `Observation:` as a stop sequence, and good loops also truncate, as you did.
- **The step cap is your circuit breaker.** Without it a confused model loops until it burns your budget. Production agents also cap tokens, cost and wall-clock time (see `cost-budget-tracker`).

## Going further

- Swap the text format for native tool calling: the model returns structured `tool_use` blocks, and you return `tool_result` blocks with ids.
- Detect loops: the same action with the same input twice in a row usually means the model is stuck. Inject a hint or stop.
- Keep the transcript bounded with the `conversation-memory` exercise.
