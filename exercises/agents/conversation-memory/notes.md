## Why this matters

- **Every long-running agent needs this.** Coding agents, support bots and research agents all hit the context limit. Claude Code "compacts" the conversation, and frameworks offer summary-buffer memories that do what you just built.
- **Tool-call pairing is a hard API rule.** OpenAI rejects a `tool` message without its `tool_calls` parent, and Anthropic requires every `tool_use` block to be followed by its `tool_result`. Naive trimming that cuts between them is a classic production bug that only shows up in long sessions.
- **Recency plus summary is a good default.** The newest turns hold the working state. The summary keeps the goals and decisions. The system prompt holds the rules, so it never goes.

## Going further

- Summaries of summaries: when an old summary is dropped, fold it into the new one.
- Keep important messages pinned (the user's original task, key decisions) no matter how old they are.
- Move old turns into a vector store and retrieve them on demand instead of summarising (see the `rag` track).
- Prompt caching rewards a stable prefix: trim in large steps so the cached prefix survives many turns.
