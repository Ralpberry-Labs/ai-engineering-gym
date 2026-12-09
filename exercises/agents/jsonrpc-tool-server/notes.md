## Why this matters

- **MCP is how agents get tools now.** Claude, ChatGPT, Cursor, VS Code and most agent frameworks speak MCP. Every MCP server is a JSON-RPC 2.0 handler like this one, behind stdio or HTTP.
- **Protocol errors vs tool errors.** MCP draws the line you implemented: a bad request is a JSON-RPC error for the *client*, while a tool that failed is a normal result with `isError: true` for the *model*, which can then retry or change plan. Mixing them up hides useful failures from the model.
- **Notifications and batches are where servers break.** Replying to a notification, or sending `[]` back for a batch of notifications, confuses strict clients. These details are why protocol test suites exist.

## Going further

- Validate `arguments` fully against `inputSchema` with your `tool-schema-validation` code, and put the error paths in the `-32602` `data` field.
- Add `resources/list`, `prompts/list` and progress notifications.
- Run the handler over stdio: read one JSON message per line from stdin, write responses to stdout, logs to stderr.
