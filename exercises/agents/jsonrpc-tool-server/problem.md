# A JSON-RPC 2.0 tool server (MCP-style)

The Model Context Protocol (MCP) lets any agent use any tool server. Under the hood it is plain JSON-RPC 2.0:
the client sends `{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {...}}` and the server answers
with a `result` or an `error`. Getting the protocol details right is what makes a server work with every client.

## Task

Write `ToolServer(tools)` with one method, `handle(raw)`. `raw` is the request text (a `str`). Return the response
text (`json.dumps` of the response) or `None` when no response must be sent.

`tools` maps a name to `{"description": str, "input_schema": dict, "fn": callable}`. `fn` takes the arguments as keywords.

**Responses.** Success: `{"jsonrpc": "2.0", "id": <request id>, "result": ...}`.
Error: `{"jsonrpc": "2.0", "id": <request id or null>, "error": {"code": int, "message": str}}` (a `"data"` field with details is optional).

| code | message | when |
|---|---|---|
| -32700 | Parse error | `raw` is not valid JSON; `id` is `null` |
| -32600 | Invalid Request | not an object, `"jsonrpc"` is not `"2.0"`, `"method"` is not a string, or `"id"` is not a string, integer or null; `id` is `null` |
| -32601 | Method not found | any other method name |
| -32602 | Invalid params | `tools/call` with an unknown tool name, `arguments` that is not an object, or a key from the schema's `"required"` list missing |
| -32603 | Internal error | anything else that goes wrong while building the response, e.g. a tool result that `json.dumps` cannot encode |

**Methods.**

- `initialize` returns `{"protocolVersion": "2025-06-18", "serverInfo": {"name": "gym-tools", "version": "1.0"}, "capabilities": {"tools": {}}}`.
- `tools/list` returns `{"tools": [{"name", "description", "inputSchema"}, ...]}` sorted by name (`inputSchema` is the tool's `input_schema`).
- `tools/call` with `params = {"name": str, "arguments": dict}` (`arguments` defaults to `{}`) runs the tool and returns
  `{"content": [{"type": "text", "text": text}], "isError": False}`. `text` is the result itself if it is a `str`, else `json.dumps(result)`.
  **If the tool raises**, that is not a protocol error: return a normal result with `"isError": True` and the text
  `"<ExceptionType>: <message>"`, so the model can read what went wrong.

**Notifications.** A request object with no `"id"` key is a notification. Process it, but never respond, not even with an error.
`"id": null` is *not* a notification: it gets a response.

**Batches.** If `raw` is a JSON array, handle each element and return a JSON array of the responses, in order, skipping notifications.
If nothing in the batch needs a response, return `None`. An empty array is one `-32600` error (an object, not an array).

## Example

```python
>>> srv = ToolServer({"add": {"description": "Add two numbers", "fn": lambda a, b: a + b,
...                           "input_schema": {"type": "object", "required": ["a", "b"]}}})
>>> srv.handle('{"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "add", "arguments": {"a": 2, "b": 3}}}')
'{"jsonrpc": "2.0", "id": 7, "result": {"content": [{"type": "text", "text": "5"}], "isError": false}}'
>>> srv.handle('{"jsonrpc": "2.0", "method": "notifications/initialized"}') is None
True
>>> srv.handle('[{"jsonrpc": "2.0", "id": 1, "method": "nope"}, {"jsonrpc": "2.0", "method": "nope"}]')
'[{"jsonrpc": "2.0", "id": 1, "error": {"code": -32601, "message": "Method not found", "data": "nope"}}]'
```

## Constraints

- Standard library only (`json`). `handle` must never raise.
- In Python, `True` is an `int`: a boolean `id` is invalid.
