# Parse tool calls out of raw model text

Models without native tool calling (and many local models with it) write their tool calls as text.
You get things like this:

````text
Sure, let me look that up.
```json
{"tool": "get_weather", "args": {"city": "Paris"}}
```
I'll also search: {"tool": "search", "args": {"q": "Paris events"}} then summarise.
````

Your job is to turn that text into structured calls, and to say clearly what you could not parse,
so the agent can tell the model to try again.

## Task

Write `parse_tool_calls(text)`. It returns a tuple `(calls, errors)`:

- `calls`: a list of dicts `{"tool": str, "args": dict}`, in the order they appear in the text.
- `errors`: a list of strings, one per candidate that failed. The wording is up to you.

Where calls can appear:

1. **Fenced blocks.** A block that opens with ```` ```json ```` or a bare ```` ``` ```` and closes with the next ```` ``` ````.
   Its whole content must be one JSON value: a call object or a list of call objects.
   Blocks tagged with any other language (```` ```python ````) are code, not calls: skip them entirely.
2. **Bare objects** in the text outside fences, starting with `{"tool":` (whitespace allowed around the brace, colon and key).
   The object ends where the JSON ends. Anything after it is commentary and is ignored.

A valid call is a JSON object whose `"tool"` is a non-empty string and whose `"args"` is an object.
If `"args"` is missing, use `{}`. Anything else that was a candidate (bad JSON, wrong shape) is one error.
Ordinary braces in prose, like `use {city} here`, are not candidates and are not errors.

## Example

```python
>>> calls, errors = parse_tool_calls(text)   # the text above
>>> calls
[{'tool': 'get_weather', 'args': {'city': 'Paris'}},
 {'tool': 'search', 'args': {'q': 'Paris events'}}]
>>> errors
[]
>>> parse_tool_calls("```json\n{'tool': 'x'}\n```")
([], ["invalid JSON in block 1: Expecting property name enclosed in double quotes"])
```

## Constraints

- Use `json` only. Never `eval`, `exec` or `ast.literal_eval`: model text is untrusted input, and single-quoted pseudo-JSON is an error, not a call.
- `json.JSONDecoder().raw_decode(text, idx)` parses one JSON value starting at `idx` and tells you where it ended.
