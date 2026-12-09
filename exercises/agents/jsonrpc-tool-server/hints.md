Split the work in layers: `handle` parses JSON and deals with batches; a `_one(request)` helper validates one request object and returns a response dict or `None`; a `_call(method, params)` helper does the actual work and raises a small `RpcError(code)` exception for protocol errors.
---
Decide "is this a notification?" with `"id" not in req`, never with `req.get("id") is None`: a request may carry `"id": null` on purpose. Compute the response in every case, then drop it at the end for notifications.
---
In `tools/call`, put only the tool call itself in `try/except Exception` and turn a crash into `{"content": [...], "isError": True}`. Encode the result outside that `try`, so an unencodable result falls through to your outer handler and becomes `-32603`.
---
For a batch: handle each element with `_one`, keep the responses that are not `None`, and return `None` if none are left. Check for the empty list before that, because it is an error of its own.
