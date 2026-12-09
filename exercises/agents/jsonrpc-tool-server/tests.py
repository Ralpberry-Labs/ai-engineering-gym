import json
from aigym.harness import check


def _tools(log=None):
    log = [] if log is None else log

    def add(a, b):
        log.append(("add", a, b))
        return a + b

    def fail(path):
        raise RuntimeError(f"disk full while writing {path}")

    obj = {"type": "object"}
    return {
        "weather": {"description": "Current weather", "fn": lambda city: {"city": city, "temp_c": 18},
                    "input_schema": dict(obj, required=["city"], properties={"city": {"type": "string"}})},
        "add": {"description": "Add two numbers", "fn": add, "input_schema": dict(obj, required=["a", "b"])},
        "echo": {"description": "Echo text", "fn": lambda text: text, "input_schema": dict(obj, required=["text"])},
        "save": {"description": "Save a file", "fn": fail, "input_schema": dict(obj, required=["path"])},
        "tags": {"description": "Unique tags", "fn": lambda: {"a", "b"}, "input_schema": obj},
    }


def _send(srv, obj):
    raw = obj if isinstance(obj, str) else json.dumps(obj)
    out = srv.handle(raw)
    check(out is None or isinstance(out, str), f"handle must return a str or None, got {type(out).__name__}")
    return None if out is None else json.loads(out)


def _req(method, rid=1, params=None):
    r = {"jsonrpc": "2.0", "id": rid, "method": method}
    if params is not None:
        r["params"] = params
    return r


def _code(resp, code, rid, what):
    check(isinstance(resp, dict) and "error" in resp and "result" not in resp,
          f"{what}: expected an error response, got {resp!r}")
    check(resp["error"].get("code") == code, f"{what}: expected error code {code}, got {resp['error'].get('code')}")
    check(isinstance(resp["error"].get("message"), str), f"{what}: error needs a 'message' string")
    check(resp.get("id", "missing") == rid and resp.get("jsonrpc") == "2.0",
          f"{what}: expected jsonrpc '2.0' and id {rid!r}, got {resp!r}")


def _call(srv, name, args, rid=1):
    return _send(srv, _req("tools/call", rid, {"name": name, "arguments": args}))


def test_initialize(m):
    """initialize returns the protocol version, server info and capabilities"""
    resp = _send(m.ToolServer(_tools()), _req("initialize", "init-1", {"protocolVersion": "2025-06-18"}))
    check(resp is not None and resp.get("jsonrpc") == "2.0" and resp.get("id") == "init-1",
          f"expected a response with jsonrpc '2.0' and id 'init-1', got {resp!r}")
    res = resp.get("result", {})
    check(res.get("protocolVersion") == "2025-06-18", f"protocolVersion: {res.get('protocolVersion')!r}")
    check(res.get("serverInfo") == {"name": "gym-tools", "version": "1.0"}, f"serverInfo: {res.get('serverInfo')!r}")
    check(res.get("capabilities") == {"tools": {}}, f"capabilities: {res.get('capabilities')!r}")


def test_tools_list(m):
    """tools/list describes every tool, sorted, without leaking the function"""
    tools = _tools()
    resp = _send(m.ToolServer(tools), _req("tools/list", 2))
    listed = resp["result"]["tools"]
    check([t.get("name") for t in listed] == sorted(tools), f"names: {[t.get('name') for t in listed]}")
    for t in listed:
        check(set(t) == {"name", "description", "inputSchema"}, f"tool entry keys: {sorted(t)}")
        check(t["inputSchema"] == tools[t["name"]]["input_schema"], f"inputSchema of {t['name']}")


def test_tools_call(m):
    """tools/call wraps the result as text content"""
    srv = m.ToolServer(_tools())
    resp = _call(srv, "add", {"a": 2, "b": 3}, rid=7)
    check(resp == {"jsonrpc": "2.0", "id": 7,
                   "result": {"content": [{"type": "text", "text": "5"}], "isError": False}}, f"add: {resp!r}")
    check(_call(srv, "echo", {"text": "hi"})["result"]["content"][0]["text"] == "hi",
          "a str result is sent as is, not JSON-encoded")
    text = _call(srv, "weather", {"city": "Oslo"})["result"]["content"][0]["text"]
    check(json.loads(text) == {"city": "Oslo", "temp_c": 18}, f"a dict result is sent as JSON text, got {text!r}")


def test_tool_and_server_failures(m):
    """a tool crash is an isError result; an unencodable result is -32603"""
    srv = m.ToolServer(_tools())
    resp = _call(srv, "save", {"path": "/tmp/x"}, rid=3)
    check("error" not in resp, f"a tool exception must be a result with isError, not a protocol error: {resp!r}")
    res = resp["result"]
    check(res.get("isError") is True, "isError must be True when the tool raised")
    check(res["content"][0]["text"] == "RuntimeError: disk full while writing /tmp/x", f"text: {res['content'][0]['text']!r}")
    _code(_call(srv, "tags", {}, rid=4), -32603, 4, "a tool result json.dumps cannot encode")


def test_protocol_errors(m):
    """parse errors, invalid requests, empty batches and unknown methods get the standard codes"""
    srv = m.ToolServer(_tools())
    _code(_send(srv, '{"jsonrpc": "2.0", "method": "tools/list", "id": 1'), -32700, None, "truncated JSON")
    _code(_send(srv, {"jsonrpc": "1.0", "id": 1, "method": "tools/list"}), -32600, None, "jsonrpc '1.0'")
    _code(_send(srv, {"jsonrpc": "2.0", "id": 2}), -32600, None, "missing method")
    _code(_send(srv, {"jsonrpc": "2.0", "id": True, "method": "tools/list"}), -32600, None, "boolean id")
    _code(_send(srv, "42"), -32600, None, "a bare number")
    _code(_send(srv, _req("resources/list", "r9")), -32601, "r9", "unknown method")
    resp = _send(srv, "[]")
    check(isinstance(resp, dict), f"an empty batch gets a single error object, not {resp!r}")
    _code(resp, -32600, None, "empty batch")


def test_invalid_params(m):
    """bad tools/call params are -32602 and the tool does not run"""
    log = []
    srv = m.ToolServer(_tools(log))
    _code(_call(srv, "substract", {"a": 1, "b": 2}, rid=5), -32602, 5, "unknown tool")
    _code(_call(srv, "add", {"a": 1}, rid=6), -32602, 6, "missing required argument b")
    _code(_send(srv, _req("tools/call", 8, {"name": "add", "arguments": [1, 2]})), -32602, 8, "arguments as a list")
    check(log == [], f"the tool must not run on invalid params; it ran {log}")


def test_notifications(m):
    """notifications run but never get a response; id null is not a notification"""
    log = []
    srv = m.ToolServer(_tools(log))
    check(srv.handle(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})) is None,
          "a notification with an unknown method must not get an error response")
    out = srv.handle(json.dumps({"jsonrpc": "2.0", "method": "tools/call",
                                 "params": {"name": "add", "arguments": {"a": 1, "b": 1}}}))
    check(out is None and log == [("add", 1, 1)], "a tools/call notification runs the tool and returns None")
    resp = _send(srv, {"jsonrpc": "2.0", "id": None, "method": "tools/list"})
    check(resp is not None and resp.get("id") is None and "result" in resp,
          "a request with \"id\": null is not a notification and must get a response")


def test_batch(m):
    """a batch returns responses in order and skips notifications"""
    srv = m.ToolServer(_tools())
    batch = [_req("initialize", 1),
             {"jsonrpc": "2.0", "method": "notifications/initialized"},
             _req("tools/call", "b", {"name": "add", "arguments": {"a": 20, "b": 22}}),
             5,
             _req("nope", 3)]
    out = _send(srv, batch)
    check(isinstance(out, list) and len(out) == 4, f"expected a list of 4 responses, got {out!r}")
    check([r.get("id") for r in out] == [1, "b", None, 3], f"ids in order: {[r.get('id') for r in out]}")
    check(out[1]["result"]["content"][0]["text"] == "42", f"tools/call in a batch: {out[1]!r}")
    _code(out[2], -32600, None, "a number inside a batch")
    _code(out[3], -32601, 3, "unknown method inside a batch")


def test_notification_only_batch(m):
    """a batch of only notifications gets no response at all"""
    srv = m.ToolServer(_tools())
    notes = [{"jsonrpc": "2.0", "method": "notifications/initialized"},
             {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 1}}]
    check(srv.handle(json.dumps(notes)) is None, "a batch of only notifications must return None, not '[]'")
