import json

PROTOCOL_VERSION = "2025-06-18"

PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = -32700, -32600, -32601, -32602, -32603
_MESSAGES = {PARSE_ERROR: "Parse error", INVALID_REQUEST: "Invalid Request", METHOD_NOT_FOUND: "Method not found",
             INVALID_PARAMS: "Invalid params", INTERNAL_ERROR: "Internal error"}


class RpcError(Exception):
    def __init__(self, code, data=None):
        super().__init__(_MESSAGES[code])
        self.code, self.data = code, data


def _error(rid, code, data=None):
    err = {"code": code, "message": _MESSAGES[code]}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": rid, "error": err}


def _valid_id(rid):
    return rid is None or isinstance(rid, str) or (isinstance(rid, int) and not isinstance(rid, bool))


class ToolServer:
    def __init__(self, tools):
        self.tools = tools

    def handle(self, raw):
        """Handle one JSON-RPC message (or batch) as text; return the response text or None."""
        try:
            msg = json.loads(raw)
        except (ValueError, TypeError):
            return json.dumps(_error(None, PARSE_ERROR))
        if isinstance(msg, list):
            if not msg:
                return json.dumps(_error(None, INVALID_REQUEST))
            out = [r for r in map(self._one, msg) if r is not None]
            return json.dumps(out) if out else None
        r = self._one(msg)
        return None if r is None else json.dumps(r)

    def _one(self, req):
        """Response dict for one request, or None for a notification."""
        if (not isinstance(req, dict) or req.get("jsonrpc") != "2.0"
                or not isinstance(req.get("method"), str) or not _valid_id(req.get("id"))):
            return _error(None, INVALID_REQUEST)
        is_notification = req.get("id") is None
        rid = req.get("id")
        try:
            response = {"jsonrpc": "2.0", "id": rid, "result": self._call(req["method"], req.get("params", {}))}
        except RpcError as e:
            response = _error(rid, e.code, e.data)
        except Exception as e:
            response = _error(rid, INTERNAL_ERROR, f"{type(e).__name__}: {e}")
        return None if is_notification else response

    def _call(self, method, params):
        if method == "initialize":
            return {"protocolVersion": PROTOCOL_VERSION, "serverInfo": {"name": "gym-tools", "version": "1.0"},
                    "capabilities": {"tools": {}}}
        if method == "tools/list":
            return {"tools": [{"name": name, "description": t.get("description", ""),
                               "inputSchema": t.get("input_schema", {"type": "object"})}
                              for name, t in sorted(self.tools.items())]}
        if method == "tools/call":
            return self._tools_call(params)
        raise RpcError(METHOD_NOT_FOUND, method)

    def _tools_call(self, params):
        if not isinstance(params, dict):
            raise RpcError(INVALID_PARAMS, "params must be an object")
        name, args = params.get("name"), params.get("arguments", {})
        if not isinstance(name, str) or name not in self.tools:
            raise RpcError(INVALID_PARAMS, f"unknown tool {name!r}")
        if not isinstance(args, dict):
            raise RpcError(INVALID_PARAMS, "arguments must be an object")
        tool = self.tools[name]
        missing = [k for k in tool.get("input_schema", {}).get("required", []) if k not in args]
        if missing:
            raise RpcError(INVALID_PARAMS, f"missing required argument(s): {', '.join(missing)}")
        try:
            out = tool["fn"](**args)
        except Exception as e:  # a tool failure is a result the model should see
            return {"content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}], "isError": True}
        text = out if isinstance(out, str) else json.dumps(out)  # may raise -> Internal error
        return {"content": [{"type": "text", "text": text}], "isError": False}
