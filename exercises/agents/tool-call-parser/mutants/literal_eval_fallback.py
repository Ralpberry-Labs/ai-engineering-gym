import json
import re

# Any fence: optional language tag, newline, lazily everything up to the next fence.
_FENCE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.DOTALL)
_BARE = re.compile(r'\{\s*"tool"\s*:')
_DECODER = json.JSONDecoder()


def _collect(obj, where, calls, errors):
    for item in obj if isinstance(obj, list) else [obj]:
        if not isinstance(item, dict) or not isinstance(item.get("tool"), str) or not item["tool"]:
            errors.append(f"bad call in {where}: need an object with a non-empty string 'tool'")
            continue
        args = item.get("args", {})
        if not isinstance(args, dict):
            errors.append(f"bad call in {where}: 'args' must be an object")
            continue
        calls.append({"tool": item["tool"], "args": args})


def _scan_bare(chunk, calls, errors):
    i = 0
    while True:
        m = _BARE.search(chunk, i)
        if m is None:
            return
        try:
            obj, end = _DECODER.raw_decode(chunk, m.start())
        except json.JSONDecodeError as e:
            errors.append(f"invalid JSON in bare call: {e.msg}")
            i = m.end()
            continue
        _collect(obj, "bare object", calls, errors)
        i = end


def parse_tool_calls(text):
    """Return (calls, errors). calls: [{"tool": str, "args": dict}, ...] in text order."""
    calls, errors = [], []
    pos, block = 0, 0
    for m in _FENCE.finditer(text):
        _scan_bare(text[pos:m.start()], calls, errors)
        pos = m.end()
        if m.group(1).lower() not in ("", "json"):
            continue  # someone else's code block
        block += 1
        try:
            obj = json.loads(m.group(2))
        except json.JSONDecodeError as e:
            import ast
            try:
                _collect(ast.literal_eval(m.group(2).strip()), f"block {block}", calls, errors)
            except Exception:
                errors.append(f"invalid JSON in block {block}: {e.msg}")
        else:
            _collect(obj, f"block {block}", calls, errors)
    _scan_bare(text[pos:], calls, errors)
    return calls, errors
