from aigym.harness import check


def _run(m, text):
    out = m.parse_tool_calls(text)
    check(isinstance(out, tuple) and len(out) == 2, "return a tuple (calls, errors)")
    calls, errors = out
    check(isinstance(calls, list) and isinstance(errors, list), "calls and errors must both be lists")
    check(all(isinstance(e, str) for e in errors), "every error must be a string")
    return calls, errors


def _eq(got, want, what):
    check(got == want, f"{what}:\n  got : {got}\n  want: {want}")


def test_fenced_call(m):
    """reads a call from a ```json fence"""
    text = 'Let me check.\n```json\n{"tool": "get_weather", "args": {"city": "Paris"}}\n```\nOne moment.'
    calls, errors = _run(m, text)
    _eq(calls, [{"tool": "get_weather", "args": {"city": "Paris"}}], "calls")
    _eq(errors, [], "errors")


def test_bare_calls_with_commentary(m):
    """finds every bare call and ignores the text after each one"""
    text = ('First {"tool": "search", "args": {"q": "a {b} c"}} and then, '
            'once that is back, {"tool": "fetch", "args": {"url": "https://x.io"}}. Done!')
    calls, errors = _run(m, text)
    _eq(calls, [{"tool": "search", "args": {"q": "a {b} c"}},
                {"tool": "fetch", "args": {"url": "https://x.io"}}], "calls")
    _eq(errors, [], "errors")


def test_mixed_order(m):
    """fenced and bare calls come back in text order"""
    text = ('```json\n{"tool": "a", "args": {}}\n```\n'
            'then {"tool": "b", "args": {"n": 1}} and\n'
            '```\n{"tool": "c", "args": {"n": 2}}\n```')
    calls, errors = _run(m, text)
    _eq([c["tool"] for c in calls], ["a", "b", "c"], "tool order")
    _eq(errors, [], "errors")


def test_list_in_fence(m):
    """a fenced JSON list holds several calls"""
    text = '```json\n[{"tool": "a", "args": {"x": 1}}, {"tool": "b", "args": {}}]\n```'
    calls, errors = _run(m, text)
    _eq(calls, [{"tool": "a", "args": {"x": 1}}, {"tool": "b", "args": {}}], "calls")
    _eq(errors, [], "errors")


def test_missing_args_defaults_to_empty(m):
    """a call without "args" gets args={}"""
    calls, errors = _run(m, 'Calling {"tool": "now"} for the time.')
    _eq(calls, [{"tool": "now", "args": {}}], "calls")
    _eq(errors, [], "errors")


def test_bad_json_is_reported(m):
    """broken JSON becomes an error and the good calls still come through"""
    text = ('```json\n{"tool": "a", "args": {"x": 1,}}\n```\n'
            '```json\n{"tool": "b", "args": {}}\n```\n'
            'and a cut-off one: {"tool": "c", "args": {"q": "unfinish')
    calls, errors = _run(m, text)
    _eq(calls, [{"tool": "b", "args": {}}], "calls")
    check(len(errors) == 2, f"expected 2 errors (trailing comma, truncated call), got {len(errors)}: {errors}")


def test_never_evaluates(m):
    """single-quoted pseudo-JSON and Python expressions are errors, not calls"""
    text = ("```json\n{'tool': 'delete_all', 'args': {}}\n```\n"
            '```json\n{"tool": "x", "args": {"n": __import__("os").getpid()}}\n```')
    calls, errors = _run(m, text)
    _eq(calls, [], "calls")
    check(len(errors) == 2, f"expected 2 errors, got {len(errors)}: {errors}")


def test_bad_shapes(m):
    """valid JSON with the wrong shape is an error"""
    text = ('```json\n{"tool": 5, "args": {}}\n```\n'
            '```json\n{"tool": "x", "args": [1, 2]}\n```\n'
            '```json\n[{"tool": "ok"}, "not a call"]\n```')
    calls, errors = _run(m, text)
    _eq(calls, [{"tool": "ok", "args": {}}], "calls")
    check(len(errors) == 3, f"expected 3 errors, got {len(errors)}: {errors}")


def test_ignores_code_and_prose(m):
    """other code blocks and prose braces are neither calls nor errors"""
    text = ('Here is the code:\n```python\nd = {"tool": "rm", "args": {}}\nprint(d)\n```\n'
            'Fill in {city} and {date}, then tell me.')
    calls, errors = _run(m, text)
    _eq(calls, [], "calls")
    _eq(errors, [], "errors")
