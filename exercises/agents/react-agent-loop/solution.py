import re

_ACTION = re.compile(r"^[ \t]*Action:[ \t]*(.*?)[ \t]*$", re.MULTILINE)
_INPUT = re.compile(r"^[ \t]*Action Input:[ \t]*(.*?)[ \t]*$", re.MULTILINE)
_FINAL = re.compile(r"^[ \t]*Final Answer:", re.MULTILINE)
_CUT = re.compile(r"^[ \t]*(?:Observation|Final Answer):", re.MULTILINE)

FORMAT_HELP = ("Observation: I could not parse your reply. Write 'Action: <tool>' and "
               "'Action Input: <input>', or 'Final Answer: <answer>'.")


def _unquote(s):
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        return s[1:-1]
    return s


def _run_tool(tools, name, arg):
    if name not in tools:
        return f"unknown tool '{name}'. Available tools: {', '.join(sorted(tools))}"
    try:
        return str(tools[name](arg))
    except Exception as e:
        return f"error: {type(e).__name__}: {e}"


def run_react(model, tools, question, max_steps=5):
    """Run a ReAct loop. Returns {"answer": str | None, "transcript": list, "steps": int}."""
    messages = [{"role": "user", "content": question}]
    for step in range(1, max_steps + 1):
        reply = model(messages)
        action = _ACTION.search(reply)
        final = _FINAL.search(reply)

        if final and (action is None or final.start() < action.start()):
            messages.append({"role": "assistant", "content": reply})
            return {"answer": reply[final.end():].strip(), "transcript": messages, "steps": step}

        if action is None:
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": FORMAT_HELP})
            continue

        # Drop anything the model invented after its action (fake observations, early answers).
        cut = _CUT.search(reply, action.end())
        if cut:
            reply = reply[:cut.start()].rstrip()
        messages.append({"role": "assistant", "content": reply})

        inp = _INPUT.search(reply, action.end())
        arg = _unquote(inp.group(1)) if inp else ""
        text = _run_tool(tools, action.group(1), arg)
        messages.append({"role": "user", "content": f"Observation: {text}"})
    return {"answer": None, "transcript": messages, "steps": max_steps}
