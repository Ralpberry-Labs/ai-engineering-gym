# A ReAct agent loop

ReAct ("reason + act") is the simplest real agent. The model writes a thought and either an action or a final answer.
Your loop runs the action, shows the model what happened, and asks again:

```text
Thought: I need the weather first.
Action: weather
Action Input: "Paris"
```

The loop replies with `Observation: 18C and sunny`, and the model continues until it writes `Final Answer: ...`.

## Task

Write `run_react(model, tools, question, max_steps=5)`.

- `model(messages)` takes the message list so far and returns the reply text (a `str`). In the checks it is a scripted fake.
- `tools` maps a tool name to a function that takes one `str` and returns a value.
- Messages are dicts `{"role": "user" | "assistant", "content": str}`. Start with `[{"role": "user", "content": question}]`.

Each step calls the model once, then:

1. **Final answer.** If the reply has a line starting with `Final Answer:` and no `Action:` line before it:
   append the reply as an assistant message and stop. The answer is all the text after `Final Answer:`, stripped.
2. **Action.** If the reply has an `Action:` line (before any `Final Answer:`):
   - The tool name is the rest of that line, stripped. The input is the rest of the next `Action Input:` line, stripped,
     with one pair of matching surrounding quotes (`"..."` or `'...'`) removed. No `Action Input:` line means `""`.
   - Models often keep going and invent the result. Cut the reply at the first line after the `Action:` line that starts with
     `Observation:` or `Final Answer:`, strip trailing whitespace, and append what is left as the assistant message.
   - Run the tool and append `{"role": "user", "content": "Observation: <text>"}` where `<text>` is:
     `str(result)`; or `unknown tool '<name>'. Available tools: <sorted names, comma-separated>`;
     or `error: <ExceptionType>: <message>` if the tool raised.
3. **Neither.** Append the reply, then a user message starting with `Observation:` that tells the model to use
   `Action:` / `Action Input:` or `Final Answer:`. This still counts as a step.

Stop after `max_steps` model calls. Return `{"answer": str | None, "transcript": messages, "steps": model_calls}`.
`answer` is `None` if no final answer was given in time.

## Example

```python
replies = iter(["Thought: look it up.\nAction: weather\nAction Input: \"Paris\"\nObservation: 30C",
                "Final Answer: It is 18C in Paris."])
out = run_react(lambda msgs: next(replies), {"weather": lambda c: f"18C in {c}"}, "Weather in Paris?")
out["answer"]   # 'It is 18C in Paris.'
out["steps"]    # 2
[m["content"] for m in out["transcript"]]
# ['Weather in Paris?',
#  'Thought: look it up.\nAction: weather\nAction Input: "Paris"',
#  'Observation: 18C in Paris',
#  'Final Answer: It is 18C in Paris.']
```

## Constraints

- Standard library only (`re` helps). Keywords are matched at the start of a line, ignoring leading spaces.
- Never let a tool exception escape the loop.
