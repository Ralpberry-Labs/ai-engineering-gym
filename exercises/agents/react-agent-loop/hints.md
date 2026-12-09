Use `re.MULTILINE` patterns anchored with `^` such as `^\s*Action:\s*(.*)$`. Search for both the action and the final answer, and compare their `.start()` positions to decide which came first.
---
Only treat the reply as final when there is a `Final Answer:` and either no action or the answer comes before the action. A model that writes an action and then "predicts" the answer has not seen the tool result yet.
---
Before storing an action reply, search for `^\s*(Observation|Final Answer):` starting at the end of the action match, and slice the reply there. Otherwise the made-up observation becomes part of the history and the model treats it as fact.
---
Use `for step in range(1, max_steps + 1)` so the number of model calls can never exceed the budget. Put the tool call in `try/except Exception` and format the error as an observation.
