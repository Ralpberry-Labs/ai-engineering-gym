Work through the text left to right. Find the fences with one regex, and scan the gaps between them for bare `{"tool":` objects. That keeps everything in text order.
---
Make the fence body lazy, `(.*?)` with `re.DOTALL`. A greedy `(.*)` runs from the first fence to the *last* one and swallows the text in between.
---
For bare objects, find each `{"tool":` with a regex, then call `json.JSONDecoder().raw_decode(text, start)`. It returns `(obj, end)`, so you can continue scanning from `end` and the commentary after the object never matters.
---
Normalise every candidate through one helper: accept a dict or a list of dicts, require a non-empty string `tool`, default `args` to `{}`, and turn everything else into an error string.
