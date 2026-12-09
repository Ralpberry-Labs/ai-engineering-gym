Write it recursively. `validate(sub_value, sub_schema, path + "." + key)` handles nested objects for free, and `path + f"[{i}]"` handles array elements.
---
Check the type first. If it is wrong, return that one error right away: checking `minimum` on a string or `required` on a list only produces noise.
---
`isinstance(True, int)` is `True` in Python. Test for `bool` before you test for `int`, both when matching `integer`/`number` and when naming the actual type.
---
The bounds are inclusive: an error only when `value < minimum` or `value > maximum`. A missing required key gets the path of the key itself, `"$.city: required"`, not the path of the object.
