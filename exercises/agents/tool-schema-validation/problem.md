# Validate tool-call arguments against a schema

Every tool you give a model comes with a JSON Schema for its arguments.
Models still get them wrong: a missing field, `"3"` instead of `3`, an extra key, a value out of range.
Before you run the tool you validate the arguments. If they are wrong you send the errors back,
so the model can fix its call on the next turn. The errors must be short and point at the exact field.

## Task

Write `validate(value, schema, path="$")`. It returns a list of error strings, one per problem. An empty list means the value is valid.

Support this subset of JSON Schema:

| keyword | meaning |
|---|---|
| `type` | one of `object`, `string`, `number`, `integer`, `boolean`, `array` |
| `properties` | dict of key -> sub-schema, checked for keys that are present |
| `required` | list of keys that must be present in an object |
| `additionalProperties` | if `False`, keys not in `properties` are errors |
| `enum` | the value must equal one of the listed values |
| `minimum` / `maximum` | inclusive bounds for numbers |
| `items` | sub-schema every array element must match |

JSON types of Python values: `dict` is `object`, `list` is `array`, `str` is `string`, `bool` is `boolean`,
`int` is `integer`, `float` is `number`, `None` is `null`.
`number` accepts `int` and `float`. `integer` accepts only `int`.
A `bool` is never a number or an integer, even though Python's `True` is an `int`.

Paths start at `$`. An object key adds `.key`, an array index adds `[i]`. Error formats:

- `"<path>: expected <type>, got <json type>"`: wrong type. Check nothing else on that value.
- `"<path>.<key>: required"`: a required key is missing.
- `"<path>.<key>: unexpected property"`: an extra key when `additionalProperties` is `False`.
- `"<path>: not in enum"`
- `"<path>: below minimum <minimum>"` and `"<path>: above maximum <maximum>"`

The order of the errors does not matter. Do not modify `value`.

## Example

```python
>>> schema = {"type": "object", "required": ["city"],
...           "properties": {"city": {"type": "string"},
...                          "days": {"type": "integer", "minimum": 1, "maximum": 14},
...                          "tags": {"type": "array", "items": {"type": "string"}}}}
>>> validate({"city": "Oslo", "days": 3}, schema)
[]
>>> validate({"days": 0, "tags": ["a", 7]}, schema)
['$.city: required', '$.days: below minimum 1', '$.tags[1]: expected string, got integer']
```

## Constraints

- Python standard library only. Recurse into nested objects and arrays to any depth.
- A schema with no `type` skips the type check but still applies its other keywords.
