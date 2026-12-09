# PII redaction guardrail

Before user text goes to a third-party model, many companies strip personal data from it: emails, phone numbers,
card numbers, leaked API keys. The model sees placeholders like `[EMAIL_1]`. When the reply comes back, the
placeholders are swapped back, so the user sees their real data and the provider never did.

## Task

Write `redact(text)` and `restore(text, mapping)`.

**`redact(text)`** returns `(redacted_text, mapping)` where `mapping` is a dict `placeholder -> original text`.
Find these four types, in this order, each on the text left by the previous step:

| type | what counts |
|---|---|
| `API_KEY` | `sk-` + 20 or more of `[A-Za-z0-9_-]`; `ghp_` + exactly 36 letters/digits; `AKIA` + exactly 16 of `[A-Z0-9]` |
| `EMAIL` | `name@domain.tld`: the usual characters before `@`, a dotted domain, and a final part of 2+ letters |
| `CARD` | 13 to 19 digits, optionally split by single spaces or hyphens, **and** passing the Luhn check |
| `PHONE` | an optional `+`, then digits with spaces, hyphens, dots or parentheses, with 10 to 15 digits in total |

Placeholders are `[TYPE_N]`. Number each type separately, from 1, in order of first appearance.
The same exact string seen again gets the same placeholder. Text that matches a pattern but fails its check
(a 16-digit order number that fails Luhn, a 7-digit local number) stays as it is.

**The Luhn check.** Take the digits only. From the rightmost digit going left, double every second digit
(the 2nd from the right, the 4th, ...). If doubling gives more than 9, subtract 9. The number is valid if the sum of all digits is a multiple of 10.

**`restore(text, mapping)`** replaces every placeholder found in `mapping` with its original text.
Placeholder-looking text that is not in `mapping` stays as it is.

## Example

```python
>>> red, mp = redact("Mail jo@acme.io or ring +1 (415) 555-0132. Card 4111 1111 1111 1111, "
...                  "order 4111111111111112. cc jo@acme.io")
>>> red
'Mail [EMAIL_1] or ring [PHONE_1]. Card [CARD_1], order 4111111111111112. cc [EMAIL_1]'
>>> mp
{'[EMAIL_1]': 'jo@acme.io', '[CARD_1]': '4111 1111 1111 1111', '[PHONE_1]': '+1 (415) 555-0132'}
>>> restore("I emailed [EMAIL_1].", mp)
'I emailed jo@acme.io.'
```

## Constraints

- Standard library only (`re`). The order of keys in `mapping` does not matter.
- Matches should not start or end in the middle of a word or a longer number.
