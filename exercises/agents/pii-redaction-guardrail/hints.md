Run one `re.sub` per type, in the order API_KEY, EMAIL, CARD, PHONE, and pass a function as the replacement. The function can look at the match and return it unchanged when a check fails.
---
Keep a per-type dict `value -> placeholder`. Number a new value with `len(that_dict) + 1`, so repeats reuse their placeholder and each type counts on its own.
---
For Luhn, collect the digits, walk them with `enumerate(reversed(digits))`, double when the index is odd, subtract 9 from anything above 9, and check `total % 10 == 0`. Going right-to-left matters: card numbers have different lengths.
---
In `restore`, match the placeholder pattern with a regex and look each one up in the mapping with a default of the placeholder itself.
