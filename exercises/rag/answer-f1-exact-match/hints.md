Follow the order exactly. Delete punctuation with a character filter like `"".join(ch for ch in s if ch not in set(string.punctuation))`. Replacing it with a space turns `"don't"` into two tokens.
---
For articles, a regex with word boundaries does it: `re.sub(r"\b(a|an|the)\b", " ", s)`. A plain `str.replace("a", "")` eats letters out of every word. Then `" ".join(s.split())` cleans up the spaces.
---
`Counter(pred) & Counter(gold)` keeps the minimum count of each shared token, so `sum((...).values())` is the overlap with duplicates counted correctly. Sets would undercount. Score each gold separately and return the `max`.
