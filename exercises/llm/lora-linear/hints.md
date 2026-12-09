`np.array(weight, dtype=np.float64)` always makes a copy; `np.asarray` does not. With a reference, `self.weight += ...` edits the caller's base model.
---
Keep a `merged` flag. `forward` adds the adapter path only when it is False, and `merge`/`unmerge` check it first so a second call does nothing.
---
Use `self.weight = self.weight + self.delta()` rather than `+=`. It builds a new array, so even an accidental alias would stay safe.
