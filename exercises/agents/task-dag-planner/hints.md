Do a depth-first search that visits a task's dependencies before the task itself. Appending each task when it is finished gives a dependencies-first order you can reuse for both functions.
---
To catch cycles, keep three states: unvisited, on the current DFS path, and done. Keep the current path in a list. Meeting a task that is *on the path* means a cycle, and the loop is `path[path.index(d):] + [d]`. Leading tasks before `d` are not part of it.
---
With a dependencies-first order, both answers are one pass of dynamic programming: `level[t] = 1 + max(level of deps, default -1)` and `finish[t] = duration[t] + max(finish of deps, default 0)`. Remember which dependency gave the max so you can walk the critical path back.
