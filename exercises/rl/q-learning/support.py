"""A tiny deterministic gridworld used by the checks."""
import numpy as np

LAYOUT = (
    "S.....",
    ".####.",
    ".#..#.",
    "...#.G",
)
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))  # up, right, down, left


class GridWorld:
    """States are row * width + col. Every step costs -1. Walls and edges block moves."""

    n_actions = 4
    max_steps = 100

    def __init__(self, layout=LAYOUT):
        self.grid = [list(row) for row in layout]
        self.h, self.w = len(layout), len(layout[0])
        self.n_states = self.h * self.w
        for r, row in enumerate(layout):
            for c, ch in enumerate(row):
                if ch == "S":
                    self.start = r * self.w + c
                if ch == "G":
                    self.goal = r * self.w + c
        self.s = self.start

    def reset(self):
        self.s = self.start
        return self.s

    def step(self, a):
        r, c = divmod(self.s, self.w)
        dr, dc = MOVES[int(a)]
        nr, nc = r + dr, c + dc
        if 0 <= nr < self.h and 0 <= nc < self.w and self.grid[nr][nc] != "#":
            self.s = nr * self.w + nc
        return self.s, -1.0, self.s == self.goal

    def shortest_path_length(self):
        """Breadth-first search from start to goal."""
        dist = {self.start: 0}
        frontier = [self.start]
        while frontier:
            nxt = []
            for s in frontier:
                r, c = divmod(s, self.w)
                for dr, dc in MOVES:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.h and 0 <= nc < self.w and self.grid[nr][nc] != "#":
                        t = nr * self.w + nc
                        if t not in dist:
                            dist[t] = dist[s] + 1
                            nxt.append(t)
            frontier = nxt
        return dist[self.goal]
