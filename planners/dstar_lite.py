
from __future__ import annotations

import heapq
import numpy as np

from .astar import MOVES, octile


class DStarLite:
    """D* Lite over an 8-connected occupancy grid."""

    name = "D* Lite"

    def __init__(self, inflation: float = 0.6):
        self.inflation = inflation
        self._initialised = False

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _key(self, s):
        g_rhs = min(self.g.get(s, np.inf), self.rhs.get(s, np.inf))
        return (g_rhs + octile(self.s_start, s) + self.km, g_rhs)

    def _neighbours(self, s):
        x, y = s
        for dx, dy, step in MOVES:
            nx, ny = x + dx, y + dy
            if 0 <= nx < self.W and 0 <= ny < self.H:
                yield (nx, ny), step, (dx, dy)

    def _cost(self, a, b, step, d):
        """Traversal cost between adjacent free cells (inf when blocked)."""
        if self.grid[a] or self.grid[b]:
            return np.inf
        if d[0] and d[1]:                       # no diagonal corner cutting
            if self.grid[a[0] + d[0], a[1]] or self.grid[a[0], a[1] + d[1]]:
                return np.inf
        return step

    def _update_vertex(self, u):
        if u != self.s_goal:
            best = np.inf
            for v, step, d in self._neighbours(u):
                c = self._cost(u, v, step, d)
                if c < np.inf:
                    best = min(best, c + self.g.get(v, np.inf))
            self.rhs[u] = best
        if self.g.get(u, np.inf) != self.rhs.get(u, np.inf):
            heapq.heappush(self.open, (self._key(u), u))

    def _compute_shortest_path(self, max_expansions: int = 400000):
        n = 0
        while self.open and n < max_expansions:
            k_old, u = self.open[0]
            if (k_old >= self._key(self.s_start) and
                    self.rhs.get(self.s_start, np.inf)
                    == self.g.get(self.s_start, np.inf)):
                break
            heapq.heappop(self.open)
            n += 1
            # lazy deletion: skip entries that are already consistent
            if self.g.get(u, np.inf) == self.rhs.get(u, np.inf):
                continue
            k_new = self._key(u)
            if k_old < k_new:
                heapq.heappush(self.open, (k_new, u))
            elif self.g.get(u, np.inf) > self.rhs.get(u, np.inf):
                self.g[u] = self.rhs.get(u, np.inf)
                for v, _, _ in self._neighbours(u):
                    self._update_vertex(v)
            else:
                self.g[u] = np.inf
                self._update_vertex(u)
                for v, _, _ in self._neighbours(u):
                    self._update_vertex(v)

    # ------------------------------------------------------------------ #
    # Public interface
    # ------------------------------------------------------------------ #
    def initial_plan(self, env, start, goal):
        self.W, self.H = env.width, env.height
        self.grid = env.occupancy(self.inflation)
        self.grid[start] = self.grid[goal] = False
        self.s_start, self.s_goal = start, goal
        self.s_last = start
        self.km = 0.0
        self.g, self.rhs = {}, {goal: 0.0}
        self.open = []
        heapq.heappush(self.open, (self._key(goal), goal))
        self._compute_shortest_path()
        self._initialised = True
        return self._extract_path()

    def replan(self, env, current, goal, **kwargs):
        """Incremental repair after the dynamic occupancy has changed."""
        if not self._initialised:
            return self.initial_plan(env, current, goal)
        new_grid = env.occupancy(self.inflation)
        new_grid[current] = new_grid[goal] = False
        changed = np.argwhere(new_grid != self.grid)
        self.km += octile(self.s_last, current)
        self.s_last = current
        self.s_start = current
        self.grid = new_grid
        # Repair every vertex incident to a changed cell
        touched = set()
        for (cx, cy) in changed:
            c = (int(cx), int(cy))
            touched.add(c)
            for v, _, _ in self._neighbours(c):
                touched.add(v)
        for u in touched:
            self._update_vertex(u)
        self._compute_shortest_path()
        return self._extract_path()

    def _extract_path(self, max_len: int = 5000):
        """Greedy descent of g-values from start to goal."""
        if self.g.get(self.s_start, np.inf) == np.inf and \
                self.rhs.get(self.s_start, np.inf) == np.inf:
            return []
        path = [self.s_start]
        cur = self.s_start
        for _ in range(max_len):
            if cur == self.s_goal:
                return path
            best, best_c = None, np.inf
            for v, step, d in self._neighbours(cur):
                c = self._cost(cur, v, step, d)
                total = c + self.g.get(v, np.inf)
                if total < best_c:
                    best_c, best = total, v
            if best is None or best_c == np.inf:
                return []
            path.append(best)
            cur = best
        return []
