
from __future__ import annotations

import numpy as np


class RRTStar:

    name = "RRT*"

    def __init__(self, inflation: float = 0.6, max_iter: int = 1500,
                 step_size: float = 3.0, goal_sample_rate: float = 0.1,
                 search_radius: float = 8.0, seed: int = 0):
        self.inflation = inflation
        self.max_iter = max_iter
        self.step = step_size
        self.goal_rate = goal_sample_rate
        self.radius = search_radius
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ #
    def _collision_free(self, a: np.ndarray, b: np.ndarray) -> bool:
        """Segment collision check by sampling the occupancy grid."""
        dist = np.linalg.norm(b - a)
        n = max(2, int(dist / 0.5))
        for t in np.linspace(0.0, 1.0, n):
            p = a + t * (b - a)
            ix, iy = int(round(p[0])), int(round(p[1]))
            if not (0 <= ix < self.grid.shape[0] and 0 <= iy < self.grid.shape[1]):
                return False
            if self.grid[ix, iy]:
                return False
        return True

    def _plan(self, start, goal) -> list[tuple[float, float]]:
        start = np.asarray(start, float)
        goal = np.asarray(goal, float)
        nodes = [start]
        parents = [-1]
        costs = [0.0]
        goal_idx, goal_cost = -1, np.inf
        W, H = self.grid.shape

        for _ in range(self.max_iter):
            if self.rng.random() < self.goal_rate:
                sample = goal.copy()
            else:
                sample = self.rng.uniform([0, 0], [W - 1e-3, H - 1e-3])
            arr = np.asarray(nodes)
            d = np.linalg.norm(arr - sample, axis=1)
            nearest = int(np.argmin(d))
            direction = sample - nodes[nearest]
            dist = np.linalg.norm(direction)
            if dist < 1e-9:
                continue
            new = nodes[nearest] + direction / dist * min(self.step, dist)
            if not self._collision_free(nodes[nearest], new):
                continue
            # choose best parent inside the rewiring radius
            d_new = np.linalg.norm(arr - new, axis=1)
            near = np.where(d_new < self.radius)[0]
            best_parent, best_cost = nearest, costs[nearest] + d[nearest]
            for j in near:
                c = costs[j] + d_new[j]
                if c < best_cost and self._collision_free(nodes[j], new):
                    best_parent, best_cost = int(j), c
            nodes.append(new)
            parents.append(best_parent)
            costs.append(best_cost)
            new_idx = len(nodes) - 1
            # rewire neighbours through the new node
            for j in near:
                c = best_cost + d_new[j]
                if c < costs[j] and self._collision_free(new, nodes[j]):
                    parents[j] = new_idx
                    costs[j] = c
            # try to connect to the goal
            dg = np.linalg.norm(new - goal)
            if dg < self.step and self._collision_free(new, goal):
                c = best_cost + dg
                if c < goal_cost:
                    goal_cost = c
                    goal_idx = new_idx

        if goal_idx < 0:
            return []
        path = [tuple(goal)]
        i = goal_idx
        while i != -1:
            path.append(tuple(nodes[i]))
            i = parents[i]
        return path[::-1]

    # ------------------------------------------------------------------ #
    def initial_plan(self, env, start, goal):
        self.grid = env.occupancy(self.inflation)
        self.grid[start] = self.grid[goal] = False
        return self._plan(start, goal)

    def replan(self, env, current, goal, **kwargs):
        self.grid = env.occupancy(self.inflation)
        self.grid[current] = self.grid[goal] = False
        return self._plan(current, goal)
