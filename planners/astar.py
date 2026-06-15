
from __future__ import annotations

import heapq
import numpy as np

SQRT2 = np.sqrt(2.0)
MOVES = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
         (1, 1, SQRT2), (1, -1, SQRT2), (-1, 1, SQRT2), (-1, -1, SQRT2)]


def octile(a: tuple[int, int], b: tuple[int, int]) -> float:
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    return (dx + dy) + (SQRT2 - 2.0) * min(dx, dy)


def astar_search(grid: np.ndarray, start: tuple[int, int],
                 goal: tuple[int, int],
                 cost_map: np.ndarray | None = None) -> list[tuple[int, int]]:
    """Standard A* on a boolean occupancy grid (True = blocked).

    Parameters
    ----------
    cost_map : optional float array of *additional* per-cell traversal cost
        (used by the proposed planner's soft predictive penalties).

    Returns
    -------
    list of (x, y) cells from start to goal, or [] when no path exists.
    """
    W, H = grid.shape
    if grid[start] or grid[goal]:
        return []
    g = {start: 0.0}
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    open_heap = [(octile(start, goal), 0.0, start)]
    closed = set()
    while open_heap:
        f, gc, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue
        if cur == goal:
            path = [cur]
            while cur in parent:
                cur = parent[cur]
                path.append(cur)
            return path[::-1]
        closed.add(cur)
        cx, cy = cur
        for dx, dy, step in MOVES:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < W and 0 <= ny < H):
                continue
            if grid[nx, ny]:
                continue
            # forbid diagonal corner cutting
            if dx and dy and (grid[cx + dx, cy] or grid[cx, cy + dy]):
                continue
            extra = cost_map[nx, ny] if cost_map is not None else 0.0
            ng = gc + step + extra
            n = (nx, ny)
            if ng < g.get(n, np.inf):
                g[n] = ng
                parent[n] = cur
                heapq.heappush(open_heap, (ng + octile(n, goal), ng, n))
    return []


class AStarPlanner:
    """A* baseline with full replanning on path invalidation."""

    name = "A*"

    def __init__(self, inflation: float = 0.6):
        self.inflation = inflation

    def initial_plan(self, env, start, goal):
        grid = env.occupancy(self.inflation)
        grid[start] = grid[goal] = False
        return astar_search(grid, start, goal)

    def replan(self, env, current, goal, **kwargs):
        grid = env.occupancy(self.inflation)
        grid[current] = grid[goal] = False
        return astar_search(grid, current, goal)
