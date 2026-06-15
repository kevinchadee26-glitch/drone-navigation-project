
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field


@dataclass
class DynamicObstacle:
    """A moving circular obstacle with constant speed (bouncing walls)."""
    pos: np.ndarray          # (x, y) float
    vel: np.ndarray          # (vx, vy) float, cells / second
    radius: float

    def step(self, dt: float, width: float, height: float,
             static_grid: np.ndarray | None = None) -> None:
        """Advance the obstacle by dt seconds, bouncing off boundaries."""
        self.pos = self.pos + self.vel * dt
        # Bounce off the outer walls
        for k, limit in ((0, width), (1, height)):
            if self.pos[k] - self.radius < 0:
                self.pos[k] = self.radius
                self.vel[k] = abs(self.vel[k])
            elif self.pos[k] + self.radius > limit:
                self.pos[k] = limit - self.radius
                self.vel[k] = -abs(self.vel[k])

    def predict(self, horizon: float) -> np.ndarray:
        """Linear extrapolation of position `horizon` seconds ahead."""
        return self.pos + self.vel * horizon


class Environment:
    """A 2D world with static and dynamic obstacles.

    Parameters
    ----------
    width, height : int
        Size of the world in cells.
    n_static : int
        Number of random static obstacles (mix of rectangles / circles).
    n_dynamic : int
        Number of moving circular obstacles.
    rng : np.random.Generator
        Seeded random generator for reproducibility.
    """

    def __init__(self, width: int = 50, height: int = 50,
                 n_static: int = 14, n_dynamic: int = 6,
                 obstacle_speed: tuple[float, float] = (0.5, 1.3),
                 obstacle_radius: tuple[float, float] = (1.0, 2.0),
                 rng: np.random.Generator | None = None):
        self.width = width
        self.height = height
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.static_grid = np.zeros((width, height), dtype=bool)
        self.static_shapes: list[dict] = []
        self.dynamic: list[DynamicObstacle] = []
        self.time = 0.0

        self._generate_static(n_static)
        self.start, self.goal = self._sample_start_goal()
        self._generate_dynamic(n_dynamic, obstacle_speed, obstacle_radius)

    # ------------------------------------------------------------------ #
    # World generation
    # ------------------------------------------------------------------ #
    def _generate_static(self, n_static: int) -> None:
        xs, ys = np.meshgrid(np.arange(self.width), np.arange(self.height),
                             indexing="ij")
        for _ in range(n_static):
            if self.rng.random() < 0.5:           # rectangle
                w = int(self.rng.integers(3, 9))
                h = int(self.rng.integers(3, 9))
                x0 = int(self.rng.integers(2, self.width - w - 2))
                y0 = int(self.rng.integers(2, self.height - h - 2))
                self.static_grid[x0:x0 + w, y0:y0 + h] = True
                self.static_shapes.append(
                    {"type": "rect", "x": x0, "y": y0, "w": w, "h": h})
            else:                                  # circle
                r = float(self.rng.uniform(1.5, 4.0))
                cx = float(self.rng.uniform(r + 2, self.width - r - 2))
                cy = float(self.rng.uniform(r + 2, self.height - r - 2))
                mask = (xs - cx) ** 2 + (ys - cy) ** 2 <= r ** 2
                self.static_grid |= mask
                self.static_shapes.append(
                    {"type": "circle", "cx": cx, "cy": cy, "r": r})

    def _sample_start_goal(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """Pick free start/goal cells in opposite corners regions."""
        def sample(region):
            for _ in range(500):
                x = int(self.rng.integers(*region[0]))
                y = int(self.rng.integers(*region[1]))
                if not self.static_grid[x, y]:
                    return (x, y)
            raise RuntimeError("Could not sample a free start/goal cell")
        start = sample(((1, max(2, self.width // 6)),
                        (1, max(2, self.height // 6))))
        goal = sample(((self.width - self.width // 6, self.width - 1),
                       (self.height - self.height // 6, self.height - 1)))
        return start, goal

    def _generate_dynamic(self, n_dynamic, speed_range, radius_range) -> None:
        for _ in range(n_dynamic):
            for _ in range(300):
                r = float(self.rng.uniform(*radius_range))
                p = self.rng.uniform([r + 1, r + 1],
                                     [self.width - r - 1, self.height - r - 1])
                # Keep moving obstacles away from start & goal at t = 0
                if (np.linalg.norm(p - np.array(self.start)) < 6 or
                        np.linalg.norm(p - np.array(self.goal)) < 6):
                    continue
                ix, iy = int(p[0]), int(p[1])
                if self.static_grid[ix, iy]:
                    continue
                ang = self.rng.uniform(0, 2 * np.pi)
                spd = self.rng.uniform(*speed_range)
                self.dynamic.append(DynamicObstacle(
                    pos=p.astype(float),
                    vel=spd * np.array([np.cos(ang), np.sin(ang)]),
                    radius=r))
                break

    # ------------------------------------------------------------------ #
    # Simulation step
    # ------------------------------------------------------------------ #
    def step(self, dt: float) -> None:
        """Advance all dynamic obstacles by dt seconds."""
        self.time += dt
        for ob in self.dynamic:
            ob.step(dt, self.width, self.height, self.static_grid)

    # ------------------------------------------------------------------ #
    # Occupancy queries
    # ------------------------------------------------------------------ #
    def dynamic_grid(self, inflation: float = 0.5,
                     predicted: list[tuple[np.ndarray, float]] | None = None
                     ) -> np.ndarray:
        """Boolean grid of cells covered by dynamic obstacles (inflated).

        Parameters
        ----------
        inflation : float
            Extra radius added around every obstacle (drone radius + margin).
        predicted : optional list of (centre, radius) discs to rasterise in
            addition to the current obstacle footprints (used by the
            predictive planner).
        """
        grid = np.zeros_like(self.static_grid)
        discs = [(ob.pos, ob.radius + inflation) for ob in self.dynamic]
        if predicted:
            discs += [(c, r + inflation) for c, r in predicted]
        for centre, rad in discs:
            x0 = max(0, int(np.floor(centre[0] - rad)))
            x1 = min(self.width - 1, int(np.ceil(centre[0] + rad)))
            y0 = max(0, int(np.floor(centre[1] - rad)))
            y1 = min(self.height - 1, int(np.ceil(centre[1] + rad)))
            if x1 < x0 or y1 < y0:
                continue
            xs, ys = np.meshgrid(np.arange(x0, x1 + 1),
                                 np.arange(y0, y1 + 1), indexing="ij")
            mask = (xs - centre[0]) ** 2 + (ys - centre[1]) ** 2 <= rad ** 2
            grid[x0:x1 + 1, y0:y1 + 1] |= mask
        return grid

    def occupancy(self, inflation: float = 0.5,
                  predicted=None) -> np.ndarray:
        """Combined static + dynamic occupancy grid (True = blocked)."""
        return self.static_grid | self.dynamic_grid(inflation, predicted)

    def in_collision(self, pos: np.ndarray, drone_radius: float = 0.4) -> bool:
        """True if a drone of given radius at `pos` collides with anything."""
        x, y = pos
        if not (0 <= x < self.width and 0 <= y < self.height):
            return True
        ix, iy = int(round(x)), int(round(y))
        if not (0 <= ix < self.width and 0 <= iy < self.height):
            return True
        if self.static_grid[ix, iy]:
            return True
        for ob in self.dynamic:
            if np.linalg.norm(pos - ob.pos) < ob.radius + drone_radius:
                return True
        return False

    def min_clearance(self, pos: np.ndarray) -> float:
        """Distance from `pos` to the closest dynamic obstacle surface."""
        if not self.dynamic:
            return np.inf
        return min(np.linalg.norm(pos - ob.pos) - ob.radius
                   for ob in self.dynamic)
