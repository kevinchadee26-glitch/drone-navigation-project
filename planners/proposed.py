
from __future__ import annotations

import numpy as np

from .dstar_lite import DStarLite


def line_of_sight(grid: np.ndarray, a, b) -> bool:
    """True if the straight segment a→b only crosses free cells."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    dist = np.linalg.norm(b - a)
    n = max(2, int(dist / 0.4))
    for t in np.linspace(0.0, 1.0, n):
        p = a + t * (b - a)
        ix, iy = int(round(p[0])), int(round(p[1]))
        if not (0 <= ix < grid.shape[0] and 0 <= iy < grid.shape[1]):
            return False
        if grid[ix, iy]:
            return False
    return True


def shortcut_smooth(path, grid) -> list:
    """Greedy line-of-sight shortcutting of a grid path."""
    if len(path) < 3:
        return list(path)
    smooth = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not line_of_sight(grid, path[i], path[j]):
            j -= 1
        smooth.append(path[j])
        i = j
    return smooth


class ProposedPlanner:
    """Predictive D* Lite with APF safety layer and path smoothing."""

    name = "PD*-APF (proposed)"

    def __init__(self, inflation: float = 0.6,
                 horizon: float = 3.0, n_pred: int = 4,
                 decay: float = 0.75,
                 apf_gain: float = 1.8, apf_range: float = 3.5):
        self.inflation = inflation
        self.horizon = horizon          # seconds of look-ahead
        self.n_pred = n_pred            # number of predicted footprints
        self.decay = decay              # radius decay per prediction step
        self.apf_gain = apf_gain
        self.apf_range = apf_range
        self.backbone = DStarLite(inflation=inflation)

    # ------------------------------------------------------------------ #
    def _predicted_discs(self, env, current) -> list[tuple[np.ndarray, float]]:
        """Predicted (centre, radius) discs over the look-ahead horizon.

        Only obstacles reasonably close to the drone are predicted, and the
        disc radius shrinks geometrically with the prediction step to
        reflect growing uncertainty (avoids over-blocking the map).
        """
        discs = []
        cur = np.asarray(current, float)
        for ob in env.dynamic:
            if np.linalg.norm(ob.pos - cur) > 18.0:
                continue
            for k in range(1, self.n_pred + 1):
                h = self.horizon * k / self.n_pred
                centre = ob.predict(h)
                radius = ob.radius * (self.decay ** k)
                discs.append((centre, radius))
        return discs

    class _AugmentedEnv:
        """Wraps the true environment so that `occupancy()` also contains
        the predicted obstacle footprints (duck-typed for DStarLite)."""

        def __init__(self, env, discs):
            self._env = env
            self._discs = discs
            self.width, self.height = env.width, env.height
            self.dynamic = env.dynamic
            self.static_grid = env.static_grid

        def occupancy(self, inflation):
            return self._env.occupancy(inflation, predicted=self._discs)

    # ------------------------------------------------------------------ #
    def initial_plan(self, env, start, goal):
        aug = self._AugmentedEnv(env, self._predicted_discs(env, start))
        path = self.backbone.initial_plan(aug, start, goal)
        if not path:    # predictions may over-constrain: fall back
            path = self.backbone.initial_plan(env, start, goal)
        self._last_grid = self.backbone.grid
        return shortcut_smooth(path, self._last_grid)

    def replan(self, env, current, goal, **kwargs):
        aug = self._AugmentedEnv(env, self._predicted_discs(env, current))
        path = self.backbone.replan(aug, current, goal)
        if not path:
            path = self.backbone.replan(env, current, goal)
        self._last_grid = self.backbone.grid
        return shortcut_smooth(path, self._last_grid)

    # ------------------------------------------------------------------ #
    def local_adjust(self, env, pos: np.ndarray,
                     desired_vel: np.ndarray) -> np.ndarray:
        """APF safety layer: add repulsion from nearby dynamic obstacles."""
        force = np.zeros(2)
        for ob in env.dynamic:
            diff = pos - ob.pos
            d = np.linalg.norm(diff) - ob.radius
            if 1e-6 < d < self.apf_range:
                force += (self.apf_gain *
                          (1.0 / d - 1.0 / self.apf_range) / d ** 2 *
                          diff / np.linalg.norm(diff))
        v = desired_vel + force
        speed = np.linalg.norm(desired_vel)
        n = np.linalg.norm(v)
        if n > 1e-9:
            v = v / n * speed       # keep commanded speed, change direction
        # never let the repulsion push the drone into a static obstacle
        probe = pos + v * 0.4
        ix, iy = int(round(probe[0])), int(round(probe[1]))
        if (0 <= ix < env.width and 0 <= iy < env.height
                and env.static_grid[ix, iy]):
            return desired_vel
        return v
