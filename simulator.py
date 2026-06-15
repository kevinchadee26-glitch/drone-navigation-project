
from __future__ import annotations

import time
import numpy as np
from dataclasses import dataclass, field

from environment import Environment


@dataclass
class TrialResult:
    planner: str
    seed: int
    n_dynamic: int
    success: bool = False
    collided: bool = False
    timed_out: bool = False
    no_path: bool = False
    path_length: float = 0.0
    time_to_goal: float = 0.0
    n_replans: int = 0
    initial_plan_time: float = 0.0
    total_replan_time: float = 0.0
    replan_times: list = field(default_factory=list)
    smoothness: float = 0.0           # mean |heading change| per metre
    min_clearance: float = np.inf
    trajectory: list = field(default_factory=list)

    @property
    def mean_replan_time(self):
        return float(np.mean(self.replan_times)) if self.replan_times else 0.0


class Simulator:

    def __init__(self, dt: float = 0.2, drone_speed: float = 2.0,
                 drone_radius: float = 0.4, lookahead: int = 8,
                 max_time: float = 120.0, goal_tol: float = 1.2,
                 periodic_replan: float | None = None):
        self.dt = dt
        self.speed = drone_speed
        self.r = drone_radius
        self.lookahead = lookahead
        self.max_time = max_time
        self.goal_tol = goal_tol
        self.periodic_replan = periodic_replan   # seconds, or None

    # ------------------------------------------------------------------ #
    @staticmethod
    def densify(path, res: float = 1.0) -> list:
        """Resample a waypoint path at ~`res` spacing so that collision
        look-ahead checks and waypoint tracking see every traversed cell
        (RRT* and smoothed paths return sparse waypoints)."""
        if len(path) < 2:
            return list(path)
        out = [tuple(map(float, path[0]))]
        for a, b in zip(path[:-1], path[1:]):
            a = np.asarray(a, float)
            b = np.asarray(b, float)
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / res)))
            for k in range(1, n + 1):
                out.append(tuple(a + (b - a) * k / n))
        return out

    def _path_blocked(self, env, path, idx) -> bool:
        """Check the next `lookahead` waypoints against current obstacles."""
        dyn = env.dynamic_grid(inflation=self.r)
        end = min(len(path), idx + self.lookahead)
        for k in range(idx, end):
            x, y = int(round(path[k][0])), int(round(path[k][1]))
            if 0 <= x < env.width and 0 <= y < env.height and dyn[x, y]:
                return True
        return False

    @staticmethod
    def _heading_changes(traj) -> float:
        traj = np.asarray(traj)
        if len(traj) < 3:
            return 0.0
        v = np.diff(traj, axis=0)
        ang = np.arctan2(v[:, 1], v[:, 0])
        d = np.abs(np.diff(np.unwrap(ang)))
        length = np.sum(np.linalg.norm(v, axis=1))
        return float(np.sum(d) / max(length, 1e-9))

    # ------------------------------------------------------------------ #
    def run(self, planner, env: Environment, seed: int = 0,
            record_traj: bool = False) -> TrialResult:
        res = TrialResult(planner=planner.name, seed=seed,
                          n_dynamic=len(env.dynamic))
        start = env.start
        goal = env.goal
        pos = np.asarray(start, float)

        t0 = time.perf_counter()
        path = planner.initial_plan(env, start, goal)
        res.initial_plan_time = time.perf_counter() - t0
        path = self.densify(path)
        if not path:
            res.no_path = True
            return res

        idx = 1                              # next waypoint index
        traj = [pos.copy()]
        last_periodic = 0.0

        while env.time < self.max_time:
            # ---- goal test -------------------------------------------- #
            if np.linalg.norm(pos - np.asarray(goal, float)) < self.goal_tol:
                res.success = True
                break

            # ---- replanning triggers ---------------------------------- #
            need = self._path_blocked(env, path, idx)
            if (self.periodic_replan is not None and
                    env.time - last_periodic >= self.periodic_replan):
                need = True
            if need:
                cell = (int(round(pos[0])), int(round(pos[1])))
                t0 = time.perf_counter()
                new_path = planner.replan(env, cell, goal)
                dt_plan = time.perf_counter() - t0
                res.replan_times.append(dt_plan)
                res.total_replan_time += dt_plan
                res.n_replans += 1
                last_periodic = env.time
                if new_path:
                    path, idx = self.densify(new_path), 1
                # if replanning fails we keep flying the stale path and
                # retry on the next step (obstacle may move away)

            # ---- waypoint tracking ------------------------------------ #
            if idx >= len(path):
                idx = len(path) - 1
            target = np.asarray(path[idx], float)
            direction = target - pos
            dist = np.linalg.norm(direction)
            if dist < 0.3 and idx < len(path) - 1:
                idx += 1
                target = np.asarray(path[idx], float)
                direction = target - pos
                dist = np.linalg.norm(direction)
            vel = (direction / dist * self.speed) if dist > 1e-9 \
                else np.zeros(2)

            # APF safety layer (proposed planner only)
            if hasattr(planner, "local_adjust"):
                vel = planner.local_adjust(env, pos, vel)

            new_pos = pos + vel * self.dt
            res.path_length += float(np.linalg.norm(new_pos - pos))
            pos = new_pos
            traj.append(pos.copy())

            # ---- world update & safety check -------------------------- #
            env.step(self.dt)
            res.min_clearance = min(res.min_clearance,
                                    env.min_clearance(pos))
            if env.in_collision(pos, self.r):
                res.collided = True
                break
        else:
            res.timed_out = True

        if env.time >= self.max_time and not res.success:
            res.timed_out = True
        res.time_to_goal = env.time
        res.smoothness = self._heading_changes(traj)
        if record_traj:
            res.trajectory = [tuple(p) for p in traj]
        return res
