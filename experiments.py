
from __future__ import annotations

import csv
import copy
import numpy as np

from environment import Environment
from simulator import Simulator
from planners import AStarPlanner, DStarLite, RRTStar, ProposedPlanner

DENSITIES = {"low": 4, "medium": 8, "high": 12}   # number of dynamic obstacles
N_SEEDS = 15
WORLD = dict(width=50, height=50, n_static=14)


def make_planner(name: str, seed: int):
    if name == "A*":
        return AStarPlanner()
    if name == "D* Lite":
        return DStarLite()
    if name == "RRT*":
        return RRTStar(seed=seed)
    if name == "PD*-APF (proposed)":
        return ProposedPlanner()
    raise ValueError(name)


PLANNERS = ["A*", "D* Lite", "RRT*", "PD*-APF (proposed)"]


def run_all(out_csv: str = "results/results.csv",
            n_seeds: int = N_SEEDS, verbose: bool = True):
    rows = []
    for density, n_dyn in DENSITIES.items():
        for seed in range(n_seeds):
            for pname in PLANNERS:
                rng = np.random.default_rng(seed)
                env = Environment(n_dynamic=n_dyn, rng=rng, **WORLD)
                planner = make_planner(pname, seed)
                sim = Simulator(
                    periodic_replan=1.0 if "proposed" in pname else None)
                res = sim.run(planner, env, seed=seed)
                rows.append({
                    "planner": pname, "density": density, "seed": seed,
                    "n_dynamic": n_dyn,
                    "success": int(res.success),
                    "collided": int(res.collided),
                    "timed_out": int(res.timed_out),
                    "no_path": int(res.no_path),
                    "path_length": round(res.path_length, 3),
                    "time_to_goal": round(res.time_to_goal, 3),
                    "n_replans": res.n_replans,
                    "initial_plan_time_ms":
                        round(res.initial_plan_time * 1e3, 3),
                    "mean_replan_time_ms":
                        round(res.mean_replan_time * 1e3, 3),
                    "total_plan_time_ms":
                        round((res.initial_plan_time
                               + res.total_replan_time) * 1e3, 3),
                    "smoothness_rad_per_cell": round(res.smoothness, 4),
                    "min_clearance": round(float(res.min_clearance), 3)
                    if np.isfinite(res.min_clearance) else "",
                })
                if verbose:
                    print(f"[{density:6s} seed={seed:2d}] {pname:20s} "
                          f"success={res.success} collided={res.collided} "
                          f"len={res.path_length:6.1f} "
                          f"replans={res.n_replans}")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summarise(rows)
    return rows


def summarise(rows, out_csv: str = "results/summary.csv"):
    keys = ["success", "collided", "path_length", "time_to_goal",
            "n_replans", "initial_plan_time_ms", "mean_replan_time_ms",
            "total_plan_time_ms", "smoothness_rad_per_cell"]
    out = []
    for density in DENSITIES:
        for pname in PLANNERS:
            sub = [r for r in rows
                   if r["planner"] == pname and r["density"] == density]
            succ = [r for r in sub if r["success"]]
            entry = {"planner": pname, "density": density, "n": len(sub)}
            for k in keys:
                if k in ("success", "collided"):
                    vals = [r[k] for r in sub]
                elif k in ("path_length", "time_to_goal",
                           "smoothness_rad_per_cell"):
                    vals = [r[k] for r in succ] or [np.nan]
                else:
                    vals = [r[k] for r in sub]
                entry[f"{k}_mean"] = round(float(np.nanmean(vals)), 4)
                entry[f"{k}_std"] = round(float(np.nanstd(vals)), 4)
            out.append(entry)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"\nSummary written to {out_csv}")
    return out


if __name__ == "__main__":
    run_all()
