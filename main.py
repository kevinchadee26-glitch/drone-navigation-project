
from __future__ import annotations

import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from environment import Environment
from simulator import Simulator
from experiments import WORLD
from planners import AStarPlanner, DStarLite, RRTStar, ProposedPlanner
from visualize import draw_env, COLORS

PLANNER_MAP = {
    "astar": lambda s: AStarPlanner(),
    "dstar": lambda s: DStarLite(),
    "rrtstar": lambda s: RRTStar(seed=s),
    "proposed": lambda s: ProposedPlanner(),
}


def main():
    ap = argparse.ArgumentParser(description="Drone navigation demo")
    ap.add_argument("--planner", choices=PLANNER_MAP.keys(),
                    default="proposed")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--dynamic", type=int, default=8,
                    help="number of dynamic obstacles")
    args = ap.parse_args()

    env = Environment(n_dynamic=args.dynamic,
                      rng=np.random.default_rng(args.seed), **WORLD)
    planner = PLANNER_MAP[args.planner](args.seed)
    sim = Simulator(
        periodic_replan=1.0 if args.planner == "proposed" else None)
    res = sim.run(planner, env, seed=args.seed, record_traj=True)

    print(f"\nPlanner          : {planner.name}")
    print(f"Outcome          : "
          f"{'SUCCESS' if res.success else 'COLLISION' if res.collided else 'TIMEOUT/NO PATH'}")
    print(f"Path length      : {res.path_length:.2f} cells")
    print(f"Time to goal     : {res.time_to_goal:.1f} s")
    print(f"Replans          : {res.n_replans}")
    print(f"Initial plan time: {res.initial_plan_time*1e3:.2f} ms")
    print(f"Mean replan time : {res.mean_replan_time*1e3:.2f} ms")
    print(f"Smoothness       : {res.smoothness:.4f} rad/cell")

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    draw_env(ax, env)
    if res.trajectory:
        tr = np.asarray(res.trajectory)
        ax.plot(tr[:, 0], tr[:, 1], lw=2,
                color=COLORS.get(planner.name, "k"))
    ax.set_title(f"{planner.name} demo (seed={args.seed})")
    out = f"results/figures/demo_{args.planner}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"\nTrajectory figure saved to {out}")


if __name__ == "__main__":
    main()
