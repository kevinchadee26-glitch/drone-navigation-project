
from __future__ import annotations

import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

from environment import Environment
from simulator import Simulator
from experiments import make_planner, PLANNERS, DENSITIES, WORLD

COLORS = {"A*": "#1f77b4", "D* Lite": "#ff7f0e",
          "RRT*": "#2ca02c", "PD*-APF (proposed)": "#d62728"}


# ---------------------------------------------------------------------- #
# Environment / trajectory plots
# ---------------------------------------------------------------------- #
def draw_env(ax, env: Environment, show_dynamic=True):
    ax.imshow(env.static_grid.T, origin="lower", cmap="Greys",
              alpha=0.85, extent=(-0.5, env.width - 0.5,
                                  -0.5, env.height - 0.5))
    if show_dynamic:
        for ob in env.dynamic:
            ax.add_patch(Circle(ob.pos, ob.radius, color="#cc4444",
                                alpha=0.65, zorder=3))
            ax.arrow(*ob.pos, *(ob.vel * 1.6), head_width=0.6,
                     color="#882222", zorder=4)
    ax.plot(*env.start, "g^", ms=11, zorder=5, label="start")
    ax.plot(*env.goal, "b*", ms=14, zorder=5, label="goal")
    ax.set_xlim(-0.5, env.width - 0.5)
    ax.set_ylim(-0.5, env.height - 0.5)
    ax.set_aspect("equal")
    ax.set_xticks([]), ax.set_yticks([])


def fig_environment(seed=2, n_dynamic=8, path="results/figures/fig_env.png"):
    env = Environment(n_dynamic=n_dynamic,
                      rng=np.random.default_rng(seed), **WORLD)
    fig, ax = plt.subplots(figsize=(6, 6))
    draw_env(ax, env)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("Simulated cluttered environment "
                 "(grey: static, red: dynamic obstacles)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_trajectories(seed=2, n_dynamic=8,
                     path="results/figures/fig_trajectories.png"):
    fig, axes = plt.subplots(2, 2, figsize=(11, 11))
    for ax, pname in zip(axes.ravel(), PLANNERS):
        env = Environment(n_dynamic=n_dynamic,
                          rng=np.random.default_rng(seed), **WORLD)
        planner = make_planner(pname, seed)
        sim = Simulator(periodic_replan=1.0 if "proposed" in pname else None)
        res = sim.run(planner, env, seed=seed, record_traj=True)
        draw_env(ax, env)
        if res.trajectory:
            tr = np.asarray(res.trajectory)
            ax.plot(tr[:, 0], tr[:, 1], "-", lw=2,
                    color=COLORS[pname], zorder=6)
        status = ("success" if res.success else
                  "collision" if res.collided else
                  "timeout" if res.timed_out else "no path")
        ax.set_title(f"{pname}  |  {status}, length={res.path_length:.1f}, "
                     f"replans={res.n_replans}", fontsize=10)
    fig.suptitle("Executed trajectories (identical environment, seed=2, "
                 "8 dynamic obstacles); obstacles shown at final positions",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_prediction(seed=2, n_dynamic=8,
                   path="results/figures/fig_prediction.png"):
    """Illustrate the predictive inflation of the proposed planner."""
    from planners.proposed import ProposedPlanner
    env = Environment(n_dynamic=n_dynamic,
                      rng=np.random.default_rng(seed), **WORLD)
    pl = ProposedPlanner()
    discs = pl._predicted_discs(env, env.start)
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    draw_env(ax, env)
    for c, r in discs:
        ax.add_patch(Circle(c, r, fill=False, ls="--",
                            color="#d62728", alpha=0.7, zorder=4))
    ax.set_title("PD*-APF predictive inflation: dashed discs are predicted\n"
                 "obstacle footprints over the 3 s horizon (decaying radius)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------- #
# Aggregate metric plots from results.csv
# ---------------------------------------------------------------------- #
def _load(path="results/results.csv"):
    with open(path) as f:
        return list(csv.DictReader(f))


def _agg(rows, planner, density, key, success_only=False):
    sub = [r for r in rows if r["planner"] == planner
           and r["density"] == density]
    if success_only:
        sub = [r for r in sub if r["success"] == "1"]
    vals = [float(r[key]) for r in sub if r[key] != ""]
    if not vals:
        return (np.nan, np.nan)
    if key in ("success", "collided"):          # binary outcome -> SE of p
        p = float(np.mean(vals))
        se = float(np.sqrt(p * (1 - p) / max(len(vals), 1)))
        return (p, se)
    return (float(np.mean(vals)), float(np.std(vals)))


def _grouped_bar(rows, key, ylabel, title, fname, success_only=False,
                 scale=1.0):
    densities = list(DENSITIES.keys())
    x = np.arange(len(densities))
    width = 0.2
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, p in enumerate(PLANNERS):
        means, stds = [], []
        for d in densities:
            m, s = _agg(rows, p, d, key, success_only)
            means.append(m * scale)
            stds.append(s * scale)
        ax.bar(x + (i - 1.5) * width, means, width, yerr=stds, capsize=3,
               label=p, color=COLORS[p], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{d}\n({DENSITIES[d]} moving obs.)"
                        for d in densities])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"results/figures/{fname}", dpi=160)
    plt.close(fig)


def all_metric_figures():
    rows = _load()
    _grouped_bar(rows, "success", "Success rate", 
                 "Mission success rate vs dynamic obstacle density",
                 "fig_success.png")
    _grouped_bar(rows, "collided", "Collision rate",
                 "Collision rate vs dynamic obstacle density",
                 "fig_collisions.png")
    _grouped_bar(rows, "path_length", "Path length (cells)",
                 "Travelled path length (successful runs)",
                 "fig_pathlen.png", success_only=True)
    _grouped_bar(rows, "mean_replan_time_ms", "Mean replan time (ms)",
                 "Mean replanning time per event",
                 "fig_replantime.png")
    _grouped_bar(rows, "total_plan_time_ms", "Total planning time (ms)",
                 "Total planning time per mission",
                 "fig_totaltime.png")
    _grouped_bar(rows, "n_replans", "Replanning events",
                 "Number of replanning events per mission",
                 "fig_replans.png")
    _grouped_bar(rows, "smoothness_rad_per_cell", "Heading change (rad/cell)",
                 "Path smoothness, lower is better (successful runs)",
                 "fig_smoothness.png", success_only=True)


if __name__ == "__main__":
    fig_environment()
    fig_trajectories()
    fig_prediction()
    all_metric_figures()
    print("Figures written to results/figures/")
