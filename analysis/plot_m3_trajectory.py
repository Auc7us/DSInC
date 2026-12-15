"""Top-down trajectories of one HM3D-M3 episode for two runs, side by side.

usage (hb environment, from the repository root):
  python analysis/plot_m3_trajectory.py <m3_id> <baseline run> <run> <out.png> [--title TEXT]

Shows the navigable area, each robot's path with start (o) and end (x), goal centres (stars,
green = found) and declarations (filled triangle = correct within 1 m, hollow red = wrong).
"""
import argparse
import glob
import gzip
import json
import os
import re

import habitat_sim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import read_csv

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"]


def m3_goal_centres(split, k, m3_id):
    path = os.path.join(ROOT, "data", f"objectnav_hm3d_m3{split}_k{k}", "val", "m3_episodes.json.gz")
    with gzip.open(path, "rt") as fh:
        ep = next(e for e in json.load(fh)["episodes"] if e["episode_id"] == m3_id)
    return [g["position"] for g in ep["goals_set"]]


def find(m3_id, run_dir):
    pattern = os.path.join(run_dir, "**", "logs", "eval_s*", "episode_metrics.csv")
    for path in glob.glob(pattern, recursive=True):
        shard_dir = os.path.dirname(path)
        for r in read_csv(path):
            if r.get("m3_id") != m3_id:
                continue
            key = f"{os.path.basename(shard_dir)}:{r['episode_index']}"
            with open(os.path.join(shard_dir, "goals.jsonl")) as fh:
                goal = next(g for g in map(json.loads, fh) if g["episode"] == key)
            split, k = re.search(r"(mini|rest)_k(\d)", path).groups()
            goal["goal_centers"] = m3_goal_centres(split, k, m3_id)
            traj = [t for t in read_csv(os.path.join(shard_dir, "traj.csv")) if t["episode"] == key]
            return r, goal, traj
    raise SystemExit(f"{m3_id} not found in {run_dir}")


def topdown(scene, y):
    """Navigable area at height y from the scene navmesh, or None if it cannot be loaded."""
    pf = habitat_sim.PathFinder()
    if not pf.load_nav_mesh(scene.replace(".glb", ".navmesh")):
        return None
    mpp = 0.05
    grid = np.asarray(pf.get_topdown_view(mpp, y + 0.1))
    return grid, pf.get_bounds()[0], mpp


def panel(ax, r, goal, traj, title):
    ys = [float(t["y"]) for t in traj if t["y"]]
    view = topdown(goal["scene"], float(np.median(ys)) if ys else 0.0)
    if view is not None:
        grid, lo, mpp = view
        ext = [lo[0], lo[0] + grid.shape[1] * mpp, lo[2] + grid.shape[0] * mpp, lo[2]]
        ax.imshow(grid, cmap="Greys", vmin=-0.6, vmax=1.6, extent=ext)
    k = len(r["m3_path_lengths"].split("|"))
    for a in range(k):
        p = [(float(t["x"]), float(t["z"])) for t in traj if int(t["agent"]) == a]
        if not p:
            continue
        p = np.asarray(p)
        ax.plot(p[:, 0], p[:, 1], "-", color=COLORS[a % 5], lw=1.6, label=f"robot {a + 1}")
        ax.plot(*p[0], "o", color=COLORS[a % 5], ms=7, mec="k")
        ax.plot(*p[-1], "X", color=COLORS[a % 5], ms=8, mec="k")
    names, found = r["mo_targets"].split("|"), r["mo_found"].split("|")
    mods = r["m3_modalities"].split("|")
    for i, c in enumerate(goal["goal_centers"]):
        ok = found[i] == "1"
        ax.plot(c[0], c[2], "*", ms=16, color="#2ca02c" if ok else "#d62728", mec="k")
        ax.annotate(f"{names[i]} ({mods[i]})", (c[0], c[2]), xytext=(4, 4), textcoords="offset points", fontsize=7)
    pos = {(int(t["agent"]), int(t["step"])): (float(t["x"]), float(t["z"])) for t in traj}
    for d in filter(None, r["mo_decls"].split(";")):
        rob, tg, st, dist = d.split(":")
        xy = pos.get((int(rob) - 1, int(st))) or pos.get((int(rob) - 1, int(st) - 1))
        if xy is None:
            continue
        good = float(dist) <= 1.0
        ax.plot(*xy, "^", ms=9, mfc=COLORS[(int(rob) - 1) % 5] if good else "none",
                mec="k" if good else "#d62728", mew=1.8)
        if not good:
            ax.annotate(f"wrong '{names[int(tg)]}' ({float(dist):.1f} m)", xy, xytext=(4, -10),
                        textcoords="offset points", fontsize=7, color="#d62728")
    T = max(float(x) for x in r["m3_path_lengths"].split("|") if x)
    ax.set_title(f"{title}\nfound {found.count('1')}/{len(found)}, makespan {T:.1f} m, "
                 f"declarations {r['mo_num_decls']}", fontsize=9)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    allp = np.asarray([(float(t["x"]), float(t["z"])) for t in traj] +
                      [(c[0], c[2]) for c in goal["goal_centers"]])
    pad = 1.5
    ax.set_xlim(allp[:, 0].min() - pad, allp[:, 0].max() + pad)
    ax.set_ylim(allp[:, 1].max() + pad, allp[:, 1].min() - pad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("m3_id")
    ap.add_argument("baseline")
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.5))
    for ax, run, label in ((axs[0], a.baseline, "No communication"), (axs[1], a.run, "DSInC")):
        panel(ax, *find(a.m3_id, run), label)
    axs[0].legend(loc="lower left", fontsize=7)
    fig.suptitle(a.title or a.m3_id, fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out, dpi=200)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
