"""Single-target ObjectNav metrics (HM3D, MP3D), paired over episodes run by every arm.

usage:
  python analysis/objectnav.py compare  <baseline run> <run> [<run> ...]
  python analysis/objectnav.py failures <run> [<run> ...]
  python analysis/objectnav.py overlap  <baseline run> <run>

A run is a directory written by scripts/run_experiment.sh, e.g. runs/objnav_dsinc/seed1, or
runs/objnav_dsinc to pool every seed (episodes are then paired within each seed).

SR@1m   some robot stopped within 1 m (geodesic) of a goal view point
SR      Habitat success: some robot stopped within 0.2 m of a goal view point
SPL     Habitat SPL of the successful robot
CIs are 95% paired percentile-bootstrap intervals (3000 resamples).
"""
import collections
import json
import math
import os
import sys

from common import metric_files, paired_ci, read_csv, seed_of

REACH_M = 1.0


def _stop_dist(row):
    vals = [float(x) for x in row.get("native_stop_dist", "").split("|") if x not in ("", "nan")]
    return min(vals) if vals else math.nan


def load(run_dir, with_traj=False):
    episodes = {}
    for path in metric_files(run_dir):
        shard_dir = os.path.dirname(path)
        shard = os.path.basename(shard_dir)
        seed = seed_of(path)
        min_dist = collections.defaultdict(lambda: math.inf)
        if with_traj and os.path.exists(os.path.join(shard_dir, "traj.csv")):
            for t in read_csv(os.path.join(shard_dir, "traj.csv")):
                if t["geo_dist"]:
                    min_dist[t["episode"]] = min(min_dist[t["episode"]], float(t["geo_dist"]))
        for r in read_csv(path):
            key = (seed, r["scene"].split("/")[-2], r["episode_id"])
            tag = f"{shard}:{r['episode_index']}"
            r["_has_traj"] = tag in min_dist
            r["_min_goal_dist"] = min_dist[tag]
            episodes[key] = r
    return episodes


def sr1m(r):
    return float(_stop_dist(r) <= REACH_M)


def sr(r):
    return float(float(r["habitat_success_metric"] or 0) > 0.5)


def spl(r):
    return float(r["spl_metric"] or 0)


def compare(runs):
    data = [load(r) for r in runs]
    keys = sorted(set.intersection(*(set(d) for d in data)))
    print(f"paired episodes: {len(keys)}")
    for name, fn in (("SR@1m", sr1m), ("SR", sr), ("SPL", spl)):
        base = [100 * fn(data[0][k]) for k in keys]
        print(f"\n{name}\n  {runs[0]}: {sum(base) / len(keys):.1f}")
        for run, d in zip(runs[1:], data[1:]):
            arm = [100 * fn(d[k]) for k in keys]
            mean, lo, hi = paired_ci([a - b for a, b in zip(arm, base)])
            wins = sum(a > b for a, b in zip(arm, base))
            losses = sum(a < b for a, b in zip(arm, base))
            extra = f"  win/loss {wins}/{losses}" if name != "SPL" else ""
            print(f"  {run}: {sum(arm) / len(keys):.1f}  diff {mean:+.1f} [{lo:+.1f}, {hi:+.1f}]{extra}")


def failure_class(r):
    d = _stop_dist(r)
    reached = r["_min_goal_dist"] <= REACH_M
    if d <= REACH_M:
        return "success"
    if not math.isnan(d):
        return "wrong stop after reaching" if reached else "wrong stop before reaching"
    return "reached, never stopped" if reached else "never within 1 m"


def failures(runs):
    data = [load(r, with_traj=True) for r in runs]
    keys = sorted(set.intersection(*(set(d) for d in data)))
    keys = [k for k in keys if all(d[k]["_has_traj"] for d in data)]
    print(f"paired episodes: {len(keys)}")
    classes = ["success", "wrong stop after reaching", "wrong stop before reaching",
               "reached, never stopped", "never within 1 m"]
    for run, d in zip(runs, data):
        counts = collections.Counter(failure_class(d[k]) for k in keys)
        print(f"\n{run}")
        for c in classes:
            print(f"  {c:28s} {counts[c]:5d}  ({100 * counts[c] / len(keys):5.1f}%)")
    if len(runs) > 1:
        print()
        base = [failure_class(data[0][k]) == "never within 1 m" for k in keys]
        for run, d in zip(runs[1:], data[1:]):
            arm = [failure_class(d[k]) == "never within 1 m" for k in keys]
            mean, lo, hi = paired_ci([100 * (a - b) for a, b in zip(arm, base)])
            print(f"never within 1 m, {run} vs {runs[0]}: {mean:+.1f} pp [{lo:+.1f}, {hi:+.1f}]")


def overlap(runs):
    a, b = (load(r) for r in runs)

    def val(r, col):
        x = r.get(col, "")
        return float(x) if x not in ("", "nan") else math.nan

    keys = sorted(k for k in set(a) & set(b)
                  if not (math.isnan(val(a[k], "grid_iou")) or math.isnan(val(b[k], "grid_iou"))))
    long = [k for k in keys if float(a[k]["episode_steps"]) > 100 and float(b[k]["episode_steps"]) > 100]

    def rel_change(ks, col):
        ma = sum(val(a[k], col) for k in ks) / len(ks)
        mb = sum(val(b[k], col) for k in ks) / len(ks)
        return ma, mb, 100 * (mb / ma - 1)

    def boot(ks, col, resamples=3000):
        import random
        rng = random.Random(0)
        n = len(ks)
        out = sorted(rel_change([ks[rng.randrange(n)] for _ in range(n)], col)[2] for _ in range(resamples))
        return out[int(0.025 * resamples)], out[int(0.975 * resamples)]

    for label, ks in (("both arms > 100 steps", long), ("all episodes", keys)):
        print(f"\n{label} (n={len(ks)})")
        for col, name in (("grid_iou", "IoU of explored areas"), ("grid_union_m2", "team explored area m2")):
            ma, mb, change = rel_change(ks, col)
            lo, hi = boot(ks, col)
            print(f"  {name:24s} {ma:.3f} -> {mb:.3f}  {change:+.1f}% [{lo:+.1f}, {hi:+.1f}]")


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("compare", "failures", "overlap"):
        print(__doc__)
        sys.exit(1)
    cmd, runs = sys.argv[1], [r.rstrip("/") for r in sys.argv[2:]]
    if cmd == "overlap" and len(runs) != 2:
        sys.exit("overlap takes exactly two runs")
    {"compare": compare, "failures": failures, "overlap": overlap}[cmd](runs)


if __name__ == "__main__":
    main()
