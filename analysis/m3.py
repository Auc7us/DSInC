"""HM3D-M3 metrics, paired over episodes run by every arm.

usage:
  python analysis/m3.py <baseline run> <run> [<run> ...] [--split mini|rest]

A run is a directory written by scripts/run_experiment.sh, e.g. runs/m3_dsinc_drop_gt/seed1, or
runs/m3_dsinc_drop_gt to pool every seed (episodes are then paired within each seed).
--split restricts to HM3D-M3 Mini-100 (mini) or the rest of Val-1000 (rest).

SR    goal-level success: mean over episodes of (goals found / goals)
SPL   makespan SPL: mean of (found / goals) * d* / max(d*, T), T = longest robot path,
      d* = oracle team makespan
Rows are reported overall and per team size K, with 95% paired percentile-bootstrap CIs.
"""
import sys

from common import metric_files, paired_ci, read_csv, seed_of, split_of


def load(run_dir, split=None):
    episodes = {}
    for path in metric_files(run_dir):
        if split and split_of(path) != split:
            continue
        for r in read_csv(path):
            if r.get("mo_valid") == "1" and r.get("m3_id"):
                episodes[(seed_of(path), r["m3_id"])] = r
    return episodes


def scores(r):
    found = [x == "1" for x in r["mo_found"].split("|")]
    frac = sum(found) / len(found)
    paths = [float(x) for x in r["m3_path_lengths"].split("|") if x]
    makespan = max(paths) if paths else 0.0
    oracle = float(r["m3_oracle_makespan"])
    return {"SR": frac, "SPL": frac * oracle / max(oracle, makespan) if oracle > 0 else 0.0}


def team_size(r):
    return len(r["m3_path_lengths"].split("|"))


def main():
    args = sys.argv[1:]
    split = None
    if "--split" in args:
        i = args.index("--split")
        split = args[i + 1]
        del args[i:i + 2]
    if len(args) < 2:
        print(__doc__)
        sys.exit(1)
    runs = [a.rstrip("/") for a in args]
    data = [load(r, split) for r in runs]
    keys = sorted(set.intersection(*(set(d) for d in data)))
    groups = [("all", keys)] + [
        (f"K={k}", [e for e in keys if team_size(data[0][e]) == k])
        for k in sorted({team_size(data[0][e]) for e in keys})
    ]
    for label, ks in groups:
        print(f"\n== {label} (n={len(ks)})")
        base = {e: scores(data[0][e]) for e in ks}
        for metric in ("SR", "SPL"):
            b = [100 * base[e][metric] for e in ks]
            print(f"  {metric}  {runs[0]}: {sum(b) / len(ks):.1f}")
            for run, d in zip(runs[1:], data[1:]):
                a = [100 * scores(d[e])[metric] for e in ks]
                mean, lo, hi = paired_ci([x - y for x, y in zip(a, b)])
                print(f"  {metric}  {run}: {sum(a) / len(ks):.1f}  diff {mean:+.1f} [{lo:+.1f}, {hi:+.1f}]")


if __name__ == "__main__":
    main()
