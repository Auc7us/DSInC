import csv
import glob
import os
import random
import re


def metric_files(run_dir):
    return sorted(glob.glob(os.path.join(run_dir, "**", "logs", "eval_s*", "episode_metrics.csv"),
                            recursive=True))


def seed_of(path):
    m = re.search(r"(?:^|/)(seed\d+)(?:/|$)", path)
    return m.group(1) if m else ""


def split_of(path):
    m = re.search(r"(?:^|/)(mini|rest)_k\d(?:/|$)", path)
    return m.group(1) if m else ""


def paired_ci(diffs, resamples=3000, seed=0):
    """Mean and percentile-bootstrap 95% CI of paired differences."""
    n = len(diffs)
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    lo, hi = int(0.025 * resamples), int(0.975 * resamples)
    return sum(diffs) / n, boots[lo], boots[hi]


def read_csv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))
