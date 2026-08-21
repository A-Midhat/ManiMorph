"""Compare training runs from their TensorBoard scalars.

`compute_ci.py` aggregates the `*_results.json` summaries; this reads the
tfevents streams instead, so it can compare runs *at matched environment steps*
rather than only at completion. That matters whenever arms differ in throughput:
two runs that finish at different wall-clock times still have to be compared at
the same number of env steps, or an architecture that is 20% slower per step
gets judged on where its last point happened to land.

Runs are grouped by a label derived from the directory name with the seed
suffix stripped, so `lift_rodri_beta_s1409` and `lift_rodri_beta_s2008` pool
into one arm.

Usage:

    python tools/compare_runs.py output/lift_*
    python tools/compare_runs.py output/lift_* --tag Overall/Success
    python tools/compare_runs.py output/lift_* --at 500000 1000000
"""

import argparse
import glob
import os
import re
from collections import defaultdict

import numpy as np


def load_scalars(run_dir, tag):
    """Return (steps, values) for `tag`, or None if the run has no such scalar."""
    from tensorboard.backend.event_processing import event_accumulator

    files = sorted(glob.glob(os.path.join(run_dir, "tensorboard", "events*")))
    if not files:
        return None
    acc = event_accumulator.EventAccumulator(files[-1], size_guidance={"scalars": 0})
    acc.Reload()
    if tag not in acc.Tags()["scalars"]:
        return None
    events = acc.Scalars(tag)
    return np.array([e.step for e in events]), np.array([e.value for e in events])


def arm_label(run_dir):
    """Directory name with any trailing seed suffix removed."""
    return re.sub(r"_s\d+$", "", os.path.basename(os.path.normpath(run_dir)))


def value_at(steps, values, target):
    """Last recorded value at or before `target`; None if the run never got there."""
    mask = steps <= target
    if not mask.any():
        return None
    return float(values[mask][-1])


def mean_ci(sample):
    """Mean and half-width of a 95% interval. Falls back to the range for n<3."""
    arr = np.asarray(sample, dtype=float)
    if arr.size == 0:
        return None, None
    if arr.size < 3:
        return float(arr.mean()), float(arr.max() - arr.min()) / 2.0
    return float(arr.mean()), float(1.96 * arr.std(ddof=1) / np.sqrt(arr.size))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="run directories (globs are fine)")
    parser.add_argument("--tag", default="Reward", help="scalar to compare")
    parser.add_argument("--at", type=int, nargs="*", default=None,
                        help="env steps to report at; default is a spread up to "
                             "the largest step every arm reached")
    args = parser.parse_args()

    arms = defaultdict(dict)
    for run in args.runs:
        series = load_scalars(run, args.tag)
        if series is None:
            continue
        arms[arm_label(run)][os.path.basename(run)] = series

    if not arms:
        print(f"No runs carried the scalar '{args.tag}'.")
        return

    # Compare only where every arm has data, otherwise the table silently
    # rewards whichever arm ran longest.
    common_max = min(
        min(s[0].max() for s in seeds.values()) for seeds in arms.values()
    )
    checkpoints = args.at or [int(common_max * f) for f in (0.25, 0.5, 0.75, 1.0)]

    names = sorted(arms)
    width = max(max(len(n) for n in names) + 2, 14)
    print(f"\n{args.tag}  (mean +/- 95% CI over seeds; matched env steps)")
    print(f"{'env_step':>10s} " + "".join(f"{n:>{width}s}" for n in names))
    print("-" * (10 + width * len(names)))
    for step in checkpoints:
        cells = []
        for name in names:
            vals = [value_at(*s, step) for s in arms[name].values()]
            vals = [v for v in vals if v is not None]
            m, ci = mean_ci(vals)
            cells.append("--" if m is None else f"{m:.2f}+/-{ci:.2f}")
        print(f"{step:>10d} " + "".join(f"{c:>{width}s}" for c in cells))

    print()
    for name in names:
        seeds = arms[name]
        finals = [float(s[1][-1]) for s in seeds.values()]
        ends = [int(s[0].max()) for s in seeds.values()]
        m, ci = mean_ci(finals)
        note = "" if len(set(ends)) == 1 else "   <- differing end steps, not comparable"
        print(f"  {name:<{width}s} n={len(seeds)}  last={m:.2f}+/-{ci:.2f}  "
              f"reached={min(ends)}-{max(ends)}{note}")


if __name__ == "__main__":
    main()
