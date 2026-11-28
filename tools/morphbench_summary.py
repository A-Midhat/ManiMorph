"""Summarise <campaign>/<label>/<method>/seed_*/eval.csv into per-task, per-method train/held-out success.

Usage: python tools/morphbench_summary.py <campaign_dir> [--out summary.csv]
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = ("success_rate", "mean_final_distance_m")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign_dir", type=Path, help="Run directory of one campaign")
    parser.add_argument("--out", type=Path, help="Optional CSV for the summary table")
    return parser.parse_args()


def seed_means(campaign_dir: Path) -> dict:
    """Mean of each metric over morphologies per (task, method, split, seed); old single-task CSVs use the run label."""
    means = {}
    for path in sorted(campaign_dir.glob("*/*/seed_*/eval.csv")):
        label, method, seed = path.parts[-4], path.parts[-3], path.parts[-2]
        rows = list(csv.DictReader(path.open()))
        groups = defaultdict(list)
        for r in rows:
            task = f"{label}:{r['task']}" if r.get("task") else label
            groups[(task, r["split"])].append(r)
        for (task, split), group in sorted(groups.items()):
            means[(task, method, split, seed)] = {
                m: float(np.mean([float(r[m]) for r in group])) for m in METRICS
            }
    return means


def summarise(means: dict) -> list:
    grouped = defaultdict(list)
    for (task, method, split, _), values in means.items():
        grouped[(task, method, split)].append(values)
    rows = []
    for (task, method, split), per_seed in sorted(grouped.items()):
        row = {"task": task, "method": method, "split": split, "seeds": len(per_seed)}
        for m in METRICS:
            vals = np.array([v[m] for v in per_seed])
            row[f"{m}_mean"] = float(vals.mean())
            row[f"{m}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        rows.append(row)
    return rows


def main() -> None:
    args = parse_args()
    rows = summarise(seed_means(args.campaign_dir))
    if not rows:
        raise SystemExit(f"No eval.csv files under {args.campaign_dir}")
    for r in rows:
        print(
            f"{r['task']:28s} {r['method']:16s} {r['split']:8s} n={r['seeds']} "
            f"success {r['success_rate_mean']:.3f} ± {r['success_rate_std']:.3f}  "
            f"final dist {r['mean_final_distance_m_mean']:.3f} m"
        )
    if args.out:
        with args.out.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
