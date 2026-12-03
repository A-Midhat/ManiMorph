"""Summarise <campaign>/<label>/<method>/seed_*/<eval csv> into per-task, per-method train/held-out success.

Usage: python tools/morphbench_summary.py <campaign_dir> [--eval-glob "eval_q3/*.csv"] [--out summary.csv]
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = ("success_rate", "mean_final_distance_m")
# Object-perturbation columns with their nominal values and short labels.
PERTURBATIONS = (
    ("box_scale", 1.0, "box"),
    ("box_density_scale", 1.0, "density"),
    ("box_friction_scale", 1.0, "friction"),
    ("board_friction_scale", 1.0, "board_friction"),
    ("board_height_offset_m", 0.0, "board_dz"),
    ("num_markers", 0.0, "markers"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign_dir", type=Path, help="Run directory of one campaign")
    parser.add_argument(
        "--eval-glob", default="eval.csv", help="Eval CSVs inside each seed directory"
    )
    parser.add_argument("--out", type=Path, help="Optional CSV for the summary table")
    return parser.parse_args()


def task_key(label: str, row: dict) -> str:
    """Run label, task, controller and any non-nominal perturbations; old single-task CSVs have only the label."""
    key = f"{label}:{row['task']}" if row.get("task") else label
    if row.get("controller"):
        key += f":{row['controller']}"
    values = [(name, float(row.get(col) or nominal), nominal) for col, nominal, name in PERTURBATIONS]
    if any(v != nominal for _, v, nominal in values):
        key += ":" + "/".join(f"{name}{v:g}" for name, v, nominal in values if v != nominal)
    return key


def seed_means(campaign_dir: Path, eval_glob: str) -> dict:
    """Mean of each metric over morphologies per (task, method, split, seed)."""
    means = {}
    for path in sorted(campaign_dir.glob(f"*/*/seed_*/{eval_glob}")):
        seed_dir = next(p for p in path.parents if p.name.startswith("seed_"))
        label, method, seed = seed_dir.parts[-3], seed_dir.parts[-2], seed_dir.name
        groups = defaultdict(list)
        for r in csv.DictReader(path.open()):
            groups[(task_key(label, r), r["split"])].append(r)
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
    rows = summarise(seed_means(args.campaign_dir, args.eval_glob))
    if not rows:
        raise SystemExit(f"No {args.eval_glob} files under {args.campaign_dir}")
    for r in rows:
        print(
            f"{r['task']:52s} {r['method']:16s} {r['split']:8s} n={r['seeds']} "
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
