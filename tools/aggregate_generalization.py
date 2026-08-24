#!/usr/bin/env python3
"""Aggregate completed generalization JSONL files across training seeds."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.stats import t


SEEDS = (1409, 2008, 3296, 4177, 5281, 7331)
METHOD_ORDER = (
    "manimorph",
    "manimorph_all_nodes",
    "modumorph",
    "metamorph",
    "pure_gnn",
    "manimorph_gnn",
    "manimorph_gcn",
)
METHOD_LABELS = {
    "manimorph": "ManiMorph",
    "manimorph_all_nodes": "All Nodes",
    "modumorph": "ModuMorph",
    "metamorph": "MetaMorph",
    "pure_gnn": "PureGNN",
    "manimorph_gnn": "ManiMorph-GNN",
    "manimorph_gcn": "ManiMorph-GCN",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise RuntimeError(f"Invalid JSONL at {path}:{line_number}") from error
    return records


def mean_ci95(values: Iterable[float]) -> tuple[float, float]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return math.nan, math.nan
    mean = float(array.mean())
    if array.size == 1:
        return mean, math.nan
    sem = float(array.std(ddof=1) / math.sqrt(array.size))
    return mean, float(t.ppf(0.975, array.size - 1) * sem)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fmt(mean: float, ci: float, percent: bool = False) -> str:
    if math.isnan(mean):
        return "-"
    scale = 100.0 if percent else 1.0
    if math.isnan(ci):
        return f"{mean * scale:.1f}" + ("%" if percent else "")
    suffix = "%" if percent else ""
    return f"{mean * scale:.1f} +/- {ci * scale:.1f}{suffix}"


def markdown_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def main() -> None:
    args = parse_args()
    result_files = sorted(args.input_root.rglob("results.jsonl"))
    if not result_files:
        raise RuntimeError(f"No results.jsonl files found under {args.input_root}")

    records: list[dict[str, Any]] = []
    incomplete = []
    provenance_records = []
    for result_file in result_files:
        run_dir = result_file.parent
        if not (run_dir / "COMPLETED").is_file():
            incomplete.append(str(run_dir))
            continue
        provenance_path = run_dir / "provenance.json"
        if not provenance_path.is_file():
            raise RuntimeError(f"Missing provenance: {provenance_path}")
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        run_records = load_jsonl(result_file)
        if len(run_records) != int(provenance["condition_count"]):
            raise RuntimeError(
                f"Condition count mismatch in {run_dir}: {len(run_records)} results, "
                f"expected {provenance['condition_count']}"
            )
        if len({record["condition_id"] for record in run_records}) != len(run_records):
            raise RuntimeError(f"Duplicate condition IDs in {result_file}")
        provenance_records.append(provenance)
        records.extend(run_records)
    if incomplete and not args.allow_incomplete:
        raise RuntimeError(
            f"Found {len(incomplete)} incomplete result directories; use --allow-incomplete to aggregate partial data"
        )
    if not records:
        raise RuntimeError("No completed evaluation records found")

    profiles = {record["profile"] for record in records}
    if len(profiles) != 1:
        raise RuntimeError(f"Input root mixes profiles: {sorted(profiles)}")
    profile = next(iter(profiles))

    observed_jobs = {
        (
            provenance["method"],
            provenance["controller_key"],
            int(provenance["training_seed"]),
        )
        for provenance in provenance_records
    }
    expected_jobs = {
        (method, controller, seed)
        for method in METHOD_ORDER
        for controller in ("osc", "jnt")
        for seed in SEEDS
    }
    missing_jobs = sorted(expected_jobs - observed_jobs)
    unexpected_jobs = sorted(observed_jobs - expected_jobs)
    if (missing_jobs or unexpected_jobs) and not args.allow_incomplete:
        raise RuntimeError(
            f"Evaluation coverage mismatch: {len(missing_jobs)} missing jobs, "
            f"{len(unexpected_jobs)} unexpected jobs"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_rows = []
    for record in records:
        seed_rows.append(
            {
                key: record[key]
                for key in (
                    "profile",
                    "method",
                    "controller_key",
                    "training_seed",
                    "condition_id",
                    "suite",
                    "category",
                    "case",
                    "robot",
                    "task",
                    "source_task",
                    "parameter",
                    "value",
                    "episodes",
                    "mean_reward",
                    "std_reward",
                    "success_rate",
                    "mean_episode_length",
                )
            }
        )
    write_csv(args.output_dir / "seed_condition_results.csv", seed_rows)

    condition_groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    condition_key_fields = (
        "profile",
        "method",
        "controller_key",
        "condition_id",
        "suite",
        "category",
        "case",
        "robot",
        "task",
        "source_task",
        "parameter",
        "value",
    )
    for record in records:
        condition_groups[tuple(record[field] for field in condition_key_fields)].append(
            record
        )
    condition_rows = []
    for key, group in sorted(condition_groups.items()):
        base = dict(zip(condition_key_fields, key))
        success_mean, success_ci = mean_ci95(r["success_rate"] for r in group)
        reward_mean, reward_ci = mean_ci95(r["mean_reward"] for r in group)
        base.update(
            {
                "training_seeds": len({r["training_seed"] for r in group}),
                "success_mean": success_mean,
                "success_ci95": success_ci,
                "reward_mean": reward_mean,
                "reward_ci95": reward_ci,
            }
        )
        condition_rows.append(base)
    write_csv(args.output_dir / "condition_summary.csv", condition_rows)

    per_seed_suite: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        key = (
            record["method"],
            record["controller_key"],
            int(record["training_seed"]),
            record["suite"],
        )
        per_seed_suite[key].append(record)
    suite_seed_values: dict[tuple, list[dict[str, float]]] = defaultdict(list)
    for (method, controller, seed, suite), group in per_seed_suite.items():
        suite_seed_values[(method, controller, suite)].append(
            {
                "seed": seed,
                "success": float(np.mean([r["success_rate"] for r in group])),
                "reward": float(np.mean([r["mean_reward"] for r in group])),
            }
        )

    suites = sorted({record["suite"] for record in records})
    suite_rows = []
    for method in METHOD_ORDER:
        for controller in ("osc", "jnt"):
            for suite in suites:
                values = suite_seed_values.get((method, controller, suite), [])
                success_mean, success_ci = mean_ci95(v["success"] for v in values)
                reward_mean, reward_ci = mean_ci95(v["reward"] for v in values)
                suite_rows.append(
                    {
                        "profile": profile,
                        "method": method,
                        "controller_key": controller,
                        "suite": suite,
                        "training_seeds": len(values),
                        "success_mean": success_mean,
                        "success_ci95": success_ci,
                        "reward_mean": reward_mean,
                        "reward_ci95": reward_ci,
                    }
                )
    write_csv(args.output_dir / "suite_summary.csv", suite_rows)

    lines = [
        "# ManiMorph Generalization Evaluation",
        "",
        f"Profile: `{profile}`. Metrics are deterministic post-training rollouts. Confidence intervals are 95% Student t intervals across training seeds.",
        "",
        "## Coverage",
        "",
    ]
    coverage_rows = []
    for method in METHOD_ORDER:
        for controller in ("osc", "jnt"):
            subset = [
                r
                for r in records
                if r["method"] == method and r["controller_key"] == controller
            ]
            coverage_rows.append(
                [
                    METHOD_LABELS[method],
                    controller.upper(),
                    str(len({r["training_seed"] for r in subset})),
                    str(len(subset)),
                ]
            )
    lines.extend(
        markdown_table(["Method", "Controller", "Seeds", "Conditions"], coverage_rows)
    )

    for controller in ("osc", "jnt"):
        lines.extend(["", f"## {controller.upper()} Success", ""])
        table_rows = []
        for method in METHOD_ORDER:
            row = [METHOD_LABELS[method]]
            for suite in suites:
                match = next(
                    r
                    for r in suite_rows
                    if r["method"] == method
                    and r["controller_key"] == controller
                    and r["suite"] == suite
                )
                row.append(
                    fmt(match["success_mean"], match["success_ci95"], percent=True)
                )
            table_rows.append(row)
        lines.extend(markdown_table(["Method", *suites], table_rows))

        lines.extend(["", f"## {controller.upper()} Reward", ""])
        table_rows = []
        for method in METHOD_ORDER:
            row = [METHOD_LABELS[method]]
            for suite in suites:
                match = next(
                    r
                    for r in suite_rows
                    if r["method"] == method
                    and r["controller_key"] == controller
                    and r["suite"] == suite
                )
                row.append(fmt(match["reward_mean"], match["reward_ci95"]))
            table_rows.append(row)
        lines.extend(markdown_table(["Method", *suites], table_rows))

    lines.extend(
        [
            "",
            "## Assumptions",
            "",
            "- Suite-level means weight each configured condition equally; condition-level CSV files retain robot and perturbation detail.",
            "- Object density/friction, Door hinge dynamics, and Wipe surface friction are latent physical changes, not explicit policy inputs.",
            "- Sawyer is the primary coherent kinematic generalization test. Experimental joint-anchor scaling is not a paper result until separately validated.",
            "- Successful videos are replay evidence and are not used to compute these metrics.",
        ]
    )
    if incomplete:
        lines.extend(
            [
                "",
                f"Partial aggregation: {len(incomplete)} run directories were incomplete.",
            ]
        )
    if missing_jobs:
        lines.extend(
            [
                "",
                f"Partial aggregation: {len(missing_jobs)} expected policy jobs were missing.",
            ]
        )
    (args.output_dir / "GENERALIZATION_RESULTS.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"Aggregated {len(records)} seed-condition records into {args.output_dir}")


if __name__ == "__main__":
    main()
