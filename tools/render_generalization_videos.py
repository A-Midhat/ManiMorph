#!/usr/bin/env python3
"""Replay successful generalization conditions and retain one successful video."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch

from metamorph.config import cfg
from metamorph.evaluation.generalization import EvalCondition
from metamorph.evaluation.runner import (
    load_checkpoint,
    render_successful_episode,
    validate_controller,
)
from metamorph.evaluation.sawyer_asset import (
    inspect_sawyer_asset,
    require_patched_sawyer_asset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-dir", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", default="Robosuite-v0.pt")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--controller", choices=("osc", "jnt"), required=True)
    parser.add_argument("--attempts", default=10, type=int)
    parser.add_argument("--video-seed", default=360824, type=int)
    parser.add_argument("--minimum-metric-success", default=0.0, type=float)
    parser.add_argument("--suite", action="append", default=[])
    parser.add_argument("--condition-regex")
    parser.add_argument("--max-conditions", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def load_records(path: Path) -> list[dict]:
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_output(*args: str) -> str:
    return subprocess.check_output(
        ["git", *args], text=True, stderr=subprocess.DEVNULL
    ).strip()


def append_jsonl(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def main() -> None:
    args = parse_args()
    if args.attempts < 1:
        raise ValueError("--attempts must be positive")
    if not 0.0 <= args.minimum_metric_success <= 1.0:
        raise ValueError("--minimum-metric-success must be in [0, 1]")
    if args.max_conditions is not None and args.max_conditions < 1:
        raise ValueError("--max-conditions must be positive")

    args.metrics_dir = args.metrics_dir.resolve()
    args.run_dir = args.run_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    metrics_path = args.metrics_dir / "results.jsonl"
    if not (args.metrics_dir / "COMPLETED").is_file():
        raise RuntimeError(f"Metrics are not marked complete: {args.metrics_dir}")
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Metric results not found: {metrics_path}")
    config_path = args.run_dir / "config.yaml"
    checkpoint_path = args.run_dir / args.checkpoint
    if not (args.run_dir / "COMPLETED").is_file():
        raise RuntimeError(
            f"Source training run is not marked complete: {args.run_dir}"
        )
    if not config_path.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Source config or checkpoint is missing: {args.run_dir}"
        )

    metrics_provenance_path = args.metrics_dir / "provenance.json"
    if not metrics_provenance_path.is_file():
        raise FileNotFoundError(
            f"Metric provenance not found: {metrics_provenance_path}"
        )
    metrics_provenance = json.loads(metrics_provenance_path.read_text(encoding="utf-8"))
    if Path(metrics_provenance["source_run_dir"]).resolve() != args.run_dir:
        raise RuntimeError(
            "Metric provenance refers to a different source training run"
        )
    if metrics_provenance["controller_key"] != args.controller:
        raise RuntimeError(
            "Metric provenance controller does not match video controller"
        )
    if metrics_provenance["checkpoint_sha256"] != sha256_file(checkpoint_path):
        raise RuntimeError("Source checkpoint differs from metric provenance")
    if metrics_provenance["training_config_sha256"] != sha256_file(config_path):
        raise RuntimeError("Source config differs from metric provenance")

    records = load_records(metrics_path)
    condition_ids = [record["condition_id"] for record in records]
    if len(condition_ids) != len(set(condition_ids)):
        raise RuntimeError(
            f"Metric results contain duplicate conditions: {metrics_path}"
        )
    suite_filter = set(args.suite)
    condition_pattern = (
        re.compile(args.condition_regex) if args.condition_regex else None
    )
    records = [
        record
        for record in records
        if record["success_rate"] > args.minimum_metric_success
        and (not suite_filter or record["suite"] in suite_filter)
        and (
            condition_pattern is None
            or condition_pattern.search(record["condition_id"])
        )
    ]
    if args.max_conditions is not None:
        records = records[: args.max_conditions]
    if any(record["robot"] == "Sawyer" for record in records):
        require_patched_sawyer_asset()
    video_provenance_path = args.output_dir / "provenance.json"
    index_path = args.output_dir / "videos.jsonl"
    completed_path = args.output_dir / "COMPLETED"
    state_paths = (video_provenance_path, index_path, completed_path)
    if not args.resume and any(path.exists() for path in state_paths):
        raise FileExistsError(
            f"Refusing to overwrite existing video state in {args.output_dir}; use --resume"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (
        args.resume
        and any(path.exists() for path in state_paths)
        and not video_provenance_path.is_file()
    ):
        raise RuntimeError(
            f"Cannot resume video state without provenance: {args.output_dir}"
        )
    video_provenance = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "video_branch": git_output("branch", "--show-current"),
        "video_commit": git_output("rev-parse", "HEAD"),
        "video_git_status": git_output("status", "--short"),
        "metrics_dir": str(args.metrics_dir),
        "metrics_provenance": metrics_provenance,
        "source_run_dir": str(args.run_dir),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "training_config_sha256": sha256_file(config_path),
        "sawyer_asset": inspect_sawyer_asset(),
        "controller_key": args.controller,
        "attempts": args.attempts,
        "video_seed": args.video_seed,
        "minimum_metric_success": args.minimum_metric_success,
        "suites": args.suite,
        "condition_regex": args.condition_regex,
        "selected_conditions": len(records),
    }
    if args.resume and video_provenance_path.is_file():
        existing = json.loads(video_provenance_path.read_text(encoding="utf-8"))
        for key in (
            "video_commit",
            "metrics_dir",
            "metrics_provenance",
            "source_run_dir",
            "checkpoint_sha256",
            "training_config_sha256",
            "sawyer_asset",
            "controller_key",
            "attempts",
            "video_seed",
            "minimum_metric_success",
            "suites",
            "condition_regex",
            "selected_conditions",
        ):
            if existing.get(key) != video_provenance.get(key):
                raise RuntimeError(f"Video resume metadata differs for {key}")
    else:
        video_provenance_path.write_text(
            json.dumps(video_provenance, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if not records:
        print("No metric-successful conditions matched the requested filters")
        completed_path.write_text(
            datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8"
        )
        return

    cfg.merge_from_file(str(config_path))
    cfg.defrost()
    device = torch.device(args.device)
    cfg.DEVICE = str(device)
    cfg.DETERMINISTIC = True
    cfg.PPO.NUM_ENVS = 1
    controller_name = validate_controller(cfg, args.controller)
    actor_critic, ob_rms = load_checkpoint(checkpoint_path, device)

    completed = set()
    if args.resume and index_path.is_file():
        completed = {record["condition_id"] for record in load_records(index_path)}
    selected_ids = {record["condition_id"] for record in records}
    unexpected_ids = completed - selected_ids
    if unexpected_ids:
        raise RuntimeError(
            f"Existing video index contains {len(unexpected_ids)} unselected conditions"
        )
    pending_records = [
        record for record in records if record["condition_id"] not in completed
    ]
    if not pending_records:
        completed_path.write_text(
            datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8"
        )
        print("All selected video conditions are already complete")
        return
    completed_path.unlink(missing_ok=True)

    for index, record in enumerate(pending_records, start=1):
        condition = EvalCondition(
            **{field: record[field] for field in EvalCondition.__dataclass_fields__}
        )
        condition_dir = (
            args.output_dir
            / condition.suite
            / condition.robot
            / condition.case
            / condition.condition_id
        )
        print(f"[{index}/{len(pending_records)}] {condition.condition_id}", flush=True)
        result = render_successful_episode(
            cfg=cfg,
            actor_critic=actor_critic,
            ob_rms=ob_rms,
            condition=condition,
            controller_name=controller_name,
            video_dir=condition_dir,
            attempts=args.attempts,
            video_seed=args.video_seed,
            device=device,
        )
        append_jsonl(index_path, result)
        print(
            f"  {'saved' if result['success'] else 'no successful replay'}",
            flush=True,
        )
    completed_path.write_text(
        datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
