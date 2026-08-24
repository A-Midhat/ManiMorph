#!/usr/bin/env python3
"""Evaluate one completed policy over a protocol-defined generalization profile."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shlex
import socket
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from metamorph.config import cfg
from metamorph.evaluation.generalization import (
    expand_profile,
    filter_conditions,
    load_protocol,
    protocol_sha256,
)
from metamorph.evaluation.runner import (
    evaluate_condition,
    load_checkpoint,
    validate_controller,
)
from metamorph.evaluation.sawyer_asset import (
    inspect_sawyer_asset,
    require_patched_sawyer_asset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", default="Robosuite-v0.pt")
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("configs/eval/generalization_v1.yaml"),
    )
    parser.add_argument("--profile", default="core")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--method", required=True)
    parser.add_argument("--controller", choices=("osc", "jnt"), required=True)
    parser.add_argument("--training-seed", required=True, type=int)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--eval-seed", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--suite", action="append", default=[])
    parser.add_argument("--robot", action="append", default=[])
    parser.add_argument("--condition-regex")
    parser.add_argument("--max-conditions", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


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


def parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    return values


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def completed_condition_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    completed = set()
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise RuntimeError(
                f"Invalid JSONL at {path}:{line_number}: {error}"
            ) from error
        condition_id = record["condition_id"]
        if condition_id in completed:
            raise RuntimeError(f"Duplicate condition ID in {path}: {condition_id}")
        completed.add(condition_id)
    return completed


def validate_resume(existing: dict[str, Any], current: dict[str, Any]) -> None:
    immutable_fields = (
        "source_run_dir",
        "eval_commit",
        "method",
        "controller_key",
        "controller",
        "training_seed",
        "checkpoint_sha256",
        "training_config_sha256",
        "protocol_sha256",
        "sawyer_asset",
        "profile",
        "episodes",
        "num_envs",
        "eval_seed",
        "deterministic",
        "device",
        "condition_count",
    )
    mismatches = {
        field: (existing.get(field), current.get(field))
        for field in immutable_fields
        if existing.get(field) != current.get(field)
    }
    if mismatches:
        raise RuntimeError(
            "Resume metadata differs from the existing evaluation: "
            + json.dumps(mismatches, sort_keys=True)
        )


def main() -> None:
    args = parse_args()
    protocol = load_protocol(args.protocol)
    conditions = expand_profile(protocol, args.profile)
    conditions = filter_conditions(
        conditions,
        suites=args.suite,
        robots=args.robot,
        condition_pattern=args.condition_regex,
    )
    if args.max_conditions is not None:
        if args.max_conditions < 1:
            raise ValueError("--max-conditions must be positive")
        conditions = conditions[: args.max_conditions]
    if not conditions:
        raise RuntimeError("No evaluation conditions matched the requested filters")
    print(f"Profile: {args.profile}")
    print(f"Conditions: {len(conditions)}")
    print("Suites:")
    for suite, count in sorted(Counter(c.suite for c in conditions).items()):
        print(f"  {suite}: {count}")
    if args.dry_run:
        for condition in conditions[:20]:
            print(condition.condition_id)
        if len(conditions) > 20:
            print(f"... {len(conditions) - 20} additional conditions")
        return
    if args.output_dir is None:
        raise ValueError("--output-dir is required unless --dry-run is used")
    if any(condition.robot == "Sawyer" for condition in conditions):
        require_patched_sawyer_asset()

    run_dir = args.run_dir.resolve()
    if not (run_dir / "COMPLETED").is_file():
        raise RuntimeError(f"Source training run is not marked COMPLETED: {run_dir}")
    config_path = run_dir / "config.yaml"
    checkpoint_path = run_dir / args.checkpoint
    if not config_path.is_file():
        raise FileNotFoundError(f"Resolved training config not found: {config_path}")

    provenance = parse_env_file(run_dir / "provenance.env")
    if provenance.get("seed") and int(provenance["seed"]) != args.training_seed:
        raise RuntimeError(
            f"Requested seed {args.training_seed} does not match source provenance "
            f"seed {provenance['seed']}"
        )
    if provenance.get("method") and provenance["method"] != args.method:
        raise RuntimeError(
            f"Requested method {args.method} does not match source provenance "
            f"method {provenance['method']}"
        )

    cfg.merge_from_file(str(config_path))
    cfg.defrost()
    device = torch.device(args.device)
    cfg.DEVICE = str(device)
    defaults = protocol["defaults"]
    cfg.DETERMINISTIC = bool(defaults["deterministic"])
    episodes = args.episodes if args.episodes is not None else int(defaults["episodes"])
    num_envs = args.num_envs if args.num_envs is not None else int(defaults["num_envs"])
    eval_seed = (
        args.eval_seed if args.eval_seed is not None else int(defaults["eval_seed"])
    )
    if episodes < 1 or num_envs < 1 or eval_seed < 0:
        raise ValueError(
            "episodes and num-envs must be positive; eval-seed must be non-negative"
        )
    if int(cfg.ROBOSUITE.ENV_ARGS.horizon) != int(defaults["horizon"]):
        raise RuntimeError(
            f"Training horizon {cfg.ROBOSUITE.ENV_ARGS.horizon} differs from protocol "
            f"horizon {defaults['horizon']}"
        )
    cfg.PPO.NUM_ENVS = num_envs
    if int(cfg.RNG_SEED) != args.training_seed:
        raise RuntimeError(
            f"Resolved config seed {cfg.RNG_SEED} does not match requested seed "
            f"{args.training_seed}"
        )
    controller_name = validate_controller(cfg, args.controller)

    output_dir = args.output_dir.resolve()
    results_path = output_dir / "results.jsonl"
    provenance_path = output_dir / "provenance.json"
    conditions_path = output_dir / "conditions.json"
    state_paths = (
        results_path,
        provenance_path,
        conditions_path,
        output_dir / "COMPLETED",
        output_dir / "FAILED.json",
    )
    if not args.resume and any(path.exists() for path in state_paths):
        raise FileExistsError(
            f"Refusing to overwrite existing evaluation state in {output_dir}; use --resume"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    if (
        args.resume
        and any(path.exists() for path in state_paths)
        and not provenance_path.is_file()
    ):
        raise RuntimeError(
            f"Cannot resume evaluation state without provenance: {output_dir}"
        )
    completed = completed_condition_ids(results_path) if args.resume else set()
    expected_ids = {condition.condition_id for condition in conditions}
    unexpected_ids = completed - expected_ids
    if unexpected_ids:
        raise RuntimeError(
            f"Existing results contain {len(unexpected_ids)} conditions outside this run: "
            f"{sorted(unexpected_ids)[:5]}"
        )

    actor_critic, ob_rms = load_checkpoint(checkpoint_path, device)
    now = datetime.now(timezone.utc).isoformat()
    metadata = {
        "created_utc": now,
        "command": shlex.join(sys.argv),
        "hostname": socket.gethostname(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "mujoco": importlib.metadata.version("mujoco"),
        "robosuite": importlib.metadata.version("robosuite"),
        "sawyer_asset": inspect_sawyer_asset(),
        "repo": str(Path.cwd().resolve()),
        "eval_branch": git_output("branch", "--show-current"),
        "eval_commit": git_output("rev-parse", "HEAD"),
        "eval_git_status": git_output("status", "--short"),
        "source_run_dir": str(run_dir),
        "source_training_provenance": provenance,
        "method": args.method,
        "controller_key": args.controller,
        "controller": controller_name,
        "training_seed": args.training_seed,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "training_config": str(config_path),
        "training_config_sha256": sha256_file(config_path),
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": protocol_sha256(args.protocol),
        "profile": args.profile,
        "episodes": episodes,
        "num_envs": num_envs,
        "eval_seed": eval_seed,
        "deterministic": bool(cfg.DETERMINISTIC),
        "device": str(device),
        "condition_count": len(conditions),
    }
    if args.resume and provenance_path.is_file():
        existing_metadata = json.loads(provenance_path.read_text(encoding="utf-8"))
        validate_resume(existing_metadata, metadata)
    else:
        provenance_path.write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    serialized_conditions = [condition.to_dict() for condition in conditions]
    if args.resume and conditions_path.is_file():
        existing_conditions = json.loads(conditions_path.read_text(encoding="utf-8"))
        if existing_conditions != serialized_conditions:
            raise RuntimeError("Resume condition list differs from conditions.json")
    else:
        conditions_path.write_text(
            json.dumps(serialized_conditions, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    pending = [
        condition for condition in conditions if condition.condition_id not in completed
    ]
    if not pending:
        (output_dir / "COMPLETED").write_text(
            datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8"
        )
        print("All selected conditions are already complete")
        return
    (output_dir / "COMPLETED").unlink(missing_ok=True)

    print(f"Pending: {len(pending)}")
    for index, condition in enumerate(pending, start=1):
        print(f"[{index}/{len(pending)}] {condition.condition_id}", flush=True)
        try:
            result = evaluate_condition(
                cfg=cfg,
                actor_critic=actor_critic,
                ob_rms=ob_rms,
                condition=condition,
                controller_name=controller_name,
                episodes=episodes,
                num_envs=num_envs,
                eval_seed=eval_seed,
                device=device,
            )
        except Exception as error:
            failure = {
                "failed_utc": datetime.now(timezone.utc).isoformat(),
                "condition": condition.to_dict(),
                "error_type": type(error).__name__,
                "error": str(error),
            }
            (output_dir / "FAILED.json").write_text(
                json.dumps(failure, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            raise
        result.update(
            {
                "method": args.method,
                "controller_key": args.controller,
                "controller": controller_name,
                "training_seed": args.training_seed,
                "profile": args.profile,
            }
        )
        append_jsonl(results_path, result)
        print(
            f"  success={result['success_rate']:.3f} "
            f"reward={result['mean_reward']:.2f} "
            f"seconds={result['wall_seconds']:.1f}",
            flush=True,
        )

    (output_dir / "COMPLETED").write_text(
        datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8"
    )
    (output_dir / "FAILED.json").unlink(missing_ok=True)
    print(f"Completed {len(conditions)} conditions: {output_dir}")


if __name__ == "__main__":
    main()
