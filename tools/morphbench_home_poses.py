"""Compute the per-task, per-arm MorphBench home poses used with MORPHBENCH.HOME_POSE manipulable.

Usage: python tools/morphbench_home_poses.py --cfg configs/morphbench/manimorph.yaml \
    --out configs/morphbench/home_poses.json
"""

import argparse
import json
import os
from pathlib import Path

from metamorph.config import cfg
from metamorph.envs.wrappers import morphbench_wrappers as mw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cfg", required=True, help="Config listing training and held-out morphologies")
    parser.add_argument("--out", required=True, type=Path, help="JSON file to write")
    parser.add_argument("--tasks", nargs="*", default=sorted(mw.TASKS), help="MorphBench tasks to cover")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg.merge_from_file(args.cfg)
    morphs = sorted(set(cfg.ROBOSUITE.TRAINING_MORPHOLOGIES) | set(cfg.MORPHBENCH.HELDOUT_MORPHOLOGIES))
    commit_file = mw.morphbench_root() / "COMMIT"
    commit = commit_file.read_text().strip() if commit_file.is_file() else os.popen(
        f"git -C {mw.morphbench_root()} rev-parse HEAD"
    ).read().strip()
    poses = {"morphbench_commit": commit}
    for task in args.tasks:
        poses[task] = {}
        for morph in morphs:
            home = mw.find_home_pose(mw.get_lynx_env(task, morph))
            poses[task][morph] = [round(float(q), 1) for q in home]
            print(f"{task:16s} {morph:14s} {poses[task][morph]}")
    args.out.write_text(json.dumps(poses, indent=1) + "\n")


if __name__ == "__main__":
    main()
