"""Compute per-arm MorphBench wipe board centres used with MORPHBENCH.WIPE_BOARDS_FILE.

Each arm gets the candidate board centre whose marker region its wiper reaches best without the
arm penetrating the table or itself; ties go to the lowest board, then the one nearest MorphBench's.

Usage: python tools/morphbench_wipe_boards.py --cfg configs/morphbench/manimorph.yaml \
    --out configs/morphbench/wipe_boards.json
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import cKDTree

from metamorph.config import cfg
from metamorph.envs.wrappers import morphbench_wrappers as mw

TASK = "MorphBenchWipe"
CANDIDATE_X_M = np.arange(0.20, 0.501, 0.05)
CANDIDATE_Z_M = np.arange(0.005, 0.5, 0.05)
COVER_RADIUS_M = 0.05  # stricter than the wipe radius, so every marker is reachable with margin
PENETRATION_M = 0.003
GRID_STEP_M = 0.01


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cfg", required=True, help="Config listing training and held-out morphologies")
    parser.add_argument("--out", required=True, type=Path, help="JSON file to write")
    parser.add_argument("--samples", type=int, default=1_000_000, help="Joint configurations sampled per arm")
    return parser.parse_args()


def free_wiper_positions(lynx, samples: int) -> np.ndarray:
    """Wiper centres (base frame) of sampled in-limit postures with no arm-table or self penetration."""
    model, data = lynx.model, lynx.data
    qpos_ids = lynx.robot._controlled_joint_qpos_ids
    rl_cfg = lynx.cfg.RLConfig
    limits = np.asarray(rl_cfg.JOINT_LIMITS[: lynx.num_joints], dtype=np.float64)
    q = np.random.default_rng(0).uniform(limits[:, 0], limits[:, 1], (samples, lynx.num_joints))
    if rl_cfg.COMBINED_JOINT_2_3_LIMIT > 0 and lynx.num_joints >= 3:
        q = q[np.abs(q[:, 1] - q[:, 2]) <= rl_cfg.COMBINED_JOINT_2_3_LIMIT]
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, mw.BASE_BODY)
    arm_geom = model.body_rootid[model.geom_bodyid] == model.body_rootid[base]
    board = lynx._board_geom_id
    saved = model.geom_contype[board], model.geom_conaffinity[board], data.qpos.copy()
    model.geom_contype[board] = model.geom_conaffinity[board] = 0
    lo = [CANDIDATE_X_M[0] - 0.25, -0.3, CANDIDATE_Z_M[0] - 0.05]
    hi = [CANDIDATE_X_M[-1] + 0.25, 0.3, CANDIDATE_Z_M[-1] + 0.1]
    wipers = []
    for qq in np.radians(q):
        data.qpos[qpos_ids] = qq
        mujoco.mj_kinematics(model, data)
        wiper = data.geom_xpos[lynx._wiper_geom_id] - lynx.body_pos
        if np.any(wiper < lo) or np.any(wiper > hi):
            continue
        mujoco.mj_forward(model, data)
        contacts = data.contact[: data.ncon]
        deep = contacts.dist < -PENETRATION_M
        if not np.any(arm_geom[contacts.geom1[deep]] | arm_geom[contacts.geom2[deep]]):
            wipers.append(wiper.copy())
    model.geom_contype[board], model.geom_conaffinity[board], data.qpos[:] = saved
    mujoco.mj_forward(model, data)
    return np.array(wipers).reshape(-1, 3)


def best_board_center(lynx, wipers: np.ndarray) -> tuple:
    """Candidate board centre (base frame) and the fraction of its marker region the wiper covers."""
    half = lynx.board_half_size
    margin = lynx.MARKER_RADIUS + lynx.MARKER_MARGIN
    axes = [np.arange(-h + margin, h - margin + 1e-9, GRID_STEP_M) for h in half[:2]]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 2)
    marker_z = half[2] + lynx.MARKER_HALF_HEIGHT + lynx.MARKER_SURFACE_OFFSET
    default_x = float(lynx.board_center_xyz[0])
    best_key, best = None, None
    for z in CANDIDATE_Z_M:
        height = wipers[:, 2] - z
        in_slab = wipers[(height >= -lynx.WIPER_HALF_SIZE[2]) & (height <= lynx.BOARD_CONTACT_DEPTH)]
        tree = cKDTree(in_slab) if len(in_slab) else None
        for x in CANDIDATE_X_M:
            markers = np.c_[grid[:, 0] + x, grid[:, 1], np.full(len(grid), z + marker_z)]
            cover = 0.0 if tree is None else np.isfinite(tree.query(markers, distance_upper_bound=COVER_RADIUS_M)[0]).mean()
            key = (round(cover, 3), -z, -abs(x - default_x))
            if best_key is None or key > best_key:
                best_key, best = key, ([round(float(x), 3), 0.0, round(float(z), 3)], float(cover))
    return best


def main() -> None:
    args = parse_args()
    cfg.merge_from_file(args.cfg)
    morphs = sorted(set(cfg.ROBOSUITE.TRAINING_MORPHOLOGIES) | set(cfg.MORPHBENCH.HELDOUT_MORPHOLOGIES))
    boards = {"morphbench_commit": mw.morphbench_commit()}
    for morph in morphs:
        lynx = mw.get_lynx_env(TASK, morph)
        center, cover = best_board_center(lynx, free_wiper_positions(lynx, args.samples))
        boards[morph] = center
        print(f"{morph:14s} board_center={center} cover={cover:.3f}", flush=True)
    args.out.write_text(json.dumps(boards, indent=1) + "\n")


if __name__ == "__main__":
    main()
