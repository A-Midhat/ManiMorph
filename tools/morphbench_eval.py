"""Evaluate a trained policy on each MorphBench training and held-out morphology.

Usage: python tools/morphbench_eval.py --run_dir <OUT_DIR> --out <metrics.csv>
"""

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
import torch

from metamorph.algos.ppo.envs import make_vec_envs, set_ob_rms
from metamorph.algos.ppo.model import Agent
from metamorph.config import cfg
from metamorph.envs.wrappers.morphbench_wrappers import morphbench_controllers

FIELDS = [
    "task",
    "morph",
    "split",
    "controller",
    "episodes",
    "success_rate",
    "mean_final_distance_m",
    "mean_return",
    "box_scale",
    "box_density_scale",
    "box_friction_scale",
    "board_friction_scale",
    "board_height_offset_m",
    "num_markers",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run_dir",
        required=True,
        type=Path,
        help="Training OUT_DIR holding config.yaml",
    )
    parser.add_argument(
        "--checkpoint", default="Robosuite-v0.pt", help="Checkpoint filename in run_dir"
    )
    parser.add_argument(
        "--episodes", default=50, type=int, help="Episodes per morphology"
    )
    parser.add_argument(
        "--num_envs", default=8, type=int, help="Parallel env workers per morphology"
    )
    parser.add_argument("--seed", default=0, type=int, help="Evaluation seed")
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions instead of using the mean",
    )
    parser.add_argument(
        "--tasks", nargs="*", help="Evaluate only these trained tasks (default: all)"
    )
    parser.add_argument(
        "--controllers", nargs="*", help="Evaluate under these controllers (default: those trained with)"
    )
    parser.add_argument(
        "--box_scale", default=1.0, type=float, help="Push box size scale (keeps density)"
    )
    parser.add_argument(
        "--box_density_scale", default=1.0, type=float, help="Push box density scale"
    )
    parser.add_argument(
        "--box_friction_scale", default=1.0, type=float, help="Push box friction scale"
    )
    parser.add_argument(
        "--board_friction_scale", default=1.0, type=float, help="Wipe board friction scale"
    )
    parser.add_argument(
        "--board_height_offset", default=0.0, type=float, help="Wipe board height offset (m)"
    )
    parser.add_argument(
        "--num_markers", default=0, type=int, help="Wipe marker count (0: MorphBench default)"
    )
    parser.add_argument(
        "--out", required=True, type=Path, help="CSV file for per-morphology metrics"
    )
    return parser.parse_args()


def load_agent(run_dir: Path, checkpoint: str, device: str):
    actor_critic, ob_rms = torch.load(run_dir / checkpoint, map_location=device)
    actor_critic.eval()
    return Agent(actor_critic), ob_rms


@torch.no_grad()
def evaluate_morph(
    agent, ob_rms, task: str, task_idx: int, morph: str, controller: str, args: argparse.Namespace
) -> dict:
    cfg.ROBOSUITE.TRAINING_MORPHOLOGIES = [morph]
    cfg.ROBOSUITE.ENV_NAMES = [task]
    cfg.ROBOSUITE.CONTROLLERS = [controller]
    envs = make_vec_envs(
        training=False, norm_rew=False, num_env=args.num_envs, seed=args.seed
    )
    if ob_rms is not None:
        set_ob_rms(envs, ob_rms)
    # Training indexes the task embedding by position in the sorted task names.
    task_ids = torch.full((args.num_envs,), task_idx, dtype=torch.long, device=cfg.DEVICE)

    successes, distances, returns = [], [], []
    episode_return = np.zeros(args.num_envs)
    obs = envs.reset()
    while len(successes) < args.episodes:
        _, act, _, _, _ = agent.act(obs, unimal_ids=task_ids, compute_val=False)
        obs, reward, done, infos = envs.step(act)
        episode_return += reward.cpu().numpy().reshape(-1)
        for i in np.flatnonzero(done):
            successes.append(float(infos[i]["success"]))
            distances.append(infos[i]["distance_to_target"])
            returns.append(episode_return[i])
            episode_return[i] = 0.0
    envs.close()

    n = args.episodes
    return {
        "episodes": n,
        "success_rate": float(np.mean(successes[:n])),
        "mean_final_distance_m": float(np.mean(distances[:n])),
        "mean_return": float(np.mean(returns[:n])),
    }


def main() -> None:
    args = parse_args()
    cfg.merge_from_file(str(args.run_dir / "config.yaml"))
    cfg.DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg.DETERMINISTIC = not args.stochastic
    cfg.VECENV.TYPE = "SubprocVecEnv" if args.num_envs > 1 else "DummyVecEnv"
    # The model reads its rollout batch size from PPO.NUM_ENVS.
    cfg.PPO.NUM_ENVS = args.num_envs
    cfg.MORPHBENCH.BOX_SCALE = args.box_scale
    cfg.MORPHBENCH.BOX_DENSITY_SCALE = args.box_density_scale
    cfg.MORPHBENCH.BOX_FRICTION_SCALE = args.box_friction_scale
    cfg.MORPHBENCH.BOARD_FRICTION_SCALE = args.board_friction_scale
    cfg.MORPHBENCH.BOARD_HEIGHT_OFFSET = args.board_height_offset
    cfg.MORPHBENCH.NUM_MARKERS = args.num_markers
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_morphs = list(dict.fromkeys(cfg.ROBOSUITE.TRAINING_MORPHOLOGIES))
    tasks = sorted(set(cfg.ROBOSUITE.ENV_NAMES))
    unknown = set(args.tasks or []) - set(tasks)
    if unknown:
        raise SystemExit(f"Run was not trained on {sorted(unknown)}; trained tasks: {tasks}")
    splits = [(m, "train") for m in train_morphs]
    splits += [(m, "heldout") for m in cfg.MORPHBENCH.HELDOUT_MORPHOLOGIES]
    controllers = args.controllers or morphbench_controllers()

    agent, ob_rms = load_agent(args.run_dir, args.checkpoint, cfg.DEVICE)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for task in args.tasks or tasks:
            task_idx = tasks.index(task)
            for (morph, split), controller in itertools.product(splits, controllers):
                row = {
                    "task": task,
                    "morph": morph,
                    "split": split,
                    "controller": controller,
                    **evaluate_morph(agent, ob_rms, task, task_idx, morph, controller, args),
                    "box_scale": args.box_scale,
                    "box_density_scale": args.box_density_scale,
                    "box_friction_scale": args.box_friction_scale,
                    "board_friction_scale": args.board_friction_scale,
                    "board_height_offset_m": args.board_height_offset,
                    "num_markers": args.num_markers,
                }
                writer.writerow(row)
                f.flush()
                print(
                    f"{task:16s} {split:8s} {controller:14s} {morph:14s} success {row['success_rate']:.2f} "
                    f"final dist {row['mean_final_distance_m']:.3f} m"
                )


if __name__ == "__main__":
    main()
