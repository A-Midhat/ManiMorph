"""Evaluate a robosuite Q2 run's policy on every trained (robot, task, controller) pair.

Usage: python tools/robosuite_q2_eval.py --run_dir <OUT_DIR>
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from metamorph.algos.ppo.envs import make_vec_envs, set_ob_rms
from metamorph.algos.ppo.model import Agent
from metamorph.config import cfg

FIELDS = ["robot", "task", "controller", "episodes", "success_rate", "mean_return"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run_dir",
        required=True,
        type=Path,
        help="Training OUT_DIR holding config.yaml",
    )
    parser.add_argument(
        "--checkpoint",
        default="checkpoint_-1.pt",
        help="Checkpoint filename in run_dir",
    )
    parser.add_argument(
        "--episodes", default=25, type=int, help="Episodes per pair, one per env worker"
    )
    parser.add_argument(
        "--in_series", default=5, type=int, help="Env workers per process"
    )
    parser.add_argument("--seed", default=0, type=int, help="Evaluation seed")
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions instead of using the mean",
    )
    parser.add_argument(
        "--out", type=Path, help="Output CSV (default: <run_dir>/eval.csv)"
    )
    return parser.parse_args()


@torch.no_grad()
def evaluate_pair(
    agent, ob_rms, robot: str, task: str, controller: str, task_idx: int, args
) -> dict:
    """Runs one episode per env worker on a single (robot, task, controller) pair."""
    cfg.ROBOSUITE.TRAINING_MORPHOLOGIES = [robot]
    cfg.ROBOSUITE.ENV_NAMES = [task]
    cfg.ROBOSUITE.CONTROLLERS = [controller]
    envs = make_vec_envs(
        training=False, norm_rew=False, num_env=args.episodes, seed=args.seed
    )
    set_ob_rms(envs, ob_rms)
    task_ids = torch.full(
        (args.episodes,), task_idx, dtype=torch.long, device=cfg.DEVICE
    )

    finished = np.zeros(args.episodes, dtype=bool)
    success = np.zeros(args.episodes)
    returns = np.zeros(args.episodes)
    obs = envs.reset()
    while not finished.all():
        _, act, _, _, _ = agent.act(obs, unimal_ids=task_ids, compute_val=False)
        obs, reward, done, infos = envs.step(act)
        returns[~finished] += reward.cpu().numpy().reshape(-1)[~finished]
        for i in np.flatnonzero(np.asarray(done) & ~finished):
            success[i] = float(infos[i]["success"])
            finished[i] = True
    envs.close()
    return {
        "episodes": args.episodes,
        "success_rate": success.mean(),
        "mean_return": returns.mean(),
    }


def main() -> None:
    args = parse_args()
    cfg.merge_from_file(str(args.run_dir / "config.yaml"))
    cfg.DEVICE = "cpu"
    cfg.DETERMINISTIC = not args.stochastic
    cfg.VECENV.TYPE = "SubprocVecEnv"
    cfg.VECENV.IN_SERIES = args.in_series
    cfg.PPO.NUM_ENVS = args.episodes
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    triples = list(
        dict.fromkeys(
            zip(
                cfg.ROBOSUITE.TRAINING_MORPHOLOGIES,
                cfg.ROBOSUITE.ENV_NAMES,
                cfg.ROBOSUITE.CONTROLLERS,
            )
        )
    )
    tasks = sorted(set(cfg.ROBOSUITE.ENV_NAMES))
    actor_critic, ob_rms = torch.load(
        args.run_dir / args.checkpoint, map_location=cfg.DEVICE, weights_only=False
    )
    actor_critic.eval()
    agent = Agent(actor_critic)

    out = args.out or args.run_dir / "eval.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for robot, task, controller in triples:
            start = time.time()
            row = {"robot": robot, "task": task, "controller": controller}
            row |= evaluate_pair(
                agent, ob_rms, robot, task, controller, tasks.index(task), args
            )
            writer.writerow(row)
            f.flush()
            print(
                f"{robot:8s} {task:13s} {controller:14s} success {row['success_rate']:.2f} "
                f"return {row['mean_return']:.1f} ({time.time() - start:.0f}s)",
                flush=True,
            )


if __name__ == "__main__":
    main()
