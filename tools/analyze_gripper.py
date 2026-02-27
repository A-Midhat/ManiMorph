"""
Gripper action distribution analysis for ManiMorph.

Collects full action tensors during policy rollouts and analyses the
distribution of the last valid node's actions (gripper/hand) per task.

For OSC_POSE, each active node outputs 6 action dimensions.  The last
active node is typically the gripper or hand.  This script extracts those
6 dimensions and plots their distributions (KDE) grouped by task.

Expected finding: PickPlaceCan shows a bimodal distribution (grip + release)
while Lift/Door show unimodal distributions (grip-only or no-grip).

Usage:
    python tools/analyze_gripper.py \
        --policy_path output/MR-MT_ManiMorph_OSC_1409 \
        --num_episodes 20
"""

import argparse
import os
import sys
import torch
import numpy as np
from collections import defaultdict
from tqdm import tqdm

from metamorph.config import cfg
from metamorph.algos.ppo.ppo import PPO
from metamorph.algos.ppo.envs import set_ob_rms, get_ob_rms
from tools.train_ppo import set_cfg_options


def collect_gripper_actions(policy, envs, num_episodes, device):
    """
    Run episodes and collect the last-valid-node action per step,
    grouped by task name.

    Returns
    -------
    actions_by_task : dict[str, np.ndarray]
        Maps task name to array of shape (N_steps, action_dim_per_node).
    """
    # Build the task_id_map the same way PPO.train() does
    unique_tasks = sorted(list(set(cfg.ROBOSUITE.ENV_NAMES)))
    all_tasks = cfg.ROBOSUITE.ENV_NAMES
    task_id_map = torch.tensor(
        [unique_tasks.index(t) for t in all_tasks], device=device
    )

    morphologies = cfg.ROBOSUITE.TRAINING_MORPHOLOGIES
    env_names = cfg.ROBOSUITE.ENV_NAMES
    num_envs = cfg.PPO.NUM_ENVS
    node_action_dim = cfg.MODEL.TRANSFORMER.DECODER_OUT_DIM  # e.g. 6 for OSC_POSE
    max_limbs = cfg.MODEL.MAX_LIMBS

    actions_by_task = defaultdict(list)

    obs = envs.reset()
    episodes_done = 0

    pbar = tqdm(total=num_episodes, desc="Collecting gripper actions")

    while episodes_done < num_episodes:
        # Get morph config indices for current envs
        try:
            raw_ids = envs.get_unimal_idx()
            if raw_ids is None:
                raw_ids = [0] * num_envs
        except Exception:
            raw_ids = [0] * num_envs

        unimal_ids = torch.tensor(raw_ids, dtype=torch.long, device=device)
        task_ids = task_id_map[unimal_ids]

        with torch.no_grad():
            _, act, _, _, _ = policy.act(
                obs, unimal_ids=task_ids, compute_val=False
            )

        # act shape: (num_envs, max_limbs * node_action_dim)
        act_np = act.cpu().numpy()

        # Get the per-scalar action padding mask
        act_mask = obs["act_padding_mask"].cpu().bool().numpy()  # (num_envs, max_limbs * node_action_dim)

        for env_i in range(num_envs):
            morph_idx = raw_ids[env_i] if isinstance(raw_ids, list) else int(raw_ids[env_i])
            if morph_idx < len(env_names):
                task_name = env_names[morph_idx]
            else:
                task_name = "Unknown"

            # Find the last valid node's action indices
            # act_mask[env_i] has True for padded (invalid) entries
            valid_mask = ~act_mask[env_i]  # True for valid action scalars

            if not valid_mask.any():
                continue

            # Reshape to (max_limbs, node_action_dim) for easier indexing
            valid_per_node = valid_mask.reshape(max_limbs, node_action_dim)
            act_per_node = act_np[env_i].reshape(max_limbs, node_action_dim)

            # Find the last node that has any valid action
            node_has_valid = valid_per_node.any(axis=1)  # (max_limbs,)
            valid_node_indices = np.where(node_has_valid)[0]

            if len(valid_node_indices) == 0:
                continue

            last_valid_node = valid_node_indices[-1]
            gripper_action = act_per_node[last_valid_node]

            actions_by_task[task_name].append(gripper_action)

        obs, reward, done, infos = envs.step(act)

        for i in range(num_envs):
            if done[i]:
                episodes_done += 1
                pbar.update(1)
                if episodes_done >= num_episodes:
                    break

    pbar.close()

    # Convert lists to arrays
    for task in actions_by_task:
        actions_by_task[task] = np.stack(actions_by_task[task])

    return dict(actions_by_task)


def plot_gripper_distributions(actions_by_task, save_path, node_action_dim):
    """
    Plot KDE of gripper action distributions per task.

    Creates a figure with one row per action dimension (up to node_action_dim)
    and one column per task.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tasks = sorted(actions_by_task.keys())
    n_tasks = len(tasks)

    if n_tasks == 0:
        print("WARNING: No actions collected, skipping plot.")
        return

    # Determine how many action dims to plot
    n_dims = min(node_action_dim, 6)

    # Action dimension labels for OSC_POSE
    dim_labels = ["dx", "dy", "dz", "d_roll", "d_pitch", "d_yaw"]
    if n_dims > len(dim_labels):
        dim_labels.extend([f"dim_{i}" for i in range(len(dim_labels), n_dims)])

    fig, axes = plt.subplots(n_dims, n_tasks, figsize=(4 * n_tasks, 2.5 * n_dims),
                              squeeze=False)
    fig.suptitle("Gripper/Hand Node Action Distributions by Task", fontsize=13, y=1.0)

    # Colour scheme per task
    task_colors = plt.cm.get_cmap("tab10", max(n_tasks, 1))
    color_map = {t: task_colors(i) for i, t in enumerate(tasks)}

    for col, task in enumerate(tasks):
        data = actions_by_task[task]  # (N, node_action_dim)
        for row in range(n_dims):
            ax = axes[row, col]
            dim_data = data[:, row]

            # Histogram + KDE-like smooth histogram
            ax.hist(dim_data, bins=60, density=True, alpha=0.5,
                    color=color_map[task], edgecolor="none")

            # Overlay a KDE if scipy is available
            try:
                from scipy.stats import gaussian_kde
                xs = np.linspace(dim_data.min() - 0.1, dim_data.max() + 0.1, 300)
                kde = gaussian_kde(dim_data, bw_method=0.15)
                ax.plot(xs, kde(xs), color=color_map[task], linewidth=1.5)
            except ImportError:
                pass  # No scipy, histogram alone is fine

            if row == 0:
                ax.set_title(f"{task}\n(n={len(data)})", fontsize=10)
            if col == 0:
                ax.set_ylabel(dim_labels[row], fontsize=9)
            ax.tick_params(labelsize=7)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved gripper action plot to {save_path}")

    # Also create an overlay plot -- all tasks on same axes for comparison
    fig2, axes2 = plt.subplots(2, 3, figsize=(15, 8))
    fig2.suptitle("Gripper Action Distributions -- Task Overlay", fontsize=13)

    for dim_i in range(min(n_dims, 6)):
        ax = axes2[dim_i // 3, dim_i % 3]
        for task in tasks:
            data = actions_by_task[task][:, dim_i]
            ax.hist(data, bins=60, density=True, alpha=0.35,
                    color=color_map[task], edgecolor="none", label=task)
            try:
                from scipy.stats import gaussian_kde
                xs = np.linspace(data.min() - 0.1, data.max() + 0.1, 300)
                kde = gaussian_kde(data, bw_method=0.15)
                ax.plot(xs, kde(xs), color=color_map[task], linewidth=1.5)
            except ImportError:
                pass
        ax.set_title(dim_labels[dim_i], fontsize=10)
        ax.legend(fontsize=8)
        ax.tick_params(labelsize=7)

    plt.tight_layout()
    overlay_path = save_path.replace(".png", "_overlay.png")
    fig2.savefig(overlay_path, dpi=200, bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved overlay plot to {overlay_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Analyse gripper/hand action distributions per task"
    )
    parser.add_argument(
        "--policy_path", required=True, type=str,
        help="Path to the training output directory (contains config.yaml and checkpoint)"
    )
    parser.add_argument(
        "--checkpoint", default=None, type=str,
        help="Checkpoint filename (default: auto-detect latest .pt file)"
    )
    parser.add_argument(
        "--num_episodes", default=20, type=int,
        help="Number of episodes to collect actions from"
    )
    parser.add_argument(
        "--num_envs", default=4, type=int,
        help="Number of parallel environments"
    )
    parser.add_argument(
        "--seed", default=1409, type=int,
        help="Random seed"
    )
    args = parser.parse_args()

    policy_path = args.policy_path

    # Detect checkpoint
    if args.checkpoint:
        model_file = args.checkpoint
    else:
        candidates = [f for f in os.listdir(policy_path) if f.endswith(".pt")]
        if "Robosuite-v0.pt" in candidates:
            model_file = "Robosuite-v0.pt"
        elif candidates:
            ckpts = [c for c in candidates if c.startswith("checkpoint_")]
            if ckpts:
                ckpts.sort(key=lambda x: int(x.split("_")[1].split(".")[0]))
                model_file = ckpts[-1]
            else:
                model_file = candidates[0]
        else:
            print(f"ERROR: No .pt files found in {policy_path}")
            sys.exit(1)

    model_path = os.path.join(policy_path, model_file)
    config_path = os.path.join(policy_path, "config.yaml")

    if not os.path.exists(config_path):
        print(f"ERROR: config.yaml not found at {config_path}")
        sys.exit(1)
    if not os.path.exists(model_path):
        print(f"ERROR: Checkpoint not found at {model_path}")
        sys.exit(1)

    print(f"Policy path:  {policy_path}")
    print(f"Checkpoint:   {model_file}")
    print(f"Num episodes: {args.num_episodes}")

    # Load config and build PPO trainer
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg.merge_from_file(config_path)
    cfg.defrost()
    cfg.PPO.CHECKPOINT_PATH = model_path
    cfg.PPO.NUM_ENVS = args.num_envs
    cfg.DETERMINISTIC = False  # Use stochastic actions to see full distribution
    cfg.VECENV.TYPE = "DummyVecEnv"
    cfg.LOGGING.USE_WANDB = False
    # Do not freeze before set_cfg_options -- it modifies MAX_LIMBS, MAX_ITERS, etc.
    set_cfg_options()
    cfg.freeze()

    device = torch.device(cfg.DEVICE if torch.cuda.is_available() else "cpu")

    ppo_trainer = PPO(print_model=False)
    policy = ppo_trainer.agent
    policy.ac.eval()

    # Collect gripper actions
    actions_by_task = collect_gripper_actions(
        policy, ppo_trainer.envs, args.num_episodes, device
    )

    node_action_dim = cfg.MODEL.TRANSFORMER.DECODER_OUT_DIM

    # Print summary statistics
    print("\n--- Gripper Action Summary ---")
    for task in sorted(actions_by_task.keys()):
        data = actions_by_task[task]
        print(f"\n{task} (n={len(data)} steps):")
        for d in range(min(node_action_dim, 6)):
            dim_data = data[:, d]
            print(f"  dim {d}: mean={dim_data.mean():.4f}  std={dim_data.std():.4f}  "
                  f"min={dim_data.min():.4f}  max={dim_data.max():.4f}")

    # Plot
    save_path = os.path.join(policy_path, "analysis", "gripper_actions.png")
    plot_gripper_distributions(actions_by_task, save_path, node_action_dim)

    # Cleanup
    try:
        ppo_trainer.envs.close()
    except Exception:
        pass

    print("\nDone.")


if __name__ == "__main__":
    main()
