"""Attention map analysis for ManiMorph.

Loads a trained checkpoint, runs episodes per (robot, task) combo with
return_attention=True, and visualises which robot nodes the object node
attends to (and vice versa) across Transformer layers.

Usage:
    python tools/analyze_attention.py \
        --policy_path output/MR-MT_ManiMorph_OSC_1409 \
        --num_episodes 20 \
        --checkpoint Robosuite-v0.pt
"""

import argparse
import os
import sys
import json

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
from metamorph.config import cfg
from metamorph.algos.ppo.ppo import PPO
from metamorph.algos.ppo.envs import make_vec_envs, set_ob_rms, get_ob_rms
from metamorph.algos.ppo.model import Agent
from tools.train_ppo import set_cfg_options


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Generic robot-node labels ordered by typical structure:
# base, arm links..., hand, gripper, (padding...), object
_GENERIC_NODE_LABELS = [
    "base", "link1", "link2", "link3", "link4",
    "link5", "link6", "hand", "gripper", "pad",
    "object",
]


def _node_labels(max_limbs, add_object_node):
    """Return short labels for each node index."""
    labels = []
    for i in range(max_limbs):
        if add_object_node and i == max_limbs - 1:
            labels.append("object")
        elif i < len(_GENERIC_NODE_LABELS) - 1:
            labels.append(_GENERIC_NODE_LABELS[i])
        else:
            labels.append(f"n{i}")
    return labels


def _collect_attention_maps(policy, envs, task_id_map, num_episodes, device,
                            max_limbs, use_hn_task):
    """Run episodes and collect per-step attention maps.

    Returns:
        attn_by_task: dict[task_name] -> list of (num_layers, seq, seq) numpy arrays
                      Each entry is one *step*'s worth of attention (averaged over
                      batch dim, which is NUM_ENVS).
    """
    unique_tasks = sorted(list(set(cfg.ROBOSUITE.ENV_NAMES)))
    all_tasks = cfg.ROBOSUITE.ENV_NAMES

    # We will accumulate per-step attention keyed by task name.
    # Because envs are multi-task and we can't easily control which task each
    # env is on, we tag each step by its task index.
    attn_by_task = {t: [] for t in unique_tasks}

    obs = envs.reset()
    episodes_done = 0
    num_envs = cfg.PPO.NUM_ENVS

    print(f"[Attention] Collecting attention over {num_episodes} episodes "
          f"({num_envs} parallel envs, {len(unique_tasks)} tasks)...")

    steps = 0
    max_steps = num_episodes * 600  # safety cap

    while episodes_done < num_episodes and steps < max_steps:
        # Get task ids for this step
        if use_hn_task:
            unimal_ids_raw = envs.get_unimal_idx()
        else:
            unimal_ids_raw = [0] * num_envs
        unimal_ids = torch.tensor(unimal_ids_raw, dtype=torch.long, device=device)
        task_ids = task_id_map[unimal_ids]

        # Forward with attention
        with torch.no_grad():
            val, pi, v_attn, mu_attn, _, _ = policy.ac(
                obs, return_attention=True, unimal_ids=task_ids, compute_val=False
            )

        # Use mu_attn (policy network) -- more interpretable for analysis
        attn_maps = mu_attn  # list of tensors per layer, or None for GNN

        if attn_maps is not None and attn_maps[0] is not None:
            # Stack layers: (num_layers, batch, seq, seq)
            stacked = torch.stack(attn_maps, dim=0)  # (L, B, S, S)
            stacked_np = stacked.cpu().numpy()

            # Tag each env's attention by its task
            for env_i in range(num_envs):
                pair_idx = unimal_ids_raw[env_i]
                task_name = all_tasks[pair_idx]
                # (num_layers, seq, seq)
                attn_by_task[task_name].append(stacked_np[:, env_i, :, :])

        # Step environment
        act = pi.sample() if not cfg.DETERMINISTIC else pi.loc
        obs, reward, done, infos = envs.step(act)
        episodes_done += sum(done)
        steps += 1

    print(f"[Attention] Collected {steps} steps, {episodes_done} episodes.")
    for t in unique_tasks:
        print(f"  {t}: {len(attn_by_task[t])} steps")

    return attn_by_task


def _aggregate_attention(attn_by_task, max_limbs):
    """Average attention maps per task.

    Returns:
        avg_attn: dict[task_name] -> (num_layers, seq, seq) numpy array
    """
    avg_attn = {}
    for task, maps_list in attn_by_task.items():
        if len(maps_list) == 0:
            continue
        stacked = np.stack(maps_list, axis=0)  # (num_steps, num_layers, seq, seq)
        avg_attn[task] = stacked.mean(axis=0)  # (num_layers, seq, seq)
    return avg_attn


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_object_to_robot_attention(avg_attn, max_limbs, add_object_node, save_path):
    """Plot: How much does the object node attend to each robot node?

    Creates a grid: rows = tasks, columns = layers.
    Each cell is a bar chart showing attention FROM object TO each other node.
    """
    if not add_object_node:
        print("[Attention] ADD_OBJECT_NODE is False -- skipping object-to-robot plot.")
        return

    tasks = sorted(avg_attn.keys())
    if len(tasks) == 0:
        print("[Attention] No attention data collected. Skipping plot.")
        return

    num_layers = avg_attn[tasks[0]].shape[0]
    labels = _node_labels(max_limbs, add_object_node)
    obj_idx = max_limbs - 1

    fig, axes = plt.subplots(
        len(tasks), num_layers,
        figsize=(4 * num_layers, 3 * len(tasks)),
        squeeze=False,
    )
    fig.suptitle("Object Node -> Robot Node Attention (per task, per layer)",
                 fontsize=14, y=1.02)

    for row, task in enumerate(tasks):
        attn = avg_attn[task]  # (num_layers, seq, seq)
        for col in range(num_layers):
            ax = axes[row, col]
            # Attention FROM object node (row = obj_idx) TO each node
            attn_from_obj = attn[col, obj_idx, :]  # (seq,)

            # Exclude self-attention and padding (show all for transparency)
            x = np.arange(max_limbs)
            colors = []
            for i in range(max_limbs):
                if i == obj_idx:
                    colors.append("#d62728")  # red for self
                elif labels[i] in ("hand", "gripper"):
                    colors.append("#2ca02c")  # green for hand/gripper
                elif labels[i].startswith("pad"):
                    colors.append("#cccccc")  # grey for padding
                else:
                    colors.append("#1f77b4")  # blue for arm/base
            ax.bar(x, attn_from_obj, color=colors, edgecolor="none", width=0.7)
            ax.set_ylim(0, max(attn_from_obj.max() * 1.15, 0.01))
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=60, fontsize=6, ha="right")

            if row == 0:
                ax.set_title(f"Layer {col}", fontsize=10)
            if col == 0:
                ax.set_ylabel(task, fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Attention] Saved object->robot attention: {save_path}")


def plot_full_attention_heatmaps(avg_attn, max_limbs, add_object_node, save_path):
    """Plot full NxN attention heatmaps per task (averaged across layers)."""
    tasks = sorted(avg_attn.keys())
    if len(tasks) == 0:
        return

    labels = _node_labels(max_limbs, add_object_node)

    fig, axes = plt.subplots(
        1, len(tasks),
        figsize=(5 * len(tasks), 5),
        squeeze=False,
    )
    fig.suptitle("Average Attention (across layers) per Task", fontsize=14, y=1.02)

    for col, task in enumerate(tasks):
        attn = avg_attn[task]  # (num_layers, seq, seq)
        avg_across_layers = attn.mean(axis=0)  # (seq, seq)

        ax = axes[0, col]
        if HAS_SEABORN:
            sns.heatmap(
                avg_across_layers, ax=ax, cmap="viridis",
                xticklabels=labels, yticklabels=labels,
                square=True, cbar_kws={"shrink": 0.6},
                vmin=0, vmax=avg_across_layers.max(),
            )
        else:
            im = ax.imshow(avg_across_layers, cmap="viridis", aspect="equal",
                           vmin=0, vmax=avg_across_layers.max())
            ax.set_xticks(range(max_limbs))
            ax.set_xticklabels(labels, rotation=60, fontsize=6, ha="right")
            ax.set_yticks(range(max_limbs))
            ax.set_yticklabels(labels, fontsize=6)
            plt.colorbar(im, ax=ax, shrink=0.6)
        ax.set_title(task, fontsize=10)
        ax.set_xlabel("Key (attended to)")
        ax.set_ylabel("Query (attending from)")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Attention] Saved full heatmaps: {save_path}")


def plot_robot_to_object_attention(avg_attn, max_limbs, add_object_node, save_path):
    """Plot: How much does each robot node attend TO the object node?

    Creates a grid: rows = tasks, one column showing bar chart of
    attention TO object FROM each robot node (averaged across layers).
    """
    if not add_object_node:
        return

    tasks = sorted(avg_attn.keys())
    if len(tasks) == 0:
        return

    labels = _node_labels(max_limbs, add_object_node)
    obj_idx = max_limbs - 1

    fig, axes = plt.subplots(
        1, len(tasks),
        figsize=(4 * len(tasks), 4),
        squeeze=False,
    )
    fig.suptitle("Robot Nodes -> Object Node Attention (avg across layers)",
                 fontsize=13, y=1.02)

    for col, task in enumerate(tasks):
        attn = avg_attn[task]  # (num_layers, seq, seq)
        # Attention TO object node (column = obj_idx) FROM each node, averaged over layers
        attn_to_obj = attn[:, :, obj_idx].mean(axis=0)  # (seq,)

        ax = axes[0, col]
        x = np.arange(max_limbs)
        colors = []
        for i in range(max_limbs):
            if i == obj_idx:
                colors.append("#d62728")  # red for self
            elif labels[i] in ("hand", "gripper"):
                colors.append("#2ca02c")  # green for hand/gripper
            elif labels[i].startswith("pad"):
                colors.append("#cccccc")
            else:
                colors.append("#1f77b4")
        ax.bar(x, attn_to_obj, color=colors, edgecolor="none", width=0.7)
        ax.set_ylim(0, max(attn_to_obj.max() * 1.15, 0.01))
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=60, fontsize=7, ha="right")
        ax.set_title(task, fontsize=10)
        if col == 0:
            ax.set_ylabel("Attention weight", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Attention] Saved robot->object attention: {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Analyze Transformer attention maps from a trained ManiMorph checkpoint."
    )
    parser.add_argument(
        "--policy_path", required=True, type=str,
        help="Path to the training output directory (contains config.yaml and .pt files)."
    )
    parser.add_argument(
        "--checkpoint", default="Robosuite-v0.pt", type=str,
        help="Checkpoint filename inside policy_path (default: Robosuite-v0.pt)."
    )
    parser.add_argument(
        "--num_episodes", default=20, type=int,
        help="Total number of episodes to collect attention data over."
    )
    parser.add_argument(
        "--num_envs", default=4, type=int,
        help="Number of parallel environments to use for collection."
    )
    parser.add_argument(
        "--device", default=None, type=str,
        help="Device to run on (default: use config's DEVICE)."
    )
    args = parser.parse_args()

    policy_path = args.policy_path
    model_path = os.path.join(policy_path, args.checkpoint)
    config_path = os.path.join(policy_path, "config.yaml")

    if not os.path.exists(config_path):
        print(f"[Error] Config not found: {config_path}")
        sys.exit(1)
    if not os.path.exists(model_path):
        print(f"[Error] Checkpoint not found: {model_path}")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Load config
    # ------------------------------------------------------------------
    cfg.merge_from_file(config_path)
    cfg.PPO.CHECKPOINT_PATH = model_path
    cfg.PPO.NUM_ENVS = args.num_envs
    cfg.VECENV.TYPE = "DummyVecEnv"
    cfg.DETERMINISTIC = True
    cfg.LOGGING.USE_WANDB = False
    if args.device:
        cfg.DEVICE = args.device
    set_cfg_options()

    device = torch.device(cfg.DEVICE)
    max_limbs = cfg.MODEL.MAX_LIMBS
    add_object_node = cfg.MODEL.ADD_OBJECT_NODE
    use_hn_task = cfg.MODEL.TRANSFORMER.USE_HN_TASK
    model_type = cfg.MODEL.TYPE

    # ------------------------------------------------------------------
    # Check model type
    # ------------------------------------------------------------------
    if model_type not in ("transformer",):
        print(f"[Attention] Model type is '{model_type}'. "
              f"Attention maps are only available for Transformer models.")
        if model_type == "gnn":
            print("[Attention] GNN returns None for attention maps. "
                  "Skipping attention analysis.")
        sys.exit(0)

    # ------------------------------------------------------------------
    # Build trainer (loads checkpoint + creates envs)
    # ------------------------------------------------------------------
    print("[Attention] Loading checkpoint and creating environments...")
    ppo_trainer = PPO(print_model=False)
    policy = ppo_trainer.agent
    policy.ac.eval()

    envs = ppo_trainer.envs

    # Task ID mapping (same as in PPO.train)
    unique_tasks = sorted(list(set(cfg.ROBOSUITE.ENV_NAMES)))
    all_tasks = cfg.ROBOSUITE.ENV_NAMES
    task_id_map = torch.tensor(
        [unique_tasks.index(t) for t in all_tasks], device=device
    )

    # ------------------------------------------------------------------
    # Collect attention data
    # ------------------------------------------------------------------
    attn_by_task = _collect_attention_maps(
        policy, envs, task_id_map, args.num_episodes, device,
        max_limbs, use_hn_task,
    )

    # Aggregate
    avg_attn = _aggregate_attention(attn_by_task, max_limbs)

    if len(avg_attn) == 0:
        print("[Attention] No attention data was collected. "
              "Check that the model returns attention maps.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Save raw data
    # ------------------------------------------------------------------
    analysis_dir = os.path.join(policy_path, "analysis")
    os.makedirs(analysis_dir, exist_ok=True)

    raw_data = {}
    for task, arr in avg_attn.items():
        raw_data[task] = arr.tolist()
    raw_path = os.path.join(analysis_dir, "attention_maps_raw.json")
    with open(raw_path, "w") as f:
        json.dump(raw_data, f)
    print(f"[Attention] Saved raw data: {raw_path}")

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------
    plot_object_to_robot_attention(
        avg_attn, max_limbs, add_object_node,
        os.path.join(analysis_dir, "attention_object_to_robot.png"),
    )
    plot_full_attention_heatmaps(
        avg_attn, max_limbs, add_object_node,
        os.path.join(analysis_dir, "attention_full_heatmaps.png"),
    )
    plot_robot_to_object_attention(
        avg_attn, max_limbs, add_object_node,
        os.path.join(analysis_dir, "attention_robot_to_object.png"),
    )

    # Also save the combined canonical figure
    plot_object_to_robot_attention(
        avg_attn, max_limbs, add_object_node,
        os.path.join(analysis_dir, "attention_maps.png"),
    )

    # Cleanup
    envs.close()
    print("[Attention] Done.")


if __name__ == "__main__":
    main()
