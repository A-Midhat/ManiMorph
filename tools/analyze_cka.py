"""Centered Kernel Alignment (CKA) analysis: compare layer representations
across different model checkpoints.

CKA (Kornblith et al., 2019) is a representation similarity measure.
Given two representation matrices X (n,p) and Y (n,q), linear CKA is:
    CKA(X,Y) = ||Y^T X||_F^2 / (||X^T X||_F * ||Y^T Y||_F)

This script loads 2+ checkpoints, collects per-layer embeddings on the
*same* set of inputs, and produces CKA heatmaps between all layer pairs
across models.

Usage:
    python tools/analyze_cka.py \
        --policy_paths output/ManiMorph output/ModuMorph \
        --num_episodes 10
"""

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from metamorph.config import cfg, get_default_cfg
from metamorph.algos.ppo.envs import make_vec_envs, set_ob_rms
from metamorph.algos.ppo.model import Agent

from tools.train_ppo import set_cfg_options


# ---------------------------------------------------------------------------
# CKA computation
# ---------------------------------------------------------------------------

def linear_cka(X, Y):
    """Linear CKA between X (n,p) and Y (n,q).

    Kornblith et al., Similarity of Neural Network Representations Revisited
    (ICML 2019).
    """
    # Center columns
    X = X - X.mean(axis=0, keepdims=True)
    Y = Y - Y.mean(axis=0, keepdims=True)

    XtX = X.T @ X  # (p, p)
    YtY = Y.T @ Y  # (q, q)
    YtX = Y.T @ X  # (q, p)

    hsic_xy = np.linalg.norm(YtX, "fro") ** 2
    hsic_xx = np.linalg.norm(XtX, "fro")
    hsic_yy = np.linalg.norm(YtY, "fro")

    return hsic_xy / (hsic_xx * hsic_yy + 1e-10)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_encoder(model):
    """Return (encoder, is_gnn) from a TransformerModel."""
    if hasattr(model, "gnn_encoder"):
        return model.gnn_encoder, True
    elif hasattr(model, "transformer_encoder"):
        return model.transformer_encoder, False
    else:
        raise ValueError("Model has neither gnn_encoder nor transformer_encoder.")


def _resolve_model_path(policy_path):
    """Return (model_file, config_file) from a policy output directory."""
    config_path = os.path.join(policy_path, "config.yaml")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")

    model_path = os.path.join(policy_path, "Robosuite-v0.pt")
    if not os.path.exists(model_path):
        ckpts = sorted(
            [f for f in os.listdir(policy_path) if f.startswith("checkpoint_") and f.endswith(".pt")],
            key=lambda x: int(x.split("_")[1].split(".")[0]),
        )
        if ckpts:
            model_path = os.path.join(policy_path, ckpts[-1])
        else:
            raise FileNotFoundError(f"No .pt checkpoint found in {policy_path}")
    return model_path, config_path


def _short_name(policy_path):
    """Extract a short model name from the path for display."""
    base = os.path.basename(os.path.normpath(policy_path))
    return base


# ---------------------------------------------------------------------------
# Embedding collection (deterministic, shared inputs)
# ---------------------------------------------------------------------------

def collect_layer_embeddings(policy_path, num_episodes, num_envs=4, device_str="cuda:0",
                              shared_envs=None, shared_ob_rms=None):
    """Run episodes and collect per-layer averaged node embeddings.

    If shared_envs and shared_ob_rms are provided, they are used directly
    (to ensure the same inputs across models). Otherwise creates new envs.

    Returns:
        layer_embs  : dict  layer_idx -> np.ndarray (N, d_model)
                      where layer_idx -1 = pre-encoder, 0..L-1 = after each layer
        envs        : the environment instance (for reuse)
        ob_rms      : observation running mean/std (for reuse)
        obs_history : list of observation dicts (for replaying with other models)
    """
    model_path, config_path = _resolve_model_path(policy_path)

    # --- Load config ---
    cfg.defrost()
    cfg.merge_from_file(config_path)
    cfg.PPO.CHECKPOINT_PATH = model_path
    cfg.PPO.NUM_ENVS = num_envs
    cfg.DETERMINISTIC = True
    cfg.VECENV.TYPE = "DummyVecEnv"
    cfg.LOGGING.USE_WANDB = False
    set_cfg_options()

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    cfg.DEVICE = str(device)

    # --- Load model ---
    loaded = torch.load(model_path, map_location=device)
    if isinstance(loaded, (list, tuple)):
        actor_critic, ob_rms_loaded = loaded[0], loaded[1]
    else:
        actor_critic = loaded
        ob_rms_loaded = None

    actor_critic.to(device)
    actor_critic.eval()
    agent = Agent(actor_critic)

    # --- Envs ---
    if shared_envs is None:
        envs = make_vec_envs(training=False, norm_rew=False)
        set_ob_rms(envs, ob_rms_loaded)
    else:
        envs = shared_envs
        set_ob_rms(envs, shared_ob_rms if shared_ob_rms else ob_rms_loaded)

    # --- Identify encoder ---
    mu_net = actor_critic.mu_net
    encoder, is_gnn = _get_encoder(mu_net)
    num_layers = len(encoder.layers)

    # Task ID map
    unique_tasks = sorted(list(set(cfg.ROBOSUITE.ENV_NAMES)))
    task_id_map = torch.tensor(
        [unique_tasks.index(t) for t in cfg.ROBOSUITE.ENV_NAMES], device=device
    )

    # --- Register hooks ---
    layer_captures = {}
    pre_encoder_capture = []

    def _make_layer_hook(idx):
        def hook(module, inp, out):
            if isinstance(out, tuple):
                out = out[0]
            layer_captures.setdefault(idx, []).append(out.detach().cpu())
        return hook

    handles = []
    for i, layer in enumerate(encoder.layers):
        h = layer.register_forward_hook(_make_layer_hook(i))
        handles.append(h)

    def _encoder_input_hook(module, inp):
        src = inp[0] if isinstance(inp, tuple) else inp
        if isinstance(src, tuple):
            src = src[0]
        pre_encoder_capture.append(src.detach().cpu())

    h_enc = encoder.register_forward_pre_hook(_encoder_input_hook)
    handles.append(h_enc)

    # --- Run episodes ---
    obs_masks_all = []
    obs_history = []

    obs = envs.reset()
    ep_completed = 0
    print(f"  Collecting embeddings ({num_episodes} episodes)...")

    while ep_completed < num_episodes:
        if hasattr(envs, "get_unimal_idx"):
            unimal_ids = envs.get_unimal_idx()
        else:
            unimal_ids = [0] * num_envs

        unimal_ids_tensor = torch.tensor(unimal_ids, dtype=torch.long, device=device)
        task_ids = task_id_map[unimal_ids_tensor]

        # Save obs for potential replay
        obs_snapshot = {k: v.cpu().clone() if isinstance(v, torch.Tensor) else v for k, v in obs.items()}
        obs_history.append(obs_snapshot)
        obs_masks_all.append(obs["obs_padding_mask"].cpu().numpy().copy())

        with torch.no_grad():
            _, act, _, _, _ = agent.act(obs, unimal_ids=task_ids, compute_val=False)

        obs, reward, done, infos = envs.step(act)

        for i_env in range(num_envs):
            if done[i_env]:
                ep_completed += 1
                if ep_completed >= num_episodes:
                    break

    # --- Remove hooks ---
    for h in handles:
        h.remove()

    # --- Process ---
    num_steps = len(pre_encoder_capture)
    obs_masks_np = np.concatenate(obs_masks_all[:num_steps], axis=0)

    def _process_captures(captures, is_gnn_fmt):
        stacked = torch.cat(captures, dim=1 if not is_gnn_fmt else 0)
        if not is_gnn_fmt:
            stacked = stacked.permute(1, 0, 2)
        arr = stacked.numpy()
        valid_mask = ~obs_masks_np[:arr.shape[0]].astype(bool)
        valid_mask_exp = valid_mask[:, :, None].astype(np.float32)
        num_valid = valid_mask_exp.sum(axis=1).clip(min=1)
        avg_emb = (arr * valid_mask_exp).sum(axis=1) / num_valid
        return avg_emb

    result_layers = {}
    result_layers[-1] = _process_captures(pre_encoder_capture, is_gnn)
    for layer_idx in range(num_layers):
        if layer_idx in layer_captures:
            result_layers[layer_idx] = _process_captures(layer_captures[layer_idx], is_gnn)

    return result_layers, envs, ob_rms_loaded, obs_history


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_cka_heatmap(cka_matrix, row_labels, col_labels, title, save_path):
    """Plot a single CKA heatmap."""
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cka_matrix, vmin=0, vmax=1, cmap="inferno", aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Linear CKA", fontsize=11)

    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(row_labels, fontsize=9)

    # Annotate cells
    for i in range(len(row_labels)):
        for j in range(len(col_labels)):
            val = cka_matrix[i, j]
            text_color = "white" if val < 0.5 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=7)

    ax.set_title(title, fontsize=13, pad=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[CKA] Saved heatmap to {save_path}")


def plot_multi_cka(all_cka_matrices, model_names, layer_labels_list, save_path):
    """Plot CKA heatmaps for all model pairs in a grid."""
    n_models = len(model_names)
    n_pairs = n_models * (n_models - 1) // 2 + n_models  # include self-comparisons

    # Determine grid layout
    pairs = []
    for i in range(n_models):
        for j in range(i, n_models):
            pairs.append((i, j))

    n_cols = min(3, len(pairs))
    n_rows = (len(pairs) + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7 * n_cols, 6 * n_rows), squeeze=False)

    for ax_idx, (i, j) in enumerate(pairs):
        row = ax_idx // n_cols
        col = ax_idx % n_cols
        ax = axes[row][col]

        cka_mat = all_cka_matrices[(i, j)]
        im = ax.imshow(cka_mat, vmin=0, vmax=1, cmap="inferno", aspect="auto")

        row_labels = layer_labels_list[i]
        col_labels = layer_labels_list[j]

        ax.set_xticks(np.arange(len(col_labels)))
        ax.set_yticks(np.arange(len(row_labels)))
        ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(row_labels, fontsize=8)

        # Annotate
        for ri in range(len(row_labels)):
            for ci in range(len(col_labels)):
                val = cka_mat[ri, ci]
                text_color = "white" if val < 0.5 else "black"
                ax.text(ci, ri, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=6)

        ax.set_title(f"{model_names[i]} vs {model_names[j]}", fontsize=11)
        ax.set_xlabel(model_names[j], fontsize=10)
        ax.set_ylabel(model_names[i], fontsize=10)

    # Hide unused axes
    for ax_idx in range(len(pairs), n_rows * n_cols):
        row = ax_idx // n_cols
        col = ax_idx % n_cols
        axes[row][col].set_visible(False)

    fig.suptitle("Centered Kernel Alignment (CKA) Across Models", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[CKA] Saved multi-model comparison to {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="CKA analysis comparing layer representations across model checkpoints"
    )
    parser.add_argument(
        "--policy_paths", nargs="+", required=True, type=str,
        help="Paths to 2+ training output directories to compare"
    )
    parser.add_argument(
        "--num_episodes", default=10, type=int,
        help="Number of episodes to collect embeddings from"
    )
    parser.add_argument(
        "--num_envs", default=4, type=int,
        help="Number of parallel environments for data collection"
    )
    parser.add_argument(
        "--device", default="cuda:0", type=str,
        help="Device to run models on"
    )
    parser.add_argument(
        "--save_dir", default=None, type=str,
        help="Directory to save outputs (default: first policy_path/analysis/)"
    )
    args = parser.parse_args()

    if len(args.policy_paths) < 2:
        print("Warning: CKA comparison requires 2+ models. Will compute self-CKA only.")

    model_names = [_short_name(p) for p in args.policy_paths]
    print(f"[CKA] Comparing {len(args.policy_paths)} models: {model_names}")

    # --- Collect embeddings for each model ---
    all_layer_embs = []
    all_layer_labels = []

    for idx, policy_path in enumerate(args.policy_paths):
        print(f"\n[CKA] Loading model {idx+1}/{len(args.policy_paths)}: {model_names[idx]}")

        layer_embs, envs, ob_rms, obs_history = collect_layer_embeddings(
            policy_path, args.num_episodes, args.num_envs, args.device
        )

        # Close envs after each model (they may have different configs)
        try:
            envs.close()
        except Exception:
            pass

        # Build layer labels
        layer_indices = sorted(layer_embs.keys())
        labels = []
        for li in layer_indices:
            if li == -1:
                labels.append("Pre-Enc")
            else:
                labels.append(f"L{li}")

        all_layer_embs.append(layer_embs)
        all_layer_labels.append(labels)

        n_samples = layer_embs[layer_indices[0]].shape[0]
        print(f"  Collected {len(layer_indices)} layers, {n_samples} samples")

    # --- Compute CKA matrices ---
    # Truncate all models to the same number of samples (minimum across models)
    min_samples = min(
        embs[sorted(embs.keys())[0]].shape[0] for embs in all_layer_embs
    )
    print(f"\n[CKA] Using {min_samples} shared samples for comparison")

    # Truncate
    for idx in range(len(all_layer_embs)):
        for li in all_layer_embs[idx]:
            all_layer_embs[idx][li] = all_layer_embs[idx][li][:min_samples]

    all_cka_matrices = {}

    for i in range(len(args.policy_paths)):
        for j in range(i, len(args.policy_paths)):
            layers_i = sorted(all_layer_embs[i].keys())
            layers_j = sorted(all_layer_embs[j].keys())

            cka_mat = np.zeros((len(layers_i), len(layers_j)))

            for ri, li in enumerate(layers_i):
                for ci, lj in enumerate(layers_j):
                    X = all_layer_embs[i][li]
                    Y = all_layer_embs[j][lj]
                    cka_mat[ri, ci] = linear_cka(X, Y)

            all_cka_matrices[(i, j)] = cka_mat

            # Print summary
            print(f"\n  CKA: {model_names[i]} vs {model_names[j]}")
            print(f"  Diagonal (same-layer) CKA: ", end="")
            diag_vals = [cka_mat[k, k] for k in range(min(len(layers_i), len(layers_j)))]
            print(", ".join([f"{v:.3f}" for v in diag_vals]))

    # --- Save outputs ---
    save_dir = args.save_dir
    if save_dir is None:
        save_dir = os.path.join(args.policy_paths[0], "analysis")
    os.makedirs(save_dir, exist_ok=True)

    # Save individual heatmaps for each pair
    for (i, j), cka_mat in all_cka_matrices.items():
        pair_name = f"{model_names[i]}_vs_{model_names[j]}"
        heatmap_path = os.path.join(save_dir, f"cka_{pair_name}.png")
        plot_cka_heatmap(
            cka_mat,
            row_labels=all_layer_labels[i],
            col_labels=all_layer_labels[j],
            title=f"CKA: {model_names[i]} vs {model_names[j]}",
            save_path=heatmap_path,
        )

    # Save combined grid
    if len(args.policy_paths) >= 2:
        combined_path = os.path.join(save_dir, "cka_comparison.png")
        plot_multi_cka(all_cka_matrices, model_names, all_layer_labels, combined_path)

    # Save numerical results
    json_results = {
        "models": model_names,
        "policy_paths": args.policy_paths,
        "num_samples": int(min_samples),
        "num_episodes": args.num_episodes,
        "pairs": {},
    }
    for (i, j), cka_mat in all_cka_matrices.items():
        pair_key = f"{model_names[i]}_vs_{model_names[j]}"
        json_results["pairs"][pair_key] = {
            "row_labels": all_layer_labels[i],
            "col_labels": all_layer_labels[j],
            "cka_matrix": cka_mat.tolist(),
        }

    json_path = os.path.join(save_dir, "cka_results.json")
    with open(json_path, "w") as f:
        json.dump(json_results, f, indent=2)
    print(f"\n[CKA] Saved numerical results to {json_path}")


if __name__ == "__main__":
    main()
