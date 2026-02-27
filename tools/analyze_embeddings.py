"""
Embedding analysis script for ManiMorph.

Collects pre-FiLM and post-FiLM intermediate embeddings from the policy's
Transformer/GNN encoder, then visualises them with t-SNE in a 2x2 grid:
    Top-left:     pre-FiLM  coloured by morphology
    Top-right:    pre-FiLM  coloured by task
    Bottom-left:  post-FiLM coloured by morphology
    Bottom-right: post-FiLM coloured by task

Expected finding: pre-FiLM clusters by morphology, post-FiLM clusters by task.

Usage:
    python tools/analyze_embeddings.py \
        --policy_path output/MR-MT_ManiMorph_OSC_1409 \
        --num_episodes 10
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
from metamorph.algos.ppo.envs import make_vec_envs, set_ob_rms, get_ob_rms
from tools.train_ppo import set_cfg_options

# ---------------------------------------------------------------------------
# Hook helpers
# ---------------------------------------------------------------------------

_pre_film_buffer = []
_post_film_buffer = []


def _make_encoder_hook():
    """Forward hook for the Transformer/GNN encoder (pre-FiLM output)."""
    def hook_fn(module, inp, out):
        # Transformer encoder output: (seq_len, batch, d_model)
        # GNN encoder output:         (batch, seq_len, d_model) -- permuted later
        _pre_film_buffer.append(out.detach().cpu())
    return hook_fn


def _make_post_film_capture(transformer_model):
    """
    Capture post-FiLM embeddings by inserting a lightweight wrapper around the
    section of TransformerModel.forward that applies FiLM.

    Because the FiLM application is inline (not a separate nn.Module), we
    instead register a hook on ``hnet_t`` (the FiLM generator MLP) to know
    the gamma/beta, and combine with the pre-FiLM buffer entry that was
    captured in the same forward pass.
    """
    if not hasattr(transformer_model, 'hnet_t'):
        # No FiLM -- post-FiLM == pre-FiLM; we duplicate in the collector
        return None

    def hook_fn(module, inp, out):
        # out = film_params, shape (batch, 2 * d_model)
        film_params = out.detach().cpu()
        gamma, beta = torch.chunk(film_params, 2, dim=-1)
        # The most recent entry in _pre_film_buffer corresponds to this
        # forward pass (same model instance, synchronous execution).
        if len(_pre_film_buffer) > 0:
            pre_film = _pre_film_buffer[-1]  # (seq, batch, d_model)
            gamma_b = gamma.unsqueeze(0)     # (1, batch, d_model)
            beta_b = beta.unsqueeze(0)       # (1, batch, d_model)
            post_film = gamma_b * pre_film + beta_b
            _post_film_buffer.append(post_film)

    handle = transformer_model.hnet_t.register_forward_hook(hook_fn)
    return handle


# ---------------------------------------------------------------------------
# Env-iteration helpers
# ---------------------------------------------------------------------------

def collect_embeddings(policy, envs, morph_cfg, num_episodes, device):
    """
    Run episodes and collect per-step embeddings with their task/robot labels.

    Returns
    -------
    pre_film_all  : np.ndarray  (N, d_model)
    post_film_all : np.ndarray  (N, d_model)
    labels_robot  : list[str]
    labels_task   : list[str]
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
    pre_film_collected = []
    post_film_collected = []
    robot_labels = []
    task_labels = []

    obs = envs.reset()
    episodes_done = 0
    step_count = 0
    ep_dones = np.zeros(num_envs, dtype=bool)

    pbar = tqdm(total=num_episodes, desc="Collecting embeddings")

    while episodes_done < num_episodes:
        # Clear buffers before each forward pass
        _pre_film_buffer.clear()
        _post_film_buffer.clear()

        # Get unimal_ids (morph config indices) for current envs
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

        # Gather the embeddings captured by hooks
        if len(_pre_film_buffer) > 0:
            # mu_net hook fires -- take the last one (mu_net, not v_net)
            # Both v_net and mu_net share the same architecture; we want mu_net.
            # Since act() calls forward() which calls v_net then mu_net,
            # the LAST pre_film entry is from mu_net.
            pre_emb = _pre_film_buffer[-1]  # (seq, batch, d_model)
        else:
            pre_emb = None

        if len(_post_film_buffer) > 0:
            post_emb = _post_film_buffer[-1]  # (seq, batch, d_model)
        else:
            post_emb = pre_emb  # no FiLM -- duplicate

        if pre_emb is not None:
            # Average across the sequence dimension (all valid nodes)
            obs_mask = obs["obs_padding_mask"].cpu().bool()  # (batch, seq)
            valid_mask = ~obs_mask  # True for real nodes

            # pre_emb shape: (seq, batch, d_model)
            pre_emb_bf = pre_emb.permute(1, 0, 2)  # (batch, seq, d_model)
            if post_emb is not None:
                post_emb_bf = post_emb.permute(1, 0, 2)
            else:
                post_emb_bf = pre_emb_bf

            for env_i in range(num_envs):
                mask_i = valid_mask[env_i]  # (seq,)
                n_valid = mask_i.sum().item()
                if n_valid == 0:
                    continue

                # Mean-pool over valid nodes
                pre_vec = pre_emb_bf[env_i][mask_i].mean(dim=0).numpy()
                post_vec = post_emb_bf[env_i][mask_i].mean(dim=0).numpy()

                morph_idx = raw_ids[env_i] if isinstance(raw_ids, list) else int(raw_ids[env_i])
                if morph_idx < len(morphologies):
                    robot_name = morphologies[morph_idx]
                    task_name = env_names[morph_idx]
                else:
                    robot_name = "Unknown"
                    task_name = "Unknown"

                pre_film_collected.append(pre_vec)
                post_film_collected.append(post_vec)
                robot_labels.append(robot_name)
                task_labels.append(task_name)

        obs, reward, done, infos = envs.step(act)
        step_count += 1

        for i in range(num_envs):
            if done[i] and not ep_dones[i]:
                episodes_done += 1
                pbar.update(1)
                if episodes_done >= num_episodes:
                    break
        # Reset tracking per env on done
        for i in range(num_envs):
            if done[i]:
                ep_dones[i] = False

    pbar.close()

    if len(pre_film_collected) == 0:
        print("ERROR: No embeddings collected. Check that hooks are working.")
        sys.exit(1)

    return (
        np.stack(pre_film_collected),
        np.stack(post_film_collected),
        robot_labels,
        task_labels,
    )


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_tsne_grid(pre_film, post_film, robot_labels, task_labels, save_path):
    """Create 2x2 t-SNE grid and save."""
    from sklearn.manifold import TSNE
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print(f"Running t-SNE on {pre_film.shape[0]} samples, d={pre_film.shape[1]} ...")

    perplexity = min(30, max(5, pre_film.shape[0] // 4))

    tsne_pre = TSNE(n_components=2, perplexity=perplexity, random_state=42, n_iter=1000)
    tsne_post = TSNE(n_components=2, perplexity=perplexity, random_state=42, n_iter=1000)

    emb_pre = tsne_pre.fit_transform(pre_film)
    emb_post = tsne_post.fit_transform(post_film)

    unique_robots = sorted(set(robot_labels))
    unique_tasks = sorted(set(task_labels))

    # Colour maps
    robot_cmap = plt.cm.get_cmap("tab10", max(len(unique_robots), 1))
    task_cmap = plt.cm.get_cmap("Set2", max(len(unique_tasks), 1))
    robot_color_map = {r: robot_cmap(i) for i, r in enumerate(unique_robots)}
    task_color_map = {t: task_cmap(i) for i, t in enumerate(unique_tasks)}

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle("Embedding t-SNE Analysis (mean-pooled over nodes)", fontsize=14, y=0.98)

    configs = [
        (axes[0, 0], emb_pre,  robot_labels, robot_color_map, "Pre-FiLM by Morphology",  unique_robots),
        (axes[0, 1], emb_pre,  task_labels,  task_color_map,  "Pre-FiLM by Task",         unique_tasks),
        (axes[1, 0], emb_post, robot_labels, robot_color_map, "Post-FiLM by Morphology",  unique_robots),
        (axes[1, 1], emb_post, task_labels,  task_color_map,  "Post-FiLM by Task",         unique_tasks),
    ]

    for ax, emb, labels, cmap, title, legend_keys in configs:
        for key in legend_keys:
            mask = [l == key for l in labels]
            if sum(mask) == 0:
                continue
            idx = np.array(mask)
            ax.scatter(
                emb[idx, 0], emb[idx, 1],
                c=[cmap[key]] * sum(mask),
                label=key, alpha=0.6, s=15, edgecolors="none",
            )
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=8, markerscale=2, loc="best")
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved t-SNE plot to {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Analyse pre-FiLM and post-FiLM embeddings via t-SNE"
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
        "--num_episodes", default=10, type=int,
        help="Number of episodes to collect embeddings from"
    )
    parser.add_argument(
        "--num_envs", default=4, type=int,
        help="Number of parallel environments for collection"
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
        # Auto-detect: prefer Robosuite-v0.pt, else latest checkpoint_*.pt
        candidates = [f for f in os.listdir(policy_path) if f.endswith(".pt")]
        if "Robosuite-v0.pt" in candidates:
            model_file = "Robosuite-v0.pt"
        elif candidates:
            # Sort by checkpoint number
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

    # Load config and build PPO trainer (which loads envs + model)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg.merge_from_file(config_path)
    cfg.defrost()
    cfg.PPO.CHECKPOINT_PATH = model_path
    cfg.PPO.NUM_ENVS = args.num_envs
    cfg.DETERMINISTIC = True
    cfg.VECENV.TYPE = "DummyVecEnv"
    # Disable wandb for analysis
    cfg.LOGGING.USE_WANDB = False
    # Do not freeze before set_cfg_options -- it modifies MAX_LIMBS, MAX_ITERS, etc.
    set_cfg_options()
    cfg.freeze()

    device = torch.device(cfg.DEVICE if torch.cuda.is_available() else "cpu")

    ppo_trainer = PPO(print_model=False)
    policy = ppo_trainer.agent
    policy.ac.eval()

    # Determine which model to hook (mu_net is the actor network)
    mu_net = policy.ac.mu_net

    # Register pre-FiLM hook on the encoder
    if hasattr(mu_net, 'transformer_encoder'):
        print("Hooking transformer_encoder for pre-FiLM capture")
        h_enc = mu_net.transformer_encoder.register_forward_hook(_make_encoder_hook())
    elif hasattr(mu_net, 'gnn_encoder'):
        print("Hooking gnn_encoder for pre-FiLM capture")
        h_enc = mu_net.gnn_encoder.register_forward_hook(_make_encoder_hook())
    else:
        print("WARNING: No encoder found on mu_net. Pre-FiLM capture disabled.")
        h_enc = None

    # Register post-FiLM hook
    h_film = _make_post_film_capture(mu_net)
    has_film = h_film is not None
    if has_film:
        print("FiLM layer detected -- will capture post-FiLM embeddings")
    else:
        print("No FiLM layer -- post-FiLM will duplicate pre-FiLM")

    # Collect embeddings
    pre_film, post_film, robot_labels, task_labels = collect_embeddings(
        policy, ppo_trainer.envs, cfg.ROBOSUITE, args.num_episodes, device
    )

    # Remove hooks
    if h_enc is not None:
        h_enc.remove()
    if h_film is not None:
        h_film.remove()

    print(f"Collected {pre_film.shape[0]} embedding vectors (d={pre_film.shape[1]})")
    print(f"Unique robots: {sorted(set(robot_labels))}")
    print(f"Unique tasks:  {sorted(set(task_labels))}")

    # Plot
    save_path = os.path.join(policy_path, "analysis", "embeddings_tsne.png")
    plot_tsne_grid(pre_film, post_film, robot_labels, task_labels, save_path)

    # Cleanup
    try:
        ppo_trainer.envs.close()
    except Exception:
        pass

    print("Done.")


if __name__ == "__main__":
    main()
