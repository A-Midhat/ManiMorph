"""Linear probing analysis: quantify what information is encoded at different
network stages (pre-encoder, per-layer, post-encoder/pre-FiLM, post-FiLM).

For each embedding stage, trains sklearn LogisticRegression classifiers to
predict (1) task identity and (2) morphology identity.  Reports accuracy on a
held-out test split and produces a line plot of probing accuracy vs. layer
depth with separate lines for task and morphology.

Usage:
    python tools/analyze_probing.py \
        --policy_path output/MR-MT_ManiMorph_OSC_1409 \
        --num_episodes 20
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

from metamorph.config import cfg
from metamorph.algos.ppo.envs import make_vec_envs, set_ob_rms
from metamorph.algos.ppo.model import Agent

from tools.train_ppo import set_cfg_options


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


def _get_num_layers(encoder):
    return len(encoder.layers)


def _resolve_model_path(policy_path):
    """Return (model_file, config_file) from a policy output directory."""
    config_path = os.path.join(policy_path, "config.yaml")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")

    # Prefer latest checkpoint
    model_path = os.path.join(policy_path, "Robosuite-v0.pt")
    if not os.path.exists(model_path):
        # Fallback: look for any checkpoint_*.pt, pick highest iteration
        ckpts = sorted(
            [f for f in os.listdir(policy_path) if f.startswith("checkpoint_") and f.endswith(".pt")],
            key=lambda x: int(x.split("_")[1].split(".")[0]),
        )
        if ckpts:
            model_path = os.path.join(policy_path, ckpts[-1])
        else:
            raise FileNotFoundError(f"No .pt checkpoint found in {policy_path}")
    return model_path, config_path


# ---------------------------------------------------------------------------
# Embedding collection
# ---------------------------------------------------------------------------

def collect_embeddings(policy_path, num_episodes, num_envs=4, device_str="cuda:0"):
    """Run episodes and collect per-layer embeddings plus metadata.

    Returns:
        layer_embs  : dict  layer_idx -> np.ndarray (N, d_model)
                      where layer_idx -1 = pre-encoder input embedding,
                            0 .. L-1 = after each encoder layer
        post_film   : np.ndarray (N, d_model) or None
        labels      : dict with keys 'task' and 'morph', each np.ndarray (N,)
    """
    model_path, config_path = _resolve_model_path(policy_path)

    # --- Load config ---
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
        actor_critic, ob_rms = loaded[0], loaded[1]
    else:
        actor_critic = loaded
        ob_rms = None

    actor_critic.to(device)
    actor_critic.eval()
    agent = Agent(actor_critic)

    # --- Create envs ---
    envs = make_vec_envs(training=False, norm_rew=False)
    set_ob_rms(envs, ob_rms)

    # --- Identify encoder ---
    mu_net = actor_critic.mu_net
    encoder, is_gnn = _get_encoder(mu_net)
    num_layers = _get_num_layers(encoder)
    d_model = cfg.MODEL.LIMB_EMBED_SIZE

    # --- Build label maps ---
    # The training morphologies and tasks are stored in cfg
    training_morphs = list(cfg.ROBOSUITE.TRAINING_MORPHOLOGIES)
    training_tasks = list(cfg.ROBOSUITE.ENV_NAMES)

    unique_tasks = sorted(list(set(training_tasks)))
    unique_morphs = sorted(list(set(training_morphs)))
    task_to_idx = {t: i for i, t in enumerate(unique_tasks)}
    morph_to_idx = {m: i for i, m in enumerate(unique_morphs)}

    # Build a mapping from training pair index -> (task_idx, morph_idx)
    pair_task_idx = [task_to_idx[t] for t in training_tasks]
    pair_morph_idx = [morph_to_idx[m] for m in training_morphs]

    # Task ID map (same logic as PPO training)
    task_id_map = torch.tensor(
        [unique_tasks.index(t) for t in training_tasks], device=device
    )

    # --- Register forward hooks ---
    # We capture embeddings at:
    #   -1: pre-encoder (input to encoder, after limb_embed + PE)
    #    0 .. L-1: output of each encoder layer
    # We also capture post-FiLM if USE_HN_TASK is True.

    layer_captures = {}  # layer_idx -> list of tensors
    pre_encoder_capture = []
    post_film_capture = []

    def _make_layer_hook(idx):
        def hook(module, inp, out):
            # For Transformer layers, out is (seq_len, batch, d_model)
            # For GNN layers, out is (batch, seq_len, d_model)
            if isinstance(out, tuple):
                out = out[0]
            layer_captures.setdefault(idx, []).append(out.detach().cpu())
        return hook

    handles = []
    for i, layer in enumerate(encoder.layers):
        h = layer.register_forward_hook(_make_layer_hook(i))
        handles.append(h)

    # Hook for pre-encoder: capture input to the first layer
    def _pre_encoder_hook(module, inp, out):
        # inp is a tuple; first element is the source tensor
        src = inp[0] if isinstance(inp, tuple) else inp
        if isinstance(src, tuple):
            src = src[0]
        pre_encoder_capture.append(src.detach().cpu())

    h_pre = encoder.layers[0].register_forward_hook(
        lambda mod, inp, out: None  # placeholder, we use a different approach
    )
    handles.append(h_pre)

    # Actually hook the encoder itself to capture input
    def _encoder_input_hook(module, inp):
        src = inp[0] if isinstance(inp, tuple) else inp
        if isinstance(src, tuple):
            src = src[0]
        pre_encoder_capture.append(src.detach().cpu())

    h_enc_input = encoder.register_forward_pre_hook(_encoder_input_hook)
    handles.append(h_enc_input)

    # --- Run episodes ---
    task_labels = []
    morph_labels = []
    obs_masks_all = []

    obs = envs.reset()
    ep_completed = 0
    print(f"[Probing] Collecting embeddings over {num_episodes} episodes...")

    while ep_completed < num_episodes:
        # Get unimal_ids (training pair indices)
        if hasattr(envs, "get_unimal_idx"):
            unimal_ids = envs.get_unimal_idx()
        else:
            unimal_ids = [0] * num_envs

        unimal_ids_tensor = torch.tensor(unimal_ids, dtype=torch.long, device=device)
        task_ids = task_id_map[unimal_ids_tensor]

        with torch.no_grad():
            _, act, _, _, _ = agent.act(obs, unimal_ids=task_ids, compute_val=False)

        # Record labels for each env in the batch
        for env_i in range(num_envs):
            pair_idx = unimal_ids[env_i]
            task_labels.append(pair_task_idx[pair_idx])
            morph_labels.append(pair_morph_idx[pair_idx])

        # Record obs_mask for later node-averaging
        obs_masks_all.append(obs["obs_padding_mask"].cpu().numpy().copy())

        obs, reward, done, infos = envs.step(act)

        for i_env in range(num_envs):
            if done[i_env]:
                ep_completed += 1
                if ep_completed >= num_episodes:
                    break

        if ep_completed % max(1, num_episodes // 5) == 0:
            print(f"  Episodes completed: {ep_completed}/{num_episodes}")

    # --- Remove hooks ---
    for h in handles:
        h.remove()

    envs.close()

    # --- Process captured embeddings ---
    # pre_encoder_capture: list of tensors, each (seq_len, batch, d_model) for transformer
    #                      or (batch, seq_len, d_model) for GNN
    num_steps = len(pre_encoder_capture)
    obs_masks_np = np.concatenate(obs_masks_all[:num_steps], axis=0)  # (total_steps, seq_len)

    def _process_captures(captures, is_gnn_fmt):
        """Stack captured tensors and average valid nodes per sample."""
        stacked = torch.cat(captures, dim=1 if not is_gnn_fmt else 0)
        # Normalize to (total_samples, seq_len, d_model)
        if not is_gnn_fmt:
            stacked = stacked.permute(1, 0, 2)  # (seq, batch*steps, d) -> (batch*steps, seq, d)
        arr = stacked.numpy()  # (N, seq_len, d_model)
        # Average over valid (non-masked) nodes
        valid_mask = ~obs_masks_np[:arr.shape[0]].astype(bool)  # (N, seq_len)
        valid_mask_exp = valid_mask[:, :, None].astype(np.float32)  # (N, seq_len, 1)
        num_valid = valid_mask_exp.sum(axis=1).clip(min=1)  # (N, 1)
        avg_emb = (arr * valid_mask_exp).sum(axis=1) / num_valid  # (N, d_model)
        return avg_emb

    result_layers = {}

    # Pre-encoder
    result_layers[-1] = _process_captures(pre_encoder_capture, is_gnn)

    # Per-layer
    for layer_idx in range(num_layers):
        if layer_idx in layer_captures:
            result_layers[layer_idx] = _process_captures(layer_captures[layer_idx], is_gnn)

    # Labels
    # We have one label per step per env = num_steps * num_envs total
    task_labels_arr = np.array(task_labels[:result_layers[-1].shape[0]])
    morph_labels_arr = np.array(morph_labels[:result_layers[-1].shape[0]])

    labels = {"task": task_labels_arr, "morph": morph_labels_arr}

    return result_layers, labels, unique_tasks, unique_morphs


# ---------------------------------------------------------------------------
# Probing classifiers
# ---------------------------------------------------------------------------

def train_probe(X, y, test_ratio=0.2, seed=42):
    """Train LogisticRegression, return (train_acc, test_acc)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    if len(np.unique(y)) < 2:
        return 1.0, 1.0  # Degenerate case

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_ratio, random_state=seed, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=2000, solver="lbfgs", multi_class="multinomial", random_state=seed)
    clf.fit(X_train, y_train)

    train_acc = clf.score(X_train, y_train)
    test_acc = clf.score(X_test, y_test)
    return train_acc, test_acc


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_probing_results(results, save_path, unique_tasks, unique_morphs):
    """Line plot: probing accuracy vs layer depth."""
    layer_indices = sorted(results.keys())
    x_labels = []
    task_accs = []
    morph_accs = []

    for idx in layer_indices:
        r = results[idx]
        if idx == -1:
            x_labels.append("Pre-Enc")
        else:
            x_labels.append(f"Layer {idx}")
        task_accs.append(r["task_test_acc"])
        morph_accs.append(r["morph_test_acc"])

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(x_labels))

    ax.plot(x, task_accs, "o-", color="#2196F3", linewidth=2, markersize=8, label="Task identity")
    ax.plot(x, morph_accs, "s-", color="#FF5722", linewidth=2, markersize=8, label="Morphology identity")

    # Add chance-level lines
    num_tasks = len(unique_tasks)
    num_morphs = len(unique_morphs)
    ax.axhline(y=1.0 / num_tasks, color="#2196F3", linestyle=":", alpha=0.4, label=f"Task chance ({1.0/num_tasks:.2f})")
    ax.axhline(y=1.0 / num_morphs, color="#FF5722", linestyle=":", alpha=0.4, label=f"Morph chance ({1.0/num_morphs:.2f})")

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, rotation=30, ha="right")
    ax.set_xlabel("Network Stage", fontsize=12)
    ax.set_ylabel("Probing Accuracy (test)", fontsize=12)
    ax.set_title("Linear Probing: Task & Morphology Decodability by Layer", fontsize=14)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Probing] Saved plot to {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Linear probing analysis on encoder layer embeddings"
    )
    parser.add_argument(
        "--policy_path", required=True, type=str,
        help="Path to training output directory (contains config.yaml and .pt files)"
    )
    parser.add_argument(
        "--num_episodes", default=20, type=int,
        help="Number of episodes to collect embeddings from"
    )
    parser.add_argument(
        "--num_envs", default=4, type=int,
        help="Number of parallel environments for data collection"
    )
    parser.add_argument(
        "--device", default="cuda:0", type=str,
        help="Device to run model on"
    )
    parser.add_argument(
        "--checkpoint", default=None, type=str,
        help="Specific checkpoint filename (default: Robosuite-v0.pt or latest)"
    )
    args = parser.parse_args()

    # If a specific checkpoint is provided, place it before resolving
    if args.checkpoint:
        ckpt_path = os.path.join(args.policy_path, args.checkpoint)
        if not os.path.exists(ckpt_path):
            print(f"Error: checkpoint {ckpt_path} not found.")
            sys.exit(1)

    # --- Collect embeddings ---
    layer_embs, labels, unique_tasks, unique_morphs = collect_embeddings(
        args.policy_path, args.num_episodes, args.num_envs, args.device
    )

    print(f"\n[Probing] Collected embeddings from {len(layer_embs)} stages")
    print(f"  Total samples: {labels['task'].shape[0]}")
    print(f"  Unique tasks ({len(unique_tasks)}): {unique_tasks}")
    print(f"  Unique morphs ({len(unique_morphs)}): {unique_morphs}")

    # --- Train probes ---
    results = {}
    for layer_idx in sorted(layer_embs.keys()):
        X = layer_embs[layer_idx]
        stage_name = "Pre-Encoder" if layer_idx == -1 else f"Layer {layer_idx}"

        task_train, task_test = train_probe(X, labels["task"])
        morph_train, morph_test = train_probe(X, labels["morph"])

        results[layer_idx] = {
            "stage": stage_name,
            "task_train_acc": round(float(task_train), 4),
            "task_test_acc": round(float(task_test), 4),
            "morph_train_acc": round(float(morph_train), 4),
            "morph_test_acc": round(float(morph_test), 4),
        }

        print(
            f"  {stage_name:15s}  |  Task: train={task_train:.3f} test={task_test:.3f}  "
            f"|  Morph: train={morph_train:.3f} test={morph_test:.3f}"
        )

    # --- Save results ---
    analysis_dir = os.path.join(args.policy_path, "analysis")
    os.makedirs(analysis_dir, exist_ok=True)

    # JSON results
    json_path = os.path.join(analysis_dir, "probing_results.json")
    json_out = {
        "unique_tasks": unique_tasks,
        "unique_morphs": unique_morphs,
        "num_samples": int(labels["task"].shape[0]),
        "num_episodes": args.num_episodes,
        "layers": {str(k): v for k, v in results.items()},
    }
    with open(json_path, "w") as f:
        json.dump(json_out, f, indent=2)
    print(f"[Probing] Saved results to {json_path}")

    # Plot
    plot_path = os.path.join(analysis_dir, "linear_probing.png")
    plot_probing_results(results, plot_path, unique_tasks, unique_morphs)


if __name__ == "__main__":
    main()
