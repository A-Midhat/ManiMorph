"""FiLM parameter analysis for ManiMorph.

Extracts the FiLM gamma/beta vectors produced by HN_task for each
(robot, task) combination, computes cosine similarity between them,
and visualizes the results as a heatmap with optional dendrogram.

The FiLM generator (hnet_t) takes as input:
    [morphology_context (from HN encoder), task_embedding]
and produces gamma and beta vectors of dimension d_model.

Because the morphology context depends on the robot's observation, we
run a short rollout for each (robot, task) pair and average the FiLM
parameters across steps.

Usage:
    python tools/analyze_film.py \
        --policy_path output/MR-MT_ManiMorph_OSC_1409 \
        --checkpoint Robosuite-v0.pt
"""

import argparse
import os
import sys
import json

import numpy as np
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

try:
    from scipy.cluster.hierarchy import dendrogram, linkage
    from scipy.spatial.distance import squareform
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
from metamorph.config import cfg
from metamorph.algos.ppo.ppo import PPO
from metamorph.algos.ppo.envs import make_vec_envs, set_ob_rms, get_ob_rms
from metamorph.algos.ppo.model import Agent
from tools.train_ppo import set_cfg_options


# ---------------------------------------------------------------------------
# FiLM parameter extraction via hooks
# ---------------------------------------------------------------------------

class FiLMExtractor:
    """Registers a forward hook on the FiLM generator (hnet_t) to capture
    the gamma/beta parameters produced during a forward pass."""

    def __init__(self, model):
        self.gammas = []
        self.betas = []
        self._hook = None

        # The FiLM generator is on the mu_net (policy network).
        # It's the same architecture on v_net but we care about the policy.
        if hasattr(model.mu_net, 'hnet_t'):
            self._hook = model.mu_net.hnet_t.register_forward_hook(self._hook_fn)
            print("[FiLM] Hook registered on mu_net.hnet_t")
        else:
            print("[FiLM] Warning: mu_net does not have hnet_t. "
                  "USE_HN_TASK may be False in this checkpoint.")

    def _hook_fn(self, module, input, output):
        """Capture the FiLM output: (batch, 2 * d_model) -> split into gamma, beta."""
        film_params = output.detach()  # (batch, 2 * d_model)
        gamma, beta = torch.chunk(film_params, 2, dim=-1)
        self.gammas.append(gamma.cpu())
        self.betas.append(beta.cpu())

    def reset(self):
        self.gammas = []
        self.betas = []

    def remove(self):
        if self._hook is not None:
            self._hook.remove()


def collect_film_params(policy, envs, task_id_map, num_steps, device,
                        use_hn_task, film_extractor):
    """Run episodes and collect FiLM gamma/beta per (morphology_idx, task) pair.

    Returns:
        film_by_pair: dict[pair_name] -> {'gamma': np.array(d_model,), 'beta': np.array(d_model,)}
            averaged across steps for each training pair.
    """
    unique_tasks = sorted(list(set(cfg.ROBOSUITE.ENV_NAMES)))
    all_tasks = cfg.ROBOSUITE.ENV_NAMES
    all_morphs = cfg.ROBOSUITE.TRAINING_MORPHOLOGIES
    num_envs = cfg.PPO.NUM_ENVS

    # Accumulate per training-pair index
    pair_gammas = {i: [] for i in range(len(all_tasks))}
    pair_betas = {i: [] for i in range(len(all_tasks))}

    obs = envs.reset()

    print(f"[FiLM] Collecting FiLM params over {num_steps} steps "
          f"({num_envs} envs, {len(unique_tasks)} tasks)...")

    for step in range(num_steps):
        if use_hn_task:
            unimal_ids_raw = envs.get_unimal_idx()
        else:
            unimal_ids_raw = [0] * num_envs
        unimal_ids = torch.tensor(unimal_ids_raw, dtype=torch.long, device=device)
        task_ids = task_id_map[unimal_ids]

        film_extractor.reset()

        with torch.no_grad():
            val, pi, _, _, _, _ = policy.ac(
                obs, return_attention=False, unimal_ids=task_ids, compute_val=False
            )

        # The hook captured gamma/beta for this step
        if film_extractor.gammas:
            # Should be exactly one entry since we did one forward pass
            gamma_batch = film_extractor.gammas[-1]  # (batch, d_model)
            beta_batch = film_extractor.betas[-1]    # (batch, d_model)

            for env_i in range(num_envs):
                pair_idx = unimal_ids_raw[env_i]
                pair_gammas[pair_idx].append(gamma_batch[env_i].numpy())
                pair_betas[pair_idx].append(beta_batch[env_i].numpy())

        # Step env
        act = pi.sample() if not cfg.DETERMINISTIC else pi.loc
        obs, _, _, _ = envs.step(act)

    # Average per pair
    film_by_pair = {}
    for pair_idx in range(len(all_tasks)):
        morph = all_morphs[pair_idx]
        task = all_tasks[pair_idx]
        pair_name = f"{morph}_{task}"

        if len(pair_gammas[pair_idx]) == 0:
            print(f"  [FiLM] No data for {pair_name}, skipping.")
            continue

        avg_gamma = np.mean(pair_gammas[pair_idx], axis=0)
        avg_beta = np.mean(pair_betas[pair_idx], axis=0)
        film_by_pair[pair_name] = {
            "gamma": avg_gamma,
            "beta": avg_beta,
            "morph": morph,
            "task": task,
            "num_steps": len(pair_gammas[pair_idx]),
        }
        print(f"  {pair_name}: {len(pair_gammas[pair_idx])} steps, "
              f"gamma norm={np.linalg.norm(avg_gamma):.3f}, "
              f"beta norm={np.linalg.norm(avg_beta):.3f}")

    return film_by_pair


# ---------------------------------------------------------------------------
# Cosine similarity
# ---------------------------------------------------------------------------

def compute_cosine_similarity(film_by_pair, mode="gamma"):
    """Compute pairwise cosine similarity matrix for gamma or beta vectors.

    Args:
        film_by_pair: output of collect_film_params
        mode: "gamma", "beta", or "concat" (gamma||beta)

    Returns:
        sim_matrix: (N, N) numpy array
        pair_names: list of N pair names
    """
    pair_names = sorted(film_by_pair.keys())
    N = len(pair_names)

    vectors = []
    for name in pair_names:
        g = film_by_pair[name]["gamma"]
        b = film_by_pair[name]["beta"]
        if mode == "gamma":
            vectors.append(g)
        elif mode == "beta":
            vectors.append(b)
        elif mode == "concat":
            vectors.append(np.concatenate([g, b]))
        else:
            raise ValueError(f"Unknown mode: {mode}")

    vectors = np.stack(vectors)  # (N, dim)

    # Normalise
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-8, None)
    vectors_normed = vectors / norms

    sim_matrix = vectors_normed @ vectors_normed.T  # (N, N)
    return sim_matrix, pair_names


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_similarity_heatmap(sim_matrix, pair_names, title, save_path):
    """Plot cosine similarity heatmap with optional dendrogram."""
    N = len(pair_names)

    if HAS_SCIPY and N > 2:
        # Dendrogram + heatmap
        fig = plt.figure(figsize=(max(10, N * 0.7), max(8, N * 0.6)))

        # Compute linkage from distance = 1 - similarity
        dist_matrix = np.clip(1.0 - sim_matrix, 0, 2)
        np.fill_diagonal(dist_matrix, 0)
        # Make symmetric
        dist_matrix = (dist_matrix + dist_matrix.T) / 2.0
        condensed = squareform(dist_matrix, checks=False)
        Z = linkage(condensed, method="average")

        # Create grid: dendrogram on top, heatmap below
        gs = fig.add_gridspec(2, 1, height_ratios=[1, 4], hspace=0.05)
        ax_dendro = fig.add_subplot(gs[0])
        ax_heat = fig.add_subplot(gs[1])

        # Dendrogram
        dendro = dendrogram(Z, labels=pair_names, ax=ax_dendro, leaf_rotation=0,
                            leaf_font_size=7, no_labels=True)
        ax_dendro.set_title(title, fontsize=12)
        ax_dendro.set_ylabel("Distance")

        # Reorder matrix by dendrogram
        order = dendro["leaves"]
        sim_reordered = sim_matrix[np.ix_(order, order)]
        labels_reordered = [pair_names[i] for i in order]

        if HAS_SEABORN:
            sns.heatmap(
                sim_reordered, ax=ax_heat, cmap="RdYlBu_r",
                xticklabels=labels_reordered, yticklabels=labels_reordered,
                vmin=-1, vmax=1, square=True, annot=(N <= 20),
                fmt=".2f" if N <= 20 else "",
                cbar_kws={"shrink": 0.7, "label": "Cosine Similarity"},
            )
        else:
            im = ax_heat.imshow(sim_reordered, cmap="RdYlBu_r", vmin=-1, vmax=1,
                                aspect="equal")
            ax_heat.set_xticks(range(N))
            ax_heat.set_xticklabels(labels_reordered, rotation=60, ha="right", fontsize=7)
            ax_heat.set_yticks(range(N))
            ax_heat.set_yticklabels(labels_reordered, fontsize=7)
            plt.colorbar(im, ax=ax_heat, shrink=0.7, label="Cosine Similarity")

            # Add text annotations for small matrices
            if N <= 20:
                for i in range(N):
                    for j in range(N):
                        ax_heat.text(j, i, f"{sim_reordered[i, j]:.2f}",
                                     ha="center", va="center", fontsize=5,
                                     color="white" if abs(sim_reordered[i, j]) > 0.5 else "black")

        ax_heat.set_xlabel("(Robot_Task)")
        ax_heat.set_ylabel("(Robot_Task)")

    else:
        # Simple heatmap without dendrogram
        fig, ax = plt.subplots(figsize=(max(8, N * 0.6), max(7, N * 0.5)))

        if HAS_SEABORN:
            sns.heatmap(
                sim_matrix, ax=ax, cmap="RdYlBu_r",
                xticklabels=pair_names, yticklabels=pair_names,
                vmin=-1, vmax=1, square=True, annot=(N <= 20),
                fmt=".2f" if N <= 20 else "",
                cbar_kws={"shrink": 0.7, "label": "Cosine Similarity"},
            )
        else:
            im = ax.imshow(sim_matrix, cmap="RdYlBu_r", vmin=-1, vmax=1,
                           aspect="equal")
            ax.set_xticks(range(N))
            ax.set_xticklabels(pair_names, rotation=60, ha="right", fontsize=7)
            ax.set_yticks(range(N))
            ax.set_yticklabels(pair_names, fontsize=7)
            plt.colorbar(im, ax=ax, shrink=0.7, label="Cosine Similarity")
        ax.set_title(title, fontsize=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[FiLM] Saved: {save_path}")


def plot_task_vs_morphology_clustering(film_by_pair, save_path):
    """Plot: do FiLM parameters cluster by task or by morphology?

    Uses PCA to project gamma||beta into 2D and colours by task + shape by morphology.
    """
    try:
        from sklearn.decomposition import PCA
    except ImportError:
        print("[FiLM] sklearn not available -- skipping PCA clustering plot.")
        return

    pair_names = sorted(film_by_pair.keys())
    if len(pair_names) < 3:
        print("[FiLM] Fewer than 3 pairs -- skipping PCA plot.")
        return

    vectors = []
    tasks = []
    morphs = []
    for name in pair_names:
        g = film_by_pair[name]["gamma"]
        b = film_by_pair[name]["beta"]
        vectors.append(np.concatenate([g, b]))
        tasks.append(film_by_pair[name]["task"])
        morphs.append(film_by_pair[name]["morph"])

    vectors = np.stack(vectors)
    pca = PCA(n_components=2)
    coords = pca.fit_transform(vectors)

    unique_tasks = sorted(set(tasks))
    unique_morphs = sorted(set(morphs))

    task_colors = {}
    cmap = plt.cm.get_cmap("tab10", len(unique_tasks))
    for i, t in enumerate(unique_tasks):
        task_colors[t] = cmap(i)

    morph_markers = {}
    markers = ["o", "s", "^", "D", "v", "P", "*", "X"]
    for i, m in enumerate(unique_morphs):
        morph_markers[m] = markers[i % len(markers)]

    fig, ax = plt.subplots(figsize=(8, 6))
    for i, name in enumerate(pair_names):
        ax.scatter(
            coords[i, 0], coords[i, 1],
            c=[task_colors[tasks[i]]], marker=morph_markers[morphs[i]],
            s=120, edgecolors="black", linewidths=0.5, zorder=3,
        )
        ax.annotate(
            name, (coords[i, 0], coords[i, 1]),
            fontsize=6, ha="center", va="bottom",
            xytext=(0, 5), textcoords="offset points",
        )

    # Legends
    task_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=task_colors[t],
                    markersize=8, label=t)
        for t in unique_tasks
    ]
    morph_handles = [
        plt.Line2D([0], [0], marker=morph_markers[m], color="w",
                    markerfacecolor="gray", markersize=8, label=m)
        for m in unique_morphs
    ]
    legend1 = ax.legend(handles=task_handles, title="Task", loc="upper left",
                        fontsize=7, title_fontsize=8)
    ax.add_artist(legend1)
    ax.legend(handles=morph_handles, title="Morphology", loc="upper right",
              fontsize=7, title_fontsize=8)

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_title("FiLM Parameter Clustering (PCA of gamma||beta)")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[FiLM] Saved PCA clustering: {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Analyze FiLM (HN_task) parameters from a trained ManiMorph checkpoint."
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
        "--num_steps", default=200, type=int,
        help="Number of environment steps to collect FiLM data over."
    )
    parser.add_argument(
        "--num_envs", default=4, type=int,
        help="Number of parallel environments."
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
    use_hn_task = cfg.MODEL.TRANSFORMER.USE_HN_TASK

    if not use_hn_task:
        print("[FiLM] USE_HN_TASK is False for this checkpoint. "
              "No FiLM parameters to analyze.")
        sys.exit(0)

    # ------------------------------------------------------------------
    # Build trainer (loads checkpoint + creates envs)
    # ------------------------------------------------------------------
    print("[FiLM] Loading checkpoint and creating environments...")
    ppo_trainer = PPO(print_model=False)
    policy = ppo_trainer.agent
    policy.ac.eval()
    envs = ppo_trainer.envs

    # Task ID mapping
    unique_tasks = sorted(list(set(cfg.ROBOSUITE.ENV_NAMES)))
    all_tasks = cfg.ROBOSUITE.ENV_NAMES
    task_id_map = torch.tensor(
        [unique_tasks.index(t) for t in all_tasks], device=device
    )

    # ------------------------------------------------------------------
    # Register FiLM hook
    # ------------------------------------------------------------------
    film_extractor = FiLMExtractor(policy.ac)

    # ------------------------------------------------------------------
    # Collect FiLM parameters
    # ------------------------------------------------------------------
    film_by_pair = collect_film_params(
        policy, envs, task_id_map, args.num_steps, device,
        use_hn_task, film_extractor,
    )

    film_extractor.remove()

    if len(film_by_pair) == 0:
        print("[FiLM] No FiLM data was collected. Check that USE_HN_TASK=True "
              "and that the model has hnet_t.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Save raw data
    # ------------------------------------------------------------------
    analysis_dir = os.path.join(policy_path, "analysis")
    os.makedirs(analysis_dir, exist_ok=True)

    raw_data = {}
    for name, data in film_by_pair.items():
        raw_data[name] = {
            "gamma": data["gamma"].tolist(),
            "beta": data["beta"].tolist(),
            "morph": data["morph"],
            "task": data["task"],
            "num_steps": data["num_steps"],
        }
    raw_path = os.path.join(analysis_dir, "film_params_raw.json")
    with open(raw_path, "w") as f:
        json.dump(raw_data, f)
    print(f"[FiLM] Saved raw data: {raw_path}")

    # ------------------------------------------------------------------
    # Compute similarity matrices
    # ------------------------------------------------------------------
    for mode in ["gamma", "beta", "concat"]:
        sim_matrix, pair_names = compute_cosine_similarity(film_by_pair, mode=mode)

        title = f"FiLM {mode} Cosine Similarity"
        save_name = f"film_similarity_{mode}.png"
        plot_similarity_heatmap(
            sim_matrix, pair_names, title,
            os.path.join(analysis_dir, save_name),
        )

    # Also save the canonical "film_similarity.png" using concat mode
    sim_matrix, pair_names = compute_cosine_similarity(film_by_pair, mode="concat")
    plot_similarity_heatmap(
        sim_matrix, pair_names,
        "FiLM Parameter Cosine Similarity (gamma||beta)",
        os.path.join(analysis_dir, "film_similarity.png"),
    )

    # ------------------------------------------------------------------
    # PCA clustering plot
    # ------------------------------------------------------------------
    plot_task_vs_morphology_clustering(
        film_by_pair,
        os.path.join(analysis_dir, "film_pca_clustering.png"),
    )

    # ------------------------------------------------------------------
    # Summary statistics
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("FiLM Analysis Summary")
    print("=" * 60)

    # Check if FiLM clusters by task
    unique_tasks_list = sorted(set(d["task"] for d in film_by_pair.values()))
    unique_morphs_list = sorted(set(d["morph"] for d in film_by_pair.values()))

    if len(unique_tasks_list) > 1:
        # Compute within-task vs between-task similarity
        within_task_sims = []
        between_task_sims = []
        pair_names_sorted = sorted(film_by_pair.keys())

        for i, name_i in enumerate(pair_names_sorted):
            for j, name_j in enumerate(pair_names_sorted):
                if i >= j:
                    continue
                gi = np.concatenate([film_by_pair[name_i]["gamma"], film_by_pair[name_i]["beta"]])
                gj = np.concatenate([film_by_pair[name_j]["gamma"], film_by_pair[name_j]["beta"]])
                cos_sim = float(np.dot(gi, gj) / (np.linalg.norm(gi) * np.linalg.norm(gj) + 1e-8))

                if film_by_pair[name_i]["task"] == film_by_pair[name_j]["task"]:
                    within_task_sims.append(cos_sim)
                else:
                    between_task_sims.append(cos_sim)

        if within_task_sims:
            print(f"  Within-task similarity:  {np.mean(within_task_sims):.3f} "
                  f"+/- {np.std(within_task_sims):.3f}")
        if between_task_sims:
            print(f"  Between-task similarity: {np.mean(between_task_sims):.3f} "
                  f"+/- {np.std(between_task_sims):.3f}")
        if within_task_sims and between_task_sims:
            gap = np.mean(within_task_sims) - np.mean(between_task_sims)
            print(f"  Gap (within - between):  {gap:.3f}")
            if gap > 0.1:
                print("  --> FiLM parameters cluster primarily by TASK.")
            elif gap < -0.1:
                print("  --> FiLM parameters cluster primarily by MORPHOLOGY.")
            else:
                print("  --> FiLM parameters show mixed clustering.")

    # Within-morphology vs between-morphology
    if len(unique_morphs_list) > 1:
        within_morph_sims = []
        between_morph_sims = []
        for i, name_i in enumerate(pair_names_sorted):
            for j, name_j in enumerate(pair_names_sorted):
                if i >= j:
                    continue
                gi = np.concatenate([film_by_pair[name_i]["gamma"], film_by_pair[name_i]["beta"]])
                gj = np.concatenate([film_by_pair[name_j]["gamma"], film_by_pair[name_j]["beta"]])
                cos_sim = float(np.dot(gi, gj) / (np.linalg.norm(gi) * np.linalg.norm(gj) + 1e-8))

                if film_by_pair[name_i]["morph"] == film_by_pair[name_j]["morph"]:
                    within_morph_sims.append(cos_sim)
                else:
                    between_morph_sims.append(cos_sim)

        if within_morph_sims:
            print(f"  Within-morph similarity:  {np.mean(within_morph_sims):.3f} "
                  f"+/- {np.std(within_morph_sims):.3f}")
        if between_morph_sims:
            print(f"  Between-morph similarity: {np.mean(between_morph_sims):.3f} "
                  f"+/- {np.std(between_morph_sims):.3f}")

    print("=" * 60)

    # Cleanup
    envs.close()
    print("[FiLM] Done.")


if __name__ == "__main__":
    main()
