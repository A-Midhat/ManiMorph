"""Forward-kinematics fitting probe: does the Rodrigues operator earn its keep?

Reproduces the expressivity experiment of "Rodrigues Network for Learning Robot
Actions" (arXiv:2506.02618, Fig. 3) on *this* repo's robots and *this* repo's
node-centric observation, before any of it costs PPO wall-clock.

The task: from the node-centric observation a policy already sees
(`proprioceptive` + `context` + `edges` + padding masks), predict every node's
link pose in the robot base frame -- position (3) and rotation matrix (9). That
is exactly forward kinematics, so a backbone that carries a kinematic inductive
bias should fit it far better than one that does not.

Backbones compared, all behind the same input embedding and the same linear
output head so only the encoder differs:

    rodrigues:shared / :slot / :hn   metamorph.algos.ppo.rodrigues
    transformer                      metamorph.algos.ppo.transformer
    gnn                              metamorph.algos.ppo.gnn

Two questions it answers:

  1. same-robot fitting  -- train and test on all robots (the paper's question)
  2. morphology transfer -- hold one robot out entirely (the question the paper
     never asks, and where kernel_source should separate: `slot` memorizes a
     per-node-slot operator, `hn` has to read the operator off morphology
     context)

Note on the state distribution: the paper samples joint angles uniformly inside
the joint limits. This probe instead collects states from random-action rollouts
of the real robosuite env, so the fit is measured on the distribution a policy
actually visits. That is the more relevant question here and it avoids reaching
into `sim.data.qpos` behind the wrappers' back.

Usage:

    python tools/fk_probe.py --cfg configs/cluster/manimorph.yaml
    python tools/fk_probe.py --cfg configs/cluster/manimorph.yaml --holdout Jaco
    python tools/fk_probe.py --cfg configs/cluster/manimorph.yaml \
        --samples 4000 --steps 3000 --backbones rodrigues:hn,transformer
"""

import argparse
import os
import sys
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn

from metamorph.config import cfg
from metamorph.algos.ppo.envs import _build_inner_robosuite_stack
from metamorph.algos.ppo.gnn import (
    GNNEncoder,
    GNNEncoderLayerResidual,
    build_adjacency_matrix,
)
from metamorph.algos.ppo.rodrigues import RodriNetEncoder, build_parent_index
from metamorph.algos.ppo.transformer import (
    TransformerEncoder,
    TransformerEncoderLayerResidual,
)
from metamorph.envs.wrappers.robosuite_wrappers import (
    RobosuiteNodeCentricObservation,
)

POSE_DIM = 12  # 3 position + 9 rotation matrix


# --------------------------------------------------------------------------- #
# Data collection
# --------------------------------------------------------------------------- #
def _find_node_wrapper(env):
    """Walk the wrapper chain down to RobosuiteNodeCentricObservation."""
    cur = env
    while cur is not None:
        if isinstance(cur, RobosuiteNodeCentricObservation):
            return cur
        cur = getattr(cur, "env", None)
    raise RuntimeError(
        "RobosuiteNodeCentricObservation not found in the wrapper stack; "
        "MODEL.TYPE must be 'transformer' or 'gnn' for this probe."
    )


def _link_poses(node_wrapper):
    """Ground-truth link poses per node slot, in the robot base frame.

    Returns:
        poses: (MAX_LIMBS, 12) float32
        valid: (MAX_LIMBS,) bool -- nodes whose pose is defined
    """
    sim = node_wrapper.sim
    node_to_body = node_wrapper.local_node_to_body_id_per_robot[0]

    L = cfg.MODEL.MAX_LIMBS
    poses = np.zeros((L, POSE_DIM), dtype=np.float32)
    valid = np.zeros((L,), dtype=bool)

    base_body = node_to_body[0]
    base_pos = np.array(sim.data.body_xpos[base_body], dtype=np.float64)
    base_rot = np.array(sim.data.body_xmat[base_body], dtype=np.float64).reshape(3, 3)
    base_rot_t = base_rot.T

    for node_idx, body_id in node_to_body.items():
        if node_idx >= L:
            continue
        pos = np.array(sim.data.body_xpos[body_id], dtype=np.float64)
        rot = np.array(sim.data.body_xmat[body_id], dtype=np.float64).reshape(3, 3)
        # Express relative to the base so the target is pure forward kinematics
        # and is comparable across robots with different table placements.
        rel_pos = base_rot_t @ (pos - base_pos)
        rel_rot = base_rot_t @ rot
        poses[node_idx, :3] = rel_pos
        poses[node_idx, 3:] = rel_rot.reshape(-1)
        valid[node_idx] = True

    return poses, valid


def collect_robot(robot, task, controller, num_samples, max_steps, seed):
    """Random-action rollouts, recording node obs and ground-truth link poses."""
    morph_cfg = {
        "env_name": task,
        "robot_names": [robot],
        "controller_names": [controller],
        "gripper_types": cfg.ROBOSUITE.GRIPPER_TYPES[0]
        if len(cfg.ROBOSUITE.GRIPPER_TYPES) else None,
        "robosuite_args": dict(cfg.ROBOSUITE.ENV_ARGS),
    }
    env = _build_inner_robosuite_stack(morph_cfg)
    env.seed(seed)
    node_wrapper = _find_node_wrapper(env)

    rng = np.random.RandomState(seed)
    keys = ["proprioceptive", "context", "edges", "obs_padding_mask"]
    buf = {k: [] for k in keys}
    buf["pose"] = []
    buf["pose_valid"] = []

    obs = env.reset()
    steps = 0
    while len(buf["pose"]) < num_samples and steps < max_steps:
        for k in keys:
            buf[k].append(np.asarray(obs[k], dtype=np.float32).copy())
        poses, valid = _link_poses(node_wrapper)
        buf["pose"].append(poses)
        buf["pose_valid"].append(valid)

        act = rng.uniform(-1.0, 1.0, size=env.action_space.shape).astype(np.float32)
        obs, _, done, _ = env.step(act)
        steps += 1
        if done:
            obs = env.reset()

    env.close()
    out = {k: np.stack(v) for k, v in buf.items()}
    print(
        f"  {robot:>8s}: {out['pose'].shape[0]} samples, "
        f"{int(out['pose_valid'][0].sum())} valid nodes"
    )
    return out


# --------------------------------------------------------------------------- #
# Probe model: shared embedding + swappable encoder + shared head
# --------------------------------------------------------------------------- #
class FKProbe(nn.Module):
    def __init__(self, backbone, limb_obs_size, context_obs_size, d_model):
        super().__init__()
        self.backbone = backbone
        self.d_model = d_model
        args = cfg.MODEL.TRANSFORMER

        self.embed = nn.Linear(limb_obs_size + context_obs_size, d_model)
        self.head = nn.Linear(d_model, POSE_DIM)

        self.kind, _, self.kernel_source = backbone.partition(":")

        if self.kind == "rodrigues":
            cfg.MODEL.TRANSFORMER.RODRIGUES_KERNEL_SOURCE = self.kernel_source
            self.encoder = RodriNetEncoder(
                limb_obs_size, d_model, args.CONTEXT_EMBED_SIZE
            )
            if self.kernel_source == "hn":
                # Mirrors context_embed_HN + context_encoder_HN in model.py.
                self.context_embed = nn.Sequential(
                    nn.Linear(context_obs_size, args.CONTEXT_EMBED_SIZE),
                    nn.ReLU(),
                    nn.Linear(args.CONTEXT_EMBED_SIZE, args.CONTEXT_EMBED_SIZE),
                    nn.ReLU(),
                )
        elif self.kind == "transformer":
            layer = TransformerEncoderLayerResidual(
                d_model, args.NHEAD, args.DIM_FEEDFORWARD, args.DROPOUT
            )
            self.encoder = TransformerEncoder(layer, args.NLAYERS, norm=None)
        elif self.kind == "gnn":
            gnn_cfg = cfg.MODEL.GNN
            layer = GNNEncoderLayerResidual(
                d_model,
                nhead=gnn_cfg.NHEAD,
                head_dim=gnn_cfg.HEAD_DIM,
                dim_feedforward=gnn_cfg.DIM_FEEDFORWARD,
                dropout=gnn_cfg.DROPOUT,
                gnn_type=gnn_cfg.TYPE,
            )
            self.encoder = GNNEncoder(layer, gnn_cfg.NUM_LAYERS, norm=None)
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

    def forward(self, proprio, context, edges, obs_mask):
        """
        Args:
            proprio: (B, L, limb_obs_size)
            context: (B, L, context_obs_size)
            edges: (B, 2*MAX_JOINTS)
            obs_mask: (B, L) bool, True = padded
        Returns:
            (B, L, POSE_DIM)
        """
        x = self.embed(torch.cat([proprio, context], dim=-1))
        x = x.permute(1, 0, 2)  # (L, B, d_model)

        if self.kind == "rodrigues":
            parent_index = build_parent_index(edges, obs_mask)
            ctx = None
            if self.kernel_source == "hn":
                ctx = self.context_embed(context).permute(1, 0, 2)
            out = self.encoder(
                x, proprio.permute(1, 0, 2), obs_mask, parent_index,
                kernel_context=ctx,
            )
        elif self.kind == "transformer":
            out = self.encoder(x, src_key_padding_mask=obs_mask)
        else:
            adj = build_adjacency_matrix(edges, obs_mask)
            out = self.encoder(x.permute(1, 0, 2), adj, obs_mask=obs_mask)
            out = out.permute(1, 0, 2)

        return self.head(out.permute(1, 0, 2))


# --------------------------------------------------------------------------- #
# Train / eval
# --------------------------------------------------------------------------- #
def masked_mse(pred, target, mask):
    """mask: (B, L) True = count this node."""
    err = (pred - target).pow(2).sum(-1)
    denom = mask.float().sum().clamp(min=1.0) * POSE_DIM
    return (err * mask.float()).sum() / denom


def run_backbone(backbone, train, test_sets, args, device):
    """Average over `args.seeds` training runs.

    Single-seed spread on this task is large enough to invert a ranking, so a
    one-run comparison is not evidence.
    """
    totals, params, secs = {}, 0, 0.0
    for offset in range(args.seeds):
        results, params, elapsed = _run_once(backbone, train, test_sets, args,
                                             device, args.seed + offset)
        secs += elapsed
        for name, value in results.items():
            totals.setdefault(name, []).append(value)
    averaged = {name: sum(v) / len(v) for name, v in totals.items()}
    spread = {name: (min(v), max(v)) for name, v in totals.items()}
    return averaged, params, secs, spread


def _run_once(backbone, train, test_sets, args, device, seed):
    torch.manual_seed(seed)
    L = cfg.MODEL.MAX_LIMBS
    limb_obs_size = train["proprioceptive"].shape[1] // L
    context_obs_size = train["context"].shape[1] // L

    model = FKProbe(
        backbone, limb_obs_size, context_obs_size, cfg.MODEL.LIMB_EMBED_SIZE
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    def to_batch(data, idx):
        proprio = torch.as_tensor(data["proprioceptive"][idx]).view(len(idx), L, -1)
        context = torch.as_tensor(data["context"][idx]).view(len(idx), L, -1)
        edges = torch.as_tensor(data["edges"][idx])
        obs_mask = torch.as_tensor(data["obs_padding_mask"][idx]).bool()
        pose = torch.as_tensor(data["pose"][idx])
        valid = torch.as_tensor(data["pose_valid"][idx]) & (~obs_mask)
        return (
            proprio.to(device), context.to(device), edges.to(device),
            obs_mask.to(device), pose.to(device), valid.to(device),
        )

    n_train = train["pose"].shape[0]
    rng = np.random.RandomState(seed)
    start = time.time()
    model.train()
    for step in range(args.iters):
        idx = rng.randint(0, n_train, size=args.batch_size)
        proprio, context, edges, obs_mask, pose, valid = to_batch(train, idx)
        loss = masked_mse(model(proprio, context, edges, obs_mask), pose, valid)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if args.verbose and (step + 1) % max(args.iters // 5, 1) == 0:
            print(f"    [{backbone}] step {step + 1}/{args.iters} "
                  f"train MSE {loss.item():.3e}")
    train_time = time.time() - start

    model.eval()
    results = {}
    with torch.no_grad():
        for name, data in test_sets.items():
            n = data["pose"].shape[0]
            total, count = 0.0, 0
            for s in range(0, n, args.batch_size):
                idx = np.arange(s, min(s + args.batch_size, n))
                proprio, context, edges, obs_mask, pose, valid = to_batch(data, idx)
                pred = model(proprio, context, edges, obs_mask)
                total += masked_mse(pred, pose, valid).item() * len(idx)
                count += len(idx)
            results[name] = total / max(count, 1)

    return results, n_params, train_time


# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg", required=True, help="YACS config file")
    parser.add_argument("--task", default="Lift", help="robosuite task for rollouts")
    parser.add_argument("--controller", default=None,
                        help="defaults to the first entry of ROBOSUITE.CONTROLLERS")
    parser.add_argument("--robots", default=None,
                        help="comma separated; defaults to the config's morphologies")
    parser.add_argument("--holdout", default=None,
                        help="robot excluded from training, reported separately")
    parser.add_argument("--samples", type=int, default=2000,
                        help="samples collected per robot")
    parser.add_argument("--steps", type=int, default=4000,
                        help="max env steps per robot")
    parser.add_argument("--iters", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=1,
                        help="training seeds per backbone; results are averaged. "
                             "Single-seed differences on this task are large, so "
                             "do not read a ranking off one run.")
    parser.add_argument("--blocks", type=int, default=None,
                        help="Rodrigues Blocks; defaults to the config value")
    parser.add_argument("--link-channels", type=int, default=None, help="C_L")
    parser.add_argument("--joint-channels", type=int, default=None, help="C_J")
    parser.add_argument(
        "--layers-only", action="store_true",
        help="drop the Joint and Self-Attention Layers, reproducing the "
             "forward-kinematics network of the paper's supp. D.1")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--backbones",
        default="rodrigues:hn,rodrigues:slot,rodrigues:shared,transformer,gnn",
    )
    parser.add_argument("opts", nargs=argparse.REMAINDER,
                        help="trailing KEY VALUE cfg overrides")
    args = parser.parse_args()

    cfg.merge_from_file(args.cfg)
    if args.opts:
        cfg.merge_from_list(args.opts)
    # Deliberately not frozen: each backbone flips
    # MODEL.TRANSFORMER.RODRIGUES_KERNEL_SOURCE before building its encoder.

    if args.blocks is not None:
        cfg.MODEL.TRANSFORMER.RODRIGUES_BLOCKS = args.blocks
    if args.link_channels is not None:
        cfg.MODEL.TRANSFORMER.RODRIGUES_LINK_CHANNELS = args.link_channels
    if args.joint_channels is not None:
        cfg.MODEL.TRANSFORMER.RODRIGUES_JOINT_CHANNELS = args.joint_channels
    if args.layers_only:
        cfg.MODEL.TRANSFORMER.RODRIGUES_JOINT_LAYER = False
        cfg.MODEL.TRANSFORMER.RODRIGUES_SELF_ATTENTION = False

    robots = (args.robots.split(",") if args.robots
              else sorted(set(cfg.ROBOSUITE.TRAINING_MORPHOLOGIES)))
    if args.holdout and args.holdout not in robots:
        robots.append(args.holdout)
    controller = args.controller or cfg.ROBOSUITE.CONTROLLERS[0]
    device = torch.device(args.device)

    print(f"Collecting rollouts: task={args.task} controller={controller}")
    data = OrderedDict()
    for i, robot in enumerate(robots):
        data[robot] = collect_robot(
            robot, args.task, controller, args.samples, args.steps,
            args.seed + i,
        )

    train_robots = [r for r in robots if r != args.holdout]
    train = {
        k: np.concatenate([data[r][k] for r in train_robots])
        for k in data[train_robots[0]]
    }
    test_sets = OrderedDict((r, data[r]) for r in robots)

    print(f"\nTraining on {train_robots}"
          + (f", holding out {args.holdout}" if args.holdout else ""))
    print(f"{train['pose'].shape[0]} training samples, {args.iters} iters\n")

    header = f"{'backbone':>18s} {'params':>9s} {'sec':>6s} " + "".join(
        f"{r:>12s}" for r in robots
    )
    print(header)
    print("-" * len(header))

    for backbone in args.backbones.split(","):
        results, n_params, secs, spread = run_backbone(
            backbone.strip(), train, test_sets, args, device
        )
        row = f"{backbone:>18s} {n_params:>9,d} {secs:>6.0f} " + "".join(
            f"{results[r]:>12.3e}" for r in robots
        )
        print(row)
        if args.seeds > 1:
            worst = max(hi / max(lo, 1e-12) for lo, hi in spread.values())
            print(f"{'':>18s} {'':>9s} {'':>6s} "
                  f"(mean of {args.seeds} seeds; widest seed spread {worst:.1f}x)")

    if args.holdout:
        print(f"\nMSE under '{args.holdout}' is morphology transfer: that robot "
              f"was never trained on.")


if __name__ == "__main__":
    main()
