"""REPPO trainer (Voelcker et al., arXiv 2507.11019), paper Algorithm 1.

Per iteration: collect a rollout with the current actor, recording Q(s', a'), log pi(a'|s')
and the critic features f(s', a') for a fresh a' ~ pi at every next state; build soft
TD(lambda) Q-targets; then for `PPO.EPOCHS` epochs over `PPO.BATCH_SIZE` minibatches take
one critic step (HL-Gauss cross-entropy plus the latent prediction loss) and one pathwise
actor step under the KL trust region to the rollout policy. The env loop, meters, logging,
checkpointing and resume are `PPOPlus`'s.
"""

import copy
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from metamorph.config import cfg
from metamorph.utils import model as mu
from metamorph.utils.meter import TrainMeter

from . import resume
from .envs import make_vec_envs
from .model import ActorCriticReppo, _unpack_node_obs
from .ppo import _init_wandb
from .ppo_plus import PPOPlus
from .ppo_plus_buffer import RolloutBufferPlus, _flatten_obs, _index_obs
from .ppo_plus_utils import actor_minibatch_indices
from .reppo_utils import (
    KL_MODES,
    actor_objective,
    entropy_dual_loss,
    exact_forward_kl,
    gve_targets,
    hl_gauss_targets,
    kl_dual_loss,
    mc_forward_kl,
    out_of_support_fraction,
    soft_rewards,
)

KL_ESTIMATORS = ("mc", "exact")
KL_OUTLIER_MULT = 10.0  # a state counts as a KL outlier above this many KL targets
KL_REPORT_THRESHOLD = 100.0  # per-state KL that triggers a one-line dump of that state


class RolloutBufferReppo(RolloutBufferPlus):
    """PPO+'s rollout buffer plus the next-state quantities REPPO records at collection."""

    def __init__(self, obs_space, act_shape, feature_dim):
        super().__init__(obs_space, act_shape)
        T, P = self.T, self.P
        self.next_value = torch.zeros(T, P, 1)
        self.next_logp = torch.zeros(T, P, 1)
        self.next_feat = torch.zeros(T, P, feature_dim)

    def to(self, device):
        super().to(device)
        for name in ("next_value", "next_logp", "next_feat"):
            setattr(self, name, getattr(self, name).to(device))

    def insert_next(self, step, value, logp, feat):
        self.next_value[step] = value.unsqueeze(-1)
        self.next_logp[step] = logp.unsqueeze(-1)
        self.next_feat[step] = feat


def _validate_args(args):
    if args.KL_MODE not in KL_MODES:
        raise ValueError(f"REPPO.KL_MODE must be one of {KL_MODES}, got {args.KL_MODE!r}")
    if args.KL_ESTIMATOR not in KL_ESTIMATORS:
        raise ValueError(f"REPPO.KL_ESTIMATOR must be one of {KL_ESTIMATORS}, got {args.KL_ESTIMATOR!r}")
    if not args.V_MAX > args.V_MIN:
        raise ValueError(f"REPPO.V_MAX must exceed REPPO.V_MIN, got {args.V_MIN}, {args.V_MAX}")
    n = cfg.PPO.TIMESTEPS * cfg.PPO.NUM_ENVS
    if cfg.PPO.BATCH_SIZE > n:
        raise ValueError(f"PPO.BATCH_SIZE {cfg.PPO.BATCH_SIZE} exceeds the rollout of {n} rows")


class REPPO(PPOPlus):
    _kl_outlier_reported = False  # set per iteration so the outlier dump prints at most once

    def __init__(self, print_model=True):
        args = cfg.REPPO
        _validate_args(args)
        self.envs = make_vec_envs()
        self.file_prefix = cfg.ENV_NAME
        self.device = torch.device(cfg.DEVICE)

        self.actor_critic = ActorCriticReppo(self.envs.observation_space, self.envs.action_space)
        if print_model:
            print("Num params: {}".format(mu.num_params(self.actor_critic)))
        self.actor_critic.to(self.device)
        self.old_mu_net = copy.deepcopy(self.actor_critic.mu_net).requires_grad_(False)

        self.rollout = RolloutBufferReppo(
            self.envs.observation_space, self.envs.action_space.shape, args.CRITIC_NODE_DIM
        )
        self.replay = None

        self.actor_params = self.actor_critic.actor_parameters()
        self.critic_params = self.actor_critic.critic_parameters()
        self.actor_optimizer = optim.Adam(self.actor_params, lr=args.ACTOR_LR, eps=cfg.PPO.EPS)
        self.critic_optimizer = optim.Adam(self.critic_params, lr=args.CRITIC_LR, eps=cfg.PPO.EPS)
        self.optimizer = self.actor_optimizer
        self.lr_scale = [1. for _ in self.actor_optimizer.param_groups]
        self.use_lr_schedule = args.LR_SCHEDULE
        self.rng = np.random.default_rng(cfg.RNG_SEED + 1_000_003)

        self.train_meter = TrainMeter()
        self.resume_state = resume.load_file()
        resume.install_pause_handler(self)
        if hasattr(cfg, "LOGGING") and cfg.LOGGING.get("USE_WANDB", False):
            self.logger_backend = "wandb"
            self.logger = _init_wandb(num_params=mu.num_params(self.actor_critic),
                                      run_id=(self.resume_state or {}).get("wandb_run_id"))
        else:
            self.logger_backend = "tensorboard"
            from torch.utils.tensorboard import SummaryWriter
            self.logger = SummaryWriter(log_dir=os.path.join(cfg.OUT_DIR, "tensorboard"))
        self.fps = 0

    def _task_ids(self, task_id_map):
        ids = torch.tensor(self._unimal_ids(), dtype=torch.long, device=self.device)
        return ids, task_id_map[ids]

    @torch.no_grad()
    def _collect(self, obs, cur_iter, task_id_map):
        ac = self.actor_critic
        ids, tids = self._task_ids(task_id_map)
        pi, unpacked = ac.policy(obs, tids)
        for step in range(cfg.PPO.TIMESTEPS):
            u = pi.sample_pre()
            logp, _ = ac.masked_log_prob(pi, u, unpacked[2])
            act = torch.tanh(u)
            next_obs, reward, masks, timeouts = self._step_envs(act, cur_iter)
            self.rollout.insert(obs, act, u, logp.unsqueeze(-1), reward, masks, timeouts, ids)

            ids, tids = self._task_ids(task_id_map)
            pi, unpacked = ac.policy(next_obs, tids)
            next_u = pi.sample_pre()
            next_logp, _ = ac.masked_log_prob(pi, next_u, unpacked[2])
            next_value, _, _, next_feat = ac.q(unpacked, torch.tanh(next_u), tids)
            self.rollout.insert_next(step, next_value, next_logp, next_feat)
            obs = next_obs
        self.rollout.set_final(obs, ids)
        return obs

    def _critic_step(self, unpacked, tids, act, targets, valid, next_feat):
        args = cfg.REPPO
        _, logits, next_pred, _ = self.actor_critic.q(unpacked, act, tids)
        target_probs = hl_gauss_targets(targets, args.V_MIN, args.V_MAX, args.NUM_BINS)
        cross_entropy = -(target_probs * F.log_softmax(logits, dim=-1)).sum(-1)
        n_valid = valid.sum().clamp(min=1.0)
        q_loss = (valid * cross_entropy).sum() / n_valid
        aux_loss = (valid * F.mse_loss(next_pred, next_feat, reduction="none").mean(-1)).sum() / n_valid
        loss = q_loss + args.AUX_LOSS_MULT * aux_loss
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.critic_params, args.MAX_GRAD_NORM)
        self.critic_optimizer.step()
        return q_loss.detach(), aux_loss.detach()

    def _actor_step(self, unpacked, tids):
        args = cfg.REPPO
        ac = self.actor_critic
        act_mask = unpacked[2]
        pi, _ = ac.policy(None, tids, unpacked=unpacked)
        u = pi.dist.rsample()
        logp, n_valid = ac.masked_log_prob(pi, u, act_mask)
        ac.critic.requires_grad_(False)
        q, _, _, _ = ac.q(unpacked, torch.tanh(u), tids)
        ac.critic.requires_grad_(True)

        kl = torch.zeros_like(q)
        if args.KL_MODE != "none":
            with torch.no_grad():
                old_pi, _ = ac.policy(None, tids, unpacked=unpacked, mu_net=self.old_mu_net)
            old_mean, old_std = old_pi.dist.mean, old_pi.dist.stddev
            new_mean, new_std = pi.dist.mean, pi.dist.stddev
            if args.KL_ESTIMATOR == "mc":
                kl = mc_forward_kl(old_mean, old_std, new_mean, new_std, act_mask, args.MC_KL_SAMPLES)
            else:
                kl = exact_forward_kl(old_mean, old_std, new_mean, new_std, act_mask)

        objective = actor_objective(q, logp, kl, ac.alpha.detach(), ac.beta.detach(),
                                    args.KL_TARGET, args.KL_MODE)
        loss = objective.mean()
        entropy = -logp
        if args.UPDATE_ENTROPY_DUAL:
            loss = loss + entropy_dual_loss(ac.alpha, entropy, args.ENT_TARGET_MULT * n_valid)
        if args.UPDATE_KL_DUAL and args.KL_MODE != "none":
            loss = loss + kl_dual_loss(ac.beta, kl, args.KL_TARGET)
        self.actor_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(self.actor_params, args.MAX_GRAD_NORM)
        self.actor_optimizer.step()
        log_std = pi.dist.stddev.detach().log().masked_fill(act_mask, float("inf"))
        if args.KL_MODE != "none" and not self._kl_outlier_reported:
            self._report_kl_outlier(kl.detach(), unpacked, old_mean, old_std, new_mean.detach(),
                                    new_std.detach(), act_mask)
        return {
            "actor_loss": loss.detach(),
            "approx_kl": kl.detach().mean(),
            "kl_max": kl.detach().max(),
            "kl_outlier_frac": (kl.detach() > KL_OUTLIER_MULT * args.KL_TARGET).float().mean(),
            "log_std_min": log_std.min(),
            "mean_abs_max": pi.dist.mean.detach().abs().masked_fill(act_mask, 0.0).max(),
            "kl_inside_frac": (kl.detach() < args.KL_TARGET).float().mean(),
            "entropy_per_dim": (entropy.detach() / n_valid.clamp(min=1)).mean(),
            "q_mean": q.detach().mean(),
            "std": pi.dist.stddev.detach().masked_fill(act_mask, 0.0).sum() / (~act_mask).sum().clamp(min=1),
            "grad_norm": grad_norm.detach(),
        }

    def _report_kl_outlier(self, kl, unpacked, old_mean, old_std, new_mean, new_std, act_mask):
        """Print the worst state's policy parameters once per iteration when its KL is extreme."""
        worst = int(kl.argmax())
        if kl[worst] < KL_REPORT_THRESHOLD:
            return
        self._kl_outlier_reported = True
        valid = ~act_mask[worst]
        fmt = lambda t: np.array2string(t[worst][valid].cpu().numpy(), precision=3, max_line_width=400)
        obs_nodes, obs_env = unpacked[0], unpacked[4]
        env_max = max((float(v[worst].abs().max()) for v in obs_env.values()), default=0.0)
        print(f"[kl-outlier] state kl={kl[worst]:.4g} | max|node obs| {obs_nodes[:, worst].abs().max():.4g}"
              f" | max|env obs| {env_max:.4g}"
              f" | old mean {fmt(old_mean)} | old log_std {fmt(old_std.log())}"
              f" | new mean {fmt(new_mean)} | new log_std {fmt(new_std.log())}", flush=True)

    def train_on_batch(self, cur_iter, task_id_map):
        args = cfg.REPPO
        ac = self.actor_critic
        ro = self.rollout
        env_step = self.env_steps_done(cur_iter)
        t0 = time.time()
        self._kl_outlier_reported = False

        self.old_mu_net.load_state_dict(ac.mu_net.state_dict())
        soft = soft_rewards(ro.rew, ro.next_logp, ac.alpha.detach(), cfg.PPO.GAMMA, ro.masks)
        targets, valid = gve_targets(soft, ro.next_value, ro.masks, ro.timeout,
                                     cfg.PPO.GAMMA, cfg.PPO.GAE_LAMBDA)
        n = ro.T * ro.P
        flat_obs = _flatten_obs(ro.obs)
        flat_act = ro.act.reshape(n, -1)
        flat_targets = targets.reshape(n)
        flat_valid = valid.reshape(n)
        flat_feat = ro.next_feat.reshape(n, -1)
        flat_tids = task_id_map[ro.unimal_ids.reshape(n)]
        valid_targets = flat_targets[flat_valid > 0]
        oos = out_of_support_fraction(valid_targets, args.V_MIN, args.V_MAX)

        q_losses, aux_losses, actor_stats = [], [], []
        for _ in range(cfg.PPO.EPOCHS):
            for idx in actor_minibatch_indices(self.rng, n, cfg.PPO.BATCH_SIZE):
                idx = torch.as_tensor(idx, device=self.device)
                unpacked = _unpack_node_obs(_index_obs(flat_obs, idx))
                tids = flat_tids[idx]
                q_loss, aux_loss = self._critic_step(
                    unpacked, tids, flat_act[idx], flat_targets[idx], flat_valid[idx], flat_feat[idx]
                )
                q_losses.append(q_loss)
                aux_losses.append(aux_loss)
                actor_stats.append(self._actor_step(unpacked, tids))
        update_seconds = time.time() - t0

        metrics = {f"reppo/{k}": torch.stack([s[k] for s in actor_stats]).mean().item()
                   for k in actor_stats[0]}
        metrics.update({
            "reppo/critic_loss": torch.stack(q_losses).mean().item(),
            "reppo/aux_loss": torch.stack(aux_losses).mean().item(),
            "reppo/temperature": ac.alpha.item(),
            "reppo/lagrangian": ac.beta.item(),
            "reppo/target_out_of_support_frac": oos,
            "reppo/target_mean": valid_targets.mean().item(),
            "reppo/target_min": valid_targets.min().item(),
            "reppo/target_max": valid_targets.max().item(),
            "reppo/valid_frac": flat_valid.mean().item(),
            "reppo/updates": len(actor_stats),
            "time/update_seconds": update_seconds,
        })
        self.log_metric(metrics, env_step)
        if oos > 0.01:
            print(f"WARNING: {oos:.1%} of Q-targets fall outside [{args.V_MIN}, {args.V_MAX}] "
                  f"and are clamped; widen REPPO.V_MIN / REPPO.V_MAX.")
        print(f"iter {cur_iter}: rollout {getattr(self, 'rollout_seconds', 0.0):.1f}s | "
              f"update {len(actor_stats)} steps {update_seconds:.1f}s | "
              f"alpha={metrics['reppo/temperature']:.4f} beta={metrics['reppo/lagrangian']:.4f} "
              f"kl={metrics['reppo/approx_kl']:.4f} kl_max={metrics['reppo/kl_max']:.4g} "
              f"outliers={metrics['reppo/kl_outlier_frac']:.2e} log_std_min={metrics['reppo/log_std_min']:.2f} q={metrics['reppo/q_mean']:.2f} "
              f"target=[{metrics['reppo/target_min']:.1f}, {metrics['reppo/target_max']:.1f}] "
              f"oos={oos:.4f}")
