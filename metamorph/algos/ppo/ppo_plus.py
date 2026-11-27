"""PPO+ trainer (Kallel, Holgado-Alvarez, Tosatto, D'Eramo, RLJ 2026), paper Algorithm 1.

Per iteration: collect a rollout with the current actor, append it to the critic
replay ring, then for each of `PPO.EPOCHS` epochs run one critic sweep over the
ring, recompute soft advantages on the rollout from the refreshed critics, and
make one PPO-clip actor pass with a temperature step after every minibatch.
The rollout loop, meters, logging and checkpointing are `PPO`'s.
"""

import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from metamorph.config import cfg
from metamorph.utils import model as mu
from metamorph.utils import optimizer as ou
from metamorph.utils.meter import TrainMeter

from .envs import make_vec_envs
from .model import ActorCriticPlus
from .ppo import PPO, _init_wandb
from . import resume
from .ppo_plus_buffer import ReplayBufferPlus, RolloutBufferPlus
from .ppo_plus_utils import (
    critic_minibatch_indices,
    critic_mse,
    soft_advantages_lambda0,
    soft_critic_targets,
    soft_gae,
    temperature_loss,
)


class PPOPlus(PPO):
    def __init__(self, print_model=True):
        args = cfg.PPO_PLUS
        self.envs = make_vec_envs()
        self.file_prefix = cfg.ENV_NAME
        self.device = torch.device(cfg.DEVICE)

        self.actor_critic = ActorCriticPlus(
            self.envs.observation_space, self.envs.action_space
        )
        if print_model:
            print("Num params: {}".format(mu.num_params(self.actor_critic)))
        self.actor_critic.to(self.device)

        act_shape = self.envs.action_space.shape
        self.rollout = RolloutBufferPlus(self.envs.observation_space, act_shape)
        replay_device = torch.device(args.REPLAY_DEVICE) if args.REPLAY_DEVICE else self.device
        self.replay = ReplayBufferPlus(
            self.envs.observation_space, act_shape,
            capacity=args.REPLAY_ITERS * cfg.PPO.TIMESTEPS * cfg.PPO.NUM_ENVS,
            device=replay_device,
        )
        print(f"[PPO+] replay capacity={self.replay.capacity} "
              f"({self.replay.nbytes / 2 ** 30:.2f} GiB on {replay_device})")

        self.actor_params = list(self.actor_critic.actor_parameters())
        self.critic_params = list(self.actor_critic.critic_parameters())
        self.actor_optimizer = optim.Adam(self.actor_params, lr=args.ACTOR_LR, eps=cfg.PPO.EPS)
        self.critic_optimizer = optim.Adam(self.critic_params, lr=args.CRITIC_LR, eps=cfg.PPO.EPS)
        self.temp_optimizer = optim.Adam([self.actor_critic.log_alpha], lr=args.TEMP_LR)
        # `PPO.train` applies the LR schedule to `self.optimizer`; PPO+ keeps a constant
        # LR unless PPO_PLUS.LR_SCHEDULE re-enables it on the actor.
        self.optimizer = self.actor_optimizer
        self.lr_scale = [1. for _ in self.actor_optimizer.param_groups]
        self.use_lr_schedule = args.LR_SCHEDULE

        self.fixed_alpha = (
            torch.tensor(float(args.FIXED_TEMPERATURE), device=self.device)
            if args.FIXED_TEMPERATURE >= 0 else None
        )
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

    def _alpha(self):
        if self.fixed_alpha is not None:
            return self.fixed_alpha
        return self.actor_critic.alpha.detach()

    def _unimal_ids(self):
        if cfg.MODEL.TRANSFORMER.PER_NODE_EMBED or cfg.MODEL.TRANSFORMER.USE_HN_TASK:
            return self.envs.get_unimal_idx()
        return [0 for _ in range(cfg.PPO.NUM_ENVS)]

    def train(self):
        self.save_sampled_agent_seq(0)
        obs = self.envs.reset()
        self.rollout.to(self.device)
        self.start = time.time()

        if cfg.PPO.MAX_ITERS > 1000:
            self.stat_save_freq = 100
        else:
            self.stat_save_freq = 10
        unique_tasks = sorted(list(set(cfg.ROBOSUITE.ENV_NAMES)))
        task_id_map = torch.tensor(
            [unique_tasks.index(task) for task in cfg.ROBOSUITE.ENV_NAMES], device=self.device
        )
        start_iter = resume.apply(self, self.resume_state)
        for cur_iter in range(start_iter, cfg.PPO.MAX_ITERS):
            if cfg.PPO.EARLY_EXIT and cur_iter >= cfg.PPO.EARLY_EXIT_MAX_ITERS:
                break

            if self.use_lr_schedule:
                lr = ou.get_iter_lr(cur_iter)
                ou.set_lr(self.actor_optimizer, lr, self.lr_scale)

            rollout_start = time.time()
            obs = self._collect(obs, cur_iter, task_id_map)
            self.rollout_seconds = time.time() - rollout_start

            self.train_on_batch(cur_iter, task_id_map)
            self.log_metric({"time/rollout_seconds": self.rollout_seconds}, self.env_steps_done(cur_iter))
            self.save_sampled_agent_seq(cur_iter)

            self.train_meter.update_mean()
            env_step = self.env_steps_done(cur_iter)

            for agent_name, agent_meter in self.train_meter.agent_meters.items():
                if agent_meter.ep_count > 0 and agent_meter.mean_ep_rews.get('reward'):
                    self.log_metric({f"Agent/{agent_name}/Reward": agent_meter.mean_ep_rews["reward"][-1]}, env_step)
                    if agent_meter.mean_success:
                        self.log_metric({f"Agent/{agent_name}/Success": agent_meter.mean_success[-1]}, env_step)

            for task_name, stats in self.train_meter.per_task_stats.items():
                if stats["reward"]:
                    self.log_metric({f"Task_Metrics/{task_name}/Mean_Reward": stats["reward"][-1]}, env_step)
                if stats["success_rate"]:
                    self.log_metric({f"Task_Metrics/{task_name}/Mean_Success_Rate": stats["success_rate"][-1]}, env_step)

            if cfg.ROBOSUITE.PICKPLACE_CURRICULUM:
                self._advance_pickplace_curriculum(cur_iter, env_step)

            if len(self.train_meter.overall_mean_ep_rews["reward"]):
                self.log_metric({"Reward": self.train_meter.overall_mean_ep_rews["reward"][-1]}, env_step)
            if self.train_meter.overall_mean_success_rate:
                self.log_metric({"Overall/Success": self.train_meter.overall_mean_success_rate[-1]}, env_step)

            if cur_iter >= 0 and cur_iter % cfg.LOG_PERIOD == 0 and cfg.LOG_PERIOD > 0:
                self._log_stats(cur_iter)
                self._log_fps(cfg.PPO.MAX_ITERS - 1, log=False)
                stats = self.train_meter.get_stats()
                stats["fps"] = self.fps
                from metamorph.utils import file as fu
                fu.save_json(stats, os.path.join(cfg.OUT_DIR, "{}_results.json".format(self.file_prefix)))
                print(cfg.OUT_DIR)

            if cur_iter % 100 == 0:
                self.save_model(cur_iter)

            if resume.end_of_iteration(self, cur_iter):
                return

        print("Finished Training: {}".format(self.file_prefix))

    def _step_envs(self, act, cur_iter):
        """Steps the envs and returns `(next_obs, reward, masks, timeouts)` as (P, 1) tensors."""
        next_obs, reward, done, infos = self.envs.step(act)
        self.train_meter.add_ep_info(infos, cur_iter)
        masks = torch.tensor(
            [[0.0] if done_ else [1.0] for done_ in done],
            dtype=torch.float32, device=self.device,
        )
        timeouts = torch.tensor(
            [[0.0] if "timeout" in info.keys() else [1.0] for info in infos],
            dtype=torch.float32, device=self.device,
        )
        return next_obs, reward, masks, timeouts

    def _collect(self, obs, cur_iter, task_id_map):
        """Fills the rollout and the replay ring; returns the observation to continue from."""
        for step in range(cfg.PPO.TIMESTEPS):
            unimal_ids_cuda = torch.tensor(self._unimal_ids(), dtype=torch.long, device=self.device)
            act, pre_act, logp = self.actor_critic.act(obs, unimal_ids=task_id_map[unimal_ids_cuda])
            next_obs, reward, masks, timeouts = self._step_envs(act, cur_iter)
            self.rollout.insert(obs, act, pre_act, logp, reward, masks, timeouts, unimal_ids_cuda)
            obs = next_obs

        unimal_ids_cuda = torch.tensor(self._unimal_ids(), dtype=torch.long, device=self.device)
        self.rollout.set_final(obs, unimal_ids_cuda)
        self.replay.add_rollout(self.rollout)
        return obs

    def _soft_values(self, task_id_map):
        """(T+1, P, 1) soft value of every rollout observation plus the final one."""
        args = cfg.PPO_PLUS
        obs_all, ids_all = self.rollout.all_obs_flat()
        n = ids_all.shape[0]
        alpha = self._alpha()
        chunks = []
        for start in range(0, n, args.VALUE_CHUNK):
            sl = slice(start, min(start + args.VALUE_CHUNK, n))
            obs_chunk = {k: v[sl] for k, v in obs_all.items()} if isinstance(obs_all, dict) else obs_all[sl]
            chunks.append(self.actor_critic.soft_value(
                obs_chunk, task_id_map[ids_all[sl]], alpha, args.VALUE_SAMPLES
            ))
        return torch.cat(chunks, dim=0).view(cfg.PPO.TIMESTEPS + 1, cfg.PPO.NUM_ENVS, 1)

    def _critic_sweep(self, task_id_map):
        args = cfg.PPO_PLUS
        n = len(self.replay)
        batches = critic_minibatch_indices(
            self.rng, n, args.CRITIC_BATCH_SIZE, num_steps=args.CRITIC_STEPS_PER_EPOCH or None
        )
        losses, q_means, y_means = [], [], []
        alpha = self._alpha()
        for idx in batches:
            obs_b, act_b, rew_b, mask_b, next_obs_b, ids_b = self.replay.sample(idx)
            tids = task_id_map[ids_b.to(self.device)]
            if self.replay.device != self.device:
                obs_b = {k: v.to(self.device, non_blocking=True) for k, v in obs_b.items()}
                next_obs_b = {k: v.to(self.device, non_blocking=True) for k, v in next_obs_b.items()}
                act_b, rew_b, mask_b = act_b.to(self.device), rew_b.to(self.device), mask_b.to(self.device)
            with torch.no_grad():
                next_act, _, next_logp = self.actor_critic.act(next_obs_b, unimal_ids=tids)
                next_q = self.actor_critic.q_values(next_obs_b, next_act, unimal_ids=tids).t()
                y = soft_critic_targets(
                    rew_b, mask_b, next_q, next_logp.squeeze(-1), alpha, cfg.PPO.GAMMA,
                    min_target=args.MIN_TARGET,
                )
            q = self.actor_critic.q_values(obs_b, act_b, unimal_ids=tids).t()
            loss = critic_mse(q, y)
            self.critic_optimizer.zero_grad()
            loss.backward()
            if args.CRITIC_MAX_GRAD_NORM > 0:
                nn.utils.clip_grad_norm_(self.critic_params, args.CRITIC_MAX_GRAD_NORM)
            self.critic_optimizer.step()
            losses.append(loss.detach())
            q_means.append(q.detach().mean())
            y_means.append(y.mean())
        return len(batches), torch.stack(losses).mean(), torch.stack(q_means).mean(), torch.stack(y_means).mean()

    def train_on_batch(self, cur_iter, task_id_map):
        args = cfg.PPO_PLUS
        env_step = self.env_steps_done(cur_iter)
        T, P = cfg.PPO.TIMESTEPS, cfg.PPO.NUM_ENVS
        critic_seconds = value_seconds = actor_seconds = 0.0
        critic_steps = 0
        critic_loss = q_mean = y_mean = adv_abs = torch.tensor(0.0)
        pi_losses, kls, clip_fracs, ratios, entropies, grad_norms, stds, alphas = ([] for _ in range(8))
        # The KL early stop ends the ACTOR passes for this iteration; the critic
        # sweeps continue, since in PPO+ the critic does not share the actor's loss.
        actor_active = True

        for epoch in range(cfg.PPO.EPOCHS):
            t0 = time.time()
            steps, critic_loss, q_mean, y_mean = self._critic_sweep(task_id_map)
            critic_steps += steps
            critic_seconds += time.time() - t0
            if not actor_active:
                continue

            t0 = time.time()
            alpha = self._alpha()
            values = self._soft_values(task_id_map)
            if args.GAE_LAMBDA > 0.0:
                soft_rew = self.rollout.rew - alpha * self.rollout.logp
                adv = soft_gae(
                    soft_rew, values, self.rollout.masks, self.rollout.timeout,
                    cfg.PPO.GAMMA, args.GAE_LAMBDA,
                )
            else:
                with torch.no_grad():
                    obs_flat = {k: v.reshape(T * P, *v.shape[2:]) for k, v in self.rollout.obs.items()}
                    tids = task_id_map[self.rollout.unimal_ids.reshape(-1)]
                    q_taken = self.actor_critic.q_values(
                        obs_flat, self.rollout.act.reshape(T * P, -1), unimal_ids=tids
                    ).mean(dim=1, keepdim=True)
                adv = soft_advantages_lambda0(
                    q_taken, self.rollout.logp.reshape(T * P, 1), values[:-1].reshape(T * P, 1), alpha
                ).view(T, P, 1) * self.rollout.timeout
            if args.ADV_NORM:
                adv = (adv - adv.mean()) / (adv.std() + 1e-5)
            self.rollout.adv.copy_(adv)
            adv_abs = adv.abs().mean().detach()
            value_seconds += time.time() - t0

            t0 = time.time()
            for batch in self.rollout.get_sampler(self.rng, cfg.PPO.BATCH_SIZE):
                tids = task_id_map[batch["unimal_ids"]]
                logp, n_valid, pi = self.actor_critic.log_prob_pre(
                    batch["obs"], batch["pre_act"], unimal_ids=tids
                )
                ratio = torch.exp(logp - batch["logp_old"])
                approx_kl = (batch["logp_old"] - logp).mean().item()
                if (args.KL_EARLY_STOP and cfg.PPO.KL_TARGET_COEF is not None
                        and approx_kl > cfg.PPO.KL_TARGET_COEF * 0.01):
                    self.train_meter.add_train_stat("approx_kl", approx_kl)
                    print(f'actor early stop iter {cur_iter} at epoch {epoch + 1}/{cfg.PPO.EPOCHS} '
                          f'after {len(pi_losses)} minibatches with approx_kl {approx_kl:.4f}')
                    actor_active = False
                    break

                surr1 = ratio * batch["adv"]
                surr2 = torch.clamp(ratio, 1.0 - args.CLIP_EPS, 1.0 + args.CLIP_EPS)
                clip_frac = (ratio != surr2).float().mean().item()
                surr2 = surr2 * batch["adv"]
                pi_loss = -torch.min(surr1, surr2).mean()

                self.actor_optimizer.zero_grad()
                pi_loss.backward()
                norm = nn.utils.clip_grad_norm_(self.actor_params, args.MAX_GRAD_NORM)
                self.actor_optimizer.step()

                entropy = -logp.detach().squeeze(-1)
                if self.fixed_alpha is None:
                    target_entropy = -args.TARGET_ENTROPY_COEF * n_valid.detach()
                    t_loss = temperature_loss(self.actor_critic.alpha, entropy, target_entropy)
                    self.temp_optimizer.zero_grad()
                    t_loss.backward()
                    self.temp_optimizer.step()

                pi_losses.append(pi_loss.item())
                kls.append(approx_kl)
                clip_fracs.append(clip_frac)
                ratios.append(ratio.mean().item())
                entropies.append((entropy / n_valid.clamp(min=1)).mean().item())
                grad_norms.append(norm.item())
                stds.append(pi.stddev.mean().item())
                alphas.append(float(self._alpha()))
            actor_seconds += time.time() - t0

        metrics = {
            "ppo_plus/actor_minibatches": len(pi_losses),
            "ppo_plus/critic_loss": critic_loss.item(),
            "ppo_plus/q_mean": q_mean.item(),
            "ppo_plus/target_mean": y_mean.item(),
            "ppo_plus/critic_steps": critic_steps,
            "ppo_plus/replay_size": len(self.replay),
            "ppo_plus/advantage_abs_mean": adv_abs.item(),
            "ppo_plus/temperature": float(self._alpha()),
            "time/critic_seconds": critic_seconds,
            "time/value_seconds": value_seconds,
            "time/actor_seconds": actor_seconds,
        }
        if pi_losses:
            metrics.update({
                "pi_loss": float(np.mean(pi_losses)),
                "approx_kl": float(np.mean(kls)),
                "clip_frac": float(np.mean(clip_fracs)),
                "ratio": float(np.mean(ratios)),
                "entropy_per_dim": float(np.mean(entropies)),
                "std": float(np.mean(stds)),
                "grad_norm": float(np.mean(grad_norms)),
            })
        self.log_metric(metrics, env_step)
        rollout_seconds = getattr(self, "rollout_seconds", 0.0)
        total = rollout_seconds + critic_seconds + value_seconds + actor_seconds
        print(f"iter {cur_iter}: rollout {rollout_seconds:.1f}s | critic {critic_steps} steps "
              f"{critic_seconds:.1f}s | values {value_seconds:.1f}s | actor {actor_seconds:.1f}s | "
              f"total {total:.1f}s | alpha={metrics['ppo_plus/temperature']:.4f} "
              f"q={metrics['ppo_plus/q_mean']:.2f} replay={len(self.replay)}")
