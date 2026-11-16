import os
import time
import pickle
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from metamorph.config import cfg
from metamorph.envs.vec_env.vec_video_recorder import VecVideoRecorder
from metamorph.utils import file as fu
from metamorph.utils import model as mu
from metamorph.utils import optimizer as ou
from metamorph.utils.meter import TrainMeter
from metamorph.utils.task_sampling import compute_pair_probabilities
from metamorph.algos.ppo.model import symlog, symexp

import wandb

from .buffer import Buffer
from .envs import get_ob_rms
from .envs import make_vec_envs
from .envs import set_ob_rms
from .inherit_weight import restore_from_checkpoint
from .model import ActorCritic
from .model import Agent


def _init_wandb():
    """Initialize a run with metadata supplied by the cluster launcher."""
    metadata = {
        "method": os.environ.get("MANIMORPH_METHOD"),
        "controller": os.environ.get("MANIMORPH_CONTROLLER"),
        "campaign": os.environ.get("MANIMORPH_CAMPAIGN"),
        "git_commit": os.environ.get("MANIMORPH_GIT_COMMIT"),
        "git_branch": os.environ.get("MANIMORPH_GIT_BRANCH"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "seed": cfg.RNG_SEED,
    }
    metadata = {key: value for key, value in metadata.items() if value is not None}
    run_config = dict(cfg)
    run_config.update(metadata)

    tags = [tag for tag in os.environ.get("WANDB_TAGS", "").split(",") if tag]
    return wandb.init(
        entity=cfg.LOGGING.ENTITY,
        project=cfg.LOGGING.PROJECT,
        name=os.environ.get("WANDB_NAME") or os.path.basename(cfg.OUT_DIR),
        group=os.environ.get("WANDB_RUN_GROUP") or None,
        job_type=os.environ.get("WANDB_JOB_TYPE") or "train",
        tags=tags or None,
        config=run_config,
    )


def _validate_training_dropout():
    """Reject unreplayed stochastic layers only at the PPO training entry point."""
    if cfg.MODEL.TYPE not in ("transformer", "gnn"):
        return
    model = cfg.MODEL.TRANSFORMER
    if model.EMBEDDING_DROPOUT and not model.CONSISTENT_DROPOUT:
        raise ValueError(
            "PPO training requires MODEL.TRANSFORMER.EMBEDDING_DROPOUT=False "
            "or CONSISTENT_DROPOUT=True with rollout mask replay. Resampled "
            "dropout invalidates unchanged-policy likelihood comparisons."
        )

    transformer_active = (
        (cfg.MODEL.TYPE == "transformer" and model.NLAYERS > 0)
        or (model.FIX_ATTENTION and model.CONTEXT_ENCODER == "transformer"
            and model.CONTEXT_LAYER > 0)
        or ((model.HYPERNET or model.USE_HN_TASK)
            and model.HN_CONTEXT_ENCODER == "transformer"
            and model.HN_CONTEXT_LAYER_NUM > 0)
    )
    if transformer_active and model.DROPOUT > 0:
        raise ValueError(
            "PPO training requires MODEL.TRANSFORMER.DROPOUT=0 for active "
            "transformer/context layers: their dropout masks are not replayed. "
            "CONSISTENT_DROPOUT covers embedding dropout only."
        )
    if (cfg.MODEL.TYPE == "gnn" and cfg.MODEL.GNN.NUM_LAYERS > 0
            and cfg.MODEL.GNN.DROPOUT > 0):
        raise ValueError(
            "PPO training requires MODEL.GNN.DROPOUT=0: GNN dropout masks "
            "are not replayed. CONSISTENT_DROPOUT covers embedding dropout only."
        )


class PPO:
    def __init__(self, print_model=True):
        _validate_training_dropout()
        # Create vectorized envs
        self.envs = make_vec_envs()
        self.file_prefix = cfg.ENV_NAME

        self.device = torch.device(cfg.DEVICE)

        self.actor_critic = globals()[cfg.MODEL.ACTOR_CRITIC](
            self.envs.observation_space, self.envs.action_space
        )

        # Used while using train_ppo.py
        if cfg.PPO.CHECKPOINT_PATH:
            ob_rms = restore_from_checkpoint(self.actor_critic)
            set_ob_rms(self.envs, ob_rms)

        if print_model:
            print("Num params: {}".format(mu.num_params(self.actor_critic)))

        self.actor_critic.to(self.device)
        self.agent = Agent(self.actor_critic)

        # Setup experience buffer
        self.buffer = Buffer(self.envs.observation_space, self.envs.action_space.shape)
        # Optimizer for both actor and critic
        self.optimizer = optim.Adam(
            self.actor_critic.parameters(), lr=cfg.PPO.BASE_LR, eps=cfg.PPO.EPS, weight_decay=cfg.PPO.WEIGHT_DECAY
        )
        self.lr_scale = [1. for _ in self.optimizer.param_groups]

        self.train_meter = TrainMeter()

        # ----------------------
        # Setup logging backend:
        # Use wandb if cfg.LOGGING.USE_WANDB is True,
        # otherwise fallback to TensorBoard.
        # ----------------------
        if hasattr(cfg, "LOGGING") and cfg.LOGGING.get("USE_WANDB", False):
            self.logger_backend = "wandb"
            self.logger = _init_wandb()
        else:
            self.logger_backend = "tensorboard"
            #from torch.utils import tensorboard
            from torch.utils.tensorboard import SummaryWriter
            self.logger = SummaryWriter(log_dir=os.path.join(cfg.OUT_DIR, "tensorboard"))
        # ----------------------

        # Get the param name for log_std term, can vary depending on arch
        self.log_std_param = None
        for name, param in self.actor_critic.state_dict().items():
            if "log_std" in name:
                self.log_std_param = name
                break

        self.fps = 0

    def log_metric(self, metrics, step):
        """
        Helper function to log metrics based on selected logging backend.
        """
        if self.logger_backend == "wandb":
            wandb.log(metrics, step=step)
        else:
            # For TensorBoard, add each scalar
            for key, value in metrics.items():
                self.logger.add_scalar(key, value, step)

    def train(self):
        self.save_sampled_agent_seq(0)
        obs = self.envs.reset()
        self.buffer.to(self.device)
        self.start = time.time()

        print('obs')
        print(type(obs), len(obs))
        for key in obs:
            print(key, obs[key].size())

        if cfg.PPO.MAX_ITERS > 1000:
            self.stat_save_freq = 100
        else:
            self.stat_save_freq = 10
        # --- START FIX ---
        # Create a mapping from training pair index to unique task index
        unique_tasks = sorted(list(set(cfg.ROBOSUITE.ENV_NAMES)))
        all_tasks_in_cfg = cfg.ROBOSUITE.ENV_NAMES
        task_id_map = torch.tensor([unique_tasks.index(task) for task in all_tasks_in_cfg], device=self.device)
        # --- END FIX ---
        needs_pair_ids = (
            cfg.MODEL.TRANSFORMER.PER_NODE_EMBED
            or cfg.MODEL.TRANSFORMER.USE_HN_TASK
            or cfg.MODEL.TASK_LATE_FUSION
            or bool(cfg.PPO.TASK_ENTROPY_COEFS)
        )
        for cur_iter in range(cfg.PPO.MAX_ITERS):

            if cfg.PPO.EARLY_EXIT and cur_iter >= cfg.PPO.EARLY_EXIT_MAX_ITERS:
                break

            iteration_start = time.perf_counter()
            lr = ou.get_iter_lr(cur_iter)
            ou.set_lr(self.optimizer, lr, self.lr_scale)

            for step in range(cfg.PPO.TIMESTEPS):
                if needs_pair_ids:
                    unimal_ids = self.envs.get_unimal_idx()
                else:
                    unimal_ids = [0 for _ in range(cfg.PPO.NUM_ENVS)]
                # Sample actions
                # unimal_ids = torch.tensor(unimal_ids, dtype=torch.long, device=self.device)
                unimal_ids_cuda = torch.tensor(unimal_ids, dtype=torch.long, device=self.device)
                unimal_ids_cpu = torch.tensor(unimal_ids, dtype=torch.long, device='cpu')
                # Convert training pair ID to unique task ID
                task_ids_for_model = task_id_map[unimal_ids_cuda]
                val, act, logp, dropout_mask_v, dropout_mask_mu = self.agent.act(
                    obs, unimal_ids=task_ids_for_model)
                
                next_obs, reward, done, infos = self.envs.step(act)

                self.train_meter.add_ep_info(infos, cur_iter)
                # Optionally log additional info per step if needed.
                masks = torch.tensor(
                    [[0.0] if done_ else [1.0] for done_ in done],
                    dtype=torch.float32,
                    device=self.device,
                )
                timeouts = torch.tensor(
                    [[0.0] if "timeout" in info.keys() else [1.0] for info in infos],
                    dtype=torch.float32,
                    device=self.device,
                )

                self.buffer.insert(obs, act, logp, val, reward, masks, timeouts,
                                #    dropout_mask_v, dropout_mask_mu, unimal_ids)
                                dropout_mask_v, dropout_mask_mu, unimal_ids_cpu)
                obs = next_obs

            if needs_pair_ids:
                unimal_ids = self.envs.get_unimal_idx()
            else:
                unimal_ids = [0 for _ in range(cfg.PPO.NUM_ENVS)]
            
            unimal_ids_cuda = torch.tensor(unimal_ids, dtype=torch.long, device=self.device)
            unimal_ids_cpu = torch.tensor(unimal_ids, dtype=torch.long, device='cpu')

            # Convert training pair ID to unique task ID for get_value
            task_ids_for_model = task_id_map[unimal_ids_cuda]

            # next_val = self.agent.get_value(obs, unimal_ids=unimal_ids)
            # next_val = self.agent.get_value(obs, unimal_ids=unimal_ids_cuda)
            next_val = self.agent.get_value(obs, unimal_ids=task_ids_for_model)
            self.buffer.compute_returns(next_val)
            # self.train_on_batch(cur_iter)
            # Pass the task_id_map to train_on_batch
            update_start = time.perf_counter()
            optimizer_steps = self.train_on_batch(cur_iter, task_id_map)
            update_seconds = time.perf_counter() - update_start
            resource_metrics = {
                "Resource/rollout_seconds": update_start - iteration_start,
                "Resource/update_seconds": update_seconds,
            }
            if self.device.type == 'cuda':
                resource_metrics.update({
                    "Resource/peak_allocated_GiB": torch.cuda.max_memory_allocated(self.device) / 2**30,
                    "Resource/peak_reserved_GiB": torch.cuda.max_memory_reserved(self.device) / 2**30,
                })
            self.log_metric(resource_metrics, self.env_steps_done(cur_iter))
            print(f"PPO update {cur_iter}: optimizer_steps={optimizer_steps}, "
                  f"rollout_s={resource_metrics['Resource/rollout_seconds']:.2f}, "
                  f"update_s={update_seconds:.2f}", flush=True)
            self.save_sampled_agent_seq(cur_iter)

            self.train_meter.update_mean()
            # ----------Log each morphs stats --------------
            env_step = self.env_steps_done(cur_iter)

            for agent_name, agent_meter in self.train_meter.agent_meters.items():
                if agent_meter.ep_count > 0 and agent_meter.mean_ep_rews.get('reward'):
                    # mean reward per morph(agent)
                    self.log_metric({f"Agent/{agent_name}/Reward":agent_meter.mean_ep_rews["reward"][-1]}, env_step)
                    # mean success rate per morph(agent)
                    if agent_meter.mean_success:
                        self.log_metric({f"Agent/{agent_name}/Success":agent_meter.mean_success[-1]}, env_step)
                    if agent_meter.mean_ever_success:
                        self.log_metric(
                            {
                                f"Agent/{agent_name}/Ever_Success":
                                agent_meter.mean_ever_success[-1]
                            },
                            env_step,
                        )
                    if agent_meter.mean_ever_confirmed_success:
                        self.log_metric(
                            {
                                f"Agent/{agent_name}/Ever_Confirmed_Success":
                                agent_meter.mean_ever_confirmed_success[-1]
                            },
                            env_step,
                        )
                    # min/max/median rewards per morph 
                    # No need for this now (console log is enough)
                                        # console log is enough for these, but if we want to log them too:
                    # if agent_meter.mean_min_rew:
                    #     self.log_metric({f"Agent/{agent_name}/Min_Reward": agent_meter.mean_min_rew[-1]}, env_step)
                    # if agent_meter.mean_max_rew:
                    #     self.log_metric({f"Agent/{agent_name}/Max_Reward": agent_meter.mean_max_rew[-1]}, env_step)
                    # if agent_meter.mean_median_rew:
                    #     self.log_metric({f"Agent/{agent_name}/Median_Reward": agent_meter.mean_median_rew[-1]}, env_step)
            
            # New: Log per-task aggregated metrics
            for task_name, stats in self.train_meter.per_task_stats.items():
                if stats["reward"]:
                    self.log_metric({f"Task_Metrics/{task_name}/Mean_Reward": stats["reward"][-1]}, env_step)
                if stats["success_rate"]:
                    self.log_metric({f"Task_Metrics/{task_name}/Mean_Success_Rate": stats["success_rate"][-1]}, env_step)
                if stats["ever_success_rate"]:
                    self.log_metric(
                        {
                            f"Task_Metrics/{task_name}/Mean_Ever_Success_Rate":
                            stats["ever_success_rate"][-1]
                        },
                        env_step,
                    )
                if stats["ever_confirmed_success_rate"]:
                    self.log_metric(
                        {
                            f"Task_Metrics/{task_name}/Mean_Ever_Confirmed_Success_Rate":
                            stats["ever_confirmed_success_rate"][-1]
                        },
                        env_step,
                    )

            # PickPlace curriculum advancement
            if cfg.ROBOSUITE.PICKPLACE_CURRICULUM:
                self._advance_pickplace_curriculum(cur_iter, env_step)

            # ----------Log each morphs stats --------------

            if len(self.train_meter.overall_mean_ep_rews["reward"]):
                cur_rew = self.train_meter.overall_mean_ep_rews["reward"][-1]
                self.log_metric({"Reward": cur_rew}, self.env_steps_done(cur_iter))
            
            if self.train_meter.overall_mean_success_rate:
                self.log_metric(
                    {
                        "Overall/Success":
                        self.train_meter.overall_mean_success_rate[-1]
                    },
                    env_step,
                )
            if self.train_meter.overall_mean_ever_success_rate:
                self.log_metric(
                    {
                        "Overall/Ever_Success":
                        self.train_meter.overall_mean_ever_success_rate[-1]
                    },
                    env_step,
                )
            if self.train_meter.overall_mean_ever_confirmed_success_rate:
                self.log_metric(
                    {
                        "Overall/Ever_Confirmed_Success":
                        self.train_meter.overall_mean_ever_confirmed_success_rate[-1]
                    },
                    env_step,
                )

            if cur_iter >= 0 and cur_iter % cfg.LOG_PERIOD == 0 and cfg.LOG_PERIOD > 0:
                self._log_stats(cur_iter)

                file_name = "{}_results.json".format(self.file_prefix)
                path = os.path.join(cfg.OUT_DIR, file_name)
                self._log_fps(cfg.PPO.MAX_ITERS - 1, log=False)
                stats = self.train_meter.get_stats()
                stats["fps"] = self.fps
                fu.save_json(stats, path)
                print(cfg.OUT_DIR)

            if cur_iter % 100 == 0:
                self.save_model(cur_iter)

        print("Finished Training: {}".format(self.file_prefix))

    # def train_on_batch(self, cur_iter):
    # Add task_id_map as an argument
    def train_on_batch(self, cur_iter, task_id_map):
        """Optimize a rollout, returning the number of completed optimizer steps.

        KL protection can shorten an update, but must not silently skip an
        entire rollout. A pre-update KL mismatch needs investigation, not a
        forced step or a relaxed threshold.
        """
        optimizer_steps = 0

        if cfg.PPO.USE_SYMLOG_CRITIC:
            # Critic values are in symlog space; convert to original for advantages
            adv = self.buffer.ret - symexp(self.buffer.val)
        else:
            adv = self.buffer.ret - self.buffer.val
        adv = (adv - adv.mean()) / (adv.std() + 1e-5)

        for i in range(cfg.PPO.EPOCHS):
            batch_sampler = self.buffer.get_sampler(adv)

            for j, batch in enumerate(batch_sampler):
                # Convert training pair ID from batch to unique task ID
                task_ids_for_model = task_id_map[batch['unimal_ids']]
                val, pi, logp, ent, _, _ = self.actor_critic(
                    batch["obs"],
                    batch["act"],
                    dropout_mask_v=batch['dropout_mask_v'],
                    dropout_mask_mu=batch['dropout_mask_mu'],
                    # unimal_ids=batch['unimal_ids']
                    unimal_ids=task_ids_for_model
                )
                clip_ratio = cfg.PPO.CLIP_EPS
                ratio = torch.exp(logp - batch["logp_old"])
                approx_kl = (batch["logp_old"] - logp).mean().item()

                if cfg.PPO.KL_TARGET_COEF is not None and approx_kl > cfg.PPO.KL_TARGET_COEF * 0.01:
                    self.train_meter.add_train_stat("approx_kl", approx_kl)
                    self.log_metric({
                        "approx_kl": approx_kl,
                        "PPO/optimizer_steps": optimizer_steps,
                        "PPO/kl_early_stop": 1,
                    }, self.env_steps_done(cur_iter))
                    if optimizer_steps == 0:
                        raise RuntimeError(
                            f"PPO iteration {cur_iter} completed zero optimizer steps: "
                            f"KL early stop at epoch {i + 1}, batch {j + 1} "
                            f"(approx_kl={approx_kl:.6g}, "
                            f"threshold={cfg.PPO.KL_TARGET_COEF * 0.01:.6g}). "
                            "Check unchanged-policy log probabilities, dropout "
                            "mode/mask replay, sample/head attention packing, "
                            "and stored rollout inputs. KL protection remains enabled."
                        )
                    print(f'early stop iter {cur_iter} at epoch {i + 1}/{cfg.PPO.EPOCHS}, batch {j + 1} with approx_kl {approx_kl}')
                    return optimizer_steps

                surr1 = ratio * batch["adv"]
                surr2 = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio)
                clip_frac = (ratio != surr2).float().mean().item()
                surr2 *= batch["adv"]

                pi_loss = -torch.min(surr1, surr2).mean()

                # Value loss: with symlog, targets are transformed to symlog space
                val_target = symlog(batch["ret"]) if cfg.PPO.USE_SYMLOG_CRITIC else batch["ret"]

                if cfg.PPO.USE_CLIP_VALUE_FUNC:
                    val_pred_clip = batch["val"] + (val - batch["val"]).clamp(-clip_ratio, clip_ratio)
                    val_loss = (val - val_target).pow(2)
                    val_loss_clip = (val_pred_clip - val_target).pow(2)
                    val_loss = 0.5 * torch.max(val_loss, val_loss_clip).mean()
                else:
                    val_loss = 0.5 * (val_target - val).pow(2).mean()

                # Entropy loss: ent is (B,) per-sample entropy
                if cfg.PPO.TASK_ENTROPY_COEFS:
                    task_ids = task_id_map[batch['unimal_ids']]
                    task_ent_coefs = torch.tensor(
                        cfg.PPO.TASK_ENTROPY_COEFS,
                        device=self.device, dtype=torch.float32
                    )
                    sample_ent_coefs = task_ent_coefs[task_ids]
                    ent_loss = (ent * sample_ent_coefs).mean()
                else:
                    ent_loss = ent.mean() * cfg.PPO.ENTROPY_COEF

                self.optimizer.zero_grad()
                loss = val_loss * cfg.PPO.VALUE_COEF + pi_loss - ent_loss
                loss.backward()

                norm = nn.utils.clip_grad_norm_(self.actor_critic.parameters(), cfg.PPO.MAX_GRAD_NORM)
                std = float(pi.stddev.detach().mean().cpu())

                self.log_metric({
                    "approx_kl": approx_kl,
                    "pi_loss": pi_loss.item(),
                    "val_loss": val_loss.item(),
                    "clip_frac": clip_frac,
                    "std": float(std),
                    "surr1": surr1.mean().item(),
                    "surr2": surr2.mean().item(),
                    "ratio": ratio.mean().item(),
                    "grad_norm": norm.item()
                }, self.env_steps_done(cur_iter))
                self.optimizer.step()
                optimizer_steps += 1

                # Optionally, you can log weight and gradient histograms
                if cfg.SAVE_HIST_WEIGHTS:
                    for name, weight in self.actor_critic.named_parameters():
                        self.log_metric({f"weights/{name}": wandb.Histogram(weight.cpu().detach().numpy())
                                         } if self.logger_backend == "wandb" else {f"weights/{name}": weight.cpu().detach().numpy()}, self.env_steps_done(cur_iter))
                        if weight.grad is not None:
                            self.log_metric({f"gradients/{name}": wandb.Histogram(weight.grad.cpu().detach().numpy())
                                             } if self.logger_backend == "wandb" else {f"gradients/{name}": weight.grad.cpu().detach().numpy()}, self.env_steps_done(cur_iter))

        self.log_metric({
            "PPO/optimizer_steps": optimizer_steps,
            "PPO/kl_early_stop": 0,
        }, self.env_steps_done(cur_iter))
        if optimizer_steps == 0:
            raise RuntimeError(
                f"PPO iteration {cur_iter} completed zero optimizer steps: "
                "no minibatches were optimized. Check PPO.EPOCHS, rollout size, "
                "PPO.BATCH_SIZE, and the buffer sampler."
            )
        return optimizer_steps

    def _advance_pickplace_curriculum(self, cur_iter, env_step):
        """Check PickPlace success rate and advance curriculum stage if threshold met."""
        import json

        stage_file = os.path.join(cfg.OUT_DIR, "curriculum_stage.json")

        # Load current stage
        current_stage = cfg.ROBOSUITE.PICKPLACE_CURRICULUM_STAGE
        if os.path.exists(stage_file):
            try:
                with open(stage_file, "r") as f:
                    data = json.load(f)
                current_stage = data.get("current_stage", current_stage)
            except (json.JSONDecodeError, IOError):
                pass

        if current_stage >= 3:
            return  # Already at final stage

        # Collect PickPlace success rates across all robot-task combos
        pickplace_srs = []
        for task_name, stats in self.train_meter.per_task_stats.items():
            if "PickPlace" in task_name and stats["success_rate"]:
                window = cfg.ROBOSUITE.PICKPLACE_CURRICULUM_WINDOW
                recent = stats["success_rate"][-window:]
                if recent:
                    pickplace_srs.append(np.mean(recent))

        if not pickplace_srs:
            return

        avg_sr = np.mean(pickplace_srs)

        # Check advancement thresholds
        min_iters = cfg.ROBOSUITE.PICKPLACE_CURRICULUM_MIN_ITERS
        threshold = (cfg.ROBOSUITE.PICKPLACE_S1_THRESHOLD if current_stage == 1
                     else cfg.ROBOSUITE.PICKPLACE_S2_THRESHOLD)

        if cur_iter >= min_iters and avg_sr >= threshold:
            new_stage = current_stage + 1
            print(f"\n[CURRICULUM] Advancing PickPlace: Stage {current_stage} -> {new_stage} "
                  f"(SR={avg_sr:.3f} >= {threshold}, iter={cur_iter})\n")
            self.log_metric({"Curriculum/PickPlace_Stage": new_stage}, env_step)
            stage_data = {
                "current_stage": new_stage,
                "advanced_at_iter": cur_iter,
                "advanced_at_env_step": env_step,
                "success_rate_at_advance": float(avg_sr),
            }
            with open(stage_file, "w") as f:
                json.dump(stage_data, f, indent=2)
        else:
            # Write current state for SubprocVecEnv workers to read
            stage_data = {
                "current_stage": current_stage,
                "advanced_at_iter": None,
            }
            if not os.path.exists(stage_file):
                with open(stage_file, "w") as f:
                    json.dump(stage_data, f, indent=2)

            # Log current stage
            self.log_metric({"Curriculum/PickPlace_Stage": current_stage}, env_step)

    def save_model(self, cur_iter, path=None):
        if not path:
            path = os.path.join(cfg.OUT_DIR, self.file_prefix + ".pt")
        torch.save([self.actor_critic, get_ob_rms(self.envs)], path)
        checkpoint_path = os.path.join(cfg.OUT_DIR, f"checkpoint_{cur_iter}.pt")
        torch.save([self.actor_critic, get_ob_rms(self.envs)], checkpoint_path)
        # if self.logger_backend == "wandb":
        #     artifact = wandb.Artifact(
        #         f"{cfg.ENV_NAME}-{cfg.ROBOSUITE.TASK_TYPE}-ST-{os.path.basename(cfg.OUT_DIR)}-run",
        #         type="model"
        #     )
        #     artifact.add_dir(cfg.OUT_DIR)
        #     wandb.log_artifact(artifact)

    def _log_stats(self, cur_iter):
        self._log_fps(cur_iter)
        self.train_meter.log_stats()
        # Success histograms (per-morphology and overall)
        overall = []
        for name, m in self.train_meter.agent_meters.items():
            if m.success_history:
                data = np.array(m.success_history, dtype=int)
                overall.extend(data.tolist())
                if self.logger_backend == "wandb":
                    wandb.log(
                        {f"{name}/Success_Histogram": wandb.Histogram(data)},
                        step=self.env_steps_done(cur_iter),
                        )
                else:
                    try:
                        # TensorBoard
                        self.logger.add_histogram(
                            f"Agent/{name}/Success_Histogram",
                            data,
                            global_step=self.env_steps_done(cur_iter),
                            )
                    except TypeError:
                        # it passes a dtype= kwarg into np.greater, which newer NumPy versions no longer accept
                        print("[PPO] Failed to log histogram to TensorBoard due to TypeError.")
                        pass
        if overall:
            overall = np.array(overall, dtype=int)
            if self.logger_backend == "wandb":
                wandb.log(
                    {"Overall/Success_Histogram": wandb.Histogram(overall)},
                    step=self.env_steps_done(cur_iter),
                    )
            else:
                try:
                    self.logger.add_histogram(
                        "Overall/Success_Histogram",
                        overall,
                        global_step=self.env_steps_done(cur_iter),
                    )
                except TypeError:
                    # it passes a dtype= kwarg into np.greater, which newer NumPy versions no longer accept
                    print("[PPO] Failed to log histogram to TensorBoard due to TypeError.")
                    pass

        for task_name, stats_dict in self.train_meter.per_task_stats.items():
            # This requires access to raw success history for tasks, which TrainMeter doesn't store currently.
            # It only stores the *mean* success rate over time.
            # To get a histogram, we would need to store `AgentMeter.success_history`
            # and then aggregate that per-task here. For now, we only have the mean to log.
            if stats_dict["success_rate"]:
                if self.logger_backend == "wandb":
                    # Log the mean as a scalar, not a histogram, as raw data isn't here.
                    wandb.log({f"Task_Metrics/{task_name}/Mean_Success_Rate": stats_dict["success_rate"][-1]}, 
                              step=self.env_steps_done(cur_iter))
                else:
                    self.logger.add_scalar(f"Task_Metrics/{task_name}/Mean_Success_Rate", stats_dict["success_rate"][-1], global_step=self.env_steps_done(cur_iter)) 
                                           
    def _log_fps(self, cur_iter, log=True):
        env_steps = self.env_steps_done(cur_iter)
        end = time.time()
        self.fps = int(env_steps / (end - self.start))
        if log:
            print("Updates {}, num timesteps {}, FPS {}".format(cur_iter, env_steps, self.fps))

    def env_steps_done(self, cur_iter):
        return (cur_iter + 1) * cfg.PPO.NUM_ENVS * cfg.PPO.TIMESTEPS

    def save_rewards(self, path=None, hparams=None):
        if not path:
            file_name = "{}_results.json".format(self.file_prefix)
            path = os.path.join(cfg.OUT_DIR, file_name)

        self._log_fps(cfg.PPO.MAX_ITERS - 1, log=False)
        stats = self.train_meter.get_stats()
        stats["fps"] = self.fps
        fu.save_json(stats, path)

        if hparams:
            hparams_to_save = {k: v for k, v in hparams.items() if not isinstance(v, list)}
            final_env_reward = np.mean(stats["__env__"]["reward"]["reward"][-100:])
            wandb.config.update(hparams_to_save) if self.logger_backend == "wandb" else None
            self.log_metric({"final_reward": final_env_reward}, self.env_steps_done(cfg.PPO.MAX_ITERS - 1))

    def save_video(self, save_dir, xml=None):
        env = make_vec_envs(training=False, norm_rew=False, save_video=True, xml_file=xml)
        set_ob_rms(env, get_ob_rms(self.envs))
        env = VecVideoRecorder(
            env,
            save_dir,
            record_video_trigger=lambda x: x == 0,
            video_length=cfg.PPO.VIDEO_LENGTH,
            file_prefix=xml,
        )
        obs = env.reset()
        returns = []
        episode_count = 0
        for t in range(cfg.PPO.VIDEO_LENGTH + 1):
            _, act, _, _, _ = self.agent.act(obs)
            obs, _, _, infos = env.step(act)
            if 'episode' in infos[0]:
                print(infos[0]['episode']['r'])
                returns.append(infos[0]['episode']['r'])
                episode_count += 1
                if episode_count == 5:
                    break
        env.close()
        avg_return = int(np.array(returns).mean())
        os.remove(os.path.join(save_dir, f"{xml}_video.meta.json"))
        os.rename(os.path.join(save_dir, f"{xml}_video.mp4"),
                  os.path.join(save_dir, f"{xml}_video_{avg_return}.mp4"))
        video_path = os.path.join(save_dir, f"{xml}_video_{avg_return}.mp4")
        # If needed, log the video using the appropriate backend.
        # self.log_metric({"video": wandb.Video(video_path, fps=cfg.VIDEO.FPS, format="mp4")},
        #                 step=self.env_steps_done(0))
        return returns

    def save_sampled_agent_seq(self, cur_iter):
        if cfg.ENV_NAME == "Robosuite-v0":
            strategy = cfg.ENV.TASK_SAMPLING
            if strategy == "uniform_random_strategy":
                return

            pair_names = []
            for robot, task in zip(
                cfg.ROBOSUITE.TRAINING_MORPHOLOGIES,
                cfg.ROBOSUITE.ENV_NAMES,
            ):
                robot_names = robot if isinstance(robot, (list, tuple)) else [robot]
                pair_names.append("_".join(robot_names) + f"_{task}")

            meters_by_index = {}
            for name, pair_index in self.train_meter.morph_name2cfg_idx_map.items():
                if name in self.train_meter.agent_meters:
                    meters_by_index[int(pair_index)] = self.train_meter.agent_meters[name]

            probabilities, diagnostics = compute_pair_probabilities(
                strategy,
                len(pair_names),
                meters_by_index,
                horizon=int(cfg.ROBOSUITE.ENV_ARGS.horizon),
                probability_exponent=float(cfg.TASK_SAMPLING.PROB_ALPHA),
                warmup_episodes_per_pair=int(
                    cfg.TASK_SAMPLING.WARMUP_EPISODES_PER_PAIR
                ),
                uniform_mix=float(cfg.TASK_SAMPLING.UNIFORM_MIX),
                success_epsilon=float(cfg.TASK_SAMPLING.SUCCESS_EPSILON),
                max_weight_ratio=float(cfg.TASK_SAMPLING.MAX_WEIGHT_RATIO),
            )
            sampling_state = {
                "version": 1,
                "generation": int(cur_iter),
                "strategy": strategy,
                "pair_names": pair_names,
                "probabilities": probabilities.tolist(),
                "diagnostics": diagnostics,
            }
            path = os.path.join(cfg.OUT_DIR, "sampling.json")
            fu.save_json_atomic(sampling_state, path)

            metrics = {
                f"Sampling/Probability/{name}": float(probability)
                for name, probability in zip(pair_names, probabilities)
            }
            for name, episode_length in zip(
                pair_names, diagnostics.get("episode_length_ema", [])
            ):
                metrics[f"Sampling/EpisodeLengthEMA/{name}"] = float(
                    episode_length
                )
            for name, success_ema in zip(
                pair_names, diagnostics.get("success_ema", [])
            ):
                metrics[f"Sampling/SuccessEMA/{name}"] = float(success_ema)
            self.log_metric(metrics, self.env_steps_done(cur_iter))
            return

        num_agents = len(cfg.ENV.WALKERS)
        if num_agents <= 1:
            return
        if cfg.ENV.TASK_SAMPLING == "uniform_random_strategy":
            print("Using uniform random strategy for morph sampling.")
            ep_lens = [1000] * num_agents
        elif cfg.ENV.TASK_SAMPLING == "balanced_replay_buffer":
            print("Using balanced replay buffer strategy for morph sampling.")
            if cur_iter < 30:
                ep_lens = [1000] * num_agents
            else:
                if cfg.TASK_SAMPLING.AVG_TYPE == "ema":
                    ep_lens = [np.mean(self.train_meter.agent_meters[agent].ep_len_ema) for agent in cfg.ENV.WALKERS]
                elif cfg.TASK_SAMPLING.AVG_TYPE == "moving_window":
                    ep_lens = [np.mean(self.train_meter.agent_meters[agent].ep_len) for agent in cfg.ENV.WALKERS]
        probs = [1000.0 / l for l in ep_lens]
        probs = np.power(probs, cfg.TASK_SAMPLING.PROB_ALPHA)
        probs = [p / sum(probs) for p in probs]
        avg_ep_len = np.mean([np.mean(self.train_meter.agent_meters[agent].ep_len) for agent in cfg.ENV.WALKERS])
        if np.isnan(avg_ep_len):
            avg_ep_len = 100
        ep_per_env = cfg.PPO.TIMESTEPS / avg_ep_len
        size = int(ep_per_env * cfg.PPO.NUM_ENVS * 50)
        task_list = np.random.choice(range(0, num_agents), size=size, p=probs)
        task_list = [int(_) for _ in task_list]
        path = os.path.join(cfg.OUT_DIR, "sampling.json")
        fu.save_json(task_list, path)
