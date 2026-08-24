"""Execution helpers for deterministic ManiMorph generalization evaluation."""

from __future__ import annotations

import random
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from metamorph.algos.ppo.envs import (
    RecordEpisodeStatistics,
    TimeLimitMask,
    _build_inner_robosuite_stack,
    get_vec_normalize,
)
from metamorph.algos.ppo.model import Agent
from metamorph.envs.vec_env.dummy_vec_env import DummyVecEnv
from metamorph.envs.vec_env.pytorch_vec_env import VecPyTorch
from metamorph.envs.vec_env.subproc_vec_env import SubprocVecEnv
from metamorph.envs.vec_env.vec_normalize import VecNormalize
from metamorph.envs.vec_env.vec_video_recorder import VecVideoRecorder
from metamorph.evaluation.generalization import (
    EvalCondition,
    apply_runtime_perturbations,
    condition_environment_settings,
    validate_constructed_condition,
)


CONTROLLERS = {
    "osc": "OSC_POSE",
    "jnt": "JOINT_VELOCITY",
}


def load_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[torch.nn.Module, Any]:
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        loaded = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        loaded = torch.load(path, map_location=device)

    if not isinstance(loaded, (list, tuple)) or len(loaded) != 2:
        raise RuntimeError(
            "Expected checkpoint [actor_critic, observation_statistics]; "
            f"found {type(loaded).__name__}"
        )
    actor_critic, ob_rms = loaded
    if not isinstance(actor_critic, torch.nn.Module):
        raise RuntimeError(
            f"Checkpoint actor_critic is not an nn.Module: {type(actor_critic).__name__}"
        )
    actor_critic.to(device)
    actor_critic.eval()
    return actor_critic, ob_rms


def validate_controller(cfg: Any, controller_key: str) -> str:
    if controller_key not in CONTROLLERS:
        raise ValueError(f"Controller must be one of {sorted(CONTROLLERS)}")
    expected = CONTROLLERS[controller_key]
    configured = {str(value) for value in cfg.ROBOSUITE.CONTROLLERS}
    if configured != {expected}:
        raise RuntimeError(
            f"Checkpoint config controllers {sorted(configured)} do not match {expected}"
        )
    return expected


def apply_observation_statistics(env: Any, cfg: Any, ob_rms: Any) -> None:
    expected_keys = tuple(str(key) for key in cfg.MODEL.OBS_TO_NORM)
    vec_norm = get_vec_normalize(env)
    if not expected_keys:
        if vec_norm is not None:
            raise RuntimeError(
                "Unexpected VecNormalize wrapper for an unnormalized policy"
            )
        if ob_rms not in (None, {}):
            raise RuntimeError(
                "Checkpoint contains observation statistics, but its config disables normalization"
            )
        return

    if vec_norm is None:
        raise RuntimeError(
            "Policy config requires observation normalization, but no wrapper exists"
        )
    if not isinstance(ob_rms, Mapping):
        raise RuntimeError(
            "Policy config requires observation normalization, but checkpoint statistics are missing"
        )
    if set(ob_rms) != set(expected_keys):
        raise RuntimeError(
            f"Observation-stat keys {sorted(ob_rms)} do not match config "
            f"{sorted(expected_keys)}"
        )

    for key in expected_keys:
        expected_shape = np.asarray(vec_norm.ob_rms[key].mean).shape
        mean = np.asarray(ob_rms[key].mean)
        variance = np.asarray(ob_rms[key].var)
        if mean.shape != expected_shape or variance.shape != expected_shape:
            raise RuntimeError(
                f"Observation statistics for {key!r} have shapes "
                f"mean={mean.shape}, var={variance.shape}; expected {expected_shape}"
            )
        if not np.isfinite(mean).all() or not np.isfinite(variance).all():
            raise RuntimeError(f"Observation statistics for {key!r} are non-finite")
        if np.any(variance < 0):
            raise RuntimeError(f"Observation variance for {key!r} is negative")
    vec_norm.ob_rms = ob_rms


def training_task_id(cfg: Any, source_task: str, actor_critic: torch.nn.Module) -> int:
    tasks = sorted(set(str(task) for task in cfg.ROBOSUITE.ENV_NAMES))
    if source_task not in tasks:
        raise RuntimeError(
            f"Source task {source_task!r} is absent from training tasks {tasks}"
        )
    task_id = tasks.index(source_task)

    task_embeddings = [
        (name, module)
        for name, module in actor_critic.named_modules()
        if name.endswith("task_embed") and isinstance(module, torch.nn.Embedding)
    ]
    if int(cfg.MODEL.TASK_EMBED_DIM) > 0 and not task_embeddings:
        raise RuntimeError(
            "Config requires task embeddings, but checkpoint has no task_embed module"
        )
    for name, embedding in task_embeddings:
        if embedding.num_embeddings != len(tasks):
            raise RuntimeError(
                f"{name} has {embedding.num_embeddings} task embeddings; expected {len(tasks)}"
            )
        if task_id >= embedding.num_embeddings:
            raise RuntimeError(f"Task ID {task_id} is out of bounds for {name}")
    return task_id


def _env_factory(
    cfg: Any,
    condition: EvalCondition,
    controller_name: str,
    seed: int,
    rank: int,
    offscreen_renderer: bool,
):
    def build():
        worker_seed = seed + rank
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)
        robosuite_args, runtime = condition_environment_settings(cfg, condition)
        robosuite_args["has_renderer"] = False
        robosuite_args["has_offscreen_renderer"] = offscreen_renderer
        robosuite_args["use_camera_obs"] = False
        gripper = "WipingGripper" if condition.task == "Wipe" else "default"
        stack = _build_inner_robosuite_stack(
            {
                "env_name": condition.task,
                "robot_names": [condition.robot],
                "controller_names": [controller_name],
                "gripper_types": gripper,
                "horizon": int(cfg.ROBOSUITE.ENV_ARGS.horizon),
                "robosuite_args": robosuite_args,
            }
        )
        apply_runtime_perturbations(stack, runtime)
        validate_constructed_condition(stack, condition, robosuite_args)
        stack.seed(worker_seed)
        if hasattr(stack, "_max_episode_steps"):
            stack = TimeLimitMask(stack)
        return RecordEpisodeStatistics(stack)

    return build


def make_eval_vec_env(
    cfg: Any,
    condition: EvalCondition,
    controller_name: str,
    seed: int,
    num_envs: int,
    device: torch.device,
    video_dir: str | Path | None = None,
    video_prefix: str = "evaluation",
) -> Any:
    if num_envs < 1:
        raise ValueError("num_envs must be positive")
    env_fns = [
        _env_factory(
            cfg,
            condition,
            controller_name,
            seed,
            rank,
            offscreen_renderer=video_dir is not None,
        )
        for rank in range(num_envs)
    ]
    if num_envs == 1:
        vec_env = DummyVecEnv(env_fns)
    else:
        vec_env = SubprocVecEnv(env_fns, in_series=1, context="fork")

    if list(cfg.MODEL.OBS_TO_NORM):
        vec_env = VecNormalize(
            vec_env,
            gamma=cfg.PPO.GAMMA,
            training=False,
            ret=False,
            obs_to_norm=cfg.MODEL.OBS_TO_NORM,
        )
    vec_env = VecPyTorch(vec_env, device)
    if video_dir is not None:
        if num_envs != 1:
            raise ValueError("Video recording requires num_envs=1")
        vec_env = VecVideoRecorder(
            vec_env,
            str(video_dir),
            record_video_trigger=lambda _: False,
            file_prefix=video_prefix,
            video_length=int(cfg.ROBOSUITE.ENV_ARGS.horizon) + 1,
        )
    return vec_env


def close_eval_vec_env(env: Any) -> None:
    current = env
    raw_dummy = None
    while current is not None:
        if isinstance(current, DummyVecEnv):
            raw_dummy = current
            break
        current = getattr(current, "venv", None)
    try:
        env.close()
    finally:
        if raw_dummy is not None:
            for child in raw_dummy.envs:
                try:
                    child.close()
                except Exception:
                    pass


def evaluate_condition(
    cfg: Any,
    actor_critic: torch.nn.Module,
    ob_rms: Any,
    condition: EvalCondition,
    controller_name: str,
    episodes: int,
    num_envs: int,
    eval_seed: int,
    device: torch.device,
) -> dict[str, Any]:
    if episodes < 1:
        raise ValueError("episodes must be positive")
    if num_envs > episodes:
        raise ValueError("num_envs cannot exceed episodes")
    started = time.perf_counter()
    task_id = training_task_id(cfg, condition.source_task, actor_critic)
    env = make_eval_vec_env(
        cfg=cfg,
        condition=condition,
        controller_name=controller_name,
        seed=eval_seed,
        num_envs=num_envs,
        device=device,
    )
    apply_observation_statistics(env, cfg, ob_rms)
    agent = Agent(actor_critic)
    task_ids = torch.full((num_envs,), task_id, dtype=torch.long, device=device)
    returns: list[float] = []
    successes: list[bool] = []
    lengths: list[int] = []
    episodes_per_worker, workers_with_extra = divmod(episodes, num_envs)
    worker_quotas = [
        episodes_per_worker + int(rank < workers_with_extra) for rank in range(num_envs)
    ]
    worker_episode_counts = [0] * num_envs
    horizon = int(cfg.ROBOSUITE.ENV_ARGS.horizon)
    max_vector_steps = horizon * (max(worker_quotas) + 2)
    vector_steps = 0
    try:
        obs = env.reset()
        while len(returns) < episodes and vector_steps < max_vector_steps:
            _, actions, _, _, _ = agent.act(obs, unimal_ids=task_ids, compute_val=False)
            if not torch.isfinite(actions).all():
                raise RuntimeError(
                    f"Non-finite action for condition {condition.condition_id}"
                )
            obs, _, _, infos = env.step(actions)
            vector_steps += 1
            for rank, info in enumerate(infos):
                episode = info.get("episode")
                if episode is None:
                    continue
                if worker_episode_counts[rank] >= worker_quotas[rank]:
                    continue
                if "success" not in episode:
                    raise RuntimeError(
                        f"Terminal info has no success flag for {condition.condition_id}"
                    )
                returns.append(float(episode["r"]))
                successes.append(bool(episode["success"]))
                lengths.append(int(episode["l"]))
                worker_episode_counts[rank] += 1
                if len(returns) >= episodes:
                    break
    finally:
        close_eval_vec_env(env)

    if len(returns) != episodes:
        raise RuntimeError(
            f"Collected {len(returns)}/{episodes} episodes for {condition.condition_id} "
            f"within {max_vector_steps} vector steps"
        )

    elapsed = time.perf_counter() - started
    return {
        **condition.to_dict(),
        "task_id": task_id,
        "task_id_order": sorted(set(str(task) for task in cfg.ROBOSUITE.ENV_NAMES)),
        "episodes": episodes,
        "num_envs": num_envs,
        "eval_seed": eval_seed,
        "worker_seeds": [eval_seed + rank for rank in range(num_envs)],
        "worker_episode_quotas": worker_quotas,
        "worker_episode_counts": worker_episode_counts,
        "deterministic": bool(cfg.DETERMINISTIC),
        "mean_reward": float(np.mean(returns)),
        "std_reward": float(np.std(returns, ddof=1)) if episodes > 1 else 0.0,
        "success_rate": float(np.mean(successes)),
        "mean_episode_length": float(np.mean(lengths)),
        "episode_returns": returns,
        "episode_successes": successes,
        "episode_lengths": lengths,
        "vector_steps": vector_steps,
        "wall_seconds": elapsed,
    }


def render_successful_episode(
    cfg: Any,
    actor_critic: torch.nn.Module,
    ob_rms: Any,
    condition: EvalCondition,
    controller_name: str,
    video_dir: str | Path,
    attempts: int,
    video_seed: int,
    device: torch.device,
) -> dict[str, Any]:
    if attempts < 1:
        raise ValueError("attempts must be positive")
    output_dir = Path(video_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    task_id = training_task_id(cfg, condition.source_task, actor_critic)
    agent = Agent(actor_critic)
    task_ids = torch.tensor([task_id], dtype=torch.long, device=device)

    for attempt in range(attempts):
        seed = video_seed + attempt
        prefix = f"attempt_{attempt + 1:02d}_seed_{seed}"
        video_path = output_dir / f"{prefix}_video.mp4"
        metadata_path = output_dir / f"{prefix}_video.meta.json"
        env = make_eval_vec_env(
            cfg=cfg,
            condition=condition,
            controller_name=controller_name,
            seed=seed,
            num_envs=1,
            device=device,
            video_dir=output_dir,
            video_prefix=prefix,
        )
        apply_observation_statistics(env, cfg, ob_rms)
        terminal: dict[str, Any] | None = None
        try:
            obs = env.reset()
            for _ in range(int(cfg.ROBOSUITE.ENV_ARGS.horizon) + 1):
                _, actions, _, _, _ = agent.act(
                    obs, unimal_ids=task_ids, compute_val=False
                )
                if not torch.isfinite(actions).all():
                    raise RuntimeError(
                        f"Non-finite video action for {condition.condition_id}"
                    )
                obs, _, _, infos = env.step(actions)
                if "episode" in infos[0]:
                    terminal = infos[0]["episode"]
                    break
        finally:
            close_eval_vec_env(env)

        if terminal is None or "success" not in terminal:
            raise RuntimeError(
                f"Video rollout did not produce terminal success metadata: {condition.condition_id}"
            )
        if bool(terminal["success"]):
            if not video_path.is_file() or video_path.stat().st_size == 0:
                raise RuntimeError(
                    f"Successful rollout produced no video file: {video_path}"
                )
            import cv2

            capture = cv2.VideoCapture(str(video_path))
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_ok, first_frame = capture.read()
            capture.release()
            if not frame_ok or frame_count < 2:
                raise RuntimeError(f"Video is unreadable or empty: {video_path}")
            first_frame_std = float(np.std(first_frame))
            if first_frame_std < 1.0:
                raise RuntimeError(f"Video first frame is blank: {video_path}")
            return {
                **condition.to_dict(),
                "success": True,
                "reward": float(terminal["r"]),
                "episode_length": int(terminal["l"]),
                "attempt": attempt + 1,
                "video_seed": seed,
                "video_path": str(video_path),
                "video_frames": frame_count,
                "first_frame_std": first_frame_std,
            }
        video_path.unlink(missing_ok=True)
        metadata_path.unlink(missing_ok=True)

    return {
        **condition.to_dict(),
        "success": False,
        "attempts": attempts,
        "video_seed_start": video_seed,
        "video_path": None,
    }
