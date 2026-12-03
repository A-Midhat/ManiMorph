"""Tests for VecNormalize return scaling, shared and per task."""

import gym
import numpy as np
import pytest

from metamorph.config import cfg
from metamorph.envs.vec_env.vec_normalize import VecNormalize

TASK_REWARDS = {"Push": 13.0, "Reach": -0.1}  # per step; push dwarfs reach as in MorphBench
EPISODE_STEPS = 50


class _FakeVecEnv:
    """Vectorised env whose envs return a fixed per-task reward with small noise."""

    def __init__(self, tasks, seed=0):
        self.tasks = tasks
        self.num_envs = len(tasks)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(1,))
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,))
        self.rng = np.random.default_rng(seed)
        self.t = 0

    def reset(self):
        return np.zeros((self.num_envs, 1))

    def step_async(self, actions):
        pass

    def step_wait(self):
        self.t += 1
        rews = np.array([TASK_REWARDS[t] for t in self.tasks]) * (1 + 0.1 * self.rng.standard_normal(self.num_envs))
        news = np.full(self.num_envs, self.t % EPISODE_STEPS == 0)
        infos = [{"task_name": t} for t in self.tasks]
        return np.zeros((self.num_envs, 1)), rews, news, infos


def _normalised_rewards(tasks, per_task, steps=20 * EPISODE_STEPS):
    """Run a VecNormalize over the fake env and return the last step's scaled rewards."""
    cfg.PPO.PER_TASK_RETURN_NORM = per_task
    try:
        venv = VecNormalize(_FakeVecEnv(tasks), ob=False, gamma=0.99)
        venv.reset()
        for _ in range(steps):
            _, rews, _, _ = venv.step_wait()
    finally:
        cfg.PPO.PER_TASK_RETURN_NORM = False
    return rews


def test_per_task_norm_keeps_small_reward_task_on_comparable_scale():
    tasks = ["Push", "Reach"] * 4
    shared = _normalised_rewards(tasks, per_task=False)
    per_task = _normalised_rewards(tasks, per_task=True)
    reach = np.array(tasks) == "Reach"
    shared_ratio = np.abs(shared[reach]).mean() / np.abs(shared[~reach]).mean()
    per_task_ratio = np.abs(per_task[reach]).mean() / np.abs(per_task[~reach]).mean()
    assert shared_ratio < 0.02
    assert per_task_ratio > 0.2


def test_per_task_norm_matches_shared_norm_for_one_task():
    tasks = ["Reach"] * 8
    np.testing.assert_array_equal(
        _normalised_rewards(tasks, per_task=False), _normalised_rewards(tasks, per_task=True)
    )


def test_per_task_norm_needs_task_name():
    cfg.PPO.PER_TASK_RETURN_NORM = True
    try:
        venv = VecNormalize(_FakeVecEnv(["Reach"]), ob=False)
        venv.venv.step_wait = lambda: (np.zeros((1, 1)), np.zeros(1), np.zeros(1, bool), [{}])
        with pytest.raises(KeyError):
            venv.step_wait()
    finally:
        cfg.PPO.PER_TASK_RETURN_NORM = False


def test_training_envs_scale_returns_per_task_without_observation_norm():
    from metamorph.algos.ppo.envs import wrap_vec_normalize

    saved = (list(cfg.MODEL.OBS_TO_NORM), cfg.PPO.PER_TASK_RETURN_NORM)
    cfg.MODEL.OBS_TO_NORM, cfg.PPO.PER_TASK_RETURN_NORM = [], True
    try:
        train = wrap_vec_normalize(_FakeVecEnv(["Push", "Reach"]), training=True, norm_rew=True)
        evaluation = wrap_vec_normalize(_FakeVecEnv(["Push", "Reach"]), training=False, norm_rew=False)
    finally:
        cfg.MODEL.OBS_TO_NORM, cfg.PPO.PER_TASK_RETURN_NORM = saved
    assert isinstance(train, VecNormalize) and train.per_task_ret and train.ob_rms is None
    assert not isinstance(evaluation, VecNormalize)


def test_training_envs_scale_returns_shared_without_per_task_or_observation_norm():
    from metamorph.algos.ppo.envs import wrap_vec_normalize

    saved = (list(cfg.MODEL.OBS_TO_NORM), cfg.PPO.PER_TASK_RETURN_NORM)
    cfg.MODEL.OBS_TO_NORM, cfg.PPO.PER_TASK_RETURN_NORM = [], False
    try:
        train = wrap_vec_normalize(_FakeVecEnv(["Push", "Reach"]), training=True, norm_rew=True)
        evaluation = wrap_vec_normalize(_FakeVecEnv(["Push", "Reach"]), training=False, norm_rew=True)
    finally:
        cfg.MODEL.OBS_TO_NORM, cfg.PPO.PER_TASK_RETURN_NORM = saved
    assert isinstance(train, VecNormalize) and train.ret_rms is not None and not train.per_task_ret
    assert not isinstance(evaluation, VecNormalize)
