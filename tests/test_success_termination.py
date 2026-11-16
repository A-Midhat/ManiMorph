"""Termination contracts; native probes inject states, not learned behavior.

Run CPU-only: OMP_NUM_THREADS=1 NUMBA_DISABLE_JIT=1 WANDB_MODE=disabled
CUDA_VISIBLE_DEVICES='' venv/bin/python -m unittest discover -s tests
-p test_success_termination.py -v
"""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from gym.spaces import Box
from robosuite.environments.manipulation.wipe import Wipe

from metamorph.config import cfg
from metamorph.envs.robosuite_goal_tasks import Reach, Push
from metamorph.envs.wrappers.robosuite_wrappers import (
    ConsecutiveSuccessTracker, RobosuiteEnvWrapper,
)


def make_wrapper(task="Lift", success=False, done=False, horizon=20,
                 collision=False, joint_limit=False, reward=0.37):
    native = object.__new__(Wipe) if task == "Wipe" else SimpleNamespace()
    native.horizon = horizon
    native.timestep = 0
    native.ignore_done = False
    native.early_terminations = True
    native.sim = None
    native.robots = [SimpleNamespace(
        robot_model=object(), check_q_limits=Mock(return_value=joint_limit))]
    native.check_contact = Mock(return_value=collision)
    native._check_success = Mock(return_value=success)

    def step(action):
        native.timestep += 1
        return {}, reward, done, {"native_payload": 42}

    native.step = Mock(side_effect=step)
    native.reset = Mock(return_value={})
    wrapper = object.__new__(RobosuiteEnvWrapper)
    wrapper.env = native
    wrapper.env_name = task
    wrapper.action_space = Box(-1.0, 1.0, (1,), dtype=np.float32)
    wrapper.metadata = {}
    wrapper.metadata_per_robot = [{"robot_name": "Panda"}]
    wrapper._extract_robot_metadata = lambda: wrapper.metadata_per_robot
    wrapper._convert_observation = lambda obs: obs
    wrapper._success_tracker = ConsecutiveSuccessTracker(5)
    wrapper.reset()
    return wrapper


class TerminationContractTest(unittest.TestCase):
    def setUp(self):
        self.previous_cfg = cfg.clone()
        self.was_frozen = cfg.is_frozen()
        cfg.defrost()
        cfg.ROBOSUITE.TERMINATE_ON_SUCCESS = True
        cfg.ROBOSUITE.SUCCESS_HOLD_STEPS = 5
        cfg.ROBOSUITE.SUCCESS_TERMINATION_TASKS = ["Lift", "Door", "Wipe", "Reach", "Push"]

    def tearDown(self):
        cfg.defrost()
        cfg.clear()
        cfg.update(self.previous_cfg)
        if self.was_frozen:
            cfg.freeze()

    def step(self, wrapper):
        return wrapper.step(np.zeros(wrapper.action_space.shape, dtype=np.float32))

    def test_native_wipe_completion_is_confirmed_without_inventing_a_hold(self):
        for enabled in (True, False):
            with self.subTest(termination_enabled=enabled):
                cfg.ROBOSUITE.TERMINATE_ON_SUCCESS = enabled
                wrapper = make_wrapper("Wipe", success=True, done=True)
                _, reward, done, info = self.step(wrapper)
                self.assertTrue(done)
                self.assertEqual(reward, 0.37)
                self.assertTrue(info["success"])
                self.assertTrue(info["confirmed_success"])
                self.assertEqual(info["success_streak"], 1)
                self.assertEqual(info["success_confirmation"], "native_completion")
                self.assertEqual(info["terminal_reason"], "success")
                self.assertEqual(info["episode"]["max_success_streak"], 1)
                self.assertEqual(info["episode"]["first_success_step"], 1)
                self.assertTrue(info["episode"]["ever_confirmed_success"])
                self.assertEqual(info["native_payload"], 42)
                wrapper.env.step.assert_called_once()

    def test_wipe_safety_wins_over_completion_and_horizon(self):
        for enabled in (True, False):
            for collision, joint_limit in ((True, False), (False, True)):
                for success in (True, False):
                    with self.subTest(enabled=enabled, collision=collision, success=success):
                        cfg.ROBOSUITE.TERMINATE_ON_SUCCESS = enabled
                        wrapper = make_wrapper("Wipe", success=success, done=True,
                            horizon=1, collision=collision, joint_limit=joint_limit, reward=-2.5)
                        wrapper._success_tracker.streak = 4
                        _, reward, done, info = self.step(wrapper)
                        self.assertTrue(done)
                        self.assertEqual(reward, -2.5)
                        self.assertEqual(info["raw_success"], success)
                        self.assertFalse(info["success"])
                        self.assertFalse(info["confirmed_success"])
                        self.assertEqual(info["terminal_reason"], "failure")
                        self.assertEqual(info["episode"]["terminal_reason"], "failure")

    def test_nonabsorbing_tasks_need_five_consecutive_successes(self):
        for task in ("Lift", "Door", "Reach", "Push"):
            with self.subTest(task=task):
                wrapper = make_wrapper(task)
                for success in (True, True, False, True, True, True, True, True):
                    wrapper.env._check_success.return_value = success
                    _, _, done, info = self.step(wrapper)
                    self.assertEqual(done, wrapper._elapsed_steps == 8)
                self.assertEqual(info["success_streak"], 5)
                self.assertEqual(info["success_confirmation"], "consecutive")
                self.assertEqual(info["terminal_reason"], "success")
                wrapper.reset()
                self.assertEqual(wrapper._success_tracker.streak, 0)
                self.assertFalse(wrapper._episode_ever_confirmed_success)
                self.assertIsNone(wrapper._episode_first_success_step)

    def test_unknown_native_ending_is_not_success_or_horizon(self):
        wrapper = make_wrapper(success=True, done=True)
        wrapper._success_tracker.streak = 4
        _, _, done, info = self.step(wrapper)
        self.assertTrue(done)
        self.assertTrue(info["raw_success"])
        self.assertFalse(info["success"])
        self.assertFalse(info["confirmed_success"])
        self.assertEqual(info["terminal_reason"], "native_termination")

    def test_horizon_uses_native_clock_and_respects_ignore_done(self):
        for task in ("Wipe", "Lift"):
            wrapper = make_wrapper(task, done=True, horizon=1)
            _, _, _, info = self.step(wrapper)
            self.assertEqual(info["terminal_reason"], "horizon")
            wrapper.env.ignore_done = True
            _, _, _, info = self.step(wrapper)
            self.assertEqual(info["terminal_reason"], "native_termination")

    def test_wipe_early_termination_disabled_keeps_hold_contract(self):
        wrapper = make_wrapper("Wipe", success=True)
        wrapper.env.early_terminations = False
        for index in range(5):
            _, _, done, info = self.step(wrapper)
            self.assertEqual(done, index == 4)
        self.assertEqual(info["success_confirmation"], "consecutive")

    def test_unconfirmed_success_at_horizon_is_not_a_held_success(self):
        wrapper = make_wrapper(success=True, done=True, horizon=1)
        _, _, _, info = self.step(wrapper)
        self.assertFalse(info["confirmed_success"])
        self.assertFalse(info["success"])
        self.assertEqual(info["terminal_reason"], "horizon")

    def test_confirmed_success_on_horizon_keeps_native_reason(self):
        wrapper = make_wrapper(success=True, done=True, horizon=1)
        wrapper._success_tracker.streak = 4
        _, _, _, info = self.step(wrapper)
        self.assertTrue(info["success"])
        self.assertEqual(info["terminal_reason"], "success")
        self.assertEqual(info["native_terminal_reason"], "horizon")

    def test_disabled_or_unlisted_termination_does_not_end_on_hold(self):
        for enabled, tasks in ((False, ["Lift"]), (True, ["Wipe"])):
            cfg.ROBOSUITE.TERMINATE_ON_SUCCESS = enabled
            cfg.ROBOSUITE.SUCCESS_TERMINATION_TASKS = tasks
            wrapper = make_wrapper(success=True)
            for _ in range(5):
                _, _, done, info = self.step(wrapper)
                self.assertFalse(done)
            self.assertTrue(info["confirmed_success"])
            self.assertNotIn("terminal_reason", info)

    def test_goal_reward_source_and_wrapper_preserve_unit_interval(self):
        for task_class in (Reach, Push):
            for shaping in (False, True):
                for success in (False, True):
                    native = object.__new__(task_class)
                    native.reward_scale = 1.0
                    native.reward_shaping = shaping
                    native._check_success = lambda: success
                    native._distance = lambda: 0.1
                    native._on_table = lambda: True
                    native.cube_body_id = 0
                    native.goal_pos = np.array([0.1, 0.0, 0.8])
                    native.robots = [SimpleNamespace(eef_site_id=0)]
                    native.sim = SimpleNamespace(data=SimpleNamespace(
                        body_xpos=np.array([[0.0, 0.0, 0.8]]),
                        site_xpos=np.array([[-0.05, 0.0, 0.8]])))
                    reward = native.reward()
                    self.assertGreaterEqual(reward, 0.0)
                    self.assertLessEqual(reward, 1.0)
                    if success:
                        self.assertEqual(reward, 1.0)
                    wrapper = make_wrapper(task_class.__name__, reward=reward)
                    self.assertEqual(self.step(wrapper)[1], reward)

    def test_headless_native_wipe_reward_and_termination_source(self):
        # One real MuJoCo instance, four transitions; success/failures are
        # deliberately injected. This is not a policy rollout or feasibility test.
        cfg.MODEL.OBSERVATION_SCHEMA = "v2"
        wrapper = RobosuiteEnvWrapper("Wipe", ["Panda"], ["JOINT_VELOCITY"], 10,
            robosuite_args={"has_renderer": False, "has_offscreen_renderer": False,
                "use_camera_obs": False, "hard_reset": False, "reward_shaping": True,
                "reward_scale": 1.0})
        native = wrapper.env
        try:
            cases = ((True, False, False, "success"),
                     (True, True, False, "failure"),
                     (True, False, True, "failure"),
                     (False, False, False, "horizon"))
            for complete, collision, joint_limit, reason in cases:
                with self.subTest(reason=reason, joint_limit=joint_limit):
                    wrapper.reset()
                    native.wiped_markers = (list(native.model.mujoco_arena.markers)
                                            if complete else [])
                    if reason == "horizon":
                        native.timestep = native.horizon - 1
                        wrapper._elapsed_steps = native.timestep
                    rewards = []
                    original_reward = native.reward

                    def record_reward(action):
                        result = original_reward(action)
                        rewards.append(result)
                        return result

                    with patch.object(native, "check_contact", return_value=collision), \
                         patch.object(native.robots[0], "check_q_limits", return_value=joint_limit), \
                         patch.object(native, "reward", side_effect=record_reward):
                        _, reward, done, info = self.step(wrapper)
                    self.assertTrue(done)
                    self.assertEqual(rewards, [reward])
                    self.assertEqual(info["raw_reward"], reward)
                    self.assertEqual(info["terminal_reason"], reason)
                    self.assertEqual(info["confirmed_success"], reason == "success")
                    if reason == "failure":
                        self.assertAlmostEqual(reward, native.arm_limit_collision_penalty
                            * native.reward_scale * native.reward_normalization_factor)
        finally:
            wrapper.close()


if __name__ == "__main__":
    unittest.main()
