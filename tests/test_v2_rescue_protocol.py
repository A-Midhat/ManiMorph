import math
import tempfile
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from gym.utils import seeding

from metamorph.algos.ppo.model import ScaledBeta, TransformerModel
from metamorph.config import cfg
from metamorph.envs.wrappers.robosuite_wrappers import (
    ConsecutiveSuccessTracker,
    RobosuiteSampleWrapper,
)
from metamorph.utils import file as file_utils
from metamorph.utils.meter import AgentMeter
from metamorph.utils.task_sampling import (
    compute_pair_probabilities,
    validate_sampling_state,
)


class FakeMeter:
    def __init__(self, episode_count, episode_length, success_ema):
        self.ep_count = episode_count
        self.ep_len = deque([episode_length], maxlen=10)
        self.ep_len_ema = episode_length
        self.success_ema = success_ema


class ScaledBetaTest(unittest.TestCase):
    def test_samples_and_mean_are_bounded(self):
        distribution = ScaledBeta(torch.tensor([[2.0]]), torch.tensor([[2.0]]))
        samples = torch.cat([distribution.sample() for _ in range(1000)])
        self.assertTrue(torch.all(samples > -1.0))
        self.assertTrue(torch.all(samples < 1.0))
        torch.testing.assert_close(distribution.loc, torch.zeros(1, 1))

    def test_log_prob_includes_scale_jacobian(self):
        distribution = ScaledBeta(torch.tensor([[2.0]]), torch.tensor([[3.0]]))
        action = torch.tensor([[0.2]])
        unit_action = (action + 1.0) * 0.5
        expected = distribution.base_dist.log_prob(unit_action) - math.log(2.0)
        torch.testing.assert_close(distribution.log_prob(action), expected)


class FilmInitializationTest(unittest.TestCase):
    def test_linear_film_identity_initialization(self):
        model = object.__new__(TransformerModel)
        nn.Module.__init__(model)
        model.model_args = SimpleNamespace(
            USE_HN_TASK=True,
            FILM_IDENTITY_INIT=True,
            FILM_OUTPUT_ACTIVATION="linear",
        )
        model.d_model = 3
        model.hnet_t = nn.Sequential(
            nn.Linear(2, 4),
            nn.ReLU(),
            nn.Linear(4, 6),
        )

        model._maybe_identity_initialize_film()
        output = model.hnet_t(torch.randn(5, 2))
        torch.testing.assert_close(output[:, :3], torch.ones(5, 3))
        torch.testing.assert_close(output[:, 3:], torch.zeros(5, 3))


class SuccessTrackerTest(unittest.TestCase):
    def test_requires_consecutive_success(self):
        tracker = ConsecutiveSuccessTracker(3)
        self.assertFalse(tracker.update(True))
        self.assertFalse(tracker.update(False))
        self.assertFalse(tracker.update(True))
        self.assertFalse(tracker.update(True))
        self.assertTrue(tracker.update(True))
        tracker.reset()
        self.assertEqual(tracker.streak, 0)

    def test_a_transient_success_does_not_confirm(self):
        tracker = ConsecutiveSuccessTracker(5)
        for raw_success in (False, True, True, False, True, True, True, True):
            self.assertFalse(tracker.update(raw_success))

    def test_meter_separates_terminal_and_ever_success(self):
        meter = AgentMeter("Panda_Lift")
        meter.add_ep_info(
            [
                {
                    "name": "Panda_Lift",
                    "episode": {
                        "r": 12.0,
                        "l": 500,
                        "success": False,
                        "raw_success": False,
                        "confirmed_success": False,
                        "ever_success": True,
                        "ever_confirmed_success": True,
                        "first_success_step": 120,
                        "max_success_streak": 9,
                        "terminal_reason": "horizon",
                    },
                }
            ],
            cur_iter=4,
        )
        meter.update_mean()

        self.assertEqual(meter.mean_success[-1], 0.0)
        self.assertEqual(meter.mean_ever_success[-1], 1.0)
        self.assertEqual(meter.mean_ever_confirmed_success[-1], 1.0)
        self.assertEqual(meter.first_success_step_history[-1], 120)


class PairSamplingTest(unittest.TestCase):
    def _compute(self, strategy, meters, **overrides):
        kwargs = {
            "horizon": 500,
            "probability_exponent": 1.0,
            "warmup_episodes_per_pair": 10,
            "uniform_mix": 0.0,
            "success_epsilon": 0.05,
            "max_weight_ratio": 100.0,
        }
        kwargs.update(overrides)
        return compute_pair_probabilities(strategy, len(meters), meters, **kwargs)

    def test_warmup_is_uniform(self):
        meters = {
            0: FakeMeter(10, 100, 0.9),
            1: FakeMeter(9, 500, 0.1),
        }
        probabilities, diagnostics = self._compute("success_deficit", meters)
        np.testing.assert_allclose(probabilities, [0.5, 0.5])
        self.assertEqual(diagnostics["reason"], "warmup")

    def test_inverse_length_balances_expected_transition_exposure(self):
        meters = {
            0: FakeMeter(10, 100, 0.5),
            1: FakeMeter(10, 500, 0.5),
        }
        probabilities, _ = self._compute("episode_length_balanced", meters)
        exposure = probabilities * np.array([100.0, 500.0])
        np.testing.assert_allclose(exposure[0], exposure[1])

    def test_success_deficit_prioritizes_weak_pair_with_a_cap(self):
        meters = {
            0: FakeMeter(10, 500, 0.95),
            1: FakeMeter(10, 500, 0.05),
        }
        probabilities, diagnostics = self._compute(
            "success_deficit", meters, max_weight_ratio=4.0, uniform_mix=0.2
        )
        self.assertGreater(probabilities[1], probabilities[0])
        self.assertLessEqual(probabilities[1] / probabilities[0], 4.0)
        self.assertEqual(diagnostics["reason"], "success_deficit")

    def test_sampling_state_is_atomic_and_validated(self):
        state = {
            "generation": 3,
            "probabilities": [0.25, 0.75],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sampling.json"
            file_utils.save_json_atomic(state, path)
            loaded = file_utils.load_json(path)
        probabilities = validate_sampling_state(loaded, expected_pair_count=2)
        np.testing.assert_allclose(probabilities, [0.25, 0.75])

    def test_robosuite_worker_consumes_adaptive_state(self):
        previous_out_dir = cfg.OUT_DIR
        previous_strategy = cfg.ENV.TASK_SAMPLING
        was_frozen = cfg.is_frozen()
        try:
            with tempfile.TemporaryDirectory() as directory:
                cfg.defrost()
                cfg.OUT_DIR = directory
                cfg.ENV.TASK_SAMPLING = "success_deficit"
                cfg.freeze()

                state = {
                    "generation": 1,
                    "pair_names": ["Panda_Lift", "Jaco_Door"],
                    "probabilities": [0.0, 1.0],
                }
                file_utils.save_json_atomic(state, Path(directory) / "sampling.json")

                wrapper = object.__new__(RobosuiteSampleWrapper)
                wrapper.all_morphology_configs = [
                    {"robot_names": ["Panda"], "env_name": "Lift"},
                    {"robot_names": ["Jaco"], "env_name": "Door"},
                ]
                wrapper.worker_rank = 0
                wrapper.num_workers = 1
                wrapper._sampling_sequence = None
                wrapper._sequence_episode_idx = 0
                wrapper._sampling_probabilities = None
                wrapper._sampling_file_mtime_ns = None
                wrapper._sampling_generation = None
                wrapper.np_random, _ = seeding.np_random(7)

                self.assertEqual(wrapper._sample_morphology_index(), 1)
                self.assertEqual(wrapper._sampling_generation, 1)
        finally:
            cfg.defrost()
            cfg.OUT_DIR = previous_out_dir
            cfg.ENV.TASK_SAMPLING = previous_strategy
            if was_frozen:
                cfg.freeze()


if __name__ == "__main__":
    unittest.main()
