import unittest
from pathlib import Path

from metamorph.config import get_default_cfg
from metamorph.evaluation.generalization import (
    condition_environment_settings,
    expand_profile,
    load_protocol,
)


PROTOCOL_PATH = Path("configs/eval/generalization_v1.yaml")


class GeneralizationProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = load_protocol(PROTOCOL_PATH)

    def test_profile_counts_and_unique_ids(self):
        expected = {
            "core": 248,
            "paper": 310,
            "variation_full": 380,
            "dynamics_full": 255,
            "kinematics_smoke": 45,
        }
        for profile, count in expected.items():
            conditions = expand_profile(self.protocol, profile)
            self.assertEqual(len(conditions), count)
            self.assertEqual(
                len({condition.condition_id for condition in conditions}), count
            )

    def test_core_excludes_experimental_kinematics(self):
        conditions = expand_profile(self.protocol, "core")
        self.assertFalse(any(condition.experimental for condition in conditions))
        self.assertFalse(
            any("anchor_offset" in condition.parameter for condition in conditions)
        )

    def test_seen_variation_baselines_use_training_tasks(self):
        conditions = expand_profile(self.protocol, "core")
        baselines = {
            condition.case: condition.task
            for condition in conditions
            if condition.suite == "seen_object_variation"
            and condition.robot == "Panda"
            and condition.parameter == "nominal"
        }
        self.assertEqual(
            baselines,
            {"lift_cube": "Lift", "door": "Door", "wipe": "Wipe"},
        )

    def test_paper_has_ten_values_per_novel_object_attribute(self):
        conditions = expand_profile(self.protocol, "paper")
        for case in ("ball", "cylinder"):
            for parameter in (
                "object_scale_factor",
                "object_density_factor",
                "object_friction_factor",
            ):
                selected = [
                    condition
                    for condition in conditions
                    if condition.suite == "novel_object_sweep"
                    and condition.robot == "Panda"
                    and condition.case == case
                    and condition.parameter == parameter
                ]
                self.assertEqual(len(selected), 10)

    def test_wipe_variation_passes_complete_task_config(self):
        condition = next(
            condition
            for condition in expand_profile(self.protocol, "core")
            if condition.suite == "seen_object_variation"
            and condition.robot == "Panda"
            and condition.parameter == "wipe_coverage"
        )
        config = get_default_cfg()
        robosuite_args, runtime = condition_environment_settings(config, condition)
        self.assertFalse(runtime)
        self.assertEqual(robosuite_args["task_config"]["coverage_factor"], 0.3)
        self.assertIn("unit_wiped_reward", robosuite_args["task_config"])


if __name__ == "__main__":
    unittest.main()
