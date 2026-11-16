import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from metamorph.config import cfg
from metamorph.envs.wrappers.robosuite_wrappers import (
    RobosuiteEnvWrapper,
    RobosuiteNodeCentricObservation,
)


class ObjectObservationTest(unittest.TestCase):
    def setUp(self):
        self.previous_cfg = cfg.clone()
        self.was_frozen = cfg.is_frozen()
        self.previous_metadata = RobosuiteEnvWrapper.metadata.copy()
        cfg.defrost()
        cfg.MODEL.ADD_OBJECT_NODE = True
        cfg.MODEL.OBJECT_POSE_IN_CONTEXT = True

    def tearDown(self):
        cfg.defrost()
        cfg.clear()
        cfg.update(self.previous_cfg)
        if self.was_frozen:
            cfg.freeze()
        RobosuiteEnvWrapper.metadata.clear()
        RobosuiteEnvWrapper.metadata.update(self.previous_metadata)

    def make_base(self, spec):
        native = SimpleNamespace(
            robots=[object()], horizon=500, sim=None,
            action_spec=(np.full(8, -1.0), np.full(8, 1.0)),
            observation_spec=lambda: spec,
        )
        with patch(
            "metamorph.envs.wrappers.robosuite_wrappers.robosuite.make",
            return_value=native,
        ), patch.object(
            RobosuiteEnvWrapper, "_extract_robot_metadata",
            return_value=[{"action_dim": 8}],
        ):
            return RobosuiteEnvWrapper(
                "Door", ["Panda"], ["JOINT_VELOCITY"], 500
            )

    def make_node(self, task):
        node = object.__new__(RobosuiteNodeCentricObservation)
        node._structure_initialized = True
        node.num_robots_instance = 0
        node.global_max_limbs = 11
        node.limb_obs_size = 24
        node.context_obs_size = 18
        node.node_proprio_global = np.zeros((11, 24), dtype=np.float32)
        node.node_context_global = np.zeros((11, 18), dtype=np.float32)
        node.base_env_ref = SimpleNamespace(env_name=task)
        # Geometry is controlled here; native MuJoCo is checked separately.
        node.model = SimpleNamespace(geom=lambda name: SimpleNamespace(id=0))
        node._get_geom_bounding_box = lambda model, geom_id: np.array([.1, .2, .3])
        node._define_feat_sets()
        return node

    def test_python_scalars_have_declared_vector_spaces(self):
        base = self.make_base({"hinge_qpos": .5, "handle_qpos": .2})
        for key in ("hinge_qpos", "handle_qpos"):
            self.assertIn(key, base.observation_space.spaces)
            self.assertEqual(base.observation_space[key].shape, (1,))
            self.assertEqual(base.observation_space[key].dtype, np.dtype("float32"))

    def test_scalar_conversion_matches_declared_shape(self):
        base = self.make_base({"hinge_qpos": np.array([0.0])})
        for value in (.5, np.float64(.5), np.array(.5), np.array([.5])):
            with self.subTest(value_type=type(value)):
                obs = base._convert_observation({"hinge_qpos": value})
                self.assertEqual(np.shape(obs["hinge_qpos"]), (1,))
                self.assertTrue(base.observation_space["hinge_qpos"].contains(obs["hinge_qpos"]))
                np.testing.assert_allclose(obs["hinge_qpos"], [.5])

    def test_door_angles_reach_the_object_node(self):
        spec = {"hinge_qpos": .5, "handle_qpos": .2,
                "handle_pos": np.array([1., 2., 3.]),
                "handle_to_eef_pos": np.array([.1, .2, .3]),
                "door_pos": np.array([4., 5., 6.]),
                "door_to_eef_pos": np.array([.4, .5, .6])}
        base = self.make_base(spec)
        node = self.make_node("Door")
        prop, _ = node._extract_feat_per_node(base._convert_observation(spec))
        np.testing.assert_allclose(prop[-1, 10:12], [.5, .2])

    def test_array_observations_keep_shape_and_values(self):
        spec = {"cube_pos": np.array([.1, .2, .3], dtype=np.float64),
                "object-state": np.arange(14, dtype=np.float32)}
        base = self.make_base(spec)
        obs = base._convert_observation(spec)
        for key in spec:
            self.assertEqual(obs[key].shape, spec[key].shape)
            self.assertEqual(obs[key].dtype, np.dtype("float32"))
            np.testing.assert_allclose(obs[key], spec[key])

    def test_pose_flag_changes_only_object_context_xyz(self):
        cases = {
            "Lift": {"cube_pos": np.array([.2, .3, .4]),
                     "cube_quat": np.array([0., 0., .6, .8]),
                     "gripper_to_cube_pos": np.array([.1, .2, .3])},
            "Door": {"handle_pos": np.array([.2, .3, .4]),
                     "handle_to_eef_pos": np.array([.1, .2, .3]),
                     "hinge_qpos": .5, "handle_qpos": .2,
                     "door_pos": np.array([.6, .7, .8]),
                     "door_to_eef_pos": np.array([.3, .2, .1])},
            "Wipe": {"wipe_centroid": np.array([.2, .3, .4]),
                     "gripper_to_wipe_centroid": np.array([.1, .2, .3]),
                     "proportion_wiped": .25, "wipe_radius": .15},
        }
        for task, obs in cases.items():
            with self.subTest(task=task):
                node = self.make_node(task)
                cfg.MODEL.OBJECT_POSE_IN_CONTEXT = True
                p_on, c_on = [a.copy() for a in node._extract_feat_per_node(obs)]
                cfg.MODEL.OBJECT_POSE_IN_CONTEXT = False
                p_off, c_off = node._extract_feat_per_node(obs)
                np.testing.assert_array_equal(p_on, p_off)
                expected = c_on.copy()
                expected[-1, 4:7] = 0
                np.testing.assert_array_equal(c_off, expected)
                np.testing.assert_array_equal(p_off[-1, :3], c_on[-1, 4:7])


if __name__ == "__main__":
    unittest.main()
