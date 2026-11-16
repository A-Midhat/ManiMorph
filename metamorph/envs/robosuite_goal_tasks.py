"""Grasp-free position reaching and planar pushing for the RoboSuite backend."""
import numpy as np

from robosuite.environments.manipulation.lift import Lift
from robosuite.environments.manipulation.single_arm_env import SingleArmEnv
from robosuite.models.arenas import TableArena
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import new_site
from robosuite.utils.observables import Observable, sensor


def goal_observables(env, observables):
    @sensor(modality="object")
    def goal_pos(cache):
        return env.goal_pos.copy()

    observables["goal_pos"] = Observable(
        name="goal_pos", sensor=goal_pos, sampling_rate=env.control_freq)
    return observables


class Reach(Lift):
    """Position-only reach; no grasp, contact or orientation requirement."""

    def __init__(self, success_distance=0.03, **kwargs):
        self.goal_pos = np.zeros(3)
        self.success_distance = float(success_distance)
        if not np.isfinite(self.success_distance) or self.success_distance <= 0:
            raise ValueError("success_distance must be positive")
        super().__init__(**kwargs)

    def _load_model(self):
        SingleArmEnv._load_model(self)
        self.robots[0].robot_model.set_base_xpos(
            self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0]))
        arena = TableArena(table_full_size=self.table_full_size,
                           table_friction=self.table_friction, table_offset=self.table_offset)
        arena.set_origin([0, 0, 0])
        arena.worldbody.append(new_site(name="reach_goal", pos=[0, 0, 1],
                                        size=[0.03], rgba=[0.1, 0.8, 0.3, 0.4]))
        self.model = ManipulationTask(mujoco_arena=arena,
            mujoco_robots=[robot.robot_model for robot in self.robots])

    def _setup_references(self):
        SingleArmEnv._setup_references(self)

    def _setup_observables(self):
        return goal_observables(self, SingleArmEnv._setup_observables(self))

    def _reset_internal(self):
        SingleArmEnv._reset_internal(self)
        # Shared table-centred workspace; feasibility must be evaluated per arm.
        if not self.deterministic_reset:
            self.goal_pos = np.asarray(self.table_offset) + np.random.uniform(
                [-0.15, -0.15, 0.10], [0.15, 0.15, 0.30])
        self.sim.model.site_pos[self.sim.model.site_name2id("reach_goal")] = self.goal_pos

    def _distance(self):
        return np.linalg.norm(self.goal_pos - self.sim.data.site_xpos[self.robots[0].eef_site_id])

    def _check_success(self):
        return bool(self._distance() < self.success_distance)

    def reward(self, action=None):
        reward = 1.0 if self._check_success() else (
            0.5 * (1.0 - np.tanh(10.0 * self._distance())) if self.reward_shaping else 0.0)
        return reward * (self.reward_scale if self.reward_scale is not None else 1.0)

    def visualize(self, vis_settings):
        SingleArmEnv.visualize(self, vis_settings)


class Push(Lift):
    """Push a cube to a planar goal while keeping it on the table."""

    def __init__(self, success_distance=0.03, **kwargs):
        self.goal_pos = np.zeros(3)
        self.success_distance = float(success_distance)
        if not np.isfinite(self.success_distance) or self.success_distance <= 0:
            raise ValueError("success_distance must be positive")
        # A fixed tool prevents the policy from replacing pushing with grasping.
        tool = kwargs.get('gripper_types', 'default')
        if isinstance(tool, (tuple, list)):
            tool = tool[0] if len(tool) == 1 else None
        if tool not in ('default', 'WipingGripper'):
            raise ValueError('Push requires the fixed WipingGripper tool')
        kwargs['gripper_types'] = 'WipingGripper'
        super().__init__(**kwargs)

    def _load_model(self):
        super()._load_model()
        self.model.worldbody.append(new_site(name="push_goal", pos=[0, 0, 1],
            size=[0.03, 0.003], type="cylinder", rgba=[0.1, 0.8, 0.3, 0.4]))

    def _setup_observables(self):
        return goal_observables(self, super()._setup_observables())

    def _reset_internal(self):
        super()._reset_internal()
        if not self.deterministic_reset:
            cube = self.sim.data.get_joint_qpos(self.cube.joints[0])[:3]
            angle = np.random.uniform(-np.pi, np.pi)
            distance = np.random.uniform(0.10, 0.18)
            self.goal_pos = cube + [distance * np.cos(angle), distance * np.sin(angle), 0]
        self.sim.model.site_pos[self.sim.model.site_name2id("push_goal")] = [
            *self.goal_pos[:2], self.table_offset[2] + 0.003]

    def _on_table(self):
        cube = self.sim.data.body_xpos[self.cube_body_id]
        half_height = self.sim.model.geom_size[self.sim.model.geom_name2id("cube_g0")][2]
        return bool(abs(cube[2] - (self.table_offset[2] + half_height)) < 0.02
                    and np.all(np.abs(cube[:2] - np.asarray(self.table_offset)[:2])
                               < np.asarray(self.table_full_size)[:2] / 2 - 0.03))

    def _check_success(self):
        cube = self.sim.data.body_xpos[self.cube_body_id]
        return bool(self._on_table() and np.linalg.norm(cube[:2] - self.goal_pos[:2])
                    < self.success_distance)

    def reward(self, action=None):
        if self._check_success():
            reward = 1.0
        elif self.reward_shaping and self._on_table():
            cube = self.sim.data.body_xpos[self.cube_body_id]
            ee = self.sim.data.site_xpos[self.robots[0].eef_site_id]
            direction = self.goal_pos[:2] - cube[:2]
            distance = np.linalg.norm(direction)
            approach = cube.copy()
            approach[:2] -= 0.05 * direction / max(distance, 1e-8)
            reward = (0.2 * (1 - np.tanh(10 * np.linalg.norm(ee - approach)))
                      + 0.5 * (1 - np.tanh(10 * distance)))
        else:
            reward = 0.0
        return reward * (self.reward_scale if self.reward_scale is not None else 1.0)
