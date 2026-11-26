"""Expose a MorphBench Lynx-arm MuJoCo task as a RobosuiteEnvWrapper.

The node-centric observation and action wrappers read a small robosuite surface
(robot model names, joint lists, ``sim.model`` bindings, ``robot0_*`` obs keys);
this module provides that surface so every architecture runs on MorphBench
through the same tokenisation it uses on robosuite.
"""

import contextlib
import os
import sys
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
from gym.spaces import Box, Dict
from robosuite.utils.binding_utils import MjModel

from metamorph.config import cfg
from metamorph.envs.wrappers.robosuite_wrappers import RobosuiteEnvWrapper

MORPHBENCH_PREFIX = "MorphBench"
BASE_BODY = "lynx_base"
EEF_BODY = "ee_cylinder"
CONTROLLER_NAME = "JOINT_VELOCITY"
KINEMATIC = "kinematic_sampling"

TASKS = {
    "MorphBenchReach": {
        "config": "configs/sim_reach.yaml",
        "module": "lynx.rl.reach.env_sim_pd_limited",
        "class": "LynxReachSimPDLimitedEnv",
    },
}

# Built MorphBench envs, keyed by (task, morph). One cache per worker process:
# RobosuiteSampleWrapper rebuilds its stack on every reset, and building a Lynx
# MJCF plus its reachable-target set is far slower than an episode.
_LYNX_ENV_CACHE = {}


def is_morphbench_task(env_name: str) -> bool:
    return env_name.startswith(MORPHBENCH_PREFIX)


def morphbench_root() -> Path:
    root = Path(os.path.expandvars(cfg.MORPHBENCH.ROOT)).expanduser()
    if not (root / "lynx").is_dir():
        raise FileNotFoundError(
            f"MorphBench checkout not found at {root}; set MORPHBENCH.ROOT or $MORPHBENCH_ROOT"
        )
    return root


CANONICAL_NUM_JOINTS = 6


class _CanonicalObsLayout:
    """Pads the joint block of MorphBench's flat obs to six slots before reward and info.

    MorphBench's reach reward and info read the end-effector and target at fixed
    offsets that assume a six-joint arm, which is wrong for shorter morphologies.
    """

    def _canonical_obs(self, observation: np.ndarray) -> np.ndarray:
        n = self.num_joints
        pad = np.zeros(CANONICAL_NUM_JOINTS - n, dtype=observation.dtype)
        return np.concatenate([observation[:n], pad, observation[n:]])

    def _compute_reward(self, action, observation):
        return super()._compute_reward(action, self._canonical_obs(observation))

    def _get_info(self, current_action, observation):
        return super()._get_info(current_action, self._canonical_obs(observation))


def _import_lynx_env_class(task: str):
    root = str(morphbench_root())
    if root not in sys.path:
        sys.path.insert(0, root)
    spec = TASKS[task]
    module = __import__(spec["module"], fromlist=[spec["class"]])
    lynx_cls = getattr(module, spec["class"])
    return type(f"Canonical{spec['class']}", (_CanonicalObsLayout, lynx_cls), {})


def build_lynx_config(task: str, morph: str):
    """Task config from MorphBench with the morph's description and our run overrides."""
    from omegaconf import OmegaConf  # MorphBench-only dependency

    root = morphbench_root()
    morph_yaml = root / cfg.MORPHBENCH.MORPH_DIR / f"{morph}.yaml"
    if not morph_yaml.is_file():
        raise FileNotFoundError(f"Morphology yaml not found: {morph_yaml}")
    lynx_cfg = OmegaConf.merge(
        OmegaConf.load(root / TASKS[task]["config"]), OmegaConf.load(morph_yaml)
    )
    lynx_cfg.TrainConfig.render_mode = None
    lynx_cfg.TrainConfig.real_time_speed = False
    lynx_cfg.TrainConfig.vis_target_sphere = False
    # Kinematic targets are sampled after construction (see _sample_reachable_targets).
    lynx_cfg.TrainConfig.target_pos_sampling_method = (
        "fixed"
        if cfg.MORPHBENCH.TARGET_SAMPLING == KINEMATIC
        else cfg.MORPHBENCH.TARGET_SAMPLING
    )
    lynx_cfg.DomainRand.enable = False
    # The task config lists limits for all six canonical joints; MorphBench's
    # reset indexes them by active-joint order, so keep the first num_joints.
    num_joints = int(lynx_cfg.MorphConfig.robot_description_dict.num_joints)
    lynx_cfg.RLConfig.JOINT_LIMITS = list(lynx_cfg.RLConfig.JOINT_LIMITS)[:num_joints]
    return lynx_cfg


def _sample_reachable_targets(lynx_env, lynx_cfg) -> None:
    """Run MorphBench's reachable-target sampler on plain joint limits.

    Equivalent to constructing the env with kinematic sampling, without iterating
    OmegaConf lists inside the sampler's 10k-sample loop.
    """
    from lynx.rl.reach.utils import sample_kinematic_reachable_points
    from omegaconf import OmegaConf  # MorphBench-only dependency

    model, data, ee_site_id = lynx_env.robot.get_info()
    lynx_env.kinematic_reachable_points = sample_kinematic_reachable_points(
        model,
        data,
        ee_site_id,
        OmegaConf.to_container(lynx_cfg.RLConfig.JOINT_LIMITS),
        lynx_cfg.TrainConfig.kinematic_sampling_points,
        body_pos=lynx_env.body_pos,
    )
    lynx_env.target_pos_sampling_method = KINEMATIC


def get_lynx_env(task: str, morph: str):
    key = (task, morph)
    if key not in _LYNX_ENV_CACHE:
        env_cls = _import_lynx_env_class(task)
        lynx_cfg = build_lynx_config(task, morph)
        # MorphBench resolves its mesh assets relative to the repository root.
        with contextlib.chdir(morphbench_root()):
            lynx_env = env_cls(lynx_cfg)
        # The sim robot assumes six motors and warns on every read of a shorter arm.
        robot = lynx_env.robot
        robot._motor_ids = robot._motor_ids[: lynx_env.num_joints]
        if cfg.MORPHBENCH.TARGET_SAMPLING == KINEMATIC:
            _sample_reachable_targets(lynx_env, lynx_cfg)
        _LYNX_ENV_CACHE[key] = lynx_env
    return _LYNX_ENV_CACHE[key]


def _joint_names(m: mujoco.MjModel) -> list:
    return [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)]


class _LynxRobotShim:
    """The subset of a robosuite robot that the node-centric wrappers read."""

    def __init__(self, morph: str, joint_names: list):
        self.name = morph
        self.robot_joints = joint_names
        self.action_dim = len(joint_names)
        self.gripper = SimpleNamespace(joints=[], bodies=[])
        self.robot_model = SimpleNamespace(root_body=BASE_BODY, eef_name=EEF_BODY)


class MorphBenchEnvWrapper(RobosuiteEnvWrapper):
    """One MorphBench morphology on one MorphBench task, with robosuite-style obs keys.

    Actions are normalised to [-1, 1] per active joint and scaled to MorphBench's
    relative joint command range. Reward, termination and success are MorphBench's.
    """

    def __init__(self, env_name: str, robot_names, horizon=None, **_unused):
        if env_name not in TASKS:
            raise ValueError(
                f"Unknown MorphBench task {env_name}; known: {sorted(TASKS)}"
            )
        robot_names = (
            list(robot_names) if not isinstance(robot_names, str) else [robot_names]
        )
        if len(robot_names) != 1:
            raise ValueError(f"MorphBench tasks take one morphology, got {robot_names}")

        self.env_name = env_name
        self.morph = robot_names[0]
        self.robot_names = robot_names
        self.controller_names = [CONTROLLER_NAME]
        self.loaded_controller_names = [CONTROLLER_NAME]
        self.gripper_types = None
        self._robosuite_args = {}

        self.lynx = get_lynx_env(env_name, self.morph)
        m = self.lynx.model
        joint_names = _joint_names(m)
        if len(joint_names) != self.lynx.num_joints:
            raise RuntimeError(
                f"{self.morph}: model has {len(joint_names)} joints, env drives {self.lynx.num_joints}"
            )
        self._qvel_adr = np.array([m.jnt_dofadr[j] for j in range(m.njnt)])
        self._command_scale = np.asarray(self.lynx.action_space.high, dtype=np.float32)

        self.env = SimpleNamespace(robots=[_LynxRobotShim(self.morph, joint_names)])
        self.sim = SimpleNamespace(model=MjModel(m))
        self.num_robots = 1
        self.resolve_ancestor_nodes = True

        self.horizon = int(self.lynx.max_episode_steps)
        if horizon is not None and int(horizon) != self.horizon:
            raise ValueError(
                f"Horizon {horizon} differs from MorphBench's {self.horizon} for {env_name}"
            )
        self._max_episode_steps = self.horizon
        self._elapsed_steps = 0

        n = len(joint_names)
        self.action_space = Box(
            -np.ones(n, np.float32), np.ones(n, np.float32), dtype=np.float32
        )
        self.observation_space = self._build_observation_space(n)

        self.metadata_per_robot = self._extract_robot_metadata()
        self.action_dim_per_robot = [n]
        self.total_action_dim = n
        self.metadata["robots_metadata_list"] = self.metadata_per_robot
        self.closed = False

    @staticmethod
    def _build_observation_space(num_joints: int) -> Dict:
        inf = np.inf
        shapes = OrderedDict(
            [
                ("robot0_joint_pos_cos", num_joints),
                ("robot0_joint_pos_sin", num_joints),
                ("robot0_joint_vel", num_joints),
                ("robot0_eef_pos", 3),
                ("robot0_eef_quat", 4),
                ("target_pos", 3),
                ("eef_to_target_pos", 3),
                ("object-state", 6),
            ]
        )
        return Dict(
            OrderedDict(
                (k, Box(-inf, inf, (d,), np.float32)) for k, d in shapes.items()
            )
        )

    def _observation(self, lynx_obs: np.ndarray) -> OrderedDict:
        """Split MorphBench's flat ``[qpos, ee_pos, target_pos]`` obs into robosuite-style keys."""
        n = self.lynx.num_joints
        qpos = lynx_obs[:n]
        eef_pos = lynx_obs[n : n + 3]
        target_pos = lynx_obs[-3:]
        _, eef_quat = self.lynx.sensor.get_relative_pose()
        eef_to_target = target_pos - eef_pos
        obs = OrderedDict(
            [
                ("robot0_joint_pos_cos", np.cos(qpos)),
                ("robot0_joint_pos_sin", np.sin(qpos)),
                ("robot0_joint_vel", self.lynx.data.qvel[self._qvel_adr]),
                ("robot0_eef_pos", eef_pos),
                ("robot0_eef_quat", np.asarray(eef_quat)),
                ("target_pos", target_pos),
                ("eef_to_target_pos", eef_to_target),
                ("object-state", np.concatenate([target_pos, eef_to_target])),
            ]
        )
        obs = OrderedDict((k, np.asarray(v, dtype=np.float32)) for k, v in obs.items())
        obs["robots_metadata_list"] = self.metadata_per_robot
        return obs

    def _extract_robot_metadata(self) -> list:
        robot = self.env.robots[0]
        return [
            {
                "robot_name": robot.name,
                "num_arm_joints": len(robot.robot_joints),
                "num_gripper_joints": 0,
                "num_nodes": 1 + len(robot.robot_joints) + 1,
                "action_dim": robot.action_dim,
                "robot_joints": list(robot.robot_joints),
                "gripper_joints": [],
            }
        ]

    def reset(self, **kwargs):
        seed = kwargs.pop("seed", None)
        lynx_obs, _ = self.lynx.reset(seed=seed)
        self._elapsed_steps = 0
        return self._observation(lynx_obs)

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        lynx_obs, reward, terminated, truncated, lynx_info = self.lynx.step(
            action * self._command_scale
        )
        self._elapsed_steps += 1
        done = bool(terminated or truncated)
        success = bool(lynx_info["distance_to_target"] < self.lynx.distance_threshold)
        info = {
            "robot_names": [self.morph],
            "raw_reward": reward,
            "action": action,
            "task_name": self.env_name,
            "name": f"{self.morph}_{self.env_name}",
            "success": success,
            "distance_to_target": float(lynx_info["distance_to_target"]),
        }
        if done:
            info.setdefault("episode", {})
            info["episode"]["success"] = success
        return self._observation(lynx_obs), float(reward), done, info

    def seed(self, seed=None):
        self.action_space.seed(seed)
        return [seed]

    def close(self):
        # The Lynx env is cached for reuse by the next episode in this worker.
        self.closed = True

    def render(self, mode="human", **kwargs):
        raise NotImplementedError("Rendering MorphBench envs is not supported here")
