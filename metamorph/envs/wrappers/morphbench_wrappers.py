"""MorphBench Lynx-arm tasks exposed through the RobosuiteEnvWrapper interface."""

import contextlib
import functools
import os
import sys
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
from gym.spaces import Box, Dict
from robosuite.utils.binding_utils import MjModel

from metamorph.config import cfg, get_list_cfg
from metamorph.envs.wrappers.robosuite_wrappers import RobosuiteEnvWrapper

MORPHBENCH_PREFIX = "MorphBench"
BASE_BODY = "lynx_base"
EEF_BODY = "ee_cylinder"
CONTROLLER_NAME = "JOINT_VELOCITY"
KINEMATIC = "kinematic_sampling"
CANONICAL_NUM_JOINTS = 6

ROBOT_OBS_DIMS = (
    ("robot0_joint_pos_cos", None),
    ("robot0_joint_pos_sin", None),
    ("robot0_joint_vel", None),
    ("robot0_eef_pos", 3),
    ("robot0_eef_quat", 4),
)


def _reach_object_values(lynx, eef_pos: np.ndarray, task_obs: np.ndarray) -> dict:
    """Reach target from MorphBench's ``[target_pos]`` task obs."""
    return {"target_pos": task_obs, "eef_to_target_pos": task_obs - eef_pos}


def _push_object_values(lynx, eef_pos: np.ndarray, task_obs: np.ndarray) -> dict:
    """Box and goal from MorphBench's ``[box_pos, box_quat (wxyz), goal_pos]`` task obs."""
    box_pos = task_obs[:3]
    return {
        "target_pos": box_pos,
        "target_quat": task_obs[3:7],
        "eef_to_target_pos": box_pos - eef_pos,
        "secondary_target_pos": task_obs[7:10],
        "eef_to_target_quat": lynx.target_quat,
    }


def _wipe_object_values(lynx, eef_pos: np.ndarray, task_obs: np.ndarray) -> dict:
    """Unwiped-marker centroid from MorphBench's ``[marker_xyz, wiped] * N, prev_action`` task obs."""
    markers = task_obs[: 4 * lynx.num_markers].reshape(lynx.num_markers, 4)
    wiped = markers[:, 3] > 0.5
    remaining = markers[~wiped, :3] if not wiped.all() else markers[:, :3]
    centroid = remaining.mean(axis=0)
    return {
        "target_pos": centroid,
        "eef_to_target_pos": centroid - eef_pos,
        "proportion_wiped": np.array([wiped.mean()]),
        "wipe_radius": np.array([lynx.WIPE_RADIUS]),
    }


# Per task:
# - object_obs: canonical object keys that RobosuiteNodeCentricObservation parses, in
#   ``object-state`` order. Push maps the box to the target slots (as the cube in Lift)
#   and the goal to the secondary slots; eef_to_target_quat carries the goal orientation.
#   Wipe fills the slots robosuite's Wipe uses (centroid of the remaining markers).
# - distance_key: info key with the task distance; None means |eef_to_target_pos|.
# - success_key: info key MorphBench sets on success; None means distance below threshold.
# - reach_fixes: MorphBench reach indexes its flat obs as six joints and samples kinematic
#   targets with six-row joint limits, so the adapter pads and trims for it.
# - set_reset_pose: wipe drives the arm home at reset by stepping physics until every
#   joint is within 2 deg, with no effective timeout, which can hang after an episode;
#   the adapter sets the pose directly, as MorphBench's push reset does.
# - train_overrides: TrainConfig replacements. Push follows MorphBench's IsaacLab task
#   (100-step episodes, no collision terms); the MuJoCo collision check counts the box
#   resting on the table and would end every episode at step 1.
TASKS = {
    "MorphBenchReach": {
        "config": "configs/sim_reach.yaml",
        "module": "lynx.rl.reach.env_sim_pd_limited",
        "class": "LynxReachSimPDLimitedEnv",
        "object_obs": (("target_pos", 3), ("eef_to_target_pos", 3)),
        "object_values": _reach_object_values,
        "distance_key": "distance_to_target",
        "success_key": None,
        "reach_fixes": True,
        "set_reset_pose": False,
        "train_overrides": {},
    },
    "MorphBenchPush": {
        "config": "configs/sim_push.yaml",
        "module": "lynx.rl.push.env_sim_pd_limited",
        "class": "LynxPushSimPDLimitedEnv",
        "object_obs": (
            ("target_pos", 3),
            ("target_quat", 4),
            ("eef_to_target_pos", 3),
            ("secondary_target_pos", 3),
            ("eef_to_target_quat", 4),
        ),
        "object_values": _push_object_values,
        "distance_key": "dist_box_target",
        "success_key": "success",
        "reach_fixes": False,
        "set_reset_pose": False,
        "train_overrides": {"collision_detection": False, "max_steps_per_episode": 100},
    },
    "MorphBenchWipe": {
        "config": "configs/sim_wipe.yaml",
        "module": "lynx.rl.wipe.env_sim",
        "class": "LynxWipeSimPDEnv",
        "object_obs": (
            ("target_pos", 3),
            ("eef_to_target_pos", 3),
            ("proportion_wiped", 1),
            ("wipe_radius", 1),
        ),
        "object_values": _wipe_object_values,
        "distance_key": None,
        "success_key": "success",
        "reach_fixes": False,
        "set_reset_pose": True,
        "train_overrides": {},
    },
}

# Built MorphBench envs, keyed by (task, morph). One cache per worker process:
# RobosuiteSampleWrapper rebuilds its stack on every reset, and building a Lynx
# MJCF plus its reachable-target set is far slower than an episode.
_LYNX_ENV_CACHE = {}
# NumPy global-RNG state MorphBench draws targets and box poses from. It is kept apart
# from the trainer's global stream, whose shuffles RobosuiteSampleWrapper relies on
# being identical across workers, and is seeded per worker through env.seed(seed + rank).
_LYNX_RNG = {"state": None}


def is_morphbench_task(env_name: str) -> bool:
    return env_name.startswith(MORPHBENCH_PREFIX)


def morphbench_root() -> Path:
    root = Path(os.path.expandvars(cfg.MORPHBENCH.ROOT)).expanduser()
    if not (root / "lynx").is_dir():
        raise FileNotFoundError(
            f"MorphBench checkout not found at {root}; set MORPHBENCH.ROOT or $MORPHBENCH_ROOT"
        )
    return root


class _CanonicalObsLayout:
    """Pads MorphBench's flat obs to the six-joint layout its reward and info indexing assume."""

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
    if not spec["reach_fixes"]:
        return lynx_cls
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
    lynx_cfg.DomainRand.enable = False
    for key, value in TASKS[task]["train_overrides"].items():
        lynx_cfg.TrainConfig[key] = value
    if not TASKS[task]["reach_fixes"]:
        return lynx_cfg
    # Kinematic targets are sampled after construction (see _sample_reachable_targets).
    lynx_cfg.TrainConfig.target_pos_sampling_method = (
        "fixed"
        if cfg.MORPHBENCH.TARGET_SAMPLING == KINEMATIC
        else cfg.MORPHBENCH.TARGET_SAMPLING
    )
    # The task config lists limits for all six canonical joints; MorphBench's
    # reset indexes them by active-joint order, so keep the first num_joints.
    num_joints = int(lynx_cfg.MorphConfig.robot_description_dict.num_joints)
    lynx_cfg.RLConfig.JOINT_LIMITS = list(lynx_cfg.RLConfig.JOINT_LIMITS)[:num_joints]
    return lynx_cfg


class _AttrDict(dict):
    """Plain-dict config with attribute access, avoiding OmegaConf overhead on every env step."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as err:
            raise AttributeError(name) from err


def _to_attr_dict(value):
    if isinstance(value, dict):
        return _AttrDict((k, _to_attr_dict(v)) for k, v in value.items())
    if isinstance(value, list):
        return [_to_attr_dict(v) for v in value]
    return value


def _sample_reachable_targets(lynx_env, lynx_cfg) -> None:
    """Runs MorphBench's reachable-target sampler on plain-list joint limits (same output, faster)."""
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


def seed_lynx_rng(seed: int) -> None:
    _LYNX_RNG["state"] = np.random.RandomState(seed).get_state()


@contextlib.contextmanager
def _lynx_rng():
    """Runs MorphBench code against its own global-RNG state, restoring the caller's afterwards."""
    if _LYNX_RNG["state"] is None:
        seed_lynx_rng(cfg.RNG_SEED)
    outer = np.random.get_state()
    np.random.set_state(_LYNX_RNG["state"])
    try:
        yield
    finally:
        _LYNX_RNG["state"] = np.random.get_state()
        np.random.set_state(outer)


def get_lynx_env(task: str, morph: str):
    key = (task, morph)
    if key not in _LYNX_ENV_CACHE:
        from omegaconf import OmegaConf  # MorphBench-only dependency

        env_cls = _import_lynx_env_class(task)
        lynx_cfg = build_lynx_config(task, morph)
        # MorphBench resolves its mesh assets relative to the repository root.
        with contextlib.chdir(morphbench_root()), _lynx_rng():
            lynx_env = env_cls(lynx_cfg)
        # The sim robot assumes six motors and warns on every read of a shorter arm.
        robot = lynx_env.robot
        robot._motor_ids = robot._motor_ids[: lynx_env.num_joints]
        if TASKS[task]["set_reset_pose"]:
            robot._move_and_wait_admin = functools.partial(_set_joint_pose, robot)
        lynx_env.verbose_collisions = False
        if TASKS[task]["reach_fixes"] and cfg.MORPHBENCH.TARGET_SAMPLING == KINEMATIC:
            with _lynx_rng():
                _sample_reachable_targets(lynx_env, lynx_cfg)
        lynx_env.cfg = _to_attr_dict(OmegaConf.to_container(lynx_cfg, resolve=True))
        _LYNX_ENV_CACHE[key] = lynx_env
    return _LYNX_ENV_CACHE[key]


def _set_joint_pose(robot, target_position_degrees) -> None:
    """Places the arm at the target with zero velocity and matching actuator targets."""
    target = np.radians(np.asarray(target_position_degrees, dtype=np.float64))
    robot.data.qpos[robot._controlled_joint_qpos_ids] = target
    robot.data.qvel[robot._controlled_joint_qvel_ids] = 0.0
    robot.data.ctrl[: len(target)] = target
    mujoco.mj_forward(robot.model, robot.data)


def _robot_joint_ids(m: mujoco.MjModel) -> np.ndarray:
    """Joint ids of the arm, excluding free joints of task objects such as the push box."""
    return np.flatnonzero(m.jnt_type != mujoco.mjtJoint.mjJNT_FREE)


class _LynxRobotShim:
    """The subset of a robosuite robot that the node-centric wrappers read."""

    def __init__(self, morph: str, joint_names: list):
        self.name = morph
        self.robot_joints = joint_names
        self.action_dim = len(joint_names)
        self.gripper = SimpleNamespace(joints=[], bodies=[])
        self.robot_model = SimpleNamespace(root_body=BASE_BODY, eef_name=EEF_BODY)


class MorphBenchEnvWrapper(RobosuiteEnvWrapper):
    """One MorphBench morphology and task with robosuite-style obs keys and [-1, 1] joint actions."""

    def __init__(self, env_name: str, robot_names):
        if env_name not in TASKS:
            raise ValueError(
                f"Unknown MorphBench task {env_name}; known: {sorted(TASKS)}"
            )
        robot_names = get_list_cfg(robot_names)
        if len(robot_names) != 1:
            raise ValueError(f"MorphBench tasks take one morphology, got {robot_names}")

        self.env_name = env_name
        self.morph = robot_names[0]
        self.controller_names = [CONTROLLER_NAME]
        self.loaded_controller_names = [CONTROLLER_NAME]

        self.lynx = get_lynx_env(env_name, self.morph)
        m = self.lynx.model
        joint_ids = _robot_joint_ids(m)
        joint_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joint_ids]
        if len(joint_names) != self.lynx.num_joints:
            raise RuntimeError(
                f"{self.morph}: model has {len(joint_names)} arm joints, env drives {self.lynx.num_joints}"
            )
        self._qvel_adr = m.jnt_dofadr[joint_ids]
        self._task = TASKS[env_name]
        object_obs = self._task["object_obs"]
        self._obs_dims = ROBOT_OBS_DIMS + object_obs + (
            ("object-state", sum(dim for _, dim in object_obs)),
        )
        self._command_scale = np.asarray(self.lynx.action_space.high, dtype=np.float32)

        self.env = SimpleNamespace(robots=[_LynxRobotShim(self.morph, joint_names)])
        self.sim = SimpleNamespace(model=MjModel(m))
        self.num_robots = 1
        self.horizon = self._max_episode_steps = int(self.lynx.max_episode_steps)
        self._elapsed_steps = 0

        n = len(joint_names)
        self.action_space = Box(-1.0, 1.0, (n,), np.float32)
        self.observation_space = Dict(
            OrderedDict(
                (key, Box(-np.inf, np.inf, (n if dim is None else dim,), np.float32))
                for key, dim in self._obs_dims
            )
        )
        self.metadata_per_robot = self._extract_robot_metadata()
        self.action_dim_per_robot = [md["action_dim"] for md in self.metadata_per_robot]
        self.total_action_dim = sum(self.action_dim_per_robot)
        self.metadata["robots_metadata_list"] = self.metadata_per_robot
        self.closed = False

    def _observation(self, lynx_obs: np.ndarray) -> OrderedDict:
        """Split MorphBench's flat ``[qpos, ee_pos, task...]`` obs into robosuite-style keys."""
        n = self.lynx.num_joints
        qpos, eef_pos = lynx_obs[:n], lynx_obs[n : n + 3]
        _, eef_quat = self.lynx.sensor.get_relative_pose()
        object_values = self._task["object_values"](self.lynx, eef_pos, lynx_obs[n + 3 :])
        object_values["object-state"] = np.concatenate(
            [object_values[key] for key, _ in self._task["object_obs"]]
        )
        values = {
            "robot0_joint_pos_cos": np.cos(qpos),
            "robot0_joint_pos_sin": np.sin(qpos),
            "robot0_joint_vel": self.lynx.data.qvel[self._qvel_adr],
            "robot0_eef_pos": eef_pos,
            "robot0_eef_quat": eef_quat,
            **object_values,
        }
        obs = OrderedDict(
            (k, np.asarray(values[k], dtype=np.float32)) for k, _ in self._obs_dims
        )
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

    def seed(self, seed=None):
        if seed is not None:
            seed_lynx_rng(seed)
        self.action_space.seed(seed)
        return [seed]

    def reset(self, **kwargs):
        seed = kwargs.pop("seed", None)
        with _lynx_rng():
            # Wipe places markers with the env's gymnasium RNG; seeding it from the
            # private stream keeps every task reproducible per worker.
            if seed is None:
                seed = int(np.random.randint(2**31 - 1))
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
        obs = self._observation(lynx_obs)
        distance_key = self._task["distance_key"]
        if distance_key is None:
            distance = float(np.linalg.norm(obs["eef_to_target_pos"]))
        else:
            distance = float(lynx_info[distance_key])
        success_key = self._task["success_key"]
        if success_key is None:
            success = distance < self.lynx.distance_threshold
        else:
            success = bool(lynx_info[success_key])
        info = {
            "robot_names": [self.morph],
            "raw_reward": reward,
            "action": action,
            "task_name": self.env_name,
            "name": f"{self.morph}_{self.env_name}",
            "success": success,
            "distance_to_target": distance,
        }
        if done:
            info.setdefault("episode", {})
            info["episode"]["success"] = success
        return obs, float(reward), done, info

    def close(self):
        # The Lynx env is cached for reuse by the next episode in this worker.
        self.closed = True

    def render(self, mode="human", **kwargs):
        raise NotImplementedError("Rendering MorphBench envs is not supported here")
