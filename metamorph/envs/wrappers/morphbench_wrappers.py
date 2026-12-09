"""MorphBench Lynx-arm tasks exposed through the RobosuiteEnvWrapper interface."""

import contextlib
import functools
import json
import os
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import gym
import mujoco
import numpy as np
from gym.spaces import Box, Dict
from robosuite.utils.binding_utils import MjModel

from metamorph.config import cfg, get_list_cfg
from metamorph.envs.wrappers.robosuite_wrappers import (
    OSC_HAND_DIMS,
    RobosuiteEnvWrapper,
)

MORPHBENCH_PREFIX = "MorphBench"
BASE_BODY = "lynx_base"
EEF_BODY = "ee_cylinder"
JOINT_CONTROLLER = "JOINT_VELOCITY"
CARTESIAN_CONTROLLER = "OSC_POSITION"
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


# Weights of MorphBench's IsaacLab push reward (push_env_cfg.PushGoalRewardsCfg, used by
# Lynx-Push-Cube-v0); action_rate and joint_vel step up after its curriculum's 10k env steps.
ISAAC_PUSH_WEIGHTS = {
    "ee_box_dist": -0.2,
    "ee_box_fine": 0.1,
    "box_target_dist": -0.3,
    "action_l2": -0.001,
    "success": 20.0,
    "undesired_contact": -5.0,
}
ISAAC_PUSH_CURRICULUM = {"action_rate": (-0.001, -0.1), "joint_vel": (-1e-4, -0.1)}
ISAAC_PUSH_CURRICULUM_STEPS = 10000
ISAAC_PUSH_FINE_STD = 0.05  # m
ISAAC_PUSH_CONTACT_FORCE = 1.0  # N
PUSH_SUCCESS_POS = 0.03  # m
PUSH_SUCCESS_ORI = np.radians(10.0)
# Env steps taken in this worker process, for the IsaacLab push curriculum.
_PUSH_STEPS = 0


def _push_contact_bodies(lynx) -> frozenset:
    """Ids of robot bodies whose contacts IsaacLab's push penalises: all but the end effector and its link."""
    if not hasattr(lynx, "_manimorph_contact_bodies"):
        model = lynx.model
        base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, BASE_BODY)
        eef = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, EEF_BODY)
        robot = set()
        for body in range(model.nbody):
            ancestor = body
            while ancestor not in (0, base):
                ancestor = model.body_parentid[ancestor]
            if ancestor == base:
                robot.add(body)
        lynx._manimorph_contact_bodies = frozenset(robot - {eef, model.body_parentid[eef]})
    return lynx._manimorph_contact_bodies


def _undesired_push_contact(lynx) -> bool:
    """True if a penalised robot body touches anything with more than 1 N."""
    model, data = lynx.model, lynx.data
    bodies = _push_contact_bodies(lynx)
    force = np.zeros(6)
    for i, contact in enumerate(data.contact[: data.ncon]):
        if model.geom_bodyid[contact.geom1] in bodies or model.geom_bodyid[contact.geom2] in bodies:
            mujoco.mj_contactForce(model, data, i, force)
            if np.linalg.norm(force[:3]) > ISAAC_PUSH_CONTACT_FORCE:
                return True
    return False


def isaac_push_reward(lynx, action: np.ndarray, prev_action: np.ndarray, terminated: bool) -> float:
    """MorphBench's IsaacLab push reward on the MuJoCo push env, plus its MuJoCo out-of-range penalty.

    The penalty stays because the MuJoCo scene has no floor below the table, where IsaacLab has one.
    """
    data = lynx.data
    box_pos = data.xpos[lynx._box_body_id]
    ee_box = float(np.linalg.norm(box_pos - data.site_xpos[lynx.robot.get_info()[2]]))
    box_target = float(np.linalg.norm(box_pos - lynx.target_pos))
    at_goal = (
        np.linalg.norm(box_pos[:2] - lynx.target_pos[:2]) < PUSH_SUCCESS_POS
        and lynx._orientation_error(data.xquat[lynx._box_body_id], lynx.target_quat) < PUSH_SUCCESS_ORI
    )
    late = _PUSH_STEPS > ISAAC_PUSH_CURRICULUM_STEPS
    action_rate_w, joint_vel_w = (ISAAC_PUSH_CURRICULUM[k][late] for k in ("action_rate", "joint_vel"))
    w = ISAAC_PUSH_WEIGHTS
    reward = (
        w["ee_box_dist"] * ee_box
        + w["ee_box_fine"] * (1.0 - np.tanh(ee_box / ISAAC_PUSH_FINE_STD))
        + w["box_target_dist"] * box_target
        + w["action_l2"] * float(np.sum(action**2))
        + action_rate_w * float(np.sum((action - prev_action) ** 2))
        + joint_vel_w * float(np.sum(data.qvel[lynx.robot._controlled_joint_qvel_ids] ** 2))
        + w["success"] * at_goal
        + w["undesired_contact"] * _undesired_push_contact(lynx)
    )
    if terminated:
        reward += lynx.reward_weights["termination"]
    return reward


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
def _scale_push_box(lynx_cfg, morph: str) -> None:
    """Applies MORPHBENCH.BOX_* scales to the box in a MorphBench push config."""
    push = lynx_cfg.MorphConfig.push_dict
    size = cfg.MORPHBENCH.BOX_SCALE
    for axis in ("x", "y", "z"):
        push[f"box_half_{axis}"] = float(push[f"box_half_{axis}"]) * size
    push.box_mass = float(push.box_mass) * size**3 * cfg.MORPHBENCH.BOX_DENSITY_SCALE
    push.box_friction = float(push.box_friction) * cfg.MORPHBENCH.BOX_FRICTION_SCALE


def _perturb_wipe_board(lynx_cfg, morph: str) -> None:
    """Applies MORPHBENCH.WIPE_BOARDS_FILE, BOARD_* and NUM_MARKERS to the board in a MorphBench wipe config."""
    wipe = lynx_cfg.MorphConfig.wipe_dict
    wipe.board_friction = [float(wipe.board_friction[0]) * cfg.MORPHBENCH.BOARD_FRICTION_SCALE] + [
        float(x) for x in wipe.board_friction[1:]
    ]
    boards = cfg.MORPHBENCH.WIPE_BOARDS_FILE
    center = [float(x) for x in (_per_arm_file(boards)[morph] if boards else wipe.board_center_xyz)]
    wipe.board_center_xyz = center[:2] + [center[2] + cfg.MORPHBENCH.BOARD_HEIGHT_OFFSET]
    if cfg.MORPHBENCH.NUM_MARKERS > 0:
        wipe.num_markers = cfg.MORPHBENCH.NUM_MARKERS


def _object_perturbation() -> tuple:
    """The MORPHBENCH object-perturbation settings a built Lynx env depends on."""
    m = cfg.MORPHBENCH
    return (
        m.BOX_SCALE,
        m.BOX_DENSITY_SCALE,
        m.BOX_FRICTION_SCALE,
        m.BOARD_FRICTION_SCALE,
        m.BOARD_HEIGHT_OFFSET,
        m.NUM_MARKERS,
        m.WIPE_BOARDS_FILE,
    )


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
        "config_hook": None,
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
        "config_hook": _scale_push_box,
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
        "config_hook": _perturb_wipe_board,
    },
}

# Built MorphBench envs, keyed by (task, morph, object perturbation). One cache per worker process:
# RobosuiteSampleWrapper rebuilds its stack on every reset, and building a Lynx
# MJCF plus its reachable-target set is far slower than an episode.
_LYNX_ENV_CACHE = {}
# NumPy global-RNG state MorphBench draws targets and box poses from. It is kept apart
# from the trainer's global stream, whose shuffles RobosuiteSampleWrapper relies on
# being identical across workers, and is seeded per worker through env.seed(seed + rank).
_LYNX_RNG = {"state": None}
REPO_ROOT = Path(__file__).resolve().parents[3]
_PER_ARM_FILES = {}


def is_morphbench_task(env_name: str) -> bool:
    return env_name.startswith(MORPHBENCH_PREFIX)


def morphbench_root() -> Path:
    root = Path(os.path.expandvars(cfg.MORPHBENCH.ROOT)).expanduser()
    if not (root / "lynx").is_dir():
        raise FileNotFoundError(
            f"MorphBench checkout not found at {root}; set MORPHBENCH.ROOT or $MORPHBENCH_ROOT"
        )
    return root


def morphbench_commit() -> str:
    """Commit of the MorphBench checkout, from its COMMIT file or git."""
    root = morphbench_root()
    if (root / "COMMIT").is_file():
        return (root / "COMMIT").read_text().strip()
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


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


REACH_TABLE_JOINTS = ("joint3", "joint4", "joint5", "joint6")
REACH_TABLE_SAFE_DISTANCE = 0.15  # m above the table top, MorphBench's soft table margin


def table_joint_heights(lynx) -> np.ndarray:
    """Heights (m) of joints 3-6 above the table top, looked up as MorphBench's table check does."""
    m, d = lynx.model, lynx.data
    heights = []
    for name in REACH_TABLE_JOINTS:
        site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, name)
        if site != -1:
            heights.append(d.site_xpos[site][2])
            continue
        body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        if body != -1:
            heights.append(d.xpos[body][2])
    return np.array(heights) - float(lynx.body_pos[2])


def decreasing_table_cost(lynx) -> float:
    """Table cost summed over joints 3-6: 1 at or below the table, (1 - h / 0.15 m)^5 above it."""
    heights = table_joint_heights(lynx)
    above = np.clip(1.0 - heights / REACH_TABLE_SAFE_DISTANCE, 0.0, 1.0) ** 5
    return float(np.where(heights <= 0, 1.0, above).sum())


def _set_reach_table_penalty(lynx) -> None:
    """Applies MORPHBENCH.REACH_TABLE_PENALTY to a built MorphBench reach env."""
    mode = cfg.MORPHBENCH.REACH_TABLE_PENALTY
    if mode == "off":
        lynx.collision_detection = False
    elif mode == "decreasing":
        lynx._check_self_collision_totable_soft = functools.partial(decreasing_table_cost, lynx)
    elif mode != "morphbench":
        raise ValueError(f"Unknown MORPHBENCH.REACH_TABLE_PENALTY: {mode!r}")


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


def _morph_yaml(morph: str) -> Path:
    path = morphbench_root() / cfg.MORPHBENCH.MORPH_DIR / f"{morph}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Morphology yaml not found: {path}")
    return path


def morph_num_joints(morph: str) -> int:
    """Active joint count from the morphology yaml, without building the env."""
    from omegaconf import OmegaConf  # MorphBench-only dependency

    return int(OmegaConf.load(_morph_yaml(morph)).MorphConfig.robot_description_dict.num_joints)


def morph_max_limbs_joints(morphs: list) -> tuple:
    """Robosuite-style (limbs, joints) counts for the largest arm: base, one link per joint and the hand."""
    num_joints = max(morph_num_joints(m) for m in morphs)
    return num_joints + 2, num_joints + 1


def build_lynx_config(task: str, morph: str):
    """Task config from MorphBench with the morph's description and our run overrides."""
    from omegaconf import OmegaConf  # MorphBench-only dependency

    lynx_cfg = OmegaConf.merge(
        OmegaConf.load(morphbench_root() / TASKS[task]["config"]), OmegaConf.load(_morph_yaml(morph))
    )
    lynx_cfg.TrainConfig.render_mode = None
    lynx_cfg.TrainConfig.real_time_speed = False
    lynx_cfg.TrainConfig.vis_target_sphere = False
    lynx_cfg.DomainRand.enable = False
    for key, value in TASKS[task]["train_overrides"].items():
        lynx_cfg.TrainConfig[key] = value
    if TASKS[task]["config_hook"] is not None:
        TASKS[task]["config_hook"](lynx_cfg, morph)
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
    key = (task, morph, _object_perturbation(), cfg.MORPHBENCH.REACH_TABLE_PENALTY)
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
        if task == "MorphBenchReach":
            _set_reach_table_penalty(lynx_env)
        if TASKS[task]["reach_fixes"] and cfg.MORPHBENCH.TARGET_SAMPLING == KINEMATIC:
            with _lynx_rng():
                _sample_reachable_targets(lynx_env, lynx_cfg)
        lynx_env.cfg = _to_attr_dict(OmegaConf.to_container(lynx_cfg, resolve=True))
        _LYNX_ENV_CACHE[key] = lynx_env
    return _LYNX_ENV_CACHE[key]


def _lynx_ik(lynx):
    """MorphBench's end-effector IK (lynx.robots.ik, MorphBench PR #5) for one cached Lynx env."""
    if not hasattr(lynx, "_manimorph_ik"):
        from lynx.robots.ik import DifferentialIK, IKConfig  # MorphBench PR #5

        robot = lynx.robot
        model, data, site_id = robot.get_info()
        lynx._manimorph_ik = DifferentialIK(
            model,
            data,
            site_id,
            robot._controlled_joint_qpos_ids,
            robot._controlled_joint_qvel_ids,
            IKConfig(prioritise_position=True),
        )
    return lynx._manimorph_ik


class PositionIK:
    """Position-only damped-least-squares IK that keeps joint targets inside MorphBench's clips."""

    SCALE = 0.05  # m of tip motion per unit action
    DAMPING = 0.05

    def __init__(self, lynx, max_step: np.ndarray):
        robot = lynx.robot
        self.model, self.data, self.site_id = robot.get_info()
        self.qpos_ids = robot._controlled_joint_qpos_ids
        self.dof_ids = robot._controlled_joint_qvel_ids
        self.max_step = np.asarray(max_step, dtype=np.float64)
        n = len(self.qpos_ids)
        rl_cfg = lynx.cfg.RLConfig
        limits = np.radians(np.asarray(rl_cfg.JOINT_LIMITS[:n], dtype=np.float64) * lynx.cfg.TrainConfig.clip_action_scale)
        # Rows of A q <= b: each joint's upper and lower limit, then the joint-2/3 coupling.
        eye = np.eye(n)
        rows, bounds = [eye, -eye], [limits[:, 1], -limits[:, 0]]
        coupling = float(rl_cfg.COMBINED_JOINT_2_3_LIMIT)
        if coupling > 0 and n >= 3:
            diff = eye[1] - eye[2]
            rows.append(np.stack([diff, -diff]))
            bounds.append(np.radians([coupling, coupling]))
        self._a, self._b = np.vstack(rows), np.concatenate(bounds)
        self._jacp = np.zeros((3, self.model.nv))
        self.target = None

    def reset(self) -> None:
        self.target = self.data.qpos[self.qpos_ids].copy()

    def joint_delta(self, action: np.ndarray) -> np.ndarray:
        """Joint step (rad) toward an integrated target moved by DLS for a ``SCALE * action`` tip step."""
        mujoco.mj_jacSite(self.model, self.data, self._jacp, None, self.site_id)
        jac = self._jacp[:, self.dof_ids]
        dx = self.SCALE * np.asarray(action, dtype=np.float64)
        n = jac.shape[1]
        projector = np.eye(n)
        active = np.zeros(len(self._b), dtype=bool)
        # Clamp constraints the step would push further past, then re-solve in what is left.
        for _ in range(n):
            jp = jac @ projector
            dq = projector @ jp.T @ np.linalg.solve(jp @ jp.T + self.DAMPING**2 * np.eye(3), dx)
            violated = ~active & (self._a @ (self.target + dq) > self._b) & (self._a @ dq > 0)
            if not violated.any():
                break
            active |= violated
            blocked = self._a[active]
            projector = np.eye(n) - np.linalg.pinv(blocked) @ blocked
        q = self.data.qpos[self.qpos_ids]
        step = self.target + dq - q
        step /= max(1.0, np.max(np.abs(step) / self.max_step))
        self.target = q + step
        return step


class EquivalentAction:
    """Expresses an executed joint step in the other control space, on the padded policy-output layout."""

    def __init__(self, lynx, num_joints: int, command_scale: np.ndarray):
        width = cfg.MODEL.TRANSFORMER.DECODER_OUT_DIM
        if width < OSC_HAND_DIMS[CARTESIAN_CONTROLLER]:
            raise ValueError("PPO.CROSS_SPACE needs MODEL.TRANSFORMER.DECODER_OUT_DIM >= 3")
        self.size = cfg.MODEL.MAX_LIMBS * width
        # Node 0 is the base, nodes 1..n the joints (slot 0 each), node n+1 the hand (slots 0-2).
        self.joint_slots = (1 + np.arange(num_joints)) * width
        self.cartesian_slots = (num_joints + 1) * width + np.arange(OSC_HAND_DIMS[CARTESIAN_CONTROLLER])
        self.model, _, self.site_id = lynx.robot.get_info()
        self.dof_ids = lynx.robot._controlled_joint_qvel_ids
        self.data = mujoco.MjData(self.model)
        self._jacp = np.zeros((3, self.model.nv))
        self.command_scale = command_scale

    def jacobian(self, qpos: np.ndarray) -> np.ndarray:
        """Tip position Jacobian (3, n) at ``qpos``, computed on scratch data so the sim is untouched."""
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_jacSite(self.model, self.data, self._jacp, None, self.site_id)
        return self._jacp[:, self.dof_ids]

    def __call__(self, qpos: np.ndarray, command: np.ndarray, executed_cartesian: bool) -> np.ndarray:
        """Padded action with the other space's slots filled and NaN elsewhere; ``command`` is the joint step (rad)."""
        out = np.full(self.size, np.nan, dtype=np.float32)
        if executed_cartesian:
            out[self.joint_slots] = command / self.command_scale
        else:
            tip_step = self.jacobian(qpos) @ command / PositionIK.SCALE
            out[self.cartesian_slots] = np.clip(tip_step, -1.0, 1.0)
        return out


def _set_joint_pose(robot, target_position_degrees) -> None:
    """Places the arm at the target with zero velocity and matching actuator targets."""
    target = np.radians(np.asarray(target_position_degrees, dtype=np.float64))
    robot.data.qpos[robot._controlled_joint_qpos_ids] = target
    robot.data.qvel[robot._controlled_joint_qvel_ids] = 0.0
    robot.data.ctrl[: len(target)] = target
    mujoco.mj_forward(robot.model, robot.data)


# Home-pose search: candidate postures per joint range, joint ranges tried in order (the
# first with a feasible pose wins, favouring moderate postures), and the tip box (m,
# relative to the arm base): in front of the base, centred on the push and wipe areas,
# above the 0.2 m push box. A wipe board moved off MorphBench's centre moves the box with it.
HOME_SEARCH_SAMPLES = 8000
HOME_SEARCH_RANGES_DEG = (90.0, 120.0, 150.0, 180.0)
HOME_TIP_X_M = (0.15, 0.35)
HOME_TIP_ABS_Y_M = 0.10
HOME_TIP_Z_M = (0.25, 0.45)
# Margin (deg) kept from MorphBench's joint-2/3 coupling limit, which the env enforces on
# every step by moving both joints.
HOME_COUPLING_MARGIN_DEG = 10.0


def find_home_pose(lynx) -> np.ndarray:
    """Collision-free posture (deg) with the tip over the work area whose weakest tip direction is strongest."""
    for joint_range_deg in HOME_SEARCH_RANGES_DEG:
        home = _search_home_pose(lynx, joint_range_deg)
        if home is not None:
            return home
    raise RuntimeError("No collision-free home pose with the tip over the work area")


def _search_home_pose(lynx, joint_range_deg: float):
    """Best sampled posture within +/- joint_range_deg, or None if none is feasible."""
    robot = lynx.robot
    model, data, site_id = robot.get_info()
    qpos_ids, dof_ids = robot._controlled_joint_qpos_ids, robot._controlled_joint_qvel_ids
    arm_root = model.body_rootid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, BASE_BODY)]
    arm_geom = model.body_rootid[model.geom_bodyid] == arm_root
    saved_qpos = data.qpos.copy()
    rng = np.random.default_rng(0)
    jacp = np.zeros((3, model.nv))
    best, best_score = None, -1.0
    board = getattr(lynx, "board_center_xyz", None)
    shift = np.zeros(3) if board is None else board - lynx.DEFAULT_BOARD_CENTER_XYZ
    rl_cfg = lynx.cfg.RLConfig
    scale = lynx.cfg.TrainConfig.clip_action_scale
    limits = np.asarray(rl_cfg.JOINT_LIMITS[: len(qpos_ids)], dtype=np.float64) * scale
    coupling = float(rl_cfg.COMBINED_JOINT_2_3_LIMIT)
    for q in rng.uniform(-joint_range_deg, joint_range_deg, (HOME_SEARCH_SAMPLES, len(qpos_ids))):
        if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
            continue
        if coupling > 0 and len(q) >= 3 and abs(q[1] - q[2]) > coupling - HOME_COUPLING_MARGIN_DEG:
            continue
        data.qpos[qpos_ids] = np.radians(q)
        mujoco.mj_forward(model, data)
        tip = data.site_xpos[site_id] - lynx.body_pos - shift
        in_box = (
            HOME_TIP_X_M[0] <= tip[0] <= HOME_TIP_X_M[1]
            and abs(tip[1]) <= HOME_TIP_ABS_Y_M
            and HOME_TIP_Z_M[0] <= tip[2] <= HOME_TIP_Z_M[1]
        )
        if not in_box:
            continue
        contacts = data.contact[: data.ncon]
        if np.any(arm_geom[contacts.geom1] | arm_geom[contacts.geom2]):
            continue
        mujoco.mj_jacSite(model, data, jacp, None, site_id)
        jac = jacp[:, dof_ids]
        score = float(np.linalg.svd(jac, compute_uv=False)[-1])
        if score > best_score:
            best, best_score = q, score
    data.qpos[:] = saved_qpos
    mujoco.mj_forward(model, data)
    return best


def _per_arm_file(name: str) -> dict:
    """A repo-relative per-arm JSON file, checked against the MorphBench commit it was computed for."""
    if name not in _PER_ARM_FILES:
        path = REPO_ROOT / name
        values = json.loads(path.read_text())
        if morphbench_commit() != values["morphbench_commit"]:
            raise ValueError(f"{path} was computed for MorphBench {values['morphbench_commit']}")
        _PER_ARM_FILES[name] = values
    return _PER_ARM_FILES[name]


def home_pose_deg(task: str, morph: str):
    """Episode start posture (deg) under MORPHBENCH.HOME_POSE, or None for MorphBench's own reset."""
    if cfg.MORPHBENCH.HOME_POSE == "zero":
        return None
    if cfg.MORPHBENCH.HOME_POSE != "manipulable":
        raise ValueError(f"MORPHBENCH.HOME_POSE must be zero or manipulable, got {cfg.MORPHBENCH.HOME_POSE}")
    return _per_arm_file(cfg.MORPHBENCH.HOME_POSES_FILE)[task][morph]


def _robot_joint_ids(m: mujoco.MjModel) -> np.ndarray:
    """Joint ids of the arm, excluding free joints of task objects such as the push box."""
    return np.flatnonzero(m.jnt_type != mujoco.mjtJoint.mjJNT_FREE)


class _LynxRobotShim:
    """The subset of a robosuite robot that the node-centric wrappers read."""

    def __init__(self, morph: str, joint_names: list, action_dim: int):
        self.name = morph
        self.robot_joints = joint_names
        self.action_dim = action_dim
        self.gripper = SimpleNamespace(joints=[], bodies=[])
        self.robot_model = SimpleNamespace(root_body=BASE_BODY, eef_name=EEF_BODY)


class MorphBenchEnvWrapper(RobosuiteEnvWrapper):
    """One MorphBench morphology and task with robosuite-style obs keys and [-1, 1] joint actions."""

    def __init__(self, env_name: str, robot_names, controller_names=None):
        if env_name not in TASKS:
            raise ValueError(
                f"Unknown MorphBench task {env_name}; known: {sorted(TASKS)}"
            )
        robot_names = get_list_cfg(robot_names)
        if len(robot_names) != 1:
            raise ValueError(f"MorphBench tasks take one morphology, got {robot_names}")

        self.env_name = env_name
        self.morph = robot_names[0]
        controller = get_list_cfg(controller_names)[0] if controller_names else JOINT_CONTROLLER
        if controller not in (JOINT_CONTROLLER, CARTESIAN_CONTROLLER):
            raise ValueError(f"MorphBench supports {JOINT_CONTROLLER} and {CARTESIAN_CONTROLLER}, got {controller}")
        self.controller_names = [controller]
        if cfg.MORPHBENCH.PUSH_REWARD not in ("mujoco", "isaac"):
            raise ValueError(f"MORPHBENCH.PUSH_REWARD must be mujoco or isaac, got {cfg.MORPHBENCH.PUSH_REWARD}")
        self.loaded_controller_names = [controller]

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
        if cfg.MODEL.TYPE == "mlp":
            # RobosuiteMLPFlattener reads robosuite's concatenated proprio key.
            proprio_dim = sum(len(joint_names) if d is None else d for _, d in ROBOT_OBS_DIMS)
            self._obs_dims += (("robot0_proprio-state", proprio_dim),)
        self._command_scale = np.asarray(self.lynx.action_space.high, dtype=np.float32)
        home = home_pose_deg(env_name, self.morph)
        self._home_deg = None if home is None else np.asarray(home, dtype=np.float64)
        self._ik = None
        if controller == CARTESIAN_CONTROLLER:
            if self._home_deg is None:
                raise ValueError(f"{CARTESIAN_CONTROLLER} needs MORPHBENCH.HOME_POSE manipulable")
            if cfg.MORPHBENCH.IK_MODE == "position":
                self._ik = PositionIK(self.lynx, self._command_scale)
            elif cfg.MORPHBENCH.IK_MODE == "tilt_hold":
                self._ik = _lynx_ik(self.lynx)
            else:
                raise ValueError(f"MORPHBENCH.IK_MODE must be tilt_hold or position, got {cfg.MORPHBENCH.IK_MODE}")
        action_dim = OSC_HAND_DIMS[controller] if self._ik is not None else len(joint_names)
        self._equivalent = (
            EquivalentAction(self.lynx, len(joint_names), self._command_scale) if cfg.PPO.CROSS_SPACE.MODE else None
        )

        self.env = SimpleNamespace(robots=[_LynxRobotShim(self.morph, joint_names, action_dim)])
        self.sim = SimpleNamespace(model=MjModel(m))
        self.num_robots = 1
        self.horizon = self._max_episode_steps = int(self.lynx.max_episode_steps)
        self._elapsed_steps = 0

        n = len(joint_names)
        self.action_space = Box(-1.0, 1.0, (action_dim,), np.float32)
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
        if cfg.MODEL.TYPE == "mlp":
            values["robot0_proprio-state"] = np.concatenate([values[k] for k, _ in ROBOT_OBS_DIMS])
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
        if self._home_deg is not None:
            _set_joint_pose(self.lynx.robot, self._home_deg)
            self.lynx.joint_target_positions = np.radians(self._home_deg)
            lynx_obs = self.lynx._get_observation()
            if isinstance(lynx_obs, tuple):  # reach also returns sensor timestamps
                lynx_obs = lynx_obs[0]
        if isinstance(self._ik, PositionIK):
            self._ik.reset()
        elif self._ik is not None and self._ik.home_quat is None:
            self._ik.capture_home()
        self._elapsed_steps = 0
        self._prev_action = np.zeros(self.action_space.shape, dtype=np.float32)
        return self._observation(lynx_obs)

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        if self._ik is None:
            command = action * self._command_scale
        else:
            command = self._ik.joint_delta(action)
            # Shrink the whole step into the per-step joint range, keeping its direction.
            command = (command / max(1.0, np.max(np.abs(command) / self._command_scale))).astype(np.float32)
        if self._equivalent is not None:
            equivalent = self._equivalent(self.lynx.data.qpos, command, self._ik is not None)
        lynx_obs, reward, terminated, truncated, lynx_info = self.lynx.step(command)
        self._elapsed_steps += 1
        if self.env_name == "MorphBenchPush" and cfg.MORPHBENCH.PUSH_REWARD == "isaac":
            global _PUSH_STEPS
            _PUSH_STEPS += 1
            reward = isaac_push_reward(self.lynx, action, self._prev_action, terminated)
        self._prev_action = action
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
        if self._equivalent is not None:
            info["equiv_action"] = equivalent
        if done:
            info.setdefault("episode", {})
            info["episode"]["success"] = success
        return obs, float(reward), done, info

    def close(self):
        # The Lynx env is cached for reuse by the next episode in this worker.
        self.closed = True

    def render(self, mode="human", **kwargs):
        raise NotImplementedError("Rendering MorphBench envs is not supported here")


def morphbench_controllers() -> list:
    """Controllers a MorphBench run trains and evaluates with; the decoder must fit the widest."""
    controllers = list(cfg.MORPHBENCH.CONTROLLERS) or [cfg.ROBOSUITE.CONTROLLERS[0]]
    if len(controllers) > 1 and cfg.MODEL.TYPE == "mlp":
        raise ValueError("Mixed-control runs need a node-centric model; the MLP action size is fixed")
    widest = max(OSC_HAND_DIMS.get(c, 1) for c in controllers)
    if cfg.MODEL.TYPE != "mlp" and cfg.MODEL.TRANSFORMER.DECODER_OUT_DIM < widest:
        raise ValueError(f"MODEL.TRANSFORMER.DECODER_OUT_DIM must be at least {widest} for {controllers}")
    return controllers


NODE_TYPE_SLOTS = 4  # width of the node-type one-hot that opens every node's context


def node_context_scale(contexts: np.ndarray) -> np.ndarray:
    """Max |feature| per node-type slot over contexts (..., nodes, features), 1 where a feature is always 0."""
    nodes = contexts.reshape(-1, contexts.shape[-1])
    scale = np.ones((NODE_TYPE_SLOTS, nodes.shape[1]))
    for slot in range(NODE_TYPE_SLOTS):
        typed = nodes[nodes[:, slot] == 1]
        if len(typed):
            peak = np.abs(typed).max(axis=0)
            scale[slot] = np.where(peak > 0, peak, 1.0)
    return scale


def scale_node_context(context: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Divides each typed node of a flat context by its slot's row of scale; untyped padding nodes are unchanged."""
    nodes = context.reshape(-1, scale.shape[1])
    one_hot = nodes[:, :NODE_TYPE_SLOTS]
    divisor = np.where(one_hot.max(axis=1, keepdims=True) == 1, scale[one_hot.argmax(axis=1)], 1.0)
    return (nodes / divisor).astype(context.dtype).ravel()


class ContextScaleWrapper(gym.ObservationWrapper):
    """Scales the node context by MORPHBENCH.CONTEXT_SCALE."""

    def __init__(self, env, scale):
        super().__init__(env)
        self.scale = np.asarray(scale, dtype=np.float64)

    def observation(self, observation):
        observation = dict(observation)
        observation["context"] = scale_node_context(observation["context"], self.scale)
        return observation
