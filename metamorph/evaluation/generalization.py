"""Protocol expansion and environment perturbations for generalization evaluation."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml


OBJECT_DENSITY_KG_M3 = 1000.0
OBJECT_FRICTION = {
    "LiftBall": np.array([1.0, 0.005, 0.0001], dtype=np.float64),
    "LiftCylinder": np.array([1.0, 0.01, 0.001], dtype=np.float64),
    "LiftScalableCube": np.array([1.0, 0.005, 0.0001], dtype=np.float64),
}


@dataclass(frozen=True)
class EvalCondition:
    condition_id: str
    suite: str
    category: str
    case: str
    robot: str
    task: str
    source_task: str
    parameter: str = "nominal"
    value: Any = None
    nominal: Any = None
    experimental: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_protocol(path: str | Path) -> dict[str, Any]:
    protocol_path = Path(path)
    with protocol_path.open("r", encoding="utf-8") as handle:
        protocol = yaml.safe_load(handle)
    if not isinstance(protocol, dict):
        raise ValueError(f"Protocol must be a mapping: {protocol_path}")
    if protocol.get("protocol_version") != 1:
        raise ValueError(
            f"Unsupported protocol_version={protocol.get('protocol_version')!r}; expected 1"
        )
    for required in ("defaults", "robot_groups", "profiles", "suites"):
        if required not in protocol:
            raise ValueError(f"Protocol is missing required section: {required}")
    return protocol


def protocol_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _slug(value: Any) -> str:
    if value is None:
        return "nominal"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        text = f"{value:.6g}".replace("-", "m").replace(".", "p")
        return text
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip("-").lower()


def _condition_id(
    suite: str,
    robot: str,
    case: str,
    parameter: str,
    value: Any,
) -> str:
    return "__".join(
        [_slug(suite), _slug(robot), _slug(case), _slug(parameter), _slug(value)]
    )


def _same_value(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-9)
    return left == right


def expand_profile(
    protocol: dict[str, Any],
    profile_name: str,
) -> list[EvalCondition]:
    profiles = protocol["profiles"]
    if profile_name not in profiles:
        raise ValueError(
            f"Unknown profile {profile_name!r}; available: {sorted(profiles)}"
        )
    profile = profiles[profile_name]
    value_set = profile["value_set"]
    conditions: list[EvalCondition] = []

    for suite_name in profile["suites"]:
        if suite_name not in protocol["suites"]:
            raise ValueError(f"Profile references unknown suite: {suite_name}")
        suite = protocol["suites"][suite_name]
        robot_group = suite["robots"]
        if robot_group not in protocol["robot_groups"]:
            raise ValueError(
                f"Suite {suite_name} references unknown robot group: {robot_group}"
            )
        robots = protocol["robot_groups"][robot_group]
        category = suite["category"]
        experimental = bool(suite.get("experimental", False))

        for case in suite["cases"]:
            case_name = case["name"]
            task = case["task"]
            source_task = case["source_task"]
            for robot in robots:
                if case.get("include_baseline", False):
                    baseline_task = case.get("baseline_task", task)
                    conditions.append(
                        EvalCondition(
                            condition_id=_condition_id(
                                suite_name, robot, case_name, "nominal", None
                            ),
                            suite=suite_name,
                            category=category,
                            case=case_name,
                            robot=robot,
                            task=baseline_task,
                            source_task=source_task,
                            experimental=experimental,
                        )
                    )

                parameters = case.get("parameters", suite.get("parameters", []))
                if not parameters and not case.get("include_baseline", False):
                    conditions.append(
                        EvalCondition(
                            condition_id=_condition_id(
                                suite_name, robot, case_name, "nominal", None
                            ),
                            suite=suite_name,
                            category=category,
                            case=case_name,
                            robot=robot,
                            task=task,
                            source_task=source_task,
                            experimental=experimental,
                        )
                    )
                    continue

                for parameter in parameters:
                    if value_set not in parameter:
                        raise ValueError(
                            f"Parameter {parameter['name']} in {suite_name}/{case_name} "
                            f"has no value set {value_set!r}"
                        )
                    nominal = parameter.get("nominal")
                    for value in parameter[value_set]:
                        if case.get("include_baseline", False) and _same_value(
                            value, nominal
                        ):
                            continue
                        conditions.append(
                            EvalCondition(
                                condition_id=_condition_id(
                                    suite_name,
                                    robot,
                                    case_name,
                                    parameter["name"],
                                    value,
                                ),
                                suite=suite_name,
                                category=category,
                                case=case_name,
                                robot=robot,
                                task=task,
                                source_task=source_task,
                                parameter=parameter["name"],
                                value=value,
                                nominal=nominal,
                                experimental=experimental,
                            )
                        )

    condition_ids = [condition.condition_id for condition in conditions]
    if len(condition_ids) != len(set(condition_ids)):
        raise ValueError(f"Profile {profile_name} expands to duplicate condition IDs")
    return conditions


def filter_conditions(
    conditions: Iterable[EvalCondition],
    suites: Iterable[str] | None = None,
    robots: Iterable[str] | None = None,
    condition_pattern: str | None = None,
) -> list[EvalCondition]:
    suite_filter = set(suites or [])
    robot_filter = set(robots or [])
    pattern = re.compile(condition_pattern) if condition_pattern else None
    selected = []
    for condition in conditions:
        if suite_filter and condition.suite not in suite_filter:
            continue
        if robot_filter and condition.robot not in robot_filter:
            continue
        if pattern and not pattern.search(condition.condition_id):
            continue
        selected.append(condition)
    return selected


def reset_object_config(cfg: Any) -> None:
    objects = cfg.ROBOSUITE.OBJECTS
    objects.CUBE_SCALE = 1.0
    objects.CUBE_FRICTION = None
    objects.CUBE_DENSITY = None
    objects.SPHERE_SCALE = 1.0
    objects.SPHERE_FRICTION = None
    objects.SPHERE_DENSITY = None
    objects.CYLINDER_SCALE = 1.0
    objects.CYLINDER_FRICTION = None
    objects.CYLINDER_DENSITY = None
    objects.RECT_SCALE = 1.0
    objects.RECT_FRICTION = None
    objects.RECT_DENSITY = None
    objects.HANDLE_FRICTION = None
    objects.HANDLE_DAMPING = None


def condition_environment_settings(
    cfg: Any,
    condition: EvalCondition,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply pre-construction config and return (robosuite_args, runtime changes)."""
    reset_object_config(cfg)
    robosuite_args = copy.deepcopy(dict(cfg.ROBOSUITE.ENV_ARGS))
    runtime: dict[str, Any] = {}
    parameter = condition.parameter
    value = condition.value

    if parameter in {
        "object_scale_factor",
        "object_density_factor",
        "object_friction_factor",
    }:
        if condition.task not in OBJECT_FRICTION:
            raise ValueError(f"{parameter} is unsupported for task {condition.task}")
        prefix = {
            "LiftBall": "SPHERE",
            "LiftCylinder": "CYLINDER",
            "LiftScalableCube": "CUBE",
        }[condition.task]
        objects = cfg.ROBOSUITE.OBJECTS
        if parameter == "object_scale_factor":
            setattr(objects, f"{prefix}_SCALE", float(value))
        elif parameter == "object_density_factor":
            setattr(objects, f"{prefix}_DENSITY", OBJECT_DENSITY_KG_M3 * float(value))
        else:
            friction = OBJECT_FRICTION[condition.task] * float(value)
            setattr(objects, f"{prefix}_FRICTION", friction.tolist())
    elif parameter.startswith("wipe_"):
        if condition.task != "Wipe":
            raise ValueError(f"{parameter} requires the Wipe task")
        from robosuite.environments.manipulation.wipe import DEFAULT_WIPE_CONFIG

        task_config = copy.deepcopy(DEFAULT_WIPE_CONFIG)
        if parameter == "wipe_surface_friction_factor":
            task_config["table_friction"] = (
                np.asarray(DEFAULT_WIPE_CONFIG["table_friction"], dtype=np.float64)
                * float(value)
            ).tolist()
        elif parameter == "wipe_line_width_factor":
            task_config["line_width"] = float(
                DEFAULT_WIPE_CONFIG["line_width"]
            ) * float(value)
        elif parameter == "wipe_coverage":
            task_config["coverage_factor"] = float(value)
        elif parameter == "wipe_two_clusters":
            task_config["two_clusters"] = bool(value)
        else:
            raise ValueError(f"Unsupported Wipe parameter: {parameter}")
        robosuite_args["task_config"] = task_config
    elif parameter in {
        "door_hinge_damping_factor",
        "door_hinge_frictionloss_factor",
        "arm_mass_inertia_factor",
        "arm_joint_damping_factor",
        "arm_joint_frictionloss_factor",
        "arm_joint_armature_factor",
        "arm_joint_anchor_offset_factor",
    }:
        runtime[parameter] = float(value)
    elif parameter != "nominal":
        raise ValueError(f"Unsupported evaluation parameter: {parameter}")

    return robosuite_args, runtime


def _find_base_env(env: Any) -> Any:
    current = env
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if current.__class__.__name__ == "RobosuiteEnvWrapper":
            return current
        base_ref = getattr(current, "base_env_ref", None)
        if (
            base_ref is not None
            and base_ref.__class__.__name__ == "RobosuiteEnvWrapper"
        ):
            return base_ref
        current = getattr(current, "env", None)
    raise RuntimeError("Could not locate RobosuiteEnvWrapper in evaluation stack")


def _require_close(actual: Any, expected: Any, label: str) -> None:
    actual_array = np.asarray(actual)
    expected_array = np.asarray(expected)
    if actual_array.shape != expected_array.shape or not np.allclose(
        actual_array,
        expected_array,
        rtol=1e-7,
        atol=1e-9,
    ):
        raise RuntimeError(
            f"Constructed {label} differs from the requested value: "
            f"actual={actual_array.tolist()!r}, expected={expected_array.tolist()!r}"
        )


def validate_constructed_condition(
    env: Any,
    condition: EvalCondition,
    robosuite_args: dict[str, Any],
) -> None:
    """Fail if a pre-construction condition was ignored by the environment."""
    base = _find_base_env(env)
    actual_robots = [robot.name for robot in base.env.robots]
    if actual_robots != [condition.robot]:
        raise RuntimeError(
            f"Constructed robots {actual_robots} do not match {condition.robot!r}"
        )
    if base.env_name != condition.task:
        raise RuntimeError(
            f"Constructed task {base.env_name!r} does not match {condition.task!r}"
        )

    custom_lift_classes = {
        "LiftBall": "LiftBall",
        "LiftCylinder": "LiftCylinder",
        "LiftScalableCube": "LiftScalableCube",
    }
    expected_class = custom_lift_classes.get(condition.task)
    if expected_class and base.env.__class__.__name__ != expected_class:
        raise RuntimeError(
            f"Task {condition.task!r} resolved to {base.env.__class__.__name__!r}, "
            f"not {expected_class!r}"
        )

    object_attributes = {
        "LiftBall": ("sphere_scale", "ball_density", "ball_friction"),
        "LiftCylinder": (
            "cylinder_scale",
            "cylinder_density",
            "cylinder_friction",
        ),
        "LiftScalableCube": ("cube_scale", "cube_density", "cube_friction"),
    }
    parameter = condition.parameter
    if parameter.startswith("object_"):
        scale_attr, density_attr, friction_attr = object_attributes[condition.task]
        if parameter == "object_scale_factor":
            _require_close(getattr(base.env, scale_attr), condition.value, parameter)
        elif parameter == "object_density_factor":
            _require_close(
                getattr(base.env, density_attr),
                OBJECT_DENSITY_KG_M3 * float(condition.value),
                parameter,
            )
        elif parameter == "object_friction_factor":
            _require_close(
                getattr(base.env, friction_attr),
                OBJECT_FRICTION[condition.task] * float(condition.value),
                parameter,
            )

    wipe_keys = {
        "wipe_surface_friction_factor": "table_friction",
        "wipe_line_width_factor": "line_width",
        "wipe_coverage": "coverage_factor",
        "wipe_two_clusters": "two_clusters",
    }
    if parameter in wipe_keys:
        key = wipe_keys[parameter]
        expected = robosuite_args["task_config"][key]
        actual = base.env.task_config[key]
        _require_close(actual, expected, parameter)


def _scaled(array: np.ndarray, indices: np.ndarray, factor: float) -> bool:
    before = np.asarray(array[indices], dtype=np.float64).copy()
    array[indices] = before * factor
    after = np.asarray(array[indices], dtype=np.float64)
    return not np.array_equal(before, after)


def apply_runtime_perturbations(env: Any, runtime: dict[str, Any]) -> None:
    if not runtime:
        return
    base = _find_base_env(env)
    if bool(base._robosuite_args.get("hard_reset", False)):
        raise RuntimeError(
            "Runtime perturbations require hard_reset=False so changes survive resets"
        )
    model = base.sim.model
    data = base.sim.data
    changed = False

    if (
        "door_hinge_damping_factor" in runtime
        or "door_hinge_frictionloss_factor" in runtime
    ):
        door = getattr(base.env, "door", None)
        hinge_name = getattr(door, "hinge_joint", None)
        if not hinge_name:
            raise RuntimeError("Door hinge joint was not found")
        joint_id = model.joint_name2id(hinge_name)
        dof_id = int(model.jnt_dofadr[joint_id])
        if "door_hinge_damping_factor" in runtime:
            changed |= _scaled(
                model.dof_damping,
                np.array([dof_id]),
                runtime["door_hinge_damping_factor"],
            )
        if "door_hinge_frictionloss_factor" in runtime:
            changed |= _scaled(
                model.dof_frictionloss,
                np.array([dof_id]),
                runtime["door_hinge_frictionloss_factor"],
            )

    arm_keys = {
        "arm_mass_inertia_factor",
        "arm_joint_damping_factor",
        "arm_joint_frictionloss_factor",
        "arm_joint_armature_factor",
        "arm_joint_anchor_offset_factor",
    }
    if arm_keys.intersection(runtime):
        robot = base.env.robots[0]
        joint_ids = np.asarray(
            [model.joint_name2id(name) for name in robot.robot_joints], dtype=np.int64
        )
        dof_ids = np.asarray(model.jnt_dofadr[joint_ids], dtype=np.int64)
        body_ids = np.unique(np.asarray(model.jnt_bodyid[joint_ids], dtype=np.int64))

        if "arm_mass_inertia_factor" in runtime:
            factor = runtime["arm_mass_inertia_factor"]
            changed |= _scaled(model.body_mass, body_ids, factor)
            changed |= _scaled(model.body_inertia, body_ids, factor)
        if "arm_joint_damping_factor" in runtime:
            changed |= _scaled(
                model.dof_damping, dof_ids, runtime["arm_joint_damping_factor"]
            )
        if "arm_joint_frictionloss_factor" in runtime:
            changed |= _scaled(
                model.dof_frictionloss,
                dof_ids,
                runtime["arm_joint_frictionloss_factor"],
            )
        if "arm_joint_armature_factor" in runtime:
            changed |= _scaled(
                model.dof_armature, dof_ids, runtime["arm_joint_armature_factor"]
            )
        if "arm_joint_anchor_offset_factor" in runtime:
            changed |= _scaled(
                model.body_pos, body_ids, runtime["arm_joint_anchor_offset_factor"]
            )

    if not changed:
        raise RuntimeError(
            f"Requested perturbation had no numerical effect: {json.dumps(runtime, sort_keys=True)}"
        )

    import mujoco

    raw_model = getattr(model, "_model", model)
    raw_data = getattr(data, "_data", data)
    mujoco.mj_setConst(raw_model, raw_data)
    mujoco.mj_forward(raw_model, raw_data)
