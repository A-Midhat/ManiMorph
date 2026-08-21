#!/usr/bin/env python3
"""Validate the paper experiment matrix before Slurm submission."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "cluster"
PROJECT = "ICRA27-ManiMorph-5R3T"
ENTITY = "alimidhat62-org"
ROBOTS = ["Panda", "UR5e", "Kinova3", "IIWA", "Jaco"]
TASKS = ["Door", "Wipe", "Lift"]
METHODS = [
    "manimorph",
    "manimorph_all_nodes",
    "modumorph",
    "metamorph",
    "pure_gnn",
    "pure_gnn_objnode",
    "manimorph_gnn",
    "manimorph_gcn",
    "rodrinet",
    "manimorph_rodri",
    "manimorph_rodri_slot",
    "manimorph_rodri_shared",
]
# Every knob the Rodrigues component adds. Dropped wholesale when comparing a
# config against its non-Rodrigues counterpart.
RODRIGUES_KEYS = (
    "USE_RODRIGUES",
    "RODRIGUES_BLOCKS",
    "RODRIGUES_LINK_CHANNELS",
    "RODRIGUES_JOINT_CHANNELS",
    "RODRIGUES_KERNEL_SOURCE",
    "RODRIGUES_HN_RANK",
    "RODRIGUES_CONJUGATE",
    "RODRIGUES_SELF_ATTENTION",
    "RODRIGUES_ATTN_DIM",
    "RODRIGUES_INIT",
    "RODRIGUES_GRAD_CHECKPOINT",
)
CONTROLLERS = {
    "osc": ("", "OSC_POSE", 6),
    "jnt": ("_jnt", "JOINT_VELOCITY", 1),
}


def load(path: Path) -> dict:
    if not path.is_file():
        raise AssertionError(f"missing config: {path.relative_to(ROOT)}")
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise AssertionError(f"config is not a mapping: {path.relative_to(ROOT)}")
    return config


def drop_path(config: dict, path: tuple[str, ...]) -> None:
    parent = config
    for key in path[:-1]:
        parent = parent[key]
    parent.pop(path[-1])


def assert_controller_pair(method: str, osc: dict, jnt: dict) -> None:
    osc_copy = copy.deepcopy(osc)
    jnt_copy = copy.deepcopy(jnt)
    for path in (
        ("ROBOSUITE", "CONTROLLERS"),
        ("MODEL", "TRANSFORMER", "DECODER_OUT_DIM"),
        ("OUT_DIR",),
    ):
        drop_path(osc_copy, path)
        drop_path(jnt_copy, path)
    if osc_copy != jnt_copy:
        raise AssertionError(f"{method}: OSC/JNT configs differ beyond controller, decoder, and output")


def drop_optional(config: dict, path: tuple[str, ...]) -> None:
    """Like drop_path, but tolerates a key the other config does not carry."""
    parent = config
    for key in path[:-1]:
        parent = parent.get(key)
        if parent is None:
            return
    parent.pop(path[-1], None)


def assert_rodrigues_ablation(controller: str, base: str, base_cfg: dict,
                              rodri: str, rodri_cfg: dict) -> None:
    """The Rodrigues variant must differ from its base in the encoder alone."""
    base_copy = copy.deepcopy(base_cfg)
    rodri_copy = copy.deepcopy(rodri_cfg)
    for key in RODRIGUES_KEYS:
        drop_optional(base_copy, ("MODEL", "TRANSFORMER", key))
        drop_optional(rodri_copy, ("MODEL", "TRANSFORMER", key))
    drop_path(base_copy, ("OUT_DIR",))
    drop_path(rodri_copy, ("OUT_DIR",))
    if base_copy != rodri_copy:
        raise AssertionError(
            f"{rodri} {controller}: differs from {base} beyond the Rodrigues encoder"
        )
    if base_cfg["MODEL"]["TRANSFORMER"].get("USE_RODRIGUES", False):
        raise AssertionError(f"{base} {controller}: baseline must not enable Rodrigues")
    if rodri_cfg["MODEL"]["TRANSFORMER"].get("USE_RODRIGUES") is not True:
        raise AssertionError(f"{rodri} {controller}: Rodrigues encoder is not enabled")


def assert_kernel_source_ablation(controller: str, methods: dict) -> None:
    """Kernel-source variants may differ in exactly that one key."""
    names = list(methods)
    reference = names[0]
    ref_copy = copy.deepcopy(methods[reference])
    drop_path(ref_copy, ("MODEL", "TRANSFORMER", "RODRIGUES_KERNEL_SOURCE"))
    drop_path(ref_copy, ("OUT_DIR",))
    seen = {methods[reference]["MODEL"]["TRANSFORMER"]["RODRIGUES_KERNEL_SOURCE"]}
    for name in names[1:]:
        other = copy.deepcopy(methods[name])
        source = other["MODEL"]["TRANSFORMER"]["RODRIGUES_KERNEL_SOURCE"]
        drop_path(other, ("MODEL", "TRANSFORMER", "RODRIGUES_KERNEL_SOURCE"))
        drop_path(other, ("OUT_DIR",))
        if other != ref_copy:
            raise AssertionError(
                f"{name} {controller}: differs from {reference} beyond the kernel source"
            )
        if source in seen:
            raise AssertionError(f"{name} {controller}: duplicate kernel source {source}")
        seen.add(source)
    expected = {"hn", "slot", "shared"}
    if seen != expected:
        raise AssertionError(
            f"kernel-source ablation {controller}: expected {sorted(expected)}, got {sorted(seen)}"
        )


def assert_all_nodes_ablation(controller: str, avg: dict, all_nodes: dict) -> None:
    avg_copy = copy.deepcopy(avg)
    all_copy = copy.deepcopy(all_nodes)
    for path in (("MODEL", "TRANSFORMER", "FILM_CONTEXT_MODE"), ("OUT_DIR",)):
        drop_path(avg_copy, path)
        drop_path(all_copy, path)
    if avg_copy != all_copy:
        raise AssertionError(
            f"ManiMorph {controller}: avg_nodes/all_nodes differ beyond FiLM context and output"
        )


def assert_pure_gnn_object_ablation(controller: str, flat: dict, object_node: dict) -> None:
    flat_copy = copy.deepcopy(flat)
    object_copy = copy.deepcopy(object_node)
    for path in (
        ("MODEL", "ADD_OBJECT_NODE"),
        ("MODEL", "GNN", "OBJ_CONNECTIVITY"),
        ("MODEL", "TRANSFORMER", "EXT_MIX"),
        ("OUT_DIR",),
    ):
        drop_path(flat_copy, path)
        drop_path(object_copy, path)
    if flat_copy != object_copy:
        raise AssertionError(
            f"PureGNN {controller}: flat/object-node variants differ beyond object representation"
        )

    if flat["MODEL"]["ADD_OBJECT_NODE"] is not False:
        raise AssertionError(f"PureGNN {controller}: flat baseline unexpectedly enables object node")
    if flat["MODEL"]["TRANSFORMER"]["EXT_MIX"] != "late":
        raise AssertionError(f"PureGNN {controller}: flat baseline must late-fuse object-state")
    if object_node["MODEL"]["ADD_OBJECT_NODE"] is not True:
        raise AssertionError(f"PureGNN {controller}: object-node ablation does not enable object node")
    if object_node["MODEL"]["GNN"]["OBJ_CONNECTIVITY"] != "gripper_hand":
        raise AssertionError(f"PureGNN {controller}: object node must connect to gripper/hand nodes")
    if object_node["MODEL"]["TRANSFORMER"]["EXT_MIX"] != "none":
        raise AssertionError(f"PureGNN {controller}: flat object late fusion must be disabled")


def validate_config(method: str, controller: str, config: dict) -> None:
    _, expected_controller, decoder_dim = CONTROLLERS[controller]
    robot_entries = config["ROBOSUITE"]["TRAINING_MORPHOLOGIES"]
    task_entries = config["ROBOSUITE"]["ENV_NAMES"]
    controller_entries = config["ROBOSUITE"]["CONTROLLERS"]
    expected_pairs = [(robot, task) for task in TASKS for robot in ROBOTS]

    if list(zip(robot_entries, task_entries)) != expected_pairs:
        raise AssertionError(f"{method}/{controller}: training robot-task grid is not the expected 5R3T split")
    if "Sawyer" in robot_entries:
        raise AssertionError(f"{method}/{controller}: Sawyer must remain held out")
    if controller_entries != [expected_controller] * len(expected_pairs):
        raise AssertionError(f"{method}/{controller}: mixed or incorrect controllers")
    if config["MODEL"]["TRANSFORMER"]["DECODER_OUT_DIM"] != decoder_dim:
        raise AssertionError(f"{method}/{controller}: decoder dimension is incorrect")
    if config["LOGGING"]["PROJECT"] != PROJECT or config["LOGGING"]["ENTITY"] != ENTITY:
        raise AssertionError(f"{method}/{controller}: W&B destination is inconsistent")
    if config["PPO"]["MAX_STATE_ACTION_PAIRS"] != "6e7" and float(
        config["PPO"]["MAX_STATE_ACTION_PAIRS"]
    ) != 6e7:
        raise AssertionError(f"{method}/{controller}: expected 60M state-action pairs")

    expected_context = "all_nodes" if method == "manimorph_all_nodes" else "avg_nodes"
    actual_context = config["MODEL"]["TRANSFORMER"]["FILM_CONTEXT_MODE"]
    if actual_context != expected_context:
        raise AssertionError(
            f"{method}/{controller}: expected FiLM context {expected_context}, got {actual_context}"
        )


def _as_transformer_encoder(config: dict) -> dict:
    """PureGNN's config with its encoder swapped to the transformer family.

    `rodrinet` is that same bias-only baseline with the Rodrigues encoder in
    place of the GNN, so this normalization is what makes the two comparable.
    """
    normalized = copy.deepcopy(config)
    normalized["MODEL"]["TYPE"] = "transformer"
    normalized["MODEL"].pop("GNN", None)
    return normalized


def main() -> None:
    configs: dict[tuple[str, str], dict] = {}
    for method in METHODS:
        for controller, (suffix, _, _) in CONTROLLERS.items():
            path = CONFIG_DIR / f"{method}{suffix}.yaml"
            config = load(path)
            validate_config(method, controller, config)
            configs[(method, controller)] = config

        assert_controller_pair(method, configs[(method, "osc")], configs[(method, "jnt")])

    for controller in CONTROLLERS:
        assert_all_nodes_ablation(
            controller,
            configs[("manimorph", controller)],
            configs[("manimorph_all_nodes", controller)],
        )

        assert_pure_gnn_object_ablation(
            controller,
            configs[("pure_gnn", controller)],
            configs[("pure_gnn_objnode", controller)],
        )

        assert_rodrigues_ablation(
            controller,
            "manimorph", configs[("manimorph", controller)],
            "manimorph_rodri", configs[("manimorph_rodri", controller)],
        )

        assert_rodrigues_ablation(
            controller,
            "pure_gnn_objnode", _as_transformer_encoder(
                configs[("pure_gnn_objnode", controller)]
            ),
            "rodrinet", configs[("rodrinet", controller)],
        )

        assert_kernel_source_ablation(controller, {
            name: configs[(name, controller)]
            for name in (
                "manimorph_rodri",
                "manimorph_rodri_slot",
                "manimorph_rodri_shared",
            )
        })

    print(
        f"Validated {len(METHODS) * len(CONTROLLERS)} configs: "
        f"{len(METHODS)} methods x {len(CONTROLLERS)} controllers"
    )
    print("Training split: 5 robots x 3 tasks; Sawyer held out")
    print(f"W&B destination: {ENTITY}/{PROJECT}")


if __name__ == "__main__":
    main()
