"""Versioned, named object features; missing required data is never imputed."""
import numpy as np
from robosuite.utils.transform_utils import quat2mat


STATIC_FIELDS = [
    ("object_geom_type", 1), ("object_mass", 1), ("object_inertia", 3),
    ("object_com_local", 3), ("object_friction", 3), ("object_physics_valid", 1),
    ("secondary_size", 3), ("secondary_mass", 1), ("secondary_inertia", 3),
    ("secondary_valid", 1),
    ("hinge_type", 1), ("hinge_axis_local", 3), ("hinge_anchor_local", 3),
    ("hinge_range", 2), ("hinge_limited", 1), ("hinge_damping", 1),
    ("hinge_frictionloss", 1), ("hinge_valid", 1),
    ("latch_type", 1), ("latch_axis_local", 3), ("latch_anchor_local", 3),
    ("latch_range", 2), ("latch_limited", 1), ("latch_damping", 1),
    ("latch_frictionloss", 1), ("latch_valid", 1),
    ("handle_to_hinge_local", 3),
    ("surface_size", 3), ("surface_normal_world", 3), ("surface_friction", 3),
    ("surface_valid", 1), ("initial_patch_center_surface", 3),
    ("initial_patch_extent_surface", 3), ("initial_patch_radius", 1),
    ("initial_patch_count", 1), ("initial_patch_valid", 1),
]
DYNAMIC_FIELDS = [
    ("goal_pos", 3), ("eef_to_goal_pos", 3), ("goal_valid", 1),
    ("object_linear_velocity", 3), ("object_angular_velocity", 3),
    ("object_velocity_valid", 1), ("target_quat_valid", 1),
]
PRIMARY_GEOMS = {
    "Lift": "cube_g0", "Push": "cube_g0", "Door": "Door_handle",
    "DoorScalableHandle": "Door_handle", "Wipe": "table_collision",
    "Reach": "table_collision", "LiftScalableCube": "cube_g0",
    "LiftBall": "ball_g0", "LiftCylinder": "cylinder_g0",
    "LiftRectangle": "rectangle_g0", "PickPlaceCan": "Can_g0",
    "PickPlaceMilk": "Milk_g0", "PickPlaceBread": "Bread_g0",
    "PickPlaceCereal": "Cereal_g0",
}


def field_slices(features):
    offset = 0
    result = {}
    for name, size in features:
        result[name] = slice(offset, offset + size)
        offset += size
    return result


def required_vector(obs, name, size):
    value = np.asarray(obs[name], dtype=np.float32).reshape(-1)
    if value.size != size or not np.isfinite(value).all():
        raise ValueError(f"Invalid {name}: expected {size} finite scalars")
    return value


def _reference_body_pose(model, body):
    """Neutral body transforms from model constants, independent of joint state."""
    rotation, position = np.eye(3), np.zeros(3)
    chain = []
    while body:
        chain.append(body)
        body = int(model.body_parentid[body])
    for body in reversed(chain):
        position += rotation @ model.body_pos[body]
        rotation = rotation @ quat2mat(np.roll(model.body_quat[body], -1))
    return rotation, position


def static_object_features(wrapper):
    env, model = wrapper.base_env_ref.env, wrapper.model
    task = wrapper.base_env_ref.env_name
    if task not in PRIMARY_GEOMS:
        raise ValueError(f"No v2 object descriptor adapter for {task}")
    result = {name: np.zeros(size, dtype=np.float32) for name, size in STATIC_FIELDS}
    gid = model.geom_name2id(PRIMARY_GEOMS[task])
    bid = int(model.geom_bodyid[gid])
    result.update(object_size=wrapper._get_geom_bounding_box(model, gid),
                  object_geom_type=np.array([model.geom_type[gid]]))
    # A reach target is a geometric goal, not a moving massive body. Wipe's
    # relevant physics are the surface/tool, not the fixed table's inertial mass.
    if task not in ("Reach", "Wipe"):
        result.update(object_mass=np.array([model.body_mass[bid]]),
            object_inertia=model.body_inertia[bid].copy(),
            object_com_local=model.body_ipos[bid].copy(),
            object_friction=model.geom_friction[gid].copy(), object_physics_valid=np.ones(1))
        if model.body_mass[bid] <= 0 or np.any(model.body_inertia[bid] <= 0):
            raise ValueError(f"Missing moving-body mass/inertia for {task}")
    if task.startswith("Door"):
        panel = model.geom_name2id("Door_panel")
        panel_body = int(model.geom_bodyid[panel])
        result.update(secondary_size=wrapper._get_geom_bounding_box(model, panel),
            secondary_mass=np.array([model.body_mass[panel_body]]),
            secondary_inertia=model.body_inertia[panel_body].copy(), secondary_valid=np.ones(1))
        for prefix, addr in (("hinge", env.hinge_qpos_addr),
                             ("latch", getattr(env, "handle_qpos_addr", None))):
            if addr is None:
                continue
            matches = np.flatnonzero(model.jnt_qposadr == addr)
            if len(matches) != 1:
                raise ValueError(f"Missing {prefix} joint metadata")
            jid = int(matches[0])
            dof = int(model.jnt_dofadr[jid])
            for name, value in {
                "type": [model.jnt_type[jid]], "axis_local": model.jnt_axis[jid],
                "anchor_local": model.jnt_pos[jid], "range": model.jnt_range[jid],
                "limited": [model.jnt_limited[jid]], "damping": [model.dof_damping[dof]],
                "frictionloss": [model.dof_frictionloss[dof]], "valid": [1],
            }.items():
                result[f"{prefix}_{name}"] = np.asarray(value).copy()
            if prefix == "hinge":
                hr, hp = _reference_body_pose(model, int(model.jnt_bodyid[jid]))
                gr, gp = _reference_body_pose(model, bid)
                handle_in_hinge = hr.T @ (gp + gr @ model.geom_pos[gid] - hp)
                result["handle_to_hinge_local"] = model.jnt_pos[jid] - handle_in_hinge
    # All supported tasks have a table; use its actual compiled geometry/frame.
    surface = model.geom_name2id("table_collision")
    rotation = wrapper.sim.data.geom_xmat[surface].reshape(3, 3)
    origin = wrapper.sim.data.geom_xpos[surface]
    result.update(surface_size=wrapper._get_geom_bounding_box(model, surface),
        surface_normal_world=rotation[:, 2].copy(),
        surface_friction=model.geom_friction[surface].copy(), surface_valid=np.ones(1))
    if task == "Wipe":
        markers = env.model.mujoco_arena.markers
        if not markers:
            raise ValueError("Wipe v2 requires initial marker geometry")
        points = np.array([wrapper.sim.data.body_xpos[model.body_name2id(m.root_body)]
                           for m in markers])
        local = (points - origin) @ rotation
        center = local.mean(axis=0)
        result.update(initial_patch_center_surface=center,
            initial_patch_extent_surface=np.ptp(local, axis=0),
            initial_patch_radius=np.array([np.linalg.norm(local - center, axis=1).max()]),
            initial_patch_count=np.array([len(markers)]), initial_patch_valid=np.ones(1))
    for name, value in result.items():
        result[name] = np.asarray(value, dtype=np.float32).reshape(-1)
        if not np.isfinite(result[name]).all():
            raise ValueError(f"Non-finite static object feature: {name}")
    return result


def enrich_object_state(wrapper, obs, parsed):
    """v2 positions/displacements are world-frame; quaternions are xyzw."""
    task = wrapper.base_env_ref.env_name
    ee = required_vector(obs, "robot0_eef_pos", 3)
    position_keys = {
        'Lift': 'cube_pos', 'LiftScalableCube': 'cube_pos', 'Push': 'cube_pos',
        'Reach': 'goal_pos', 'Door': 'handle_pos', 'DoorScalableHandle': 'handle_pos',
        'Wipe': 'wipe_centroid', 'LiftBall': 'ball_pos',
        'LiftCylinder': 'cylinder_pos', 'LiftRectangle': 'rectangle_pos',
        'PickPlaceCan': 'Can_pos', 'PickPlaceMilk': 'Milk_pos',
        'PickPlaceBread': 'Bread_pos', 'PickPlaceCereal': 'Cereal_pos',
    }
    parsed['target_pos'] = required_vector(obs, position_keys[task], 3)
    if task.startswith('Door'):
        parsed['secondary_target_pos'] = required_vector(obs, 'door_pos', 3)
        parsed['hinge_qpos'] = required_vector(obs, 'hinge_qpos', 1)
        if getattr(wrapper.base_env_ref.env, 'handle_qpos_addr', None) is not None:
            parsed['handle_qpos'] = required_vector(obs, 'handle_qpos', 1)
    if task == 'Wipe':
        for key in ('wipe_radius', 'proportion_wiped'):
            parsed[key] = required_vector(obs, key, 1)
    if getattr(wrapper, "_static_object_context", None) is None:
        wrapper._static_object_context = static_object_features(wrapper)
    parsed.update({k: v.copy() for k, v in wrapper._static_object_context.items()})
    parsed.update({name: np.zeros(size, np.float32) for name, size in DYNAMIC_FIELDS})
    if task == "Reach":
        parsed["target_pos"] = required_vector(obs, "goal_pos", 3)
    elif task == "Push":
        parsed["target_pos"] = required_vector(obs, "cube_pos", 3)
        parsed["target_quat"] = required_vector(obs, "cube_quat", 4)
    parsed["eef_to_target_pos"] = parsed["target_pos"] - ee
    if task.startswith("Door"):
        parsed["eef_to_secondary_pos"] = parsed["secondary_target_pos"] - ee
    else:
        parsed["eef_to_secondary_pos"] = np.zeros(3, np.float32)
    if task in ("Reach", "Push"):
        parsed["goal_pos"] = required_vector(obs, "goal_pos", 3)
        parsed["eef_to_goal_pos"] = parsed["goal_pos"] - ee
        parsed["goal_valid"][:] = 1
    if task not in ("Reach", "Wipe") and not task.startswith("Door"):
        parsed["target_quat_valid"][:] = 1
    else:
        parsed["target_quat"] = np.array([0, 0, 0, 1], np.float32)
    if not task.startswith("PickPlace"):
        parsed["eef_to_target_quat"] = np.array([0, 0, 0, 1], np.float32)
    if task not in ("Reach", "Wipe"):
        gid = wrapper.model.geom_name2id(PRIMARY_GEOMS[task])
        body = wrapper.model.body_id2name(int(wrapper.model.geom_bodyid[gid]))
        parsed["object_linear_velocity"] = wrapper.sim.data.get_body_xvelp(body).copy()
        parsed["object_angular_velocity"] = wrapper.sim.data.get_body_xvelr(body).copy()
        parsed["object_velocity_valid"][:] = 1
    return parsed


def actor_feature_masks(dynamic, context, config):
    """Validate named exclusions before any environment rollout."""
    masks = {}
    for kind, schemas, names in (("dynamic", dynamic, config.DYNAMIC_FIELDS),
                                  ("context", context, config.CONTEXT_FIELDS)):
        masks[kind] = {node: [] for node in schemas}
        for qualified in names:
            node, sep, feature = qualified.partition(".")
            if not sep or node not in schemas or feature not in field_slices(schemas[node]):
                raise ValueError(f"Unknown privileged {kind} field: {qualified}")
            masks[kind][node].append(field_slices(schemas[node])[feature])
    return masks
