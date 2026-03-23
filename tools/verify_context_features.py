#!/usr/bin/env python3
"""
Verify that context features (joint_damping, joint_frictionloss, joint_armature)
are correctly extracted from MuJoCo for all 4 robots.

This script instantiates each robot in a Lift environment, creates the wrapper
chain, calls reset(), and checks that extracted context features match the
direct MuJoCo model queries.

Usage:
    python tools/verify_context_features.py
"""

import sys
import os
import numpy as np

# Add project root to path (same pattern as other tools/ scripts)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metamorph.config import cfg
from metamorph.envs.wrappers.robosuite_wrappers import (
    RobosuiteEnvWrapper,
    RobosuiteNodeCentricObservation,
)


ROBOTS = ["Sawyer", "Jaco", "IIWA", "Kinova3"]
ENV_NAME = "Lift"
CONTROLLER = "OSC_POSE"

# Context feature layout for 'arm' nodes (from context_feat_cfg):
#   node_type_encoding(4) + joint_type(1) + joint_limits(2)
#   + joint_damping(1) + joint_frictionloss(1) + joint_armature(1)
#   + body_mass(1) + body_inertia_diag(3) + geom_type(1) + geom_size(3)
ARM_CONTEXT_OFFSET_DAMPING = 7       # 4+1+2 = 7
ARM_CONTEXT_OFFSET_FRICTION = 8      # 7+1
ARM_CONTEXT_OFFSET_ARMATURE = 9      # 8+1


def verify_robot(robot_name):
    """Verify context features for one robot. Returns (pass, messages)."""
    messages = []
    all_pass = True

    # Set minimal config for the wrapper chain
    cfg.MODEL.TYPE = "transformer"
    cfg.MODEL.MAX_LIMBS = 11
    cfg.MODEL.MAX_JOINTS = 10
    cfg.MODEL.ADD_OBJECT_NODE = False  # Keep it simple for verification
    cfg.MODEL.OBJECT_POSE_IN_CONTEXT = False
    cfg.MODEL.TASK_EMBED_DIM = 0
    cfg.ROBOSUITE.GRIPPER_DIM = 1
    cfg.ROBOSUITE.PICKPLACE_OBS_TARGET = False
    cfg.ROBOSUITE.PICKPLACE_REWARD_SHAPING = False

    robosuite_args = {
        "has_renderer": False,
        "has_offscreen_renderer": False,
        "ignore_done": True,
        "use_camera_obs": False,
        "control_freq": 20,
        "horizon": 10,
        "reward_shaping": True,
        "reward_scale": 1.0,
    }

    try:
        base_env = RobosuiteEnvWrapper(
            env_name=ENV_NAME,
            robot_names=robot_name,
            controller_names=CONTROLLER,
            horizon=10,
            robosuite_args=robosuite_args,
        )
        wrapped_env = RobosuiteNodeCentricObservation(base_env)
        obs = wrapped_env.reset()
    except Exception as e:
        messages.append(f"  ERROR: Failed to create/reset env for {robot_name}: {e}")
        return False, messages

    # Access the MuJoCo model directly
    model = wrapped_env.model
    context_obs_size = wrapped_env.context_obs_size

    # Get the context array (MAX_LIMBS x context_obs_size)
    context_flat = obs["context"]
    context_2d = context_flat.reshape(wrapped_env.global_max_limbs, context_obs_size)

    # Get robot node structure
    robot_nodes = wrapped_env.nodes_per_robot_instance[0]
    local_to_jnt = wrapped_env.local_node_idx_to_mujoco_joint_ids_per_robot[0]
    node_start = wrapped_env.node_start_indices[0]

    messages.append(f"\n  {'Node':>4} | {'Body Name':<30} | {'Type':<8} | "
                    f"{'Damping':>10} {'(MuJoCo)':>10} | "
                    f"{'Friction':>10} {'(MuJoCo)':>10} | "
                    f"{'Armature':>10} {'(MuJoCo)':>10} | {'OK?'}")
    messages.append(f"  {'----':>4}-+-{'-----':->30}-+-{'----':->8}-+-"
                    f"{'-------':->10}-{'--------':->10}-+-"
                    f"{'--------':->10}-{'--------':->10}-+-"
                    f"{'--------':->10}-{'--------':->10}-+-----")

    for local_idx, (body_name, node_type) in enumerate(robot_nodes):
        if node_type != "arm":
            continue

        global_idx = node_start + local_idx
        ctx_vec = context_2d[global_idx]

        extracted_damping = ctx_vec[ARM_CONTEXT_OFFSET_DAMPING]
        extracted_friction = ctx_vec[ARM_CONTEXT_OFFSET_FRICTION]
        extracted_armature = ctx_vec[ARM_CONTEXT_OFFSET_ARMATURE]

        # Get ground-truth from MuJoCo
        mujoco_jnt_ids = local_to_jnt.get(local_idx, [])
        if not mujoco_jnt_ids:
            messages.append(f"  {local_idx:>4} | {body_name:<30} | {node_type:<8} | "
                            f"{'N/A':>10} {'N/A':>10} | "
                            f"{'N/A':>10} {'N/A':>10} | "
                            f"{'N/A':>10} {'N/A':>10} | SKIP (no joint)")
            continue

        j_id = mujoco_jnt_ids[0]
        dof_adr = model.jnt_dofadr[j_id]
        mj_damping = float(model.dof_damping[dof_adr])
        mj_friction = float(model.dof_frictionloss[dof_adr])
        mj_armature = float(model.dof_armature[dof_adr])

        # Check values
        damping_ok = np.isclose(extracted_damping, mj_damping, atol=1e-6)
        armature_ok = np.isclose(extracted_armature, mj_armature, atol=1e-6)
        friction_ok = np.isclose(extracted_friction, mj_friction, atol=1e-6)

        # damping and armature must be non-zero
        damping_nonzero = abs(mj_damping) > 1e-12
        armature_nonzero = abs(mj_armature) > 1e-12

        node_pass = damping_ok and armature_ok and friction_ok and damping_nonzero and armature_nonzero
        if not node_pass:
            all_pass = False

        status = "PASS" if node_pass else "FAIL"
        messages.append(f"  {local_idx:>4} | {body_name:<30} | {node_type:<8} | "
                        f"{extracted_damping:>10.6f} {mj_damping:>10.6f} | "
                        f"{extracted_friction:>10.6f} {mj_friction:>10.6f} | "
                        f"{extracted_armature:>10.6f} {mj_armature:>10.6f} | {status}")

    # Clean up
    try:
        wrapped_env.close()
    except Exception:
        pass

    return all_pass, messages


def main():
    overall_pass = True

    print("=" * 120)
    print("Context Feature Verification: joint_damping, joint_frictionloss, joint_armature")
    print("=" * 120)

    for robot in ROBOTS:
        print(f"\n--- {robot} ---")
        robot_pass, messages = verify_robot(robot)
        for msg in messages:
            print(msg)
        if robot_pass:
            print(f"\n  Result: {robot} PASSED")
        else:
            print(f"\n  Result: {robot} FAILED")
            overall_pass = False

    print("\n" + "=" * 120)
    if overall_pass:
        print("OVERALL: ALL ROBOTS PASSED -- context features correctly extracted")
        print("=" * 120)
        sys.exit(0)
    else:
        print("OVERALL: SOME ROBOTS FAILED -- context features NOT correctly extracted")
        print("=" * 120)
        sys.exit(1)


if __name__ == "__main__":
    main()
