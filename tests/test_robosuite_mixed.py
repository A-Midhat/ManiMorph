"""Mixed joint/OSC control on the robosuite Q2 task set."""

import numpy as np
import pytest

CONFIG = "configs/robosuite_q2/manimorph.yaml"
MIXED = ["JOINT_VELOCITY", "OSC_POSE"]


@pytest.fixture
def q2_cfg():
    from metamorph.config import cfg

    saved = cfg.clone()
    cfg.merge_from_file(CONFIG)
    yield cfg
    cfg.merge_from_other_cfg(saved)


def test_pairing_puts_every_task_robot_pair_under_both_controllers(q2_cfg):
    from tools import train_ppo

    pairs = list(zip(q2_cfg.ROBOSUITE.ENV_NAMES, q2_cfg.ROBOSUITE.TRAINING_MORPHOLOGIES))
    q2_cfg.MORPHBENCH.CONTROLLERS = MIXED
    train_ppo.pair_tasks_and_controllers()
    triples = list(zip(q2_cfg.ROBOSUITE.ENV_NAMES, q2_cfg.ROBOSUITE.TRAINING_MORPHOLOGIES, q2_cfg.ROBOSUITE.CONTROLLERS))
    assert len(pairs) == 15
    assert sorted(triples) == sorted((t, m, c) for t, m in pairs for c in MIXED)


def test_single_controller_fills_every_pair(q2_cfg):
    from tools import train_ppo

    q2_cfg.MORPHBENCH.CONTROLLERS = ["JOINT_VELOCITY"]
    train_ppo.pair_tasks_and_controllers()
    assert q2_cfg.ROBOSUITE.CONTROLLERS == ["JOINT_VELOCITY"] * 15


def _built(env_name, robot, controller):
    from metamorph.algos.ppo.envs import _build_inner_robosuite_stack

    env = _build_inner_robosuite_stack(
        {"env_name": env_name, "robot_names": [robot], "controller_names": [controller], "gripper_types": ["default"]}
    )
    return env, env.reset()


def test_joint_and_osc_share_only_the_gripper_output_and_log_apart(q2_cfg):
    q2_cfg.MORPHBENCH.CONTROLLERS = MIXED
    from tools import train_ppo

    train_ppo.pair_tasks_and_controllers()
    width = q2_cfg.MODEL.TRANSFORMER.DECODER_OUT_DIM
    unmasked, names = {}, {}
    for controller in MIXED:
        env, obs = _built("Lift", "Jaco", controller)
        unmasked[controller] = set(np.flatnonzero(~obs["act_padding_mask"].astype(bool)))
        _, _, _, info = env.step(np.zeros(env.action_space.shape))
        names[controller] = info["name"]
    shared = unmasked["JOINT_VELOCITY"] & unmasked["OSC_POSE"]
    assert len(shared) == 1 and next(iter(shared)) % width == 0
    assert len(unmasked["OSC_POSE"]) == 7
    assert names == {c: f"Jaco_Lift_{c}" for c in MIXED}


def test_single_controller_runs_keep_the_plain_log_name(q2_cfg):
    from tools import train_ppo

    train_ppo.pair_tasks_and_controllers()
    env, _ = _built("Lift", "Jaco", "OSC_POSE")
    _, _, _, info = env.step(np.zeros(env.action_space.shape))
    assert info["name"] == "Jaco_Lift"
