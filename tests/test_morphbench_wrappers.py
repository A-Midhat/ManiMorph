"""MorphBench adapter checks; needs a MorphBench checkout at $MORPHBENCH_ROOT."""

import contextlib
import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("MORPHBENCH_ROOT"), reason="MORPHBENCH_ROOT not set"
)

CONFIG = "configs/morphbench/manimorph.yaml"
# One morphology per joint count present in MorphBench (4, 5, 6 active joints).
MORPHS = {"morph_001": 4, "morph_003": 5, "morph_013": 6}


@pytest.fixture(scope="module", autouse=True)
def morphbench_cfg():
    from metamorph.config import cfg

    saved = cfg.clone()
    cfg.merge_from_file(CONFIG)
    cfg.MORPHBENCH.ROOT = os.environ["MORPHBENCH_ROOT"]
    yield cfg
    cfg.merge_from_other_cfg(saved)


@contextlib.contextmanager
def overridden_cfg(*opts):
    """Applies KEY VALUE config overrides for the block, then restores the config."""
    from metamorph.config import cfg

    saved = cfg.clone()
    cfg.merge_from_list(list(opts))
    try:
        yield cfg
    finally:
        cfg.merge_from_other_cfg(saved)


@pytest.mark.parametrize("morph", MORPHS)
def test_reward_distance_matches_observed_geometry(morph):
    from metamorph.envs.wrappers.morphbench_wrappers import MorphBenchEnvWrapper

    env = MorphBenchEnvWrapper("MorphBenchReach", [morph])
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(5):
        obs, _, _, info = env.step(rng.uniform(-1, 1, env.action_space.shape))
        expected = np.linalg.norm(obs["eef_to_target_pos"])
        assert info["distance_to_target"] == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("task", ["MorphBenchReach", "MorphBenchPush", "MorphBenchWipe"])
@pytest.mark.parametrize("morph, num_joints", MORPHS.items())
def test_node_graph_is_a_kinematic_chain(morph, num_joints, task):
    from metamorph.algos.ppo.envs import _build_inner_robosuite_stack

    env = _build_inner_robosuite_stack({"env_name": task, "robot_names": [morph]})
    obs = env.reset()
    num_nodes = num_joints + 2  # base, one node per joint, end effector
    edges = obs["edges"].reshape(-1, 2)[: num_nodes - 1].astype(int)
    assert edges.tolist() == [[child, child - 1] for child in range(1, num_nodes)]
    assert int((~obs["act_padding_mask"]).sum()) == num_joints


def test_reachable_targets_match_morphbench_constructor():
    import contextlib

    from metamorph.envs.wrappers import morphbench_wrappers as mw

    lynx_cfg = mw.build_lynx_config("MorphBenchReach", "morph_001")
    lynx_cfg.TrainConfig.target_pos_sampling_method = mw.KINEMATIC
    np.random.seed(0)
    with contextlib.chdir(mw.morphbench_root()):
        reference = mw._import_lynx_env_class("MorphBenchReach")(lynx_cfg)
    mw.seed_lynx_rng(0)
    mw._LYNX_ENV_CACHE.clear()
    adapted = mw.get_lynx_env("MorphBenchReach", "morph_001")
    np.testing.assert_array_equal(
        reference.kinematic_reachable_points, adapted.kinematic_reachable_points
    )


@pytest.mark.parametrize("morph", MORPHS)
def test_push_reports_box_to_goal_distance_over_full_episodes(morph):
    from metamorph.envs.wrappers.morphbench_wrappers import MorphBenchEnvWrapper

    env = MorphBenchEnvWrapper("MorphBenchPush", [morph])
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    for step in range(1, 101):
        obs, _, done, info = env.step(rng.uniform(-1, 1, env.action_space.shape))
        box_to_goal = obs["secondary_target_pos"][:2] - obs["target_pos"][:2]
        assert info["distance_to_target"] == pytest.approx(np.linalg.norm(box_to_goal), abs=1e-5)
        if done:
            break
    assert step == 100


def test_push_object_node_carries_box_position():
    from metamorph.algos.ppo.envs import _build_inner_robosuite_stack
    from metamorph.config import cfg
    from metamorph.envs.wrappers import morphbench_wrappers as mw

    env = _build_inner_robosuite_stack({"env_name": "MorphBenchPush", "robot_names": ["morph_013"]})
    obs = env.reset()
    lynx = mw.get_lynx_env("MorphBenchPush", "morph_013")
    box_pos = lynx.data.xpos[lynx._box_body_id] - lynx.body_pos
    object_node = obs["proprioceptive"].reshape(cfg.MODEL.MAX_LIMBS, -1)[-1]
    np.testing.assert_allclose(object_node[:3], box_pos, atol=1e-5)


def test_lynx_rng_is_seeded_per_env_and_leaves_global_stream_alone():
    from metamorph.envs.wrappers.morphbench_wrappers import MorphBenchEnvWrapper

    env = MorphBenchEnvWrapper("MorphBenchPush", ["morph_013"])

    def goal_after_seed(seed):
        env.seed(seed)
        return tuple(env.reset()["secondary_target_pos"][:2])

    assert len({goal_after_seed(seed) for seed in (1, 2, 3)}) == 3
    assert goal_after_seed(1) == goal_after_seed(1)

    np.random.seed(0)
    expected = np.random.permutation(16)
    np.random.seed(0)
    env.reset()
    np.testing.assert_array_equal(np.random.permutation(16), expected)


def test_make_env_seed_reaches_morphbench():
    from metamorph.algos.ppo.envs import make_env
    from metamorph.envs.wrappers import morphbench_wrappers as mw

    morph_cfgs = [
        {"env_name": "MorphBenchPush", "robot_names": [morph]} for morph in ("morph_001", "morph_013")
    ]
    make_env("Robosuite-v0", seed=100, rank=3, all_morph_cfg=morph_cfgs)()
    np.testing.assert_array_equal(
        mw._LYNX_RNG["state"][1], np.random.RandomState(103).get_state()[1]
    )


def test_push_object_node_context_has_box_size():
    from metamorph.algos.ppo.envs import _build_inner_robosuite_stack
    from metamorph.config import cfg

    env = _build_inner_robosuite_stack({"env_name": "MorphBenchPush", "robot_names": ["morph_013"]})
    obs = env.reset()
    object_context = obs["context"].reshape(cfg.MODEL.MAX_LIMBS, -1)[-1]
    np.testing.assert_allclose(object_context[7:10], [0.2, 0.2, 0.2], atol=1e-6)


def test_push_box_scales_reach_the_sim_and_object_node(morphbench_cfg):
    import mujoco

    from metamorph.algos.ppo.envs import _build_inner_robosuite_stack
    from metamorph.envs.wrappers.morphbench_wrappers import get_lynx_env

    scales = ("MORPHBENCH.BOX_SCALE", 1.5, "MORPHBENCH.BOX_DENSITY_SCALE", 2.0, "MORPHBENCH.BOX_FRICTION_SCALE", 3.0)
    with overridden_cfg(*scales):
        env = _build_inner_robosuite_stack({"env_name": "MorphBenchPush", "robot_names": ["morph_013"]})
        obs = env.reset()
        lynx = get_lynx_env("MorphBenchPush", "morph_013")
    model = lynx.model
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "push_box_geom")
    np.testing.assert_allclose(model.geom_size[geom], [0.15, 0.15, 0.15])
    assert model.geom_friction[geom][0] == pytest.approx(0.3)
    # Nominal 0.2 kg box: 1.5^3 volume at twice the density.
    geom_mass = model.body_mass[model.geom_bodyid[geom]]
    assert geom_mass == pytest.approx(0.2 * 1.5**3 * 2.0, rel=0.1)
    object_context = obs["context"].reshape(morphbench_cfg.MODEL.MAX_LIMBS, -1)[-1]
    np.testing.assert_allclose(object_context[7:10], [0.3, 0.3, 0.3], atol=1e-6)


def test_wipe_resets_home_after_motion_and_tracks_remaining_markers():
    from metamorph.envs.wrappers.morphbench_wrappers import MorphBenchEnvWrapper

    env = MorphBenchEnvWrapper("MorphBenchWipe", ["morph_013"])
    env.reset()
    rng = np.random.default_rng(0)
    for _ in range(40):
        env.step(rng.uniform(-1, 1, env.action_space.shape))
    obs = env.reset()
    np.testing.assert_allclose(env.lynx.data.qpos[env._qvel_adr], 0.0, atol=1e-9)

    lynx = env.lynx
    markers = np.array([lynx.data.xpos[b] - lynx.body_pos for b in lynx._marker_body_ids])
    np.testing.assert_allclose(obs["target_pos"], markers.mean(axis=0), atol=1e-5)
    lynx._apply_wipe([0, 1])
    obs = env._observation(lynx._get_observation())
    np.testing.assert_allclose(obs["target_pos"], markers[2:].mean(axis=0), atol=1e-5)
    assert obs["proportion_wiped"][0] == pytest.approx(2 / lynx.num_markers)


def test_wipe_board_perturbations_reach_the_sim():
    import mujoco

    from metamorph.envs.wrappers.morphbench_wrappers import (
        MorphBenchEnvWrapper,
        get_lynx_env,
    )

    nominal = get_lynx_env("MorphBenchWipe", "morph_013")
    board = mujoco.mj_name2id(nominal.model, mujoco.mjtObj.mjOBJ_GEOM, "whiteboard_top")
    nominal_friction = nominal.model.geom_friction[board][0]
    nominal_z = nominal.model.geom_pos[board][2] + nominal.model.body_pos[nominal.model.geom_bodyid[board]][2]
    opts = ("MORPHBENCH.BOARD_FRICTION_SCALE", 2.0, "MORPHBENCH.BOARD_HEIGHT_OFFSET", 0.02, "MORPHBENCH.NUM_MARKERS", 16)
    with overridden_cfg(*opts):
        env = MorphBenchEnvWrapper("MorphBenchWipe", ["morph_013"])
        obs = env.reset()
        env.step(np.zeros(env.action_space.shape))
    model = env.lynx.model
    assert model.geom_friction[board][0] == pytest.approx(2 * nominal_friction)
    z = model.geom_pos[board][2] + model.body_pos[model.geom_bodyid[board]][2]
    assert z == pytest.approx(nominal_z + 0.02)
    assert env.lynx.num_markers == len(env.lynx._marker_body_ids) == 16
    assert obs["proportion_wiped"][0] == 0.0


WIPE_BOARDS = ("MORPHBENCH.WIPE_BOARDS_FILE", "configs/morphbench/wipe_boards.json")
WIPE_BOARD_HOMES = ("MORPHBENCH.HOME_POSES_FILE", "configs/morphbench/home_poses_wipe_boards.json")


def test_wipe_boards_file_places_each_arms_board_and_markers():
    import json
    from pathlib import Path

    from metamorph.envs.wrappers.morphbench_wrappers import MorphBenchEnvWrapper

    center = json.loads(Path(WIPE_BOARDS[1]).read_text())["morph_001"]
    with overridden_cfg(*WIPE_BOARDS, "MORPHBENCH.BOARD_HEIGHT_OFFSET", 0.02):
        env = MorphBenchEnvWrapper("MorphBenchWipe", ["morph_001"])
        obs = env.reset()
    lynx = env.lynx
    np.testing.assert_allclose(lynx._board_center_world - lynx.body_pos, np.add(center, [0, 0, 0.02]))
    marker_height = lynx.board_half_size[2] + lynx.MARKER_HALF_HEIGHT + lynx.MARKER_SURFACE_OFFSET
    np.testing.assert_allclose(obs["target_pos"][2], center[2] + 0.02 + marker_height, atol=1e-5)


def _scripted_wipe_fraction(morph: str, episodes: int) -> float:
    """Mean fraction of markers wiped by driving the wiper just above the nearest unwiped marker."""
    from metamorph.envs.wrappers.morphbench_wrappers import (
        MorphBenchEnvWrapper,
        seed_lynx_rng,
    )

    seed_lynx_rng(0)
    env = MorphBenchEnvWrapper("MorphBenchWipe", [morph], ["OSC_POSITION"])
    lynx = env.lynx
    markers = np.array(lynx._marker_body_ids)
    wiped = 0.0
    for episode in range(episodes):
        env.reset(seed=episode)
        done = False
        while not done:
            wiper = lynx.data.geom_xpos[lynx._wiper_geom_id]
            left = lynx.data.xpos[markers[~lynx._wiped_marker_mask]] + [0, 0, 0.02]
            goal = left[np.argmin(np.linalg.norm(left - wiper, axis=1))]
            _, _, done, _ = env.step(np.clip((goal - wiper) / 0.05, -1, 1))
        wiped += lynx._wiped_marker_mask.mean() / episodes
    return wiped


@pytest.mark.parametrize("morph", ["morph_012", "morph_013"])
def test_wipe_boards_make_an_out_of_reach_arm_wipe(morph, cartesian_cfg):
    cartesian_cfg.MORPHBENCH.IK_MODE = "position"
    assert _scripted_wipe_fraction(morph, episodes=2) == 0.0
    with overridden_cfg(*WIPE_BOARDS, *WIPE_BOARD_HOMES):
        assert _scripted_wipe_fraction(morph, episodes=2) >= 0.5


@pytest.fixture
def cartesian_cfg():
    with overridden_cfg("MORPHBENCH.HOME_POSE", "manipulable", "MODEL.TRANSFORMER.DECODER_OUT_DIM", 3) as cfg:
        yield cfg


@pytest.mark.parametrize("ik_mode", ["tilt_hold", "position"])
@pytest.mark.parametrize("morph", MORPHS)
def test_cartesian_actions_steer_the_tip_from_the_home_pose(morph, ik_mode, cartesian_cfg):
    from metamorph.envs.wrappers.morphbench_wrappers import (
        MorphBenchEnvWrapper,
        home_pose_deg,
    )

    cartesian_cfg.MORPHBENCH.IK_MODE = ik_mode
    env = MorphBenchEnvWrapper("MorphBenchPush", [morph], ["OSC_POSITION"])
    assert env.action_space.shape == (3,)
    for direction in np.eye(3):
        obs = env.reset()
        np.testing.assert_allclose(
            np.degrees(env.lynx.data.qpos[env._qvel_adr]), home_pose_deg("MorphBenchPush", morph), atol=1e-6
        )
        goal = obs["robot0_eef_pos"] + 0.05 * direction
        for _ in range(10):
            obs, *_ = env.step(np.clip((goal - obs["robot0_eef_pos"]) / 0.05, -1, 1))
        assert np.linalg.norm(goal - obs["robot0_eef_pos"]) < 0.02


def _scripted_reach_success(morph: str, episodes: int) -> float:
    """Success rate of a closed-loop straight-line Cartesian reach from a fixed seed."""
    from metamorph.envs.wrappers.morphbench_wrappers import (
        MorphBenchEnvWrapper,
        seed_lynx_rng,
    )

    seed_lynx_rng(0)
    env = MorphBenchEnvWrapper("MorphBenchReach", [morph], ["OSC_POSITION"])
    successes = 0
    for episode in range(episodes):
        obs, done = env.reset(seed=episode), False
        while not done:
            obs, _, done, info = env.step(np.clip(obs["eef_to_target_pos"] / 0.05, -1, 1))
        successes += info["success"]
    return successes / episodes


@pytest.mark.parametrize("morph, min_success", [("morph_001", 0.5), ("morph_003", 0.8), ("morph_013", 0.8)])
def test_position_ik_scripted_reach_succeeds(morph, min_success, cartesian_cfg):
    cartesian_cfg.MORPHBENCH.IK_MODE = "position"
    assert _scripted_reach_success(morph, episodes=10) >= min_success


@pytest.mark.parametrize("ik_mode", ["tilt_hold", "position"])
def test_cartesian_joint_steps_respect_the_per_step_limit(ik_mode, cartesian_cfg, monkeypatch):
    from metamorph.envs.wrappers.morphbench_wrappers import MorphBenchEnvWrapper

    cartesian_cfg.MORPHBENCH.IK_MODE = ik_mode
    env = MorphBenchEnvWrapper("MorphBenchReach", ["morph_013"], ["OSC_POSITION"])
    commands = []
    lynx_step = env.lynx.step
    monkeypatch.setattr(env.lynx, "step", lambda command: commands.append(command) or lynx_step(command))
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(30):
        env.step(rng.choice([-1.0, 1.0], 3))
    assert np.max(np.abs(commands) / env._command_scale) <= 1.0 + 1e-6


def test_cartesian_hand_node_carries_the_three_action_scalars(cartesian_cfg):
    from metamorph.algos.ppo.envs import _build_inner_robosuite_stack

    env = _build_inner_robosuite_stack(
        {"env_name": "MorphBenchPush", "robot_names": ["morph_013"], "controller_names": ["OSC_POSITION"]}
    )
    obs = env.reset()
    unmasked = np.flatnonzero(~obs["act_padding_mask"])
    hand_node = 6 + 1  # base, six joint links, then the hand
    np.testing.assert_array_equal(unmasked, hand_node * 3 + np.arange(3))


def _place_box(lynx, xy, quat):
    """Puts the push box at a table-height XY pose and recomputes the scene."""
    import mujoco

    adr = lynx._box_qpos_adr
    lynx.data.qpos[adr : adr + 3] = [*xy, lynx.target_pos[2]]
    lynx.data.qpos[adr + 3 : adr + 7] = quat
    lynx.data.qvel[lynx._box_qvel_adr : lynx._box_qvel_adr + 6] = 0.0
    mujoco.mj_forward(lynx.model, lynx.data)


def test_isaac_push_reward_terms():
    from metamorph.envs.wrappers import morphbench_wrappers as mw

    with overridden_cfg("MORPHBENCH.PUSH_REWARD", "isaac"):
        env = mw.MorphBenchEnvWrapper("MorphBenchPush", ["morph_010"])
        env.reset(seed=0)
        lynx = env.lynx
        zero = np.zeros(env.action_space.shape, dtype=np.float32)
        terms = {"action": zero, "prev_action": zero, "terminated": False}

        _place_box(lynx, lynx.target_pos[:2], lynx.target_quat)
        at_goal = mw.isaac_push_reward(lynx, **terms)
        _place_box(lynx, lynx.target_pos[:2] + [0.1, 0.0], lynx.target_quat)
        off_goal = mw.isaac_push_reward(lynx, **terms)
        # Moving the box 10 cm off the goal drops the success bonus and adds 0.3 * 0.1 of distance penalty;
        # the end-effector terms change with it.
        ee = lynx.data.site_xpos[lynx.robot.get_info()[2]]
        ee_terms = lambda box: -0.2 * np.linalg.norm(box - ee) + 0.1 * (1 - np.tanh(np.linalg.norm(box - ee) / 0.05))
        box_off = lynx.target_pos + [0.1, 0.0, 0.0]
        expected_gap = 20.0 + 0.3 * 0.1 + ee_terms(lynx.target_pos) - ee_terms(box_off)
        assert at_goal - off_goal == pytest.approx(expected_gap, abs=1e-3)
        assert mw.isaac_push_reward(lynx, zero, zero, True) == pytest.approx(off_goal - 50.0)
        one = np.ones_like(zero)
        assert mw.isaac_push_reward(lynx, one, zero, False) < off_goal


def test_isaac_push_contact_penalty_spares_the_end_effector_and_its_link():
    import mujoco

    from metamorph.envs.wrappers import morphbench_wrappers as mw

    env = mw.MorphBenchEnvWrapper("MorphBenchPush", ["morph_010"])
    env.reset(seed=0)
    model = env.lynx.model
    names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in mw._push_contact_bodies(env.lynx)}
    assert "lynx_base" in names and "joint1" in names
    assert names.isdisjoint({"ee_cylinder", "joint6", "push_box", "world", "target_viz"})


def test_push_reward_defaults_to_morphbench_mujoco_reward():
    from metamorph.envs.wrappers.morphbench_wrappers import MorphBenchEnvWrapper

    env = MorphBenchEnvWrapper("MorphBenchPush", ["morph_001"])
    env.reset(seed=0)
    _, reward, _, info = env.step(np.zeros(env.action_space.shape))
    assert reward == pytest.approx(info["raw_reward"]) and reward > 5.0


@pytest.mark.parametrize("mode", ["morphbench", "decreasing", "off"])
def test_reach_table_penalty_modes(mode):
    from metamorph.envs.wrappers.morphbench_wrappers import (
        MorphBenchEnvWrapper,
        decreasing_table_cost,
    )

    with overridden_cfg("MORPHBENCH.REACH_TABLE_PENALTY", mode):
        lynx = MorphBenchEnvWrapper("MorphBenchReach", ["morph_013"]).lynx
    assert lynx.collision_detection == (mode != "off")
    patched = getattr(lynx._check_self_collision_totable_soft, "func", None) is decreasing_table_cost
    assert patched == (mode == "decreasing")


def test_decreasing_table_cost_grows_as_joints_near_the_table():
    from metamorph.envs.wrappers.morphbench_wrappers import (
        MorphBenchEnvWrapper,
        decreasing_table_cost,
        table_joint_heights,
    )

    env = MorphBenchEnvWrapper("MorphBenchReach", ["morph_013"])
    env.reset(seed=0)
    lynx = env.lynx
    base = list(lynx.body_pos)
    lowest = table_joint_heights(lynx).min()
    costs = {}
    try:
        for clearance in (0.14, 0.005):  # m from the lowest joint down to the table
            lynx.body_pos[2] = base[2] + lowest - clearance
            costs[clearance] = (decreasing_table_cost(lynx), type(lynx)._check_self_collision_totable_soft(lynx))
    finally:
        lynx.body_pos[:] = base
    ours_far, theirs_far = costs[0.14]
    ours_near, theirs_near = costs[0.005]
    assert ours_near > ours_far and ours_near > 0.8
    assert theirs_near < theirs_far


def test_node_context_scale_is_per_node_type_max_abs():
    from metamorph.envs.wrappers.morphbench_wrappers import node_context_scale

    arm = [0, 1, 0, 0, 3.0, 50.0]
    obj = [0, 0, 0, 1, -0.5, 0.2]
    padding = [0, 0, 0, 0, 0.0, 0.0]
    contexts = np.array([[arm, obj, padding], [[0, 1, 0, 0, -1.0, 5.0], obj, padding]])
    scale = node_context_scale(contexts)
    assert scale.shape == (4, 6)
    np.testing.assert_allclose(scale[1], [1, 1, 1, 1, 3.0, 50.0])
    np.testing.assert_allclose(scale[3], [1, 1, 1, 1, 0.5, 0.2])
    np.testing.assert_allclose(scale[0], np.ones(6))


def test_scale_node_context_leaves_one_hot_and_padding_nodes():
    from metamorph.envs.wrappers.morphbench_wrappers import scale_node_context

    scale = np.ones((4, 6))
    scale[1, 4:] = [3.0, 50.0]
    context = np.array([[0, 1, 0, 0, 3.0, 25.0], [0, 0, 0, 0, 7.0, 7.0]], dtype=np.float32).ravel()
    scaled = scale_node_context(context, scale).reshape(2, 6)
    np.testing.assert_allclose(scaled[0], [0, 1, 0, 0, 1.0, 0.5])
    np.testing.assert_allclose(scaled[1], [0, 0, 0, 0, 7.0, 7.0])


def test_context_scale_reaches_the_built_stack():
    from metamorph.algos.ppo.envs import _build_inner_robosuite_stack

    raw = _build_inner_robosuite_stack({"env_name": "MorphBenchReach", "robot_names": ["morph_013"]})
    raw.seed(3)
    raw_context = raw.reset()["context"].reshape(-1, 18)
    scale = np.ones((4, 18))
    scale[1, 8] = 50.0
    with overridden_cfg("MORPHBENCH.CONTEXT_SCALE", scale.tolist()):
        env = _build_inner_robosuite_stack({"env_name": "MorphBenchReach", "robot_names": ["morph_013"]})
        env.seed(3)
        context = env.reset()["context"].reshape(-1, 18)
    arm_nodes = raw_context[:, 1] == 1
    assert arm_nodes.any() and np.abs(raw_context[arm_nodes, 8]).max() > 1
    np.testing.assert_allclose(context[arm_nodes, 8], raw_context[arm_nodes, 8] / 50.0, rtol=1e-6)
    np.testing.assert_allclose(context[~arm_nodes], raw_context[~arm_nodes], rtol=1e-6)


def test_training_setup_fills_context_scale_from_training_morphs():
    from tools import train_ppo

    with overridden_cfg(
        "MORPHBENCH.NORMALIZE_CONTEXT", True,
        "MORPHBENCH.TASKS", ["MorphBenchReach"],
        "ROBOSUITE.TRAINING_MORPHOLOGIES", ["morph_001", "morph_013"],
    ) as cfg:
        train_ppo.pair_morphbench_tasks()
        train_ppo.set_morphbench_context_scale()
        scale = np.array(cfg.MORPHBENCH.CONTEXT_SCALE)
    assert scale.shape == (4, 18)
    assert scale[1].max() > 1 and np.all(scale > 0)
    np.testing.assert_allclose(scale[:, :4], np.ones((4, 4)))


MIXED = ("MORPHBENCH.CONTROLLERS", ["JOINT_VELOCITY", "OSC_POSITION"])


def test_pairing_crosses_tasks_morphs_and_controllers():
    from tools import train_ppo

    with overridden_cfg(
        *MIXED,
        "MODEL.TRANSFORMER.DECODER_OUT_DIM", 3,
        "MORPHBENCH.TASKS", ["MorphBenchReach", "MorphBenchWipe"],
        "ROBOSUITE.TRAINING_MORPHOLOGIES", ["morph_001", "morph_013"],
    ) as cfg:
        train_ppo.pair_morphbench_tasks()
        triples = list(zip(cfg.ROBOSUITE.ENV_NAMES, cfg.ROBOSUITE.TRAINING_MORPHOLOGIES, cfg.ROBOSUITE.CONTROLLERS))
    assert len(triples) == 8
    assert set(triples) == {
        (t, m, c)
        for t in ("MorphBenchReach", "MorphBenchWipe")
        for m in ("morph_001", "morph_013")
        for c in ("JOINT_VELOCITY", "OSC_POSITION")
    }


def test_controllers_reject_a_decoder_too_narrow_for_cartesian():
    from metamorph.envs.wrappers.morphbench_wrappers import morphbench_controllers

    with (
        overridden_cfg(*MIXED, "MODEL.TRANSFORMER.DECODER_OUT_DIM", 1),
        pytest.raises(ValueError, match="DECODER_OUT_DIM"),
    ):
        morphbench_controllers()


def test_joint_and_cartesian_read_disjoint_node_outputs(cartesian_cfg):
    from metamorph.algos.ppo.envs import _build_inner_robosuite_stack

    unmasked = {}
    for controller in ("JOINT_VELOCITY", "OSC_POSITION"):
        env = _build_inner_robosuite_stack(
            {"env_name": "MorphBenchReach", "robot_names": ["morph_013"], "controller_names": [controller]}
        )
        unmasked[controller] = set(np.flatnonzero(~env.reset()["act_padding_mask"]))
    arm_nodes = np.arange(1, 7)  # base, then six joint links
    assert unmasked["JOINT_VELOCITY"] == set(arm_nodes * 3)
    assert unmasked["OSC_POSITION"] == set(7 * 3 + np.arange(3))
