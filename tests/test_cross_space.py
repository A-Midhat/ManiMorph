"""Checks for training the non-executed control space on the kinematically equivalent action."""

import contextlib
import os

import numpy as np
import pytest
import torch
from torch.distributions import Normal

from metamorph.algos.ppo.cross_space import MAX_AWR_WEIGHT, cross_space_loss

NAN = float("nan")
needs_morphbench = pytest.mark.skipif(
    not os.environ.get("MORPHBENCH_ROOT"), reason="MORPHBENCH_ROOT not set"
)
MORPHS = {"morph_001": 4, "morph_003": 5, "morph_013": 6}


def _policy(mu):
    return Normal(mu, torch.ones_like(mu))


def test_loss_only_reaches_target_slots():
    mu = torch.zeros(2, 4, requires_grad=True)
    equiv = torch.tensor([[0.5, NAN, NAN, -0.5], [NAN, 0.3, NAN, NAN]])
    for mode in ("awr", "consistency"):
        mu.grad = None
        loss, _ = cross_space_loss(
            _policy(mu), equiv, torch.zeros(2, 1), mode, beta=1.0
        )
        loss.backward()
        assert torch.all(mu.grad[torch.isnan(equiv)] == 0)
        assert torch.all(mu.grad[~torch.isnan(equiv)] != 0)


def test_consistency_is_zero_when_the_mean_is_the_target():
    equiv = torch.tensor([[0.5, NAN, -0.25]])
    mu = torch.nan_to_num(equiv)
    loss, stats = cross_space_loss(
        _policy(mu), equiv, torch.zeros(1, 1), "consistency", beta=1.0
    )
    assert loss.item() == 0.0 and stats["cross_sq_err"] == 0.0


def test_awr_weights_samples_by_exponentiated_advantage():
    equiv = torch.tensor([[0.5], [0.5]])
    grads = []
    for adv in ([0.0, 1.0], [0.0, 10.0]):
        mu = torch.zeros(2, 1, requires_grad=True)
        loss, _ = cross_space_loss(
            _policy(mu), equiv, torch.tensor(adv).view(2, 1), "awr", beta=1.0
        )
        loss.backward()
        grads.append(mu.grad.view(-1))
    np.testing.assert_allclose((grads[0][1] / grads[0][0]).item(), np.e, rtol=1e-5)
    np.testing.assert_allclose(
        (grads[1][1] / grads[1][0]).item(), MAX_AWR_WEIGHT, rtol=1e-5
    )


def test_samples_without_targets_do_not_dilute_the_loss():
    mu = torch.zeros(1, 2)
    one = cross_space_loss(
        _policy(mu), torch.tensor([[0.5, NAN]]), torch.zeros(1, 1), "consistency", 1.0
    )[0]
    mu = torch.zeros(2, 2)
    equiv = torch.tensor([[0.5, NAN], [NAN, NAN]])
    two = cross_space_loss(_policy(mu), equiv, torch.zeros(2, 1), "consistency", 1.0)[0]
    assert one.item() == two.item() == 0.25


@pytest.mark.parametrize("mode", ["", "log"])
def test_off_and_log_modes_add_no_loss(mode):
    mu = torch.zeros(1, 2, requires_grad=True)
    loss, stats = cross_space_loss(
        _policy(mu), torch.tensor([[0.5, NAN]]), torch.zeros(1, 1), mode, 1.0
    )
    assert loss.item() == 0.0 and not loss.requires_grad
    assert "cross_logp" in stats


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="CROSS_SPACE.MODE"):
        cross_space_loss(
            _policy(torch.zeros(1, 1)), torch.zeros(1, 1), torch.zeros(1, 1), "ppo", 1.0
        )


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


def test_buffer_keeps_equivalent_actions_aligned_with_actions():
    import gym

    from metamorph.algos.ppo.buffer import Buffer

    opts = (
        "PPO.CROSS_SPACE.MODE",
        "awr",
        "PPO.TIMESTEPS",
        4,
        "PPO.NUM_ENVS",
        3,
        "PPO.BATCH_SIZE",
        6,
    )
    with overridden_cfg(*opts):
        space = gym.spaces.Dict({"act_padding_mask": gym.spaces.Box(0, 1, (2,), bool)})
        buffer = Buffer(space, (2,))
        for t in range(4):
            act = torch.arange(3 * 2, dtype=torch.float32).view(3, 2) + 10 * t
            obs = {"act_padding_mask": torch.zeros(3, 2)}
            buffer.insert(
                obs, act, *[torch.zeros(3, 1)] * 5, None, None, [0, 0, 0], equiv=-act
            )
        for batch in buffer.get_sampler(torch.zeros(4, 3, 1)):
            torch.testing.assert_close(batch["equiv"], -batch["act"])


@pytest.fixture(scope="module")
def morphbench_cfg():
    from metamorph.config import cfg

    saved = cfg.clone()
    cfg.merge_from_file("configs/morphbench/manimorph.yaml")
    cfg.MORPHBENCH.ROOT = os.environ["MORPHBENCH_ROOT"]
    cfg.merge_from_list(
        [
            "MORPHBENCH.HOME_POSE", "manipulable", "MORPHBENCH.IK_MODE", "position",
            "MODEL.TRANSFORMER.DECODER_OUT_DIM", 3, "PPO.CROSS_SPACE.MODE", "awr",
        ]
    )  # fmt: skip
    yield cfg
    cfg.merge_from_other_cfg(saved)


def _stack(morph, controller):
    from metamorph.algos.ppo.envs import _build_inner_robosuite_stack

    return _build_inner_robosuite_stack(
        {
            "env_name": "MorphBenchReach",
            "robot_names": [morph],
            "controller_names": [controller],
        }
    )


def _base(env):
    from metamorph.envs.wrappers.morphbench_wrappers import MorphBenchEnvWrapper

    while not isinstance(env, MorphBenchEnvWrapper):
        env = env.env
    return env


@needs_morphbench
@pytest.mark.parametrize("morph", MORPHS)
def test_equivalent_action_fills_exactly_the_other_spaces_slots(morph, morphbench_cfg):
    unmasked = {}
    for controller in ("JOINT_VELOCITY", "OSC_POSITION"):
        env = _stack(morph, controller)
        obs = env.reset()
        unmasked[controller] = set(np.flatnonzero(~obs["act_padding_mask"]))
        _, _, _, info = env.step(
            np.random.default_rng(0).uniform(-1, 1, env.action_space.shape)
        )
        filled = set(np.flatnonzero(np.isfinite(info["equiv_action"])))
        other = "OSC_POSITION" if controller == "JOINT_VELOCITY" else "JOINT_VELOCITY"
        unmasked[f"{other}_filled"] = filled
    assert unmasked["JOINT_VELOCITY_filled"] == unmasked["JOINT_VELOCITY"]
    assert unmasked["OSC_POSITION_filled"] == unmasked["OSC_POSITION"]


@needs_morphbench
@pytest.mark.parametrize("morph", MORPHS)
def test_cartesian_to_joint_equivalent_reproduces_the_step(morph, morphbench_cfg):
    """Executing the joint equivalent of a Cartesian action from the same state lands on the same joints."""
    rng = np.random.default_rng(1)
    cartesian, joint = (
        _base(_stack(morph, "OSC_POSITION")),
        _base(_stack(morph, "JOINT_VELOCITY")),
    )
    slots = joint._equivalent.joint_slots
    for _ in range(3):
        cartesian.reset()
        _, _, _, info = cartesian.step(rng.uniform(-1, 1, 3))
        after_cartesian = cartesian.lynx.data.qpos[cartesian._qvel_adr].copy()
        joint.reset()
        joint.step(info["equiv_action"][slots])
        np.testing.assert_allclose(
            joint.lynx.data.qpos[joint._qvel_adr], after_cartesian, atol=1e-9
        )
        assert np.all(np.abs(info["equiv_action"][slots]) <= 1.0 + 1e-6)


@needs_morphbench
@pytest.mark.parametrize("morph", MORPHS)
def test_joint_to_cartesian_equivalent_matches_forward_kinematics(
    morph, morphbench_cfg
):
    """The Cartesian equivalent of a small joint step is the tip displacement in 0.05 m units."""
    from metamorph.envs.wrappers.morphbench_wrappers import PositionIK

    env = _base(_stack(morph, "JOINT_VELOCITY"))
    env.reset()
    eq = env._equivalent
    qpos = env.lynx.data.qpos.copy()
    action = np.random.default_rng(2).uniform(-0.1, 0.1, env.action_space.shape)
    command = action * env._command_scale
    got = eq(qpos, command, executed_cartesian=False)[eq.cartesian_slots]

    def tip(q):
        import mujoco

        eq.data.qpos[:] = q
        mujoco.mj_kinematics(eq.model, eq.data)
        return eq.data.site_xpos[eq.site_id].copy()

    moved = qpos.copy()
    moved[env.lynx.robot._controlled_joint_qpos_ids] += command
    expected = (tip(moved) - tip(qpos)) / PositionIK.SCALE
    np.testing.assert_allclose(
        got, expected, atol=0.02 * max(1.0, np.abs(expected).max())
    )
    np.testing.assert_array_equal(env.lynx.data.qpos, qpos)


@needs_morphbench
def test_mode_off_leaves_info_without_equivalent_action(morphbench_cfg):
    with overridden_cfg("PPO.CROSS_SPACE.MODE", ""):
        env = _stack("morph_013", "JOINT_VELOCITY")
        env.reset()
        assert "equiv_action" not in env.step(np.zeros(env.action_space.shape))[3]


@needs_morphbench
def test_cross_space_rejects_a_narrow_decoder(morphbench_cfg):
    with (
        overridden_cfg("MODEL.TRANSFORMER.DECODER_OUT_DIM", 1),
        pytest.raises(ValueError, match="DECODER_OUT_DIM"),
    ):
        _stack("morph_013", "JOINT_VELOCITY")
