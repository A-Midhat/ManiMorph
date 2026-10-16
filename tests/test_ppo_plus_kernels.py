"""Pure-tensor tests for the PPO+ kernels and buffers. No simulator needed."""

import math

import gym
import numpy as np
import pytest
import torch
from torch.distributions import Normal, TanhTransform

from metamorph.config import cfg
from metamorph.algos.ppo.ppo_plus_buffer import ReplayBufferPlus, RolloutBufferPlus
from metamorph.algos.ppo.ppo_plus_utils import (
    critic_minibatch_indices,
    soft_advantages_lambda0,
    soft_critic_targets,
    soft_gae,
    tanh_log_det_jacobian,
    temperature_loss,
)


def test_tanh_log_det_matches_torch_transform():
    u = torch.linspace(-12, 12, 97, dtype=torch.float64)
    ours = tanh_log_det_jacobian(u)
    ref = TanhTransform().log_abs_det_jacobian(u, torch.tanh(u))
    assert torch.allclose(ours, ref, atol=1e-9)
    # stable where the naive log(1 - tanh^2) underflows
    assert torch.isfinite(ours).all()


def test_tanh_gaussian_log_prob_integrates_to_one():
    mean, std = torch.tensor([0.3]), torch.tensor([0.7])
    dist = Normal(mean, std)
    a = torch.linspace(-0.999, 0.999, 20001)
    u = torch.atanh(a)
    log_pa = dist.log_prob(u) - tanh_log_det_jacobian(u)
    mass = torch.trapz(log_pa.exp(), a)
    assert abs(mass.item() - 1.0) < 1e-2


def test_soft_critic_targets_shapes_and_values():
    r = torch.tensor([1.0, 2.0])
    mask = torch.tensor([1.0, 0.0])
    next_q = torch.tensor([[3.0, 4.0], [5.0, 6.0]])
    next_lp = torch.tensor([0.5, 0.5])
    y = soft_critic_targets(r, mask, next_q, next_lp, alpha=torch.tensor(0.2), gamma=0.9)
    assert y.shape == (2, 2)
    assert torch.allclose(y[0], torch.tensor([1.0 + 0.9 * (3.0 - 0.1), 2.0]))
    assert torch.allclose(y[1], torch.tensor([1.0 + 0.9 * (5.0 - 0.1), 2.0]))
    y_min = soft_critic_targets(r, mask, next_q, next_lp, torch.tensor(0.2), 0.9, min_target=True)
    assert torch.allclose(y_min[0], y_min[1])
    assert torch.allclose(y_min[0], y[0])


def test_soft_gae_lambda0_is_one_step_td_and_timeout_zeroes():
    T, P = 5, 2
    torch.manual_seed(0)
    r = torch.randn(T, P, 1)
    v = torch.randn(T + 1, P, 1)
    masks = torch.ones(T, P, 1)
    timeouts = torch.ones(T, P, 1)
    masks[2, 0] = 0.0
    timeouts[2, 0] = 0.0
    adv = soft_gae(r, v, masks, timeouts, gamma=0.9, lam=0.0)
    expected = r + 0.9 * v[1:] * masks - v[:-1]
    expected[2, 0] = 0.0
    assert torch.allclose(adv, expected)


def test_soft_gae_matches_reference_loop_and_cuts_at_done():
    T, P = 7, 1
    torch.manual_seed(1)
    r = torch.randn(T, P, 1)
    v = torch.randn(T + 1, P, 1)
    masks = torch.ones(T, P, 1)
    timeouts = torch.ones(T, P, 1)
    masks[3, 0] = 0.0
    timeouts[3, 0] = 0.0
    gamma, lam = 0.99, 0.5
    adv = soft_gae(r, v, masks, timeouts, gamma, lam)
    ref = torch.zeros_like(r)
    gae = 0.0
    for t in reversed(range(T)):
        delta = (r[t] + gamma * v[t + 1] * masks[t] - v[t]) * timeouts[t]
        gae = delta + gamma * lam * masks[t] * gae
        ref[t] = gae
    assert torch.allclose(adv, ref)
    # Nothing after the time-limit step leaks into the steps before it.
    adv_b = soft_gae(r.clone().index_fill_(0, torch.tensor([4, 5, 6]), 100.0), v, masks, timeouts, gamma, lam)
    assert torch.allclose(adv_b[:4], adv[:4])
    assert adv[3].item() == 0.0


def test_soft_advantages_lambda0():
    q = torch.tensor([[2.0], [3.0]])
    lp = torch.tensor([[-1.0], [-2.0]])
    v = torch.tensor([[1.0], [1.0]])
    a = soft_advantages_lambda0(q, lp, v, torch.tensor(0.5))
    assert torch.allclose(a, torch.tensor([[1.5], [3.0]]))


def test_temperature_loss_guard():
    log_alpha = torch.tensor(math.log(1.0), requires_grad=True)
    ent = torch.tensor([1.0, 3.0])
    target = torch.tensor([2.0, 2.0])
    loss = temperature_loss(log_alpha.exp(), ent, target)
    assert loss.item() == pytest.approx(0.0)
    loss = temperature_loss(log_alpha.exp(), ent, target + 1.0)
    assert loss.item() == pytest.approx(-1.0)
    loss.backward()
    assert log_alpha.grad is not None
    tiny = torch.tensor(math.log(5e-4), requires_grad=True)
    guarded = temperature_loss(tiny.exp(), ent, target - 5.0)
    assert guarded.item() == 0.0


def test_critic_minibatch_indices_rules():
    rng = np.random.default_rng(0)
    small = critic_minibatch_indices(rng, 1000, 250)
    assert small.shape == (4, 250)
    big = critic_minibatch_indices(rng, 100_000, 250)
    assert big.shape == (400, 250)
    assert len(np.unique(big)) == 100_000
    fixed = critic_minibatch_indices(rng, 100_000, 1024, num_steps=7)
    assert fixed.shape == (7, 1024)
    tiny = critic_minibatch_indices(rng, 10, 64)
    assert tiny.shape == (1, 10)


@pytest.fixture
def small_cfg():
    old = (cfg.PPO.TIMESTEPS, cfg.PPO.NUM_ENVS)
    cfg.PPO.TIMESTEPS, cfg.PPO.NUM_ENVS = 4, 3
    yield cfg
    cfg.PPO.TIMESTEPS, cfg.PPO.NUM_ENVS = old


def _obs_space():
    return gym.spaces.Dict({
        "proprioceptive": gym.spaces.Box(-1, 1, shape=(6,)),
        "act_padding_mask": gym.spaces.Box(0, 1, shape=(2,)),
    })


def test_rollout_and_replay_alignment(small_cfg):
    T, P = 4, 3
    space = _obs_space()
    roll = RolloutBufferPlus(space, (2,))
    replay = ReplayBufferPlus(space, (2,), capacity=100, device="cpu")
    for t in range(T):
        obs = {"proprioceptive": torch.full((P, 6), float(t)),
               "act_padding_mask": torch.zeros(P, 2)}
        obs["proprioceptive"][:, 0] = torch.arange(P)
        masks = torch.ones(P, 1)
        timeouts = torch.ones(P, 1)
        if t == 1:
            masks[2] = 0.0
            timeouts[2] = 0.0
        roll.insert(obs, torch.full((P, 2), 10.0 + t), torch.full((P, 2), 20.0 + t),
                    torch.full((P, 1), -1.0), torch.full((P, 1), float(t)), masks, timeouts,
                    torch.arange(P))
    final = {"proprioceptive": torch.full((P, 6), float(T)), "act_padding_mask": torch.zeros(P, 2)}
    final["proprioceptive"][:, 0] = torch.arange(P)
    roll.set_final(final, torch.arange(P))

    n = replay.add_rollout(roll)
    assert n == T * P - 1
    assert len(replay) == T * P - 1
    obs, act, rew, mask, nxt, ids = replay.sample(torch.arange(len(replay)))
    # next_obs is the observation of the following step of the SAME env
    assert torch.equal(nxt["proprioceptive"][:, 0], obs["proprioceptive"][:, 0])
    assert torch.allclose(nxt["proprioceptive"][:, 1], obs["proprioceptive"][:, 1] + 1.0)
    assert (mask == 1.0).all()
    # the done row (t=1, env 2) is absent
    assert not ((obs["proprioceptive"][:, 1] == 1.0) & (obs["proprioceptive"][:, 0] == 2.0)).any()
    assert torch.equal(ids, obs["proprioceptive"][:, 0].long())

    flat, flat_ids = roll.all_obs_flat()
    assert flat["proprioceptive"].shape[0] == T * P + P
    assert torch.equal(flat["proprioceptive"][:T * P, 1], torch.arange(T).repeat_interleave(P).float())
    assert torch.equal(flat["proprioceptive"][T * P:, 1], torch.full((P,), float(T)))

    rng = np.random.default_rng(0)
    seen = 0
    for batch in roll.get_sampler(rng, 5):
        assert batch["pre_act"].shape == (5, 2)
        assert batch["obs"]["proprioceptive"].shape == (5, 6)
        assert torch.allclose(batch["pre_act"][:, 0] - 10.0, batch["obs"]["proprioceptive"][:, 1] + 10.0)
        seen += 5
    assert seen == (T * P // 5) * 5


def test_replay_ring_wraps(small_cfg):
    space = _obs_space()
    replay = ReplayBufferPlus(space, (2,), capacity=7, device="cpu")
    obs = {"proprioceptive": torch.arange(10.0).unsqueeze(1).repeat(1, 6),
           "act_padding_mask": torch.zeros(10, 2)}
    n = replay.add_batch(obs, torch.zeros(10, 2), torch.arange(10.0), torch.ones(10), obs, torch.zeros(10).long())
    assert n == 7 and len(replay) == 7 and replay.full
    _, _, rew, _, _, _ = replay.sample(torch.arange(7))
    assert sorted(rew.tolist()) == [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    replay.add_batch({k: v[:3] for k, v in obs.items()}, torch.zeros(3, 2), torch.tensor([100.0, 101.0, 102.0]),
                     torch.ones(3), {k: v[:3] for k, v in obs.items()}, torch.zeros(3).long())
    _, _, rew, _, _, _ = replay.sample(torch.arange(7))
    assert sorted(rew.tolist())[-3:] == [100.0, 101.0, 102.0]
    assert len(replay) == 7
