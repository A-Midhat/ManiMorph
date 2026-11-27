"""Unit tests for the REPPO kernels in metamorph/algos/ppo/reppo_utils.py."""

import math

import pytest
import torch

from metamorph.algos.ppo.reppo_utils import (
    actor_objective,
    bin_centers,
    categorical_to_scalar,
    entropy_dual_loss,
    exact_forward_kl,
    gve_targets,
    hl_gauss_targets,
    kl_dual_loss,
    mc_forward_kl,
    out_of_support_fraction,
    soft_rewards,
)

V_MIN, V_MAX, BINS = -50.0, 150.0, 201


def test_hl_gauss_is_a_distribution_whose_mean_is_the_target():
    targets = torch.tensor([-49.0, -3.3, 0.0, 41.7, 149.0])
    probs = hl_gauss_targets(targets, V_MIN, V_MAX, BINS)
    assert probs.shape == (5, BINS)
    torch.testing.assert_close(probs.sum(-1), torch.ones(5))
    centers = bin_centers(V_MIN, V_MAX, BINS)
    torch.testing.assert_close(probs @ centers, targets, atol=0.05, rtol=0.0)
    recovered = categorical_to_scalar(torch.log(probs), centers)
    torch.testing.assert_close(recovered, targets, atol=0.05, rtol=0.0)


def test_hl_gauss_clamps_and_flags_targets_outside_the_support():
    targets = torch.tensor([-80.0, 10.0, 200.0, 20.0])
    centers = bin_centers(V_MIN, V_MAX, BINS)
    means = hl_gauss_targets(targets, V_MIN, V_MAX, BINS) @ centers
    assert means[0] == pytest.approx(V_MIN, abs=0.5)
    assert means[2] == pytest.approx(V_MAX, abs=0.5)
    assert out_of_support_fraction(targets, V_MIN, V_MAX) == pytest.approx(0.5)


def test_hl_gauss_rejects_a_degenerate_support():
    with pytest.raises(ValueError):
        hl_gauss_targets(torch.zeros(2), 1.0, 1.0, BINS)
    with pytest.raises(ValueError):
        hl_gauss_targets(torch.zeros(2), V_MIN, V_MAX, 1)


def _ones(T, P=1):
    return torch.ones(T, P, 1)


def test_gve_lambda_one_is_monte_carlo_bootstrapped_at_the_rollout_end():
    T, gamma = 4, 0.9
    rew = torch.tensor([1.0, 2.0, 3.0, 4.0]).view(T, 1, 1)
    nv = torch.tensor([10.0, 20.0, 30.0, 40.0]).view(T, 1, 1)
    targets, valid = gve_targets(rew, nv, _ones(T), _ones(T), gamma, 1.0)
    expected = [1 + 0.9 * 2 + 0.81 * 3 + 0.729 * 4 + 0.6561 * 40,
                2 + 0.9 * 3 + 0.81 * 4 + 0.729 * 40,
                3 + 0.9 * 4 + 0.81 * 40,
                4 + 0.9 * 40]
    torch.testing.assert_close(targets.view(-1), torch.tensor(expected))
    torch.testing.assert_close(valid, _ones(T))


def test_gve_lambda_zero_is_one_step_soft_td():
    T, gamma = 3, 0.99
    rew = torch.randn(T, 2, 1)
    nv = torch.randn(T, 2, 1)
    targets, _ = gve_targets(rew, nv, _ones(T, 2), _ones(T, 2), gamma, 0.0)
    torch.testing.assert_close(targets, rew + gamma * nv)


def test_gve_time_limit_row_is_invalid_and_the_row_before_bootstraps_alone():
    T, gamma, lam = 4, 0.9, 0.95
    rew = torch.tensor([1.0, 2.0, 3.0, 4.0]).view(T, 1, 1)
    nv = torch.tensor([10.0, 20.0, 30.0, 40.0]).view(T, 1, 1)
    masks = torch.tensor([1.0, 1.0, 0.0, 1.0]).view(T, 1, 1)
    timeouts = torch.tensor([1.0, 1.0, 0.0, 1.0]).view(T, 1, 1)
    targets, valid = gve_targets(rew, nv, masks, timeouts, gamma, lam)
    torch.testing.assert_close(valid.view(-1), torch.tensor([1.0, 1.0, 0.0, 1.0]))
    g1 = 2 + gamma * 20.0
    g0 = 1 + gamma * (lam * g1 + (1 - lam) * 10.0)
    torch.testing.assert_close(targets[1, 0, 0], torch.tensor(g1))
    torch.testing.assert_close(targets[0, 0, 0], torch.tensor(g0))
    torch.testing.assert_close(targets[3, 0, 0], torch.tensor(4 + gamma * 40.0))


def test_gve_true_termination_drops_the_bootstrap():
    T, gamma, lam = 3, 0.9, 0.95
    rew = torch.tensor([1.0, 2.0, 3.0]).view(T, 1, 1)
    nv = torch.tensor([10.0, 20.0, 30.0]).view(T, 1, 1)
    masks = torch.tensor([1.0, 0.0, 1.0]).view(T, 1, 1)
    targets, valid = gve_targets(rew, nv, masks, _ones(T), gamma, lam)
    torch.testing.assert_close(valid, _ones(T))
    torch.testing.assert_close(targets[1, 0, 0], torch.tensor(2.0))
    torch.testing.assert_close(targets[0, 0, 0], torch.tensor(1 + gamma * (lam * 2.0 + (1 - lam) * 10.0)))


def test_soft_rewards_subtract_the_discounted_next_entropy_term_except_after_termination():
    rew = torch.tensor([1.0, 1.0]).view(2, 1, 1)
    next_logp = torch.tensor([3.0, 3.0]).view(2, 1, 1)
    masks = torch.tensor([1.0, 0.0]).view(2, 1, 1)
    out = soft_rewards(rew, next_logp, alpha=0.5, gamma=0.9, masks=masks)
    torch.testing.assert_close(out.view(-1), torch.tensor([1.0 - 0.9 * 0.5 * 3.0, 1.0]))


def _gaussians(batch=6, dim=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    m0, m1 = torch.randn(batch, dim, generator=g), torch.randn(batch, dim, generator=g)
    s0 = torch.rand(batch, dim, generator=g) + 0.3
    s1 = torch.rand(batch, dim, generator=g) + 0.3
    return m0, s0, m1, s1


def test_exact_kl_is_zero_for_identical_policies_and_ignores_padded_scalars():
    m0, s0, m1, s1 = _gaussians()
    act_mask = torch.zeros_like(m0, dtype=torch.bool)
    act_mask[:, -1] = True
    torch.testing.assert_close(exact_forward_kl(m0, s0, m0, s0, act_mask), torch.zeros(6))
    m1_pad = m1.clone()
    m1_pad[:, -1] += 100.0
    torch.testing.assert_close(
        exact_forward_kl(m0, s0, m1, s1, act_mask), exact_forward_kl(m0, s0, m1_pad, s1, act_mask)
    )


def test_mc_kl_matches_the_closed_form():
    torch.manual_seed(0)
    m0, s0, m1, s1 = _gaussians()
    act_mask = torch.zeros_like(m0, dtype=torch.bool)
    act_mask[:2, 2:] = True
    exact = exact_forward_kl(m0, s0, m1, s1, act_mask)
    mc = mc_forward_kl(m0, s0, m1, s1, act_mask, num_samples=40000)
    torch.testing.assert_close(mc, exact, atol=0.05, rtol=0.03)


def test_mc_kl_has_gradient_only_through_the_new_policy():
    m0, s0, m1, s1 = _gaussians()
    m1.requires_grad_(True)
    m0.requires_grad_(True)
    kl = mc_forward_kl(m0, s0, m1, s1, torch.zeros_like(m0, dtype=torch.bool), num_samples=4)
    kl.sum().backward()
    assert m1.grad is not None and m1.grad.abs().sum() > 0
    assert m0.grad is None


def test_dual_losses_move_the_multipliers_the_right_way():
    log_alpha = torch.zeros((), requires_grad=True)
    entropy = torch.full((8,), -5.0)
    target = torch.full((8,), 2.0)
    entropy_dual_loss(log_alpha.exp(), entropy, target).backward()
    assert log_alpha.grad < 0  # H = -5 < floor -2, so gradient descent raises alpha

    log_beta = torch.zeros((), requires_grad=True)
    kl_dual_loss(log_beta.exp(), torch.full((8,), 0.3), 0.1).backward()
    assert log_beta.grad < 0  # KL above target, so gradient descent raises beta


def test_clipped_actor_objective_switches_per_state():
    q = torch.tensor([5.0, 5.0])
    logp = torch.tensor([1.0, 1.0])
    kl = torch.tensor([0.05, 0.5])
    out = actor_objective(q, logp, kl, alpha=0.1, beta=2.0, kl_target=0.1, mode="clipped")
    torch.testing.assert_close(out, torch.tensor([-5.0 + 0.1, 2.0 * 0.5]))
    full = actor_objective(q, logp, kl, alpha=0.1, beta=2.0, kl_target=0.1, mode="full")
    torch.testing.assert_close(full, torch.tensor([-4.9 + 0.1, -4.9 + 1.0]))
    none = actor_objective(q, logp, kl, alpha=0.1, beta=2.0, kl_target=0.1, mode="none")
    torch.testing.assert_close(none, torch.tensor([-4.9, -4.9]))
    with pytest.raises(ValueError):
        actor_objective(q, logp, kl, alpha=0.1, beta=2.0, kl_target=0.1, mode="bogus")


def test_hl_gauss_sigma_is_three_quarters_of_a_bin():
    probs = hl_gauss_targets(torch.tensor([0.0]), -1.0, 1.0, 3)
    sigma = 0.75
    mass_centre = math.erf(0.5 / (math.sqrt(2) * sigma))
    total = math.erf(1.5 / (math.sqrt(2) * sigma))
    assert probs[0, 1].item() == pytest.approx(mass_centre / total, rel=1e-5)
