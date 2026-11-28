"""Cross-check the REPPO kernels against the reference port in manipulation_rl_benchmarking.

Set REPPO_REFERENCE_DIR to that checkout; the module is skipped when it is absent. Where
ManiMorph deliberately differs (padded action scalars, time limits without a final obs, no
entropy term after a true termination) the test states the mapping it checks.
"""

import os
import sys

import pytest
import torch
import torch.nn as nn

from metamorph.algos.ppo.model import RMSNorm, TanhGaussian
from metamorph.algos.ppo import reppo_utils as ours

REF_DIR = os.path.expanduser(os.environ.get("REPPO_REFERENCE_DIR", "~/git/manipulation_rl_benchmarking"))
if not os.path.isfile(os.path.join(REF_DIR, "reppo_utils.py")):
    pytest.skip(f"reference REPPO not found at {REF_DIR}", allow_module_level=True)
sys.path.insert(0, REF_DIR)
if not hasattr(nn, "RMSNorm"):  # torch < 2.4; the reference only names it at import
    nn.RMSNorm = RMSNorm
import reppo_utils as ref  # noqa: E402

V_MIN, V_MAX, BINS = -50.0, 150.0, 201
GAMMA, LAM = 0.99, 0.95
T, N, A = 64, 6, 7


@pytest.fixture
def gen():
    return torch.Generator().manual_seed(0)


def _policy_params(gen, batch=256, dims=A):
    mean = torch.randn(batch, dims, generator=gen) * 1.5
    std = torch.exp(torch.randn(batch, dims, generator=gen) * 0.5)
    return mean, std


def test_value_distribution_matches(gen):
    targets = torch.rand(500, generator=gen) * 260 - 80
    assert torch.allclose(ours.hl_gauss_targets(targets, V_MIN, V_MAX, BINS),
                          ref.hl_gauss_targets(targets, V_MIN, V_MAX, BINS), atol=1e-6)
    centers = ours.bin_centers(V_MIN, V_MAX, BINS)
    assert torch.allclose(centers, ref.bin_centers(V_MIN, V_MAX, BINS))
    logits = torch.randn(500, BINS, generator=gen)
    assert torch.allclose(ours.categorical_to_scalar(logits, centers),
                          ref.categorical_to_scalar(logits, centers), atol=1e-4)
    assert ours.out_of_support_fraction(targets, V_MIN, V_MAX) == pytest.approx(
        float(ref.out_of_support_fraction(targets, V_MIN, V_MAX)))


def test_soft_reward_matches_without_terminations(gen):
    rew, next_logp = torch.randn(T, N, generator=gen), torch.randn(T, N, generator=gen)
    alpha = torch.tensor(0.03)
    assert torch.allclose(ours.soft_rewards(rew, next_logp, alpha, GAMMA, torch.ones(T, N)),
                          ref.soft_reward(rew, next_logp, alpha, GAMMA))


def test_gve_matches_with_true_terminations(gen):
    soft = torch.randn(T, N, generator=gen)
    next_v = torch.randn(T, N, generator=gen) * 5
    term = (torch.rand(T, N, generator=gen) < 0.05).float()
    # The reference forces a bootstrap on the last row even when it terminated; we do not.
    term[-1] = 0.0
    targets, valid = ours.gve_targets(soft, next_v, 1.0 - term, torch.ones(T, N), GAMMA, LAM)
    expected = ref.compute_gve(soft, term, torch.zeros(T, N), next_v, GAMMA, LAM)
    assert torch.allclose(targets, expected, atol=1e-5)
    assert bool(valid.all())


def test_gve_time_limit_equals_reference_truncation_one_row_earlier(gen):
    # Our row k ends at a time limit with no true next state, so it is dropped and row k-1
    # bootstraps from Q(s_k, a'); the reference with the truncation flag on row k-1 does the same.
    soft = torch.randn(T, N, generator=gen)
    next_v = torch.randn(T, N, generator=gen) * 5
    k = torch.tensor([10, 20, 31, 40, 50, 63])
    masks, timeouts, trunc_ref = torch.ones(T, N), torch.ones(T, N), torch.zeros(T, N)
    cols = torch.arange(N)
    masks[k, cols] = 0.0
    timeouts[k, cols] = 0.0
    trunc_ref[k - 1, cols] = 1.0
    targets, valid = ours.gve_targets(soft, next_v, masks, timeouts, GAMMA, LAM)
    expected = ref.compute_gve(soft, torch.zeros(T, N), trunc_ref, next_v, GAMMA, LAM)
    keep = valid.bool()
    assert not keep[k, cols].any()
    assert torch.allclose(targets[keep], expected[keep], atol=1e-5)


def test_tanh_log_prob_matches_away_from_saturation(gen):
    mean, std = _policy_params(gen)
    u = mean + std * torch.randn(mean.shape, generator=gen)
    keep = (u.abs() < 4.0).all(-1)
    ours_lp = TanhGaussian(mean, std).log_prob_pre(u).sum(-1)
    ref_lp = ref.ReppoPolicy(mean, std, False).log_prob(torch.tanh(u))
    assert torch.allclose(ours_lp[keep], ref_lp[keep], atol=1e-3)


def test_exact_kl_matches_and_padding_equals_dropping_the_scalars(gen):
    mo, so = _policy_params(gen)
    mn, sn = mo + 0.1 * torch.randn(mo.shape, generator=gen), so * torch.exp(0.1 * torch.randn(so.shape, generator=gen))
    no_pad = torch.zeros_like(mo, dtype=torch.bool)
    expected = ref.exact_forward_kl(ref.ReppoPolicy(mo, so, False), ref.ReppoPolicy(mn, sn, False))
    assert torch.allclose(ours.exact_forward_kl(mo, so, mn, sn, no_pad), expected, rtol=1e-4, atol=1e-6)
    pad = no_pad.clone()
    pad[:, 5:] = True
    expected_valid = ref.exact_forward_kl(ref.ReppoPolicy(mo[:, :5], so[:, :5], False),
                                          ref.ReppoPolicy(mn[:, :5], sn[:, :5], False))
    assert torch.allclose(ours.exact_forward_kl(mo, so, mn, sn, pad), expected_valid, rtol=1e-4, atol=1e-6)


def test_mc_kl_agrees_with_the_reference_estimator_in_expectation(gen):
    # Kept out of tanh saturation: the reference scores samples through atanh(tanh(u)), which
    # loses float32 precision there; ours stays in pre-squash space.
    mo, so = _policy_params(gen, batch=64)
    mo, so = mo * 0.3, so * 0.3
    mn, sn = mo + 0.2 * torch.randn(mo.shape, generator=gen), so * torch.exp(0.2 * torch.randn(so.shape, generator=gen))
    torch.manual_seed(1)
    no_pad = torch.zeros_like(mo, dtype=torch.bool)
    ours_kl = ours.mc_forward_kl(mo, so, mn, sn, no_pad, 4096)
    ref_kl = ref.mc_forward_kl(ref.ReppoPolicy(mo, so, False), ref.ReppoPolicy(mn, sn, False), 4096)
    exact = ours.exact_forward_kl(mo, so, mn, sn, no_pad)
    assert torch.allclose(ours_kl, exact, rtol=0.1, atol=0.01)
    assert torch.allclose(ref_kl, exact, rtol=0.1, atol=0.01)


def test_dual_losses_match(gen):
    log_alpha = torch.tensor(-3.0, requires_grad=True)
    entropy, target = torch.randn(32, generator=gen), torch.tensor(3.5)
    kl = torch.rand(32, generator=gen) * 0.3
    for fn_ours, fn_ref, x, tgt in ((ours.entropy_dual_loss, ref.entropy_dual_loss, entropy, target),
                                    (ours.kl_dual_loss, ref.kl_dual_loss, kl, 0.1)):
        g_ours = torch.autograd.grad(fn_ours(log_alpha.exp(), x, tgt), log_alpha)[0]
        g_ref = torch.autograd.grad(fn_ref(log_alpha.exp(), x, tgt), log_alpha)[0]
        assert torch.allclose(g_ours, g_ref)


def test_clipped_actor_objective_matches_the_reference_actor_step(gen):
    # reppo_continuous_action.py builds this inline in its actor step.
    q, logp = torch.randn(64, generator=gen), torch.randn(64, generator=gen)
    kl = torch.rand(64, generator=gen) * 0.2
    alpha, beta, target = torch.tensor(0.02), torch.tensor(0.5), 0.1
    expected = torch.where(kl < target, -q + alpha * logp, beta * kl)
    assert torch.allclose(ours.actor_objective(q, logp, kl, alpha, beta, target, "clipped"), expected)
    assert torch.allclose(ours.actor_objective(q, logp, kl, alpha, beta, target, "full"),
                          -q + alpha * logp + beta * kl)
