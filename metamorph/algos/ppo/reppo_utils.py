"""REPPO kernels (Voelcker et al., "Relative Entropy Pathwise Policy Optimization",
arXiv 2507.11019), adapted to ManiMorph's padded per-node actions and its
`(masks, timeout)` rollout convention.

Follows the authors' reference code where it disagrees with the paper: the gamma in the
entropy-augmented reward, the KL(old || new) direction, the KL dual sign and the
negative entropy floor.
"""

import math

import torch

HL_GAUSS_SIGMA_RATIO = 0.75
_NORMALIZER_EPS = 1e-12
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
KL_MODES = ("clipped", "full", "none")


def bin_centers(v_min: float, v_max: float, num_bins: int, device=None) -> torch.Tensor:
    return torch.linspace(v_min, v_max, num_bins, device=device)


def hl_gauss_targets(targets: torch.Tensor, v_min: float, v_max: float, num_bins: int,
                     sigma_ratio: float = HL_GAUSS_SIGMA_RATIO) -> torch.Tensor:
    """Categorical HL-Gauss distribution over `num_bins` bins centred from v_min to v_max.

    Targets outside the support are clamped to its edge; `out_of_support_fraction` reports how many.
    """
    if num_bins < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}")
    if not v_max > v_min:
        raise ValueError(f"need v_max > v_min, got v_min={v_min}, v_max={v_max}")
    bin_width = (v_max - v_min) / (num_bins - 1)
    sigma = sigma_ratio * bin_width
    edges = torch.linspace(v_min - bin_width / 2, v_max + bin_width / 2, num_bins + 1,
                           device=targets.device, dtype=targets.dtype)
    x = targets.clamp(v_min, v_max).unsqueeze(-1)
    cdf = torch.erf((edges - x) / (math.sqrt(2.0) * sigma))
    z = cdf[..., -1:] - cdf[..., :1]
    return (cdf[..., 1:] - cdf[..., :-1]) / z.clamp_min(_NORMALIZER_EPS)


def categorical_to_scalar(logits: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits, dim=-1) @ centers


@torch.no_grad()
def out_of_support_fraction(targets: torch.Tensor, v_min: float, v_max: float) -> float:
    return ((targets < v_min) | (targets > v_max)).float().mean().item()


def soft_rewards(rew: torch.Tensor, next_logp: torch.Tensor, alpha, gamma: float,
                 masks: torch.Tensor) -> torch.Tensor:
    """r_t - gamma * alpha * log pi(a'|s_{t+1}); no entropy term after a true termination."""
    return rew - gamma * alpha * next_logp * masks


@torch.no_grad()
def gve_targets(soft_rew: torch.Tensor, next_values: torch.Tensor, masks: torch.Tensor,
                timeouts: torch.Tensor, gamma: float, lam: float):
    """Soft TD(lambda) Q-targets over a (T, P, 1) rollout; returns `(targets, valid)`.

    `next_values[t]` is Q(s_{t+1}, a'), a' ~ pi. `masks[t]` is 0 where the episode ended at
    row t and `timeouts[t]` is 0 where that end was a time limit. The vec env resets inside
    the worker, so a time-limit row has no true next state: it is invalid, and the row
    before it bootstraps from its own next value with no lambda chain. The last row
    bootstraps the same way.
    """
    T = soft_rew.shape[0]
    cut = torch.ones_like(timeouts)
    cut[:-1] = 1.0 - timeouts[1:]
    cut[-1] = 1.0
    targets = torch.zeros_like(soft_rew)
    running = torch.zeros_like(soft_rew[0])
    for t in reversed(range(T)):
        lam_sum = lam * running + (1.0 - lam) * next_values[t]
        bootstrap = torch.where(cut[t].bool(), next_values[t], lam_sum) * masks[t]
        running = (soft_rew[t] + gamma * bootstrap) * timeouts[t]
        targets[t] = running
    return targets, timeouts.clone()


def _masked_sum(x: torch.Tensor, act_mask: torch.Tensor) -> torch.Tensor:
    return x.masked_fill(act_mask, 0.0).sum(-1)


def _normal_log_prob(u, mean, std):
    return -((u - mean) / std) ** 2 / 2 - torch.log(std) - _LOG_SQRT_2PI


def exact_forward_kl(old_mean, old_std, new_mean, new_std, act_mask) -> torch.Tensor:
    """Closed-form per-state KL(old || new) of the pre-squash Gaussians, padded scalars dropped.

    Equal to the KL of the tanh-squashed policies, since tanh is invertible.
    """
    var_ratio = (old_std / new_std) ** 2
    per_dim = 0.5 * (var_ratio + ((new_mean - old_mean) / new_std) ** 2 - 1.0 - torch.log(var_ratio))
    return _masked_sum(per_dim, act_mask)


def mc_forward_kl(old_mean, old_std, new_mean, new_std, act_mask, num_samples: int) -> torch.Tensor:
    """Per-state KL(old || new) estimated from `num_samples` draws of the old policy.

    The tanh Jacobian is the same in both log-densities and cancels, so this works in
    pre-squash space.
    """
    old_mean, old_std = old_mean.detach(), old_std.detach()
    u = old_mean + old_std * torch.randn(num_samples, *old_mean.shape, device=old_mean.device)
    diff = _normal_log_prob(u, old_mean, old_std) - _normal_log_prob(u, new_mean, new_std)
    return _masked_sum(diff, act_mask).mean(0)


def entropy_dual_loss(alpha: torch.Tensor, entropy: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Descent raises alpha while the entropy is below the floor -target."""
    return (target + entropy).detach().mean() * alpha


def kl_dual_loss(beta: torch.Tensor, kl: torch.Tensor, kl_target: float) -> torch.Tensor:
    """Descent raises beta while the mean KL is above `kl_target`."""
    return -beta * (kl - kl_target).detach().mean()


def actor_objective(q, logp, kl, alpha, beta, kl_target: float, mode: str) -> torch.Tensor:
    """Per-state actor loss; `alpha` and `beta` must be detached by the caller.

    `clipped` optimises the soft return while a state's KL is inside the bound and only
    the KL penalty once outside; `full` always adds the penalty; `none` drops it.
    """
    base = -q + alpha * logp
    if mode == "clipped":
        return torch.where(kl < kl_target, base, beta * kl)
    if mode == "full":
        return base + beta * kl
    if mode == "none":
        return base
    raise ValueError(f"REPPO.KL_MODE must be one of {KL_MODES}, got {mode!r}")
