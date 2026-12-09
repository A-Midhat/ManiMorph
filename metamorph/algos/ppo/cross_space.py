"""Loss that trains the non-executed control space's policy outputs on the equivalent action."""

import torch

MODES = ("", "log", "awr", "consistency")
MAX_AWR_WEIGHT = 20.0


def cross_space_loss(
    pi, equiv: torch.Tensor, adv: torch.Tensor, mode: str, beta: float
) -> tuple:
    """Returns (loss, stats) for targets ``equiv`` (B, A), NaN on slots that are not a target.

    "awr" maximises the target log-likelihood weighted by exp(adv / beta), "consistency" pulls the
    policy mean onto the target; "log" and "" return a zero loss. Stats are means over samples
    that carry a target.
    """
    if mode not in MODES:
        raise ValueError(f"PPO.CROSS_SPACE.MODE must be one of {MODES}, got {mode!r}")
    valid = torch.isfinite(equiv)
    target = torch.nan_to_num(equiv).clamp(-1.0, 1.0)
    zero = torch.zeros((), device=equiv.device)
    logp = torch.where(valid, pi.log_prob(target), zero).sum(-1)
    sq_err = torch.where(valid, (pi.loc - target).pow(2), zero).sum(-1)
    has_target = valid.any(-1).float()
    count = has_target.sum().clamp(min=1.0)
    if mode == "awr":
        weight = torch.exp(adv.view(-1) / beta).clamp(max=MAX_AWR_WEIGHT)
        loss = -(weight * logp * has_target).sum() / count
    elif mode == "consistency":
        loss = (sq_err * has_target).sum() / count
    else:
        loss = zero
    stats = {
        "cross_logp": ((logp * has_target).sum() / count).item(),
        "cross_sq_err": ((sq_err * has_target).sum() / count).item(),
    }
    return loss, stats
