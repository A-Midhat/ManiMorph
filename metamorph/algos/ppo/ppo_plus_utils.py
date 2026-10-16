"""PPO+ kernels (Kallel, Holgado-Alvarez, Tosatto, D'Eramo, "PPO+: Enhancing
proximal policy optimization", RLJ 2026; reference JAX code
github.com/kallel-mahdi/PPO-Plus).

Function names follow the reference `kernels.py` and the PyTorch port in
manipulation_rl_benchmarking/ppo_plus_utils.py so the three can be read side by
side. Two deviations, both forced by the morphology setting:

* `tanh_log_det_jacobian` returns the per-dimension terms instead of their sum,
  so the caller can zero padded action scalars before summing.
* `soft_gae` takes ManiMorph's `(masks, timeout)` rollout convention
  (`Buffer.compute_returns`) rather than `(terminated, truncated, valid)`.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F


def tanh_log_det_jacobian(pre_actions):
    """Per-dimension log(1 - tanh^2(u)) in the stable form 2 (log 2 - u - softplus(-2u)).

    Never inverts tanh: the rollout stores u and re-scores it directly (paper Sec. 4.1).
    """
    return 2.0 * (math.log(2.0) - pre_actions - F.softplus(-2.0 * pre_actions))


def soft_critic_targets(rewards, masks, next_q, next_log_probs, alpha, gamma, min_target=False):
    """y_i = r + gamma * mask * (Q_i(s',a') - alpha log pi(a'|s')), a' ~ pi(.|s') (paper Eq. 5).

    `next_q` is (num_critics, batch); `rewards`, `masks`, `next_log_probs` are (batch,).
    `mask` is 1 - terminated. With `min_target` every critic regresses on the ensemble
    minimum, the paper's "+ Min target" ablation arm.
    """
    y = rewards.unsqueeze(0) + gamma * masks.unsqueeze(0) * (next_q - alpha * next_log_probs.unsqueeze(0))
    if min_target:
        y = y.min(dim=0, keepdim=True).values.expand_as(next_q)
    return y.detach()


def critic_mse(q, targets):
    return ((q - targets) ** 2).mean()


def soft_gae(soft_rewards, values, masks, timeouts, gamma, lam):
    """GAE over a (T, P, 1) rollout in ManiMorph's convention.

    `soft_rewards[t]` is r_t - alpha log pi(a_t|s_t). `values` is (T+1, P, 1), the soft
    value of every rollout observation plus the final next observation. `masks[t]` is 0
    where the episode ended at step t, `timeouts[t]` is 0 where that end was a time
    limit. A time-limit step gets advantage 0 and cuts the chain, as in the reference.
    """
    T = soft_rewards.shape[0]
    adv = torch.zeros_like(soft_rewards)
    gae = torch.zeros_like(soft_rewards[0])
    for t in reversed(range(T)):
        delta = (soft_rewards[t] + gamma * values[t + 1] * masks[t] - values[t]) * timeouts[t]
        gae = delta + gamma * lam * masks[t] * gae
        adv[t] = gae
    return adv


def soft_advantages_lambda0(q_taken, log_probs_taken, values, alpha):
    """Paper Eq. 6, the lambda = 0 form: A = (Q(s,a) - alpha log pi(a|s)) - V(s)."""
    return (q_taken - alpha * log_probs_taken) - values


def temperature_loss(alpha, entropy, target_entropy):
    """alpha * mean(H - H_target), with the reference guard that a temperature already
    at <= 1e-3 is not pushed further down. `entropy` and `target_entropy` are per-sample
    tensors treated as constants."""
    entropy = entropy.detach()
    loss = alpha * (entropy - target_entropy).mean()
    if float(alpha.detach()) <= 1e-3 and float(loss.detach()) > 0.0:
        return loss * 0.0
    return loss


def critic_minibatch_indices(rng, num_transitions, batch_size, num_steps=None, pool_batches=100):
    """Index batches for one critic sweep.

    Default (`num_steps` None) is the reference rule: `num_transitions // batch_size`
    steps, drawn with replacement when that is fewer than `pool_batches`, otherwise one
    permutation cut into full batches. A positive `num_steps` fixes the count regardless
    of buffer size, drawn with replacement.
    """
    batch_size = min(int(batch_size), int(num_transitions))
    if num_steps is not None and num_steps > 0:
        return rng.integers(0, num_transitions, size=(int(num_steps), batch_size))
    n_batches = max(1, int(num_transitions) // batch_size)
    if n_batches < pool_batches:
        return rng.integers(0, num_transitions, size=(n_batches, batch_size))
    perm = rng.permutation(num_transitions)
    return perm[: n_batches * batch_size].reshape(n_batches, batch_size)


def actor_minibatch_indices(rng, num_transitions, batch_size):
    """Shuffle, full batches only, remainder dropped."""
    n_batches = int(num_transitions) // int(batch_size)
    if n_batches < 1:
        raise ValueError(
            f"rollout of {num_transitions} rows is smaller than one actor minibatch of {batch_size}"
        )
    perm = rng.permutation(num_transitions)
    return perm[: n_batches * batch_size].reshape(n_batches, batch_size)


def count_parameters(module):
    return sum(int(np.prod(p.shape)) for p in module.parameters() if p.requires_grad)
