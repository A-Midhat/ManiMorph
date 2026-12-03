"""Tests for per-task advantage standardisation in PPO."""

import torch

from metamorph.algos.ppo.ppo import normalize_adv_per_task


def test_each_task_is_standardised_on_its_own():
    torch.manual_seed(0)
    task_ids = torch.tensor([[0, 1, 0, 1]] * 64)
    adv = torch.randn(64, 4, 1)
    adv[:, 1::2] = adv[:, 1::2] * 100.0 + 50.0
    out = normalize_adv_per_task(adv, task_ids)
    for task in (0, 1):
        task_adv = out[task_ids == task]
        assert abs(task_adv.mean().item()) < 1e-5
        assert abs(task_adv.std().item() - 1.0) < 1e-3
    assert torch.allclose(
        out[task_ids == 0],
        (adv[task_ids == 0] - adv[task_ids == 0].mean())
        / (adv[task_ids == 0].std() + 1e-5),
    )
