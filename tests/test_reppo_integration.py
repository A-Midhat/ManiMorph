"""End-to-end REPPO on real Robosuite envs, CPU, 2 envs x 8 steps x 2 iterations.

`test_train_ppo_entrypoint` drives tools/train_ppo.py once per jnt architecture config;
the in-process tests check the masking contract of ActorCriticReppo and one REPPO update.
"""

import copy
import json
import os
import subprocess
import sys

import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = ["metamorph_jnt", "modumorph_jnt", "manimorph_jnt", "manimorph_rodri_jnt"]

TINY_OVERRIDES = [
    "ROBOSUITE.TRAINING_MORPHOLOGIES", '["Panda","UR5e"]',
    "ROBOSUITE.ENV_NAMES", '["Door","Door"]',
    "ROBOSUITE.CONTROLLERS", '["JOINT_VELOCITY","JOINT_VELOCITY"]',
    "VECENV.TYPE", "DummyVecEnv",
    "DEVICE", "cpu",
    "LOGGING.USE_WANDB", "False",
    "PPO.NUM_ENVS", "2",
    "PPO.TIMESTEPS", "8",
    "PPO.BATCH_SIZE", "8",
    "PPO.MAX_STATE_ACTION_PAIRS", "32.0",
    "PPO.EPOCHS", "2",
    "REPPO.ENABLED", "True",
    "REPPO.MC_KL_SAMPLES", "4",
    "LOG_PERIOD", "1",
    "CHECKPOINT_PERIOD", "1",
]


@pytest.mark.parametrize("config", CONFIGS)
def test_train_ppo_entrypoint(config, tmp_path):
    out_dir = tmp_path / config
    cmd = [sys.executable, "-u", os.path.join(REPO, "tools", "train_ppo.py"),
           "--cfg", os.path.join(REPO, "configs", "cluster", f"{config}.yaml"),
           "RNG_SEED", "7", "OUT_DIR", str(out_dir)] + TINY_OVERRIDES
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=1200)
    tail = "\n".join(proc.stdout.splitlines()[-40:]) + "\n" + "\n".join(proc.stderr.splitlines()[-40:])
    assert proc.returncode == 0, tail
    assert "Using REPPO for training" in proc.stdout
    assert (out_dir / "Robosuite-v0.pt").exists()
    assert (out_dir / "checkpoint_0.pt").exists()
    results = json.loads((out_dir / "Robosuite-v0_results.json").read_text())
    assert "fps" in results
    assert "nan" not in proc.stdout.lower()
    assert "oos=" in proc.stdout


@pytest.fixture(scope="module")
def built():
    sys.path.insert(0, os.path.join(REPO, "tools"))
    from metamorph.config import cfg
    import train_ppo

    cfg.merge_from_file(os.path.join(REPO, "configs", "cluster", "modumorph_jnt.yaml"))
    cfg.merge_from_list(TINY_OVERRIDES)
    train_ppo.set_cfg_options()
    from metamorph.algos.ppo.envs import make_vec_envs
    from metamorph.algos.ppo.model import ActorCriticReppo

    torch.manual_seed(0)
    envs = make_vec_envs()
    ac = ActorCriticReppo(envs.observation_space, envs.action_space)
    ac.eval()  # embedding dropout off, so repeated passes are comparable
    obs = envs.reset()
    yield cfg, envs, ac, obs
    envs.close()


def test_padded_action_scalars_are_ignored(built):
    cfg, envs, ac, obs = built
    from metamorph.algos.ppo.model import _unpack_node_obs

    unpacked = _unpack_node_obs(obs)
    act_mask = unpacked[2]
    assert act_mask.any(), "expected padded action scalars with two robots of different DOF"
    act, u, logp = ac.act(obs)
    assert torch.allclose(act, torch.tanh(u)) and (act.abs() < 1.0).all()

    pi, _ = ac.policy(obs)
    per_dim = pi.log_prob_pre(u)
    assert torch.allclose(per_dim.masked_fill(act_mask, 0.0).sum(-1, keepdim=True), logp, atol=1e-5)

    value, logits, pred, feat = ac.q(unpacked, act)
    assert value.shape == (2,) and logits.shape == (2, cfg.REPPO.NUM_BINS)
    assert pred.shape == feat.shape == (2, cfg.REPPO.CRITIC_NODE_DIM)
    perturbed = act.clone()
    perturbed[act_mask] = 0.9
    assert torch.allclose(value, ac.q(unpacked, perturbed)[0], atol=1e-5)
    flipped = act.clone()
    flipped[~act_mask] = -flipped[~act_mask]
    assert not torch.allclose(feat, ac.q(unpacked, flipped)[3], atol=1e-4)


def test_critic_starts_near_zero(built):
    _, _, ac, obs = built
    from metamorph.algos.ppo.model import _unpack_node_obs

    act, _, _ = ac.act(obs)
    value = ac.q(_unpack_node_obs(obs), act)[0]
    assert value.abs().max() < 1.0


def test_actor_step_moves_only_the_actor_and_the_multipliers(built):
    cfg, envs, ac, obs = built
    from metamorph.algos.ppo.model import _unpack_node_obs
    from metamorph.algos.ppo.reppo import REPPO

    trainer = REPPO.__new__(REPPO)
    trainer.actor_critic = ac
    trainer.old_mu_net = copy.deepcopy(ac.mu_net).requires_grad_(False)
    trainer.actor_params = ac.actor_parameters()
    trainer.critic_params = ac.critic_parameters()
    trainer.actor_optimizer = torch.optim.Adam(trainer.actor_params, lr=1e-3)
    critic_before = [p.detach().clone() for p in trainer.critic_params]
    actor_before = [p.detach().clone() for p in ac.mu_net.parameters()]

    stats = trainer._actor_step(_unpack_node_obs(obs), None)
    assert stats["approx_kl"].abs() < 0.5  # old == new up to MC noise at the first step
    assert all(torch.equal(a, b) for a, b in zip(critic_before, trainer.critic_params))
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in trainer.critic_params)
    assert any(not torch.equal(a, b) for a, b in zip(actor_before, ac.mu_net.parameters()))


def test_log_std_bound_is_smooth_and_starts_at_one(built):
    cfg, _, ac, _ = built
    raw = torch.tensor([-50.0, 0.0, 50.0], requires_grad=True)
    log_std = ac._bound_log_std(raw)
    assert log_std[1].item() == pytest.approx(0.0, abs=1e-6)
    assert cfg.REPPO.LOG_STD_MIN <= log_std.min() and log_std.max() <= cfg.REPPO.LOG_STD_MAX
    log_std.sum().backward()
    assert (raw.grad[1] > 0).item()


def test_observation_spikes_are_clipped_for_actor_and_critic(built):
    _, _, ac, obs = built
    from metamorph.algos.ppo.model import _unpack_node_obs

    clip = ac.obs_clip
    spiked, at_clip = (_unpack_node_obs(obs) for _ in range(2))
    spiked[0][0, :, 0] = 300.0
    at_clip[0][0, :, 0] = clip
    pi_s, _ = ac.policy(None, unpacked=spiked)
    pi_c, _ = ac.policy(None, unpacked=at_clip)
    assert torch.allclose(pi_s.dist.mean, pi_c.dist.mean) and torch.allclose(pi_s.dist.stddev, pi_c.dist.stddev)
    act = torch.zeros_like(pi_s.dist.mean)
    assert torch.allclose(ac.q(spiked, act)[0], ac.q(at_clip, act)[0])
