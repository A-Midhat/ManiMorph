"""End-to-end PPO+ on real Robosuite envs, CPU, 2 envs x 8 steps x 2 iterations.

`test_train_ppo_entrypoint` drives tools/train_ppo.py the way the cluster
launcher does, once per jnt architecture config, so the dispatch, the config
block and every encoder's handling of the widened Q-net input are exercised.
`test_model_invariants` checks the masking contract of ActorCriticPlus in
process on one config.
"""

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
    "PPO_PLUS.ENABLED", "True",
    "PPO_PLUS.REPLAY_ITERS", "2",
    "PPO_PLUS.CRITIC_BATCH_SIZE", "8",
    "PPO_PLUS.CRITIC_STEPS_PER_EPOCH", "2",
    "PPO_PLUS.VALUE_SAMPLES", "2",
    "PPO_PLUS.VALUE_CHUNK", "8",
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
    assert "Using PPO+ for training" in proc.stdout
    assert (out_dir / "Robosuite-v0.pt").exists()
    assert (out_dir / "checkpoint_0.pt").exists()
    results = json.loads((out_dir / "Robosuite-v0_results.json").read_text())
    assert "fps" in results
    assert "nan" not in proc.stdout.lower().replace("finance", "")


def _load_cfg_for(config):
    sys.path.insert(0, os.path.join(REPO, "tools"))
    from metamorph.config import cfg
    import train_ppo  # noqa: F401  registers nothing but imports robosuite
    cfg.merge_from_file(os.path.join(REPO, "configs", "cluster", f"{config}.yaml"))
    cfg.merge_from_list(TINY_OVERRIDES + ["PPO_PLUS.NUM_CRITICS", "2"])
    train_ppo.set_cfg_options()
    return cfg


def test_model_invariants(tmp_path):
    cfg = _load_cfg_for("modumorph_jnt")
    cfg.OUT_DIR = str(tmp_path)
    from metamorph.algos.ppo.envs import make_vec_envs
    from metamorph.algos.ppo.model import ActorCriticPlus
    from metamorph.algos.ppo.ppo_plus_utils import count_parameters

    envs = make_vec_envs()
    try:
        ac = ActorCriticPlus(envs.observation_space, envs.action_space)
        ac.eval()
        obs = envs.reset()
        n_params = count_parameters(ac)
        assert n_params > 0

        act, u, logp = ac.act(obs)
        act_mask = obs["act_padding_mask"].bool()
        assert act.shape == (2, ac.num_actions)
        assert torch.allclose(act, torch.tanh(u))
        assert (act.abs() < 1.0).all()
        assert act_mask.any(), "expected padded action scalars with two robots of different DOF"

        # re-scoring the stored u reproduces the rollout log-prob
        logp2, n_valid, pi = ac.log_prob_pre(obs, u)
        assert torch.allclose(logp, logp2, atol=1e-5)
        assert torch.equal(n_valid, (~act_mask).float().sum(-1))
        # padded scalars contribute nothing
        per_dim = pi.log_prob_pre(u)
        assert torch.allclose(per_dim.masked_fill(act_mask, 0.0).sum(-1, keepdim=True), logp, atol=1e-5)

        # Q ignores the action on padded scalars
        q = ac.q_values(obs, act)
        assert q.shape == (2, 2)
        act_perturbed = act.clone()
        act_perturbed[act_mask] = 0.9
        assert torch.allclose(q, ac.q_values(obs, act_perturbed), atol=1e-6)
        # ... but not on valid ones
        act_valid = act.clone()
        act_valid[~act_mask] = -act_valid[~act_mask]
        assert not torch.allclose(q, ac.q_values(obs, act_valid), atol=1e-3)

        # batch size is inferred from the tensors, not from cfg
        obs3 = {k: torch.cat([v, v, v[:1]], dim=0) for k, v in obs.items()}
        act3 = torch.cat([act, act, act[:1]], dim=0)
        assert ac.q_values(obs3, act3).shape == (5, 2)
        v = ac.soft_value(obs3, None, torch.tensor(0.1), num_samples=3)
        assert v.shape == (5, 1)
        assert torch.isfinite(v).all()

        # Agent-compatible forward
        val, pi, _, _, _, _ = ac(obs)
        sample = pi.sample()
        assert sample.shape == act.shape and (sample.abs() < 1.0).all()
        assert pi.loc.shape == act.shape
    finally:
        envs.close()
