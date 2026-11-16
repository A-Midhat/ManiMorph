"""Bounded CPU contracts: real attention, rollout sampling, PPO loss, and Adam.

No simulator, checkpoint, service logger, or training campaign is started. The
small Gaussian policy isolates the training contract from robot model setup.
"""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from metamorph.algos.ppo.buffer import Buffer
from metamorph.algos.ppo.model import TransformerModel
from metamorph.algos.ppo.ppo import PPO
from metamorph.algos.ppo.transformer import TransformerEncoderLayerResidual
from metamorph.config import cfg


class ConfigTestCase(unittest.TestCase):
    def setUp(self):
        previous = cfg.clone()
        frozen = cfg.is_frozen()
        threads = torch.get_num_threads()
        rng = torch.get_rng_state()

        def restore():
            cfg.defrost()
            cfg.clear()
            cfg.update(previous)
            if frozen:
                cfg.freeze()
            torch.set_num_threads(threads)
            torch.set_rng_state(rng)

        self.addCleanup(restore)
        cfg.defrost()
        cfg.DEVICE = "cpu"
        torch.set_num_threads(1)
        torch.manual_seed(1409)

    def configure_attention(self, branch, fixed=False):
        cfg.MODEL.TRANSFORMER.FIX_ATTENTION = fixed
        cfg.MODEL.TRANSFORMER.USE_MORPHOLOGY_INFO_IN_ATTENTION = branch == "morphology"
        cfg.MODEL.TRANSFORMER.USE_SWAT_RE = branch == "swat"
        return "connectivity" if branch == "morphology" else "SWAT_RE"


class AttentionPackingTest(ConfigTestCase):
    def test_each_sample_head_gets_its_own_bias(self):
        for branch in ("morphology", "swat"):
            with self.subTest(branch=branch):
                key = self.configure_attention(branch)
                layer = TransformerEncoderLayerResidual(8, 2, 16, dropout=0)
                relations = torch.randn(3, 4, 4, 3)
                encoder = layer.connectivity_encoder if branch == "morphology" else layer.RE_encoder
                bias = encoder(relations)
                captured = []

                def capture(module, args, kwargs):
                    captured.append(kwargs["attn_mask"].detach().clone())

                handle = layer.self_attn.register_forward_pre_hook(capture, with_kwargs=True)
                try:
                    layer(torch.randn(4, 3, 8), morphology_info={key: relations})
                finally:
                    handle.remove()
                self.assertEqual(tuple(captured[0].shape), (6, 4, 4))
                for sample in range(3):
                    for head in range(2):
                        torch.testing.assert_close(
                            captured[0][sample * 2 + head], bias[sample, :, :, head],
                            rtol=0, atol=0,
                        )

    def test_outputs_and_attention_are_invariant_to_batch_packing(self):
        for branch in ("morphology", "swat"):
            for batch_first in (False, True):
                for fixed in (False, True):
                    with self.subTest(branch=branch, batch_first=batch_first, fixed=fixed):
                        key = self.configure_attention(branch, fixed)
                        layer = TransformerEncoderLayerResidual(
                            8, 2, 16, dropout=0, batch_first=batch_first,
                        ).eval()
                        src = torch.randn(3, 4, 8)
                        relations = torch.randn(3, 4, 4, 3)
                        context = torch.randn_like(src)
                        padding = torch.zeros(3, 4)
                        padding[1, -1] = float("-inf")
                        padding[2, -2:] = float("-inf")

                        def evaluate(ids):
                            x = src[ids]
                            ctx = context[ids] if fixed else None
                            if not batch_first:
                                x = x.transpose(0, 1)
                                ctx = ctx.transpose(0, 1) if fixed else None
                            out, attention = layer(
                                x, src_key_padding_mask=padding[ids],
                                return_attention=True, context=ctx,
                                morphology_info={key: relations[ids]},
                            )
                            return (out if batch_first else out.transpose(0, 1)), attention

                        with torch.no_grad():
                            output, attention = evaluate([0, 1, 2])
                            for ids in ([0], [1], [2], [2, 0], [2, 0, 1]):
                                repacked, repacked_attention = evaluate(ids)
                                torch.testing.assert_close(repacked, output[ids], rtol=1e-5, atol=1e-6)
                                torch.testing.assert_close(
                                    repacked_attention, attention[ids], rtol=1e-5, atol=1e-6,
                                )

    def test_bias_encoders_keep_gradients(self):
        for branch in ("morphology", "swat"):
            with self.subTest(branch=branch):
                key = self.configure_attention(branch)
                layer = TransformerEncoderLayerResidual(8, 2, 16, dropout=0)
                relations = torch.randn(3, 4, 4, 3, requires_grad=True)
                output = layer(torch.randn(4, 3, 8), morphology_info={key: relations})
                output.square().mean().backward()
                encoder = layer.connectivity_encoder if branch == "morphology" else layer.RE_encoder
                self.assertTrue(torch.isfinite(relations.grad).all())
                self.assertGreater(relations.grad.abs().sum().item(), 0)
                self.assertGreater(sum(p.grad.abs().sum().item() for p in encoder.parameters()), 0)


class TrainingDropoutGuardTest(ConfigTestCase):
    def setUp(self):
        super().setUp()
        model = cfg.MODEL.TRANSFORMER
        cfg.MODEL.TYPE = "transformer"
        model.EMBEDDING_DROPOUT = False
        model.CONSISTENT_DROPOUT = False
        model.DROPOUT = 0.0
        model.NLAYERS = 1
        model.FIX_ATTENTION = False
        model.HYPERNET = False
        model.USE_HN_TASK = False
        cfg.MODEL.GNN.NUM_LAYERS = 1
        cfg.MODEL.GNN.DROPOUT = 0.0

    def assert_init_rejected(self, message):
        with patch("metamorph.algos.ppo.ppo.make_vec_envs") as make_envs:
            with self.assertRaisesRegex(ValueError, message):
                PPO(print_model=False)
            make_envs.assert_not_called()

    def assert_init_allowed(self):
        # Stop at the next init operation: never construct an environment.
        with patch("metamorph.algos.ppo.ppo.make_vec_envs", side_effect=RuntimeError("env boundary")) as make_envs:
            with self.assertRaisesRegex(RuntimeError, "env boundary"):
                PPO(print_model=False)
            make_envs.assert_called_once_with()

    def test_rejects_unreplayed_embedding_dropout_before_env_creation(self):
        cfg.MODEL.TRANSFORMER.EMBEDDING_DROPOUT = True
        for kind in ("transformer", "gnn"):
            with self.subTest(kind=kind):
                cfg.MODEL.TYPE = kind
                self.assert_init_rejected("CONSISTENT_DROPOUT=True")

    def test_disabled_or_replayed_embedding_dropout_is_allowed(self):
        for kind in ("transformer", "gnn"):
            for enabled in (False, True):
                with self.subTest(kind=kind, enabled=enabled):
                    cfg.MODEL.TYPE = kind
                    cfg.MODEL.TRANSFORMER.EMBEDDING_DROPOUT = enabled
                    cfg.MODEL.TRANSFORMER.CONSISTENT_DROPOUT = enabled
                    self.assert_init_allowed()

    def test_consistent_embedding_does_not_allow_encoder_dropout(self):
        cfg.MODEL.TRANSFORMER.EMBEDDING_DROPOUT = True
        cfg.MODEL.TRANSFORMER.CONSISTENT_DROPOUT = True
        for kind in ("transformer", "gnn"):
            with self.subTest(kind=kind):
                cfg.MODEL.TYPE = kind
                cfg.MODEL.TRANSFORMER.DROPOUT = 0.1 if kind == "transformer" else 0.0
                cfg.MODEL.GNN.DROPOUT = 0.1 if kind == "gnn" else 0.0
                self.assert_init_rejected("dropout masks.*not replayed")

    def test_gnn_transformer_context_dropout_is_also_rejected(self):
        cfg.MODEL.TYPE = "gnn"
        model = cfg.MODEL.TRANSFORMER
        model.DROPOUT = 0.1
        model.CONTEXT_ENCODER = "transformer"
        model.HN_CONTEXT_ENCODER = "transformer"
        model.CONTEXT_LAYER = model.HN_CONTEXT_LAYER_NUM = 1
        for active_flag in ("FIX_ATTENTION", "HYPERNET", "USE_HN_TASK"):
            with self.subTest(active_flag=active_flag):
                for flag in ("FIX_ATTENTION", "HYPERNET", "USE_HN_TASK"):
                    setattr(model, flag, flag == active_flag)
                self.assert_init_rejected("transformer/context layers")

    def test_inactive_dropout_settings_are_not_rejected(self):
        cfg.MODEL.GNN.DROPOUT = 0.1
        self.assert_init_allowed()  # GNN is unused by the transformer model.
        cfg.MODEL.TYPE = "gnn"
        cfg.MODEL.GNN.DROPOUT = 0.0
        cfg.MODEL.TRANSFORMER.DROPOUT = 0.1
        self.assert_init_allowed()  # No transformer main/context layers.
        cfg.MODEL.TYPE = "mlp"
        cfg.MODEL.GNN.DROPOUT = 0.1
        cfg.MODEL.TRANSFORMER.EMBEDDING_DROPOUT = True
        self.assert_init_allowed()  # MLP uses none of these dropout settings.

    def test_legacy_dropout_settings_do_not_block_model_construction(self):
        cfg.MODEL.MAX_LIMBS = 3
        cfg.MODEL.LIMB_EMBED_SIZE = 8
        cfg.MODEL.TASK_EMBED_DIM = 0
        cfg.MODEL.TRANSFORMER.NHEAD = 2
        cfg.MODEL.TRANSFORMER.DIM_FEEDFORWARD = 16
        cfg.MODEL.TRANSFORMER.EMBEDDING_DROPOUT = True
        cfg.MODEL.TRANSFORMER.DROPOUT = 0.1
        space = gym.spaces.Dict({
            key: gym.spaces.Box(-np.inf, np.inf, shape=(6,), dtype=np.float32)
            for key in ("proprioceptive", "context")
        })
        model = TransformerModel(space, 1).eval()
        self.assertFalse(model.training)
        self.assert_init_rejected("CONSISTENT_DROPOUT=True")


class TaskRoutingTest(ConfigTestCase):
    def test_collection_bootstrap_and_buffer_keep_pair_and_task_ids(self):
        for consumer in ("late_fusion", "entropy", "film", "none"):
            with self.subTest(consumer=consumer):
                cfg.PPO.NUM_ENVS = 3
                cfg.PPO.TIMESTEPS = 1
                cfg.PPO.MAX_ITERS = 1
                cfg.PPO.EARLY_EXIT = False
                cfg.MODEL.MAX_LIMBS = cfg.MODEL.LIMB_EMBED_SIZE = 1
                cfg.ROBOSUITE.ENV_NAMES = ["Door", "Wipe", "Lift", "Door"]
                cfg.MODEL.TRANSFORMER.PER_NODE_EMBED = False
                cfg.MODEL.TRANSFORMER.USE_HN_TASK = consumer == "film"
                cfg.MODEL.TASK_LATE_FUSION = consumer == "late_fusion"
                cfg.PPO.TASK_ENTROPY_COEFS = [0.1, 0.2, 0.3] if consumer == "entropy" else []
                obs = {"x": torch.ones(3, 1), "act_padding_mask": torch.zeros(3, 1)}
                space = gym.spaces.Dict({
                    key: gym.spaces.Box(-np.inf, np.inf, shape=(1,), dtype=np.float32)
                    for key in obs
                })
                trainer = PPO.__new__(PPO)
                trainer.device = torch.device("cpu")
                trainer.buffer = Buffer(space, (1,))
                trainer.optimizer = torch.optim.Adam(nn.Linear(1, 1).parameters())
                trainer.lr_scale = [1.0]
                trainer.envs = SimpleNamespace(
                    reset=Mock(return_value=obs), get_unimal_idx=Mock(return_value=[1, 2, 3]),
                    step=Mock(return_value=(obs, torch.ones(3, 1), [False] * 3, [{}] * 3)),
                )
                trainer.agent = SimpleNamespace(
                    act=Mock(return_value=(torch.zeros(3, 1), torch.zeros(3, 1),
                                           torch.zeros(3, 1), None, None)),
                    get_value=Mock(return_value=torch.zeros(3, 1)),
                )
                trainer.train_meter = SimpleNamespace(add_ep_info=Mock())
                trainer.save_sampled_agent_seq = Mock()
                trainer.train_on_batch = Mock(side_effect=RuntimeError("collection boundary"))
                with self.assertRaisesRegex(RuntimeError, "collection boundary"):
                    trainer.train()
                expected_tasks = [2, 1, 0] if consumer != "none" else [0, 0, 0]
                for method in (trainer.agent.act, trainer.agent.get_value):
                    self.assertEqual(method.call_args.kwargs["unimal_ids"].tolist(), expected_tasks)
                self.assertEqual(trainer.buffer.unimal_ids.tolist(),
                                 [[1, 2, 3]] if consumer != "none" else [[0, 0, 0]])
                self.assertEqual(trainer.envs.get_unimal_idx.call_count, 2 if consumer != "none" else 0)
                self.assertEqual(trainer.train_on_batch.call_args.args[1].tolist(), [0, 2, 1, 0])


class SmallGaussianPolicy(nn.Module):
    """A deterministic-in-training fixture; only action sampling is stochastic."""

    def __init__(self, relation_key):
        super().__init__()
        self.relation_key = relation_key
        self.encoder = TransformerEncoderLayerResidual(8, 2, 16, dropout=0, batch_first=True)
        self.actor = nn.Linear(8, 2)
        self.critic = nn.Linear(8, 1)
        self.log_std = nn.Parameter(torch.zeros(2))

    def forward(self, obs, act=None, **kwargs):
        features = self.encoder(
            obs["x"], morphology_info={self.relation_key: obs["relations"]},
        ).mean(dim=1)
        pi = Normal(self.actor(features), self.log_std.exp())
        logp = None if act is None else pi.log_prob(act).sum(-1, keepdim=True)
        return self.critic(features), pi, logp, pi.entropy().mean(-1), None, None


class PPOTrainingContractTest(ConfigTestCase):
    def make_trainer(self, branch="swat", symlog=False, clipped=True):
        key = self.configure_attention(branch)
        cfg.MODEL.TRANSFORMER.EMBEDDING_DROPOUT = False
        cfg.MODEL.MAX_LIMBS = 3
        cfg.MODEL.LIMB_EMBED_SIZE = 8
        cfg.PPO.NUM_ENVS = 1
        cfg.PPO.TIMESTEPS = 4
        cfg.PPO.BATCH_SIZE = 2
        cfg.PPO.EPOCHS = 2
        cfg.PPO.USE_SYMLOG_CRITIC = symlog
        cfg.PPO.USE_CLIP_VALUE_FUNC = clipped
        cfg.PPO.KL_TARGET_COEF = 9.0
        cfg.PPO.TASK_ENTROPY_COEFS = []
        cfg.PPO.ENTROPY_COEF = 0.0
        cfg.SAVE_HIST_WEIGHTS = False

        policy = SmallGaussianPolicy(key).train()
        obs = {
            "x": torch.randn(4, 3, 8),
            "relations": torch.randn(4, 3, 3, 3),
            "act_padding_mask": torch.zeros(4, 2),
        }
        space = gym.spaces.Dict({
            k: gym.spaces.Box(-np.inf, np.inf, shape=tuple(v.shape[1:]), dtype=np.float32)
            for k, v in obs.items()
        })
        buffer = Buffer(space, (2,))
        # Collect singly and optimize shuffled mixed minibatches, as in PPO.
        with torch.no_grad():
            for index in range(4):
                single_obs = {k: v[index:index + 1] for k, v in obs.items()}
                value, pi, *_ = policy(single_obs)
                action = pi.sample()
                logp = pi.log_prob(action).sum(-1, keepdim=True)
                buffer.insert(
                    single_obs, action, logp, value, torch.ones(1, 1),
                    torch.ones(1, 1), torch.ones(1, 1), None, None, torch.zeros(1, dtype=torch.long),
                )
            buffer.compute_returns(torch.zeros(1, 1))

        trainer = PPO.__new__(PPO)
        trainer.actor_critic = policy
        trainer.buffer = buffer
        trainer.device = torch.device("cpu")
        trainer.optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
        trainer.optimizer.step = Mock(wraps=trainer.optimizer.step)
        trainer.train_meter = SimpleNamespace(add_train_stat=Mock())
        trainer.log_metric = Mock()
        return trainer

    def test_unchanged_likelihood_then_real_adam_updates(self):
        for branch in ("morphology", "swat"):
            for symlog in (False, True):
                for clipped in (False, True):
                    with self.subTest(branch=branch, symlog=symlog, clipped=clipped):
                        trainer = self.make_trainer(branch, symlog, clipped)
                        with torch.no_grad():
                            for batch in trainer.buffer.get_sampler(torch.ones_like(trainer.buffer.ret)):
                                _, _, logp, *_ = trainer.actor_critic(batch["obs"], batch["act"])
                                torch.testing.assert_close(logp, batch["logp_old"], rtol=0, atol=2e-6)
                                torch.testing.assert_close(
                                    (logp - batch["logp_old"]).exp(), torch.ones_like(logp), rtol=0, atol=2e-6,
                                )
                        before = {k: p.detach().clone() for k, p in trainer.actor_critic.named_parameters()}
                        steps = trainer.train_on_batch(0, torch.tensor([0]))
                        self.assertEqual(steps, 4)
                        self.assertEqual(trainer.optimizer.step.call_count, steps)
                        self.assertTrue(trainer.optimizer.state)
                        for state in trainer.optimizer.state.values():
                            self.assertEqual(state["step"].item(), steps)
                        for name in ("actor.weight", "critic.weight"):
                            self.assertFalse(torch.equal(before[name], trainer.actor_critic.state_dict()[name]))
                        self.assertTrue(all(torch.isfinite(p).all() for p in trainer.actor_critic.parameters()))
                        trainer.log_metric.assert_called_with(
                            {"PPO/optimizer_steps": 4, "PPO/kl_early_stop": 0}, 4,
                        )

    def test_pre_update_kl_fails_loudly_without_forcing_a_step(self):
        trainer = self.make_trainer()
        trainer.buffer.logp.add_(0.5)
        before = {k: p.detach().clone() for k, p in trainer.actor_critic.named_parameters()}
        with self.assertRaisesRegex(RuntimeError, "zero optimizer steps.*KL early stop") as error:
            trainer.train_on_batch(7, torch.tensor([0]))
        self.assertIn("threshold=0.09", str(error.exception))
        self.assertIn("dropout", str(error.exception))
        trainer.optimizer.step.assert_not_called()
        self.assertFalse(trainer.optimizer.state)
        for name, parameter in trainer.actor_critic.named_parameters():
            torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
        metrics, step = trainer.log_metric.call_args.args
        self.assertEqual(step, 32)
        self.assertEqual(metrics["PPO/optimizer_steps"], 0)
        self.assertEqual(metrics["PPO/kl_early_stop"], 1)
        self.assertAlmostEqual(metrics["approx_kl"], 0.5, places=5)
        self.assertNotIn("pi_loss", metrics)

    def test_kl_stop_after_an_update_remains_valid(self):
        trainer = self.make_trainer()
        batches = list(trainer.buffer.get_sampler(torch.ones_like(trainer.buffer.ret)))
        batches[1]["logp_old"] = batches[1]["logp_old"] + 1
        with patch.object(trainer.buffer, "get_sampler", return_value=iter(batches)):
            steps = trainer.train_on_batch(0, torch.tensor([0]))
        self.assertEqual(steps, 1)
        self.assertEqual(trainer.optimizer.step.call_count, 1)
        metrics = trainer.log_metric.call_args.args[0]
        self.assertEqual(metrics["PPO/optimizer_steps"], 1)
        self.assertEqual(metrics["PPO/kl_early_stop"], 1)
        self.assertGreater(metrics["approx_kl"], 0.09)

    def test_explicitly_disabled_kl_guard_still_allows_updates(self):
        trainer = self.make_trainer()
        cfg.PPO.KL_TARGET_COEF = None
        trainer.buffer.logp.add_(0.5)
        self.assertEqual(trainer.train_on_batch(0, torch.tensor([0])), 4)

    def test_empty_sampler_and_zero_epochs_fail_loudly(self):
        for epochs in (0, 2):
            with self.subTest(epochs=epochs):
                trainer = self.make_trainer()
                cfg.PPO.EPOCHS = epochs
                with patch.object(trainer.buffer, "get_sampler", return_value=iter(())):
                    with self.assertRaisesRegex(RuntimeError, "zero optimizer steps.*no minibatches"):
                        trainer.train_on_batch(0, torch.tensor([0]))
                trainer.optimizer.step.assert_not_called()
                trainer.log_metric.assert_called_with(
                    {"PPO/optimizer_steps": 0, "PPO/kl_early_stop": 0}, 4,
                )


if __name__ == "__main__":
    unittest.main()
