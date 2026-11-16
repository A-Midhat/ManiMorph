"""PPO dropout, padded conditioning and asymmetric-information regressions."""
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import gym
import numpy as np
import torch

from metamorph.config import cfg
from metamorph.algos.ppo.model import ActorCritic, TransformerModel


ROOT = Path(__file__).resolve().parents[1]


class ModelInformationContractTest(unittest.TestCase):
    def setUp(self):
        self.saved = cfg.clone()
        self.frozen = cfg.is_frozen()
        cfg.defrost()
        torch.manual_seed(16)
        torch.set_num_threads(1)

    def tearDown(self):
        cfg.defrost()
        cfg.clear()
        cfg.update(self.saved)
        if self.frozen:
            cfg.freeze()

    def build(self, method='manimorph', controller='jnt', restricted=False):
        cfg.merge_from_file(str(ROOT / 'configs/cluster' /
            f'{method}_obs2_5task_{controller}_privileged.yaml'))
        cfg.MODEL.PRIVILEGED_CRITIC.USE_FULL_INFORMATION = not restricted
        cfg.MODEL.TRANSFORMER.NLAYERS = 1
        cfg.MODEL.TRANSFORMER.DIM_FEEDFORWARD = 64
        cfg.DEVICE = 'cpu'
        n, batch = cfg.MODEL.MAX_LIMBS, 2
        act_dim = n * cfg.MODEL.TRANSFORMER.DECODER_OUT_DIM
        shapes = dict(proprioceptive=(n * 39,), context=(n * 78,),
            critic_proprioceptive=(n * 39,), critic_context=(n * 78,),
            obs_padding_mask=(n,), act_padding_mask=(act_dim,), edges=(20,),
            SWAT_RE=(n, n, 3), traversals=(n, 3))
        space = gym.spaces.Dict({k: gym.spaces.Box(-np.inf, np.inf, s, np.float32)
                                 for k, s in shapes.items()})
        obs = {k: torch.zeros(batch, *s) for k, s in shapes.items()}
        for k in ('context', 'proprioceptive'):
            obs[k] = torch.randn_like(obs[k]) * .1
            obs['critic_' + k] = obs[k].clone()
        obs['obs_padding_mask'][:, 3:9] = 1
        model = ActorCritic(space, gym.spaces.Box(-1, 1, (act_dim,), np.float32))
        return model, obs

    def test_embedding_dropout_replays_mask_not_zero_activations(self):
        model, _ = self.build()
        net = model.mu_net.train()
        cfg.MODEL.TRANSFORMER.EMBEDDING_DROPOUT = True
        cfg.MODEL.TRANSFORMER.CONSISTENT_DROPOUT = True
        x = torch.zeros(11, 2, 128)
        output, mask = net._embedding_dropout(x)
        self.assertTrue((mask == 1).any())
        self.assertTrue((mask == 0).any())
        replay, _ = net._embedding_dropout(x + 1, mask)
        torch.testing.assert_close(replay, mask.permute(1, 0, 2) / .9)
        net.eval()
        out, _ = net._embedding_dropout(x + 1)
        torch.testing.assert_close(out, x + 1)

    def test_consistent_dropout_preserves_full_policy_likelihoods(self):
        model, obs = self.build()
        model.train()
        cfg.MODEL.TRANSFORMER.EMBEDDING_DROPOUT = True
        cfg.MODEL.TRANSFORMER.CONSISTENT_DROPOUT = True
        ids = torch.tensor([0, 1])
        value, policy, _, _, mv, mp = model(obs, unimal_ids=ids)
        actions = policy.sample()
        value2, policy2, *_ = model(obs, unimal_ids=ids,
            dropout_mask_v=mv, dropout_mask_mu=mp)
        torch.testing.assert_close(policy.log_prob(actions), policy2.log_prob(actions),
                                   rtol=0, atol=0)
        torch.testing.assert_close(value, value2, rtol=0, atol=0)

    def test_film_pooling_ignores_padding_in_all_modes(self):
        net = TransformerModel.__new__(TransformerModel)
        torch.nn.Module.__init__(net)
        net.model_args = cfg.MODEL.TRANSFORMER
        context = torch.tensor([[[2.]], [[4.]], [[99.]], [[6.]]])
        padding = torch.tensor([[False, False, True, False]])
        cfg.MODEL.ADD_OBJECT_NODE = True
        expected = {'avg_nodes': [[4.]], 'avg_nodes_no_object': [[3.]],
                    'all_nodes': [[2., 4., 0., 6.]], 'object_only': [[6.]]}
        for mode, values in expected.items():
            cfg.MODEL.TRANSFORMER.FILM_CONTEXT_MODE = mode
            torch.testing.assert_close(net._film_context(context, padding), torch.tensor(values))
        cfg.MODEL.TRANSFORMER.FILM_CONTEXT_MODE = 'task_only'
        self.assertEqual(net._film_context(context, padding).shape, (1, 0))
        cfg.MODEL.ADD_OBJECT_NODE = False
        cfg.MODEL.TRANSFORMER.FILM_CONTEXT_MODE = 'avg_nodes_no_object'
        torch.testing.assert_close(net._film_context(context, padding), torch.tensor([[4.]]))

    def test_padded_features_do_not_change_valid_outputs(self):
        for encoder in ('linear', 'transformer'):
            cfg.MODEL.TRANSFORMER.HN_CONTEXT_ENCODER = encoder
            model, obs = self.build()
            model.eval()
            ids = torch.tensor([0, 1])
            value, policy, *_ = model(obs, unimal_ids=ids)
            altered = {k: v.clone() for k, v in obs.items()}
            for key in ('context', 'proprioceptive', 'critic_context', 'critic_proprioceptive'):
                altered[key].reshape(2, 11, -1)[:, 3:9] = 10
            value2, policy2, *_ = model(altered, unimal_ids=ids)
            valid = ~obs['obs_padding_mask'].bool()
            torch.testing.assert_close(policy.mean[valid], policy2.mean[valid], atol=1e-6, rtol=0)
            torch.testing.assert_close(value, value2, atol=1e-6, rtol=0)

    def test_restricted_critic_cannot_read_full_observations(self):
        for method in ('manimorph', 'modumorph'):
            for controller in ('jnt', 'osc'):
                with self.subTest(method=method, controller=controller):
                    model, obs = self.build(method, controller, restricted=True)
                    model.eval()
                    ids = torch.tensor([0, 1])
                    v, p, *_ = model(obs, unimal_ids=ids)
                    obs['critic_context'] += 100
                    obs['critic_proprioceptive'] -= 100
                    v2, p2, *_ = model(obs, unimal_ids=ids)
                    torch.testing.assert_close(v, v2, atol=0, rtol=0)
                    torch.testing.assert_close(p.mean, p2.mean, atol=0, rtol=0)

    def test_named_task_state_exclusions_preserve_targets_and_geometry(self):
        from metamorph.algos.ppo.envs import _build_inner_robosuite_stack
        from metamorph.envs.object_schema import field_slices
        from metamorph.envs.wrappers.robosuite_wrappers import RobosuiteNodeCentricObservation
        self.build()
        for task, fields in [('Door', {'hinge_qpos': .2, 'handle_qpos': .1}),
                             ('Wipe', {'proportion_wiped': .3, 'wipe_radius': .12})]:
            env = _build_inner_robosuite_stack(dict(env_name=task, robot_names=['Panda'],
                controller_names=['JOINT_VELOCITY'],
                gripper_types='WipingGripper' if task == 'Wipe' else 'default'))
            try:
                env.reset()
                node = env
                while not isinstance(node, RobosuiteNodeCentricObservation):
                    node = node.env
                native = node.base_env_ref.env
                raw = node.base_env_ref._convert_observation(native._get_observations(force_update=True))
                for name, value in fields.items():
                    raw[name] = np.array([value], dtype=np.float32)
                obs = node.observation(raw)
                actor = obs['proprioceptive'].reshape(11, -1)[-1]
                critic = obs['critic_proprioceptive'].reshape(11, -1)[-1]
                slices = field_slices(node.proprio_feat_cfg['object'])
                for name, value in fields.items():
                    np.testing.assert_allclose(actor[slices[name]], 0)
                    np.testing.assert_allclose(critic[slices[name]], value)
                np.testing.assert_array_equal(actor[slices['target_pos']], critic[slices['target_pos']])
                sizes = field_slices(node.context_feat_cfg['object'])['object_size']
                self.assertTrue((obs['context'].reshape(11, -1)[-1, sizes] > 0).all())
            finally:
                env.close()

    def test_time_limit_does_not_override_explicit_failure(self):
        from metamorph.algos.ppo.envs import TimeLimitMask
        class Terminal(gym.Env):
            _max_episode_steps = _elapsed_steps = 500
            action_space = observation_space = gym.spaces.Box(-1, 1, (1,), np.float32)
            def step(self, action):
                return np.zeros(1), 0., True, {'terminal_reason': self.reason}
        native = Terminal()
        env = TimeLimitMask(native)
        for reason in ('success', 'failure', 'native_termination', 'horizon'):
            native.reason = reason
            _, _, _, info = env.step(np.zeros(1))
            self.assertEqual(info.get('timeout', False), reason == 'horizon')

    def test_external_adapter_is_explicit_and_verified(self):
        from metamorph.algos.ppo.envs import _register_external_robots
        from robosuite.models.robots.robot_model import REGISTERED_ROBOTS
        from robosuite.robots import ROBOT_CLASS_MAPPING
        cfg.ROBOSUITE.ROBOT_ADAPTER_MODULE = 'test_only_adapter'
        with patch('metamorph.algos.ppo.envs.importlib.import_module') as load:
            _register_external_robots(['Panda'])
            load.assert_not_called()
            load.side_effect = ImportError('missing module')
            with self.assertRaisesRegex(ImportError, 'audited model bundle'):
                _register_external_robots(['TestOnlyArm'])
            load.side_effect = None
            load.return_value = SimpleNamespace(register=lambda name: None)
            with self.assertRaisesRegex(ValueError, 'did not register'):
                _register_external_robots(['TestOnlyArm'])
            def register(name):
                REGISTERED_ROBOTS[name] = object
                ROBOT_CLASS_MAPPING[name] = object
            load.return_value = SimpleNamespace(register=register)
            with patch.dict(REGISTERED_ROBOTS), patch.dict(ROBOT_CLASS_MAPPING):
                _register_external_robots(['TestOnlyArm'])
                self.assertIn('TestOnlyArm', ROBOT_CLASS_MAPPING)


if __name__ == '__main__':
    unittest.main()
