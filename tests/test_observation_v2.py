"""Native, CPU-only schema and actor/critic contract checks (not learning tests)."""
from pathlib import Path
import unittest

import numpy as np
import torch

from metamorph.config import cfg
from metamorph.algos.ppo.envs import _build_inner_robosuite_stack
from metamorph.algos.ppo.model import ActorCritic
from metamorph.envs.object_schema import field_slices, actor_feature_masks, PRIMARY_GEOMS
from metamorph.envs.wrappers.robosuite_wrappers import RobosuiteNodeCentricObservation


ROOT = Path(__file__).resolve().parents[1]


class ObservationV2Test(unittest.TestCase):
    def setUp(self):
        self.previous = cfg.clone()
        self.frozen = cfg.is_frozen()
        np.random.seed(1105)
        torch.manual_seed(1105)
        torch.set_num_threads(1)
        self.envs = []

    def tearDown(self):
        for env in self.envs:
            env.close()
        cfg.defrost()
        cfg.clear()
        cfg.update(self.previous)
        if self.frozen:
            cfg.freeze()

    def configure(self, mode='jnt', privileged=False, method='manimorph'):
        cfg.defrost()
        cfg.clear()
        cfg.update(self.previous.clone())
        name = f'{method}_obs2_5task_{mode}' + ('_privileged' if privileged else '')
        cfg.merge_from_file(str(ROOT / 'configs/cluster' / (name + '.yaml')))
        cfg.DEVICE = 'cpu'
        cfg.RNG_SEED = 1105
        cfg.PPO.NUM_ENVS = 1
        cfg.PPO.BATCH_SIZE = 1

    def build(self, task, mode='jnt', robot='Panda'):
        env = _build_inner_robosuite_stack(dict(env_name=task, robot_names=[robot],
            controller_names=['JOINT_VELOCITY' if mode == 'jnt' else 'OSC_POSE'],
            gripper_types='WipingGripper' if task == 'Wipe' else 'default'))
        self.envs.append(env)
        node = env
        while not isinstance(node, RobosuiteNodeCentricObservation):
            node = node.env
        return env, node

    def test_native_descriptors_signs_and_static_context(self):
        for mode in ['jnt', 'osc']:
            self.configure(mode)
            for task in ['Door', 'Lift', 'Wipe', 'Reach', 'Push']:
                with self.subTest(mode=mode, task=task):
                    env, node = self.build(task, mode)
                    obs = env.reset()
                    native = node.base_env_ref.env
                    raw = node.base_env_ref._convert_observation(native._get_observations(force_update=True))
                    parsed = node._parse_object_state(raw)
                    np.testing.assert_allclose(parsed['eef_to_target_pos'],
                        parsed['target_pos'] - raw['robot0_eef_pos'])
                    self.assertTrue(np.all(parsed['object_size'] > 0))
                    self.assertTrue(np.all(parsed['surface_size'] > 0))
                    self.assertGreater(parsed['surface_friction'][0], 0)
                    np.testing.assert_allclose(np.linalg.norm(parsed['surface_normal_world']), 1)
                    if task == 'Door':
                        self.assertEqual(parsed['hinge_valid'][0], 1)
                        self.assertEqual(parsed['latch_valid'][0], 1)
                        self.assertGreater(parsed['hinge_damping'][0], 0)
                        self.assertGreater(np.linalg.norm(parsed['handle_to_hinge_local']), 0)
                        np.testing.assert_allclose(parsed['eef_to_secondary_pos'],
                            parsed['secondary_target_pos'] - raw['robot0_eef_pos'])
                    if task == 'Wipe':
                        self.assertEqual(parsed['initial_patch_count'][0], native.num_markers)
                        self.assertGreater(parsed['initial_patch_radius'][0], 0)
                        self.assertGreater(np.linalg.norm(parsed['initial_patch_extent_surface']), 0)
                    if task in ('Lift', 'Door', 'Push'):
                        self.assertGreater(parsed['object_mass'][0], 0)
                        self.assertTrue(np.all(parsed['object_inertia'] > 0))
                        gid = node.model.geom_name2id(PRIMARY_GEOMS[task])
                        bid = int(node.model.geom_bodyid[gid])
                        np.testing.assert_allclose(parsed['object_mass'], [node.model.body_mass[bid]])
                        np.testing.assert_allclose(parsed['object_inertia'], node.model.body_inertia[bid])
                        np.testing.assert_allclose(parsed['object_com_local'], node.model.body_ipos[bid])
                        np.testing.assert_allclose(parsed['object_friction'], node.model.geom_friction[gid])
                    before = obs['context'].copy()
                    for _ in range(3):
                        obs, reward, done, info = env.step(np.zeros(env.action_space.shape, np.float32))
                        self.assertTrue(np.isfinite(reward))
                        self.assertTrue(all(np.isfinite(v).all() for v in obs.values()))
                        np.testing.assert_array_equal(obs['context'], before)
                    self.assertEqual(obs['proprioceptive'].size, node.global_max_limbs * node.limb_obs_size)
                    env.close()
                    self.envs.remove(env)

    def test_other_training_arms_native_reset_and_step(self):
        for mode in ['jnt', 'osc']:
            self.configure(mode)
            for robot in ['UR5e', 'Kinova3', 'IIWA', 'Jaco']:
                for task in ['Door', 'Lift', 'Wipe', 'Reach', 'Push']:
                    with self.subTest(mode=mode, robot=robot, task=task):
                        env, node = self.build(task, mode, robot)
                        obs = env.reset()
                        obs, reward, _, _ = env.step(np.zeros(env.action_space.shape, np.float32))
                        self.assertTrue(all(np.isfinite(v).all() for v in obs.values()))
                        self.assertTrue(np.isfinite(reward))
                        if task == 'Push':
                            self.assertEqual(node.base_env_ref.env.robots[0].gripper.dof, 0)
                        env.close()
                        self.envs.remove(env)

    def test_context_refreshes_on_reset_and_missing_pose_fails(self):
        self.configure()
        env, node = self.build('Lift')
        env.reset()
        gid = node.model.geom_name2id('cube_g0')
        bid = int(node.model.geom_bodyid[gid])
        old = node._static_object_context['object_mass'].copy()
        node.model.body_mass[bid] *= 2
        env.reset()
        np.testing.assert_allclose(node._static_object_context['object_mass'], 2 * old)
        raw = node.base_env_ref._convert_observation(node.base_env_ref.env._get_observations(force_update=True))
        del raw['cube_pos']
        with self.assertRaises(KeyError):
            node._parse_object_state(raw)

    def test_independent_environment_masks(self):
        self.configure()
        first, _ = self.build('Lift', robot='Panda')
        expected = first.reset()['act_padding_mask'].copy()
        second, _ = self.build('Push', robot='UR5e')
        second.reset()
        actual, _, _, _ = first.step(np.zeros(first.action_space.shape, np.float32))
        np.testing.assert_array_equal(actual['act_padding_mask'], expected)

    def test_named_privileged_fields_and_input_isolation(self):
        for method, mode in [(m, c) for m in ['manimorph', 'modumorph'] for c in ['jnt', 'osc']]:
            with self.subTest(method=method, mode=mode):
                self.configure(mode, privileged=True, method=method)
                env, node = self.build('Lift', mode)
                obs = env.reset()
                sl = field_slices(node.context_feat_cfg['object'])['object_mass']
                actor_ctx = obs['context'].reshape(cfg.MODEL.MAX_LIMBS, -1)
                critic_ctx = obs['critic_context'].reshape(cfg.MODEL.MAX_LIMBS, -1)
                self.assertEqual(actor_ctx[-1, sl][0], 0)
                self.assertGreater(critic_ctx[-1, sl][0], 0)
                model = ActorCritic(env.observation_space, env.action_space).eval()
                inputs = {k: torch.as_tensor(v).unsqueeze(0).float() for k, v in obs.items()}
                inputs['critic_context'].requires_grad_()
                ids = torch.tensor([1])
                value, policy, *_ = model(inputs, unimal_ids=ids)
                grad = torch.autograd.grad(value.sum(), inputs['critic_context'], retain_graph=True)[0]
                self.assertGreater(grad.abs().sum().item(), 0)
                changed = {k: v.detach().clone() for k, v in inputs.items()}
                changed['critic_context'][:, -node.context_obs_size + sl.start] += 1
                value2, policy2, *_ = model(changed, unimal_ids=ids)
                torch.testing.assert_close(policy.mean, policy2.mean, rtol=0, atol=0)
                self.assertFalse(torch.equal(value, value2))
                deployment = {k: v for k, v in changed.items() if not k.startswith('critic_')}
                _, policy3, *_ = model(deployment, unimal_ids=ids, compute_val=False)
                torch.testing.assert_close(policy2.mean, policy3.mean, rtol=0, atol=0)
                loss = value.square().mean() + policy.mean.square().mean()
                loss.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
                env.close()
                self.envs.remove(env)

    def test_all_tasks_reach_the_model_and_storage(self):
        from metamorph.algos.ppo.buffer import Buffer
        for privileged in [False, True]:
            self.configure(privileged=privileged)
            examples = []
            for task in ['Door', 'Lift', 'Push', 'Reach', 'Wipe']:
                env, node = self.build(task)
                examples.append(env.reset())
            model = ActorCritic(env.observation_space, env.action_space).eval()
            batch = {key: torch.as_tensor(np.stack([x[key] for x in examples])).float()
                     for key in examples[0]}
            value, policy, *_ = model(batch, unimal_ids=torch.arange(5))
            self.assertTrue(torch.isfinite(value).all())
            self.assertTrue(torch.isfinite(policy.mean).all())
            cfg.PPO.TIMESTEPS = 1
            cfg.PPO.NUM_ENVS = cfg.PPO.BATCH_SIZE = 5
            buffer = Buffer(env.observation_space, env.action_space.shape)
            zeros = torch.zeros(5, 1)
            buffer.insert(batch, policy.mean.detach(), zeros, value.detach(), zeros,
                          torch.ones(5, 1), torch.ones(5, 1), 0, 0, torch.arange(5))
            sampled = next(buffer.get_sampler(zeros))
            for key in batch:
                torch.testing.assert_close(sampled['obs'][key], batch[key][sampled['original_indices']])

    def test_hard_reset_refreshes_model_context(self):
        self.configure()
        cfg.ROBOSUITE.ENV_ARGS.hard_reset = True
        env, node = self.build('Wipe')
        env.reset()
        old_model = node.model
        env.reset()
        self.assertIsNot(old_model, node.model)
        self.assertIs(node.model, node.base_env_ref.env.sim.model)
        self.assertGreater(node._static_object_context['initial_patch_radius'][0], 0)

    def test_new_task_rewards_and_success(self):
        self.configure()
        env, node = self.build('Reach')
        env.reset()
        native = node.base_env_ref.env
        ee = native.sim.data.site_xpos[native.robots[0].eef_site_id].copy()
        native.goal_pos = ee.copy()
        self.assertTrue(native._check_success())
        self.assertEqual(native.reward(), 1.0)
        native.goal_pos = ee + [0.1, 0, 0]
        near = native.reward()
        native.goal_pos = ee + [0.3, 0, 0]
        self.assertGreater(near, native.reward())
        self.assertFalse(native._check_success())
        env, node = self.build('Push')
        env.reset()
        native = node.base_env_ref.env
        qpos = native.sim.data.get_joint_qpos(native.cube.joints[0]).copy()
        qpos[2] = native.table_offset[2] + native.sim.model.geom_size[native.sim.model.geom_name2id('cube_g0')][2]
        native.sim.data.set_joint_qpos(native.cube.joints[0], qpos)
        native.sim.forward()
        native.goal_pos = qpos[:3].copy()
        self.assertTrue(native._check_success())
        self.assertEqual(native.reward(), 1.0)
        qpos[2] += 0.1
        native.sim.data.set_joint_qpos(native.cube.joints[0], qpos)
        native.sim.forward()
        self.assertFalse(native._check_success())
        self.assertEqual(native.reward(), 0.0)

    def test_unknown_field_is_rejected(self):
        self.configure(privileged=True)
        cfg.MODEL.PRIVILEGED_CRITIC.CONTEXT_FIELDS = ['object.typo_mass']
        with self.assertRaisesRegex(ValueError, 'Unknown privileged'):
            actor_feature_masks({}, {'object': [('object_mass', 1)]}, cfg.MODEL.PRIVILEGED_CRITIC)

    def test_all_configs_define_exact_five_task_matrix(self):
        for mode in ['osc', 'jnt']:
            for method in ['manimorph', 'modumorph']:
                for privileged in [False, True]:
                    self.configure(mode, privileged, method)
                    pairs = list(zip(cfg.ROBOSUITE.TRAINING_MORPHOLOGIES, cfg.ROBOSUITE.ENV_NAMES))
                    self.assertEqual(len(pairs), 25)
                    self.assertEqual(len(set(pairs)), 25)
                    self.assertEqual(len(cfg.ROBOSUITE.CONTROLLERS), 25)
                    self.assertEqual(len(cfg.ROBOSUITE.GRIPPER_TYPES), 25)
                    self.assertEqual(set(t for _, t in pairs), {'Door', 'Lift', 'Wipe', 'Reach', 'Push'})
                    self.assertFalse(cfg.LOGGING.USE_WANDB)


if __name__ == '__main__':
    unittest.main()
