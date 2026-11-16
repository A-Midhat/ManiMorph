"""Submission safety tests; no SSH, Slurm jobs or simulator construction."""
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch, MagicMock

ROOT = Path(__file__).resolve().parents[1]


class ResourceProfileTest(unittest.TestCase):
    def profile(self, gres, cpus='', mem=''):
        return subprocess.run(
            ['bash', '-c', 'source scripts/cluster/resource_profile.sh; '
             'configure_resources || exit; printf "%s %s" "$CPUS_PER_TASK" "$MEM_REQUEST"'],
            cwd=ROOT, env=dict(os.environ, GRES=gres, CPUS_PER_TASK=cpus, MEM_REQUEST=mem),
            capture_output=True, text=True)

    def test_balanced_defaults(self):
        for gpu, expected in [('gpu:a100:1', '12 48G'),
                              ('gpu:a100_3g.20gb:1', '6 32G'),
                              ('gpu:a100_2g.10gb:1', '3 16G')]:
            with self.subTest(gpu=gpu):
                result = self.profile(gpu)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout, expected)

    def test_oversized_and_unknown_requests_rejected(self):
        for args in [('gpu:a100:1', '16', ''), ('gpu:a100_3g.20gb:1', '8', ''),
                     ('gpu:a100_2g.10gb:1', '3', '48G'), ('gpu:a100:1', '0', ''),
                     ('gpu:a100:1', '', 'bad'), ('gpu:unknown:1', '', '')]:
            with self.subTest(args=args):
                self.assertNotEqual(self.profile(*args).returncode, 0)

    def test_resource_gate_dry_run_and_iteration_bound(self):
        cmd = ['bash', 'scripts/cluster/launch_resource_gate.sh',
               'configs/cluster/manimorph_obs2_5task_jnt.yaml', '4177', 'jnt']
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('W&B disabled', result.stdout)
        result = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, GATE_ITERATIONS_OVERRIDE='11'),
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)

    def test_full_launch_requires_resource_acknowledgement(self):
        commands = [
            ['bash', 'scripts/cluster/launch_all.sh', '--method', 'manimorph',
             '--seed', '4177', '--controller', 'jnt'],
            ['bash', 'scripts/cluster/launch_v2_gate.sh', '--gate', 'rescue', '--submit'],
        ]
        for cmd in commands:
            with self.subTest(cmd=cmd):
                result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                                        env=dict(os.environ, MANIMORPH_RESOURCE_VALIDATED='0'))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('full-shape resource gate', result.stderr)


class RobotSizePreflightTest(unittest.TestCase):
    def test_legacy_null_gripper_list_uses_defaults_and_wipe_tool(self):
        from metamorph.utils import robosuite_utils as ru
        with patch.object(ru.robosuite, 'make', return_value=MagicMock()) as make, \
             patch.object(ru, 'load_controller_config', return_value={}), \
             patch.object(ru, 'count_limbs_and_joints', return_value=(9, 8)):
            ru.max_limbs_joints(['Panda', 'Panda'], ['Lift', 'Wipe'],
                               ['JOINT_VELOCITY'] * 2, {}, [None])
            self.assertNotIn('gripper_types', make.call_args_list[0].kwargs)
            self.assertEqual(make.call_args_list[1].kwargs['gripper_types'], 'WipingGripper')

    def test_uses_configured_grippers_and_closes_env(self):
        from metamorph.utils import robosuite_utils as ru
        env = MagicMock()
        with patch.object(ru.robosuite, 'make', return_value=env) as make, \
             patch.object(ru, 'load_controller_config', return_value={}), \
             patch.object(ru, 'count_limbs_and_joints', return_value=(9, 8)):
            self.assertEqual(ru.max_limbs_joints(
                ['Panda'], ['Wipe'], ['JOINT_VELOCITY'], {}, ['WipingGripper']), (9, 8))
            self.assertEqual(make.call_args.kwargs['gripper_types'], 'WipingGripper')
            env.close.assert_called_once()
