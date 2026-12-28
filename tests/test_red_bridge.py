import unittest
import numpy as np
from red_world_model.client import SimulatorClient
from red_world_model.data import RedReplay


class RedBridgeTests(unittest.TestCase):
    def test_real_subprocess_role_boundary(self):
        with SimulatorClient(steps=6) as client:
            message = client.request('reset')
            self.assertEqual(set(message), {'observation', 'legal_action_mask'})
            rng = np.random.default_rng(17)
            transitions = client.collect(lambda f: int(rng.choice(np.flatnonzero(f.legal))))
            replay = RedReplay(); replay.add(transitions)
            self.assertEqual(len(transitions), 6)
            self.assertTrue(transitions[-1].truncated)
            metrics = client.request('metrics')
            self.assertIsInstance(metrics['task_success'], bool)
            self.assertLessEqual(metrics['blue_responses'], 3)
            self.assertEqual(len(metrics['blue_deployments']), metrics['blue_responses'])
            self.assertEqual(metrics['blue_deploy_successes'],
                             sum(item['success'] for item in metrics['blue_deployments']))
            for item in metrics['blue_deployments']:
                self.assertTrue(item['success'])
                self.assertTrue(item['present_after_blue_action'])
                self.assertIsNotNone(item['decoy_id'])
            self.assertNotIn('task_success', replay.episodes[0])
            self.assertNotIn('blue_deployments', replay.episodes[0])

    def test_blue_deployments_execute_in_real_simulator(self):
        with SimulatorClient(steps=50, reward_mode='first_escalation') as client:
            rng = np.random.default_rng(17)
            client.collect(lambda f: int(rng.choice(np.flatnonzero(f.legal))),
                           seed=470001)
            metrics = client.request('metrics')
            self.assertEqual(metrics['blue_responses'], 2)
            self.assertEqual(metrics['blue_deploy_successes'], 2)
            self.assertEqual([item['step'] for item in metrics['blue_deployments']],
                             [4, 34])
            self.assertTrue(all(item['present_after_blue_action']
                                for item in metrics['blue_deployments']))


if __name__ == '__main__': unittest.main()
