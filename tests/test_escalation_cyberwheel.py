"""Positive integration check against the isolated 15-host simulator."""
import unittest

import numpy as np

from red_world_model.client import SimulatorClient


class EscalationCyberWheelTests(unittest.TestCase):
    def test_recorded_escalation_is_detected(self):
        rng = np.random.default_rng(1729)
        with SimulatorClient(steps=50, reward_mode='first_escalation') as client:
            transitions = client.collect(
                lambda frame: int(rng.choice(np.flatnonzero(frame.legal))), seed=1729)
            metrics = client.request('metrics')
        self.assertEqual(len(transitions), 50)
        self.assertTrue(metrics['escalation_observed'])
        self.assertTrue(metrics['escalated_hosts'])
        self.assertEqual(metrics['first_escalation_step'], 38)
        self.assertEqual([i + 1 for i, t in enumerate(transitions) if t.reward == 1.0], [38])
        self.assertEqual(sum(t.reward for t in transitions), 1.0)


if __name__ == '__main__':
    unittest.main()
