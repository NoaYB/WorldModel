import unittest
from types import SimpleNamespace

from red_world_model.outcomes import EscalationTracker


class EscalationTrackerTests(unittest.TestCase):
    def test_first_step_and_sticky_outcome(self):
        tracker = EscalationTracker()
        tracker.observe(SimpleNamespace(obs={'a': {'escalated': 0}}), 1)
        self.assertEqual(tracker.report()['first_escalation_step'], None)
        tracker.observe(SimpleNamespace(obs={'a': {'escalated': 1}}), 2)
        tracker.observe(SimpleNamespace(obs={}), 3)
        self.assertEqual(tracker.report(), {
            'escalation_observed': True,
            'escalated_hosts': ['a'],
            'first_escalation_step': 2,
        })
        tracker.reset()
        self.assertFalse(tracker.report()['escalation_observed'])


if __name__ == '__main__':
    unittest.main()
