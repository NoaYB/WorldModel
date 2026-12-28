import unittest

import numpy as np

from evaluation_methodology.replay_audit import audit_episode


class ReplayAuditTests(unittest.TestCase):
    def setUp(self):
        self.episode = {
            "values": np.array([[0, 0], [1, 0]], dtype=np.float32),
            "known": np.array([[True, False], [True, False]]),
            "mask": np.array([[False, True], [True, False]]),
            "action": np.array([[0, 0], [0, 1]], dtype=np.float32),
            "reward": np.array([0, 2], dtype=np.float32),
            "reward_valid": np.array([False, True]),
            "terminated": np.array([False, False]),
            "truncated": np.array([False, True]),
            "valid": np.array([True, True]),
        }

    def test_action_uses_source_row_mask(self):
        self.assertEqual(audit_episode(self.episode, 2, 2), 1)

    def test_action_legal_only_at_destination_is_rejected(self):
        self.episode["action"][1] = [1, 0]
        with self.assertRaisesRegex(ValueError, "source mask"):
            audit_episode(self.episode, 2, 2)

    def test_non_one_hot_action_is_rejected(self):
        self.episode["action"][1] = [1, 1]
        with self.assertRaisesRegex(ValueError, "one-hot"):
            audit_episode(self.episode, 2, 2)

    def test_reset_reward_cannot_be_valid(self):
        self.episode["reward_valid"][0] = True
        with self.assertRaisesRegex(ValueError, "reset"):
            audit_episode(self.episode, 2, 2)

    def test_transition_after_boundary_is_rejected(self):
        self.episode["terminated"][0] = True
        with self.assertRaisesRegex(ValueError, "boundary"):
            audit_episode(self.episode, 2, 2)
