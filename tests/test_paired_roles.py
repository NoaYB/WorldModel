"""Unit checks for the role-separated paired CyberWheel adapter."""

from __future__ import annotations

import unittest

import numpy as np

from sim.paired_roles import PairedRoleSession


class FakeEnv:
    def __init__(self):
        self.action_mask = {
            "blue": np.array([True, False]),
            "red": np.array([False, True, True]),
        }

    def reset(self, seed=None):
        self.seed = seed
        return {"blue": np.array([1, 2]), "red": np.array([3, 4, 5])}, {
            "hidden_reset_info": "must not escape"
        }

    def step(self, actions):
        assert actions == {"blue": 0, "red": 2}
        return (
            {"blue": np.array([6, 7]), "red": np.array([8, 9, 10])},
            999.0,
            True,
            False,
            {
                "blue_reward": 1.5,
                "red_reward": -2.0,
                "network": object(),
                "history": object(),
                "evaluator_label": "hidden",
            },
        )

    def close(self):
        self.closed = True


class PairedRoleSessionTests(unittest.TestCase):
    def setUp(self):
        self.env = FakeEnv()
        self.session = PairedRoleSession(self.env)

    def test_reset_returns_separate_observations_and_masks(self):
        obs = self.session.reset(seed=17)
        self.assertEqual(self.env.seed, 17)
        np.testing.assert_array_equal(obs.blue.observation, [1, 2])
        np.testing.assert_array_equal(obs.red.observation, [3, 4, 5])
        np.testing.assert_array_equal(obs.blue.legal_action_mask, [True, False])
        np.testing.assert_array_equal(obs.red.legal_action_mask, [False, True, True])
        obs.blue.observation[0] = 100
        self.assertEqual(self.env.reset()[0]["blue"][0], 1)

    def test_step_returns_native_role_rewards_and_separate_flags(self):
        step = self.session.step(blue_action=0, red_action=2)
        self.assertEqual(step.blue_reward, 1.5)
        self.assertEqual(step.red_reward, -2.0)
        self.assertTrue(step.terminated)
        self.assertFalse(step.truncated)
        self.assertFalse(hasattr(step, "info"))
        self.assertFalse(hasattr(step, "aggregate_reward"))
        np.testing.assert_array_equal(step.observation.blue.observation, [6, 7])
        np.testing.assert_array_equal(step.observation.red.observation, [8, 9, 10])

    def test_rejects_illegal_actions_before_environment_step(self):
        with self.assertRaisesRegex(ValueError, "illegal red action"):
            self.session.step(blue_action=0, red_action=0)

    def test_known_backend_limit_normalizes_only_boundary_and_resets(self):
        session = PairedRoleSession(self.env, cyberwheel_time_limit=2)
        session.reset()
        first = session.step(blue_action=0, red_action=2)
        self.assertTrue(first.terminated)
        self.assertFalse(first.truncated)
        boundary = session.step(blue_action=0, red_action=2)
        self.assertFalse(boundary.terminated)
        self.assertTrue(boundary.truncated)
        session.reset()
        after_reset = session.step(blue_action=0, red_action=2)
        self.assertTrue(after_reset.terminated)
        self.assertFalse(after_reset.truncated)

    def test_rejects_masks_without_legal_actions(self):
        self.env.action_mask["red"] = np.zeros(3, dtype=np.bool_)
        with self.assertRaisesRegex(ValueError, "no legal actions"):
            self.session.reset()


if __name__ == "__main__":
    unittest.main()
