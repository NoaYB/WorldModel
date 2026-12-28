"""Behavioral checks for the approved non-learning Blue controller."""

import unittest

import numpy as np

from red_world_model.blue import ReactiveBlueDefender
from sim.paired_roles import RoleView


NAMES = {0: "nothing", 1: "deploy_decoy", 2: "deploy_decoy", 3: "remove_decoy"}


def view(*alerts, mask=(True, True, True, True), history=None):
    current = np.zeros(15)
    current[list(alerts)] = 1
    hist = np.zeros(15) if history is None else np.asarray(history)
    return RoleView(np.concatenate((current, hist, [-1, -1, 0])), np.array(mask))


class ReactiveBlueTests(unittest.TestCase):
    def setUp(self):
        self.policy = ReactiveBlueDefender(NAMES, alert_slots=15)

    def test_reacts_only_to_new_current_alerts(self):
        self.assertEqual(self.policy.act(view()), 0)
        self.assertEqual(self.policy.act(view(4)), 1)
        self.assertEqual(self.policy.act(view(4)), 0)
        self.assertEqual(self.policy.act(view()), 0)
        self.assertEqual(self.policy.act(view(4)), 0)
        self.assertEqual(self.policy.act(view(5)), 1)

    def test_budget_caps_three_selections(self):
        self.assertEqual([self.policy.act(view(i)) for i in range(5)], [1, 1, 1, 0, 0])
        self.assertEqual(self.policy.responses_used, 3)

    def test_reset_restores_budget_and_alert_memory(self):
        self.policy.act(view(0))
        self.policy.reset()
        self.assertEqual(self.policy.responses_used, 0)
        self.assertEqual(self.policy.act(view(0)), 1)

    def test_legal_tie_break_and_noop_without_deployment(self):
        self.assertEqual(self.policy.act(view(0, mask=(True, False, True, True))), 2)
        self.assertEqual(self.policy.act(view(1, mask=(True, False, False, True))), 0)
        self.assertEqual(self.policy.responses_used, 1)
        self.assertEqual(self.policy.act(view(1)), 0)

    def test_batch_alerts_get_one_response(self):
        self.assertEqual(self.policy.act(view(0, 1, 2)), 1)
        self.assertEqual(self.policy.act(view(1, 2)), 0)
        self.assertEqual(self.policy.responses_used, 1)

    def test_history_does_not_trigger_response(self):
        self.assertEqual(self.policy.act(view(history=np.ones(15))), 0)

    def test_equivalent_inputs_produce_identical_actions(self):
        other = ReactiveBlueDefender(dict(reversed(list(NAMES.items()))), alert_slots=15)
        for item in (view(), view(4), view(5), view(4), view(6), view(7)):
            before_obs = item.observation.copy()
            before_mask = item.legal_action_mask.copy()
            self.assertEqual(self.policy.act(item), other.act(item))
            np.testing.assert_array_equal(item.observation, before_obs)
            np.testing.assert_array_equal(item.legal_action_mask, before_mask)

    def test_invalid_inputs_fail_before_state_change(self):
        bad = view(0, mask=(False, True, True, True))
        with self.assertRaisesRegex(ValueError, "fallback"):
            self.policy.act(bad)
        self.assertEqual(self.policy.responses_used, 0)
        self.assertEqual(self.policy.act(view(0)), 1)
        for value in (np.nan, np.inf, -1, 2):
            bad = view()
            bad.observation[0] = value
            with self.assertRaisesRegex(ValueError, "alert values"):
                self.policy.act(bad)


if __name__ == "__main__":
    unittest.main()
