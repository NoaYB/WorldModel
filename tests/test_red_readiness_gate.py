import unittest

from red_world_model.readiness_gate import assess


class RedReadinessGateTests(unittest.TestCase):
    def test_rejects_unreliable_long_horizon_despite_good_one_step(self):
        validation = {
            'episodes': 20,
            'legal_mask_diagnostics': {'transitions': 1000, 'legal_precision': .999},
            'multistep_diagnostics': [{'horizon': 15, 'transitions': 700,
                                       'legal_precision': .985, 'legal_recall': .73}],
            'reward_diagnostics': {'positive_steps': 6, 'event_roc_auc': .9},
        }
        result = assess(validation)
        self.assertFalse(result['ready_for_confirmatory_run'])
        self.assertTrue(any('horizon-15' in reason for reason in result['reasons']))


if __name__ == '__main__':
    unittest.main()
