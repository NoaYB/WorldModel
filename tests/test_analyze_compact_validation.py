import unittest

from red_world_model.analyze_compact_validation import summarize


def fixture():
    report = {'training_seeds': [11, 21], 'evaluation_seed': 100,
              'evaluation_episodes_per_checkpoint': 2, 'budgets': [3000],
              'threshold': .35, 'consecutive_checkpoints': 2, 'runs': []}
    for seed in report['training_seeds']:
        run = {'training_seed': seed,
               'first_sustained_crossing': {arm: None
                                            for arm in ('world_model', 'gnn_ppo', 'ppo')}}
        for arm in ('world_model', 'gnn_ppo', 'ppo'):
            successes = 2 if arm == 'world_model' else 1
            episodes = [{'seed': value, 'escalation_observed': index < successes,
                         'blue_responses': 1, 'blue_deploy_successes': 1}
                        for index, value in enumerate((100, 101))]
            run[arm] = [{'environment_steps': 3000,
                         'evaluation_escalations': successes,
                         'evaluation_episodes': 2,
                         'escalation_rate': successes / 2,
                         'blue_deploy_selected': 2,
                         'blue_deploy_succeeded': 2,
                         'evaluation': {'episodes': episodes}}]
        report['runs'].append(run)
    return report


class CompactValidationAnalysisTests(unittest.TestCase):
    def test_paired_summary_uses_training_seeds(self):
        result = summarize(fixture())
        self.assertEqual(result['arms']['world_model']['success_rates_by_budget']['3000']['mean'], 1)
        self.assertEqual(result['paired_differences']['world_model_minus_ppo']['3000']['mean'], .5)
        self.assertEqual(result['arms']['gnn_ppo']['blue_deployments']['succeeded'], 4)

    def test_rejects_incomplete_and_mismatched_panels(self):
        report = fixture()
        report['runs'].pop()
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            summarize(report)
        report = fixture()
        report['runs'][0]['ppo'][0]['evaluation']['episodes'][1]['seed'] = 999
        with self.assertRaisesRegex(ValueError, 'evaluation-seed'):
            summarize(report)


if __name__ == '__main__':
    unittest.main()
