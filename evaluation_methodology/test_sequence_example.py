import unittest
from dataclasses import replace
from math import sqrt

from evaluation_methodology import sequence_example as e


class SequenceExampleTests(unittest.TestCase):
    def setUp(self):
        self.episode = e.Episode('example', 'origin', (0, 1, None, 1, 0))

    def test_alignment_guards(self):
        rows = tuple(e.predictions((self.episode,), 'forecast'))
        self.assertEqual([(r.input_time, r.target_time) for r in rows], [(0, 1), (3, 4)])
        with self.assertRaises(ValueError):
            e.evaluate((self.episode,), (replace(rows[0], target_time=4), rows[1]), 'forecast')
        with self.assertRaises(ValueError):
            e.evaluate((self.episode,), rows[:1], 'forecast')
        with self.assertRaises(ValueError):
            e.evaluate((self.episode,), (*rows, rows[0]), 'forecast')
        self.assertTrue(e.sequence_control()['current_input_rejected_in_forecast'])

    def test_missing_and_reset_eligibility(self):
        episodes = (self.episode,)
        for task, expected in [('forecast', 2), ('reconstruction', 4)]:
            score = e.evaluate(episodes, e.predictions(episodes, task), task)
            self.assertEqual(score['count'], expected)
        empty = e.Episode('empty', 'missing', (None, 1, None))
        score = e.evaluate((empty,), e.predictions((empty,), 'forecast'), 'forecast')
        self.assertEqual(score['count'], 0)
        self.assertIsNone(score['episode_macro_brier'])

    def test_analytic_persistence_and_episode_aggregation(self):
        s = e.sequence_control()
        p = s['persistence_forecast']
        self.assertEqual(p['count'], 24)
        self.assertEqual(p['scalar_brier'], 1 / 24)
        self.assertEqual(p['episode_macro_brier'], 1 / 8)
        self.assertEqual(p['changed'], {'count': 1, 'brier': 1})
        self.assertEqual(p['unchanged'], {'count': 23, 'brier': 0})
        self.assertEqual(s['known_schedule_forecast']['scalar_brier'], 0)
        self.assertEqual(s['current_observation_reconstruction']['count'], 27)
        self.assertEqual(s['current_observation_reconstruction']['scalar_brier'], 0)

    def test_nominal_relabeling(self):
        s = e.sequence_control()
        self.assertEqual(s['nominal_accuracy'], 2/3)
        self.assertEqual(s['nominal_accuracy'], s['nominal_accuracy_relabeled'])

    def test_dependence_and_fitting_reference(self):
        dependency = e.dependence_control()
        self.assertAlmostEqual(dependency['exact_sampling_sd'], sqrt(.25 / 8))
        self.assertAlmostEqual(dependency['sd_understatement_factor'], sqrt(20))
        fitting = e.fitting_control()
        self.assertEqual(fitting['expected_within_fit_inference_variance'], 3/16)
        self.assertEqual(fitting['between_fit_mean_variance'], 1/16)
        self.assertEqual(fitting['unconditional_draw_variance'], 1/4)

    def test_provenance_overlap_with_renamed_identity(self):
        overlap = e.overlap_control()
        self.assertTrue(overlap['renamed_overlap_episode_ids_disjoint'])
        self.assertTrue(overlap['renamed_overlap_rejected'])
        self.assertEqual(overlap['disjoint_brier'], .25)
        self.assertEqual(overlap['renamed_overlap_brier'], 0)
        with self.assertRaisesRegex(ValueError, 'identity'):
            e.require_disjoint((self.episode,), (self.episode,))

    def test_reproducible_report_and_negative_control(self):
        self.assertEqual(e.run(), e.run())
        self.assertTrue(e.run()['sequence']['shifted_target_rejected'])


if __name__ == '__main__':
    unittest.main()
