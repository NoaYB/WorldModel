import unittest

from red_world_model.rq1_learning_curve import first_sustained_crossing


class LearningCurveTests(unittest.TestCase):
    def test_first_sustained_crossing_ignores_single_spike(self):
        rows = [{'environment_steps': step, 'escalation_rate': rate}
                for step, rate in ((100, .2), (200, .5), (300, .2),
                                   (400, .4), (500, .5))]
        self.assertEqual(first_sustained_crossing(rows, threshold=.35), 400)

    def test_uncrossed_run_is_censored(self):
        self.assertIsNone(first_sustained_crossing(
            [{'environment_steps': 100, 'escalation_rate': .4}], threshold=.35))


if __name__ == '__main__':
    unittest.main()
