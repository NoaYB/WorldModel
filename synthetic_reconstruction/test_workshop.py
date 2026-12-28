import unittest

import numpy as np

from synthetic_reconstruction import benchmark as b
from synthetic_reconstruction import decomposition as d
from synthetic_reconstruction import workshop as w


class WorkshopTests(unittest.TestCase):
    def test_matched_training_support(self):
        condition = b.Condition(False, False, True)
        pair = w.training_pair(condition, 71001, 500)
        same, mask = pair['same']
        shifted, shifted_mask = pair['shifted']
        np.testing.assert_array_equal(mask, shifted_mask)
        self.assertTrue(np.all((same ^ shifted).sum(axis=1) == 1))
        self.assertTrue(np.all(same[:, :8].sum(axis=1) % 2 == 1))
        self.assertTrue(np.all(shifted[:, :8].sum(axis=1) % 2 == 0))
        self.assertTrue(np.all(shifted[:, 8:].sum(axis=1) % 2 == 1))
        evaluation, evaluation_mask = d.generate('disjoint', condition, 71001, 2, 500)
        self.assertEqual(b.split_evidence((pair['same'], pair['shifted'], (evaluation, evaluation_mask)))
                         ['common_source_states']['1_2'], 0)
        np.testing.assert_array_equal(pair['same'], w.training_pair(condition, 71001, 500)['same'])

    def test_interval_distinguishes_direction_and_practical_size(self):
        resamples = np.tile(np.arange(20), (3, 1))
        tiny = w.interval(np.full(20, .0003), resamples)
        strong = w.interval(np.full(20, -.003), resamples)
        self.assertEqual(tiny['practical'], 'small')
        self.assertTrue(tiny['directional'])
        self.assertEqual(strong['practical'], 'meaningful')
        self.assertLess(strong['upper'], 0)

    def test_analysis_pairs_and_uses_generator_means(self):
        rows = []
        for generator, offset in [(1, .003), (2, .005)]:
            for interface, family, arm in set(pair for contrast in w.PRIMARY.values() for pair in contrast):
                for draw in ([101, 202, 303] if interface == 'emitted' else [None]):
                    rows.append(dict(masked=True, generator=generator, fit=17, draw=draw, arm=arm,
                                     family=family, interface=interface, raw_oracle=.01,
                                     interface_oracle=.02, information_loss=.01,
                                     excess_readout=.01 + (offset if arm == 'shifted' else 0)))
        result = w.analyze(rows)['emitted_support_shift']
        self.assertAlmostEqual(result['mean'], .004)
        self.assertAlmostEqual(result['by_generator'][1], .003)
        rows[0]['interface_oracle'] += .1
        with self.assertRaises(AssertionError):
            w.analyze(rows)


if __name__ == '__main__':
    unittest.main()
